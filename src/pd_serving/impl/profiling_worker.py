"""可选的 vLLM 0.11.0 CUDA 计时 worker；仅采集 P 初次前向，不采集 decode。"""

import os
import time
import torch
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.kv_transfer import get_kv_transfer_group
from vllm.v1.worker.gpu_worker import Worker

from ..runtime.measurements import append_measurements, formula_features


class ForwardTimer:
    """用主计算流 CUDA event 包围模块；整次前向后统一读取，不逐层同步。"""

    def __init__(self):
        self.context = None
        self.starts = {}
        self.intervals = []
        self.handles = []
        # Opt-in diagnostic annotations. Range IDs support the overlapping
        # layer/kv-ready intervals, which cannot use a push/pop NVTX stack.
        self.nvtx_enabled = os.environ.get("PD_MEASUREMENT_NVTX") == "1"
        self.nvtx_ranges = {}

    def begin(self, layer, scope):
        if self.context is not None:
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream())
            self.starts[layer, scope] = event
            if self.nvtx_enabled:
                request = self.context.get("request_id", self.context.get("vllm_request_id", "unknown"))
                self.nvtx_ranges[layer, scope] = torch.cuda.nvtx.range_start(
                    f"pd/{request}/{layer}/{scope}")

    def end(self, layer, scope):
        if self.context is not None:
            start = self.starts.pop((layer, scope))
            event = torch.cuda.Event(enable_timing=True)
            event.record(torch.cuda.current_stream())
            self.intervals.append((layer, scope, start, event))
            if self.nvtx_enabled:
                torch.cuda.nvtx.range_end(self.nvtx_ranges.pop((layer, scope)))

    def close_nvtx_ranges(self):
        """Close diagnostic ranges if a model forward raises mid-layer."""
        for handle in self.nvtx_ranges.values():
            torch.cuda.nvtx.range_end(handle)
        self.nvtx_ranges.clear()

    def attach(self, model, expected_layers):
        """Qwen decoder 整层与三个计算子模块；attention 在 connector 内避开加载等待。"""
        from vllm.model_executor.models.qwen2 import Qwen2DecoderLayer
        layers = [module for module in model.modules() if isinstance(module, Qwen2DecoderLayer)]
        if len(layers) != expected_layers:
            raise ValueError("计时 worker 未找到全部 Qwen2 decoder 层")
        for index, layer in enumerate(layers):
            self.handles.append(layer.register_forward_pre_hook(
                lambda _m, _args, i=index: self.begin(i, "kv_ready")))
            for scope, module in (("layer", layer), ("qkv_proj", layer.self_attn.qkv_proj),
                                  ("o_proj", layer.self_attn.o_proj), ("mlp", layer.mlp)):
                self.handles.append(module.register_forward_pre_hook(
                    lambda _m, _args, i=index, s=scope: self.begin(i, s)))
                self.handles.append(module.register_forward_hook(
                    lambda _m, _args, _out, i=index, s=scope: self.end(i, s)))

    def finish(self, path, rank):
        """所有区间在同一计算流上，等待末个 event 后写秒单位原始数据。"""
        if self.starts:
            raise RuntimeError("CUDA 计时钩子未成对完成")
        if self.intervals:
            self.intervals[-1][3].synchronize()
        rows = [
            {**self.context, "record_type": "compute_interval", "layer": layer,
             "scope": scope, "cuda_seconds": start.elapsed_time(end) / 1000}
            for layer, scope, start, end in self.intervals
        ]
        waits = {row["layer"]: row["cuda_seconds"] for row in rows
                 if row["scope"] == "external_kv_wait"}
        for row in rows:
            if row["scope"] == "layer":
                wait = waits.get(row["layer"], 0.0)
                row["external_kv_wait_seconds"] = wait
                row["layer_model_seconds"] = row["cuda_seconds"] - wait
                row["timing_schema"] = 3
        ready = {row["layer"]: row["cuda_seconds"] for row in rows
                 if row["scope"] == "kv_ready"}
        components = {}
        for row in rows:
            if row["scope"] in {"qkv_proj", "o_proj", "mlp", "attention_kv"}:
                components.setdefault(row["layer"], {})[row["scope"]] = row["cuda_seconds"]
        for row in rows:
            if row["scope"] == "layer":
                row["kv_ready_seconds"] = ready.get(row["layer"])
                row["kv_ready_excluding_external_wait_seconds"] = (
                    ready[row["layer"]] - waits.get(row["layer"], 0.0)
                    if row["layer"] in ready else None)
                part = components.get(row["layer"], {})
                row["qkv_seconds"] = part.get("qkv_proj")
                row["o_projection_seconds"] = part.get("o_proj")
                row["mlp_seconds"] = part.get("mlp")
                row["projection_seconds"] = sum(
                    value for name, value in part.items()
                    if name in {"qkv_proj", "o_proj", "mlp"}
                )
                # This is the current connector interval, not a pure KV-write kernel.
                row["attention_kv_seconds"] = part.get("attention_kv")
                row["kv_ready_path_schema"] = "layer_entry_to_paged_kv_write_event_v3"
        append_measurements(path, rank, rows)


class TimelineWorker(Worker):
    """Stamp entry into the first Qwen layer, before its first attention wait."""

    def load_model(self):
        super().load_model()
        if self.vllm_config.kv_transfer_config.kv_connector_extra_config.get("timeline_path"):
            from vllm.model_executor.models.qwen2 import Qwen2DecoderLayer
            first = next(m for m in self.get_model().modules() if isinstance(m, Qwen2DecoderLayer))
            first.register_forward_pre_hook(self._first_compute)

    @staticmethod
    def _first_compute(module, args):
        connector = get_kv_transfer_group()
        for row in connector.step:
            if row["save"]:
                row.setdefault("first_compute_ns", time.monotonic_ns())


class ProfilingWorker(TimelineWorker):
    """保持官方 worker 执行流程，只在显式启用实验计时后添加 hooks。"""

    def load_model(self):
        super().load_model()
        self.pd_timer = ForwardTimer()
        self.pd_timer.attach(self.get_model(),
                             self.vllm_config.model_config.hf_config.num_hidden_layers)
        self.pd_sample_index = 0

    def execute_model(self, scheduler_output):
        extra = self.vllm_config.kv_transfer_config.kv_connector_extra_config
        timer = self.pd_timer
        context = None
        for req in scheduler_output.scheduled_new_reqs:
            params = (req.sampling_params.extra_args or {}).get("kv_transfer_params", {})
            if not params.get("save"):
                continue
            hf = self.vllm_config.model_config.hf_config
            length = scheduler_output.num_scheduled_tokens[req.req_id]
            history = req.num_computed_tokens
            context = {
                **params.get("measurement", {}),
                "vllm_request_id": req.req_id, "namespace": params["save"]["namespace"],
                "actual_L": length, "actual_H": history,
                "d_model": hf.hidden_size, "d_ff": hf.intermediate_size,
                "num_layers": hf.num_hidden_layers,
                "tp": self.vllm_config.parallel_config.tensor_parallel_size,
                **formula_features(length, history, hf.hidden_size, hf.intermediate_size),
                "model": self.vllm_config.model_config.model,
                "revision": self.vllm_config.model_config.revision,
                "dtype": str(self.vllm_config.model_config.dtype), "vllm_version": "0.11.0",
                "torch_version": str(torch.__version__), "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(), "fingerprint": extra["fingerprint"],
                "gpu_uuid": str(getattr(torch.cuda.get_device_properties(
                    torch.cuda.current_device()), "uuid", "unavailable")),
                "sample_index": self.pd_sample_index,
                "warmup": self.pd_sample_index < extra.get("measurement_warmup_requests", 3),
                "chunked_prefill": False, "max_num_seqs": 1,
                "max_num_batched_tokens": self.vllm_config.scheduler_config.max_num_batched_tokens,
            }
            self.pd_sample_index += 1
        connector = get_kv_transfer_group()
        timer.context, timer.starts, timer.intervals = context, {}, []
        connector.measurement_timer = timer if context is not None else None
        try:
            output = super().execute_model(scheduler_output)
            if context is not None:
                timer.finish(extra["measurement_path"], get_tensor_model_parallel_rank())
            return output
        finally:
            timer.close_nvtx_ranges()
            connector.measurement_timer = None
            timer.context, timer.starts, timer.intervals = None, {}, []
