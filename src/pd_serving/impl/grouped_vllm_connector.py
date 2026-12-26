"""vLLM 0.11.0 V1 层分组 KV connector：真实 CUDA KV 与两机 HTTP 传输。

仅支持 Qwen2 稠密 attention、FLASH_ATTN NHD、相同 TP、PP=1、eager、
关闭 prefix cache，prefill 必须单步完成。版本或布局不匹配直接报错。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import time

import torch
import vllm
from safetensors.torch import load as load_tensors, save as save_tensors
from vllm.distributed import get_tensor_model_parallel_rank
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1, KVConnectorMetadata, KVConnectorRole,
)

from .kv_transport import KVHTTPClient, PROTOCOL, token_digest, object_key, ready_key
from .gpu_history import GPUHistoryIndex
from .history_exports import HistoryExports
from .transfer_pool import Channels, stream_count
from ..runtime.layer_planner import validate_ranges
from ..runtime.measurements import append_measurements
from ..runtime.timeline import record_worker


def layer_number(name):
    """将 Qwen 层名映射到入口使用的零基层号。"""
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    if match is None:
        raise ValueError(f"无法识别 Qwen attention 层名: {name}")
    return int(match.group(1))


@dataclass
class GroupedMetadata(KVConnectorMetadata):
    """scheduler 送给所有 TP worker 的本步请求及页表。"""
    requests: list[dict]
    retained: list[dict] = field(default_factory=list)


class GroupedKVConnector(KVConnectorBase_V1):
    """按请求分组计划异步发送，在对应层的 attention 前等待加载完成。"""

    def __init__(self, vllm_config, role):
        super().__init__(vllm_config, role)
        if vllm.__version__ != "0.11.0":
            raise RuntimeError("GroupedKVConnector 只适配 vLLM 0.11.0")
        cfg = vllm_config
        if (cfg.parallel_config.pipeline_parallel_size != 1
                or not cfg.model_config.enforce_eager
                or cfg.cache_config.enable_prefix_caching):
            raise ValueError("需要 PP=1、eager，并关闭 prefix cache")
        # 部分 vLLM 配置路径会重新启用 chunked-prefill 开关。允许开关开启，
        # 但不支持真正的多步 prompt：预算覆盖最大上下文，且不设长 prompt 截断。
        # build_connector_meta 还会检查本次实际调度是否完成整个 prompt。
        if cfg.scheduler_config.max_num_batched_tokens < cfg.model_config.max_model_len:
            raise ValueError("单步 prefill 要求 max_num_batched_tokens >= max_model_len")
        if getattr(cfg.scheduler_config, "long_prefill_token_threshold", 0) != 0:
            raise ValueError("单步 prefill 要求 long_prefill_token_threshold=0")
        self.limits = cfg.kv_transfer_config.kv_connector_extra_config.get("limits", {})
        self.adapter = None
        if not self.limits and cfg.scheduler_config.max_num_seqs != 1:
            raise ValueError("当前每个 vLLM 副本要求 max_num_seqs=1，由外部队列控制并发")
        if cfg.scheduler_config.async_scheduling:
            raise ValueError("当前 connector 需要关闭 vLLM async scheduling")
        if cfg.model_config.hf_config.model_type != "qwen2":
            raise ValueError("当前只支持 Qwen2/Qwen2.5 稠密模型")
        extra = cfg.kv_transfer_config.kv_connector_extra_config
        self.layers = cfg.model_config.hf_config.num_hidden_layers
        self.tp = cfg.parallel_config.tensor_parallel_size
        self.fingerprint = extra["fingerprint"]
        self.block_size = cfg.cache_config.block_size
        self.client = KVHTTPClient(extra["store_url"],
                                   Path(extra["token_file"]).read_text().strip(),
                                   extra.get("timeout_seconds", 120))
        self.max_bytes = int(extra.get("max_group_bytes", 64 * 1024**2))
        self.send_after_forward = extra.get("send_after_forward", False)
        self.trace_path = extra.get("trace_path")
        self.timeline_path = extra.get("timeline_path")
        self.measurement_path = extra.get("measurement_path")
        self.measurement_timer = None
        self.pending = {}
        self.step = []
        self.caches = {}
        self.loads = {}
        self.sends = []
        self.send_groups = {}
        self.rank = 0
        self.history_enabled = extra.get("retain_history", False)
        self.history_max_tokens = int(extra.get("history_max_tokens", 8192))
        self.max_model_len = cfg.model_config.max_model_len
        self.retained = []
        self.held_history_requests = set()
        self.history_index = None
        self.exports = None
        if role == KVConnectorRole.WORKER:
            self.rank = get_tensor_model_parallel_rank()
            self.sender = ThreadPoolExecutor(self.limits.get("send_workers", 1), thread_name_prefix="kv-send")
            self.receiver = ThreadPoolExecutor(self.limits.get("receive_workers", 1), thread_name_prefix="kv-recv")
            self.device = torch.cuda.current_device()
            self.send_stream = torch.cuda.Stream(device=self.device)
            self.recv_stream = torch.cuda.Stream(device=self.device)
            if self.limits:
                hf = cfg.model_config.hf_config
                self.bytes_per_token = 4 * hf.num_key_value_heads * (hf.hidden_size // hf.num_attention_heads)
                def channels(name):
                    local_layers = self.layers if self.history_enabled and name=='d_receive_streams' else 0
                    scratch = self.max_model_len * (self.bytes_per_token * local_layers + 32)
                    n = stream_count(self.limits, name, self.max_bytes, scratch)
                    return Channels([torch.cuda.Stream(device=self.device) for _ in range(n)],
                                    self.limits['max_pending_transfers']//2)
                self.rx = channels('d_receive_streams' if self.history_enabled else 'p_receive_streams')
                self.tx = channels('d_history_export_streams' if self.history_enabled else 'p_send_streams')
            from vllm.v1.attention.backends import flash_attn
            from .kv_write_hook import install_kv_write_hook
            install_kv_write_hook(flash_attn, self.kv_write_ready)

    @classmethod
    def get_required_kvcache_layout(cls, vllm_config):
        return "NHD"

    def _trace(self, event, **fields):
        """记录进程内时间线用于 GPU 联调；不记录 prompt 或 KV 内容。"""
        if self.trace_path:
            path = Path(f"{self.trace_path}.pid{os.getpid()}.rank{self.rank}.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"time_ns": time.monotonic_ns(),
                                         "event": event, **fields}) + "\n")

    def _validate(self, desc, tokens):
        if (desc["protocol"] != PROTOCOL or desc["fingerprint"] != self.fingerprint
                or desc["tp_size"] != self.tp
                or not re.fullmatch("[a-f0-9]{32}", desc["namespace"])):
            raise ValueError("KV 协议、模型指纹、TP 或 namespace 不一致")
        n = desc["token_count"]
        if type(n) is not int or not 0 < n <= len(tokens):
            raise ValueError("KV token 数不合法")
        if token_digest(tokens[:n]) != desc["token_digest"]:
            raise ValueError("KV 历史 token 与当前请求前缀不一致")
        offset = desc["token_start"]
        if (type(offset) is not int or not 0 <= offset < n
                or offset % self.block_size
                or desc["history_digest"] != token_digest(tokens[:offset])):
            raise ValueError("增量 KV 范围或历史前缀不合法；H 必须页对齐")
        if offset:
            identity = desc["history_identity"]
            if (not isinstance(identity, dict) or not identity.get("session_id")
                    or type(identity.get("turn_index")) is not int or identity["turn_index"] <= 0):
                raise ValueError("增量 KV 缺少有效历史身份")
        validate_ranges(desc["ranges"], self.layers)

    def _measure_transfer(self, row, desc, index, start, end, operation, **fields):
        """每组记录本机阶段耗时；namespace/group/rank 可关联跨节点记录。"""
        if self.measurement_path:
            append_measurements(self.measurement_path, self.rank, [{
                **row.get("measurement", {}), "record_type": "transfer_group",
                "vllm_request_id": row["id"], "namespace": desc["namespace"],
                "group": index, "layer_start": start, "layer_end": end,
                "token_count": desc["token_count"], "token_start": desc["token_start"],
                "transferred_tokens": desc["token_count"] - desc["token_start"], "tp": self.tp,
                "fingerprint": self.fingerprint, "operation": operation,
                "node_role": "d" if self.history_enabled else "p",
                "direction": ("d_to_p" if self.history_enabled else "p_to_d")
                             if operation == "send" else
                             ("p_to_d" if self.history_enabled else "d_to_p"),
                **fields,
            }])

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        if self.limits and not self.history_enabled:
            raise RuntimeError("dedicated v4 P engine accepts only pd_forward RPC")
        params = request.kv_transfer_params or {}
        identity = params.get("retain_history")
        if identity is not None:
            if (not self.history_enabled or not isinstance(identity, dict)
                    or not isinstance(identity.get("session_id"), str) or not identity["session_id"]
                    or type(identity.get("turn_index")) is not int or identity["turn_index"] < 0):
                raise ValueError("retain_history 只允许 D 服务的有效会话和非负轮次")
        source = params.get("load")
        if source is None:
            return 0, False
        self._validate(source, request.prompt_token_ids)
        if source["token_start"] and identity != source["history_identity"]:
            raise ValueError("增量接收必须使用与导出相同的会话和轮次")
        # vLLM 以完整页复用；至少留一个 token 重新前向以生成 logits。
        n = min(source["token_count"], len(request.prompt_token_ids) - 1)
        n = n // self.block_size * self.block_size
        # The descriptor is validated above. Individual groups may still be in
        # flight: the worker waits for each atomic object, not a global barrier.
        matched = max(0, n - num_computed_tokens)
        self._trace("prefix_match", request=request.request_id, external_tokens=matched,
                    available_tokens=source["token_count"])
        return matched, False

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        self.pending[request.request_id] = num_external_tokens

    def build_connector_meta(self, scheduler_output):
        rows = []
        for req in scheduler_output.scheduled_new_reqs:
            params = (req.sampling_params.extra_args or {}).get("kv_transfer_params", {})
            if not params:
                continue
            if len(req.block_ids) != 1:
                raise ValueError("仅支持单一稠密 KV cache group")
            source, target = params.get("load"), params.get("save")
            for desc in (source, target):
                if desc is not None:
                    self._validate(desc, req.prompt_token_ids)
            if target and target["token_count"] != len(req.prompt_token_ids):
                raise ValueError("导出长度必须等于完整 prompt 长度")
            if req.num_computed_tokens + scheduler_output.num_scheduled_tokens[req.req_id] != len(req.prompt_token_ids):
                raise ValueError("不支持分块 prefill；请增加 max_num_batched_tokens")
            rows.append({"id": req.req_id, "blocks": req.block_ids[0],
                         "load_tokens": self.pending.pop(req.req_id, 0),
                         "load": source, "save": target,
                         "measurement": params.get("measurement", {})})
        if any(scheduler_output.scheduled_cached_reqs.resumed_from_preemption):
            raise RuntimeError("当前层分组 connector 不支持 preemption 恢复，请增加 KV 容量")
        for req_id in scheduler_output.finished_req_ids:
            self.pending.pop(req_id, None)
        retained, self.retained = self.retained, []
        return GroupedMetadata(rows, retained)

    def request_finished(self, request, block_ids):
        """D 正常完成时保留原 GPU 页；淘汰确认后才让 scheduler 释放。"""
        self.pending.pop(request.request_id, None)
        # vLLM 可能在 API 连接关闭时对已经结束的请求再次调用 abort。
        # 已缓存的页仍属于会话，不能因迟到的 finish 信号提前回收。
        if request.request_id in self.held_history_requests:
            return True, None
        params = request.kv_transfer_params or {}
        if params.get("measurement", {}).get("read_only_history"):
            return False, None
        identity = params.get("retain_history")
        if self.history_enabled and identity and str(request.status) in {
                "FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"}:
            tokens = list(request.prompt_token_ids) + list(request.output_token_ids)
            # 最后采样出的 token 未做前向，不能冒充已有 KV。
            count = min(request.num_computed_tokens, len(tokens) - 1)
            self.retained.append({"id": request.request_id, "blocks": list(block_ids),
                                  "session_id": identity["session_id"],
                                  "turn_index": identity["turn_index"],
                                  "token_ids": tokens, "computed_tokens": count})
            self.held_history_requests.add(request.request_id)
            return True, {"history_computed_tokens": count}
        return False, None

    def update_connector_output(self, connector_output):
        """scheduler 收到全部 worker 的淘汰确认后，移除延迟释放标记。"""
        self.held_history_requests.difference_update(connector_output.finished_sending or ())

    def register_kv_caches(self, kv_caches):
        self.caches = {layer_number(name): tensor for name, tensor in kv_caches.items()}
        self._init_history_index()

    def _init_history_index(self):
        """为一个最大长度活动请求预留页，其余页才允许保留历史。"""
        if not self.history_enabled or self.history_index is not None or not self.caches:
            return
        pages = min(self._flat(value).shape[1] // self.block_size
                    for value in self.caches.values())
        reserve = (self.max_model_len + self.block_size - 1) // self.block_size + 1
        if self.limits:
            # Keep another generation of retiring pages until get_finished.
            reserve *= 2 * self.limits['decode_slots'] + min(
                self.limits['max_pending_history_exports'], self.limits['max_pending_transfers']//2)
        budget = min(self.history_max_tokens // self.block_size, pages - reserve)
        if budget <= 0:
            raise ValueError("D KV 显存不足以同时保留历史和最大长度活动请求；降低 max_model_len 或增加显存/TP")
        self.history_index = GPUHistoryIndex(budget)
        self.export_stream = torch.cuda.Stream(device=self.device)
        self.exports = HistoryExports(self.history_index, self.client.timeout,
                                       self.limits.get("history_export_workers", 1),
                                       min(self.limits.get("max_pending_history_exports", 64),
                                           self.limits.get("max_pending_transfers",128)//2))

    def _flat(self, tensor):
        if (tensor.ndim != 5 or tensor.shape[0] != 2
                or tensor.shape[2] != self.block_size or not tensor.is_contiguous()
                or tensor.dtype not in (torch.float16, torch.bfloat16)):
            raise ValueError("需要 FLASH_ATTN 连续 NHD KV [2,pages,block,heads,dim]，fp16/bf16")
        return tensor.view(2, -1, tensor.shape[-2] * tensor.shape[-1])

    def _slots(self, row, count):
        if len(row["blocks"]) * self.block_size < count:
            raise ValueError("KV 页表长度不足")
        return torch.tensor([row["blocks"][i // self.block_size] * self.block_size
                             + i % self.block_size for i in range(count)],
                            dtype=torch.long, device=self.device)

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        self.step = metadata.requests
        self.loads, self.sends, self.send_groups = {}, [], {}
        self.write_ready_layers = set()
        if not self.caches:
            self.caches = {
                layer_number(name): layer.kv_cache[forward_context.virtual_engine]
                for name, layer in forward_context.no_compile_layers.items()
                if getattr(layer, "kv_cache", None) is not None
            }
        if self.step and set(self.caches) != set(range(self.layers)):
            raise ValueError("没有注册模型全部层的 KV cache")
        self._init_history_index()
        for row in metadata.retained:
            if self.history_index is None:
                raise RuntimeError("D GPU 历史缓存尚未初始化")
            row["source_ready"] = torch.cuda.Event()
            row["source_ready"].record(torch.cuda.current_stream(self.device))
            self.history_index.retain(row)
            self._trace("history_retained", request=row["id"], tokens=row["computed_tokens"])
        if forward_context.attn_metadata is None:
            return
        for row in self.step:
            source = row["load"]
            if source and source["token_start"]:
                if self.history_index is None:
                    raise ValueError("增量 KV 只能由拥有历史的 D 加载")
                identity = source["history_identity"]
                row["local_history"] = self.history_index.lookup(
                    identity["session_id"], identity["turn_index"],
                    {"token_count": source["token_start"],
                     "token_digest": source["history_digest"]})
            # Short prompts can have zero reusable full pages. In replay mode
            # still receive and validate every group, without reusing partial KV.
            if source and (row["load_tokens"] or (self.timeline_path and self.history_enabled)):
                for index, (start, end) in enumerate(source["ranges"]):
                    future = self.receive(row, index, start, end)
                    for layer in range(start, end):
                        self.loads[row["id"], layer] = future
            target = row["save"]
            if target:
                for index, (start, end) in enumerate(target["ranges"]):
                    self.send_groups.setdefault(end - 1, []).append((row, index, start, end))

    def receive(self, row, index, start, end):
        if not self.limits:
            return self.receiver.submit(self._load_group, row, index, start, end)
        return self.rx.submit(self.receiver, self._load_group, row, index, start, end)

    def _load_group(self, row, index, start, end, submitted_ns=None):
        if not self.limits:
            return self._receive(row, index, start, end, self.recv_stream, {})
        return self._channel(self.rx, self._receive, row, index, start, end, submitted_ns)

    def _channel(self, pool, fn, row, index, start, end, submitted_ns, *args):
        with torch.inference_mode(), torch.cuda.device(self.device), pool.lease() as (stream, active):
            fields = dict(submitted_ns=submitted_ns, acquired_ns=time.monotonic_ns(),
                          stream_id=stream.cuda_stream, active_transfers=active)
            try:
                result = fn(row, index, start, end, stream, fields, *args)
                fields['status'] = 'done'
                return result
            except BaseException as exc:
                fields.update(status='failed', error=str(exc))
                stream.synchronize()
                raise
            finally:
                fields['transfer_queue_ms'] = (fields['acquired_ns']-submitted_ns)/1e6
                fields['receive_stream_id' if pool is self.rx else 'send_stream_id'] = stream.cuda_stream
                direction = ('p_to_d' if self.history_enabled else 'd_to_p') if pool is self.rx else (
                    'd_to_p' if self.history_enabled else 'p_to_d')
                desc = row['load' if pool is self.rx else 'save']
                append_measurements(self.timeline_path and self.timeline_path+'.channels', self.rank,
                    [{**row.get('measurement', {}), **fields, 'group':index, 'direction':direction,
                      'namespace':desc['namespace'], 'layer_start':start, 'layer_end':end,
                      'operation':'receive' if pool is self.rx else 'send','finished_ns':time.monotonic_ns()}])

    def _receive(self, row, index, start, end, stream, fields):
        source = row["load"]
        self._trace("receive_start", request=row["id"], group=index)
        started = time.perf_counter()
        data = self.client.wait_get(object_key(source, self.rank, index))
        fields.update(downloaded_ns=time.monotonic_ns(), wire_bytes=len(data))
        downloaded = time.perf_counter()
        tensors = load_tensors(data)
        deserialized = time.perf_counter()
        expected = {f"layer{i}" for i in range(start, end)}
        if set(tensors) != expected:
            raise ValueError("KV 分组层集合错误")
        size = sum(t.numel()*t.element_size() for t in tensors.values())
        if size > self.max_bytes or ("group_bytes" in source and size != source["group_bytes"][index]):
            raise ValueError("unexpected KV group bytes")
        fields.update(raw_bytes=size, scatter_ns=time.monotonic_ns())
        pinned, device_values = [], []
        with torch.cuda.device(self.device), torch.cuda.stream(stream):
            if self.measurement_path:
                copy_start = torch.cuda.Event(enable_timing=True)
                copy_start.record(stream)
            slots = self._slots(row, row["load_tokens"])
            for layer in range(start, end):
                dst = self._flat(self.caches[layer])
                src = tensors[f"layer{layer}"]
                offset = source["token_start"]
                if (src.dtype != dst.dtype or list(src.shape) !=
                        [2, source["token_count"] - offset, dst.shape[-1]]):
                    raise ValueError("KV 张量形状、dtype 或 token 数不匹配")
                if offset:
                    # Read retained pages into new request pages. The worker cannot
                    # evict history during this forward; no aliasing of page owners.
                    history_slots = self._slots(row["local_history"], offset)
                    history_value = dst.index_select(1, history_slots)
                    dst.index_copy_(1, slots[:offset], history_value)
                    device_values.append(history_value)
                count = max(0, row["load_tokens"] - offset)
                host = src[:, :count].contiguous().pin_memory()
                value = host.to(device=self.device, non_blocking=True)
                dst.index_copy_(1, slots[offset:], value)
                pinned.append(host)
                device_values.append(value)
            event = torch.cuda.Event(enable_timing=bool(self.measurement_path))
            event.record(stream)
        # 保持 staging 张量存活直到 DMA 完成；接收线程不阻塞模型主线程。
        event.synchronize()
        fields["gpu_write_ns"] = time.monotonic_ns()
        if self.timeline_path:
            record_worker(self.timeline_path, self.rank, row,
                          "d_group_ready" if self.history_enabled else "p_history_ready",
                          time_ns=time.monotonic_ns(), group=index, wire_bytes=len(data))
        finished = time.perf_counter()
        if self.measurement_path:
            self._measure_transfer(row, source, index, start, end, "receive",
                                   wire_bytes=len(data),
                                   raw_kv_bytes=sum(t.numel() * t.element_size() for t in tensors.values()),
                                   loaded_tokens=row["load_tokens"],
                                   http_get_seconds=downloaded - started,
                                   deserialize_seconds=deserialized - downloaded,
                                   h2d_scatter_stream_seconds=copy_start.elapsed_time(event) / 1000,
                                   receive_worker_seconds=finished - started)
        self._trace("receive_done", request=row["id"], group=index, bytes=len(data))
        return event

    def wait_for_layer_load(self, layer_name):
        layer = layer_number(layer_name)
        timer = self.measurement_timer
        waiting = timer is not None and any(
            self.loads.get((row["id"], layer)) is not None for row in self.step)
        if waiting:
            timer.begin(layer, "external_kv_wait")
        for row in self.step:
            future = self.loads.get((row["id"], layer))
            if future is not None:
                self._trace("layer_wait", request=row["id"], layer=layer)
                event = future.result()
                torch.cuda.current_stream().wait_event(event)
                self._trace("layer_ready", request=row["id"], layer=layer)
        if waiting:
            timer.end(layer, "external_kv_wait")
        if self.measurement_timer is not None:
            self.measurement_timer.begin(layer, "attention_kv")

    def save_kv_layer(self, layer_name, kv_layer, attn_metadata, **kwargs):
        # Official hook is after attention: close its timer, never enqueue sends.
        layer = layer_number(layer_name)
        if self.measurement_timer is not None:
            self.measurement_timer.end(layer, "attention_kv")

    def kv_write_ready(self, layer_name):
        """Called immediately after reshape_and_cache_flash is enqueued."""
        if getattr(self,"limits",None) and not self.history_enabled:
            from .forward_pool import write_callback
            callback = write_callback.get()
            if callback:
                return callback(layer_number(layer_name))
        if not self.step:
            return
        layer = layer_number(layer_name)
        if layer in self.write_ready_layers:
            raise RuntimeError("本步 KV 写入钩子重复")
        self.write_ready_layers.add(layer)
        if self.measurement_timer is not None:
            self.measurement_timer.end(layer, "kv_ready")
        if self.send_after_forward:
            return
        for row, index, start, end in self.send_groups.get(layer, []):
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream())
            self._trace("group_kv_write_enqueued", request=row["id"], group=index, last_layer=layer)
            self.sends.append(self.sender.submit(self._save_group, row, index, start, end, event,
                                                 time.perf_counter()))

    def _save_group(self, row, index, start, end, ready, enqueued_at=None, *, job=None, submitted_ns=None):
        if self.limits:
            return self._channel(self.tx, self._send, row, index, start, end,
                                 submitted_ns or time.monotonic_ns(), ready, enqueued_at, job)
        stream = self.export_stream if job else self.send_stream
        return self._send(row, index, start, end, stream, {}, ready, enqueued_at, job)

    def _send(self, row, index, start, end, stream, fields, ready, enqueued_at, job):
        started = time.perf_counter()
        target = row["save"]
        size = sum(2 * (target["token_count"] - target["token_start"]) * self._flat(self.caches[layer]).shape[-1]
                   * self.caches[layer].element_size() for layer in range(start, end))
        if size > self.max_bytes:
            raise ValueError("实际 KV 组超过 max_group_bytes，禁止静默拆分")
        if "group_bytes" in target and size != target["group_bytes"][index]:
            raise ValueError("历史 KV 组字节数与规划不符")
        fields["gather_ns"] = time.monotonic_ns()
        tensors, staged = {}, []
        try:
            with torch.cuda.device(self.device), torch.cuda.stream(stream):
                stream.wait_event(ready)
                if self.measurement_path:
                    copy_start = torch.cuda.Event(enable_timing=True)
                    copy_start.record(stream)
                slots = self._slots(row, target["token_count"])[target["token_start"]:]
                for layer in range(start, end):
                    gathered = self._flat(self.caches[layer]).index_select(1, slots)
                    host = torch.empty(gathered.shape, dtype=gathered.dtype, pin_memory=True)
                    host.copy_(gathered, non_blocking=True)
                    tensors[f"layer{layer}"] = host
                    staged.append(gathered)
                copied = torch.cuda.Event(enable_timing=bool(self.measurement_path))
                copied.record(stream)
            copied.synchronize()
        except BaseException:
            # A failed gather can already have queued kernels that reference the pages.
            stream.synchronize()
            raise
        read_ns = time.monotonic_ns()
        if job:
            job.check()
        size = sum(x.numel() * x.element_size() for x in tensors.values())
        if size > self.max_bytes:
            raise ValueError("实际 KV 组超过 max_group_bytes，禁止静默拆分")
        self._trace("send_start", request=row["id"], group=index, bytes=size)
        serialization_started = time.perf_counter()
        payload = save_tensors(tensors)
        fields.update(gpu_read_ns=read_ns, raw_bytes=size, wire_bytes=len(payload),
                       serialized_ns=time.monotonic_ns())
        serialized = time.perf_counter()
        self.client.put(object_key(target, self.rank, index), payload)
        fields["published_ns"] = time.monotonic_ns()
        if "published" in row:
            row["published"][index] = fields["published_ns"]
        if job:
            job.published(index, read_ns, size)
        if self.history_enabled and self.timeline_path:
            record_worker(self.timeline_path, self.rank, row, "history_published",
                          time_ns=time.monotonic_ns(), group=index, gpu_read_ns=read_ns,
                          raw_bytes=size, wire_bytes=len(payload))
        finished = time.perf_counter()
        if self.measurement_path:
            self._measure_transfer(row, target, index, start, end, "send",
                                   raw_kv_bytes=size, wire_bytes=len(payload),
                                   background_queue_seconds=(started - enqueued_at
                                                             if enqueued_at is not None else None),
                                   gather_d2h_stream_seconds=copy_start.elapsed_time(copied) / 1000,
                                   serialize_seconds=serialized - serialization_started,
                                   http_put_seconds=finished - serialized,
                                   send_worker_seconds=finished - started,
                                   ready_hook_to_published_seconds=(finished - enqueued_at
                                                                   if enqueued_at is not None else None))
        self._trace("send_done", request=row["id"], group=index, bytes=size)

    def wait_for_save(self):
        # vLLM calls this after model forward. Gate D2H as well as HTTP upload
        # on an event after the entire forward, including last-layer attention/MLP.
        if self.send_after_forward and any(row["save"] for row in self.step):
            if self.write_ready_layers != set(range(self.layers)):
                raise RuntimeError("整前向 baseline 缺少层 KV 写入钩子")
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream())
            self._trace("forward_save_gate_enqueued")
            for groups in self.send_groups.values():
                for row, index, start, end in groups:
                    self.sends.append(self.sender.submit(
                        self._save_group, row, index, start, end, ready, time.perf_counter()))
        error = None
        # 即使某个组失败也等所有后台操作退出，防止页被提前释放。
        for future in [*set(self.loads.values()), *self.sends]:
            try:
                future.result()
            except BaseException as exc:
                error = error or exc
        if error:
            raise error
        for row in self.step:
            target = row["save"]
            if target:
                if self.timeline_path and "first_compute_ns" in row:
                    record_worker(self.timeline_path, self.rank, row, "first_compute",
                                  time_ns=row["first_compute_ns"])
                expected = len(target["ranges"])
                if len(self.sends) != expected:  # 当前 max_num_seqs=1
                    raise RuntimeError("未执行全部层保存钩子")
                self.client.put_json(ready_key(target, self.rank), target)
        self._trace("forward_transfer_complete")

    def get_finished(self, finished_req_ids):
        """LRU 淘汰完成后通知 scheduler；仍被会话持有的页不能释放。"""
        released = self.history_index.drain_released() if self.history_index else set()
        return released or None, None

    def history_rpc(self, operation, payload):
        """worker 控制入口；只查询或导出已经保留的 GPU KV。"""
        if self.history_index is None:
            raise RuntimeError("此服务没有启用 D 显存历史缓存")
        if operation == "capacity":
            return {"max_blocks": self.history_index.max_blocks,
                    "used_blocks": self.history_index.used_blocks,
                    "block_size": self.block_size}
        if operation == "describe":
            return self.history_index.describe(payload["session_id"])
        if operation == "clear":
            if self.exports.jobs:
                raise RuntimeError("history exports still registered")
            self.history_index.clear()
            return {"used_blocks": self.history_index.used_blocks}
        if operation in {"export_status", "export_cancel", "export_release"}:
            return self.exports.control(operation, payload["handle"])
        if operation not in {"export", "export_submit"}:
            raise ValueError("不支持的历史缓存操作")
        desc = payload["descriptor"]
        session, turn = payload["session_id"], payload["turn_index"]
        row = self.history_index.lookup(session, turn, desc)
        self._validate(desc, row["token_ids"])
        if desc["token_start"] or desc["token_count"] % self.block_size:
            raise ValueError("历史导出必须从第一个 token 开始且按页对齐")
        export_row = {**row, "save": desc, "measurement": payload.get("measurement", {})}
        if self.timeline_path:
            record_worker(self.timeline_path, self.rank, export_row, "history_submit",
                          time_ns=time.monotonic_ns())
        if operation == "export":  # original serialized control for A/B
            for index, (start, end) in enumerate(desc["ranges"]):
                self.sender.submit(self._save_group, export_row, index, start, end,
                                   row["source_ready"]).result()
            self.client.put_json(ready_key(desc, self.rank), desc)
            return desc
        if len(desc["group_bytes"]) != len(desc["ranges"]):
            raise ValueError("missing history group byte counts")

        def send(source, job):
            with torch.cuda.device(self.device), torch.inference_mode():
                for index, (start, end) in enumerate(desc["ranges"]):
                    job.check()
                    self._save_group(export_row, index, start, end, source["source_ready"], job=job)
                job.check()
                self.client.put_json(ready_key(desc, self.rank), desc)

        return self.exports.submit(session, turn, desc, send)

    def shutdown(self):
        if self.role == KVConnectorRole.WORKER:
            if self.adapter:
                self.adapter.shutdown()
            if self.exports:
                self.exports.shutdown()
            self.sender.shutdown(wait=True, cancel_futures=False)
            self.receiver.shutdown(wait=True, cancel_futures=False)
