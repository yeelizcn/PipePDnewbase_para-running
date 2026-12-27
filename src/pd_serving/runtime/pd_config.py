"""真实服务配置、模型身份校验与入口分组的统一构造。"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import re
from uuid import uuid4
from pathlib import Path
from urllib.parse import urlparse

import yaml

from ..impl.kv_transport import KVHTTPClient, PROTOCOL
from .layer_planner import group_task_layers

VLLM_VERSION = "0.11.0"


class PDConfig:
    """所有节点使用同一份模型/分组配置；URL 与 token 文件按部署填写。"""

    def __init__(self, path: str | Path, model_path: str | Path):
        self.path = Path(path).resolve()
        self.data = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        # Keep the old single-endpoint spelling working while exposing a
        # replica list for data-parallel D deployments.
        if "d_endpoints" not in self.data:
            if "d_endpoint" not in self.data:
                raise ValueError("需要配置 d_endpoints 或 d_endpoint")
            self.data["d_endpoints"] = [self.data["d_endpoint"]]
        elif not isinstance(self.data["d_endpoints"], list) or not self.data["d_endpoints"]:
            raise ValueError("d_endpoints 必须是非空列表")
        self.data["d_endpoint"] = self.data["d_endpoints"][0]
        self.model = yaml.safe_load(Path(model_path).read_text(encoding="utf-8"))["model"]
        self.experiment_id = uuid4().hex
        if self.data.get("history_export_mode", "async") not in ("async", "locked"):
            raise ValueError("history_export_mode must be async or locked")
        for key in ("read_only_history", "prepare_reference_history"):
            if type(self.data.get(key, False)) is not bool:
                raise ValueError(f"{key} must be boolean")
        if self.data.get("prepare_reference_history") and not self.data.get("read_only_history"):
            raise ValueError("prepare_reference_history requires read_only_history")
        if self.data.get("timeline_path") and not isinstance(self.data["timeline_path"], str):
            raise ValueError("timeline_path must be a file prefix")
        if type(self.data.get("grouping", {}).get("send_after_forward", False)) is not bool:
            raise ValueError("grouping.send_after_forward 必须是布尔值")
        measurement = self.data.get("measurement", {})
        if type(measurement.get("enabled", False)) is not bool:
            raise ValueError("measurement.enabled 必须是布尔值")
        if (type(measurement.get("warmup_requests", 3)) is not int
                or measurement.get("warmup_requests", 3) < 0):
            raise ValueError("measurement.warmup_requests 必须为非负整数")
        if measurement.get("enabled") and not measurement.get("path"):
            raise ValueError("启用计时需要 measurement.path")
        from .limits import limits
        self.limits = limits(self.data)
        self.cancel_requests = set()
        self.tp = int(self.data["tensor_parallel_size"])
        self.layers = int(self.model["num_layers"])
        self.block = int(self.data.get("block_size", 16))
        if self.tp <= 0 or self.block != 16:
            raise ValueError("TP 必须为正，当前实现要求 block_size=16")
        heads = int(self.model["num_kv_heads"])
        if heads % self.tp:
            raise ValueError("当前要求 num_kv_heads 可被 TP 整除，P/D TP 相同")
        if self.model["dtype"] not in {"float16", "bfloat16"}:
            raise ValueError("当前 KV 传输只支持 float16/bfloat16")
        signature = {key: self.model[key] for key in (
            "name", "revision", "dtype", "num_layers", "num_kv_heads", "head_dim", "d_model")}
        signature.update(tp=self.tp, block=self.block, vllm=VLLM_VERSION, layout="FLASH_ATTN-NHD", protocol=PROTOCOL, ready_hook="paged-write-v3")
        self.fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        self.served_model = "qwen-pd-" + self.fingerprint[:16]
        self.timeout = float(self.data.get("timeout_seconds", 180))
        self.max_model_len = int(self.data.get("max_model_len", 8192))
        self.max_output_tokens = int(self.data.get("max_output_tokens", 128))
        if type(self.data.get("history_max_tokens", 8192)) is not int or self.data.get("history_max_tokens", 8192) < self.block:
            raise ValueError("history_max_tokens 必须为不小于 block_size 的整数")
        if not 0 < self.max_output_tokens < self.max_model_len:
            raise ValueError("max_output_tokens 必须为正且小于 max_model_len")
        if not self.data["p_endpoints"]:
            raise ValueError("至少需要一个 P endpoint")
        seen_gpus, seen_urls = set(), set()
        for endpoint in self.data["p_endpoints"]:
            ids = endpoint["gpu_ids"]
            if (len(ids) != self.tp or any(type(i) is not int or i < 0 for i in ids)
                    or len(set(ids)) != len(ids) or seen_gpus.intersection(ids)
                    or endpoint["url"] in seen_urls):
                raise ValueError("P endpoint 的 GPU 组必须独占、大小等于 TP、地址不重复")
            seen_gpus.update(ids)
            seen_urls.add(endpoint["url"])
        d_urls = set()
        seen_d_gpus = set()
        for endpoint in self.data["d_endpoints"]:
            if len(endpoint["gpu_ids"]) != self.tp:
                raise ValueError("每个 D 副本的 GPU 数必须等于 tensor_parallel_size")
            d_ids = endpoint["gpu_ids"]
            if (len(set(d_ids)) != len(d_ids)
                    or any(type(i) is not int or i < 0 for i in d_ids)
                    or seen_d_gpus.intersection(d_ids)
                    or endpoint["url"] in d_urls):
                raise ValueError("D 副本 GPU ID 必须不同且地址不能重复")
            d_urls.add(endpoint["url"])
            seen_d_gpus.update(d_ids)
        for endpoint in [*self.data["p_endpoints"], *self.data["d_endpoints"]]:
            url = urlparse(endpoint["url"])
            if url.scheme not in {"http", "https"} or not url.hostname or not url.port:
                raise ValueError("P/D URL 必须包含协议、主机和端口")

    def require_deployable(self):
        """真实运行前拒绝示例地址、可变模型版本和缺失凭据。"""
        if not re.fullmatch(r"[0-9a-f]{40}", str(self.model["revision"])):
            raise ValueError("真实 P/D 请把 model.yaml 的 revision 固定为同一个 40 位模型 commit")
        urls = [x["url"] for x in self.data["p_endpoints"]]
        urls += [x["url"] for x in self.data["d_endpoints"]]
        urls += [self.data["store_url"]]
        if any("P_SERVER" in url or "D_SERVER" in url for url in urls):
            raise ValueError("请在 pd.local.yaml 中填写真实 P/D 与 KV 服务地址")
        if not self.token():
            raise ValueError("token_file 不能为空")

    def token(self) -> str:
        path = Path(self.data["token_file"])
        if not path.is_absolute():
            path = self.path.parent / path
        return path.read_text(encoding="utf-8").strip()

    def token_path(self) -> str:
        path = Path(self.data["token_file"])
        return str(path if path.is_absolute() else (self.path.parent / path).resolve())

    def store(self):
        return KVHTTPClient(self.data["store_url"], self.token(), self.timeout)

    def plan_request(self, request, cost_model, *, require_token_ids=True, defer_grouping=False):
        """接线入口：把共享耗时系数、模型参数、待测分组参数传给 group_task_layers。

        返回带 layer_plan 的 Request，不启动网络或模型；公式系数直接使用
        调度器的 cost_model，避免调度和分组维护两套互不一致的数值。
        """
        if require_token_ids and not request.token_ids:
            raise ValueError("真实模式需要准确 token_ids，不能用估计长度代替")
        tokens = request.token_ids
        if require_token_ids and any(type(i) is not int or i < 0 for i in tokens):
            raise ValueError("token_ids 必须为非负整数")
        if require_token_ids and request.new_tokens + request.history_tokens != len(tokens):
            raise ValueError("L+H 必须等于真实 token_ids 长度")
        if require_token_ids and len(tokens) + request.output_budget(self.max_output_tokens) > self.max_model_len:
            raise ValueError("prompt + max_output_tokens 超过 max_model_len")
        if require_token_ids and request.history_tokens % self.block:
            raise ValueError("H 必须是已缓存的完整页前缀；未缓存尾部计入 L")
        cfg = self.data["grouping"]
        if (cost_model.d_model, cost_model.d_ff, cost_model.num_layers) != (
                int(self.model["d_model"]), int(self.model["d_ff"]), self.layers):
            raise ValueError("分组与调度的 d_model/d_ff/num_layers 必须使用同一模型配置")
        if request.layer_plan is not None:
            if (request.layer_plan.request_id != request.request_id
                    or len(request.layer_plan.layer_compute_seconds) != self.layers):
                raise ValueError("缓存计划必须属于当前请求并覆盖模型全部层")
            if request.layer_plan.p_to_d:
                return request
        plan = group_task_layers(
            request.request_id, new_tokens=request.new_tokens, history_tokens=request.history_tokens,
            d_model=cost_model.d_model, d_ff=cost_model.d_ff, num_layers=cost_model.num_layers,
            projection_coeff=cost_model.projection_coeff, linear_coeff=cost_model.linear_coeff,
            attention_coeff=cost_model.attention_coeff, history_coeff=cost_model.history_coeff,
            num_kv_heads=int(self.model["num_kv_heads"]), head_dim=int(self.model["head_dim"]),
            bytes_per_element=2, tensor_parallel_size=self.tp,  # 当前仅支持 fp16/bf16
            bandwidth_bytes_per_second=float(cfg["bandwidth_bytes_per_second"]),
            launch_seconds=float(cfg["launch_seconds"]),
            layer_fixed_seconds=cost_model.layer_fixed_seconds,
            calibration_points=cost_model.calibration_points,
            calibration_regimes=cost_model.calibration_regimes,
            kv_ready_intercept_seconds=cfg.get("kv_ready_intercept_seconds"),
            kv_ready_seconds_per_token=cfg.get("kv_ready_seconds_per_token"),
            kv_ready_calibration_points=tuple(
                tuple(point) for point in cfg.get("kv_ready_calibration_points", ())),
            layer_compute_weights=cfg.get("layer_compute_weights"),
            strategy=cfg.get("strategy", "placeholder"),
            max_group_bytes=int(cfg["max_group_bytes"]),
            p_to_d_ranges=cfg.get("p_to_d_ranges"),
            d_to_p_ranges=cfg.get("d_to_p_ranges"),
            request_kind=request.kind,
            reprefill_strategy=cfg.get("reprefill_strategy"),
            defer_grouping=defer_grouping,
            precomputed_compute_seconds=(request.layer_plan.layer_compute_seconds
                                         if request.layer_plan is not None else None),
        )
        return replace(request, layer_plan=plan)

    def connector_config(self, role="p"):
        return {
            "kv_connector": "GroupedKVConnector", "kv_role": "kv_both",
            "kv_connector_module_path": "pd_serving.impl.grouped_vllm_connector",
            "kv_connector_extra_config": {
                "limits": self.limits, "store_url": self.data["store_url"], "token_file": self.token_path(),
                "fingerprint": self.fingerprint, "timeout_seconds": self.timeout,
                "max_group_bytes": self.data["grouping"]["max_group_bytes"],
                "send_after_forward": (role == "p" and self.data["grouping"].get("send_after_forward", False)),
                "trace_path": self.data.get("trace_path"),
                "timeline_path": self.data.get("timeline_path"),
                "retain_history": role == "d",
                "history_max_tokens": self.data.get("history_max_tokens", 8192),
                "measurement_path": (self.data.get("measurement", {}).get("path")
                                     if self.data.get("measurement", {}).get("enabled") else None),
                "measurement_warmup_requests": self.data.get("measurement", {}).get("warmup_requests", 3),
            },
        }
