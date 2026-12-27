"""真实 P/D 批处理：整批校验、入口分组、分流和调度，再复用计划执行。"""

import asyncio
import time
from dataclasses import replace

from ..input import build_request
from ..scheduler import RequestKind
from ..impl.vllm_p_worker import VLLMPClusterWorker, VLLMPWorkerConfig
from ..impl.vllm_d_endpoint import VLLMDClusterEndpoint
from ..impl.vllm_service import RemoteKVConnector
from .dataset_runner import run_dataset
from .engine import PDServingEngine


def prepare_requests(records, config, cost_model, *, plan_layers=False):
    """整批校验输入；只有 plan-only 离线预览才提前调用分组函数。"""
    if any(not row.token_ids for row in records):
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.model["name"],
                                                  revision=config.model["revision"],
                                                  trust_remote_code=False)
    else:
        tokenizer = None
    planned, prepared = {}, []
    for row in records:
        ids = row.token_ids or tuple(tokenizer.encode(row.prompt, add_special_tokens=False))
        length = len(ids) - row.history_tokens
        if length <= 0 or (row.new_tokens is not None and row.new_tokens != length):
            raise ValueError(f"{row.request_id}: L/H 与精确 prompt 长度不一致")
        data = replace(row, token_ids=ids, new_tokens=length)
        request = build_request(data, length)
        if request.kind == RequestKind.PREFILL and request.history_tokens:
            raise ValueError("真实 prefill 的 H 必须为 0")
        if request.request_id in planned:
            raise ValueError("请求 ID 重复")
        if not request.session_id or type(request.turn_index) is not int or request.turn_index < 0:
            raise ValueError("真实输入需要 session_id 和非负整数 turn_index")
        if (len(ids) + request.output_budget(config.max_output_tokens) > config.max_model_len
                or any(type(i) is not int or i < 0 for i in ids)):
            raise ValueError("输入 token IDs 不合法或 prompt + 输出超过模型上下文长度")
        planned[request.request_id] = config.plan_request(request, cost_model) if plan_layers else request
        prepared.append(data)
    return prepared, planned


async def run_real_dataset(records, config, cost_model, window, planned,
                           *, preserve_arrival_times=False):
    """连接 P/D 服务；失败时传播真实错误，不回退到模拟实现。"""
    config.require_deployable()
    d_cluster = VLLMDClusterEndpoint(config)
    connector = RemoteKVConnector(config)
    workers = {}
    physical_groups = {}
    for index, endpoint in enumerate(config.data["p_endpoints"]):
        ids = tuple(endpoint["gpu_ids"])
        # 调度编号独立于物理设备号，允许使用 GPU 2/3 或非连续 GPU 组。
        logical_ids = tuple(range(index * config.tp, (index + 1) * config.tp))
        physical_groups[logical_ids] = ids
        workers[logical_ids] = VLLMPClusterWorker(VLLMPWorkerConfig(endpoint["url"], ids), config)
    await asyncio.gather(connector.check(), d_cluster.check(),
                         *(worker.client.check() for worker in workers.values()))
    engine = PDServingEngine(cost_model, next(iter(workers.values())), d_cluster, connector, window)

    def factory(kind, gpu_ids):
        if gpu_ids not in workers:
            raise ValueError(f"没有匹配 GPU 组 {gpu_ids} 的已启动 P 服务")
        return workers[gpu_ids]

    def estimate_before_queue(request):
        """只计算一次逐层时间，用于分队列、SJF 和资源分配。"""
        return config.plan_request(request, cost_model, defer_grouping=True)

    def group_after_sjf(request):
        """复用计算向量，先固定双向分组，再开始 D→P/P→D 流水线。"""
        grouped = config.plan_request(request, cost_model)
        planned[request.request_id] = grouped
        return grouped

    started = time.monotonic()
    async with d_cluster.reference_window(planned.values()):
        prepared = time.monotonic()
        result = await run_dataset(engine, records, new_tokens=1,
                                   p_gpu_count=len(workers) * config.tp,
                                   gpus_per_worker=config.tp, worker_factory=factory,
                                   request_planner=estimate_before_queue,
                                   dispatch_planner=group_after_sjf,
                                   preserve_arrival_times=preserve_arrival_times)
    planned.update({r.request_id:r for r in (*result.plan.prefill,*result.plan.reprefill)})
    result.summary.update(history_prepare_seconds=prepared - started,
                          window_wall_seconds=time.monotonic() - started,
                          history_export_mode=config.data.get("history_export_mode", "async"))
    # 结果和测量仍输出配置中的设备标签，而非内部调度编号。
    return replace(result,
                   bindings=tuple(replace(binding, gpu_ids=physical_groups[binding.gpu_ids])
                                  for binding in result.bindings),
                   timings={key: replace(timing, gpu_ids=physical_groups[timing.gpu_ids])
                            for key, timing in result.timings.items()})
