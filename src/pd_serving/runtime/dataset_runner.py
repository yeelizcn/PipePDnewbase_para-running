"""整批请求统一入队，按负载分配互斥 GPU 组，并发消费两个队列。"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable
from uuid import uuid4

from ..input import RequestInput, build_request
from ..interfaces import PClusterWorker, PrefillOutput, execute_d_stage, execute_p_stage
from ..scheduler import Allocation, Request, RequestKind, SchedulerPlan, build_plan
from .engine import PDServingEngine
from .timeline import current, merge_workers, throughput


@dataclass(frozen=True, slots=True)
class WorkerBinding:
    """单个模型副本的队列类型和独占 P GPU 标识。"""

    kind: RequestKind
    gpu_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RequestTiming:
    """同一批次时钟下的阶段时间；P 时间包括 RPC，不等同 GPU kernel 耗时。"""

    estimated_seconds: float
    arrival_at: float
    dispatched_at: float
    p_started_at: float
    p_finished_at: float
    completed_at: float
    gpu_ids: tuple[int, ...] = ()
    p_stage_finished_at: float | None = None
    d_started_at: float | None = None
    d_finished_at: float | None = None
    events: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DatasetRunResult:
    """保存一次数据集运行结果。"""

    completed: tuple[PrefillOutput, ...]
    submitted: int
    plan: SchedulerPlan
    bindings: tuple[WorkerBinding, ...]
    timings: dict[str, RequestTiming] = field(default_factory=dict)
    summary: dict = field(default_factory=dict)


WorkerFactory = Callable[[RequestKind, tuple[int, ...]], PClusterWorker]


async def run_dataset(
    engine: PDServingEngine,
    records: list[RequestInput],
    new_tokens: int | Callable[[RequestInput], int],
    start_time: float = 0.0,
    *,
    p_gpu_count: int = 2,
    gpus_per_worker: int = 1,
    worker_factory: WorkerFactory | None = None,
    clock: Callable[[], float] = time.perf_counter,
    request_planner: Callable[[Request], Request] | None = None,
    dispatch_planner: Callable[[Request], Request] | None = None,
    preserve_arrival_times: bool = False,
) -> DatasetRunResult:
    """同时执行两个队列，每组 GPU 对应一个独立 worker 和一个消费协程。

    工厂接收 (请求类型, GPU 标识元组)，由调用方负责把真实 worker 绑定到
    对应设备；本函数不在同一进程内修改 CUDA_VISIBLE_DEVICES。模拟工厂也
    必须返回不同实例。未传工厂只允许复用引擎中唯一的模型副本。
    默认将整批任务视为在 ``start_time`` 同时到达。启用
    ``preserve_arrival_times`` 后，输入记录中的到达时间按相对运行时钟
    加到 ``start_time``，消费者不会提前取走尚未到达的任务。
    request_planner 在分队列、估时和资源分配前调用，只能附加层分组。
    dispatch_planner 在 SJF 出队后、任何传输前完成分组，必须保留缓存计算时间。
    P 完成后独立调度 D decode；最多允许 2×P副本数 个请求在途。
    任一任务失败会取消其余消费协程，异常向调用方传播，不自动重试。
    """
    if engine.batch_running or len(engine.prefill_queue) or len(engine.reprefill_queue):
        raise RuntimeError("批量执行需要空闲且队列为空的引擎")
    if type(p_gpu_count) is not int or p_gpu_count <= 0:
        raise ValueError("p_gpu_count 必须是正整数")
    if type(gpus_per_worker) is not int or gpus_per_worker <= 0 or p_gpu_count % gpus_per_worker:
        raise ValueError("P 卡数必须能被每个 worker 所需卡数整除")
    if not math.isfinite(start_time) or start_time < 0:
        raise ValueError("start_time 必须是非负有限值")
    requests = []
    for record in records:
        token_count = record.new_tokens
        if token_count is None:
            token_count = new_tokens(record) if callable(new_tokens) else new_tokens
        arrival_time = start_time + record.arrival_time if preserve_arrival_times else start_time
        if not math.isfinite(arrival_time) or arrival_time < start_time:
            raise ValueError("arrival_time must be a nonnegative finite offset")
        request = build_request(replace(record, arrival_time=arrival_time), token_count)
        planner = request_planner or engine.request_planner
        if planner is not None:
            request = engine.plan_request(request, planner)
        requests.append(request)

    # 先以模型副本为最小分配单位，再将分组数换算为实际 GPU 数。
    group_count = p_gpu_count // gpus_per_worker
    plan = build_plan(requests, engine.cost_model, group_count)
    if any(not math.isfinite(t) or t <= 0 for t in plan.estimated_seconds.values()):
        raise ValueError("每个请求的估算耗时必须为正有限值，检查耗时模型系数")
    groups = plan.allocation
    plan = replace(plan, allocation=Allocation(
        groups.prefill_gpus * gpus_per_worker,
        groups.reprefill_gpus * gpus_per_worker,
        groups.prefill_estimated_seconds, groups.reprefill_estimated_seconds,
    ))
    bindings = []
    offset = 0
    for kind, count in ((RequestKind.PREFILL, groups.prefill_gpus),
                        (RequestKind.REPREFILL, groups.reprefill_gpus)):
        for _ in range(count):
            bindings.append(WorkerBinding(kind, tuple(range(offset, offset + gpus_per_worker))))
            offset += gpus_per_worker
    if worker_factory is None and len(bindings) > 1:
        raise ValueError("多个 GPU 组需要 worker_factory，不能把同一个 P worker 当成多个模型副本")
    workers = [engine.p_worker if worker_factory is None else worker_factory(b.kind, b.gpu_ids)
               for b in bindings]
    if len({id(worker) for worker in workers}) != len(workers):
        raise ValueError("worker_factory 必须为每组 GPU 返回独立 worker")

    window_id = uuid4().hex
    config = getattr(engine.d_cluster, "config", None)
    if getattr(config,'limits',None):
        from .dispatch_v4 import run
        return await run(engine, requests, workers, bindings, plan, dispatch_planner, clock, start_time, preserve_arrival_times)
    timeline_path = getattr(config, "data", {}).get("timeline_path")
    arrivals = {}
    changed = asyncio.Event()
    arrivals_done = False

    completed: list[PrefillOutput] = []
    timings = {}
    dispatched = {}
    pending_decode = {}
    started = clock()
    # D 积压时施加有界背压，防止临时 KV 随整个批次无限增长。
    in_flight = asyncio.Semaphore(max(1, 2 * len(bindings)))

    def now():
        return start_time + max(0.0, clock() - started)

    async def admit():
        """Record actual ingress independently of busy workers and in-flight limits."""
        nonlocal arrivals_done
        for request in sorted(requests, key=lambda r: r.arrival_time):
            delay = request.arrival_time - now()
            if delay > 0:
                await asyncio.sleep(delay)
            queue = engine.prefill_queue if request.kind == RequestKind.PREFILL else engine.reprefill_queue
            arrivals[request.request_id] = time.monotonic_ns()
            queue.submit(request, plan.estimated_seconds[request.request_id])
            changed.set()
        arrivals_done = True
        changed.set()

    async def decode(request, output, stamps):
        pending_decode.pop(request.request_id)
        try:
            stamps.setdefault("d_start", now())
            result = await execute_d_stage(request, output, engine.d_cluster)
            stamps.setdefault("d_end", now())
            events = stamps["events"]
            events["cleanup_complete_ns"] = time.monotonic_ns()
            if "response_complete_ns" in events:
                events["E2E_ms"] = (events["response_complete_ns"] - events["p_arrival_ns"]) / 1e6
            timings[request.request_id] = RequestTiming(
                plan.estimated_seconds[request.request_id], request.arrival_time,
                stamps["dispatch"], stamps["p_start"], stamps["p_end"], now(), stamps["gpu_ids"],
                stamps.get("p_stage_end"), stamps.get("d_start"), stamps.get("d_end"), events)
            completed.append(result)
        finally:
            in_flight.release()

    async def consume(binding: WorkerBinding, worker: PClusterWorker) -> None:
        """一个副本逐个取任务，队列选择和 pop 在同一事件循环内同步完成。"""
        queue = engine.prefill_queue if binding.kind == RequestKind.PREFILL else engine.reprefill_queue
        while True:
            if not len(queue):
                if arrivals_done:
                    return
                changed.clear()
                await changed.wait()
                continue
            slot_requested = time.monotonic_ns()
            await in_flight.acquire()
            acquired = time.monotonic_ns()
            request = queue.pop_next(now())
            if request is None:
                in_flight.release()
                await asyncio.sleep(0)
                continue
            events = dict(window_id=window_id, experiment_id=getattr(config, "experiment_id", None),
                          session_id=request.session_id, turn_index=request.turn_index,
                          request_id=request.request_id, p_arrival_ns=arrivals[request.request_id],
                          slot_requested_ns=slot_requested, slot_acquired_ns=acquired,
                          dispatched_ns=time.monotonic_ns())
            token = current.set(events)
            stamps = {"dispatch": now(), "gpu_ids": binding.gpu_ids, "events": events}
            try:
                if dispatch_planner is not None:
                    request = engine.finalize_request(request, dispatch_planner)
                dispatched[request.request_id] = request
                class TimedWorker:
                    """记录真实 P RPC 的开始和结束；不包含 D 历史导出时间。"""
                    async def execute_prefill(self, req, history_kv):
                        stamps["p_start"] = now()
                        result = await worker.execute_prefill(req, history_kv)
                        stamps["p_end"] = now()
                        return result

                    def __getattr__(self, name):
                        # Keep optional streaming capabilities visible through
                        # the timing wrapper, without exposing them on fakes.
                        return getattr(worker, name)

                    async def execute_prepared_prefill(self, req, history_kv, bundle):
                        stamps["p_start"] = now()
                        if bundle.transfer_metadata and "namespace" in bundle.transfer_metadata:
                            events.update(namespace=bundle.transfer_metadata["namespace"],
                                          p_to_d_groups=len(bundle.chunks), p_rpc_ns=time.monotonic_ns())
                        result = await worker.execute_prepared_prefill(req, history_kv, bundle)
                        stamps["p_end"] = now()
                        return result

                class TimedD:
                    def __init__(self, request_stamps):
                        self.stamps = request_stamps

                    def __getattr__(self, name):
                        return getattr(engine.d_cluster, name)

                    async def enqueue_streaming_decode(self, req, bundle):
                        self.stamps["d_start"] = now()
                        result = await engine.d_cluster.enqueue_streaming_decode(req, bundle)
                        self.stamps["d_end"] = now()
                        return result

                output = await execute_p_stage(request, TimedWorker(), TimedD(stamps), engine.connector)
                stamps["p_stage_end"] = now()
                # A sibling failure may cancel a TaskGroup child before its
                # coroutine even starts. Keep ownership until decode takes over.
                pending_decode[request.request_id] = (request, output)
                tasks.create_task(decode(request, output, stamps))
            except BaseException:
                in_flight.release()
                raise
            finally:
                current.reset(token)
            # 模拟 worker 也允许其他消费者得到执行机会。
            await asyncio.sleep(0)

    engine.batch_running = True
    try:
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(admit())
            for binding, worker in zip(bindings, workers):
                tasks.create_task(consume(binding, worker))
    except BaseException:
        # TaskGroup 已等待全部消费者退出；失败批次不能污染下一次运行。
        engine.prefill_queue.clear()
        engine.reprefill_queue.clear()
        await asyncio.gather(*(execute_d_stage(req, out, engine.d_cluster)
                               for req, out in pending_decode.values() if out.decode_task is not None),
                             return_exceptions=True)
        raise
    finally:
        engine.batch_running = False
    plan = replace(plan,
                   prefill=tuple(dispatched.get(r.request_id, r) for r in plan.prefill),
                   reprefill=tuple(dispatched.get(r.request_id, r) for r in plan.reprefill))
    if timeline_path:
        merge_workers(timeline_path, window_id, timings, config.tp)
    summary = throughput(timings)
    summary.update(window_id=window_id, replay_wall_seconds=clock() - started,
                   preserve_arrival_times=preserve_arrival_times)
    return DatasetRunResult(tuple(completed), len(records), plan, tuple(bindings), timings, summary)
