"""请求入口的连续层分组：发送就绪时间与计算/通信重叠模型。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from itertools import accumulate
from typing import Sequence

from ..scheduler import CostModel, Request, RequestKind


@dataclass(frozen=True)
class LayerGroup:
    """左闭右开的层区间及该 TP rank 的预计传输量。"""

    start: int
    end: int
    byte_size: int
    transfer_seconds: float


@dataclass(frozen=True)
class TaskLayerPlan:
    """一个请求的双向分组；在执行前生成，执行中不修改。"""

    request_id: str
    p_to_d: tuple[LayerGroup, ...]
    d_to_p: tuple[LayerGroup, ...]
    estimated_prefill_finish: float
    estimated_reprefill_finish: float
    # 从层入口到 paged KV 写入就绪的预测；实际发送由 CUDA event 控制。
    kv_ready_seconds: float | None = None

    # 入口计算一次，调度与执行复用；不含通信、排队和 D decode。
    layer_compute_seconds: tuple[float, ...] = ()

    @property
    def compute_total_seconds(self) -> float:
        return sum(self.layer_compute_seconds)

    def to_dict(self) -> dict:
        """供 CLI 输出或 JSON 记录使用。"""
        return asdict(self)


def group_task_layers(
    request_id: str, *, new_tokens: int, history_tokens: int,
    d_model: int, d_ff: int, num_layers: int,
    projection_coeff: float, linear_coeff: float,
    attention_coeff: float, history_coeff: float,
    num_kv_heads: int, head_dim: int, bytes_per_element: int,
    tensor_parallel_size: int,
    bandwidth_bytes_per_second: float, launch_seconds: float,
    layer_fixed_seconds: float = 0.0,
    calibration_points: tuple[tuple[int, float], ...] = (),
    calibration_regimes=(),
    kv_ready_intercept_seconds: float | None = None,
    kv_ready_seconds_per_token: float | None = None,
    kv_ready_calibration_points: tuple[tuple[int, int, float], ...] = (),
    layer_compute_weights: Sequence[float] | None = None,
    strategy: str = "placeholder", max_group_bytes: int = 64 * 1024 * 1024,
    p_to_d_ranges=None, d_to_p_ranges=None,
    request_kind: RequestKind | None = None,
    reprefill_strategy: str | None = None,
    defer_grouping: bool = False,
    precomputed_compute_seconds: Sequence[float] | None = None,
) -> TaskLayerPlan:
    """依赖耗时公式参数的任务分组入口，后续实验算法主要替换此函数。

    L/H 为新增/历史 token 数；d_model/d_ff/num_layers 来自模型配置。
    四个 coeff 与调度器共用同一组实测系数，使用 CostModel 计算单层 gamma，
    不在此复制公式。num_kv_heads/head_dim/dtype 字节数/TP 决定每层 KV 大小。
    bandwidth 单位为 byte/s，launch 为每组启动秒数（传输式 alpha + beta*bytes，
    beta = 1 / bandwidth）；不与计算公式的系数混用。

    layer_fixed_seconds 是论文 phi0 对应的单层固定开销，进入 CostModel 的
    计算时间。kv_ready_intercept_seconds 与 kv_ready_seconds_per_token 为论文
    KV 就绪模型，需一起填写；kappa = phi0 + phi1*L 用于组尾 KV 就绪预测。
    defer_grouping 在入队前仅保存计算向量，SJF 出队后复用该向量确定边界。
    layer_compute_weights 是逐层相对权重，None 表示同构层等权。
    """
    dimensions = (d_model, d_ff, num_layers, num_kv_heads, head_dim,
                  bytes_per_element, tensor_parallel_size, new_tokens, max_group_bytes)
    if any(type(value) is not int or value <= 0 for value in dimensions):
        raise ValueError("模型维度、L、TP、元素字节数及组容量必须为正整数")
    if type(history_tokens) is not int or history_tokens < 0:
        raise ValueError("H 必须是非负整数")
    if num_kv_heads % tensor_parallel_size:
        raise ValueError("KV heads 必须能被 TP 整除")
    coefficients = (projection_coeff, linear_coeff, attention_coeff, history_coeff)
    if any(not math.isfinite(value) or value < 0 for value in coefficients):
        raise ValueError("耗时公式系数必须为非负有限数")
    cost_model = CostModel(d_model, d_ff, *coefficients, num_layers=num_layers,
                           layer_fixed_seconds=layer_fixed_seconds,
                           calibration_points=calibration_points,
                           calibration_regimes=tuple(calibration_regimes))
    kind = RequestKind(request_kind) if request_kind is not None else (
        RequestKind.REPREFILL if history_tokens else RequestKind.PREFILL)
    if kind == RequestKind.PREFILL and history_tokens:
        raise ValueError("Prefill 的 history_tokens 必须为 0")
    request = Request(request_id, kind, new_tokens, history_tokens)
    weights = [1.0] * num_layers if layer_compute_weights is None else list(layer_compute_weights)
    if len(weights) != num_layers or any(not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError("layer_compute_weights 必须逐层给出正有限权重")
    total_weight = sum(weights)
    if not math.isfinite(total_weight):
        raise ValueError("耗时或权重溢出，请检查参数")
    if precomputed_compute_seconds is None:
        gamma = cost_model.estimate_layer(request)
        compute = [gamma * num_layers * (weight / total_weight) for weight in weights]
    else:
        compute = list(precomputed_compute_seconds)
    if len(compute) != num_layers or any(not math.isfinite(t) or t < 0 for t in compute):
        raise ValueError("缓存的逐层计算时间必须为等长的非负有限向量")
    phi0, phi1 = kv_ready_intercept_seconds, kv_ready_seconds_per_token
    if (phi0 is None) != (phi1 is None):
        raise ValueError("phi0/phi1 必须一起填写，未测量时均为 null")
    kappa = None
    if phi0 is not None:
        if any(not math.isfinite(value) or value < 0 for value in (phi0, phi1)):
            raise ValueError("phi0/phi1 必须为非负有限数")
        kappa = phi0 + phi1 * new_tokens
        if not math.isfinite(kappa) or not 0 < kappa <= min(compute):
            raise ValueError("kappa(L) 必须大于 0 且不超过任一层的计算时间")
    if kv_ready_calibration_points:
        for point in kv_ready_calibration_points:
            if (len(point) != 3 or type(point[0]) is not int or type(point[1]) is not int
                    or point[0] <= 0 or point[1] < 0 or not math.isfinite(point[2])
                    or point[2] <= 0):
                raise ValueError("kv_ready_calibration_points 必须为 (L,H,seconds)")
        exact = {(l, h): seconds for l, h, seconds in kv_ready_calibration_points}
        if len(exact) != len(kv_ready_calibration_points):
            raise ValueError("kv_ready_calibration_points 不允许重复的 (L,H)")
        # Never apply an H=0 calibration to an unmeasured history length.
        # Interpolation avoids the nearest-neighbour steps at unseen L.
        points = sorted((l, seconds) for (l, h), seconds in exact.items()
                        if h == history_tokens)
        if points and points[0][0] <= new_tokens <= points[-1][0]:
            kappa = exact.get((new_tokens, history_tokens))
            if kappa is None:
                for (left, lt), (right, rt) in zip(points, points[1:]):
                    if left < new_tokens < right:
                        kappa = lt + (rt - lt) * (new_tokens - left) / (right - left)
                        break
        # Outside the measured L/H domain retain the configured linear model,
        # or None (the planner's conservative layer-completion fallback).
        if kappa is not None and (not math.isfinite(kappa) or not 0 < kappa <= min(compute)):
            raise ValueError("校准 kappa 必须大于 0 且不超过任一层的计算时间")
    if strategy not in {"prefill_pipeline", "placeholder", "auto"}:
        raise ValueError("grouping.strategy 只支持 prefill_pipeline、placeholder 或 auto")
    selected = strategy
    if kind == RequestKind.REPREFILL:
        selected = reprefill_strategy or ("reprefill_pipeline" if strategy == "prefill_pipeline" else strategy)
        if selected not in {"reprefill_pipeline", "placeholder", "auto"}:
            raise ValueError("reprefill_strategy 只支持 reprefill_pipeline、placeholder 或 auto")
    if defer_grouping:
        return TaskLayerPlan(request_id, (), (), sum(compute), sum(compute), kappa, tuple(compute))
    per_token = 2 * (num_kv_heads // tensor_parallel_size) * head_dim * bytes_per_element
    if selected == "prefill_pipeline":
        from ..impl.prefill_pipeline import plan_prefill_pipeline
        return plan_prefill_pipeline(
            request_id, compute_seconds=compute, output_bytes=[new_tokens * per_token] * num_layers,
            bandwidth_bytes_per_second=bandwidth_bytes_per_second, launch_seconds=launch_seconds,
            kv_ready_seconds=kappa, max_group_bytes=max_group_bytes, p_to_d_ranges=p_to_d_ranges)
    if selected == "reprefill_pipeline":
        from ..impl.reprefill_pipeline import plan_reprefill_pipeline
        return plan_reprefill_pipeline(
            request_id, compute_seconds=compute, output_bytes=[new_tokens * per_token] * num_layers,
            history_bytes=[history_tokens * per_token] * num_layers,
            bandwidth_bytes_per_second=bandwidth_bytes_per_second, launch_seconds=launch_seconds,
            kv_ready_seconds=kappa, max_group_bytes=max_group_bytes,
            p_to_d_ranges=p_to_d_ranges, d_to_p_ranges=d_to_p_ranges)
    strategy = selected
    default_ranges = [[i, i + 1] for i in range(num_layers)] if strategy == "placeholder" else None
    plan = plan_task_layers(
        request_id, compute_seconds=compute,
        output_bytes=[new_tokens * per_token] * num_layers,
        history_bytes=[history_tokens * per_token] * num_layers,
        bandwidth_bytes_per_second=bandwidth_bytes_per_second, launch_seconds=launch_seconds,
        max_group_bytes=max_group_bytes,
        p_to_d_ranges=p_to_d_ranges if p_to_d_ranges is not None else default_ranges,
        d_to_p_ranges=d_to_p_ranges if d_to_p_ranges is not None else default_ranges,
        p_kv_ready_seconds=kappa,
    )
    return TaskLayerPlan(plan.request_id, plan.p_to_d, plan.d_to_p,
                         plan.estimated_prefill_finish, plan.estimated_reprefill_finish, kappa,
                         plan.layer_compute_seconds)


def validate_ranges(ranges: Sequence[Sequence[int]], layers: int) -> tuple[tuple[int, int], ...]:
    """拒绝重叠、遗漏、逆序或越界的分组。"""
    cursor = 0
    result = []
    for pair in ranges:
        if len(pair) != 2 or any(type(x) is not int for x in pair):
            raise ValueError("每组必须是两个整数 [start, end]")
        start, end = pair
        if start != cursor or not start < end <= layers:
            raise ValueError("层分组必须从 0 开始连续、无重叠地覆盖全部层")
        result.append((start, end))
        cursor = end
    if cursor != layers:
        raise ValueError("层分组未覆盖全部层")
    return tuple(result)


def _partition(compute, sizes, bandwidth, latency, max_bytes, receive, manual,
               ready_seconds=None):
    """DP：发送端按组就绪时间排队；接收端按组到达时间推进计算。"""
    n = len(compute)
    cp = [0.0, *accumulate(compute)]
    bp = [0, *accumulate(sizes)]

    def duration(i, j):
        return latency + (bp[j] - bp[i]) / bandwidth

    def finish(ranges):
        wire, done = 0.0, 0.0
        for i, j in ranges:
            if receive:
                wire += duration(i, j)
                done = max(done, wire) + cp[j] - cp[i]
            else:
                ready = cp[j] if ready_seconds is None else (
                    cp[j] - compute[j - 1] + ready_seconds)
                wire = max(wire, ready) + duration(i, j)
                done = max(cp[-1], wire)
        return done

    if manual is not None:
        ranges = validate_ranges(manual, n)
        if any(bp[j] - bp[i] > max_bytes for i, j in ranges):
            raise ValueError("手工分组超过 max_group_bytes")
    elif receive:
        # 对固定前缀和组数，累计传输时间已确定；只保留最早计算完成状态。
        dp = {(0, 0): (0.0, ())}
        for j in range(1, n + 1):
            for k in range(1, j + 1):
                candidates = []
                for i in range(k - 1, j):
                    prev = dp.get((i, k - 1))
                    if prev is not None and bp[j] - bp[i] <= max_bytes:
                        arrival = bp[j] / bandwidth + k * latency
                        candidates.append((max(prev[0], arrival) + cp[j] - cp[i],
                                           prev[1] + ((i, j),)))
                if candidates:
                    dp[j, k] = min(candidates)
        choices = [value for (j, _), value in dp.items() if j == n]
        if not choices:
            raise ValueError("单层 KV 已超过 max_group_bytes")
        ranges = min(choices)[1]
    else:
        dp = [(0.0, ())]
        for j in range(1, n + 1):
            candidates = [
                (max(dp[i][0], cp[j] if ready_seconds is None else
                     cp[j] - compute[j - 1] + ready_seconds) + duration(i, j),
                 dp[i][1] + ((i, j),))
                for i in range(j) if bp[j] - bp[i] <= max_bytes and math.isfinite(dp[i][0])
            ]
            dp.append(min(candidates) if candidates else (math.inf, ()))
        if not math.isfinite(dp[n][0]):
            raise ValueError("单层 KV 已超过 max_group_bytes")
        ranges = dp[n][1]
    groups = tuple(LayerGroup(i, j, bp[j] - bp[i], duration(i, j)) for i, j in ranges)
    return groups, finish(ranges)


def plan_task_layers(
    request_id: str, *, compute_seconds: Sequence[float],
    output_bytes: Sequence[int], history_bytes: Sequence[int],
    bandwidth_bytes_per_second: float, launch_seconds: float,
    max_group_bytes: int = 64 * 1024 * 1024,
    p_to_d_ranges=None, d_to_p_ranges=None,
    p_kv_ready_seconds: float | None = None,
) -> TaskLayerPlan:
    """入口分组函数：返回该任务完整的 P→D、D→P 层调度计划。

    bandwidth/launch 应包含实际 TCP、序列化及拷贝成本；估计不保证完全隐藏通信。
    出站模型最小化最后一组发送完成时间；入站模型最小化最后一层计算完成时间。
    """
    n = len(compute_seconds)
    if not n or len(output_bytes) != n or len(history_bytes) != n:
        raise ValueError("计算耗时与双向字节数必须对应同样数量的层")
    if any(not math.isfinite(x) or x < 0 for x in compute_seconds):
        raise ValueError("层计算耗时必须为非负有限数")
    if any(type(x) is not int or x < 0 for x in [*output_bytes, *history_bytes]):
        raise ValueError("层 KV 字节数必须为非负整数")
    if not math.isfinite(bandwidth_bytes_per_second) or bandwidth_bytes_per_second <= 0:
        raise ValueError("带宽必须为正有限数")
    if not math.isfinite(launch_seconds) or launch_seconds < 0 or max_group_bytes <= 0:
        raise ValueError("传输启动耗时或分组大小不合法")
    outgoing, out_end = _partition(compute_seconds, output_bytes,
                                  bandwidth_bytes_per_second, launch_seconds,
                                  max_group_bytes, False, p_to_d_ranges,
                                  p_kv_ready_seconds)
    incoming, in_end = (), sum(compute_seconds)
    if any(history_bytes):
        incoming, in_end = _partition(compute_seconds, history_bytes,
                                     bandwidth_bytes_per_second, launch_seconds,
                                     max_group_bytes, True, d_to_p_ranges)
    return TaskLayerPlan(request_id, outgoing, incoming, out_end, in_end,
                         p_kv_ready_seconds, tuple(compute_seconds))
