"""re-Prefill 流水线规划：固定 D→P 方案，以其到达时间驱动 P→D 合并。

按《PD传输流水线实现》，D→P 默认每层一组，只有 P→D 做迭代合并。
沿用已确认的一基边界 1 <= k <= N-2；使用 kappa 预测 paged KV 写入就绪。
这是一种收敛的相邻组合并启发式，不声称求得任意输入的全局最优解。
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
import math
from typing import Sequence, TYPE_CHECKING

from ._pipeline_merge import merge_outgoing

if TYPE_CHECKING:
    from ..runtime.layer_planner import TaskLayerPlan


@dataclass(frozen=True)
class _GroupTiming:
    """P→D 当前组的原始层区间及时间线，计算期间可能含历史 KV 等待。"""

    start: int
    end: int
    byte_size: int
    compute_seconds: float
    transfer_seconds: float
    compute_started_at: float
    compute_finished_at: float
    transfer_started_at: float


def plan_reprefill_pipeline(
    request_id: str, *, compute_seconds: Sequence[float],
    output_bytes: Sequence[int], history_bytes: Sequence[int],
    bandwidth_bytes_per_second: float, launch_seconds: float,
    kv_ready_seconds: float | None = None,
    max_group_bytes: int = 64 * 1024 * 1024,
    p_to_d_ranges: Sequence[Sequence[int]] | None = None,
    d_to_p_ranges: Sequence[Sequence[int]] | None = None,
) -> TaskLayerPlan:
    """复用原有 TaskLayerPlan/LayerGroup，不改变物理层号或传输协议。

    所有区间均为零基左闭右开，字节数按每个 TP rank 计算。默认入站每层
    一组、串行传输；原有手工区间仍优先，指定后固定，不参与自动合并。
    对原始层 i：start[i] = max(end[i-1], history_arrival[i])，
    end[i] = start[i] + compute_seconds[i]。没有历史时到达时间均为 0，
    d_to_p 为空，不收取虚构的历史传输启动开销。

    出站组 [i,j) 的就绪时刻是 starts[j-1]+kappa；未标定 kappa 时取
    ends[j-1]。不能用 start[i]+sum(compute[i:j]) 代替，因为会漏掉
    组内等待历史的停顿。每次合并只减少出站逻辑组数，不合并
    D→P 传输、不改变原始层的计算依赖。重新计算组时间线后从头扫描。

    收敛后单独评估一次尾组合并，只有全链路完成时间严格提前才合并。
    estimated_prefill_finish 为 P 计算与 P→D 传输均完成的时刻，
    estimated_reprefill_finish 为 P 计算完成；两者现在均包含入站依赖。
    所以新算法的全链路预计完成时间读取 estimated_prefill_finish。
    kappa 只用于预测，实际发送由 paged KV 写入事件触发。
    """
    from ..runtime.layer_planner import LayerGroup, TaskLayerPlan, validate_ranges

    compute, outgoing_sizes, incoming_sizes = (
        tuple(compute_seconds), tuple(output_bytes), tuple(history_bytes))
    n = len(compute)
    if not request_id:
        raise ValueError("request_id must not be empty")
    if not n or len(outgoing_sizes) != n or len(incoming_sizes) != n:
        raise ValueError("计算耗时与双向 KV 字节数必须非空且逐层等长")
    if any(not math.isfinite(t) or t < 0 for t in compute):
        raise ValueError("逐层计算耗时必须是非负有限值")
    if kv_ready_seconds is not None and (
        not math.isfinite(kv_ready_seconds) or not 0 < kv_ready_seconds <= min(compute)
    ):
        raise ValueError("kappa 必须大于 0 且不超过任一层的计算时间")
    if any(type(size) is not int or size < 0 for size in (*outgoing_sizes, *incoming_sizes)):
        raise ValueError("双向逐层 KV 字节数必须是非负整数")
    if not math.isfinite(bandwidth_bytes_per_second) or bandwidth_bytes_per_second <= 0:
        raise ValueError("传输带宽必须是正有限值")
    if not math.isfinite(launch_seconds) or launch_seconds < 0:
        raise ValueError("传输启动开销必须是非负有限值")
    if type(max_group_bytes) is not int or max_group_bytes <= 0:
        raise ValueError("max_group_bytes 必须为正整数")
    if any(size > max_group_bytes for size in (*outgoing_sizes, *incoming_sizes)):
        raise ValueError("单层 KV 已超过 max_group_bytes")

    cp = [0.0, *accumulate(compute)]
    bp_out = [0, *accumulate(outgoing_sizes)]
    bp_in = [0, *accumulate(incoming_sizes)]
    if not math.isfinite(cp[-1]):
        raise ValueError("累计计算耗时溢出")

    def group(start, end, prefix):
        size = prefix[end] - prefix[start]
        if size > max_group_bytes:
            raise ValueError("手工分组超过 max_group_bytes")
        duration = launch_seconds + size / bandwidth_bytes_per_second
        if not math.isfinite(duration):
            raise ValueError("传输耗时溢出")
        return LayerGroup(start, end, size, duration)

    # D→P 默认仍有 n 个单层组；P→D 合并不会改变此列表及逐层到达时间。
    singleton_ranges = [(i, i + 1) for i in range(n)]
    incoming = ()
    arrivals = [0.0] * n
    if any(incoming_sizes):
        in_ranges = (validate_ranges(d_to_p_ranges, n)
                     if d_to_p_ranges is not None else singleton_ranges)
        incoming = tuple(group(i, j, bp_in) for i, j in in_ranges)
        wire = 0.0
        for part in incoming:
            wire += part.transfer_seconds
            if not math.isfinite(wire):
                raise ValueError("累计历史传输耗时溢出")
            arrivals[part.start:part.end] = [wire] * (part.end - part.start)

    # 固定入站方案后，真实的逐层计算时间戳不受出站分组改变。
    starts, ends = [], []
    previous_end = 0.0
    for duration, arrived in zip(compute, arrivals):
        start = max(previous_end, arrived)
        previous_end = start + duration
        if not math.isfinite(previous_end):
            raise ValueError("累计 re-prefill 计算时间溢出")
        starts.append(start)
        ends.append(previous_end)

    manual = p_to_d_ranges is not None
    ranges = list(validate_ranges(p_to_d_ranges, n)) if manual else singleton_ranges.copy()

    def timeline(ranges):
        rows = []
        wire = 0.0
        for start, end in ranges:
            part = group(start, end, bp_out)
            ready = (ends[end - 1] if kv_ready_seconds is None
                     else starts[end - 1] + kv_ready_seconds)
            send_at = max(wire, ready)
            wire = send_at + part.transfer_seconds
            if not math.isfinite(wire):
                raise ValueError("累计出站传输耗时溢出")
            rows.append(_GroupTiming(start, end, part.byte_size, cp[end] - cp[start],
                                     part.transfer_seconds, starts[start], ends[end - 1], send_at))
        return rows, max(ends[-1], wire)

    if manual:
        rows, finish = timeline(ranges)
    else:
        rows, finish = merge_outgoing(ranges, timeline, launch_seconds=launch_seconds,
                                      max_group_bytes=max_group_bytes)

    outgoing = tuple(LayerGroup(row.start, row.end, row.byte_size, row.transfer_seconds)
                     for row in rows)
    return TaskLayerPlan(request_id, outgoing, incoming, finish,
                         ends[-1], kv_ready_seconds, compute)
