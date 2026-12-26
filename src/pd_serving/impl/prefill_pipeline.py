"""《PD传输流水线实现》的 Prefill 相邻层组合并算法（纯规划，无 GPU/RPC）。

文档的一基层号条件采用经确认的 1 <= k <= N-2。每次只合并一对，
重算时间线后从第一组重新扫描，收敛后单独评估一次尾组合并收益。
这是文档规定的合并启发式，不声称在任意输入上保证全局最优。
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
    """当前逻辑层组的 t_c、t_m、tau_c、tau_m；区间仍指向原始物理层。"""

    start: int
    end: int
    byte_size: int
    compute_seconds: float
    transfer_seconds: float
    compute_started_at: float
    transfer_started_at: float


def plan_prefill_pipeline(
    request_id: str, *, compute_seconds: Sequence[float],
    output_bytes: Sequence[int], bandwidth_bytes_per_second: float,
    launch_seconds: float, kv_ready_seconds: float | None = None,
    max_group_bytes: int = 64 * 1024 * 1024,
    p_to_d_ranges: Sequence[Sequence[int]] | None = None,
) -> TaskLayerPlan:
    """返回原有 TaskLayerPlan，所有 LayerGroup 使用零基、左闭右开区间。

    compute_seconds 是原成本模型给出的每层完整耗时，output_bytes 是每个
    TP rank 的逐层 KV 字节数。合组后计算耗时、字节数相加，传输启动开销
    只计一次。组 [i,j) 的 KV 就绪时间为 cp[j-1] + kappa（未配置 kappa
    时保守取 cp[j]），不能把第一层的 kappa 当作整个合并组的就绪偏移。
    发送串行：tau_m = max(前组传输结束, 本组 KV 就绪)。

    每轮以当前组数为 N，判断 tau_c[k+2] - tau_m[k] < launch_seconds。
    常规扫描结束后，若合并最后两组能严格提前完成，则合并。手工区间优先，
    仅评估其时间线，不改写其边界；任何组均不得超过 max_group_bytes。
    返回的完成时间沿用现有语义：max(全部计算结束, 最后一组传输结束)。
    kappa 只用于预测；实际发布仍由 connector 的 KV 就绪钩子触发。
    """
    # 延迟导入，复用原类型且避免 impl/runtime 初始化时产生循环依赖。
    from ..runtime.layer_planner import LayerGroup, TaskLayerPlan, validate_ranges

    compute, sizes = tuple(compute_seconds), tuple(output_bytes)
    if not request_id:
        raise ValueError("request_id must not be empty")
    if not compute or len(compute) != len(sizes):
        raise ValueError("逐层计算耗时与 KV 字节数必须非空且等长")
    if any(not math.isfinite(t) or t < 0 for t in compute):
        raise ValueError("逐层计算耗时必须是非负有限值")
    if any(type(size) is not int or size < 0 for size in sizes):
        raise ValueError("逐层 KV 字节数必须是非负整数")
    if not math.isfinite(bandwidth_bytes_per_second) or bandwidth_bytes_per_second <= 0:
        raise ValueError("传输带宽必须是正有限值")
    if not math.isfinite(launch_seconds) or launch_seconds < 0:
        raise ValueError("传输启动开销必须是非负有限值")
    if type(max_group_bytes) is not int or max_group_bytes <= 0:
        raise ValueError("max_group_bytes 必须为正整数")
    if any(size > max_group_bytes for size in sizes):
        raise ValueError("单层 KV 已超过 max_group_bytes")
    if kv_ready_seconds is not None and (
        not math.isfinite(kv_ready_seconds) or not 0 < kv_ready_seconds <= min(compute)
    ):
        raise ValueError("kappa 必须大于 0 且不超过任一层的计算时间")

    cp = [0.0, *accumulate(compute)]
    bp = [0, *accumulate(sizes)]
    if not math.isfinite(cp[-1]):
        raise ValueError("累计计算耗时溢出")
    manual = p_to_d_ranges is not None
    ranges = list(validate_ranges(p_to_d_ranges, len(compute))) if manual else [
        (i, i + 1) for i in range(len(compute))
    ]

    def timeline(ranges):
        rows = []
        wire = 0.0
        for start, end in ranges:
            size = bp[end] - bp[start]
            if size > max_group_bytes:
                raise ValueError("手工分组超过 max_group_bytes")
            duration = launch_seconds + size / bandwidth_bytes_per_second
            ready = cp[end] if kv_ready_seconds is None else cp[end - 1] + kv_ready_seconds
            send_at = max(wire, ready)
            wire = send_at + duration
            if not math.isfinite(wire):
                raise ValueError("累计传输耗时溢出")
            rows.append(_GroupTiming(start, end, size, cp[end] - cp[start],
                                     duration, cp[start], send_at))
        return rows, max(cp[-1], wire)

    if manual:
        rows, finish = timeline(ranges)
    else:
        rows, finish = merge_outgoing(ranges, timeline, launch_seconds=launch_seconds,
                                      max_group_bytes=max_group_bytes)

    groups = tuple(LayerGroup(row.start, row.end, row.byte_size, row.transfer_seconds)
                   for row in rows)
    return TaskLayerPlan(request_id, groups, (), finish, cp[-1], kv_ready_seconds, compute)
