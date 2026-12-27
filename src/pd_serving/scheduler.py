"""调度核心：耗时估算、请求分类、GPU 分配和短任务优先队列。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import heapq
import math
from typing import Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime.layer_planner import TaskLayerPlan


class RequestKind(StrEnum):
    """请求类型：首轮 prefill 或后续轮次的 re-prefill。"""

    PREFILL = "prefill"
    REPREFILL = "reprefill"


@dataclass(frozen=True, slots=True)
class Request:
    """描述进入调度器的请求。"""

    request_id: str
    kind: RequestKind
    new_tokens: int
    history_tokens: int = 0
    arrival_time: float = 0.0
    input_ref: str | None = None
    prompt: str | None = None
    token_ids: tuple[int, ...] = ()
    session_id: str | None = None
    turn_index: int | None = None
    layer_plan: TaskLayerPlan | None = None
    max_output_tokens: int | None = None

    def output_budget(self, default: int) -> int:
        return default if self.max_output_tokens is None else self.max_output_tokens

    def __post_init__(self) -> None:
        """校验请求字段。"""

        if self.max_output_tokens is not None and (
                type(self.max_output_tokens) is not int or self.max_output_tokens <= 0):
            raise ValueError("max_output_tokens must be a positive integer")
        if not self.request_id:
            raise ValueError("request_id must not be empty")
        if self.new_tokens <= 0:
            raise ValueError("new_tokens must be greater than zero")
        if self.history_tokens < 0 or self.arrival_time < 0:
            raise ValueError("history_tokens and arrival_time must not be negative")


@dataclass(frozen=True, slots=True)
class CostModel:
    """根据 gamma(L,H) 公式估算 P 阶段耗时。

    ``layer_fixed_seconds`` 是一次 Transformer 层的固定运行时开销，
    对应论文中的 phi0。它默认是 0，保持旧版构造方式兼容；真实校准时
    应使用 P 节点 CUDA 计时拟合出的值。队列等待、网络和 D decode 不在
    这个静态模型里，它们必须单独记录和估计。
    """

    d_model: int
    d_ff: int
    projection_coeff: float
    linear_coeff: float
    attention_coeff: float
    history_coeff: float
    num_layers: int = 1
    layer_fixed_seconds: float = 0.0
    # Optional same-GPU empirical calibration.  Each point is (new_tokens,
    # measured single-layer seconds).  The paper model remains the source of
    # the H-dependent term; the curve only corrects the length-dependent
    # launch/algorithm regime that FLOP coefficients cannot represent.
    calibration_points: tuple[tuple[int, float], ...] = ()
    # Optional two-regime empirical curves: (max_L or None, points).
    calibration_regimes: tuple[tuple[int | None, tuple[tuple[int, float], ...]], ...] = ()

    def __post_init__(self) -> None:
        """检查模型维度和校准系数。"""

        if self.d_model <= 0 or self.d_ff <= 0:
            raise ValueError("d_model and d_ff must be greater than zero")
        if type(self.num_layers) is not int or self.num_layers <= 0:
            raise ValueError("num_layers 必须是正整数")
        if any(not math.isfinite(value) or value < 0 for value in (
            self.projection_coeff, self.linear_coeff,
            self.attention_coeff, self.history_coeff,
        )):
            raise ValueError("cost coefficients must not be negative")
        if not math.isfinite(self.layer_fixed_seconds) or self.layer_fixed_seconds < 0:
            raise ValueError("layer_fixed_seconds must not be negative")
        previous = 0
        for point in self.calibration_points:
            if (not isinstance(point, tuple) or len(point) != 2
                    or type(point[0]) is not int or point[0] <= previous
                    or not math.isfinite(point[1]) or point[1] <= 0):
                raise ValueError("calibration_points must be sorted positive (L, seconds) pairs")
            previous = point[0]
        if self.calibration_regimes and len(self.calibration_regimes) != 2:
            raise ValueError("calibration_regimes 当前必须恰好包含短、长两个 regime")
        previous_max = 0
        for max_length, points in self.calibration_regimes:
            if max_length is not None and (type(max_length) is not int or max_length <= previous_max):
                raise ValueError("calibration_regimes 的边界必须递增")
            if not points:
                raise ValueError("calibration_regimes 的 points 不能为空")
            last = 0
            for length, seconds in points:
                if type(length) is not int or length <= last or not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError("calibration_regimes points 必须是递增的正数对")
                last = length
            if max_length is not None and points[-1][0] > max_length:
                raise ValueError("regime 校准点不能超过该 regime 边界")
            previous_max = max_length or previous_max

    def estimate(self, request: Request) -> float:
        """整任务估时：DOCX 的单层 gamma × Transformer 层数。"""
        if request.layer_plan is not None:
            plan = request.layer_plan
            if (plan.request_id != request.request_id
                    or len(plan.layer_compute_seconds) != self.num_layers
                    or any(not math.isfinite(t) or t < 0 for t in plan.layer_compute_seconds)):
                raise ValueError("入口分组计划缺失或包含无效的逐层计算时间")
            return plan.compute_total_seconds
        return self.num_layers * self.estimate_layer(request)

    def estimate_layer(self, request: Request) -> float:
        """计算 DOCX 中单个 Transformer 层的 gamma(L,H)。"""

        length, history = request.new_tokens, request.history_tokens
        projection = self.projection_coeff * (
            8 * length * self.d_model**2 + 6 * length * self.d_model * self.d_ff
        )
        linear = self.linear_coeff * length
        attention = self.attention_coeff * 4 * self.d_model * (
            length * history + (length**2 + length) / 2
        )
        base = (self.layer_fixed_seconds + projection + linear
                + max(attention, self.history_coeff * history))
        points = self.calibration_points
        if self.calibration_regimes:
            for max_length, regime_points in self.calibration_regimes:
                if max_length is None or length <= max_length:
                    points = regime_points
                    break
        if not points:
            return base

        # Interpolate in log-length/log-time space.  This keeps the correction
        # positive and avoids creating a large jump between measured lengths.
        def calibrated_h0_seconds(value: int) -> float:
            if value <= points[0][0]:
                return points[0][1]
            if value >= points[-1][0]:
                return points[-1][1]
            for (left_l, left_t), (right_l, right_t) in zip(points, points[1:]):
                if left_l <= value <= right_l:
                    fraction = (math.log(value) - math.log(left_l)) / (
                        math.log(right_l) - math.log(left_l))
                    return math.exp(math.log(left_t) + fraction * (
                        math.log(right_t) - math.log(left_t)))
            return base

        base_h0 = (self.layer_fixed_seconds + projection + linear
                   + max(self.attention_coeff * 4 * self.d_model
                         * (length * (length + 1) / 2), 0.0))
        if base_h0 <= 0:
            return base
        # Add only the measured H=0 residual.  This preserves the paper's
        # history term when a reprefill request has H > 0.
        return base + calibrated_h0_seconds(length) - base_h0


@dataclass(frozen=True, slots=True)
class Allocation:
    """保存两类队列的 GPU 数量和累计耗时。"""

    prefill_gpus: int
    reprefill_gpus: int
    prefill_estimated_seconds: float
    reprefill_estimated_seconds: float


@dataclass(frozen=True, slots=True)
class SchedulerPlan:
    """保存请求分队列、单任务估时和 GPU 分配结果。"""

    prefill: tuple[Request, ...]
    reprefill: tuple[Request, ...]
    estimated_seconds: dict[str, float]
    allocation: Allocation


def _allocate_gpus(prefill_seconds: float, reprefill_seconds: float, gpu_count: int) -> tuple[int, int]:
    """按两类任务总耗时比例分配 P 集群 GPU。"""

    active = int(prefill_seconds > 0) + int(reprefill_seconds > 0)
    if gpu_count < active:
        raise ValueError("GPU 数量不足以覆盖所有非空队列")
    if active == 0:
        return 0, 0
    if prefill_seconds == 0:
        return 0, gpu_count
    if reprefill_seconds == 0:
        return gpu_count, 0
    total = prefill_seconds + reprefill_seconds
    # 对完整资源预算按比例取整，再约束两类非空队列至少各一组资源。
    # 先扣两张保底卡再计算比例会把 3:1、8 卡的负载错误分成 5:3。
    prefill_gpus = int(gpu_count * prefill_seconds / total + 0.5)
    prefill_gpus = max(1, min(gpu_count - 1, prefill_gpus))
    return prefill_gpus, gpu_count - prefill_gpus


def build_plan(requests: Iterable[Request], cost_model: CostModel, p_gpu_count: int) -> SchedulerPlan:
    """分类请求、估算耗时，并生成 P 集群 GPU 分配计划。"""

    if p_gpu_count < 0:
        raise ValueError("p_gpu_count must not be negative")
    queues = {RequestKind.PREFILL: [], RequestKind.REPREFILL: []}
    estimates: dict[str, float] = {}
    for request in requests:
        if request.request_id in estimates:
            raise ValueError(f"duplicate request_id: {request.request_id}")
        estimates[request.request_id] = cost_model.estimate(request)
        queues[request.kind].append(request)
    p_seconds = sum(estimates[x.request_id] for x in queues[RequestKind.PREFILL])
    r_seconds = sum(estimates[x.request_id] for x in queues[RequestKind.REPREFILL])
    p_gpus, r_gpus = _allocate_gpus(p_seconds, r_seconds, p_gpu_count)
    return SchedulerPlan(
        tuple(queues[RequestKind.PREFILL]), tuple(queues[RequestKind.REPREFILL]), estimates,
        Allocation(p_gpus, r_gpus, p_seconds, r_seconds),
    )


@dataclass(order=True, slots=True)
class _QueuedRequest:
    """队列内部的排序项。"""

    arrival_time: float
    sequence: int
    request: Request = field(compare=False)
    estimated_seconds: float = field(compare=False)


class QueueScheduler:
    """实现非抢占式短任务优先，并用等待窗口防止任务饥饿。"""

    def __init__(self, max_wait_seconds: float) -> None:
        """创建调度队列。"""

        if max_wait_seconds <= 0:
            raise ValueError("max_wait_seconds must be greater than zero")
        self.max_wait_seconds = max_wait_seconds
        self._queue: list[_QueuedRequest] = []
        self._sequence = 0

    def submit(self, request: Request, estimated_seconds: float) -> None:
        """提交请求及其估算耗时。"""

        if estimated_seconds < 0:
            raise ValueError("estimated_seconds must not be negative")
        heapq.heappush(self._queue, _QueuedRequest(
            request.arrival_time, self._sequence, request, estimated_seconds
        ))
        self._sequence += 1

    def pop_next(self, now: float, *, remaining=None) -> Request | None:
        """取出下一个请求：过期请求优先，否则选择耗时最短者。"""

        if now < 0:
            raise ValueError("now must not be negative")
        eligible = [x for x in self._queue if x.arrival_time <= now]
        if not eligible:
            return None
        starved = [x for x in eligible if now - x.arrival_time >= self.max_wait_seconds]
        selected = min(starved) if starved else min(
            eligible, key=lambda x: (x.estimated_seconds, x.arrival_time, x.sequence)
        )
        if remaining is not None and selected.request.new_tokens > remaining:
            return None
        self._queue.remove(selected)
        heapq.heapify(self._queue)
        return selected.request

    def next_arrival_time(self) -> float | None:
        """返回尚未到达请求的最早到达时间；队列为空时返回 ``None``。"""

        if not self._queue:
            return None
        return min(item.arrival_time for item in self._queue)

    def clear(self) -> None:
        """丢弃已终止批次中尚未派发的请求。"""
        self._queue.clear()

    def __len__(self) -> int:
        """返回未派发请求数量。"""

        return len(self._queue)
