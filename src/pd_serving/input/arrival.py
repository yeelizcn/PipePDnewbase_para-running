"""输入任务的到达过程生成器。"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable
from dataclasses import replace

from .request_builder import RequestInput


def apply_poisson_arrivals(
    records: Iterable[RequestInput],
    *,
    rate: float,
    seed: int = 0,
    start_time: float = 0.0,
) -> list[RequestInput]:
    """按泊松过程为任务生成相对到达时间。

    ``rate`` 的单位是任务/秒。第一个任务在 ``start_time`` 到达，后续
    任务的间隔服从参数为 ``rate`` 的指数分布。输入对象保持不变，返回
    的 ``arrival_time`` 可由运行器在启用保留到达时间时直接用于调度。
    """

    if (not isinstance(rate, (int, float)) or isinstance(rate, bool)
            or not math.isfinite(rate) or rate <= 0):
        raise ValueError("泊松到达率 rate 必须是正数")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("泊松随机种子 seed 必须是整数")
    if (not isinstance(start_time, (int, float)) or isinstance(start_time, bool)
            or not math.isfinite(start_time) or start_time < 0):
        raise ValueError("start_time 必须是非负数")
    generator = random.Random(seed)
    result: list[RequestInput] = []
    current = float(start_time)
    for index, record in enumerate(records):
        if index:
            current += generator.expovariate(float(rate))
        result.append(replace(record, arrival_time=current))
    return result
