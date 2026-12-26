"""从单层实测 Markdown 表生成同一硬件的经验校准点。

输入表至少需要两列：输入长度 L 和实际时间(ms)。脚本只生成校准片段，
不会覆盖理论系数；把结果人工合并到 configs/cost_model.yaml 后再做独立
验证。校准点应来自同一 GPU 型号、模型、dtype、TP 和服务启动参数。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import re
import statistics


ROW = re.compile(r"^\s*(\d+)\s*\|\s*([0-9]+(?:\.[0-9]+)?)\s*\|")


def read_rows(path: Path) -> list[tuple[int, float]]:
    values: dict[int, list[float]] = defaultdict(list)
    for line in path.read_text(encoding="utf-8").splitlines():
        match = ROW.match(line)
        if not match:
            continue
        length, milliseconds = int(match.group(1)), float(match.group(2))
        if length <= 0 or not math.isfinite(milliseconds) or milliseconds <= 0:
            raise ValueError(f"无效校准行: {line}")
        values[length].append(milliseconds / 1000.0)
    if len(values) < 2:
        raise ValueError("至少需要两个不同长度的实际时间点")
    return [(length, statistics.median(values[length])) for length in sorted(values)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="包含实际时间列的 Markdown 表")
    parser.add_argument("--output", type=Path, default=None,
                        help="输出 YAML 片段；不填写时只打印")
    parser.add_argument("--regime-threshold", type=int, default=512,
                        help="双 regime 分界 L，默认 512")
    args = parser.parse_args()
    if args.regime_threshold <= 0:
        parser.error("--regime-threshold 必须为正整数")
    points = read_rows(args.input)
    short = [(l, t) for l, t in points if l <= args.regime_threshold]
    long = [(l, t) for l, t in points if l > args.regime_threshold]
    if not short or not long:
        raise ValueError("输入数据必须同时覆盖短、长两个 regime")
    lines = ["cost_model:", "  calibration_regimes:",
             f"    - max_length: {args.regime_threshold}", "      points:"]
    lines.extend(f"        - [{length}, {seconds:.9g}]" for length, seconds in short)
    lines.extend(["    - max_length: null", "      points:"])
    lines.extend(f"        - [{length}, {seconds:.9g}]" for length, seconds in long)
    lines.append("")
    text = "\n".join(lines)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print(f"已生成 {args.output}（{len(points)} 个长度点）")
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
