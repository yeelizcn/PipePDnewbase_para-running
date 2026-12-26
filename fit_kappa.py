"""从 P CUDA 计时日志拟合论文中的 kappa_P(L,H)。

输出可直接粘贴到 pd.yaml 的 grouping.kv_ready_calibration_points。
只使用 v3 layer 记录中扣除 external_kv_wait 的 KV 写入就绪区间，排除旧钩子数据和 warmup。
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def _files(pattern: str) -> list[Path]:
    if pattern.startswith("path:"):
        pattern = pattern[5:]
    paths = [Path(x) for x in glob.glob(pattern)]
    return paths or [Path(pattern)]


def collect(pattern: str, *, include_warmup: bool = False):
    groups: dict[tuple[int, int], list[float]] = defaultdict(list)
    for path in _files(pattern):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (row.get("record_type") != "compute_interval"
                        or row.get("scope") != "layer"
                        or row.get("warmup") and not include_warmup):
                    continue
                if (row.get("timing_schema") != 3 or row.get("kv_ready_path_schema")
                        != "layer_entry_to_paged_kv_write_event_v3"):
                    continue
                value = row.get("kv_ready_excluding_external_wait_seconds")
                try:
                    key = (int(row["actual_L"]), int(row["actual_H"]))
                    value = float(value)
                except (KeyError, TypeError, ValueError):
                    continue
                if key[0] > 0 and key[1] >= 0 and math.isfinite(value) and value > 0:
                    groups[key].append(value)
    return groups


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="JSONL/glob, or path:JSONL/glob")
    parser.add_argument("--min-samples", type=int, default=5)
    parser.add_argument("--include-warmup", action="store_true")
    args = parser.parse_args()
    if args.min_samples < 1:
        parser.error("--min-samples must be positive")
    groups = collect(args.input, include_warmup=args.include_warmup)
    print("kv_ready_calibration_points:")
    count = 0
    for (length, history), values in sorted(groups.items()):
        if len(values) < args.min_samples:
            continue
        print(f"  - [{length}, {history}, {median(values):.9g}]  # n={len(values)}")
        count += 1
    if not count:
        print("  []")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
