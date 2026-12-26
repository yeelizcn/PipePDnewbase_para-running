"""Fit observable formula components from P CUDA calibration JSONL.

This fitter deliberately separates component fits from the end-to-end timing:
the projection/attention coefficients are fitted from their own Event scopes,
while gamma_P and kappa_P remain measured critical-path quantities.  The
``attention_kv`` scope is reported as an auxiliary path because the current
vLLM connector hook does not isolate a pure KV-write kernel.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def files(pattern: str) -> list[Path]:
    if pattern.startswith("path:"):
        pattern = pattern[5:]
    return [Path(x) for x in glob.glob(pattern)] or [Path(pattern)]


def _fit(points: list[tuple[float, float]]) -> dict[str, float | int | None]:
    """Least-squares y = intercept + slope*x without requiring scipy."""
    if not points:
        return {"samples": 0, "intercept_seconds": None, "slope_seconds_per_unit": None,
                "mape": None}
    n = len(points)
    mean_x = sum(x for x, _ in points) / n
    mean_y = sum(y for _, y in points) / n
    denom = sum((x - mean_x) ** 2 for x, _ in points)
    slope = (sum((x - mean_x) * (y - mean_y) for x, y in points) / denom
             if denom > 0 else 0.0)
    intercept = mean_y - slope * mean_x
    errors = [abs(intercept + slope * x - y) / y for x, y in points if y > 0]
    return {"samples": n, "intercept_seconds": intercept,
            "slope_seconds_per_unit": slope,
            "mape": sum(errors) / len(errors) if errors else None}


def collect(pattern: str, include_warmup: bool) -> dict[tuple[int, int], dict[str, float]]:
    values: dict[tuple[int, int], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for path in files(pattern):
        if not path.is_file():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("record_type") != "compute_interval" or row.get("scope") != "layer":
                    continue
                if row.get("timing_schema") != 3:
                    continue
                if row.get("warmup") and not include_warmup:
                    continue
                try:
                    key = (int(row["actual_L"]), int(row["actual_H"]))
                    if key[0] <= 0 or key[1] < 0:
                        continue
                    for name in ("projection_work", "qkv_work", "o_projection_work", "mlp_work",
                                 "attention_work", "cuda_seconds", "layer_model_seconds", "kv_ready_seconds",
                                 "projection_seconds", "qkv_seconds", "o_projection_seconds",
                                 "mlp_seconds", "attention_kv_seconds"):
                        value = row.get(name)
                        if value is not None and math.isfinite(float(value)) and float(value) > 0:
                            values[key][name].append(float(value))
                except (KeyError, TypeError, ValueError):
                    continue
    return {key: {name: median(items) for name, items in fields.items() if items}
            for key, fields in values.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="calibration JSONL/glob")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--regime-threshold", type=int, default=512)
    parser.add_argument("--include-warmup", action="store_true")
    args = parser.parse_args()
    if args.regime_threshold <= 0:
        parser.error("--regime-threshold must be positive")
    grouped = collect(args.input, args.include_warmup)
    if not grouped:
        raise SystemExit("没有找到可用的非 warmup layer 记录")

    result = {"regime_threshold": args.regime_threshold, "points": [], "regimes": {}}
    for (length, history), row in sorted(grouped.items()):
        result["points"].append({"L": length, "H": history, **row})
    for regime, selected in (
        ("short", [(k, v) for k, v in grouped.items() if k[0] <= args.regime_threshold]),
        ("long", [(k, v) for k, v in grouped.items() if k[0] > args.regime_threshold]),
    ):
        def fit(scope: str, feature: str):
            return _fit([(float(v[feature]), v[scope]) for (l, _h), v in selected
                         if feature in v and scope in v])

        result["regimes"][regime] = {
            "point_count": len(selected),
            "projection": fit("projection_seconds", "projection_work"),
            "qkv": fit("qkv_seconds", "qkv_work"),
            "o_projection": fit("o_projection_seconds", "o_projection_work"),
            "mlp": fit("mlp_seconds", "mlp_work"),
            "attention_kv_auxiliary": fit("attention_kv_seconds", "attention_work"),
            "notes": [
                "attention_kv_auxiliary is not a pure attention or KV-write kernel measurement",
                "gamma_P is the measured layer CUDA critical path, not a sum of component fits",
                "kappa_P is the measured kv_ready_seconds and should be calibrated separately",
            ],
        }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
        print(f"已写入 {args.output}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
