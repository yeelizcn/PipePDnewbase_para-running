"""Generate experiment cases, extract raw samples, summarize channels and score held-out predictions."""

import argparse
import csv
import json
import math
from pathlib import Path
from collections import defaultdict
from statistics import mean
from itertools import product


def matrix(mode):
    lengths = (16, 32, 64, 128, 256, 512, 1024)
    histories = (0, 128, 256, 512, 1024, 2048)
    for width, l, h in product(
        (1, 2, 4, 8, 16) if mode == "batched" else (1, 2, 4, 8), lengths, histories
    ):
        for mixed in (False, True) if width > 1 else (False,):
            pairs = [
                (
                    lengths[(lengths.index(l) + i) % len(lengths)],
                    histories[1 + (histories.index(h) - 1 + i) % 5] if h else 0,
                )
                if mixed
                else (l, h)
                for i in range(width)
            ]
            for scenario in ("compute", "preloaded", "duplex"):
                yield dict(mode=mode, scenario=scenario, width=width, pairs=pairs, mixed=mixed)
    for width, direction, overlap in product(
        (1, 2, 4, 8), ("d_to_p", "p_to_d", "duplex"), (False, True)
    ):
        yield dict(mode="communication", width=width, direction=direction, compute=overlap)


def workload(case):
    for i, (l, h) in enumerate(case["pairs"]):
        yield dict(
            request_id=f"probe{i}",
            session_id=f"probe{i}",
            turn_index=int(h > 0),
            prompt="probe",
            history_tokens=h,
            new_tokens=l,
            arrival_time=0,
            token_ids=[100 + i] * (h + l),
        )


def samples(path):
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            events = json.loads(row["events"])
            key = events["forward_id"]
            is_first = key not in seen
            seen.add(key)
            # One record per forward for GPU time, one per request for pipeline.
            yield dict(
                type="pipeline",
                id=row["request_id"],
                forward_id=key,
                predicted=events["predicted_pipeline_ms"],
                measured=events["measured_pipeline_ms"],
            )
            if is_first:
                for metric in ("gamma", "kappa"):
                    pred = events[f"predicted_{metric}_ms"]
                    actual = events[f"measured_{metric}_ms"]
                    if not isinstance(pred, list):
                        pred = [pred] * len(actual)
                    for layer, (p, m) in enumerate(zip(pred, actual, strict=True)):
                        yield dict(
                            type=metric,
                            id=f"{key}:{layer}",
                            forward_id=key,
                            b=events["actual_batch_size"],
                            L=events["batch_new_tokens"],
                            H=events["batch_history_tokens"],
                            A=events["batch_attention_work"],
                            scenario=events["calibration_scenario"],
                            c=events["active_compute_requests"],
                            predicted=p,
                            measured=m,
                        )


def channels(rows):
    groups = defaultdict(list)
    for r in rows:
        key = (r["direction"], r["operation"], r.get("route"), r["active_transfers"])
        groups[key].append(r)
    for key, items in groups.items():
        valid = [r for r in items if r["status"] == "done"]
        result = dict(group=key, failed=len(items) - len(valid), samples=len(valid))
        if valid:
            span = max(r["finished_ns"] for r in valid) - min(r["acquired_ns"] for r in valid)
            result.update(
                aggregate_MB_s=1000 * sum(r["wire_bytes"] for r in valid) / span,
                mean_queue_ms=mean((r["acquired_ns"] - r["submitted_ns"]) / 1e6 for r in valid),
                mean_service_MB_s=mean(
                    1000 * r["wire_bytes"] / (r["finished_ns"] - r["acquired_ns"]) for r in valid
                ),
            )
        yield result


def score(training, validation):
    def ids(rows):
        return {str(row.get("forward_id") or row["id"]) for row in rows}

    if not training or not validation or ids(training) & ids(validation):
        raise ValueError("use nonempty disjoint calibration and validation sets")
    report = {}
    for metric in ("gamma", "kappa", "communication", "pipeline"):
        rows = [r for r in validation if r["type"] == metric]
        if not rows or any(r["predicted"] is None for r in rows):
            report[metric] = dict(status="diagnostic_only", n=len(rows), reason="missing predictions")
            continue
        errors, ratios = [], []
        for r in rows:
            p, y = r["predicted"], r["measured"]
            if not (math.isfinite(p) and math.isfinite(y) and y > 0):
                raise ValueError("invalid sample")
            errors.append(abs(p - y))
            ratios.append(abs(p - y) / y)
        ratios.sort()
        n = len(rows)
        p95 = ratios[math.ceil(0.95 * n) - 1]
        report[metric] = dict(
            n=n,
            MAE=mean(errors),
            MAPE=mean(ratios),
            RMSE=math.sqrt(mean(e * e for e in errors)),
            p50=ratios[(n - 1) // 2],
            p95=p95,
            maximum=ratios[-1],
            within_10=sum(x <= 0.1 for x in ratios) / n,
            status="pass" if mean(ratios) <= 0.1 and p95 <= 0.1 else "diagnostic_only",
        )
    return report


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("matrix").add_argument("mode", choices=["batched", "independent"])
    work = sub.add_parser("workload")
    work.add_argument("mode", choices=["batched", "independent"])
    work.add_argument("index", type=int)
    for name in ["samples", "channels", "score"]:
        cmd = sub.add_parser(name)
        cmd.add_argument("file", type=Path)
        if name == "score":
            cmd.add_argument("validation", type=Path)
    args = parser.parse_args()
    if args.action == "matrix":
        output = matrix(args.mode)
    elif args.action == "workload":
        output = workload(list(matrix(args.mode))[args.index])
    elif args.action == "samples":
        output = samples(args.file)
    elif args.action == "channels":
        output = channels(read(args.file))
    else:
        output = [score(read(args.file), read(args.validation))]
    for item in output:
        print(json.dumps(item, allow_nan=False))
