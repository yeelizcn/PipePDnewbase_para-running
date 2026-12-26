"""Measure P-host HTTP PUT/GET to a D-local store. No model traffic is synthesized."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from time import monotonic_ns
from uuid import uuid4
from statistics import mean
import argparse
import json
from pd_serving.impl.kv_transport import object_key
from pd_serving.runtime.pd_config import PDConfig


def probe(store, width, size, direction):
    namespace = uuid4().hex
    data = b"x" * size
    ops = (["d_to_p", "p_to_d"] if direction == "duplex" else [direction]) * width
    keys = [object_key(dict(namespace=namespace), 0, i) for i in range(len(ops))]
    barrier = Barrier(len(ops), timeout=30)

    def task(i):
        barrier.wait()
        start = monotonic_ns()
        if ops[i] == "d_to_p":
            result = store.get(keys[i])
        else:
            store.put(keys[i], data)
            result = data
        end = monotonic_ns()
        if result != data:
            raise ValueError("payload mismatch")
        return dict(
            id=keys[i],
            type="communication",
            width=width,
            direction=ops[i],
            scenario=direction,
            bytes=size,
            start_ns=start,
            end_ns=end,
            measured=(end - start) / 1e6,
            predicted=None,
        )

    try:
        for i, op in enumerate(ops):
            if op == "d_to_p":
                store.put(keys[i], data)
        with ThreadPoolExecutor(len(ops)) as pool:
            rows = list(pool.map(task, range(len(ops))))
        span = max(r["end_ns"] for r in rows) - min(r["start_ns"] for r in rows)
        for i, row in enumerate(rows):
            if ops[i] == "p_to_d" and store.get(keys[i]) != data:
                raise ValueError("invalid upload")
            row.update(
                aggregate_MB_s=1000 * size * len(ops) / span, service_MB_s=size / 1000 / row["measured"]
            )
        return rows
    finally:
        store.delete(namespace)


def fit(rows):
    x, y = mean(r["bytes"] for r in rows), mean(r["measured"] for r in rows)
    slope = sum((r["bytes"] - x) * (r["measured"] - y) for r in rows) / sum(
        (r["bytes"] - x) ** 2 for r in rows
    )
    return (y - slope * x) / 1000, 1000 / slope if slope > 0 else None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("--route", required=True)
    p.add_argument("--label", required=True, choices=["idle", "concurrent"])
    p.add_argument("--repeat", type=int, default=3)
    args = p.parse_args()
    cfg = PDConfig(args.config, "configs/model.yaml")
    store = cfg.store()
    for w in [1, 2, 4, 8]:
        for mode in ["d_to_p", "p_to_d", "duplex"]:
            records = []
            for _ in range(args.repeat):
                for size in (65536, 1048576, 4194304):
                    records.extend(probe(store, w, size, mode))
            for op in sorted({r["direction"] for r in records}):
                rows = [r for r in records if r["direction"] == op]
                alpha, bw = fit(rows)
                for r in rows:
                    profile = cfg.data["prediction"]["links"].get(f"{op}:{w}:{args.route}")
                    if profile:
                        r["predicted"] = 1000 * (profile[0] + r["bytes"] / profile[1])
                    print(
                        json.dumps(
                            dict(**r, route=args.route, label=args.label, fit_alpha_s=alpha, fit_Bps=bw)
                        )
                    )
