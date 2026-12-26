"""Request-scoped replay timestamps. Nested asyncio tasks share one events dict."""

import json
import re
from contextvars import ContextVar
from pathlib import Path

from .measurements import append_measurements

current = ContextVar("pipepd_timeline", default=None)


def mark(**fields):
    events = current.get()
    if events is not None:
        events.update(fields)


def identity(config, request):
    events = current.get() or {}
    return dict(experiment_id=config.experiment_id, window_id=events.get("window_id"),
                session_id=request.session_id, turn_index=request.turn_index,
                request_id=request.request_id, kind=request.kind.value, **{k:events[k] for k in ('route','batch_id') if k in events})


def record_worker(prefix, rank, row, event, **fields):
    meta = row.get("measurement", {})
    window = meta.get("window_id")
    if prefix and window and re.fullmatch(r"[0-9a-f]{32}", window):
        append_measurements(f"{prefix}.{window}", rank, [dict(
            **meta, event=event, namespace=(row["save"] or row["load"])["namespace"],
            **fields)])


def merge_workers(prefix, window, timings, tp):
    """Read only this replay's files after drain. Never estimate a missing timestamp."""
    base = Path(prefix)
    for path in base.parent.glob(f"{base.name}.{window}.pid*.rank*.jsonl"):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                events = timings[row["request_id"]].events
                namespace = (events["history_namespace"] if row["event"].startswith("history_")
                             else events["namespace"])
                if (row["window_id"] != window or row["namespace"] != namespace
                        or row["experiment_id"] != events["experiment_id"]):
                    raise ValueError("worker event identity mismatch")
                events.setdefault("worker_events", []).append(row)
    for timing in timings.values():
        events = timing.events
        rows = events.get("worker_events", [])
        compute = [r for r in rows if r["event"] == "first_compute"]
        if sorted(r["rank"] for r in compute) != list(range(tp)):
            raise ValueError("missing or duplicate P worker first compute")
        events["first_compute_ns"] = min(r["time_ns"] for r in compute)
        if events.get("history_groups"):
            submitted = [r for r in rows if r["event"] == "history_submit"]
            if sorted(r["rank"] for r in submitted) != list(range(tp)):
                raise ValueError("missing or duplicate history export submission")
            published = [r for r in rows if r["event"] == "history_published"]
            histories = [r for r in rows if r["event"] == "p_history_ready"]
            expected = [(rank, i) for rank in range(tp) for i in range(events["history_groups"])]
            for phase in (published, histories):
                if sorted((r["rank"], r["group"]) for r in phase) != expected:
                    raise ValueError("missing or duplicate history group")
            events["history_first_ready_ns"] = max(r["time_ns"] for r in histories if r["group"] == 0)
            events["export_gpu_read_ns"] = max(r["gpu_read_ns"] for r in published)
            events["export_worker_start_ns"] = max(r["time_ns"] for r in submitted)
            events["history_wire_bytes"] = sum(r["wire_bytes"] for r in published)
            elapsed_ns = max(r["time_ns"] for r in published) - min(r["time_ns"] for r in submitted)
            if elapsed_ns > 0:
                events["history_effective_MB_s"] = events["history_wire_bytes"] * 1000 / elapsed_ns
        groups = [r for r in rows if r["event"] == "d_group_ready"]
        expected = [(rank, i) for rank in range(tp) for i in range(events["p_to_d_groups"])]
        if sorted((r["rank"], r["group"]) for r in groups) != expected:
            raise ValueError("missing or duplicate D group readiness")
        ready = max(r["time_ns"] for r in groups)
        start, finish = events["p_arrival_ns"], events["response_complete_ns"]
        if not start <= events["first_compute_ns"] <= ready <= finish:
            raise ValueError("inconsistent replay clocks or event order")
        events.update(kv_d_ready_ns=ready, t_SLO_ms=(ready-start)/1e6,
                      post_kv_ms=(finish-ready)/1e6,
                      startup_ms=(events["first_compute_ns"]-start)/1e6)


def throughput(timings):
    rows = [t.events for t in timings.values()]
    if not rows or not all(r.get("response_complete_ns") for r in rows):
        return {}
    elapsed = (max(r["response_complete_ns"] for r in rows) - min(r["p_arrival_ns"] for r in rows))/1e9
    if elapsed <= 0:
        raise ValueError("invalid replay duration")
    result = dict(effective_seconds=elapsed, completed=len(rows), requests_per_second=len(rows)/elapsed)
    if any("history_wire_bytes" in r for r in rows):
        result["history_replay_MB_s"] = sum(r.get("history_wire_bytes", 0) for r in rows) / 1e6 / elapsed
    if all(r.get("output_tokens") is not None for r in rows):
        result["output_tokens_per_second"] = sum(r["output_tokens"] for r in rows)/elapsed
    return result
