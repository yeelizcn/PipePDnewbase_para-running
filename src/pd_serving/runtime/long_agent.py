"""Long-agent-v1 driver. No model generation or legacy history prebuild here."""

import asyncio
from contextlib import aclosing
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from time import monotonic_ns
from typing import AsyncGenerator, Protocol

from ..input.long_agent import DEVICES_D, PAGE, Turn, Workload, common_prefix, route_rows


PROTOCOL_ID = "long-agent-v1"
D_ACTIVE = 8
SEED = 20261228


@dataclass(frozen=True, slots=True)
class Round:
    turn: Turn
    d_replica: int
    previous_version: int | None
    h_used: int
    retain: bool


@dataclass(frozen=True, slots=True)
class Token:
    ordinal: int  # zero-based, per request
    token_id: int


@dataclass(frozen=True, slots=True)
class Done:
    request_id: str
    d_replica: int
    history_version: int | None
    kv_ready: int
    h_used: int
    p_replica: int
    forward_id: str
    p_to_d_bytes: int
    d_to_p_bytes: int


class Backend(Protocol):
    def stream(self, request: Round) -> AsyncGenerator[Token | Done, None]:
        """Owned streaming job; aclose must drain/fence before freeing pages.

        Done is final and issued only after retaining the new D version or
        evicting it for a completed session. A missing/stale declared previous
        version, missing pages, or mismatched arrival/commit must fail, never
        silently produce an all-recompute result. Never yield reference tokens.
        """
        ...


def history_used(turn, previous_computed):
    if previous_computed is None:
        if turn.turn_index != 0:
            raise RuntimeError("no previous computed turn")
        return 0
    return min(turn.h_ref, common_prefix(turn.token_ids, previous_computed),
               len(turn.token_ids) - 1) // PAGE * PAGE


def check_commit(request, receipt, *, kv_bytes_per_token):
    t = request.turn
    ready = len(t.token_ids) + t.budget - 1 if request.retain else 0
    version = t.turn_index if request.retain else None
    if (receipt.request_id != t.request_id or receipt.d_replica != request.d_replica
            or receipt.history_version != version or receipt.kv_ready != ready
            or receipt.h_used != request.h_used or not receipt.forward_id
            or type(receipt.p_replica) is not int or not 0 <= receipt.p_replica < 4):
        raise RuntimeError("backend did not commit the expected round/version")
    expected_d_to_p = request.h_used * kv_bytes_per_token
    expected_p_to_d = (len(t.token_ids) - request.h_used) * kv_bytes_per_token
    if (receipt.d_to_p_bytes, receipt.p_to_d_bytes) != (expected_d_to_p, expected_p_to_d):
        raise RuntimeError("KV transfer payload is not the requested history/delta")


def write_json(path, value):
    # A successful manifest is the commit marker. Paths are in an owned new dir.
    pending = path.with_suffix(".pending")
    with pending.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    pending.replace(path)


async def replay(workload: Workload, backend: Backend, output, *, run_id, system,
                 evidence_class, kv_bytes_per_token, clock=monotonic_ns, metadata=None):
    """One run; output directory is create-only. The caller owns backend lifetime."""
    if system not in {"PipePD 4.1", "PipePD 4.2"} or not run_id:
        raise ValueError("unknown system or missing run id")
    if type(kv_bytes_per_token) is not int or kv_bytes_per_token <= 0:
        raise ValueError("invalid model KV geometry")
    if evidence_class not in {"cpu_fixture", "npu_candidate"}:
        raise ValueError("formal promotion belongs to the allocation verifier")
    output = Path(output)
    output.mkdir(parents=False, exist_ok=False)
    route = route_rows(workload)
    write_json(output / "route.json", route)
    columns = ("run_id", "request_id", "instance_id", "session_id", "traj_id", "turn_index",
               "previous_request_id", "kind", "input_tokens", "budget", "n_out", "H_ref", "H_used",
               "recompute_tokens", "p_replica", "d_replica", "forward_id", "t_ready_ns",
               "t_submit_ns", "t1_ns", "t2_ns", "t_last_ns", "t_done_ns", "ttft_ms",
               "ttst_ms", "tpot_ms", "null_reason", "d_to_p_bytes", "p_to_d_bytes", "status")
    completed = 0
    actual_tokens = 0
    end = 0
    t0 = None
    try:
        with (output / "events.jsonl").open("x", encoding="utf-8", newline="\n") as events, \
             (output / "calls.csv").open("x", encoding="utf-8", newline="") as file:
            calls = csv.DictWriter(file, fieldnames=columns)
            calls.writeheader()

            def emit(t, event, when, **context):
                events.write(json.dumps({"run_id": run_id, "request_id": t.request_id,
                                         "event": event, "time_ns": when, **context}) + "\n")

            async def session(turns, d):
                nonlocal completed, actual_tokens, end
                ready = t0
                committed = None
                previous_version = None
                for index, t in enumerate(turns):
                    retain = index + 1 < len(turns)
                    request = Round(t, d, previous_version, history_used(t, committed), retain)
                    submit = clock()
                    emit(t, "submit", submit, ready_ns=ready, d_replica=d)
                    generated = []
                    t1 = t2 = last = done = None
                    receipt = None
                    async with aclosing(backend.stream(request)) as source:
                        async for event in source:
                            at = clock()
                            if receipt is not None:
                                raise RuntimeError("event after end of response")
                            if at < (last if last is not None else submit):
                                raise RuntimeError("nonmonotonic event clock")
                            if isinstance(event, Token):
                                if (type(event.ordinal) is not int or event.ordinal != len(generated)
                                        or len(generated) >= t.budget
                                        or type(event.token_id) is not int or not 0 <= event.token_id < 152064):
                                    raise RuntimeError("invalid, extra or out-of-order token event")
                                generated.append(event.token_id)
                                if len(generated) == 1:
                                    t1 = at
                                elif len(generated) == 2:
                                    t2 = at
                                last = at
                                emit(t, "token", at, ordinal=event.ordinal)
                            elif isinstance(event, Done) and len(generated) == t.budget:
                                check_commit(request, event, kv_bytes_per_token=kv_bytes_per_token)
                                receipt, done = event, at
                                emit(t, "done", at)
                            else:
                                raise RuntimeError("invalid end of response or wrong token count")
                    if receipt is None or not ready <= submit <= t1 <= last <= done:
                        raise RuntimeError("response missing a validated terminal event")
                    n = len(generated)
                    calls.writerow(dict(zip(columns, (
                        run_id, t.request_id, t.instance_id, t.session_id, t.traj_id, t.turn_index,
                        t.previous_request_id, t.kind, len(t.token_ids), t.budget, n, t.h_ref,
                        request.h_used, len(t.token_ids) - request.h_used, receipt.p_replica, d,
                        receipt.forward_id, ready, submit, t1, t2, last, done, (t1-ready)/1e6,
                        (t2-ready)/1e6 if n > 1 else None, (last-t1)/(n-1)/1e6 if n > 1 else None,
                        "single_output_token" if n == 1 else "", receipt.d_to_p_bytes,
                        receipt.p_to_d_bytes, "ok"), strict=True)))
                    completed += 1
                    actual_tokens += n
                    end = max(end, done)
                    ready = done
                    if retain:
                        committed = (*t.token_ids, *generated[:-1])  # final sampled token has no KV
                        previous_version = receipt.history_version

            async def lane(d, queue):
                for turns in queue:
                    await session(turns, d)

            t0 = clock()
            async with asyncio.TaskGroup() as group:
                for d in range(DEVICES_D):
                    iterator = iter(workload.sessions[d::DEVICES_D])
                    for _ in range(min(D_ACTIVE, len(workload.sessions[d::DEVICES_D]))):
                        group.create_task(lane(d, iterator))
        if completed != workload.calls or actual_tokens != workload.budget or end <= t0:
            raise RuntimeError("workload incomplete or non-positive JCT")
        seconds = (end - t0) / 1e9
        manifest = {"protocol_id": PROTOCOL_ID, "run_id": run_id, "system": system,
                    "evidence_class": evidence_class, "data_sha256": workload.sha256, "seed": SEED,
                    "D_active": D_ACTIVE, "t0_ns": t0, "end_ns": end, "JCT_s": seconds,
                    "calls": completed, "sessions": len(route), "tasks": workload.tasks,
                    "output_tokens": actual_tokens, "output_tokens_per_s": actual_tokens/seconds,
                    "calls_per_s": completed/seconds, "sessions_per_s": len(route)/seconds,
                    "status": "fixture_ok" if evidence_class == "cpu_fixture" else "candidate_ok",
                    "execution": metadata or {}}
        write_json(output / "run.json", manifest)
        return manifest
    except BaseException as exc:
        write_json(output / "failed.json", {"run_id": run_id, "system": system,
                                            "evidence_class": evidence_class, "t0_ns": t0,
                                            "completed_calls": completed,
                                            "error_type": type(exc).__name__, "status": "invalid"})
        raise
