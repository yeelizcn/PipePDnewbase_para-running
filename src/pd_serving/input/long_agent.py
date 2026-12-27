"""Frozen long-agent-v1 inputs, independent of the legacy open-loop windows."""

from array import array
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from .agent_reference import SOURCE, _validate


DATA_SHA256 = "e1402de48b60507b5c7f1c7addc95ff9ce952c9641a1330807d915ed9dd47036"
SAMPLE_SHA256 = "ddc48512aa5af86d49166aa2d18b2755cc79d9a415bd4a99a024719b30f5e357"
PAGE = 16
DEVICES_D = 4


def common_prefix(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


@dataclass(frozen=True, slots=True)
class Turn:
    request_id: str
    instance_id: str
    session_id: str
    traj_id: str
    turn_index: int
    previous_request_id: str | None
    kind: str
    token_ids: memoryview
    h_ref: int
    budget: int


@dataclass(frozen=True, slots=True)
class Workload:
    sha256: str
    sessions: tuple[tuple[Turn, ...], ...]
    calls: int
    tasks: int
    budget: int


def load_frozen(path, *, sample=False):
    """Validate that the *same open file* supplies both parsed rows and SHA.

    Keep only compact, read-only prompt ids. Reference outputs are used transiently
    to validate H_ref, never exposed to the performance backend.
    """
    expected_sha = SAMPLE_SHA256 if sample else DATA_SHA256
    expected_counts = (24, 1, 1) if sample else (14705, 1313, 721)
    expected_name = "sample.jsonl" if sample else "data.jsonl"
    path = Path(path)
    if path.name != expected_name:
        raise ValueError(f"expected the frozen {expected_name} release")
    sha = hashlib.sha256()
    sessions, previous, request_ids, instances = {}, {}, set(), set()
    budget = 0
    with path.open("rb") as stream:
        for index, raw in enumerate(stream, 1):
            sha.update(raw)
            try:
                row = json.loads(raw)
                if not isinstance(row, dict):
                    raise ValueError("not a JSON object")
                _validate(row, previous.get(row.get("session_id")))
                if row.get("tool_wait_seconds", 0) or row["arrival_time"]:
                    raise ValueError("long-agent-v1 sets tool wait to zero")
                rid, sid = row["request_id"], row["session_id"]
                if rid in request_ids:
                    raise ValueError("duplicate request id")
                request_ids.add(rid)
                instances.add(row["instance_id"])
                ref = {k: row[k] for k in (*SOURCE, "request_id", "turn_index", "arrival_time")}
                ref["reference"] = array("I", row["token_ids"] + row["reference_output_ids"])
                if "next_request_id" in row:
                    ref["next_request_id"] = row["next_request_id"]
                previous[sid] = ref
                token_ids = memoryview(array("I", row["token_ids"]).tobytes()).cast("I")
                turns = sessions.setdefault(sid, [])
                turns.append(Turn(rid, row["instance_id"], sid, row["traj_id"],
                                  row["turn_index"], row["previous_request_id"], row["kind"],
                                  token_ids, row["history_tokens"], row["max_output_tokens"]))
                budget += row["max_output_tokens"]
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{expected_name}:{index}: invalid frozen reference row") from exc
    if any(ref.get("next_request_id") is not None for ref in previous.values()):
        raise ValueError("incomplete final reference turn")
    counts = (len(request_ids), len(sessions), len(instances))
    if sha.hexdigest() != expected_sha or counts != expected_counts:
        raise ValueError("frozen release SHA-256 or cardinality mismatch")
    ranked = sorted(sessions, key=lambda sid: (hashlib.sha256(sid.encode("utf-8")).digest(), sid))
    return Workload(expected_sha, tuple(tuple(sessions[sid]) for sid in ranked),
                    counts[0], counts[2], budget)


def route_rows(workload):
    return [{"rank": rank, "session_id": turns[0].session_id, "d_replica": rank % DEVICES_D}
            for rank, turns in enumerate(workload.sessions)]
