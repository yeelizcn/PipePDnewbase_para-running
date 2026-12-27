"""Offline SWE-smith reference prompts. Never feed sampled text into a later turn."""

from array import array
import json
import math
from dataclasses import replace
from pathlib import Path

from .dataset import _parse_item


def _seconds(value):
    if type(value) not in (float, int) or not 0 <= value < math.inf:
        raise ValueError("expected finite nonnegative seconds")
    return value


SOURCE = ("instance_id", "traj_id", "source_revision", "shard", "row")


def _validate(row, previous):
    if row.get("mode") != "offline_reference_replay":
        raise ValueError("expected offline_reference_replay agent")
    for key in ("request_id", "session_id", *SOURCE[:-1]):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(key)
    for key in ("row", "turn_index", "history_tokens", "new_tokens", "max_output_tokens"):
        if type(row.get(key)) is not int or row[key] < 0:
            raise ValueError(key)
    for key in ("token_ids", "reference_output_ids"):
        values = row.get(key)
        if not isinstance(values, list) or not values or any(
                type(t) is not int or not 0 <= t <= 151664 for t in values):
            raise ValueError(key)
    ids = row["token_ids"]
    if len(row["reference_output_ids"]) != row["max_output_tokens"]:
        raise ValueError("budget must match the reference output length")
    h, length = row["history_tokens"], row["new_tokens"]
    if row.get("kind") != ("reprefill" if h else "prefill"):
        raise ValueError("kind disagrees with H")
    if h % 16 or not length or h + length != len(ids):
        raise ValueError("expected page-aligned H and exact L + H")
    if not row["max_output_tokens"] or len(ids) + row["max_output_tokens"] > 8192:
        raise ValueError("prompt + positive output budget must fit 8192")
    if "previous_request_id" not in row or row["previous_request_id"] != (
            previous["request_id"] if previous else None):
        raise ValueError("previous_request_id mismatch")
    if previous is None:
        if row["turn_index"] or h:
            raise ValueError("missing first turn")
    else:
        if row["turn_index"] != previous["turn_index"] + 1:
            raise ValueError("missing or out-of-order turn")
        if any(row[k] != previous[k] for k in SOURCE):
            raise ValueError("session source changed")
        # Preloaded code is present only in turn zero. Later prompts can shrink.
        prefix = previous["reference"]
        common = next((i for i, (a, b) in enumerate(zip(prefix, ids)) if a != b),
                      min(len(prefix), len(ids)))
        if h != common // 16 * 16:
            raise ValueError("H disagrees with previous prompt + reference output prefix")
    if row.get("next_request_id") is not None and (
            not isinstance(row["next_request_id"], str) or not row["next_request_id"].strip()):
        raise ValueError("next_request_id")
    if "next_request_id" in (previous or {}) and previous["next_request_id"] != row["request_id"]:
        raise ValueError("next_request_id mismatch")
    wait = _seconds(row.get("tool_wait_seconds", 0))
    earliest = previous["arrival_time"] + wait if previous else wait
    row["arrival_time"] = _seconds(row.get("arrival_time", earliest))
    if row["arrival_time"] < earliest - 1e-8:
        raise ValueError("arrival precedes tool wait")


def iter_reference(path, *, start=0, count=None):
    """Check predecessors even when only a later window is sent to P/D."""
    if start < 0 or (count is not None and count <= 0):
        raise ValueError("invalid reference window")
    sessions, seen, selected = {}, set(), 0
    with Path(path).open(encoding="utf-8") as stream:
        for index, line in enumerate(stream):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected object")
                session = row.get("session_id")
                _validate(row, sessions.get(session))
                if row["request_id"] in seen:
                    raise ValueError("duplicate request_id")
                seen.add(row["request_id"])
                sessions[session] = {k: row[k] for k in (
                    *SOURCE, "request_id", "turn_index", "arrival_time")}
                sessions[session]["reference"] = array("I", row["token_ids"] + row["reference_output_ids"])
                if "next_request_id" in row:
                    sessions[session]["next_request_id"] = row["next_request_id"]
                if index >= start:
                    yield _parse_item(row, index)
                    selected += 1
                    if selected == count:
                        break
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{index + 1}: {exc}") from exc
    if count is None and any(r.get("next_request_id") for r in sessions.values()):
        raise ValueError("missing declared successor")
    if not selected or (count is not None and selected != count):
        raise ValueError("incomplete or empty reference window")


def load_reference(path, *, start=0, count=None):
    """Rebase a sliced window without changing relative arrival offsets."""
    records = list(iter_reference(path, start=start, count=count))
    origin = min(r.arrival_time for r in records) if start else 0
    return [replace(r, arrival_time=r.arrival_time - origin) for r in records]


def check_config(config, *, executing):
    if not config.limits or config.max_model_len != 8192 or config.block != 16:
        raise ValueError("reference replay requires v4, 8192 context and 16-token pages")
    if config.model["revision"] != "a09a35458c702b33eeacc393d103063234e8bc28":
        raise ValueError("model revision differs from the reference tokenizer")
    if executing and not config.data.get("read_only_history"):
        raise ValueError("reference replay requires read_only_history=true")
