"""NeuBox binding and read-only ownership checks; no submit/cancel code here."""

import getpass
import json
import math
import os
import re
import subprocess
import sys


ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,100}")
ACTIVE = {"queued", "running", "pending", "starting", "launching"}
VISIBILITY = ("ASCEND_RT_VISIBLE_DEVICES", "ASCEND_VISIBLE_DEVICES")
CLI = "/usr/local/bin/neubox"


def cli(*argv):
    return json.loads(subprocess.run([CLI, "--json", *argv], check=True, timeout=30,
                                     stdin=subprocess.DEVNULL, capture_output=True,
                                     encoding="utf-8").stdout)


def task_rows(campaign_marker):
    if not ID.fullmatch(campaign_marker):
        raise ValueError("unsafe Worker marker")
    rows = cli("tasks", "--all", "-u", getpass.getuser(), "--command", re.escape(campaign_marker))["queue"]
    return [r for r in rows if r.get("user_id") == getpass.getuser()
            and r.get("kind") == "task" and r.get("mode") == "argv"
            and isinstance(r.get("command_argv"), list) and campaign_marker in r["command_argv"]]


def bind(marker, count):
    if count not in (1, 2, 8) or "torch" in sys.modules or "torch_npu" in sys.modules:
        raise RuntimeError("allocate visibility only in a fresh bounded phase")
    rows = [r for r in task_rows(marker) if r.get("status") == "running"]
    if len(rows) != 1:
        raise RuntimeError("expected a unique running owned Worker task")
    row, = rows
    identifiers = row.get("devices", [])
    id_ = row.get("task_id")
    if (row.get("device_num") != 8 or not isinstance(identifiers, list)
            or not all(isinstance(i, str) and i for i in identifiers)
            or len(identifiers) != 8 or len(set(identifiers)) != 8 or not id_):
        raise RuntimeError("expected exactly eight mapped devices under the parent task")
    raw = {}
    for device in cli("devices")["devices"]:
        key, npu_id = device.get("device"), device.get("npu_id")
        if key not in identifiers:
            continue
        if (key in raw or device.get("mapping_certain") is not True or device.get("identity_ambiguous")
                or not re.fullmatch(r"[0-9]+", str(npu_id))):
            raise RuntimeError("ambiguous assigned device mapping")
        raw[key] = int(npu_id)
    if set(raw) != set(identifiers) or len(set(raw.values())) != 8:
        raise RuntimeError("cannot prove distinct assigned devices")
    universe = tuple(sorted(raw.values()))
    subset = universe[:count]
    masks = [{str(i) for i in candidates} for candidates in (universe, subset)]
    for key in VISIBILITY:
        if key in os.environ:
            parts = os.environ[key].split(",")
            if len(parts) != len(set(parts)) or set(parts) not in masks:
                raise RuntimeError(f"inherited {key} would have to be widened or remapped")
    for key in VISIBILITY:
        if key in os.environ or key.startswith("ASCEND_RT_"):
            os.environ[key] = ",".join(map(str, subset))
    start = row.get("execution_started_at") or row.get("started_at")
    limit = row.get("effective_timeout_seconds")
    if not all(type(i) in (int, float) and math.isfinite(i) and i > 0 for i in (start, limit)):
        raise RuntimeError("missing effective allocation deadline")
    return dict(task_id=id_, assigned_devices=subset, effective_timeout_seconds=limit,
                execution_start_epoch=start)
