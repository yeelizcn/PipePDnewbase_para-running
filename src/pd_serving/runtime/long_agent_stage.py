"""Device-attested stage commands. No NeuBox submit or independent card request."""

import argparse
import asyncio
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

from ..input.long_agent import Workload, load_frozen
from .long_agent import replay, write_json
from .long_agent_geometry import Geometry
from .long_agent_p import VERSION_MODE, Mode
from .long_agent_worker import bind


VERSION = "4.1" if VERSION_MODE is Mode.INDEPENDENT else "4.2"


def select(workload, count):
    selected = workload.sessions[:count]
    return Workload(workload.sha256, selected, sum(map(len, selected)),
                    len({s[0].instance_id for s in selected}),
                    sum(t.budget for s in selected for t in s))


def preflight(a):
    model = Geometry.load(a.model)
    workload = load_frozen(a.dataset/"data.jsonl")
    sample = load_frozen(a.dataset/"sample.jsonl", sample=True)
    all_calls = {t.request_id:t for s in workload.sessions for t in s}
    if any(all_calls.get(t.request_id) != t for s in sample.sessions for t in s):
        raise RuntimeError("published sample is not a subset of frozen full release")
    a.output.mkdir()
    with (a.output/"normalized.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
        for rank, s in enumerate(workload.sessions):
            for t in s:
                ids = json.dumps(list(t.token_ids), separators=(",", ":")).encode("utf-8")
                row = {"session_rank": rank, "d_replica": rank % 4, "request_id": t.request_id,
                       "instance_id": t.instance_id, "session_id": t.session_id, "traj_id": t.traj_id,
                       "input_tokens": len(t.token_ids), "input_json_sha256": hashlib.sha256(ids).hexdigest(),
                       "previous_request_id": t.previous_request_id, "turn_index": t.turn_index,
                       "kind": t.kind, "H_ref": t.h_ref, "max_output_tokens": t.budget}
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True)+"\n")
    write_json(a.output/"preflight.json", {"status": "CPU_INPUT_PREFLIGHT_PASS", "version": VERSION,
                                          "mode": VERSION_MODE, "data_sha256": workload.sha256,
                                          "sample_sha256": sample.sha256, "calls": workload.calls,
                                          "tasks": workload.tasks, "sessions": len(workload.sessions),
                                          "total_budget": workload.budget, "geometry": asdict(model),
                                          "kv_bytes_per_token": model.kv_bytes_per_token})


def validated_calibration(calibration, worker, source, g):
    from .long_agent_numerics import planning_options

    # Both versions may share one allocation and identical model dimensions.
    # Neither is sufficient to identify the actual split/transport calibration.
    if (not source or calibration.get("task_id") != worker["task_id"]
            or calibration.get("snapshot") != source or calibration.get("mode") != VERSION_MODE
            or calibration.get("transport") != "pinned_host_two_leg"):
        raise RuntimeError("foreign split calibration")
    options = calibration["options"]
    bw, slope = options["bandwidth_bytes_per_second"], options["linear_coeff"]
    if not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in (bw, slope)):
        raise RuntimeError("invalid split calibration")
    expected = planning_options(g, bandwidth=bw, launch_seconds=0, layer_seconds_per_linear_token=slope)
    if options != expected:
        raise RuntimeError("split calibration geometry or model mismatch")
    return expected


async def measured(a, output, report, worker):
    from ..impl.long_agent_npu import AscendDeviceOps
    from .long_agent_backend import PipePDLongBackend

    build_started = time.monotonic()
    device = AscendDeviceOps(a.model, devices=tuple(range(8)), trace=report,
                             inject_delay=a.phase == "smoke")
    build_seconds = time.monotonic()-build_started
    g = device.g
    calibration = json.loads(a.calibration.read_text(encoding="utf-8"))
    options = validated_calibration(calibration, worker, a.source, g)
    if a.phase == "sample":
        workload = load_frozen(a.dataset/"sample.jsonl", sample=True)
    else:
        built = load_frozen(a.dataset/"data.jsonl")
        workload = select(built, {"smoke":32, "pilot":64}.get(a.phase))
        if a.phase == "formal":
            gate = json.loads(a.formal_gate.read_text(encoding="utf-8"))
            if (gate.get("status") != "PASS" or gate.get("task_id") != worker["task_id"]
                    or gate.get("data_sha256") != workload.sha256):
                raise RuntimeError("formal gate does not attest this allocation and workload")
            async with PipePDLongBackend(device, options) as backend:
                await replay(select(built, 32), backend, output/"warmup", run_id=a.run_id+"-warm",
                             system=f"PipePD {VERSION}", evidence_class="npu_candidate",
                             kv_bytes_per_token=g.kv_bytes_per_token)
            # New empty orchestration and no live D history; preserve loaded weights.
            if device.tickets or any(d.slots for d in device.decoders):
                raise RuntimeError("warmup leaked business KV/leases")
    async with PipePDLongBackend(device, options) as backend:
        result = await replay(workload, backend, output/"run", run_id=a.run_id,
                              system=f"PipePD {VERSION}", evidence_class="npu_candidate",
                              kv_bytes_per_token=g.kv_bytes_per_token,
                              metadata={"phase": a.phase, "build_seconds": build_seconds,
                                        "transport": "pinned_host_two_leg", "precision":"bf16",
                                        "mode": VERSION_MODE, "physical_devices": worker["assigned_devices"],
                                        "task_id": worker["task_id"], "snapshot": a.source})
    if a.phase == "smoke":
        device.history_probe.require_complete()
    if device.tickets or any(d.slots for d in device.decoders):
        raise RuntimeError("unfinished D session or transfer lease")
    memory = []
    for m in (*device.p, *device.d):
        props = device.torch.npu.get_device_properties(m.device)
        reserved = device.torch.npu.max_memory_reserved(m.device)
        memory.append({"device": m.index, "reserved_peak_bytes": reserved,
                       "capacity_bytes": props.total_memory, "remaining": 1-reserved/props.total_memory})
    write_json(output/"runtime.json", {"phase": a.phase, "task_id": worker["task_id"],
                                      "devices": memory, "drained": True, "manifest": result})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("preflight", "operator", "split", "sample", "smoke", "pilot", "formal"))
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--allocation-run-id")
    p.add_argument("--run-id")
    p.add_argument("--source")
    p.add_argument("--calibration", type=Path)
    p.add_argument("--formal-gate", type=Path)
    a = p.parse_args()
    if a.phase == "preflight":
        preflight(a)
        return
    if not a.allocation_run_id or not a.run_id:
        p.error("allocated phases require task marker and run ID")
    if a.phase == "split" and not a.source:
        p.error("split calibration requires a source SHA")
    if a.phase not in {"operator", "split"} and not (a.calibration and a.source):
        p.error("eight-card stages require measured calibration and source SHA")
    if a.phase == "formal" and not a.formal_gate:
        p.error("formal phase requires the gate artifact")
    worker = bind(a.allocation_run_id, {"operator": 1, "split": 2}.get(a.phase, 8))
    a.output.mkdir()
    write_json(a.output/"worker.json", worker)
    import torch
    import torch_npu
    if torch.npu.device_count() != len(worker["assigned_devices"]):
        raise RuntimeError("toolkit device count disagrees with Worker mapping")
    torch.set_num_threads(2)
    torch.manual_seed(20261228)
    with (a.output/"mechanism.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        def report(row):
            print(json.dumps(row, allow_nan=False), file=stream)
        if a.phase == "operator":
            from .long_agent_numerics import operator_probe
            operator_probe(torch, torch_npu, Geometry.load(a.model), report=report)
        elif a.phase == "split":
            from .long_agent_numerics import split_probe
            measured_config = asyncio.run(split_probe(a.model, report=report))
            write_json(a.output/"calibration.json", {"task_id": worker["task_id"], "snapshot": a.source,
                                                     "mode": VERSION_MODE, "transport": "pinned_host_two_leg",
                                                     "options": measured_config})
        else:
            asyncio.run(measured(a, a.output, report, worker))
    write_json(a.output/"stage-exit.json", {"status":"passed", "phase":a.phase,
                                          "task_id":worker["task_id"], "run_id":a.run_id})


if __name__ == "__main__":
    main()
