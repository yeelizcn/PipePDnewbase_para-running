"""CPU-only preparation. Never starts serving or sends inference requests."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random

import yaml


def prepare(config, model_config, output, source=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)  # preserve previous preparations
    base = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    model_doc = yaml.safe_load(Path(model_config).read_text(encoding="utf-8"))
    model = model_doc["model"]
    lengths = (512, 800, 1024, 1200, 1600, 2000, 2500, 3000)
    source_rows = ([json.loads(line) for line in Path(source).read_text(encoding="utf-8-sig").splitlines()
                    if line.strip()] if source else None)
    if source_rows is not None:
        if not source_rows or any(not r.get("token_ids") for r in source_rows):
            raise ValueError("source must contain token_ids")
        if any(r.get("kind", "prefill") != "prefill" or r.get("history_tokens", 0) for r in source_rows):
            raise ValueError("This suite compares prefill only; repre needs a separate history-seeding suite")
    base["max_output_tokens"] = 8
    base["measurement"] = dict(base.get("measurement", {}), enabled=False)
    # Resolve against the source YAML, then relocate against the generated YAML.
    token = Path(base["token_file"])
    if not token.is_absolute():
        token = (Path(config).resolve().parent / token).resolve()
    base["token_file"] = os.path.relpath(token, output.resolve())
    tp = int(base["tensor_parallel_size"])
    if int(model["num_kv_heads"]) % tp:
        raise ValueError("num_kv_heads must be divisible by TP")
    longest = max(len(r["token_ids"]) for r in source_rows) if source_rows else max(lengths)
    if longest + base["max_output_tokens"] > base["max_model_len"]:
        raise ValueError("input plus output exceeds max_model_len")
    # Raw bytes per rank. Use one common cap for planner AND P/D connector.
    raw_bytes = (2 * longest * int(model["num_kv_heads"]) // tp
                 * int(model["head_dim"]) * 2 * int(model["num_layers"]))
    cap = max(64 * 1024**2, ((raw_bytes + 1024**2 - 1) // 1024**2) * 1024**2)
    base["grouping"] = dict(base["grouping"], max_group_bytes=cap,
                            d_to_p_ranges=None)
    modes = {
        "layer_by_layer": dict(strategy="placeholder", reprefill_strategy="placeholder",
                               p_to_d_ranges=[[i, i + 1] for i in range(int(model["num_layers"]))],
                               send_after_forward=False),
        "whole_forward": dict(strategy="prefill_pipeline", reprefill_strategy="reprefill_pipeline",
                              p_to_d_ranges=[[0, int(model["num_layers"])]], send_after_forward=True),
        "current": dict(strategy="prefill_pipeline", reprefill_strategy="reprefill_pipeline",
                        p_to_d_ranges=None, send_after_forward=False),
    }
    for mode, override in modes.items():
        cfg = copy.deepcopy(base)
        cfg["grouping"].update(override)
        cfg["trace_path"] = f"logs/baseline-{output.name}-{mode}"
        (output / f"{mode}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (output / "model.yaml").write_text(yaml.safe_dump(model_doc, sort_keys=False), encoding="utf-8")
    rng = random.Random(20261103)
    files = []
    # A single request per file avoids conflating per-request latency with queueing.
    for repeat in range(5):
        samples = source_rows if source_rows is not None else [dict(token_ids=[0] * n) for n in lengths]
        order = list(range(len(samples)))
        rng.shuffle(order)
        for index in order:
            ids = samples[index]["token_ids"]
            name = f"r{repeat}-s{index}-L{len(ids)}"
            row = dict(request_id=name, session_id=name, kind="prefill", prompt="",
                       token_ids=ids, new_tokens=len(ids), history_tokens=0, turn_index=0, arrival_time=0)
            path = output / f"{name}.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            files.append(dict(path=path.name, repeat=repeat, sample=index, L=len(ids),
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    # Warmups are separate and must never enter the summary statistics.
    for n in sorted({item["L"] for item in files}):
        ids = next(r["token_ids"] for r in source_rows if len(r["token_ids"]) == n) if source_rows else [0] * n
        row = dict(request_id=f"warmup-L{n}", session_id=f"warmup-L{n}", kind="prefill", prompt="",
                   token_ids=ids, new_tokens=n, history_tokens=0, turn_index=0, arrival_time=0)
        (output / f"warmup-L{n}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    manifest = dict(status="prepared_not_run", workload="prefill_only",
                    source=str(Path(source).resolve()) if source else "synthetic_zero_tokens_not_WildChat",
                    max_group_bytes=cap, largest_raw_group_bytes=raw_bytes,
                    files=files, modes=list(modes),
                    mode_order_by_round=[list(modes)[i % 3:] + list(modes)[:i % 3] for i in range(5)])
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-config", default="configs/model.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", help="Optional real tokenized prefill JSONL; otherwise synthetic probes")
    args = parser.parse_args()
    result = prepare(args.config, args.model_config, args.output, args.source)
    print(json.dumps({key: result[key] for key in ("status", "source", "max_group_bytes")}, indent=2))
