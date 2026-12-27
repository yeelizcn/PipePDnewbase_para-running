"""实验原始数据输出；不将 RPC 耗时或模拟结果当作计算 alpha 的测量值。"""

import csv
from dataclasses import asdict
import json
from pathlib import Path
import threading
import time


_WRITE_LOCK = threading.Lock()


def formula_features(length, history, d_model, d_ff):
    """返回单层公式自变量；使用全模型维度，不擅自按 TP 除 FLOPs。"""
    return {
        "projection_work": 8 * length * d_model**2 + 6 * length * d_model * d_ff,
        "qkv_work": 6 * length * d_model**2,
        "o_projection_work": 2 * length * d_model**2,
        "mlp_work": 6 * length * d_model * d_ff,
        "attention_work": 4 * d_model * (length * history + length * (length + 1) // 2),
        "linear_tokens": length,
        "history_tokens": history,
    }


def append_measurements(prefix, rank, rows):
    """每个 worker 独立 JSONL，线程间整批写入；只保存计时和形状元数据。"""
    import os
    if not prefix or not rows:
        return
    path = Path(f"{prefix}.pid{os.getpid()}.rank{rank}.jsonl")
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps({"recorded_at_unix_ns": time.time_ns(),
                                         "rank": rank, **row}, ensure_ascii=False) + "\n")


def write_request_metrics(path, result, cost_model, *, experiment_id, backend,
                          model, tp, arrival_rate, arrival_seed, plans):
    """导出成功批次的任务 CSV 与配置快照；GPU 原始数据另存于服务节点。"""
    path = Path(path)
    rows = []
    for request in (*result.plan.prefill, *result.plan.reprefill):
        timing = result.timings[request.request_id]
        plan = plans[request.request_id].layer_plan
        rows.append({
            "experiment_id": experiment_id, "backend": backend,
            "request_id": request.request_id, "kind": request.kind.value,
            "L": request.new_tokens, "H": request.history_tokens,
            "session_id": request.session_id, "turn_index": request.turn_index,
            "max_output_tokens": request.max_output_tokens,
            "d_model": cost_model.d_model, "d_ff": cost_model.d_ff,
            "num_layers": cost_model.num_layers, "tp": tp,
            **formula_features(request.new_tokens, request.history_tokens,
                               cost_model.d_model, cost_model.d_ff),
            **asdict(timing),
            "events": json.dumps(timing.events, ensure_ascii=False),
            **{key: val for key, val in timing.events.items() if not isinstance(val, (list, dict))
               and key not in {"request_id", "experiment_id"}},
            "gpu_ids": json.dumps(timing.gpu_ids),
            "queue_seconds": timing.dispatched_at - timing.arrival_at,
            "planning_and_history_seconds": timing.p_started_at - timing.dispatched_at,
            "p_rpc_seconds": timing.p_finished_at - timing.p_started_at,
            "p_to_d_seconds": ((timing.p_stage_finished_at or timing.p_finished_at)
                               - timing.p_finished_at),
            "d_decode_seconds": ((timing.d_finished_at or timing.completed_at)
                                 - (timing.d_started_at or timing.completed_at)),
            "end_to_end_seconds": (timing.events["E2E_ms"] / 1000 if "E2E_ms" in timing.events
                                    else timing.completed_at - timing.arrival_at),
            "scheduled_to_cleanup_seconds": timing.completed_at - timing.arrival_at,
            "p_to_d_ranges": json.dumps([[g.start, g.end] for g in plan.p_to_d]),
            "d_to_p_ranges": json.dumps([[g.start, g.end] for g in plan.d_to_p]),
            "compute_alpha_from_rpc_valid": False,
        })
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
    path.with_suffix(path.suffix + ".meta.json").write_text(json.dumps({
        "schema_version": 2, "experiment_id": experiment_id, "backend": backend,
        "replay": result.summary,
        "model": model, "cost_model": asdict(cost_model), "tp": tp,
        "arrival_rate": arrival_rate, "arrival_seed": arrival_seed,
        "bindings": [asdict(binding) for binding in result.bindings],
        "note": "CSV 时间是控制面墙钟时间。计算 alpha 使用 P 节点 CUDA 原始计时；模拟数据不能校准。",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
