"""从 P 节点 CUDA 数据拟合可识别的 token、attention、history 和 phi0 系数。

只按 GPU UUID、模型、精度、TP 和运行时版本分组；不会把 A6000 与 A5000
的记录混在一起。候选配置还必须通过独立留出集的 10% 误差验收。
"""

import argparse
import csv
from collections import Counter, defaultdict
import glob
import hashlib
import json
import math
import sys
from pathlib import Path


def read_samples(patterns):
    """排除预热、旧计时和异常记录；同一请求各层取均值，不重复计为请求。"""
    requests, rejected, seen = {}, Counter(), set()
    files = sorted({name for pattern in patterns for name in glob.glob(pattern, recursive=True)})
    for filename in files:
        with open(filename, encoding="utf-8") as stream:
            for line in stream:
                try:
                    # Windows 上从多文件日志拼接出来的快照可能带有
                    # ``path:`` 前缀；保留原始文件名但只解析 JSON 对象。
                    if not line.lstrip().startswith("{"):
                        line = line[line.find("{"):]
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("record must be an object")
                    if row.get("record_type") != "compute_interval" or row.get("scope") != "layer":
                        continue
                    if row.get("warmup") is not False:
                        rejected["warmup_or_unmarked"] += 1
                        continue
                    if row.get("timing_schema") != 3 or row.get("chunked_prefill") is not False:
                        rejected["old_or_chunked_timing"] += 1
                        continue
                    values = [row[k] for k in ("actual_L", "actual_H", "d_model", "d_ff",
                                               "layer_model_seconds", "cuda_seconds")]
                    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in values):
                        raise ValueError("nonfinite")
                    if (row["actual_L"] <= 0 or row["actual_H"] < 0
                            or not 0 < row["layer_model_seconds"] <= row["cuda_seconds"]
                            or row["d_model"] <= 0 or row["d_ff"] <= 0
                            or not isinstance(row["num_layers"], int) or row["num_layers"] <= 0
                            or row.get("gpu_uuid") in (None, "", "unavailable")):
                        raise ValueError("invalid sample")
                    key = (row["experiment_id"], row["request_id"], row["rank"], row["gpu_uuid"])
                    identity = (*key, row["layer"])
                    if identity in seen:
                        rejected["duplicate"] += 1
                        continue
                    seen.add(identity)
                    item = requests.setdefault(key, {"row": row, "layers": {}})
                    if any(row.get(k) != item["row"].get(k) for k in (
                            "actual_L", "actual_H", "num_layers", "d_model", "d_ff",
                            "model", "revision", "dtype", "tp", "fingerprint",
                            "max_num_batched_tokens", "gpu_name")):
                        item["invalid"] = True
                        raise ValueError("inconsistent request")
                    item["layers"][row["layer"]] = row["layer_model_seconds"]
                except (ValueError, KeyError, TypeError):
                    rejected["invalid"] += 1
    groups = defaultdict(list)
    for item in requests.values():
        row, layers = item["row"], item["layers"]
        if item.get("invalid") or set(layers) != set(range(row["num_layers"])):
            rejected["incomplete_request"] += 1
            continue
        # 物理卡、运行配置和精度不同的数据不混合拟合。
        keys = ("gpu_uuid", "gpu_name", "model", "revision", "dtype", "tp", "rank",
                "fingerprint", "max_num_batched_tokens", "vllm_version", "torch_version",
                "d_model", "d_ff", "num_layers")
        provenance = {k: row.get(k) for k in keys}
        group = json.dumps(provenance, sort_keys=True, ensure_ascii=False)
        groups[group].append({"experiment_id": row["experiment_id"],
                              "request_id": row["request_id"],
                              "kind": row.get("kind"), "L": row["actual_L"],
                              "H": row["actual_H"], "seconds": sum(layers.values()) / len(layers)})
    return groups, files, dict(rejected)


def fit_group(samples, provenance, *, bootstrap, seed):
    """多初值非负稳健拟合，按会话拆分验证，并检查两个 max 分支及局部秩。"""
    import numpy as np
    from scipy.optimize import least_squares
    from .measurements import formula_features

    samples = sorted(samples, key=lambda x: (x["experiment_id"], x["request_id"]))
    features = [formula_features(s["L"], s["H"], provenance["d_model"], provenance["d_ff"])
                for s in samples]
    # For one fixed model, projection_work = C_p * L.  Therefore alpha_proj
    # and gamma2 are collinear and cannot be estimated independently.  Fit the
    # identifiable combined token coefficient, then write the canonical form
    # alpha_proj = token_coeff / C_p and gamma2 = 0.
    projection_per_token = 8 * provenance["d_model"] ** 2 + 6 * provenance["d_model"] * provenance["d_ff"]
    x = np.array([[s["L"], f["attention_work"], s["H"]]
                  for f, s in zip(features, samples)], dtype=float)
    y = np.array([s["seconds"] for s in samples])
    # 参数缩放使秒/FLOP、秒/token 和秒的优化步长处于相似量级。
    scale = np.array([1e-6, 1e-12, 1e-6, 1e-3])
    unit = max(float(np.median(y)), 1e-12)
    bins = [(int(np.log2(s["L"])), int(np.log2(max(1, s["H"])))) for s in samples]

    def predict(p, data=x):
        token_coeff, alpha_attn, gamma1, phi0 = p * scale
        return phi0 + token_coeff * data[:, 0] + np.maximum(
            alpha_attn * data[:, 1], gamma1 * data[:, 2])

    def solve(indices):
        counts = Counter(bins[i] for i in indices)
        weights = np.array([1 / counts[bins[i]] for i in indices])
        weights /= weights.mean()
        def residual(p):
            return (predict(p)[indices] - y[indices]) / unit * np.sqrt(weights)
        token_bound = max(float(np.min(y[indices] / np.maximum(x[indices, 0], 1)))
                          / scale[0], 1e-8)
        attention_bound = max(float(np.min(y[indices] / np.maximum(x[indices, 1], 1)))
                              / scale[1], 1e-8)
        starts = []
        for fraction in (.1, .5, .95):
            token = token_bound * fraction
            for attn_fraction in (.5, 1.0, 1.5):
                attention = attention_bound * attn_fraction
                history = max(float(np.median((y[indices]
                                      - token * scale[0] * x[indices, 0]
                                      - attention * scale[1] * x[indices, 1])
                                      / np.maximum(x[indices, 2], 1))) / scale[2], 1e-8)
                for history_fraction in (.1, 10):
                    starts.append([token, attention, history * history_fraction, 1.0])
        options = [least_squares(residual, start, bounds=(0, np.inf), loss="soft_l1",
                                 f_scale=0.1, max_nfev=1000, x_scale="jac",
                                 ftol=1e-13, xtol=1e-13, gtol=1e-13)
                   for start in starts]
        return min(options, key=lambda result: result.cost)

    all_indices = np.arange(len(samples))
    full = solve(all_indices)
    parameters = full.x * scale
    prediction = predict(full.x)
    singular = np.linalg.svd(full.jac, compute_uv=False)
    rank = int(np.sum(singular > max(singular[0] * 1e-6, 1e-12)))
    token_coeff, alpha_attn, gamma1, _ = parameters
    alpha_proj = token_coeff / projection_per_token
    memory = gamma1 * x[:, 2] > alpha_attn * x[:, 1]
    warnings = []
    if not full.success:
        warnings.append("优化器未收敛，不能使用该参数配置")
    if len(samples) < 12:
        warnings.append("有效请求少于 12；参数仅作诊断，不导出候选配置")
    if rank < 4:
        warnings.append("可识别参数不足：缩放后的拟合 Jacobian 秩不足")
    if not memory.any():
        warnings.append("未覆盖历史读取主导分支，gamma1 不能由当前数据确定")
    if memory.all():
        warnings.append("未覆盖注意力计算主导分支，alpha 与 gamma2 存在混淆")
    # 同一会话（turn 后缀之前）固定归入同一个验证子集。
    validation_mask = np.array([int.from_bytes(hashlib.sha256(
        (s["experiment_id"] + s["request_id"].rsplit("-turn-", 1)[0]).encode()).digest()[:4],
        "big") % 5 == 0 for s in samples])
    validation = None
    validation_predictions = {}
    if validation_mask.sum() >= 2 and (~validation_mask).sum() >= 6:
        training_fit = solve(all_indices[~validation_mask])
        if not training_fit.success:
            warnings.append("留出验证的训练优化未收敛")
        pred = predict(training_fit.x)
        relative = np.abs(pred[validation_mask] - y[validation_mask]) / y[validation_mask]
        validation = {"requests": int(validation_mask.sum()),
                      "mae_seconds": float(np.abs(pred[validation_mask] - y[validation_mask]).mean()),
                      "median_relative_error": float(np.median(relative)),
                      "p95_relative_error": float(np.quantile(relative, .95))}
        validation_predictions = {int(i): float(pred[i]) for i in all_indices[validation_mask]}
        validation["mape"] = float(relative.mean())
        validation["p95_relative_error"] = float(np.quantile(relative, .95))
        if validation["mape"] > .10 or validation["p95_relative_error"] > .10:
            warnings.append("留出集 MAPE 或 p95 相对误差超过 10%，不能用于论文调度验收")
    else:
        warnings.append("独立验证请求不足")
    intervals = None
    # 按会话重采样，避免把同一会话多轮请求当作相互独立的样本。
    sessions = defaultdict(list)
    for i, sample in enumerate(samples):
        sessions[(sample["experiment_id"], sample["request_id"].rsplit("-turn-", 1)[0])].append(i)
    clusters = list(sessions.values())
    if rank == 5 and len(samples) >= 12 and bootstrap:
        rng = np.random.default_rng(seed)
        estimates = [solve(np.concatenate([clusters[i] for i in rng.choice(
            len(clusters), size=len(clusters), replace=True)])).x * scale
                     for _ in range(bootstrap)]
        intervals = np.quantile(estimates, [.025, .975], axis=0).T.tolist()
        for value, interval in zip(parameters, intervals):
            if interval[1] - interval[0] > max(float(value), 1e-30):
                warnings.append("至少一个参数的 bootstrap 区间较宽，需增加 L/H 覆盖或采样")
                break
    if bootstrap < 20:
        warnings.append("bootstrap 次数少于 20，置信区间不足以验收参数")
    names = ("alpha_proj_seconds_per_flop", "alpha_attn_seconds_per_flop",
             "gamma1_seconds_per_token", "gamma2_seconds_per_token",
             "phi0_seconds_per_layer")
    # gamma2 is set to zero in the canonical representation because it is
    # mathematically interchangeable with alpha_proj for a fixed model.
    reported_parameters = np.array([alpha_proj, alpha_attn, gamma1, 0.0, parameters[3]])
    reported_intervals = None
    if intervals is not None:
        reported_intervals = [[float(value), float(value)] for value in reported_parameters]
        reported_intervals[0] = [float(intervals[0][0] / projection_per_token),
                                 float(intervals[0][1] / projection_per_token)]
        reported_intervals[1] = [float(x) for x in intervals[1]]
        reported_intervals[2] = [float(x) for x in intervals[2]]
        reported_intervals[3] = [0.0, 0.0]
        reported_intervals[4] = [float(x) for x in intervals[3]]
    result = {"provenance": provenance, "requests": len(samples),
              "prefill_requests": sum(s["kind"] == "prefill" for s in samples),
              "reprefill_requests": sum(s["kind"] == "reprefill" for s in samples),
              "L_range": [int(x[:, 0].min()), int(x[:, 0].max())],
              "H_range": [int(x[:, 2].min()), int(x[:, 2].max())],
              "diagnostic_estimates": dict(zip(names, map(float, reported_parameters))),
              "bootstrap_95_percent_intervals": dict(zip(names, reported_intervals)) if reported_intervals else None,
              "jacobian_rank": rank, "history_branch_requests": int(memory.sum()),
              "attention_branch_requests": int((~memory).sum()), "validation": validation,
              "optimizer_success": bool(full.success), "warnings": warnings,
              "candidate_ready": not warnings and bool(full.success)}
    rows = [{**s, "fitted_seconds": float(prediction[i]),
             "residual_seconds": float(y[i] - prediction[i]),
             "heldout_predicted_seconds": validation_predictions.get(i),
             "history_branch": bool(memory[i])} for i, s in enumerate(samples)]
    return result, rows


def main():
    """读取 P 节点测量文件，导出诊断、独立验证和可用时的候选 YAML。"""
    # Windows 重定向终端可能默认 GBK；只调整当前输出流，不修改环境变量。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", default=["logs/calibration*.jsonl"])
    parser.add_argument("--output", type=Path, default=Path("outputs/calibration-fit"))
    parser.add_argument("--bootstrap", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bootstrap < 0:
        parser.error("bootstrap 必须非负")
    groups, files, rejected = read_samples(args.input)
    args.output.mkdir(parents=True, exist_ok=True)
    for stale in args.output.glob("group-*.candidate.yaml"):
        stale.unlink()
    report = {"formula": "phi0 + token_coeff*L + max(alpha_attn*Xa, gamma1*H)",
              "status": "no_usable_samples", "files": files, "rejected": rejected, "groups": [],
              "note": "按论文公式计 FLOPs，未自动修正 GQA；每个 GPU UUID 和运行配置单独拟合。"
                      "固定模型下 Xp 与 L 共线，输出采用 alpha_proj=token_coeff/Cp、gamma2=0 的规范表示。"
                      "不修改服务配置；只有通过留出集 10% 验收才导出 candidate。"}
    for index, (key, samples) in enumerate(sorted(groups.items())):
        try:
            result, rows = fit_group(samples, json.loads(key), bootstrap=args.bootstrap, seed=args.seed)
        except ImportError as exc:
            raise SystemExit("请安装校准依赖：python -m pip install -e '.[calibration]'") from exc
        result["group_id"] = index
        report["groups"].append(result)
        with (args.output / f"group-{index}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        candidate = args.output / f"group-{index}.candidate.yaml"
        candidate.unlink(missing_ok=True)
        if result["candidate_ready"]:
            import yaml
            p = result["diagnostic_estimates"]
            candidate.write_text(yaml.safe_dump({"cost_model": {
              "projection_coeff": p["alpha_proj_seconds_per_flop"],
                "attention_coeff": p["alpha_attn_seconds_per_flop"],
                "linear_coeff": p["gamma2_seconds_per_token"],
                "history_coeff": p["gamma1_seconds_per_token"],
                "layer_fixed_seconds": p["phi0_seconds_per_layer"]}}), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False), flush=True)
    if groups:
        report["status"] = "candidate_available" if any(
            r["candidate_ready"] for r in report["groups"]) else "diagnostic_only"
    (args.output / "fit_result.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"拟合状态：{report['status']}；报告：{args.output / 'fit_result.json'}", flush=True)


if __name__ == "__main__":
    main()
