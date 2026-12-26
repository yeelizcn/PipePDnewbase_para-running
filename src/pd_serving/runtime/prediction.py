"""Post-dispatch predictions only. SJF always sees ver3 estimates."""

from dataclasses import replace
from math import isfinite
from ..impl._pipeline_merge import merge_outgoing
from ..impl.reprefill_pipeline import _GroupTiming
from .layer_planner import LayerGroup, TaskLayerPlan, validate_ranges


def features(requests):
    pairs = [(r.new_tokens, r.history_tokens) for r in requests]
    return (
        len(pairs),
        sum(l for l, h in pairs),
        sum(h for l, h in pairs),
        sum(l * h + l * (l + 1) // 2 for l, h in pairs),
    )


def batch_gamma(cost, x, beta_b, beta=None):
    b, l, h, a = x
    d = cost.d_model
    base, proj, linear, att, read = (
        beta
        if beta is not None
        else (
            cost.layer_fixed_seconds,
            cost.projection_coeff,
            cost.linear_coeff,
            cost.attention_coeff,
            cost.history_coeff,
        )
    )
    return (
        base
        + beta_b * (b - 1)
        + proj * (8 * l * d * d + 6 * l * d * cost.d_ff)
        + linear * l
        + max(4 * att * d * a, read * h)
    )


def link(grouping, prediction, direction, count, route):
    key = f"{direction}:{count}:{route}"
    hit = prediction["links"].get(key) if prediction["communication_calibration_enabled"] else None
    a, b = (
        hit if hit is not None else (grouping["launch_seconds"], grouping["bandwidth_bytes_per_second"])
    )
    if not (isfinite(a) and a >= 0 and isfinite(b) and b > 0):
        raise ValueError("invalid communication parameters")
    return a, b, hit is not None


def predict(requests, config, cost, concurrency, routes):
    pred = config.data["prediction"]
    g = config.data["grouping"]
    b, l, h, a = x = features(requests)
    if not b or len(routes) != b or len({r.kind for r in requests}) != 1:
        raise ValueError("invalid forward")
    first = requests[0].layer_plan
    compute, kappa = first.layer_compute_seconds, first.kv_ready_seconds
    n = len(compute)
    metadata = dict(
        batch_new_tokens=l,
        batch_history_tokens=h,
        batch_attention_work=a,
        planned_concurrency=concurrency,
        calibration_status="diagnostic_only",
    )
    if b == 1 and concurrency == 1:
        return requests, dict(metadata, compute_model="ver3", communication_model="ver3")
    if b == 1:
        rho = pred["rho"].get(str(concurrency)) if pred["concurrency_correction_enabled"] else None
        metadata["compute_model"] = "rho" if rho is not None else "single_fallback"
        if rho is not None:
            if not isfinite(rho) or rho <= 0:
                raise ValueError("invalid rho")
            compute = tuple(t * rho for t in compute)
            if kappa and kappa > min(compute):
                kappa = None
    else:
        bins = pred["batch_bins"] if pred["batch_calibration_enabled"] else []
        match = next(
            (
                item
                for item in bins
                if item["fingerprint"] == config.fingerprint
                and item["hardware"] == pred.get("hardware")
                and all(lo <= value <= hi for (lo, hi), value in zip(item["domain"], x, strict=True))
            ),
            None,
        )
        metadata["compute_model"] = (
            "batch_bin" if match else ("out_of_domain" if bins else "batch_base_unfitted")
        )
        params = match or {}
        gamma = batch_gamma(cost, x, params.get("beta_b", 0), params.get("beta")) + params.get(
            "delta", 0
        )
        weights = g.get("layer_compute_weights") or [1] * n
        compute = tuple(gamma * n * w / sum(weights) for w in weights)
        phi = params.get("phi")
        kappa = None if phi is None else phi[0] + phi[1] * l + phi[2] * (b - 1)
    if any(not isfinite(t) or t <= 0 for t in compute) or (
        kappa is not None and not 0 < kappa <= min(compute)
    ):
        raise ValueError("invalid gamma or kappa")
    profiles = []
    arrivals = [0.0] * n
    hits = []
    for req, route in zip(requests, routes):
        incoming = []
        wire = 0.0
        if req.history_tokens:
            alpha, bw, hit = link(g, pred, "d_to_p", concurrency, route)
            hits.append(hit)
            for part in req.layer_plan.d_to_p:
                duration = alpha + part.byte_size / bw
                incoming.append(replace(part, transfer_seconds=duration))
                wire += duration
                for i in range(part.start, part.end):
                    arrivals[i] = max(arrivals[i], wire)
        alpha, bw, hit = link(g, pred, "p_to_d", concurrency, route)
        hits.append(hit)
        profiles.append((tuple(incoming), alpha, bw))
    metadata["communication_model"] = "profile" if all(hits) else "reference_unfitted"
    if not pred["allow_uncalibrated_fallback"] and (
        not all(hits) or metadata["compute_model"] not in ("batch_bin", "rho")
    ):
        raise ValueError("missing calibration for this shape or route")
    starts, ends = [], []
    done = 0.0
    for t, arrival in zip(compute, arrivals):
        starts.append(max(done, arrival))
        done = starts[-1] + t
        ends.append(done)
    result = []
    for req, (incoming, alpha, bw) in zip(requests, profiles):
        per = 4 * req.new_tokens * (config.model["num_kv_heads"] // config.tp) * config.model["head_dim"]

        def timeline(ranges):
            rows = []
            wire = 0.0
            for i, j in ranges:
                size = per * (j - i)
                if size > g["max_group_bytes"]:
                    raise ValueError("group capacity exceeded")
                duration = alpha + size / bw
                send = max(wire, ends[j - 1] if kappa is None else starts[j - 1] + kappa)
                wire = send + duration
                if not isfinite(wire):
                    raise ValueError("pipeline overflow")
                rows.append(
                    _GroupTiming(i, j, size, sum(compute[i:j]), duration, starts[i], ends[j - 1], send)
                )
            return rows, max(wire, done)

        if g.get("p_to_d_ranges") is not None:
            rows, finish = timeline(validate_ranges(g["p_to_d_ranges"], n))
        else:
            rows, finish = merge_outgoing(
                [(i, i + 1) for i in range(n)],
                timeline,
                launch_seconds=alpha,
                max_group_bytes=g["max_group_bytes"],
            )
        output = tuple(LayerGroup(r.start, r.end, r.byte_size, r.transfer_seconds) for r in rows)
        plan = TaskLayerPlan(req.request_id, output, incoming, finish, done, kappa, compute)
        result.append(replace(req, layer_plan=plan))
    return result, metadata
