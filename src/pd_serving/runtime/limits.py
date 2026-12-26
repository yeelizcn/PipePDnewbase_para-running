"""v4 admission limits. No execution section selects ver3 compatibility."""


def limits(data):
    if "execution" not in data:
        return {}
    e = data["execution"]
    if (e["version"], e["p_mode"]) != (VERSION, MODE):
        raise ValueError("wrong development tree for execution mode")
    for k in (
        "enable_chunked_prefill",
        "enable_history_aware_batching",
        "enable_dynamic_incoming_grouping",
    ):
        if e.get(k, False) is not False:
            raise ValueError(k)
    if (
        data["grouping"]["strategy"] != "prefill_pipeline"
        or data["grouping"]["reprefill_strategy"] != "reprefill_pipeline"
    ):
        raise ValueError("v4 requires ver3 pipeline planners")
    p = data["prediction"]
    if p["rho"].get("1", 1) != 1:
        raise ValueError("rho(1) must equal one")
    if not p["preserve_single_request_model"] or data["tensor_parallel_size"] != 1:
        raise ValueError("v4 requires single request model and TP=1")
    if data.get("history_export_mode") != "async" or data["grouping"].get("send_after_forward"):
        raise ValueError("v4 requires async exports and paged write hooks")
    scenario = e.get("calibration_scenario", "duplex")
    if scenario not in ("compute", "preloaded", "duplex"):
        raise ValueError("invalid calibration scenario")
    c = data["communication"].copy()
    a = data["admission"].copy()
    for name in ("max_pinned_memory_bytes", "max_inflight_kv_bytes", "max_gpu_buffer_bytes"):
        if a[name] is None:
            a[name] = (2048 if name == "max_gpu_buffer_bytes" else 512) * 2**20
    for name in ("prefill", "reprefill"):
        q = data[name]
        if q["batch_wait_ms"] != 0:
            raise ValueError("active batching delay forbidden")
        for key in ("max_concurrent_requests", "max_batch_size", "max_new_tokens_per_batch"):
            if type(q[key]) is not int or q[key] <= 0:
                raise ValueError(key)
    d = data["decode"]
    for n in [*a.values(), *c.values(), d["max_active_sequences"], e["compute_streams"]]:
        if type(n) is not int or n <= 0:
            raise ValueError("expected positive integral resource limits")
    if c["max_pending_transfers"] < 2:
        raise ValueError("reserve one slot per direction")
    key = "max_concurrent_requests" if MODE == "independent" else "max_batch_size"
    width = max(data[k][key] for k in ("prefill", "reprefill"))
    return dict(
        **a,
        **c,
        calibration_scenario=scenario,
        mode=MODE,
        width=width,
        compute_streams=e["compute_streams"] if MODE == "independent" else 1,
        decode_slots=min(d["max_active_sequences"], a["max_decode_sequences_per_replica"])
        if d["continuous_batching"]
        else 1,
    )


VERSION = "4.1"
MODE = "independent"
