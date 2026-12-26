"""Open-loop admission; one explicit P submission per actual forward."""

import asyncio
from dataclasses import replace
from time import monotonic_ns
from uuid import uuid4

from ..interfaces import PrefillOutput, TransferDirection
from ..scheduler import RequestKind
from .dataset_runner import DatasetRunResult, RequestTiming
from .prediction import predict
from .timeline import current, identity, merge_workers, throughput


def take(queue, now, limit, budget):
    batch = []
    used = 0
    while len(batch) < limit:
        req = queue.pop_next(now, remaining=budget - used if batch else None)
        if req is None:
            break
        batch.append(req)
        used += req.new_tokens
    return batch


async def run(
    engine, requests, workers, bindings, plan, finalize, clock, start_time, preserve_arrival_times
):
    d = engine.d_cluster
    cfg = d.config
    limits = cfg.limits
    mode = limits["mode"]
    window = uuid4().hex
    changed = asyncio.Event()
    inflight = outputs = exports = 0
    active = [0] * len(workers)
    admitted = {}
    planned = {}
    timings = {}
    completed = []
    cancelled = []
    started = clock()
    waiting = sorted(requests, key=lambda r: r.arrival_time)
    queues = {RequestKind.PREFILL: engine.prefill_queue, RequestKind.REPREFILL: engine.reprefill_queue}

    def now():
        return start_time + clock() - started

    async def export(req, history):
        if not history:
            return
        try:
            await d.export_prepared_history(req, history)
            await engine.connector.transfer(req.request_id, TransferDirection.D_TO_P, history)
        except BaseException as exc:
            await engine.connector.fail(history, exc)
            raise

    async def member(index, req, target, history, events, submission, stamp, batch_left):
        nonlocal inflight, outputs, exports
        token = current.set(events)
        exporting = asyncio.create_task(export(req, history))
        client = workers[index].client
        key = {"handle": target.transfer_metadata["namespace"]}

        def free_compute():
            if req.request_id in batch_left:
                batch_left.remove(req.request_id)
                if not batch_left:
                    active[index] -= 1
                    changed.set()

        safe = False
        try:
            p_start = now()
            try:
                handles = await asyncio.shield(submission)
                if key["handle"] not in handles:
                    raise RuntimeError("worker did not accept forward")
                deadline = now() + cfg.timeout
                while True:
                    status = await client.history("p_status", key)
                    if status.get("compute_done") or status["state"] == "done":
                        free_compute()
                    if status["state"] != "pending":
                        break
                    if now() > deadline:
                        raise TimeoutError("P forward timed out")
                    await asyncio.sleep(0.005)
                if status["state"] != "done":
                    raise RuntimeError(status.get("error", "missing P job"))
                events.update(status)
                if status["actual_members"] != events["members"]:
                    raise RuntimeError("batch membership mismatch")
                await exporting
                await engine.connector.transfer(req.request_id, TransferDirection.P_TO_D, target)
                events["output_confirmed_ns"] = monotonic_ns()
                events["rpc_to_confirm_ms"] = (events["output_confirmed_ns"] - events["p_rpc_ns"]) / 1e6
                events["measured_pipeline_ms"] = (
                    status["pipeline_finished_ns"] - status["compute_start_ns"]
                ) / 1e6
                p_end = now()
            except BaseException as exc:
                await engine.connector.fail(history, exc)
                await engine.connector.fail(target, exc)
                if not exporting.done():
                    exporting.cancel()
                raise
            finally:
                await asyncio.gather(exporting, submission, return_exceptions=True)
                async with asyncio.timeout(cfg.timeout + 1):
                    while True:
                        result = await client.history("p_release", key)
                        if result["state"] != "pending":
                            safe = True
                            break
                        await asyncio.sleep(0.01)
                free_compute()
                outputs -= 1
                exports -= int(bool(history))
                changed.set()
            if req.request_id in getattr(cfg, "cancel_requests", ()):
                cfg.cancel_requests.discard(req.request_id)
                cancelled.append(req.request_id)
                return
            d_start = now()
            answer = await d.enqueue_streaming_decode(req, target)
            d_end = now()
            events["E2E_ms"] = (events["response_complete_ns"] - events["p_arrival_ns"]) / 1e6
        finally:
            if safe:
                await d.release_pipeline(req, target)
            events["cleanup_complete_ns"] = monotonic_ns()
            current.reset(token)
            inflight -= 1
            changed.set()
        timings[req.request_id] = RequestTiming(
            plan.estimated_seconds[req.request_id],
            req.arrival_time,
            stamp,
            p_start,
            p_end,
            now(),
            bindings[index].gpu_ids,
            p_end,
            d_start,
            d_end,
            events,
        )
        completed.append(PrefillOutput(req.request_id, target, decoded_text=answer))

    async def submit(client, rows):
        ids = await client.history("p_submit", {"rows": rows})
        if ids != [r["save"]["namespace"] for r in rows]:
            raise RuntimeError("forward admission mismatch")
        return ids

    async def launch(index, batch, stamp, concurrency):
        worker = workers[index]
        gpu = worker.config.gpu_ids[0]
        routes = [f"P{gpu}:D{d._replica(req).endpoint['gpu_ids'][0]}" for req in batch]
        reqs, info = predict(
            [finalize(req) for req in batch],
            cfg,
            engine.cost_model,
            len(batch) if mode == "batched" else concurrency,
            routes,
        )
        rows, items = [], []
        members = [req.request_id for req in reqs]
        batch_id = uuid4().hex
        formation = monotonic_ns()
        try:
            for req, route in zip(reqs, routes):
                rid = req.request_id
                planned[rid] = req
                p = req.layer_plan
                target = worker.prepare_prefill(req)
                history = d.prepare_history_kv(req) if req.history_tokens else None
                items.append((req, target, history))
                meta = dict(
                    **identity(cfg, req),
                    members=members,
                    requested_L=req.new_tokens,
                    requested_H=req.history_tokens,
                    batch_id=batch_id,
                    route=route,
                )
                meta["window_id"] = window
                rows.append(
                    dict(
                        tokens=req.token_ids,
                        load=history.transfer_metadata if history else None,
                        save=target.transfer_metadata,
                        measurement=meta,
                    )
                )
        except BaseException:
            for req, target, _ in items:
                await d.release_pipeline(req, target)
            raise
        left = set(members)
        submission = asyncio.create_task(submit(worker.client, rows))
        tasks = []
        for (req, target, history), row in zip(items, rows):
            p = req.layer_plan
            arrival, requested = admitted[req.request_id]
            events = dict(
                **row["measurement"],
                **info,
                execution_mode=mode,
                p_arrival_ns=arrival,
                slot_requested_ns=requested,
                slot_acquired_ns=formation,
                dispatched_ns=formation,
                batch_formation_ns=formation,
                p_rpc_ns=monotonic_ns(),
                namespace=target.transfer_metadata["namespace"],
                p_to_d_groups=len(target.chunks),
                predicted_gamma_ms=[x * 1000 for x in p.layer_compute_seconds],
                predicted_kappa_ms=None if p.kv_ready_seconds is None else 1000 * p.kv_ready_seconds,
                predicted_pipeline_ms=1000 * p.estimated_prefill_finish,
            )
            tasks.append(
                asyncio.create_task(member(index, req, target, history, events, submission, stamp, left))
            )
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    async def owned(*args):
        # Do not cancel an in-progress HTTP/GPU operation and free its namespace.
        task = asyncio.create_task(launch(*args))
        try:
            await asyncio.shield(task)
        finally:
            await asyncio.gather(task, return_exceptions=True)

    engine.batch_running = True
    try:
        async with asyncio.TaskGroup() as group:
            while waiting or any(len(q) for q in queues.values()):
                changed.clear()
                t = now()
                while waiting and waiting[0].arrival_time <= t:
                    req = waiting.pop(0)
                    admitted[req.request_id] = (monotonic_ns(), monotonic_ns())
                    queues[req.kind].submit(req, plan.estimated_seconds[req.request_id])
                for index, binding in enumerate(bindings):
                    q = queues[binding.kind]
                    policy = cfg.data[binding.kind.value]
                    slots = (
                        min(policy["max_concurrent_requests"], limits["compute_streams"])
                        if mode == "independent"
                        else 1
                    )
                    while len(q) and active[index] < slots:
                        count = min(
                            limits["max_inflight_requests"] - inflight,
                            limits["max_pending_output_transfers"] - outputs,
                            policy["max_batch_size"] if mode == "batched" else 1,
                        )
                        if binding.kind == RequestKind.REPREFILL:
                            count = min(
                                count,
                                limits["max_pending_history_exports"] - exports,
                                limits["max_pending_transfers"] // 2 - exports,
                            )
                        batch = take(q, t, count, policy["max_new_tokens_per_batch"])
                        if not batch:
                            break
                        inflight += len(batch)
                        outputs += len(batch)
                        exports += sum(bool(r.history_tokens) for r in batch)
                        active[index] += 1
                        group.create_task(owned(index, batch, t, active[index]))
                if waiting or any(len(q) for q in queues.values()):
                    try:
                        await asyncio.wait_for(
                            changed.wait(), max(0, waiting[0].arrival_time - now()) if waiting else None
                        )
                    except TimeoutError:
                        pass
    finally:
        for q in queues.values():
            q.clear()
        engine.batch_running = False
    if cancelled:
        raise asyncio.CancelledError(tuple(cancelled))
    if cfg.data.get("timeline_path"):
        merge_workers(cfg.data["timeline_path"], window, timings, cfg.tp)
    plan = replace(
        plan,
        **{k: tuple(planned[r.request_id] for r in getattr(plan, k)) for k in ("prefill", "reprefill")},
    )
    summary = dict(
        throughput(timings),
        window_id=window,
        execution_mode=mode,
        preserve_arrival_times=preserve_arrival_times,
        replay_wall_seconds=clock() - started,
        calibration_status="diagnostic_only",
    )
    return DatasetRunResult(tuple(completed), len(requests), plan, tuple(bindings), timings, summary)
