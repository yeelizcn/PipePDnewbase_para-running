"""PipePD P-side scheduling and per-layer execution contract for long replay.

Reuses the versioned SJF queues and grouping solver; vendor operations are
injected, not inferred from RPC duration.
"""

import asyncio
from collections import Counter
from dataclasses import dataclass, replace
from enum import StrEnum
import math
from types import SimpleNamespace

from ..scheduler import CostModel, QueueScheduler, Request, RequestKind, _allocate_gpus
from .dispatch_v4 import take
from .layer_planner import group_task_layers
from ..input.long_agent import DEVICES_D, PAGE
from .long_agent import Round
from .prediction import predict


class Mode(StrEnum):
    INDEPENDENT = "independent"
    BATCHED = "batched"


# This constant is intentionally different in the two source trees.
VERSION_MODE = Mode.INDEPENDENT
MAX_P = 4
MAX_NEW = 16384
# As in v4 admission, draining outputs count against transfer capacity, not
# compute streams. The closed-loop driver separately caps live sessions.
MAX_OUTPUTS = 16
MAX_EXPORTS = 8


@dataclass(frozen=True, slots=True)
class Candidate:
    execution: Round
    request: Request
    seconds: float


@dataclass(frozen=True, slots=True)
class Forward:
    forward_id: str
    replica: int
    stream: int
    members: tuple[Candidate, ...]
    prediction: dict | None = None


class PrefillScheduler:
    """Online pair of SJF queues; only idle worker roles can be reassigned."""

    def __init__(self, calibration, *, replicas=4, starvation_seconds=1.0):
        if replicas < 2:
            raise ValueError("two queue classes require at least two replicas")
        self.calibration = g = dict(calibration)
        if g["bytes_per_element"] != 2 or g["tensor_parallel_size"] != 1:
            raise ValueError("long-agent prediction requires BF16 and TP=1")
        # Only use the current NPU calibration. No CUDA bins, link profiles
        # or concurrency correction have been measured by the split probe.
        self.cost = CostModel(g["d_model"], g["d_ff"], g["projection_coeff"], g["linear_coeff"],
                              g["attention_coeff"], g["history_coeff"], g["num_layers"],
                              g.get("layer_fixed_seconds", 0.0))
        g.setdefault("max_group_bytes", 64*1024**2)
        prediction = dict(concurrency_correction_enabled=False, batch_calibration_enabled=False,
                          communication_calibration_enabled=False, allow_uncalibrated_fallback=True)
        self.config = SimpleNamespace(model=g, tp=1, data=dict(grouping=g, prediction=prediction))
        self.outputs = {}
        self.queues = {kind: QueueScheduler(starvation_seconds) for kind in RequestKind}
        self.pending = {}
        self.seen = set()
        self.replicas = replicas
        self.active = [{} for _ in range(replicas)]
        self.serial = 0

    def submit(self, execution, now):
        t = execution.turn
        if (t.request_id in self.seen or execution.h_used % PAGE
                or not 0 <= execution.h_used <= t.h_ref or execution.h_used >= len(t.token_ids)):
            raise ValueError("duplicate id or invalid history length")
        request = Request(t.request_id, RequestKind(t.kind), len(t.token_ids)-execution.h_used,
                          execution.h_used, arrival_time=now, session_id=t.session_id,
                          turn_index=t.turn_index, max_output_tokens=t.budget)
        if request.new_tokens > MAX_NEW:
            raise ValueError("request exceeds P token budget")
        plan = self.plan(request, defer_grouping=True)
        if not math.isfinite(plan.compute_total_seconds) or plan.compute_total_seconds <= 0:
            raise ValueError("positive finite calibrated compute estimate required")
        candidate = Candidate(execution, replace(request, layer_plan=plan), plan.compute_total_seconds)
        self.pending[t.request_id] = candidate
        self.seen.add(t.request_id)
        self.queues[request.kind].submit(candidate.request, candidate.seconds)

    def plan(self, request, **params):
        return group_task_layers(request.request_id, new_tokens=request.new_tokens,
                                 history_tokens=request.history_tokens, request_kind=request.kind,
                                 **self.calibration, **params)

    def dispatch(self, now):
        demand = {kind: sum(m.seconds for m in self.pending.values() if m.request.kind == kind)
                  for kind in RequestKind}
        active_roles = [next(iter(live.values())).members[0].request.kind if live else None
                        for live in self.active]
        headroom = Counter(k for k in active_roles if k is not None)
        wanted = dict(zip(RequestKind, _allocate_gpus(*demand.values(), self.replicas), strict=True))
        selected = []
        for replica, live in enumerate(self.active):
            role = active_roles[replica]
            if role is None:
                choices = [k for k in RequestKind if len(self.queues[k]) and wanted[k] > headroom[k]]
                if not choices:
                    continue
                role = max(choices, key=lambda k: (wanted[k]-headroom[k], demand[k], k.value))
                headroom[role] += 1
            # Do not refill an over-quota independent replica while the other
            # class is starved; let it drain so the role can be reassigned.
            other = next(k for k in RequestKind if k != role)
            if live and headroom[role] > wanted[role] and headroom[other] < wanted[other]:
                continue
            queue = self.queues[role]
            used = sum(m.request.new_tokens for f in live.values() for m in f.members)
            while len(queue) and used < MAX_NEW:
                count = min(MAX_P, MAX_OUTPUTS - len(self.outputs))
                if role == RequestKind.REPREFILL:
                    count = min(count, MAX_EXPORTS - sum(self.outputs.values()))
                if count <= 0:
                    break
                if VERSION_MODE == Mode.INDEPENDENT:
                    if len(live) == MAX_P:
                        break
                    req = queue.pop_next(now, remaining=MAX_NEW - used)
                    batch = [req] if req else []
                else:
                    if live:
                        break
                    batch = take(queue, now, count, MAX_NEW)
                if not batch:
                    break
                # Exactly the same post-take prediction as dispatch_v4.launch.
                # Do not feed the shared batch time back into SJF or role demand.
                candidates = [self.pending.pop(req.request_id) for req in batch]
                finalized = [replace(req, layer_plan=self.plan(
                    req, precomputed_compute_seconds=req.layer_plan.layer_compute_seconds))
                    for req in batch]
                routes = [f"P{replica}:D{DEVICES_D + m.execution.d_replica}" for m in candidates]
                concurrency = len(batch) if VERSION_MODE == Mode.BATCHED else len(live) + 1
                requests, info = predict(finalized, self.config, self.cost, concurrency, routes)
                members = tuple(replace(m, request=req) for m, req in zip(candidates, requests, strict=True))
                self.outputs.update((req.request_id, bool(req.history_tokens)) for req in requests)
                stream = next(i for i in range(MAX_P) if i not in live)
                self.serial += 1
                forward = Forward(f"p{replica}-f{self.serial}", replica, stream, members, info)
                live[stream] = forward
                selected.append(forward)
                used += sum(m.request.new_tokens for m in members)
        return tuple(selected)

    def finish_output(self, member):
        del self.outputs[member.request.request_id]

    def finish(self, forward):
        live = self.active[forward.replica]
        if live.get(forward.stream) is not forward:
            raise RuntimeError("foreign or already-released compute lease")
        del live[forward.stream]


async def prefill_layers(forward, ops, *, compute_done=None, member_ready=None):
    """Execute one native scheduling unit using strictly scoped async tickets.

    ops contract: import_history resolves only when P may read the indicated
    D version; layer returns the produced KV and one shared write fence.
    send_delta resolves on D destination visibility. finish_prefill fences
    computation only; each member joins its own sends before admission.
    Any backend-owned device resources remain held by the enclosing lease if
    an error occurs; a task-process supervisor must drain/fence before freeing.
    """
    members = forward.members
    if VERSION_MODE == Mode.INDEPENDENT and len(members) != 1:
        raise ValueError("4.1 independent forward cannot have multiple members")
    if not members or len(members) > MAX_P:
        raise ValueError("invalid P forward membership")
    layers = len(members[0].request.layer_plan.layer_compute_seconds)
    if any(len(x.request.layer_plan.layer_compute_seconds) != layers for x in members):
        raise ValueError("mixed model definitions in one forward")
    async with asyncio.TaskGroup() as group:
        histories = {}
        staged = {m.request.request_id: {} for m in members}
        sends = {rid: [] for rid in staged}
        completed = set()

        def prefetch(m, index):
            # Match forward_pool: prime one group per member, then schedule
            # the next only when the current group's first layer consumes it.
            segments = m.request.layer_plan.d_to_p
            if index < len(segments):
                segment = segments[index]
                load = group.create_task(ops.import_history(forward, m, segment))
                for layer in range(segment.start, segment.end):
                    histories[m.request.request_id, layer] = (load, index, segment)

        for m in members:
            prefetch(m, 0)

        async def drain(m):
            rid = m.request.request_id
            for send in sends[rid]:
                await send
            if staged[rid] or len(sends[rid]) != len(m.request.layer_plan.p_to_d):
                raise RuntimeError("undrained KV dependency")
            if member_ready is not None:
                await member_ready(m)
            completed.add(rid)

        async def publish(m, segment):
            rid = m.request.request_id
            copies = tuple(staged[rid][i] for i in range(segment.start, segment.end))
            for _, write in copies:
                await asyncio.shield(write)
            await ops.send_delta(forward, m, segment, tuple(kv for kv, _ in copies))
            for i in range(segment.start, segment.end):
                del staged[rid][i]

        state = await ops.begin(forward)
        probe = getattr(ops, "history_probe", None)
        for layer in range(layers):
            inputs = []
            for m in members:
                rid = m.request.request_id
                entry = histories.pop((rid, layer), None)
                if entry is None:
                    if m.request.history_tokens:
                        raise RuntimeError("missing history layer dependency")
                    inputs.append(None)
                else:
                    load, index, segment = entry
                    # Smoke only: withhold the real history from this layer's
                    # consumer, not the transfer lane or the entire replica.
                    if probe is not None:
                        await probe.delay_delivery(forward, layer)
                    historical = await asyncio.shield(load)
                    if len(historical) != segment.end - segment.start:
                        raise RuntimeError("incomplete D-to-P history group")
                    if layer == segment.start:
                        prefetch(m, index+1)
                    inputs.append(historical[layer-segment.start])
            # One call per layer, with the real member list. No per-member
            # fallback is allowed to masquerade as the 4.2 packed forward.
            state, writes, fence = await ops.layer(forward, layer, state, tuple(inputs))
            if len(writes) != len(members):
                raise RuntimeError("KV writes disagree with forward membership")
            ready = group.create_task(fence())
            for m, kv in zip(members, writes, strict=True):
                rid = m.request.request_id
                staged[rid][layer] = (kv, ready)
                for segment in m.request.layer_plan.p_to_d:
                    if segment.end == layer + 1:
                        sends[rid].append(group.create_task(publish(m, segment)))
        if histories:
            raise RuntimeError("undrained history dependency")
        await ops.finish_prefill(forward, state)
        del state  # Do not retain the full hidden batch while sends drain.
        if compute_done is not None:
            compute_done()
        for m in members:
            group.create_task(drain(m))
    # TaskGroup does not propagate a child's standalone CancelledError.
    if len(completed) != len(members):
        raise RuntimeError("cancelled or missing destination")
