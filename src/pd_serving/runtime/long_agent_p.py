"""PipePD P-side scheduling and per-layer execution contract for long replay.

Reuses the versioned SJF queues and grouping solver; vendor operations are
injected, not inferred from RPC duration. CPU tests exercise only this layer.
"""

import asyncio
from collections import Counter
from dataclasses import dataclass, replace
from enum import StrEnum
import math

from ..scheduler import QueueScheduler, Request, RequestKind, _allocate_gpus
from .dispatch_v4 import take
from .layer_planner import group_task_layers
from .long_agent import Round


class Mode(StrEnum):
    INDEPENDENT = "independent"
    BATCHED = "batched"


# This constant is intentionally different in the two source trees.
VERSION_MODE = Mode.INDEPENDENT
MAX_P = 4
MAX_NEW = 16384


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


class PrefillScheduler:
    """Online pair of SJF queues; only idle worker roles can be reassigned."""

    def __init__(self, calibration, *, replicas=4, starvation_seconds=1.0):
        if replicas < 2:
            raise ValueError("two queue classes require at least two replicas")
        self.calibration = dict(calibration)
        self.queues = {kind: QueueScheduler(starvation_seconds) for kind in RequestKind}
        self.pending = {}
        self.seen = set()
        self.replicas = replicas
        self.active = [{} for _ in range(replicas)]
        self.serial = 0

    def submit(self, execution, now):
        t = execution.turn
        if (t.request_id in self.seen or execution.h_used % 16
                or not 0 <= execution.h_used <= t.h_ref or execution.h_used >= len(t.token_ids)):
            raise ValueError("duplicate id or invalid history length")
        request = Request(t.request_id, RequestKind(t.kind), len(t.token_ids)-execution.h_used,
                          execution.h_used, arrival_time=now, session_id=t.session_id,
                          turn_index=t.turn_index, max_output_tokens=t.budget)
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
                if VERSION_MODE == Mode.INDEPENDENT:
                    if len(live) == MAX_P:
                        break
                    req = queue.pop_next(now, remaining=MAX_NEW - used)
                    batch = [req] if req else []
                else:
                    if live:
                        break
                    batch = take(queue, now, MAX_P, MAX_NEW)
                if not batch:
                    break
                members = []
                for req in batch:
                    candidate = self.pending.pop(req.request_id)
                    plan = self.plan(req, precomputed_compute_seconds=req.layer_plan.layer_compute_seconds)
                    members.append(replace(candidate, request=replace(req, layer_plan=plan)))
                stream = next(i for i in range(MAX_P) if i not in live)
                self.serial += 1
                forward = Forward(f"p{replica}-f{self.serial}", replica, stream, tuple(members))
                live[stream] = forward
                selected.append(forward)
                used += sum(m.request.new_tokens for m in members)
        return tuple(selected)

    def finish(self, forward):
        live = self.active[forward.replica]
        if live.get(forward.stream) is not forward:
            raise RuntimeError("foreign or already-released compute lease")
        del live[forward.stream]


async def prefill_layers(forward, ops):
    """Execute one native scheduling unit using strictly scoped async tickets.

    ops contract: import_history resolves only when P may read the indicated
    D version; layer returns the produced KV plus write tickets, each resolving
    only when the layer's KV is readable. send_delta consumes only those
    layers after their write tickets and resolves on D destination visibility.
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
        for m in members:
            rid = m.request.request_id
            for segment in m.request.layer_plan.d_to_p:
                load = group.create_task(ops.import_history(forward, m, segment))
                for layer in range(segment.start, segment.end):
                    histories[rid, layer] = (load, layer-segment.start, segment.end-segment.start)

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
                    load, i, expected = entry
                    # Smoke only: withhold the real history from this layer's
                    # consumer, not the transfer lane or the entire replica.
                    if probe is not None:
                        await probe.delay_delivery(forward, layer)
                    historical = await asyncio.shield(load)
                    if len(historical) != expected:
                        raise RuntimeError("incomplete D-to-P history group")
                    inputs.append(historical[i])
            # One call per layer, with the real member list. No per-member
            # fallback is allowed to masquerade as the 4.2 packed forward.
            state, writes = await ops.layer(forward, layer, state, tuple(inputs))
            if len(writes) != len(members):
                raise RuntimeError("KV writes disagree with forward membership")
            for m, (kv, write_awaitable) in zip(members, writes, strict=True):
                rid = m.request.request_id
                async def wait_ready(ready):
                    await ready
                ready = group.create_task(wait_ready(write_awaitable))
                staged[rid][layer] = (kv, ready)
                for segment in m.request.layer_plan.p_to_d:
                    if segment.end == layer + 1:
                        group.create_task(publish(m, segment))
        first = await ops.finish_prefill(forward, state)
        if len(first) != len(members):
            raise RuntimeError("first-token outputs disagree with forward membership")
    if any(staged.values()) or histories:
        raise RuntimeError("undrained KV dependency")
    return first
