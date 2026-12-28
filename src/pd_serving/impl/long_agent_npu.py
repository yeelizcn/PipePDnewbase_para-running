"""Candidate native PipePD data plane for one NeuBox 4P+4D allocation.

Transfers explicitly use pinned host staging (measure, never claim HCCL/P2P).
Only publish group completion after the destination transfer stream fences.
"""

import asyncio
from dataclasses import dataclass, field
from time import monotonic_ns

from ..runtime.long_agent import D_ACTIVE
from ..runtime.long_agent_geometry import Geometry
from .long_agent_history_probe import HistoryWaitProbe
from .long_agent_qwen_npu import KV, QwenKernels


@dataclass(slots=True)
class Slot:
    index: int
    session: str
    version: int | None = None
    tokens: list = field(default_factory=list)
    request_id: str | None = None
    arrived: set = field(default_factory=set)


@dataclass(slots=True)
class Ticket:
    d: int
    slot: Slot
    p_to_d: int = 0
    d_to_p: int = 0
    outbound: set = field(default_factory=set)
    importing: set = field(default_factory=set)
    inbound: set = field(default_factory=set)


@dataclass(slots=True)
class PState:
    positions: object
    hidden: object
    lengths: tuple
    start: object
    start_ns: int


class AscendDeviceOps:
    """No calls to NeuBox here; require a validated allocated logical mapping."""

    def __init__(self, model_path, *, devices, trace, verification_only=False, inject_delay=False):
        half = 1 if verification_only else 4
        if (len(devices) != half*2 or len(set(devices)) != half*2
                or any(type(d) is not int or d < 0 for d in devices)):
            raise ValueError("four distinct P and four distinct D logical devices required")
        self.trace = trace
        self.g = Geometry.load(model_path)
        self.history_probe = HistoryWaitProbe(trace, self.g.layers) if inject_delay else None
        self.p = [QwenKernels(self.g, model_path, i) for i in devices[:half]]
        self.d = [QwenKernels(self.g, model_path, i) for i in devices[half:]]
        self.torch = self.p[0].torch
        self.p_streams = [[self.torch.npu.Stream(device=m.device) for _ in range(4)] for m in self.p]
        # Streams have a single host enqueue owner per device/lane in each phase.
        self.to_host = {m.index: self.torch.npu.Stream(device=m.device) for m in (*self.p, *self.d)}
        self.from_host = {m.index: self.torch.npu.Stream(device=m.device) for m in (*self.p, *self.d)}
        self.transfer_locks = {(m.index, direction): asyncio.Lock()
                               for m in (*self.p, *self.d) for direction in ("send", "receive")}
        self.decoders = [PagedD(self, m) for m in self.d]
        self.direction_budget = {True: asyncio.Semaphore(4), False: asyncio.Semaphore(4)}
        self.tickets = {}
        self.fences = set()

    def decoder(self, d):
        return self.decoders[d]

    async def blocking(self, device, stream, function, *args):
        def in_context():
            with (self.torch.npu.device(device), self.torch.npu.stream(stream),
                  self.torch.inference_mode()):
                return function(*args)
        task = asyncio.create_task(asyncio.to_thread(in_context))
        self.fences.add(task)
        task.add_done_callback(self.fences.discard)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            # A cancelled coroutine must not release a copy-lane lock while
            # its thread is still enqueuing work or using pinned buffers.
            await asyncio.gather(task, return_exceptions=True)
            raise

    def p_context(self, f):
        return self.p[f.replica], self.p_streams[f.replica][f.stream]

    async def shutdown(self):
        # Python async cancellation must not free live tensor arenas or reuse them.
        if self.fences:
            await asyncio.gather(*tuple(self.fences), return_exceptions=True)
        for m in (*self.p, *self.d):
            await asyncio.to_thread(self.torch.npu.synchronize, m.device)
        self.trace({"event": "device_drain", "remaining_tickets": len(self.tickets)})

    async def reserve(self, forward):
        for member in forward.members:
            rd = member.execution
            rid = rd.turn.request_id
            if rid in self.tickets:
                raise RuntimeError("duplicate pending migration ticket")
            slot = self.decoders[rd.d_replica].reserve(rd)
            self.tickets[rid] = Ticket(rd.d_replica, slot)

    async def copy_group(self, src, dst, values, destinations=None):
        if not values:
            raise RuntimeError("empty transfer group")
        tx, rx = self.to_host[src.index], self.from_host[dst.index]
        if destinations is not None and len(values) != len(destinations):
            raise RuntimeError("target group member mismatch")

        def to_cpu():
            staged = []
            for kv in values:
                k, v = (self.torch.empty(tuple(x.shape), dtype=x.dtype, device="cpu", pin_memory=True)
                        for x in (kv.key, kv.value))
                k.copy_(kv.key, non_blocking=True)
                v.copy_(kv.value, non_blocking=True)
                staged.append(KV(k, v))
            tx.synchronize()
            return staged

        def to_npu(staged):
            result = []
            for i, kv in enumerate(staged):
                if destinations is None:
                    k = self.torch.empty_like(kv.key, device=dst.device, pin_memory=False)
                    v = self.torch.empty_like(kv.value, device=dst.device, pin_memory=False)
                else:
                    k, v = destinations[i].key, destinations[i].value
                if k.shape != kv.key.shape or v.shape != kv.value.shape:
                    raise RuntimeError("target KV shape mismatch")
                k.copy_(kv.key, non_blocking=True)
                v.copy_(kv.value, non_blocking=True)
                result.append(KV(k, v))
            rx.synchronize()
            return tuple(result)

        async with self.direction_budget[destinations is None]:
            async with self.transfer_locks[src.index, "send"]:
                staged = await self.blocking(src.device, tx, to_cpu)
            async with self.transfer_locks[dst.index, "receive"]:
                return await self.blocking(dst.device, rx, to_npu, staged)

    def trace_group(self, f, m, seg, kind, size, started):
        self.trace({"event": "group_ready_on_destination", "direction": kind,
                    "request_id": m.request.request_id, "forward_id": f.forward_id,
                    "first_layer": seg.start, "end_layer": seg.end, "payload_bytes": size,
                    "P": f.replica, "D": m.execution.d_replica, "mode": "pinned_host_two_leg",
                    "started_ns": started, "ready_ns": monotonic_ns()})

    async def import_history(self, forward, member, segment):
        started = monotonic_ns()
        rid = member.request.request_id
        ticket = self.tickets[rid]
        decoder = self.decoders[ticket.d]
        dst = self.p[forward.replica]
        h = member.request.history_tokens
        layers = set(range(segment.start, segment.end))
        if (not h or layers & (ticket.importing | ticket.inbound)
                or ticket.slot.version != member.execution.previous_version):
            raise RuntimeError("repeated/missing history or stale D version")
        ticket.importing.update(layers)
        values = tuple(decoder.view(i, ticket.slot, 0, h) for i in range(segment.start, segment.end))
        result = await self.copy_group(decoder.model, dst, values)
        size = sum(x.key.numel()*x.key.element_size()+x.value.numel()*x.value.element_size() for x in result)
        if size != segment.byte_size:
            raise RuntimeError("history migration bytes mismatch")
        ticket.importing.difference_update(layers)
        ticket.inbound.update(layers)
        ticket.d_to_p += size
        self.trace_group(forward, member, segment, "D_TO_P", size, started)
        return result

    async def send_delta(self, forward, member, segment, values):
        started = monotonic_ns()
        rid = member.request.request_id
        ticket = self.tickets[rid]
        decoder = self.decoders[ticket.d]
        src = self.p[forward.replica]
        h, new = member.request.history_tokens, member.request.new_tokens
        layers = set(range(segment.start, segment.end))
        if layers & ticket.outbound or (h and not layers <= ticket.inbound):
            raise RuntimeError("duplicated output or write before history dependency")
        ticket.outbound.update(layers)
        targets = tuple(decoder.view(i, ticket.slot, h, h+new) for i in range(segment.start, segment.end))
        await self.copy_group(src, decoder.model, values, targets)
        size = sum(x.key.numel()*x.key.element_size()+x.value.numel()*x.value.element_size() for x in values)
        if size != segment.byte_size:
            raise RuntimeError("new KV migration bytes mismatch")
        ticket.p_to_d += size
        ticket.slot.arrived.update(layers)
        self.trace_group(forward, member, segment, "P_TO_D", size, started)

    async def begin(self, forward):
        model, stream = self.p_context(forward)
        def initialize():
            ev = self.torch.npu.Event(enable_timing=True)
            ev.record(stream)
            ids, pos, lengths = [], [], []
            for member in forward.members:
                h = member.request.history_tokens
                t = member.execution.turn
                ids.extend(t.token_ids[h:])
                pos.extend(range(h, len(t.token_ids)))
                lengths.append(len(t.token_ids)-h)
            return PState(self.torch.tensor(pos, device=model.device, dtype=self.torch.long),
                          model.embed(ids), tuple(lengths), ev, monotonic_ns())
        state = await self.blocking(model.device, stream, initialize)
        if self.history_probe is not None:
            self.history_probe.begin(forward, int(stream.npu_stream))
        return state

    async def layer(self, forward, layer, state, prefixes):
        model, stream = self.p_context(forward)
        def compute():
            q, kv = model.project(state.hidden, layer, state.positions)
            written = self.torch.npu.Event()
            written.record(stream)
            pieces = tuple(KV(k, v) for k, v in zip(kv.key.split(state.lengths),
                                                    kv.value.split(state.lengths), strict=True))
            for history in prefixes:
                if history is not None:
                    history.key.record_stream(stream)
                    history.value.record_stream(stream)
            output = model.packed(q, pieces, prefixes, state.lengths)
            state.hidden = model.residual(state.hidden, output, layer)
            return pieces, written
        probe = self.history_probe
        if probe is not None:
            issued_ns = probe.issuing(forward, layer)
        pieces, event = await self.blocking(model.device, stream, compute)
        async def fence():
            await self.blocking(model.device, stream, event.synchronize)
            if probe is not None:
                probe.fenced(forward, int(stream.npu_stream), layer, issued_ns)
        # The caller owns this single shared write event in its TaskGroup.
        return state, pieces, fence

    async def finish_prefill(self, forward, state):
        model, stream = self.p_context(forward)

        def finish():
            # Same terminal norm as the v4 P worker, without an LM head.
            model.norm(state.hidden, "model.norm.weight")
            end = self.torch.npu.Event(enable_timing=True)
            end.record(stream)
            end.synchronize()
            return state.start.elapsed_time(end), stream.npu_stream

        ms, stream_id = await self.blocking(model.device, stream, finish)
        self.trace({"event": "p_forward", "forward_id": forward.forward_id, "P": forward.replica,
                    "device": model.index, "device_stream": int(stream_id), "elapsed_ms": ms,
                    "members": [m.request.request_id for m in forward.members],
                    "prediction": forward.prediction,
                    "new_tokens": list(state.lengths), "started_ns": state.start_ns, "finished_ns": monotonic_ns()})

    async def destination(self, member):
        request = member.request
        ticket = self.tickets[request.request_id]
        layers = set(range(self.g.layers))
        if (ticket.slot.request_id != request.request_id or ticket.d != member.execution.d_replica
                or ticket.importing or ticket.inbound != (layers if request.history_tokens else set())
                or ticket.outbound != layers or ticket.slot.arrived != layers
                or ticket.p_to_d != request.new_tokens * self.g.kv_bytes_per_token
                or ticket.d_to_p != request.history_tokens * self.g.kv_bytes_per_token):
            raise RuntimeError("incomplete or foreign migration receipt")
        del self.tickets[request.request_id]
        return ticket.slot, ticket.p_to_d, ticket.d_to_p


class PagedD:
    def __init__(self, owner, model):
        self.owner, self.model, self.g = owner, model, owner.g
        self.torch = owner.torch
        g = self.g
        pages = D_ACTIVE * g.pages_per_sequence
        shape = (g.layers, pages, g.page_size, g.kv_heads, g.head_dim)
        self.cache = KV(self.torch.empty(shape, device=model.device, dtype=self.torch.bfloat16),
                        self.torch.empty(shape, device=model.device, dtype=self.torch.bfloat16))
        self.compute = self.torch.npu.Stream(device=model.device)
        self.slots = {}

    def reserve(self, rd):
        t = rd.turn
        slot = self.slots.get(t.session_id)
        expected = t.turn_index-1 if t.turn_index else None
        if (rd.previous_version != expected or t.turn_index < 0
                or not 0 <= rd.h_used < len(t.token_ids) or rd.h_used % self.g.page_size
                or len(t.token_ids) + t.budget - 1 > self.g.max_tokens or t.budget < 1):
            raise RuntimeError("invalid session version, page alignment or capacity")
        if t.turn_index == 0:
            if slot is not None or rd.h_used or len(self.slots) == D_ACTIVE:
                raise RuntimeError("first turn with stale KV or no free slot")
            assigned = {s.index for s in self.slots.values()}
            slot = self.slots[t.session_id] = Slot(next(i for i in range(D_ACTIVE) if i not in assigned), t.session_id)
        if (slot is None or slot.request_id is not None or slot.version != rd.previous_version
                or len(slot.tokens) < rd.h_used or tuple(slot.tokens[:rd.h_used]) != tuple(t.token_ids[:rd.h_used])):
            raise RuntimeError("required D version is missing, occupied or inconsistent")
        slot.request_id = t.request_id
        slot.arrived.clear()
        return slot

    def view(self, layer, slot, start, end):
        g = self.g
        if not 0 <= start < end <= g.max_tokens:
            raise ValueError("out of bounds KV transfer")
        a, b = slot.index*g.pages_per_sequence, (slot.index+1)*g.pages_per_sequence
        return KV(*(x[layer, a:b].view(g.max_tokens, g.kv_heads, g.head_dim)[start:end]
                    for x in (self.cache.key, self.cache.value)))

    async def accept(self, arrived):
        t = arrived.request.turn
        slot = arrived.binding
        if (self.slots.get(t.session_id) is not slot or slot.request_id != t.request_id
                or slot.arrived != set(range(self.g.layers))):
            raise RuntimeError("D cannot consume partial or unrelated migrated KV")
        # GPU GroupedKVConnector matches only full pages, leaving at least
        # one prompt token to recompute for logits. P still sends the entire
        # suffix; the local tail overwrite is not a second migration.
        n = len(t.token_ids)
        start = (n-1) // self.g.page_size * self.g.page_size
        if not 0 <= arrived.request.h_used <= start < n <= self.g.max_tokens:
            raise RuntimeError("invalid D prompt tail")
        first = await self.owner.blocking(self.model.device, self.compute, self.prompt_tail,
                                          slot, t.token_ids, start)
        slot.tokens = list(t.token_ids)
        self.owner.trace({"event": "d_prompt_tail", "device": self.model.index,
                          "request_id": t.request_id, "matched": start, "recomputed": n-start})
        return first

    def prompt_tail(self, slot, ids, start):
        m, torch = self.model, self.torch
        n = len(ids)
        positions = torch.arange(start, n, device=m.device, dtype=torch.long)
        x = m.embed(ids[start:])
        for layer in range(self.g.layers):
            q, kv = m.project(x, layer, positions)
            prefix = self.view(layer, slot, 0, start) if start else None
            target = self.view(layer, slot, start, n)
            target.key.copy_(kv.key)
            target.value.copy_(kv.value)
            attention = m.packed(q, (kv,), (prefix,), (n-start,))
            x = m.residual(x, attention, layer)
        # Blocking D-to-host read fences the prompt writes and first token.
        return int(m.greedy(x[-1:]).cpu()[0])

    async def step(self, batch_id, batch):
        g, m, torch = self.g, self.model, self.torch
        for slot, _, position in batch:
            if len(slot.tokens) != position or not 0 <= position < g.max_tokens:
                raise RuntimeError("decode step would write outside live KV")

        def compute():
            start = torch.npu.Event(enable_timing=True)
            start.record(self.compute)
            positions = torch.tensor([pos for _, _, pos in batch], device=m.device, dtype=torch.long)
            lengths = [pos+1 for _, _, pos in batch]
            pages = [(length+g.page_size-1)//g.page_size for length in lengths]
            rows = []
            for (slot, _, _), n in zip(batch, pages, strict=True):
                a = slot.index*g.pages_per_sequence
                rows.append(list(range(a, a+n)) + [0]*(max(pages)-n))
            table = torch.tensor(rows, device=m.device, dtype=torch.int32)
            slot_index = torch.tensor([slot.index*g.max_tokens+pos for slot, _, pos in batch],
                                      device=m.device, dtype=torch.long)
            x = m.embed([token for _, token, _ in batch])
            for layer in range(g.layers):
                q, kv = m.project(x, layer, positions)
                cache = KV(self.cache.key[layer], self.cache.value[layer])
                cache.key.view(-1, g.kv_heads, g.head_dim).index_copy_(0, slot_index, kv.key)
                cache.value.view(-1, g.kv_heads, g.head_dim).index_copy_(0, slot_index, kv.value)
                x = m.residual(x, m.paged(q, cache, table, lengths), layer)
            result = m.greedy(x)
            end = torch.npu.Event(enable_timing=True)
            end.record(self.compute)
            tokens = result.cpu().tolist()
            end.synchronize()
            return tokens, start.elapsed_time(end)
        tokens, ms = await self.owner.blocking(m.device, self.compute, compute)
        for slot, token, _ in batch:
            slot.tokens.append(token)
        self.owner.trace({"event": "d_step", "device": m.index, "batch_id": batch_id,
                          "members": [slot.request_id for slot, _, _ in batch], "elapsed_ms": ms})
        return tokens

    async def commit(self, arrived, expected_kv):
        slot = arrived.binding
        t = arrived.request.turn
        if slot is not self.slots.get(t.session_id) or slot.request_id != t.request_id:
            raise RuntimeError("unexpected D commit owner")
        if expected_kv:
            if len(slot.tokens) != expected_kv:
                raise RuntimeError("computed D KV count mismatch")
            slot.version, slot.request_id = t.turn_index, None
            return slot.version, len(slot.tokens)
        del self.slots[t.session_id]
        return None, 0
