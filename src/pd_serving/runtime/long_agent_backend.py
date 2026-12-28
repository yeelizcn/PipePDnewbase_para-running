"""Compose the PipePD-specific P/D coordinators; vendor operations injected."""

import asyncio
from dataclasses import dataclass
from time import monotonic

from .long_agent import DEVICES_D, Done
from .long_agent_d import Arrived, ContinuousDecode
from .long_agent_p import PrefillScheduler, prefill_layers


_STOP = object()


@dataclass(slots=True)
class _Slot:
    queue: asyncio.Queue
    task_owner: asyncio.Task


class PipePDLongBackend:
    """A single run's fresh execution scope. No reusable/warmed business KV.

    The backend adapter must supply begin/layer/finish, verified D->P import
    and P->D sends, D paged operations and lease reset/fencing. Device work
    which outlives Python cancellation must be fenced at `ops.shutdown`.
    """

    def __init__(self, ops, calibration):
        self.ops = ops
        self.scheduler = PrefillScheduler(calibration)
        self.decode = [ContinuousDecode(d, ops.decoder(d)) for d in range(DEVICES_D)]
        self.p_signal = asyncio.Event()
        self.d_queue = [asyncio.Queue() for _ in self.decode]
        self.clients = {}
        self.group = None
        self.closing = False

    async def __aenter__(self):
        if self.group is not None:
            raise RuntimeError("backend is a single-run resource")
        self.group = asyncio.TaskGroup()
        await self.group.__aenter__()
        self.group.create_task(self.p_loop())
        for d in range(len(self.decode)):
            self.group.create_task(self.d_loop(d))
        return self

    async def __aexit__(self, typ, exc, trace):
        self.closing = True
        self.p_signal.set()
        for queue in self.d_queue:
            queue.put_nowait(_STOP)
        try:
            return await self.group.__aexit__(typ, exc, trace)
        finally:
            await self.ops.shutdown()

    async def stream(self, execution):
        rid = execution.turn.request_id
        if self.group is None or self.closing or rid in self.clients:
            raise RuntimeError("invalid PipePD replay lifecycle or duplicate request")
        slot = _Slot(asyncio.Queue(), asyncio.current_task())
        self.clients[rid] = slot
        try:
            self.scheduler.submit(execution, monotonic())
            self.p_signal.set()
            while True:
                event = await slot.queue.get()
                yield event
                if isinstance(event, Done):
                    break
        finally:
            del self.clients[rid]

    def emit(self, rid, event):
        slot = self.clients.get(rid)
        if slot is None or slot.task_owner.done():
            raise RuntimeError("event routed to a closed request")
        slot.queue.put_nowait(event)

    async def p_loop(self):
        while not self.closing:
            await self.p_signal.wait()
            self.p_signal.clear()
            for forward in self.scheduler.dispatch(monotonic()):
                self.group.create_task(self.p_job(forward))

    async def p_job(self, forward):
        released = False

        def compute_done():
            nonlocal released
            self.scheduler.finish(forward)
            released = True
            self.p_signal.set()

        async def member_ready(member):
            binding, sent, fetched = await self.ops.destination(member)
            self.scheduler.finish_output(member)
            self.p_signal.set()
            self.d_queue[member.execution.d_replica].put_nowait(Arrived(
                member.execution, binding, forward.replica, forward.forward_id, sent, fetched))

        try:
            await self.ops.reserve(forward)
            await prefill_layers(forward, self.ops, compute_done=compute_done, member_ready=member_ready)
        except asyncio.CancelledError as exc:
            # A self-cancelled import is not a supervisor cancellation. Letting
            # it silently retire this job would strand the waiting client.
            if not asyncio.current_task().cancelling():
                raise RuntimeError("P dependency cancelled unexpectedly") from exc
            raise
        finally:
            # Never drop a new lease on this stream when an older send fails.
            # Failed migrations stay owned until the run's device drain.
            if not released:
                self.scheduler.finish(forward)

    async def d_loop(self, d):
        queue, decoder = self.d_queue[d], self.decode[d]
        while True:
            if not decoder.live:
                item = await queue.get()
                if item is _STOP:
                    return
                await decoder.admit(item, self.emit)
            # Admissions now compute a prompt tail. New arrivals during this
            # snapshot must not indefinitely postpone incumbent decode steps.
            for _ in range(queue.qsize()):
                item = queue.get_nowait()
                if item is _STOP:
                    if decoder.live:
                        raise RuntimeError("unclosed D work during normal shutdown")
                    return
                await decoder.admit(item, self.emit)
            await decoder.step(self.emit)
            # A pure synchronous/substitute backend must not starve admissions.
            await asyncio.sleep(0)
