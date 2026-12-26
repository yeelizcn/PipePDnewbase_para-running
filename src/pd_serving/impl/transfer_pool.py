"""Bounded workers. Disjoint send/receive credits avoid GET vs PUT deadlocks."""

from contextlib import contextmanager
from queue import Queue
from threading import BoundedSemaphore, Lock
from time import monotonic_ns


class Channels:
    def __init__(self, streams, pending):
        self.free = Queue()
        for stream in streams:
            self.free.put(stream)
        self.slots = BoundedSemaphore(pending)
        self.active = 0
        self.lock = Lock()

    @contextmanager
    def lease(self):
        stream = self.free.get()
        with self.lock:
            self.active += 1
            active = self.active
        try:
            yield stream, active
        finally:
            with self.lock:
                self.active -= 1
            self.free.put(stream)

    def submit(self, executor, fn, *args):
        submitted = monotonic_ns()
        self.slots.acquire()
        try:
            future = executor.submit(fn, *args, submitted_ns=submitted)
        except BaseException:
            self.slots.release()
            raise
        future.add_done_callback(lambda _: self.slots.release())
        return future


def stream_count(settings, name, group_bytes, scratch):
    # Separate half budgets per direction. Include local-history reconstruction,
    # pinned staging, index tensors and device copies even for short deltas.
    capacities = [
        settings[name],
        settings["max_pending_transfers"] // 2,
        settings["max_inflight_kv_bytes"] // (2 * group_bytes),
        settings["max_pinned_memory_bytes"] // (2 * group_bytes),
        settings["max_gpu_buffer_bytes"] // (2 * (group_bytes + scratch)),
    ]
    count = min(capacities)
    if not count:
        raise ValueError("insufficient staging budget for one channel per direction")
    return count
