"""Single background exporter per D worker. No CUDA calls in status/cancel RPCs."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock
from time import monotonic_ns


class ExportJob:
    def __init__(self, handle, timeout):
        self.handle = handle
        self.cancel = Event()
        self.lock = Lock()
        self.submitted_ns = monotonic_ns()
        self.deadline_ns = self.submitted_ns + int(timeout * 1e9)
        self.groups = []
        self.state = "pending"
        self.error = None
        self.done_ns = None

    def check(self):
        if self.cancel.is_set():
            raise InterruptedError("history export cancelled")
        if monotonic_ns() >= self.deadline_ns:
            raise TimeoutError("history export deadline exceeded")

    def published(self, index, read_ns, size):
        with self.lock:
            self.groups.append(dict(group=index, gpu_read_ns=read_ns, bytes=size,
                                    published_ns=monotonic_ns()))

    def snapshot(self):
        with self.lock:
            return dict(handle=self.handle, state=self.state, submitted_ns=self.submitted_ns,
                        groups=list(self.groups), done_ns=self.done_ns, error=self.error)


class HistoryExports:
    def __init__(self, history, timeout, workers=1, capacity=64):
        self.history = history
        self.timeout = timeout
        self.capacity = capacity
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="history-export")
        self.jobs = {}  # owned by the worker RPC thread

    def submit(self, session, turn, desc, send):
        handle = desc["namespace"]
        if handle in self.jobs:
            raise ValueError("duplicate export handle")
        if len(self.jobs) >= self.capacity:
            raise RuntimeError("too many unreleased history exports")
        job = ExportJob(handle, self.timeout)
        row = self.history.pin(session, turn, desc)

        def run():
            state, error = "done", None
            try:
                job.check()
                send(row, job)
            except Exception as exc:
                state = "cancelled" if isinstance(exc, InterruptedError) else "failed"
                error = f"{type(exc).__name__}: {exc}"
            finally:
                self.history.unpin(row)
                with job.lock:
                    job.done_ns = monotonic_ns()
                    job.state, job.error = state, error

        try:
            self.pool.submit(run)
        except BaseException:
            self.history.unpin(row)
            raise
        self.jobs[handle] = job
        return handle

    def control(self, operation, handle):
        job = self.jobs.get(handle)
        if job is None:
            if operation == "export_status":
                raise KeyError("unknown history export")
            return {"handle": handle, "state": "absent"}
        if operation == "export_cancel":
            job.cancel.set()
        result = job.snapshot()
        if operation == "export_release":
            if result["state"] == "pending":
                raise RuntimeError("export still active")
            del self.jobs[handle]
        return result

    def shutdown(self):
        for job in self.jobs.values():
            job.cancel.set()
        self.pool.shutdown(wait=True)
        self.jobs.clear()
