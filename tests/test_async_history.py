"""CPU invariants for the replay driver and asynchronous D worker."""

import asyncio
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock

from pd_serving.impl.gpu_history import GPUHistoryIndex
from pd_serving.impl.history_exports import HistoryExports
from pd_serving.impl.kv_transport import token_digest
from pd_serving.impl.vllm_d_endpoint import VLLMDClusterEndpoint
from pd_serving.impl.vllm_history_provider import VLLMGPUHistoryProvider
from pd_serving.runtime.timeline import merge_workers, record_worker, throughput
from pd_serving.scheduler import RequestKind


def row(key="old", session="b"):
    return dict(id=key, session_id=session, turn_index=0, blocks=[1],
                token_ids=[2, 3], computed_tokens=2)


def request(name):
    return SimpleNamespace(request_id=name, session_id=name, turn_index=1,
                           token_ids=(2, 3, 4), history_tokens=2, kind=RequestKind.REPREFILL)


def config(mode="async", count=1):
    return SimpleNamespace(data={"history_export_mode": mode,
                                "d_endpoints": [{"url": f"http://local:{i}"} for i in range(count)]},
                           store=lambda: None, max_output_tokens=2, tp=1, timeout=1, experiment_id="exp")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.index = GPUHistoryIndex(1)
        self.index.retain(row())
        self.desc = dict(namespace="a" * 32, token_count=2, token_digest=token_digest([2, 3]))
        self.exports = HistoryExports(self.index, 2)
        self.addCleanup(self.exports.shutdown)

    def finish(self, handle):
        deadline = time.monotonic() + 2
        while self.exports.control("export_status", handle)["state"] == "pending":
            self.assertLess(time.monotonic(), deadline)
            time.sleep(.001)
        return self.exports.control("export_release", handle)

    def test_partial_publish_pin_and_lru_eviction(self):
        started, resume = threading.Event(), threading.Event()

        def send(source, job):
            job.published(0, time.monotonic_ns(), 128)
            started.set()
            self.assertTrue(resume.wait(2))
            job.published(1, time.monotonic_ns(), 64)

        handle = self.exports.submit("b", 1, self.desc, send)
        self.assertTrue(started.wait(1))
        state = self.exports.control("export_status", handle)
        self.assertEqual(state["state"], "pending")
        self.assertEqual(len(state["groups"]), 1)
        self.index.retain(row("other", "c"))
        self.assertEqual(self.index.drain_released(), set())
        with self.assertRaises(RuntimeError):
            self.index.clear()
        resume.set()
        result = self.finish(handle)
        self.assertEqual(result["state"], "done")
        self.assertEqual(len(result["groups"]), 2)
        self.assertEqual(self.index.drain_released(), {"old"})
        self.assertFalse(self.index.drain_released())
        self.assertFalse(self.exports.jobs)

    def test_missing_version_and_wrong_digest(self):
        for turn, desc in [(2, self.desc), (1, dict(self.desc, token_digest="bad"))]:
            with self.assertRaises(ValueError):
                self.exports.submit("b", turn, desc, None)
        self.assertFalse(self.exports.jobs)

    def test_failure_and_cancel_release_pins(self):
        def fail(source, job):
            raise OSError("upload failed")

        handle = self.exports.submit("b", 1, self.desc, fail)
        self.assertIn("upload failed", self.finish(handle)["error"])

        def block(source, job):
            job.cancel.wait(1)
            job.check()

        handle = self.exports.submit("b", 1, self.desc, block)
        self.exports.control("export_cancel", handle)
        self.assertEqual(self.finish(handle)["state"], "cancelled")
        self.index.clear()
        self.assertEqual(self.index.drain_released(), {"old"})


class ControlTests(unittest.IsolatedAsyncioTestCase):
    async def test_replica_lock_scope(self):
        for mode, count in [("async", 1), ("locked", 1), ("async", 2)]:
            cluster = VLLMDClusterEndpoint(config(mode, count))
            a = request("a")
            b = next(request(str(i)) for i in range(50)
                     if (cluster.replica_index(str(i)) != cluster.replica_index("a")) == (count == 2))
            started, release = asyncio.Event(), asyncio.Event()
            calls = []

            async def generate(*args, **kwargs):
                calls.append("generate")
                started.set()
                await release.wait()
                return "text"

            cluster._replica(a).client.generate = generate
            export = AsyncMock()
            cluster._replica(b).history_provider.export_prepared = export
            bundle = SimpleNamespace(transfer_metadata={})
            first = asyncio.create_task(cluster.enqueue_streaming_decode(a, bundle))
            await asyncio.wait_for(started.wait(), 1)
            second = asyncio.create_task(cluster.enqueue_streaming_decode(a, bundle))
            reading = asyncio.create_task(cluster.export_prepared_history(b, bundle))
            await asyncio.sleep(0)
            self.assertEqual(reading.done(), mode == "async")
            self.assertEqual(calls, ["generate"])
            release.set()
            await asyncio.wait_for(asyncio.gather(first, second, reading), 1)
            self.assertEqual(len(calls), 2)
            export.assert_awaited_once()

    async def test_reference_window_prepares_only_h_and_clears_on_error(self):
        cfg = config()
        cfg.block = 2
        cfg.data.update(prepare_reference_history=True, read_only_history=True)
        cluster = VLLMDClusterEndpoint(cfg)
        client = cluster.client
        client.generate = AsyncMock()
        capacity = dict(max_blocks=1, used_blocks=0, block_size=2)
        client.history = AsyncMock(side_effect=[capacity, {"used_blocks": 0}])
        cluster.check_existing = AsyncMock()
        b = request("b")
        with self.assertRaisesRegex(ValueError, "replay"):
            async with cluster.reference_window([b]):
                client.generate.assert_awaited_once_with(
                    (2, 3), max_tokens=1, retain_history={"session_id": "b", "turn_index": 0})
                raise ValueError("replay failed")
        self.assertEqual(client.history.await_args.args, ("clear", {}))
        client.history = AsyncMock(return_value=dict(capacity, used_blocks=1))
        with self.assertRaises(ValueError):
            async with cluster.reference_window([b]):
                self.fail("must not overwrite existing history")
        client.history.assert_awaited_once_with("capacity", {})

    async def test_response_excludes_cleanup(self):
        from pd_serving.runtime.timeline import current
        cluster = VLLMDClusterEndpoint(config())
        events = {}
        token = current.set(events)
        cluster.client.generate = AsyncMock(return_value="reply")

        async def release(*args):
            self.assertLessEqual(events["response_complete_ns"], time.monotonic_ns())
            events["cleanup"] = time.monotonic_ns()

        cluster.release_pipeline = release
        try:
            await cluster.enqueue_decode(request("b"), SimpleNamespace(transfer_metadata={}))
        finally:
            current.reset(token)
        self.assertLessEqual(events["decode_lock_acquired_ns"], events["response_complete_ns"])
        self.assertLessEqual(events["response_complete_ns"], events["cleanup"])

    async def test_timeout_and_cancellation_drain_before_release(self):
        for timeout in (True, False):
            provider = VLLMGPUHistoryProvider(config())
            provider.config.timeout = .03 if timeout else 2
            handle = "a" * 32
            calls = []
            polling = asyncio.Event()

            async def rpc(op, body):
                calls.append(op)
                if op == "export_submit":
                    return handle
                if op == "export_status":
                    polling.set()
                    return [dict(handle=handle, state="pending")]
                return [dict(handle=handle, state="cancelled")]

            provider.client.history = rpc
            bundle = SimpleNamespace(transfer_metadata=dict(namespace=handle, ranges=[[0, 1]]))
            task = asyncio.create_task(provider.export_prepared(request("b"), bundle))
            await asyncio.wait_for(polling.wait(), 1)
            if not timeout:
                task.cancel()
            with self.assertRaises(TimeoutError if timeout else asyncio.CancelledError):
                await task
            self.assertEqual(calls[-2:], ["export_cancel", "export_release"])
            self.assertFalse(provider.active)


class TimingTests(unittest.TestCase):
    def test_separate_history_and_outgoing_namespaces(self):
        window = "b" * 32
        meta = dict(window_id=window, request_id="r", experiment_id="exp")
        outgoing, history = dict(namespace="out"), dict(namespace="history")
        p_row = dict(measurement=meta, save=outgoing, load=history)
        d_row = dict(measurement=meta, save=None, load=outgoing)
        send_row = dict(measurement=meta, save=history)
        with TemporaryDirectory() as folder:
            prefix = Path(folder) / "log"
            record_worker(prefix, 0, send_row, "history_submit", time_ns=200)
            record_worker(prefix, 0, send_row, "history_published", time_ns=400,
                          gpu_read_ns=300, group=0, wire_bytes=100)
            record_worker(prefix, 0, p_row, "p_history_ready", time_ns=450, group=0)
            record_worker(prefix, 0, p_row, "first_compute", time_ns=250)
            record_worker(prefix, 0, d_row, "d_group_ready", time_ns=600, group=0)
            events = dict(meta, history_namespace="history", namespace="out", history_groups=1,
                          p_to_d_groups=1, p_arrival_ns=100, response_complete_ns=1000)
            merge_workers(prefix, window, {"r": SimpleNamespace(events=events)}, 1)
            self.assertEqual(events["history_first_ready_ns"], 450)
            self.assertEqual(events["history_effective_MB_s"], 500)
            self.assertEqual(events["kv_d_ready_ns"], 600)

    def test_all_groups_and_ranks_are_required(self):
        window = "a" * 32
        meta = dict(window_id=window, request_id="r", experiment_id="exp")
        row_data = dict(measurement=meta, save=None, load=dict(namespace="kv"))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "logs"
            for rank in (0, 1):
                record_worker(path, rank, row_data, "first_compute", time_ns=2_000_000 + rank)
                for group in (0, 1):
                    record_worker(path, rank, row_data, "d_group_ready", group=group,
                                  time_ns=(3 + rank + group) * 1_000_000)
            events = dict(meta, namespace="kv", p_to_d_groups=2, p_arrival_ns=1_000_000,
                          response_complete_ns=9_000_000, output_tokens=4)
            timings = {"r": SimpleNamespace(events=events)}
            merge_workers(path, window, timings, 2)
            self.assertEqual(events["t_SLO_ms"], 4)
            self.assertEqual(events["post_kv_ms"], 4)
            self.assertEqual(throughput(timings)["output_tokens_per_second"], 500)
            events.pop("worker_events")
            events["p_to_d_groups"] = 3
            with self.assertRaisesRegex(ValueError, "D group"):
                merge_workers(path, window, timings, 2)
