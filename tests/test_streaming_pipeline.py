"""CPU checks for bidirectional overlap, ownership and atomic publication."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError

from pd_serving.interfaces import (KVBundle, PrefillOutput, execute_p_stage,
                                   execute_d_stage)
from pd_serving.scheduler import RequestKind
from pd_serving.impl.kv_transport import KVHTTPClient, KVHTTPServer


class StreamingPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_batch_wrapper_preserves_streaming_and_per_request_timing(self):
        from pd_serving import CostModel
        from pd_serving.input import RequestInput
        from pd_serving.runtime import PDServingEngine, run_dataset

        second_p = asyncio.Event()

        class P:
            def prepare_prefill(self, req):
                return KVBundle(req.request_id, (), {})

            async def execute_prepared_prefill(self, req, history, bundle):
                if req.request_id == "second":
                    second_p.set()
                return PrefillOutput(req.request_id, bundle)

        class D:
            def prepare_history_kv(self, req):
                raise AssertionError("prefill has no history")

            async def enqueue_streaming_decode(self, req, bundle):
                if req.request_id == "first":
                    await second_p.wait()
                return req.request_id

            async def release_pipeline(self, *args):
                pass

        class Connector:
            async def transfer(self, rid, direction, bundle):
                return bundle

            async def fail(self, *args):
                raise AssertionError("unexpected failure")

        worker = P()
        engine = PDServingEngine(CostModel(2, 4, 0, 1, 0, 0), worker, D(), Connector(), 1000)
        records = [RequestInput(name, name, kind=RequestKind.PREFILL, new_tokens=1)
                   for name in ("first", "second")]
        result = await asyncio.wait_for(run_dataset(engine, records, 1, p_gpu_count=1), 2)
        self.assertEqual({row.decoded_text for row in result.completed}, {"first", "second"})
        first, second = result.timings["first"], result.timings["second"]
        self.assertLess(first.d_started_at, second.p_started_at)
        self.assertGreaterEqual(first.d_finished_at, second.p_started_at)

    async def test_both_directions_start_before_producer_completion(self):
        request = SimpleNamespace(request_id="r", kind=RequestKind.REPREFILL)
        first_history = asyncio.Event()
        p_consumed = asyncio.Event()
        d_consuming = asyncio.Event()
        p_published = asyncio.Event()
        events = []
        history = KVBundle("r", (), {"ranges": [[0, 2], [2, 4]]})
        target = KVBundle("r", (), {"ranges": [[0, 1], [1, 4]]})

        class P:
            def prepare_prefill(self, req):
                return target

            async def execute_prepared_prefill(self, req, kv, prepared):
                self_history = kv
                assert self_history is history and prepared is target
                await first_history.wait()
                events.append("p_consumes_history")
                p_consumed.set()
                await d_consuming.wait()
                events.append("p_finished")
                p_published.set()
                return PrefillOutput("r", prepared)

        class D:
            def prepare_history_kv(self, req):
                return history

            async def export_prepared_history(self, req, bundle):
                first_history.set()
                await p_consumed.wait()
                events.append("history_finished")

            async def enqueue_streaming_decode(self, req, bundle):
                assert bundle is target
                events.append("d_receives")
                d_consuming.set()
                await p_published.wait()
                return "answer"

            async def release_pipeline(self, req, bundle):
                events.append("cleanup")

        class Connector:
            async def transfer(self, rid, direction, bundle):
                return bundle

            async def fail(self, bundle, exc):
                raise AssertionError("unexpected failure")

        d = D()
        output = await asyncio.wait_for(execute_p_stage(request, P(), d, Connector()), 2)
        self.assertNotIn("cleanup", events)
        result = await execute_d_stage(request, output, d)
        self.assertEqual(result.decoded_text, "answer")
        self.assertIsNone(result.decode_task)
        self.assertLess(events.index("p_consumes_history"), events.index("history_finished"))
        self.assertLess(events.index("d_receives"), events.index("p_finished"))
        self.assertEqual(events[-1], "cleanup")
        self.assertEqual(target.transfer_metadata["ranges"], [[0, 1], [1, 4]])
        self.assertEqual(history.transfer_metadata["ranges"], [[0, 2], [2, 4]])

    async def test_failure_notifies_consumer_and_drains_before_cleanup(self):
        failed, exited = asyncio.Event(), asyncio.Event()
        bundle = KVBundle("r", (), {})
        request = SimpleNamespace(request_id="r", kind=RequestKind.PREFILL)

        class P:
            def prepare_prefill(self, req):
                return bundle

            async def execute_prepared_prefill(self, *args):
                raise ValueError("producer failed")

        class D:
            def prepare_history_kv(self, req):
                raise AssertionError("not a history request")

            async def enqueue_streaming_decode(self, *args):
                await failed.wait()
                exited.set()
                raise RuntimeError("consumer stopped")

            async def release_pipeline(self, *args):
                assert exited.is_set()

        class Connector:
            async def fail(self, *args):
                failed.set()

        with self.assertRaisesRegex(ValueError, "producer failed"):
            await asyncio.wait_for(execute_p_stage(request, P(), D(), Connector()), 2)


class PublicationTests(unittest.TestCase):
    def test_wait_publication_failure_timeout_and_authentication(self):
        with TemporaryDirectory() as root:
            server = KVHTTPServer(("127.0.0.1", 0), Path(root), "secret")
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            client = KVHTTPClient(url, "secret", timeout=2)
            key = "a" * 32 + "/rank0_group0"
            try:
                with ThreadPoolExecutor() as pool:
                    waiting = pool.submit(client.wait_get, key)
                    client.put(key, b"complete group")
                    self.assertEqual(waiting.result(2), b"complete group")
                    failed_key = "b" * 32 + "/rank0_group0"
                    waiting = pool.submit(client.wait_get, failed_key)
                    client.put_json("b" * 32 + "/error", {"message": "failure"})
                    with self.assertRaisesRegex(RuntimeError, "producer failed"):
                        waiting.result(2)
                with self.assertRaises(HTTPError) as error:
                    KVHTTPClient(url, "wrong", 1).wait_get(key)
                self.assertEqual(error.exception.code, 401)
                with self.assertRaises(TimeoutError):
                    KVHTTPClient(url, "secret", .1).wait_get("c" * 32 + "/rank0_group0")
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
