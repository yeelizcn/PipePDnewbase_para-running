"""Regression checks for failed batches and transfer namespace ownership."""
import asyncio
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError

from pd_serving import CostModel, RequestKind
from pd_serving.input import RequestInput
from pd_serving.interfaces import execute_p_stage
from pd_serving.runtime import PDServingEngine, run_dataset
from pd_serving.impl.kv_transport import KVHTTPClient, KVHTTPServer
from pd_serving.impl.vllm_d_endpoint import VLLMDClusterEndpoint
from pd_serving.impl.vllm_history_provider import VLLMGPUHistoryProvider
from tests.fake_impl import FakePWorker, FakeDEndpoint, FakeConnector


class FailureOwnershipTests(unittest.IsolatedAsyncioTestCase):
    async def test_failed_batch_discards_unstarted_requests_and_engine_is_reusable(self):
        class FailedP(FakePWorker):
            async def execute_prefill(self, *args):
                raise RuntimeError('failed first request')

        engine = PDServingEngine(CostModel(2, 4, 0, 1, 0, 0), FailedP(),
                                 FakeDEndpoint(), FakeConnector(), 1000)
        rows = [RequestInput(str(i), str(i), kind=RequestKind.PREFILL, new_tokens=1)
                for i in range(3)]
        with self.assertRaises(ExceptionGroup):
            await run_dataset(engine, rows, 1, p_gpu_count=1)
        self.assertFalse(engine.batch_running)
        self.assertEqual(len(engine.prefill_queue) + len(engine.reprefill_queue), 0)
        engine.p_worker = FakePWorker()
        result = await run_dataset(engine, rows, 1, p_gpu_count=1)
        self.assertEqual(len(result.completed), 3)

    async def test_prepare_failure_releases_history_registration_before_any_tasks_start(self):
        request = SimpleNamespace(request_id='r', kind=RequestKind.REPREFILL)
        for failing in ('history', 'p'):
            with self.subTest(failing=failing):
                d = SimpleNamespace(
                    prepare_history_kv=Mock(side_effect=ValueError('history failed'))
                    if failing == 'history' else Mock(return_value=object()),
                    release_pipeline=AsyncMock(),
                    export_prepared_history=AsyncMock())
                p = SimpleNamespace(prepare_prefill=Mock(side_effect=ValueError('p failed')),
                                    execute_prepared_prefill=AsyncMock())
                with self.assertRaises(ValueError):
                    await execute_p_stage(request, p, d, SimpleNamespace())
                d.release_pipeline.assert_awaited_once_with(request, None)
                d.export_prepared_history.assert_not_awaited()
                p.execute_prepared_prefill.assert_not_awaited()

    async def test_outbound_delete_failure_still_releases_history_export(self):
        d = object.__new__(VLLMDClusterEndpoint)
        provider = object.__new__(VLLMGPUHistoryProvider)
        provider.release_export = AsyncMock()
        d._replica = lambda req: SimpleNamespace(history_provider=provider)
        d.store = SimpleNamespace(delete=Mock(side_effect=OSError('store unavailable')))
        req = SimpleNamespace(request_id='r')
        kv = SimpleNamespace(transfer_metadata={'namespace': 'n'})
        with self.assertRaisesRegex(OSError, 'store unavailable'):
            await d.release_pipeline(req, kv)
        provider.release_export.assert_awaited_once_with('r')
        provider.release_export.reset_mock()
        await d.release_pipeline(req, None)
        provider.release_export.assert_awaited_once_with('r')


class UploadOwnershipTests(unittest.TestCase):
    def test_delete_during_upload_is_rejected_without_corrupting_quota(self):
        import pd_serving.impl.kv_transport as transport
        with TemporaryDirectory() as directory:
            server = KVHTTPServer(('127.0.0.1', 0), Path(directory), 'secret')
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            client = KVHTTPClient(f'http://127.0.0.1:{server.server_port}', 'secret', 2)
            namespace = 'a' * 32
            opened = threading.Event()
            original = transport.tempfile.NamedTemporaryFile

            def staging_file(*args, **kwargs):
                result = original(*args, **kwargs)
                opened.set()
                return result

            try:
                with patch.object(transport.tempfile, 'NamedTemporaryFile', staging_file):
                    with socket.create_connection(server.server_address, timeout=2) as conn:
                        conn.sendall((f'PUT /objects/{namespace}/rank0_group0 HTTP/1.0\r\n'
                                      'Authorization: Bearer secret\r\n'
                                      'Content-Length: 8\r\n\r\n').encode() + b'abcd')
                        self.assertTrue(opened.wait(2))
                        with self.assertRaises(HTTPError) as error:
                            client.delete(namespace)
                        self.assertEqual(error.exception.code, 409)
                        self.assertEqual(server.used, 0)
                        conn.sendall(b'efgh')
                        response = conn.makefile('rb').read()
                        self.assertIn(b'201', response.splitlines()[0])
                self.assertEqual(client.get(namespace + '/rank0_group0'), b'abcdefgh')
                self.assertEqual(server.used, 8)
                self.assertEqual(server.reserved, 0)
                self.assertEqual(server.active_writes, {})
                client.delete(namespace)
                self.assertEqual(server.used, 0)
            finally:
                server.shutdown()
                server.server_close()
                thread.join()
