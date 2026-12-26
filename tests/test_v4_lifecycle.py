from concurrent.futures import Future
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock
import unittest
from pd_serving.impl.forward_pool import ForwardPool


class Lifecycle(unittest.TestCase):
    def setUp(self):
        p = self.p = object.__new__(ForwardPool)
        p.lock = Lock()
        p.pages = [1, 2]
        p.jobs = {}
        p.draining = set()
        p.c = SimpleNamespace(
            limits=dict(width=1, mode="independent", max_inflight_requests=2),
            block_size=16,
            max_model_len=64,
            _validate=Mock(),
            client=Mock(),
            rank=0,
        )
        p.pool = Mock()

    def row(self, name, n=32):
        return dict(
            tokens=[2] * n,
            load=None,
            save=dict(namespace=name, token_count=n, token_start=0, ranges=[(0, 1)]),
            measurement=dict(
                request_id=name,
                batch_id="b",
                members=[name],
                requested_L=n,
                requested_H=0,
                kind="prefill",
            ),
        )

    def test_budget_and_failed_compute(self):
        p = self.p
        r = self.row("a")
        p.submit([r])
        with self.assertRaises(MemoryError):
            p.submit([self.row("b")])
        self.assertEqual(p.pages, [])
        self.assertEqual(p.status("a", True)["state"], "pending")
        p._release(r, "compute failed")
        self.assertEqual(p.status("a", True)["state"], "failed")
        self.assertEqual(p.status("a", True)["state"], "missing")
        self.assertEqual(p.pages, [1, 2])
        self.assertFalse(p.jobs)
        p.pool.submit.side_effect = RuntimeError("pool stopped")
        with self.assertRaises(RuntimeError):
            p.submit([self.row("a")])
        self.assertFalse(p.jobs)
        self.assertEqual(p.pages, [1, 2])

    def test_independent_release(self):
        p = self.p
        a, b = self.row("a", 16), self.row("b", 16)
        for r in [a, b]:
            p.submit([r])
            r["sends"][0] = Future()
            r["metrics"] = dict(compute_end_ns=4)
            r["published"][0] = 6
            p.draining.add(r["id"])
        self.assertTrue(p.status("a")["compute_done"])
        b["sends"][0].set_result(None)
        p._release(b, None)
        self.assertEqual(p.status("b", True)["pipeline_finished_ns"], 6)
        self.assertEqual(p.pages, [1])
        a["sends"][0].set_exception(TimeoutError("send timeout"))
        p._release(a, None)
        self.assertEqual(p.status("a", True)["state"], "failed")
        self.assertEqual(p.pages, [1, 2])
        self.assertFalse(p.jobs or p.draining)
        p.c.client.put_json.assert_called_once()
