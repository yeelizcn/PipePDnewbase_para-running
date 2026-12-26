import unittest
from unittest.mock import MagicMock
from deploy.calibrate_v4 import matrix, workload, score, channels
from deploy.probe_links import probe, fit


class CalibrationTest(unittest.TestCase):
    def test_grid(self):
        rows = list(matrix("batched"))
        self.assertEqual(
            {
                r["width"]
                for r in rows
                if r.get("pairs") and not r["mixed"] and sum(l for l, h in r["pairs"]) == 1024
            },
            {1, 2, 4, 8, 16},
        )
        case = next(r for r in rows if r.get("mixed") and r["width"] == 4 and r["pairs"][0][1])
        self.assertEqual([(r["new_tokens"], r["history_tokens"]) for r in workload(case)], case["pairs"])

    def test_validate(self):
        sample = dict(type="gamma", id="a", forward_id="1", predicted=2, measured=1)
        with self.assertRaises(ValueError):
            score([sample], [dict(sample, id="b")])
        row = score([sample], [dict(sample, forward_id="2")])["gamma"]
        self.assertEqual(row["status"], "diagnostic_only")
        self.assertEqual(row["MAPE"], 1)
        self.assertEqual(row["within_10"], 0)

    def test_local_wire(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from threading import Thread
        from pd_serving.impl.kv_transport import KVHTTPServer, KVHTTPClient

        with TemporaryDirectory() as d, KVHTTPServer(("127.0.0.1", 0), Path(d), "demo") as server:
            t = Thread(target=server.serve_forever)
            t.start()
            try:
                client = KVHTTPClient(f"http://127.0.0.1:{server.server_port}", "demo", 5)
                result = probe(client, 2, 65536, "duplex")
                self.assertEqual(len(result), 4)
                self.assertFalse(list(Path(d).iterdir()))
            finally:
                server.shutdown()
                t.join(2)

    def test_probe(self):
        store = MagicMock()
        objects = {}
        store.put.side_effect = objects.__setitem__
        store.get.side_effect = objects.__getitem__
        self.assertEqual(len(probe(store, 2, 128, "duplex")), 4)
        store.delete.assert_called_once()
        a, b = fit([dict(bytes=1000, measured=2), dict(bytes=2000, measured=3)])
        self.assertAlmostEqual(a, 0.001)
        self.assertAlmostEqual(b, 1e6)
        group = dict(
            direction="p_to_d",
            operation="send",
            active_transfers=1,
            submitted_ns=1,
            acquired_ns=1001,
            finished_ns=2001,
            wire_bytes=100,
            status="done",
        )
        row = next(channels([group]))
        self.assertEqual(row["aggregate_MB_s"], 100)
