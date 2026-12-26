"""Verify launch ordering without requiring CUDA or importing vLLM on CI."""
import ast
from concurrent.futures import Future
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest

import yaml

from deploy.prepare_baseline_comparison import prepare


class BaselineTransferTests(unittest.TestCase):
    def connector(self, deferred):
        # Compile the production hooks against a fake CUDA event/stream; tests
        # assert when transfers become eligible, rather than GPU duration.
        tree = ast.parse(Path("src/pd_serving/impl/grouped_vllm_connector.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "GroupedKVConnector")
        methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
                   and n.name in {"kv_write_ready", "wait_for_save"}]
        ns = dict(time=time, layer_number=int, ready_key=lambda *a: "ready",
                  torch=SimpleNamespace(cuda=SimpleNamespace(
                      Event=lambda: SimpleNamespace(record=lambda stream: None), current_stream=lambda: None)))
        exec(compile(ast.Module(body=methods, type_ignores=[]), "connector_hooks", "exec"), ns)
        row = {"id": "request", "save": {"ranges": [[0, 2]]}}
        obj = SimpleNamespace(step=[row], timeline_path=None, layers=2, write_ready_layers=set(),
                              send_after_forward=deferred, measurement_timer=None,
                              loads={}, sends=[], send_groups={1: [(row, 0, 0, 2)]}, rank=0)
        obj.transfers = []
        obj._trace = lambda *args, **kw: None
        obj._save_group = lambda *args: obj.transfers.append(args)
        def submit(fn, *args):
            fn(*args)
            future = Future()
            future.set_result(None)
            return future
        obj.sender = SimpleNamespace(submit=submit)
        obj.client = SimpleNamespace(put_json=lambda *args: None)
        obj.kv_write_ready = ns["kv_write_ready"].__get__(obj)
        obj.wait_for_save = ns["wait_for_save"].__get__(obj)
        return obj

    def test_whole_forward_defers_all_transfer_until_forward_exit(self):
        obj = self.connector(True)
        obj.kv_write_ready("0")
        obj.kv_write_ready("1")
        self.assertEqual(obj.transfers, [])
        obj.wait_for_save()
        self.assertEqual(len(obj.transfers), 1)

    def test_pipeline_remains_eligible_at_group_kv_ready(self):
        obj = self.connector(False)
        obj.kv_write_ready("0")
        self.assertEqual(obj.transfers, [])
        obj.kv_write_ready("1")
        self.assertEqual(len(obj.transfers), 1)
        obj.wait_for_save()
        self.assertEqual(len(obj.transfers), 1)

    def test_incomplete_forward_cannot_publish(self):
        obj = self.connector(True)
        obj.kv_write_ready("0")
        with self.assertRaises(RuntimeError):
            obj.wait_for_save()
        self.assertEqual(obj.transfers, [])

    def test_preparation_covers_long_inputs_and_preserves_old_runs(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "prepared"
            manifest = prepare("configs/pd.local.yaml", "configs/model.yaml", output)
            self.assertEqual(len(manifest["files"]), 40)
            self.assertGreaterEqual(manifest["max_group_bytes"], manifest["largest_raw_group_bytes"])
            whole = yaml.safe_load((output / "whole_forward.yaml").read_text())
            self.assertTrue(whole["grouping"]["send_after_forward"])
            self.assertEqual(whole["grouping"]["p_to_d_ranges"], [[0, 28]])
            sample = json.loads((output / manifest["files"][0]["path"]).read_text())
            self.assertEqual(len(sample["token_ids"]), sample["new_tokens"])
            with self.assertRaises(FileExistsError):
                prepare("configs/pd.local.yaml", "configs/model.yaml", output)


if __name__ == "__main__":
    unittest.main()
