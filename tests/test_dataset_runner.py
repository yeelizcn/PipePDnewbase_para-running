import json
import tempfile
import unittest
from pathlib import Path

from pd_serving import CostModel
from pd_serving.input import load_dataset
from pd_serving.input import RequestInput, build_request
from pd_serving.scheduler import RequestKind
from pd_serving.runtime import PDServingEngine, run_dataset
from tests.fake_impl import FakeConnector, FakeDEndpoint, FakePWorker


class DatasetTests(unittest.IsolatedAsyncioTestCase):
    def test_prompt_and_explicit_kind_reach_request(self):
        request = build_request(
            RequestInput("r", "real prompt", kind=RequestKind.REPREFILL), 4
        )
        self.assertEqual(request.prompt, "real prompt")
        self.assertEqual(request.kind, RequestKind.REPREFILL)

    def test_load_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            path.write_text(
                json.dumps({"request_id": "p", "kind": "prefill", "prompt": "x"}) + "\n"
                + json.dumps({"request_id": "r", "kind": "reprefill", "history_tokens": 4, "prompt": "y"}) + "\n",
                encoding="utf-8",
            )
            records = load_dataset(path)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[1].kind.value, "reprefill")

    async def test_run_dataset_drains_both_queues(self):
        engine = PDServingEngine(
            CostModel(2, 4, 0.01, 0.1, 0.001, 0.02),
            FakePWorker(), FakeDEndpoint(), FakeConnector(), 5,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.json"
            path.write_text(json.dumps([
                {"request_id": "p", "kind": "prefill", "prompt": "x"},
                {"request_id": "r", "kind": "reprefill", "history_tokens": 4, "prompt": "y"},
            ]), encoding="utf-8")
            result = await run_dataset(engine, load_dataset(path), 4,
                                       worker_factory=lambda kind, gpu_ids: FakePWorker())
        self.assertEqual(result.submitted, 2)
        self.assertEqual(len(result.completed), 2)


if __name__ == "__main__":
    unittest.main()
