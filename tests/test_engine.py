import unittest

from pd_serving import CostModel
from pd_serving.scheduler import Request, RequestKind
from pd_serving.input import RequestInput
from pd_serving.runtime import PDServingEngine
from tests.fake_impl import FakeConnector, FakeDEndpoint, FakePWorker


class EngineTests(unittest.IsolatedAsyncioTestCase):
    def make_engine(self):
        return PDServingEngine(
            CostModel(2, 4, 0.01, 0.1, 0.001, 0.02),
            FakePWorker(), FakeDEndpoint(), FakeConnector(), 5,
        )

    async def test_submit_and_execute_prefill(self):
        engine = self.make_engine()
        request = engine.submit(RequestInput("p", "hello"), 4)
        output = await engine.execute_next(now=0)
        self.assertEqual(request.request_id, output.request_id)
        self.assertEqual(len(engine.prefill_queue), 0)

    async def test_reprefill_uses_reprefill_queue(self):
        engine = self.make_engine()
        engine.submit(RequestInput("r", "later", history_tokens=10), 2)
        output = await engine.execute_next(now=0, reprefill=True)
        self.assertEqual(output.request_id, "r")
        self.assertEqual(len(engine.reprefill_queue), 0)

    def test_layer_fixed_seconds_is_added_once_per_layer(self):
        model = CostModel(2, 4, 0, 0, 0, 0, num_layers=3,
                          layer_fixed_seconds=0.002)
        request = Request("fixed", RequestKind.PREFILL, 1)
        self.assertAlmostEqual(model.estimate_layer(request), 0.002)
        self.assertAlmostEqual(model.estimate(request), 0.006)

    def test_empirical_calibration_corrects_short_length_without_dropping_history(self):
        model = CostModel(2, 4, 1e-6, 0.0, 1e-6, 0.001,
                          calibration_points=((10, 0.004), (100, 0.008)))
        short = Request("short", RequestKind.PREFILL, 10)
        self.assertAlmostEqual(model.estimate_layer(short), 0.004)

        # H still contributes through the paper max() term; calibration is a
        # length-dependent correction rather than a replacement for history.
        with_history = Request("history", RequestKind.REPREFILL, 10, history_tokens=20)
        self.assertGreater(model.estimate_layer(with_history), model.estimate_layer(short))
        self.assertGreater(model.estimate_layer(with_history)
                           - model.estimate_layer(short), 0.01)


if __name__ == "__main__":
    unittest.main()
