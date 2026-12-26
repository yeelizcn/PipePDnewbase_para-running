import unittest
from dataclasses import replace
from unittest.mock import patch

from pd_serving.scheduler import CostModel, RequestKind
from pd_serving.input import RequestInput
from pd_serving.runtime import PDServingEngine, run_dataset
from pd_serving.runtime.layer_planner import group_task_layers
from tests.fake_impl import FakePWorker, FakeDEndpoint, FakeConnector


class EntryPlanningTests(unittest.IsolatedAsyncioTestCase):
    def setup_engine(self):
        calls = []
        engine = PDServingEngine(CostModel(2, 4, .01, .1, .001, .02, num_layers=2),
                                 FakePWorker(), FakeDEndpoint(), FakeConnector(), 5)
        def planner(req):
            self.assertEqual(len(engine.prefill_queue) + len(engine.reprefill_queue), 0)
            calls.append(req.request_id)
            plan = group_task_layers(req.request_id, new_tokens=req.new_tokens,
                history_tokens=req.history_tokens, d_model=2, d_ff=4, num_layers=2,
                projection_coeff=.01, linear_coeff=.1, attention_coeff=.001,
                history_coeff=.02, num_kv_heads=1, head_dim=2, bytes_per_element=2,
                tensor_parallel_size=1, bandwidth_bytes_per_second=1000,
                launch_seconds=10, layer_compute_weights=(1, 3))
            return replace(req, layer_plan=plan)
        engine.request_planner = planner
        return engine, calls

    async def test_batch_plans_once_before_queues_and_reuses_compute(self):
        engine, calls = self.setup_engine()
        original = CostModel.estimate_layer
        with patch.object(CostModel, 'estimate_layer', autospec=True, side_effect=original) as formula:
            result = await run_dataset(engine, [RequestInput('p', 'x', new_tokens=4),
                RequestInput('r', 'y', new_tokens=4, history_tokens=8)], 4,
                worker_factory=lambda *_: FakePWorker())
            self.assertEqual(formula.call_count, 2)
        self.assertEqual(calls, ['p', 'r'])
        for req in (*result.plan.prefill, *result.plan.reprefill):
            plan = req.layer_plan
            self.assertEqual(bool(plan.d_to_p), req.kind == RequestKind.REPREFILL)
            self.assertTrue(plan.p_to_d)
            self.assertAlmostEqual(plan.layer_compute_seconds[1], 3 * plan.layer_compute_seconds[0])
            self.assertEqual(result.plan.estimated_seconds[req.request_id], plan.compute_total_seconds)
            self.assertGreater(plan.estimated_prefill_finish, plan.compute_total_seconds)
            with patch.object(CostModel, 'estimate_layer', side_effect=AssertionError('recomputed')):
                self.assertEqual(engine.cost_model.estimate(req), plan.compute_total_seconds)

    def test_single_submit_uses_same_entry_contract(self):
        engine, calls = self.setup_engine()
        req = engine.submit(RequestInput('p', 'x'), 4)
        self.assertEqual(calls, ['p'])
        self.assertIs(engine.prefill_queue.pop_next(0), req)
        self.assertIs(engine.plan_request(req), req)
        self.assertEqual(calls, ['p'])

    async def test_invalid_planning_does_not_enqueue_partial_batch(self):
        engine, _ = self.setup_engine()
        def invalid(req):
            raise ValueError('invalid plan')
        with self.assertRaises(ValueError):
            await run_dataset(engine, [RequestInput('p', 'x')], 4, request_planner=invalid)
        self.assertEqual(len(engine.prefill_queue) + len(engine.reprefill_queue), 0)
