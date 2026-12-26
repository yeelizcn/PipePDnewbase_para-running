"""Paper grouping with cached compute, SJF dispatch and v3 delta descriptors."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

from pd_serving.impl.prefill_pipeline import plan_prefill_pipeline
from pd_serving.impl.reprefill_pipeline import plan_reprefill_pipeline
from pd_serving.impl.vllm_p_worker import VLLMPClusterWorker, VLLMPWorkerConfig
from pd_serving.input import RequestInput
from pd_serving.runtime import PDServingEngine, run_dataset
from pd_serving.runtime.pd_config import PDConfig
from pd_serving.scheduler import CostModel, Request, RequestKind
from tests.fake_impl import FakeConnector, FakeDEndpoint, FakePWorker

ROOT = Path(__file__).resolve().parents[1]


class PipelineDispatchTests(unittest.IsolatedAsyncioTestCase):
    def configured(self):
        config = PDConfig(ROOT / 'configs/pd.yaml', ROOT / 'configs/model.yaml')
        config.data['grouping'].update(strategy='prefill_pipeline',
            reprefill_strategy='reprefill_pipeline', bandwidth_bytes_per_second=2048,
            launch_seconds=2, kv_ready_intercept_seconds=.125,
            kv_ready_seconds_per_token=.125, kv_ready_calibration_points=[])
        return config, CostModel(3584, 18944, 0, 1, 0, 0, num_layers=28)

    async def test_compute_once_then_sjf_then_group_then_execute(self):
        config, costs = self.configured()
        events = []
        engine = PDServingEngine(costs, FakePWorker(), FakeDEndpoint(), FakeConnector(), 1000)

        def estimate(req):
            self.assertEqual(len(engine.prefill_queue), 0)
            self.assertEqual(len(engine.reprefill_queue), 0)
            events.append(('estimate', req.request_id))
            result = config.plan_request(req, costs, defer_grouping=True)
            self.assertEqual(result.layer_plan.p_to_d, ())
            return result

        def group(req):
            events.append(('group', req.request_id))
            with patch.object(CostModel, 'estimate_layer', side_effect=AssertionError('recompute')):
                return config.plan_request(req, costs)

        class Worker(FakePWorker):
            async def execute_prefill(self, req, history_kv):
                events.append(('execute', req.request_id))
                self_plan = req.layer_plan
                if not self_plan.p_to_d:
                    raise AssertionError('unplanned execution')
                return await super().execute_prefill(req, history_kv)

        records = [RequestInput(name, '', new_tokens=n, token_ids=tuple(range(n)))
                   for name, n in [('long', 4), ('short', 1)]]
        original = CostModel.estimate_layer
        with patch.object(CostModel, 'estimate_layer', autospec=True, side_effect=original) as formula:
            result = await run_dataset(engine, records, 1, p_gpu_count=1,
                worker_factory=lambda *_: Worker(), request_planner=estimate, dispatch_planner=group)
        self.assertEqual(formula.call_count, 2)
        self.assertEqual(events, [('estimate', 'long'), ('estimate', 'short'),
            ('group', 'short'), ('execute', 'short'), ('group', 'long'), ('execute', 'long')])
        for req in result.plan.prefill:
            self.assertTrue(req.layer_plan.p_to_d)
            self.assertEqual(result.plan.estimated_seconds[req.request_id],
                             req.layer_plan.compute_total_seconds)

    def test_reprefill_delta_bytes_and_early_kappa_and_explicit_kind(self):
        config, costs = self.configured()
        for h in (0, 16):
            req = Request('r', RequestKind.REPREFILL, 1, h, token_ids=tuple(range(h+1)),
                          session_id='s', turn_index=1)
            with patch('pd_serving.impl.prefill_pipeline.plan_prefill_pipeline',
                       side_effect=AssertionError('wrong request kind')):
                prepared = config.plan_request(req, costs, defer_grouping=True)
                grouped = config.plan_request(prepared, costs)
            plan = grouped.layer_plan
            self.assertEqual(plan.kv_ready_seconds, .25)
            self.assertEqual(sum(g.byte_size for g in plan.p_to_d), 28 * 2048)
            self.assertEqual(sum(g.byte_size for g in plan.d_to_p), h * 28 * 2048)
            self.assertEqual(len(plan.d_to_p), 28 if h else 0)
            self.assertIs(config.plan_request(grouped, costs), grouped)
            worker = VLLMPClusterWorker(VLLMPWorkerConfig('http://unused:60001', (0,)), config)
            bundle = worker.prepare_prefill(grouped)
            desc = bundle.transfer_metadata
            self.assertEqual(desc['token_start'], h)
            self.assertEqual(desc['ranges'], [[g.start, g.end] for g in plan.p_to_d])

    def test_reprefill_early_ready_keeps_internal_history_stalls(self):
        options = dict(request_id='r', compute_seconds=(1, 1, 1), output_bytes=(2, 11, 2),
            history_bytes=(1, 10, 1), bandwidth_bytes_per_second=1, launch_seconds=2,
            p_to_d_ranges=((0, 2), (2, 3)))
        early = plan_reprefill_pipeline(**options, kv_ready_seconds=.25)
        late = plan_reprefill_pipeline(**options)
        self.assertEqual(early.estimated_reprefill_finish, 19)
        self.assertEqual(early.estimated_prefill_finish, 34.25)
        self.assertEqual(late.estimated_prefill_finish, 35)
        self.assertEqual(early.layer_compute_seconds, (1, 1, 1))

    def test_dispatch_rejects_changed_compute_or_identity(self):
        config, costs = self.configured()
        req = config.plan_request(Request('p', RequestKind.PREFILL, 1, token_ids=(1,)),
                                  costs, defer_grouping=True)
        engine = PDServingEngine(costs, FakePWorker(), FakeDEndpoint(), FakeConnector(), 10)
        grouped = config.plan_request(req, costs)
        for bad in (replace(grouped, new_tokens=2),
                    replace(grouped, layer_plan=replace(grouped.layer_plan,
                            layer_compute_seconds=(2,) * 28))):
            with self.assertRaises(ValueError):
                engine.finalize_request(req, lambda _: bad)

    def test_prefill_and_zero_history_reprefill_agree_when_kappa_matches(self):
        options = dict(request_id='p', compute_seconds=(1, 3, 2, 1),
                       output_bytes=(3, 4, 5, 2), bandwidth_bytes_per_second=2,
                       launch_seconds=2, kv_ready_seconds=.25)
        pre = plan_prefill_pipeline(**options)
        rep = plan_reprefill_pipeline(**options, history_bytes=(0, 0, 0, 0))
        self.assertEqual(pre, rep)
