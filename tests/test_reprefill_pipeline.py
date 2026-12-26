"""独立 re-Prefill 规划：入站依赖、出站合并、原协议和双队列隔离。"""

import asyncio
import json
from pathlib import Path
import random
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pd_serving.impl.reprefill_pipeline import plan_reprefill_pipeline
from pd_serving.impl.vllm_d_endpoint import VLLMDClusterEndpoint
from pd_serving.impl.vllm_p_worker import VLLMPClusterWorker, VLLMPWorkerConfig
from pd_serving.input import RequestInput
from pd_serving.runtime import PDServingEngine, run_dataset
from pd_serving.runtime.layer_planner import LayerGroup, TaskLayerPlan, validate_ranges
from pd_serving.runtime.pd_config import PDConfig
from pd_serving.scheduler import CostModel, Request, RequestKind
from tests.fake_impl import FakeConnector, FakeDEndpoint, FakePWorker


ROOT = Path(__file__).resolve().parents[1]


def plan(compute=(1, 1, 1, 1), output=None, history=None, **kwargs):
    options = dict(bandwidth_bytes_per_second=1, launch_seconds=2)
    options.update(kwargs)
    return plan_reprefill_pipeline(
        "r", compute_seconds=compute,
        output_bytes=[2] * len(compute) if output is None else output,
        history_bytes=[1] * len(compute) if history is None else history, **options)


def ranges(groups):
    return [(g.start, g.end) for g in groups]


def configured():
    config = PDConfig(ROOT / "configs/pd.yaml", ROOT / "configs/model.yaml")
    config.data["grouping"].update(bandwidth_bytes_per_second=2048, launch_seconds=2)
    return config, CostModel(3584, 18944, 0, 1, 0, 0, num_layers=28)


class ReprefillPipelineTests(unittest.TestCase):
    def test_restart_merges_outgoing_but_preserves_every_incoming_layer(self):
        result = plan(compute=(100, 1, 1, 1))
        # 到达 3/6/9/12，计算结束 103/104/105/106；尾层合并后 117→116。
        self.assertEqual(ranges(result.p_to_d), [(0, 4)])
        self.assertEqual(ranges(result.d_to_p), [(i, i + 1) for i in range(4)])
        self.assertEqual([g.transfer_seconds for g in result.p_to_d], [10])
        self.assertEqual(result.estimated_reprefill_finish, 106)
        self.assertEqual(result.estimated_prefill_finish, 116)
        self.assertIsNone(result.kv_ready_seconds)

    def test_history_arrival_changes_merging_decisions(self):
        fast = plan(compute=(100, 1, 1, 1), output=[100] * 4)
        slow = plan(compute=(100, 1, 1, 1), output=[100] * 4, history=[100] * 4)
        self.assertEqual(ranges(fast.p_to_d), [(0, 4)])
        self.assertEqual(ranges(slow.p_to_d), [(i, i + 1) for i in range(4)])
        self.assertEqual(slow.estimated_reprefill_finish, 409)
        self.assertEqual(slow.estimated_prefill_finish, 610)

    def test_later_pair_can_merge_repeatedly_after_first_pair_is_rejected(self):
        result = plan(compute=[1] * 5, output=[10] * 5)
        self.assertEqual(ranges(result.p_to_d), [(0, 1), (1, 5)])
        self.assertEqual(result.estimated_reprefill_finish, 16)
        self.assertEqual(result.estimated_prefill_finish, 58)

    def test_strict_inequality_and_short_models(self):
        result = plan(compute=(4, 1, 1), output=(1, 1, 1), launch_seconds=1)
        # tau_c(3)-tau_m(1)=alpha，首对不合并；尾部合并节省 1 秒。
        self.assertEqual(ranges(result.p_to_d), [(0, 1), (1, 3)])
        self.assertEqual(result.estimated_prefill_finish, 11)
        for n in (1, 2):
            result = plan(compute=[1] * n, launch_seconds=100)
            self.assertEqual(len(result.p_to_d), n)
            self.assertEqual(len(result.d_to_p), n)

    def test_tail_uses_history_arrival_and_honors_manual_ranges(self):
        fast = plan((5, 1), history=(1, 1))
        slow = plan((5, 1), history=(1, 10))
        manual = plan((5, 1), history=(1, 1), p_to_d_ranges=((0, 1), (1, 2)))
        self.assertEqual(ranges(fast.p_to_d), [(0, 2)])
        self.assertEqual(ranges(slow.p_to_d), [(0, 1), (1, 2)])
        self.assertEqual(ranges(manual.p_to_d), [(0, 1), (1, 2)])
        self.assertEqual(fast.d_to_p, manual.d_to_p)
        self.assertLess(fast.estimated_prefill_finish, manual.estimated_prefill_finish)

    def test_merged_group_preserves_stalls_inside_the_group(self):
        result = plan(compute=(1, 1, 1), output=(2, 11, 2), history=(1, 10, 1),
                      p_to_d_ranges=((0, 2), (2, 3)))
        # 历史到达 3/15/18，计算结束 4/16/19。
        # 首组必须等到16，不能用首层开始3 + 两层计算2 = 5替代。
        self.assertEqual(result.estimated_reprefill_finish, 19)
        self.assertEqual(result.estimated_prefill_finish, 35)
        self.assertEqual([g.byte_size for g in result.p_to_d], [13, 2])

    def test_explicit_manual_incoming_override_is_fixed_and_used_for_arrivals(self):
        result = plan(compute=(1, 1, 1), output=(2, 11, 2), history=(1, 10, 1),
                      p_to_d_ranges=((0, 2), (2, 3)), d_to_p_ranges=((0, 2), (2, 3)))
        # 手工入站首组13秒到达，末组16秒到达；原有手工配置仍可用。
        self.assertEqual(ranges(result.d_to_p), [(0, 2), (2, 3)])
        self.assertEqual(result.estimated_reprefill_finish, 17)
        self.assertEqual(result.estimated_prefill_finish, 34)

    def test_zero_history_uses_independent_code_and_no_incoming_startup_cost(self):
        with patch("pd_serving.impl.prefill_pipeline.plan_prefill_pipeline",
                   side_effect=AssertionError("re-prefill 不应调用 Prefill 方法")):
            result = plan(history=[0] * 4, output=[1] * 4)
        self.assertEqual(result.d_to_p, ())
        self.assertEqual(ranges(result.p_to_d), [(0, 4)])
        self.assertEqual(result.estimated_reprefill_finish, 4)
        self.assertEqual(result.estimated_prefill_finish, 10)

    def test_capacity_limits_both_directions_and_manual_groups(self):
        result = plan(compute=(100, 1, 1, 1), max_group_bytes=4)
        self.assertEqual(ranges(result.p_to_d), [(0, 2), (2, 4)])
        for options in (
            {"history": [5] * 4}, {"output": [5] * 4},
            {"p_to_d_ranges": [(0, 4)]}, {"d_to_p_ranges": [(0, 4)], "history": [2] * 4},
        ):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "max_group_bytes"):
                plan(max_group_bytes=4, **options)

    def test_invalid_inputs_fail(self):
        for options in (
            {"compute": []}, {"history": [1]}, {"output": [1]},
            {"compute": [float("nan")]*4}, {"compute": [-1]*4},
            {"compute": [1e308]*4}, {"history": [-1]*4}, {"output": [True]*4},
            {"history": [0.5]*4}, {"bandwidth_bytes_per_second": 0},
            {"bandwidth_bytes_per_second": float("inf")}, {"launch_seconds": -1},
            {"launch_seconds": float("nan")}, {"max_group_bytes": False},
            {"p_to_d_ranges": []}, {"d_to_p_ranges": [(0, 1), (2, 4)]},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan(**options)

    def test_random_plans_preserve_dependencies_and_reach_merge_fixed_point(self):
        rng = random.Random(1101)
        for _ in range(100):
            n = rng.randint(1, 18)
            compute = [rng.randint(1, 8) for _ in range(n)]
            history = [rng.randint(1, 6) for _ in range(n)]
            output = [h + rng.randint(1, 8) for h in history]
            alpha, bandwidth, capacity = rng.randint(0, 7), rng.randint(1, 4), 20
            result = plan(compute, output, history, launch_seconds=alpha,
                          bandwidth_bytes_per_second=bandwidth, max_group_bytes=capacity)
            self.assertEqual(ranges(result.d_to_p), [(i, i+1) for i in range(n)])
            validate_ranges(ranges(result.p_to_d), n)
            arrival, done, starts, ends = 0, 0, [], []
            for cost, size in zip(compute, history):
                arrival += alpha + size / bandwidth
                starts.append(max(done, arrival))
                done = starts[-1] + cost
                ends.append(done)
            sends, wire = [], 0
            for g in result.p_to_d:
                self.assertEqual(g.byte_size, sum(output[g.start:g.end]))
                self.assertLessEqual(g.byte_size, capacity)
                sends.append(max(wire, ends[g.end-1]))
                wire = sends[-1] + alpha + g.byte_size / bandwidth
            self.assertAlmostEqual(result.estimated_reprefill_finish, done)
            self.assertAlmostEqual(result.estimated_prefill_finish, wire)
            for k in range(len(sends)-2):
                if result.p_to_d[k].byte_size + result.p_to_d[k+1].byte_size <= capacity:
                    self.assertGreaterEqual(starts[result.p_to_d[k+2].start] - sends[k], alpha)


