"""手册合并判据、原始层区间和 SJF→分组→vLLM 控制面兼容性。"""

import json
from pathlib import Path
import random
import unittest
from unittest.mock import AsyncMock, patch

from pd_serving.impl.prefill_pipeline import plan_prefill_pipeline
from pd_serving.impl.vllm_p_worker import VLLMPClusterWorker, VLLMPWorkerConfig
from pd_serving.input import RequestInput
from pd_serving.runtime import PDServingEngine, run_dataset
from pd_serving.runtime.layer_planner import LayerGroup, TaskLayerPlan, validate_ranges
from pd_serving.runtime.pd_config import PDConfig
from pd_serving.scheduler import CostModel, Request, RequestKind
from tests.fake_impl import FakeConnector, FakeDEndpoint, FakePWorker


ROOT = Path(__file__).resolve().parents[1]


def plan(compute=(1, 1, 1, 1), sizes=None, **kwargs):
    options = dict(bandwidth_bytes_per_second=1, launch_seconds=2)
    options.update(kwargs)
    return plan_prefill_pipeline(
        "p", compute_seconds=compute,
        output_bytes=[1] * len(compute) if sizes is None else sizes, **options)


def ranges(result):
    return [(g.start, g.end) for g in result.p_to_d]


def configured():
    config = PDConfig(ROOT / "configs/pd.yaml", ROOT / "configs/model.yaml")
    # 一 token 对应一秒计算、2048 bytes KV，便于手算期望值。
    config.data["grouping"].update(bandwidth_bytes_per_second=2048, launch_seconds=2)
    costs = CostModel(3584, 18944, 0, 1, 0, 0, num_layers=28)
    return config, costs


class PrefillPipelineTests(unittest.TestCase):
    def test_first_layer_merges_and_scan_restarts_with_new_group_count(self):
        result = plan()
        # 常规扫描 4→3→2 组，尾部合并再节省 1 秒。
        separate = plan(p_to_d_ranges=((0, 3), (3, 4)))
        self.assertEqual(ranges(separate), [(0, 3), (3, 4)])
        self.assertEqual(separate.estimated_prefill_finish, 11)
        self.assertEqual(ranges(result), [(0, 4)])
        self.assertEqual(result.p_to_d[0].byte_size, 4)
        self.assertEqual(result.p_to_d[0].transfer_seconds, 6)
        self.assertEqual(result.estimated_prefill_finish, 10)
        self.assertEqual(result.estimated_reprefill_finish, 4)
        self.assertEqual(result.d_to_p, ())

    def test_regular_equality_keeps_first_group_but_busy_wire_favors_tail_merge(self):
        result = plan(compute=(1, 1, 1), launch_seconds=1)
        # tau_c(3)-tau_m(1)=2-1=alpha，严格小于才允许合并。
        self.assertEqual(ranges(result), [(0, 1), (1, 3)])
        self.assertEqual(result.estimated_prefill_finish, 6)

    def test_tail_requires_strict_gain_and_capacity(self):
        self.assertEqual(ranges(plan((1,))), [(0, 1)])
        self.assertEqual(ranges(plan((1, 1), max_group_bytes=2)), [(0, 2)])
        for last_cost, capacity in ((1, 1), (2, 2), (5, 2)):
            with self.subTest(last_cost=last_cost, capacity=capacity):
                result = plan((1, last_cost), max_group_bytes=capacity)
                self.assertEqual(ranges(result), [(0, 1), (1, 2)])

    def test_faster_transfer_hidden_by_compute_is_not_a_gain(self):
        result = plan((1, 20), kv_ready_seconds=0.25)
        self.assertEqual(result.estimated_prefill_finish, 21)
        self.assertEqual(ranges(result), [(0, 1), (1, 2)])

    def test_capacity_skips_blocked_pair_but_continues_scan(self):
        result = plan(sizes=[3, 1, 1, 1], max_group_bytes=3)
        self.assertEqual(ranges(result), [(0, 1), (1, 4)])
        self.assertTrue(all(g.byte_size <= 3 for g in result.p_to_d))
        with self.assertRaisesRegex(ValueError, "单层"):
            plan(sizes=[4, 1, 1, 1], max_group_bytes=3)

    def test_kappa_changes_merge_decision_and_merged_group_readiness(self):
        # kappa=0.25 时 2-0.25 >= 1.5；按整层结束则 2-1 < 1.5。
        early = plan(compute=(1, 1, 1), launch_seconds=1.5, kv_ready_seconds=0.25)
        late = plan(compute=(1, 1, 1), launch_seconds=1.5)
        self.assertEqual(ranges(early), [(0, 1), (1, 3)])
        self.assertEqual(ranges(late), [(0, 3)])
        merged = plan(kv_ready_seconds=0.25)
        self.assertEqual(ranges(merged), [(0, 4)])
        # [0,4) 的 ready=3+0.25，传输6秒。
        self.assertEqual(merged.estimated_prefill_finish, 9.25)
        self.assertEqual(merged.kv_ready_seconds, 0.25)

    def test_manual_groups_and_nonuniform_layers_keep_original_coordinates(self):
        result = plan(compute=(1, 3, 2), sizes=(3, 4, 5),
                      bandwidth_bytes_per_second=2, launch_seconds=0.5,
                      kv_ready_seconds=0.25, p_to_d_ranges=((0, 2), (2, 3)))
        self.assertEqual(ranges(result), [(0, 2), (2, 3)])
        self.assertEqual([g.transfer_seconds for g in result.p_to_d], [4, 3])
        self.assertEqual(result.estimated_prefill_finish, 8.25)
        self.assertEqual(result.estimated_reprefill_finish, 6)
        # 接口完成时间仍等待完整 P 计算，不因 KV 提前可发而提前返回。
        self.assertEqual(plan(compute=(100,), sizes=(0,), launch_seconds=0,
                              kv_ready_seconds=1).estimated_prefill_finish, 100)

    def test_invalid_inputs_fail_before_returning_a_plan(self):
        for options in (
            {"compute": ()}, {"compute": (float("nan"),)},
            {"compute": (-1,)}, {"compute": (float("inf"),)},
            {"compute": (1e308, 1e308)}, {"sizes": [1]},
            {"sizes": [1, -1, 1, 1]}, {"sizes": [1, 1.5, 1, 1]},
            {"bandwidth_bytes_per_second": 0}, {"bandwidth_bytes_per_second": float("inf")},
            {"launch_seconds": -1}, {"launch_seconds": float("nan")},
            {"max_group_bytes": 0}, {"max_group_bytes": True},
            {"kv_ready_seconds": 0}, {"kv_ready_seconds": 2},
            {"kv_ready_seconds": float("nan")},
            {"p_to_d_ranges": []}, {"p_to_d_ranges": [(0, 1), (2, 4)]},
            {"p_to_d_ranges": [(0, 3), (3, 4)], "max_group_bytes": 2},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                plan(**options)

    def test_random_plans_preserve_coverage_and_have_no_remaining_legal_merge(self):
        rng = random.Random(20261101)
        for _ in range(100):
            n = rng.randint(1, 20)
            compute = [rng.randint(1, 6) for _ in range(n)]
            sizes = [rng.randint(1, 8) for _ in range(n)]
            capacity = rng.randint(8, 30)
            latency, bandwidth = rng.randint(0, 8), rng.randint(1, 5)
            kappa = rng.choice((None, 0.5))
            result = plan(compute, sizes, max_group_bytes=capacity,
                          launch_seconds=latency, bandwidth_bytes_per_second=bandwidth,
                          kv_ready_seconds=kappa)
            validate_ranges(ranges(result), n)
            self.assertEqual(sum(g.byte_size for g in result.p_to_d), sum(sizes))
            starts, sends, wire = [], [], 0
            for g in result.p_to_d:
                self.assertEqual(g.byte_size, sum(sizes[g.start:g.end]))
                self.assertLessEqual(g.byte_size, capacity)
                starts.append(sum(compute[:g.start]))
                ready = sum(compute[:g.end]) if kappa is None else sum(compute[:g.end-1]) + kappa
                sends.append(max(wire, ready))
                wire = sends[-1] + latency + g.byte_size / bandwidth
            self.assertAlmostEqual(result.estimated_prefill_finish, max(sum(compute), wire))
            for k in range(len(starts) - 2):
                if result.p_to_d[k].byte_size + result.p_to_d[k+1].byte_size <= capacity:
                    self.assertGreaterEqual(starts[k+2] - sends[k], latency)


