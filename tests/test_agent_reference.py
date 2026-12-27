"""CPU tests for offline agent traces and per-call decode limits."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock

from main import build_engine
from pd_serving.impl.vllm_history_provider import VLLMGPUHistoryProvider
from pd_serving.input.agent_reference import check_config, load_reference
from pd_serving.runtime.pd_config import PDConfig
from pd_serving.runtime.real_runner import prepare_requests


class ReferenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "trace.jsonl"
        self.first = dict(request_id="a", session_id="s", turn_index=0, history_tokens=0,
                          kind="prefill", token_ids=list(range(17)), new_tokens=17,
                          max_output_tokens=4)
        self.second = dict(request_id="b", session_id="s", turn_index=1, history_tokens=16,
                           kind="reprefill", token_ids=list(range(26)), new_tokens=10,
                           max_output_tokens=8, tool_wait_seconds=0.5)
        for row in (self.first, self.second):
            row.update(mode="offline_reference_replay", instance_id="i",
                       traj_id="t", source_revision="v", shard="s", row=0,
                       reference_output_ids=[2] * row["max_output_tokens"],
                       previous_request_id="a" if row["turn_index"] else None)
        self.cfg = PDConfig("configs/v4.yaml", "configs/model.yaml")
        self.cost = build_engine(Path(".")).cost_model

    def load(self, *rows, **kwargs):
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf8")
        return load_reference(self.path, **kwargs)

    def test_context_and_default(self):
        row = dict(self.first, token_ids=[1] * 8191, new_tokens=8191, max_output_tokens=1, reference_output_ids=[2])
        records = self.load(row)
        _, plans = prepare_requests(records, self.cfg, self.cost, plan_layers=True)
        self.assertEqual(plans["a"].max_output_tokens, 1)
        with self.assertRaises(ValueError):
            self.load(dict(row, max_output_tokens=2, reference_output_ids=[2, 3]))
        with self.assertRaises(ValueError):
            prepare_requests([replace(records[0], max_output_tokens=None)], self.cfg, self.cost)
        with self.assertRaises(ValueError):
            self.cfg.plan_request(replace(plans["a"], max_output_tokens=2), self.cost)

    def test_malformed(self):
        for change in (dict(request_id=1), dict(session_id=""), dict(turn_index=False),
                       dict(max_output_tokens=True), dict(max_output_tokens=0),
                       dict(max_output_tokens=None), dict(new_tokens=18), dict(history_tokens=-1),
                       dict(arrival_time=float("nan")), dict(kind="reprefill"),
                       dict(token_ids=[False] * 17), dict(token_ids=[-1] * 17)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(dict(self.first, **change))

    def test_history(self):
        for change in (dict(request_id="a"), dict(turn_index=0), dict(turn_index=2),
                       dict(session_id="other"), dict(token_ids=[9] * 26),
                       dict(previous_request_id="z"), dict(source_revision="other"),
                       dict(history_tokens=0, new_tokens=26), dict(reference_output_ids=[151665]*8),
                       dict(history_tokens=17, new_tokens=9), dict(tool_wait_seconds=-1)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.load(self.first, dict(self.second, **change), start=1)
        with self.assertRaises(ValueError):
            self.load(self.second)

    def test_arrivals_and_window(self):
        a, b = self.load(self.first, self.second)
        self.assertEqual((a.arrival_time, b.arrival_time), (0, 0.5))
        self.assertEqual(self.load(self.first, dict(self.second, arrival_time=2))[1].arrival_time, 2)
        window = self.load(self.first, self.second, start=1, count=1)
        self.assertEqual(window, [replace(b, arrival_time=0)])
        with self.assertRaises(ValueError):
            self.load(self.first, count=2)

    def test_prefix_can_shrink_or_include_reference_output(self):
        first = dict(self.first, token_ids=list(range(80)), new_tokens=80)
        second = dict(self.second, token_ids=list(range(17)) + [99] * 9)
        self.assertEqual(self.load(first, second)[1].history_tokens, 16)
        first = dict(self.first, token_ids=list(range(30)), new_tokens=30)
        second = dict(self.second, token_ids=list(range(30)) + [2, 2, 9],
                      history_tokens=32, new_tokens=1)
        self.assertEqual(self.load(first, second)[1].history_tokens, 32)
        with self.assertRaises(ValueError):
            self.load(dict(first, reference_output_ids=[0] * 4), second)

    def test_wrong_successor_or_truncated_window(self):
        with self.assertRaises(ValueError):
            self.load(dict(self.first, next_request_id="c"), self.second)
        with self.assertRaises(ValueError):
            self.load(dict(self.first, next_request_id="b"))
        with self.assertRaises(ValueError):
            self.load(self.first, start=1)

    def test_sessions_are_independent(self):
        other = dict(self.first, session_id="other", request_id="z")
        rows = self.load(self.first, other, self.second)
        self.assertEqual([r.history_tokens for r in rows], [0, 0, 16])
        from pd_serving.input.dataset import load_dataset
        with self.assertRaisesRegex(ValueError, "agent-reference"):
            load_dataset(self.path)

    def test_read_only_required(self):
        check_config(self.cfg, executing=False)
        with self.assertRaises(ValueError):
            check_config(self.cfg, executing=True)
        self.cfg.data["read_only_history"] = True
        check_config(self.cfg, executing=True)

    async def test_window_capacity_counts_each_version_before_warmup(self):
        from pd_serving.impl.vllm_d_endpoint import VLLMDClusterEndpoint

        third = dict(self.second, request_id="c", previous_request_id="b", turn_index=2,
                     token_ids=list(range(27)), new_tokens=11)
        rows = self.load(self.first, self.second, third, start=1)
        _, plans = prepare_requests(rows, self.cfg, self.cost)
        self.cfg.data.update(read_only_history=True, prepare_reference_history=True)
        self.cfg.store = lambda: None
        cluster = VLLMDClusterEndpoint(self.cfg)
        cluster.client.generate = AsyncMock()
        cluster.client.history = AsyncMock(return_value=dict(max_blocks=1, used_blocks=0, block_size=16))
        with self.assertRaises(ValueError):
            async with cluster.reference_window(plans.values()):
                self.fail("two previous versions cannot share a single history page")
        cluster.client.generate.assert_not_awaited()
        cluster.client.history.assert_awaited_once_with("capacity", {})

    async def test_existing_history_must_match(self):
        records = self.load(self.first, self.second)
        _, plans = prepare_requests(records, self.cfg, self.cost)
        provider = VLLMGPUHistoryProvider(self.cfg)
        good = dict(turn_index=0, computed_tokens=16, token_ids=list(range(16)))
        provider.client.history = AsyncMock(return_value=[good])
        await provider.check_existing(plans["b"])
        provider.client.history.assert_awaited_once_with("describe", {"session_id": "s"})
        for versions in ([], [dict(good, turn_index=1)], [dict(good, computed_tokens=15)],
                         [dict(good, token_ids=[0] * 16)]):
            provider.client.history.return_value = versions
            with self.assertRaises(ValueError):
                await provider.check_existing(plans["b"])
