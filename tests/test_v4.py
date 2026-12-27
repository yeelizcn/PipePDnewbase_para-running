import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from pathlib import Path
from main import build_engine
from pd_serving.runtime.limits import MODE
from pd_serving.runtime.pd_config import PDConfig
from pd_serving.runtime.prediction import predict, features, batch_gamma
from pd_serving.runtime.dispatch_v4 import take
from pd_serving.runtime.dataset_runner import run_dataset
from pd_serving.runtime.serve import command
from pd_serving.impl.vllm_d_endpoint import VLLMDClusterEndpoint
from pd_serving.impl.vllm_p_worker import VLLMPClusterWorker, VLLMPWorkerConfig
from pd_serving.impl.forward_pool import layout
from pd_serving.input import RequestInput
from pd_serving.scheduler import Request, RequestKind, QueueScheduler


class TestV4(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cfg = PDConfig("configs/v4.yaml", "configs/model.yaml")
        self.engine = build_engine(Path("."))
        self.cost = self.engine.cost_model

    def req(self, rid, l, h):
        r = Request(
            rid,
            RequestKind.REPREFILL if h else RequestKind.PREFILL,
            l,
            h,
            session_id=rid,
            turn_index=int(h > 0),
            token_ids=tuple(range(l + h)),
        )
        return self.cfg.plan_request(r, self.cost)

    def test_equation(self):
        batch = [self.req("a", 64, 128), self.req("b", 64, 512)]
        x = features(batch)
        self.assertEqual(x, (2, 128, 640, 45120))
        d = self.cost.d_model
        expected = (
            1
            + 6
            + 2 * (8 * 128 * d * d + 6 * 128 * d * self.cost.d_ff)
            + 3 * 128
            + max(16 * d * 45120, 5 * 640)
        )
        self.assertEqual(batch_gamma(self.cost, x, 6, [1, 2, 3, 4, 5]), expected)
        results, meta = predict(batch, self.cfg, self.cost, 2, ["a", "b"])
        self.assertEqual(
            results[0].layer_plan.estimated_reprefill_finish,
            results[1].layer_plan.estimated_reprefill_finish,
        )
        self.assertIsNone(results[0].layer_plan.kv_ready_seconds)
        self.assertEqual(meta["calibration_status"], "diagnostic_only")
        for req in batch + [self.req("p", 64, 0)]:
            self.assertEqual(predict([req], self.cfg, self.cost, 1, ["route"])[0], [req])
        self.assertEqual(features([self.req("p", 64, 0), self.req("q", 64, 0)]), (2, 128, 0, 4160))

    def test_correction(self):
        req = self.req("a", 64, 128)
        pred = self.cfg.data["prediction"]
        pred.update(concurrency_correction_enabled=True, rho={"2": 1.25})
        p = predict([req], self.cfg, self.cost, 2, ["x"])[0][0].layer_plan
        self.assertAlmostEqual(p.compute_total_seconds, req.layer_plan.compute_total_seconds * 1.25)
        self.assertEqual(req.layer_plan.d_to_p, p.d_to_p)
        pred.update(
            batch_calibration_enabled=True,
            hardware="test",
            batch_bins=[
                dict(
                    fingerprint=self.cfg.fingerprint,
                    hardware="test",
                    domain=[[2, 2], [100, 200], [0, 512], [0, 99999]],
                    phi=[1e-6, 0, 0],
                    beta_b=0.001,
                )
            ],
        )
        batch, info = predict([req, self.req("b", 64, 128)], self.cfg, self.cost, 2, ["a", "b"])
        self.assertEqual(info["compute_model"], "batch_bin")
        self.assertEqual(batch[0].layer_plan.kv_ready_seconds, 1e-6)

    def test_paged_layout(self):
        rows = [
            dict(tokens=[1] * 7, load_tokens=4, blocks=[3, 1]),
            dict(tokens=[2] * 2, load_tokens=0, blocks=[7]),
        ]
        self.assertEqual(
            layout(rows, 4),
            ([3, 2], [7, 2], [0, 3, 5], [[3, 1], [7, 0]], [4, 5, 6, 0, 1], [4, 5, 6, 28, 29]),
        )

    def test_nonwaiting_budget(self):
        q = QueueScheduler(30)
        for i, n in enumerate([4, 7, 21]):
            q.submit(self.req(str(i), n, 0), n)
        self.assertEqual([r.new_tokens for r in take(q, 0, 4, 10)], [4])
        self.assertEqual([r.new_tokens for r in take(q, 0, 4, 10)], [7])
        self.assertEqual([r.new_tokens for r in take(q, 0, 4, 10)], [21])
        for role in ["p", "d"]:
            _, cmd = command(self.cfg, role, 0)
            self.assertIn("--no-enable-chunked-prefill", cmd)
            self.assertEqual(cmd[cmd.index("--max-num-seqs") + 1], "4")

    async def test_live_dispatch_and_cleanup(self):
        cfg = self.cfg
        cfg.data["timeline_path"] = None
        deleted = []
        cfg.store = lambda: SimpleNamespace(delete=deleted.append)
        d = self.engine.d_cluster = VLLMDClusterEndpoint(cfg)
        d.client.generate = AsyncMock(return_value="answer")
        d.history_provider.export_prepared = AsyncMock()
        self.engine.connector = SimpleNamespace(transfer=AsyncMock(), fail=AsyncMock())
        worker = VLLMPClusterWorker(VLLMPWorkerConfig("http://unused", (0,)), cfg)
        batches, jobs = [], {}

        async def rpc(op, body):
            if op == "p_submit":
                rows = body["rows"]
                ids = [r["save"]["namespace"] for r in rows]
                names = [r["measurement"]["request_id"] for r in rows]
                batches.append(names)
                for key in ids:
                    jobs[key] = names
                return ids
            if op == "p_status":
                return dict(
                    state="done",
                    compute_start_ns=1,
                    pipeline_finished_ns=1001,
                    actual_members=jobs[body["handle"]],
                )
            self.assertEqual(op, "p_release")
            jobs.pop(body["handle"])
            return dict(state="done")

        worker.client.history = rpc
        records = [
            RequestInput(
                name, "", h, new_tokens=l, session_id=name, turn_index=1,
                token_ids=tuple(range(h + l)), max_output_tokens=l // 2
            )
            for name, h, l in [("A", 128, 64), ("B", 512, 128), ("C", 1024, 32)]
        ]
        for _ in range(2):
            batches.clear()
            result = await asyncio.wait_for(
                run_dataset(
                    self.engine,
                    records,
                    1,
                    p_gpu_count=1,
                    worker_factory=lambda *_: worker,
                    request_planner=lambda req: cfg.plan_request(req, self.cost, defer_grouping=True),
                    dispatch_planner=lambda req: cfg.plan_request(req, self.cost),
                ),
                5,
            )
            self.assertEqual(sorted(map(len, batches)), [1, 1, 1] if MODE == "independent" else [3])
            self.assertEqual(len(result.completed), 3)
            self.assertEqual(
                {call.kwargs["retain_history"]["session_id"]: call.kwargs["max_tokens"]
                 for call in d.client.generate.await_args_list},
                {"A": 32, "B": 64, "C": 16},
            )
            self.assertFalse(jobs)
            for req in result.plan.reprefill:
                self.assertEqual(len(req.layer_plan.d_to_p), cfg.layers)
                self.assertEqual(
                    sum(g.byte_size for g in req.layer_plan.p_to_d), 2048 * req.new_tokens * cfg.layers
                )
                self.assertIn("E2E_ms", result.timings[req.request_id].events)
        self.assertEqual(len(set(deleted)), 12)
        for records_to_cancel in [records, records[:1]]:
            d.client.generate.reset_mock()
            cfg.cancel_requests.add("A")
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(
                    run_dataset(
                        self.engine,
                        records_to_cancel,
                        1,
                        p_gpu_count=1,
                        worker_factory=lambda *_: worker,
                        request_planner=lambda req: cfg.plan_request(
                            req, self.cost, defer_grouping=True
                        ),
                        dispatch_planner=lambda req: cfg.plan_request(req, self.cost),
                    ),
                    5,
                )
            self.assertEqual(d.client.generate.await_count, len(records_to_cancel) - 1)
            self.assertFalse(jobs)
            self.assertFalse(self.engine.batch_running)
        self.assertEqual(len(set(deleted)), 20)
