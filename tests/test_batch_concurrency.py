"""验证分卡配额真正控制并发执行，而非只打印分卡结果。"""

import asyncio
import unittest
from collections import Counter
from pathlib import Path
import sys

# 编辑器直接运行本文件时，搜索路径只有 tests；按文件位置补齐源码和
# 项目根目录，分别用于导入 pd_serving 和 tests.fake_impl，不依赖工作目录。
if __name__ == "__main__" and not __package__:
    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    sys.path.insert(0, str(project_root / "src"))

from pd_serving import CostModel, RequestKind
from pd_serving.input import RequestInput
from pd_serving.interfaces import PrefillOutput
from pd_serving.runtime import PDServingEngine, run_dataset
from tests.fake_impl import FakeConnector, FakeDEndpoint, FakePWorker, make_bundle


def engine(window=1000):
    # 线性耗时方便构造已知负载比例；每个 token 为一单位时间。
    return PDServingEngine(CostModel(2, 4, 0, 1, 0, 0), FakePWorker(),
                           FakeDEndpoint(), FakeConnector(), window)


def record(name, kind, tokens):
    return RequestInput(name, name, kind=kind, new_tokens=tokens)


class BatchConcurrencyTests(unittest.IsolatedAsyncioTestCase):
    async def test_eight_cards_run_six_prefill_and_two_reprefill_at_once(self):
        ready, release = asyncio.Event(), asyncio.Event()
        active, peak = Counter(), Counter()
        starts = []
        bindings = []

        class Worker:
            def __init__(self, kind, gpu_ids):
                self.kind, self.gpu_ids = kind, gpu_ids

            async def execute_prefill(self, request, history_kv):
                if request.kind != self.kind:
                    raise AssertionError("请求被派发到另一类队列的卡")
                starts.append(request.request_id)
                active[self.kind] += 1
                peak[self.kind] = max(peak[self.kind], active[self.kind])
                if sum(active.values()) == 8:
                    ready.set()
                try:
                    await release.wait()
                    return PrefillOutput(request.request_id, make_bundle(request.request_id, 'kv'))
                finally:
                    active[self.kind] -= 1

        def factory(kind, gpu_ids):
            bindings.append(gpu_ids)
            return Worker(kind, gpu_ids)

        records = [record(f'p{i}', RequestKind.PREFILL, 3) for i in range(6)]
        records += [record(f'r{i}', RequestKind.REPREFILL, 1) for i in range(6)]
        task = asyncio.create_task(run_dataset(engine(), records, 999, p_gpu_count=8, worker_factory=factory))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            self.assertEqual(active, {RequestKind.PREFILL: 6, RequestKind.REPREFILL: 2})
        finally:
            release.set()
            result = await asyncio.wait_for(task, 2)
        self.assertEqual(result.plan.allocation.prefill_gpus, 6)
        self.assertEqual(result.plan.allocation.reprefill_gpus, 2)
        self.assertEqual(sorted(g for group in bindings for g in group), list(range(8)))
        self.assertEqual(len(starts), len(set(starts)))
        self.assertEqual(len(result.completed), 12)
        self.assertEqual(peak, {RequestKind.PREFILL: 6, RequestKind.REPREFILL: 2})

    async def test_sjf_and_aging_use_elapsed_time_and_batch_arrival(self):
        elapsed = [0.0]

        class Worker(FakePWorker):
            async def execute_prefill(self, request, history_kv):
                elapsed[0] = 10.0
                return await super().execute_prefill(request, history_kv)

        batch = [record('long', RequestKind.PREFILL, 100),
                 record('short', RequestKind.PREFILL, 1),
                 record('medium', RequestKind.PREFILL, 2)]
        # 数据源原有时间戳不影响整批同时到达的实验。
        batch[0] = RequestInput('long', 'long', arrival_time=999999, new_tokens=100)
        result = await run_dataset(engine(5), batch, 9, p_gpu_count=1,
                                   worker_factory=lambda k, ids: Worker(), clock=lambda: elapsed[0])
        self.assertEqual([o.request_id for o in result.completed], ['short', 'long', 'medium'])
        self.assertTrue(all(r.arrival_time == 0 for r in result.plan.prefill))

    async def test_tp_groups_remain_disjoint(self):
        result = await run_dataset(
            engine(), [record('p', RequestKind.PREFILL, 3), record('r', RequestKind.REPREFILL, 1)],
            1, p_gpu_count=8, gpus_per_worker=2, worker_factory=lambda k, ids: FakePWorker(),
        )
        self.assertEqual([b.gpu_ids for b in result.bindings], [(0, 1), (2, 3), (4, 5), (6, 7)])
        self.assertEqual([b.kind for b in result.bindings].count(RequestKind.PREFILL), 3)

    async def test_insufficient_resources_and_duplicates_do_not_enqueue(self):
        for records, cards in [
            ([record('p', RequestKind.PREFILL, 1), record('r', RequestKind.REPREFILL, 1)], 1),
            ([record('p', RequestKind.PREFILL, 1), record('p', RequestKind.PREFILL, 1)], 2),
        ]:
            runtime = engine()
            with self.assertRaises(ValueError):
                await run_dataset(runtime, records, 1, p_gpu_count=cards)
            self.assertEqual(len(runtime.prefill_queue) + len(runtime.reprefill_queue), 0)

    async def test_one_active_queue_gets_all_cards_and_shared_worker_is_rejected(self):
        result = await run_dataset(engine(), [record('r', RequestKind.REPREFILL, 1)], 1,
                                   p_gpu_count=4, worker_factory=lambda k, ids: FakePWorker())
        self.assertEqual(result.plan.allocation.reprefill_gpus, 4)
        shared = FakePWorker()
        with self.assertRaises(ValueError):
            await run_dataset(engine(), [record('p', RequestKind.PREFILL, 1)], 1,
                              worker_factory=lambda k, ids: shared)

    async def test_failure_cancels_other_queue(self):
        entered, cancelled = asyncio.Event(), asyncio.Event()

        class Worker:
            async def execute_prefill(self, request, history_kv):
                if request.kind == RequestKind.PREFILL:
                    await entered.wait()
                    raise RuntimeError('P failed')
                entered.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        with self.assertRaises(ExceptionGroup):
            await asyncio.wait_for(run_dataset(
                engine(), [record('p', RequestKind.PREFILL, 1), record('r', RequestKind.REPREFILL, 1)],
                1, worker_factory=lambda k, ids: Worker(),
            ), 2)
        self.assertTrue(cancelled.is_set())


if __name__ == "__main__":
    unittest.main(verbosity=2)
