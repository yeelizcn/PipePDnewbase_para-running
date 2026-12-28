"""CPU-only smoke regressions; no claim of hardware overlap."""
import asyncio
import time
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import AsyncMock, Mock, patch

from pd_serving.impl import long_agent_npu as npu
from pd_serving.runtime.long_agent_p import Forward, prefill_layers


def request(name, replica, lane):
    segment = Obj(start=0, end=2, byte_size=8)
    plan = Obj(layer_compute_seconds=(1, 1), d_to_p=(segment,), p_to_d=(segment,))
    member = Obj(request=Obj(request_id=name, history_tokens=16, layer_plan=plan),
                 execution=Obj(d_replica=0, previous_version=0, turn=Obj(token_ids=tuple(range(17)))))
    return Forward('f-' + name, replica, lane, (member,))


class SmokeHistoryTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Windows/Python 3.12 can tick monotonic_ns every 15.6 ms. Use the
        # same real high-resolution clock for both sides of this CPU fixture.
        if time.get_clock_info('monotonic').resolution > 1e-6:
            for module in ('long_agent_npu', 'long_agent_history_probe'):
                self.enterContext(patch(f'pd_serving.impl.{module}.monotonic_ns', time.perf_counter_ns))
        self.events = []
        self.source = request('source', 0, 0)
        self.peer = request('peer', 0, 1)
        self.other = request('other', 1, 1)
        self.ops = self.device(True)

    def device(self, smoke):
        model = Mock(index=0, device=0)
        model.torch.npu.Stream.side_effect = [Obj(npu_stream=i) for i in range(100, 132)]
        with (patch.object(npu.Geometry, 'load', return_value=Obj(layers=2)),
              patch.object(npu, 'QwenKernels', return_value=model),
              patch.object(npu, 'PagedD')):
            device = npu.AscendDeviceOps('fixture', devices=range(8), trace=self.events.append,
                                         inject_delay=smoke)
        tensor = Mock()
        tensor.numel.return_value = 1
        tensor.element_size.return_value = 2
        tensor.split.return_value = (tensor,)
        kv = npu.KV(tensor, tensor)
        model.project.return_value = (tensor, kv)
        device.copy_group = AsyncMock(return_value=(kv, kv))
        for name in ('source', 'peer', 'other'):
            device.tickets[name] = npu.Ticket(0, Obj(version=0))
        return device

    async def test_first_unpaired_import_never_consumes_the_smoke_window(self):
        member, = self.source.members
        values = await self.ops.import_history(self.source, member, member.request.layer_plan.d_to_p[0])
        self.assertEqual(len(values), 2)
        self.assertEqual([r['event'] for r in self.events], ['group_ready_on_destination'])
        self.assertEqual(self.ops.tickets['source'].d_to_p, 8)

    async def test_real_prefill_contract_requires_synchronization_before_delivery(self):
        ops = self.ops
        probe = ops.history_probe
        let_peer_read, at_fence, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        original = ops.import_history
        model = ops.p[0]
        model.greedy.return_value.cpu.return_value.tolist.return_value = [1]
        model.torch.npu.Event.return_value.elapsed_time.return_value = 1.0
        sync = model.torch.npu.Event.return_value.synchronize

        async def load(forward, member, segment):
            if forward is self.peer:
                await let_peer_read.wait()
            return await original(forward, member, segment)

        async def blocking(device, stream, fn, *args):
            if fn is sync and stream.npu_stream == 101:
                at_fence.set()
                await release.wait()
            return fn(*args)

        ops.import_history = load
        ops.blocking = blocking
        ops.send_delta = AsyncMock()
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            tasks.create_task(prefill_layers(self.peer, ops))
            await asyncio.sleep(0)  # peer initialized, waiting on its own KV
            source = tasks.create_task(prefill_layers(self.source, ops))
            while probe.pending is None:
                await asyncio.sleep(0)
            model.project.assert_not_called()
            let_peer_read.set()
            await at_fence.wait()
            self.assertFalse(source.done())
            self.assertFalse(probe.completed)
            release.set()
        probe.require_complete()
        self.assertEqual(probe.live, {})
        start, end = [r for r in self.events if r['event'].startswith('history_delay_')]
        self.assertEqual((start['forward_id'], start['stream']), ('f-source', 100))
        self.assertEqual((end['peer_id'], end['peer_stream']), ('f-peer', 101))
        proof, = [r for r in self.events if r['event'] == 'p_layer_write_ready'
                  and r['forward_id'] == end['peer_id'] and r['layer'] == end['peer_layer']]
        self.assertEqual(proof['P'], start['P'])
        self.assertLess(start['at_ns'], proof['issued_ns'])
        self.assertLess(proof['at_ns'], end['at_ns'])
        self.assertEqual(proof['at_ns'], end['peer_ready_ns'])
        forwards = {r['forward_id']: r for r in self.events if r['event'] == 'p_forward'}
        self.assertEqual(set(forwards), {'f-source', 'f-peer'})
        self.assertTrue(all(len(r['members']) == 1 for r in forwards.values()))
        self.assertLess(forwards['f-source']['started_ns'], start['at_ns'])
        self.assertLess(end['at_ns'], forwards['f-source']['finished_ns'])
        self.assertEqual(ops.send_delta.await_count, 2)

    async def test_no_peer_same_stream_other_replica_and_retired_do_not_arm(self):
        probe = self.ops.history_probe
        probe.begin(self.source, 100)
        probe.begin(self.other, 101)
        probe.begin(request('alias', 0, 2), 100)
        probe.begin(self.peer, 101)
        probe.issuing(self.peer, 1)
        await probe.delay_delivery(self.source, 0)
        self.assertFalse(probe.attempted)
        self.assertEqual(self.events, [])
        with self.assertRaisesRegex(RuntimeError, 'missing independent peer'):
            probe.require_complete()
        self.assertIsNone(self.device(False).history_probe)

    async def test_wrong_stream_replica_late_joiner_and_stale_write_cannot_release(self):
        probe = self.ops.history_probe
        probe.begin(self.source, 100)
        await probe.delay_delivery(self.source, 0)
        probe.begin(self.peer, 101)
        old = probe.issuing(self.peer, 0)
        task = asyncio.create_task(probe.delay_delivery(self.source, 1))
        await asyncio.sleep(0)
        late = request('late', 0, 2)
        probe.begin(late, 102)
        issued = probe.issuing(self.peer, 1)
        probe.fenced(self.peer, 101, 0, old)
        probe.fenced(self.other, 101, 0, issued)
        probe.fenced(self.peer, 100, 1, issued)
        probe.fenced(late, 102, 0, issued)
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        probe.fenced(self.peer, 101, 1, issued)
        await asyncio.wait_for(task, 1)
        probe.require_complete()
        self.assertEqual(self.events[-1]['peer_layer'], 1)
        await probe.delay_delivery(late, 0)
        self.assertEqual(sum(r['event'] == 'history_delay_start' for r in self.events), 1)

    async def test_timeout_fails_closed(self):
        probe = self.ops.history_probe
        probe.timeout_s = 0
        probe.begin(self.source, 100)
        probe.begin(self.peer, 101)
        with self.assertRaisesRegex(RuntimeError, 'no fresh independent layer fence'):
            await probe.delay_delivery(self.source, 0)
        self.assertIsNone(probe.pending)
        self.assertEqual(self.events[-1]['event'], 'history_delay_timeout')
        with self.assertRaises(RuntimeError):
            probe.require_complete()

    async def test_cancel_cannot_publish_success_or_accept_a_late_fence(self):
        probe = self.ops.history_probe
        probe.begin(self.source, 100)
        probe.begin(self.peer, 101)
        task = asyncio.create_task(probe.delay_delivery(self.source, 0))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        probe.fenced(self.peer, 101, 0, probe.issuing(self.peer, 0))
        self.assertIsNone(probe.pending)
        self.assertFalse(probe.completed)
        self.assertNotIn('history_delay_end', [r['event'] for r in self.events])
