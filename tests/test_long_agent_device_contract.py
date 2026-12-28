"""CPU contracts for the Ascend adapter. No accelerator or performance claims."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock

from pd_serving.impl.long_agent_npu import AscendDeviceOps, KV, PagedD, Slot, Ticket
from pd_serving.input.long_agent import Turn
from pd_serving.runtime.long_agent import Round
from pd_serving.runtime.long_agent_d import Arrived, ContinuousDecode
from pd_serving.runtime.long_agent_geometry import Geometry
from pd_serving.runtime.long_agent_numerics import planning_options
from pd_serving.runtime.long_agent_p import VERSION_MODE
from pd_serving.runtime.long_agent_stage import validated_calibration


G = Geometry(2, 4, 2, 1, 1, 2, 128, 1e-6, 10000, max_tokens=64)


def request(length, *, budget=1):
    t = Turn("rid", "task", "sid", "sid", 0, None, "prefill", tuple(range(length)), 0, budget)
    return Round(t, 0, None, 0, True)


class TestDeviceContract(unittest.IsolatedAsyncioTestCase):
    def test_split_calibration_bound_to_exact_execution(self):
        options = planning_options(G, bandwidth=1e7, launch_seconds=0, layer_seconds_per_linear_token=1e-5)
        source = {"task_id": "fixture", "snapshot": "code", "mode": VERSION_MODE,
                  "transport": "pinned_host_two_leg", "options": options}
        worker = {"task_id": "fixture"}
        self.assertEqual(validated_calibration(source, worker, "code", G), options)
        for mutation in (dict(mode="other"), dict(snapshot="other"), dict(transport="other"),
                         dict(task_id="other"), dict(options=dict(options, head_dim=4)),
                         dict(options=dict(options, linear_coeff=float("nan"))),
                         dict(options=dict(options, projection_coeff=0.001))):
            with self.assertRaises(RuntimeError):
                validated_calibration({**source, **mutation}, worker, "code", G)

    def test_stale_or_over_capacity_reservations_do_not_claim_a_slot(self):
        d = object.__new__(PagedD)
        d.g, d.slots = G, {}
        for invalid in [request(64, budget=2), replace(request(16), previous_version=1)]:
            with self.assertRaises(RuntimeError):
                d.reserve(invalid)
            self.assertFalse(d.slots)
        slot = d.reserve(request(16))
        slot.version, slot.request_id = 0, None
        skipped = replace(request(16), turn=replace(request(16).turn, turn_index=2), previous_version=0)
        with self.assertRaises(RuntimeError):
            d.reserve(skipped)
        self.assertIsNone(slot.request_id)

    async def test_import_is_not_ready_before_the_destination_fence(self):
        ops = object.__new__(AscendDeviceOps)
        ops.g, ops.trace = G, Mock()
        slot = Slot(0, "sid", version=0, request_id="rid")
        ticket = Ticket(0, slot)
        ops.tickets, ops.decoders, ops.p = {"rid": ticket}, [Mock()], [Mock()]
        member = Obj(request=Obj(request_id="rid", history_tokens=16, new_tokens=3),
                     execution=Obj(d_replica=0, previous_version=0))
        f = Obj(replica=0, forward_id="f")
        segment = Obj(start=0, end=2, byte_size=16*G.kv_bytes_per_token)
        started, resume = asyncio.Event(), asyncio.Event()
        tensor = Mock()
        tensor.numel.return_value = 16*G.head_dim
        tensor.element_size.return_value = 2
        values = (KV(tensor, tensor),)*2

        async def copy(*args):
            started.set()
            await resume.wait()
            return values

        ops.copy_group = copy
        async with asyncio.timeout(2), asyncio.TaskGroup() as tasks:
            tasks.create_task(ops.import_history(f, member, segment))
            await started.wait()
            self.assertFalse(ticket.inbound)
            with self.assertRaisesRegex(RuntimeError, "repeated"):
                await ops.import_history(f, member, segment)
            with self.assertRaisesRegex(RuntimeError, "before history"):
                await ops.send_delta(f, member, segment, values)
            resume.set()
        self.assertEqual(ticket.inbound, {0, 1})
        self.assertEqual(ticket.d_to_p, segment.byte_size)
        slot.arrived.update([0, 1])
        ticket.outbound.update([0, 1])
        with self.assertRaisesRegex(RuntimeError, "receipt"):
            await ops.destination(member)
        self.assertIs(ops.tickets["rid"], ticket)
        ticket.p_to_d = 3*G.kv_bytes_per_token
        self.assertEqual(await ops.destination(member), (slot, ticket.p_to_d, ticket.d_to_p))
        self.assertFalse(ops.tickets)

    async def test_d_tail_matches_full_causal_replay_and_writes_only_unmatched_slots(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CPU torch is not installed")

        async def blocking(device, stream, fn, *args):
            return fn(*args)

        # Tiny position-sensitive causal model. Tail-only replay needs the
        # migrated K and V from *both* layers to reconstruct the full answer.
        class Model:
            device, index = "cpu", 4

            def embed(self, ids):
                return torch.tensor(ids, dtype=torch.float32).reshape(-1, 1, 1).expand(-1, 1, 2)

            def project(self, x, layer, positions):
                k = x + positions[:, None, None] + layer
                return x, KV(k, k+1)

            def packed(self, q, writes, prefixes, lengths):
                kv, = writes
                prefix, = prefixes
                values = kv.key + kv.value
                prior = (prefix.key + prefix.value).sum(0) if prefix is not None else 0
                return values.cumsum(0) + prior

            def residual(self, x, attention, layer):
                return x + attention

            def greedy(self, x):
                return x[:, 0, 0].long() % 127

        model = Model()
        for length in (1, 15, 16, 17, 31, 32, 33, 64):
            with self.subTest(length=length):
                d = object.__new__(PagedD)
                trace = []
                d.owner = Obj(blocking=blocking, trace=trace.append)
                d.compute, d.model, d.torch, d.g, d.slots = None, model, torch, G, {}
                shape = (G.layers, G.pages_per_sequence*2, G.page_size, G.kv_heads, G.head_dim)
                d.cache = KV(torch.full(shape, -1.), torch.full(shape, -1.))
                d.slots["other"] = Slot(0, "other")
                rd = request(length)
                slot = d.reserve(rd)
                arrived = Arrived(rd, slot, 0, "f", length*G.kv_bytes_per_token, 0)
                with self.assertRaisesRegex(RuntimeError, "partial"):
                    await d.accept(arrived)
                start = (length-1)//16*16
                x, full = model.embed(rd.turn.token_ids), []
                for layer in range(G.layers):
                    q, kv = model.project(x, layer, torch.arange(length))
                    full.append(kv)
                    if start:
                        prefix = d.view(layer, slot, 0, start)
                        prefix.key.copy_(kv.key[:start])
                        prefix.value.copy_(kv.value[:start])
                    slot.arrived.add(layer)
                    x = model.residual(x, model.packed(q, (kv,), (None,), (length,)), layer)
                events = []
                await ContinuousDecode(0, d).admit(arrived, lambda rid, e: events.append(e))
                self.assertEqual(events[0].token_id, int(model.greedy(x[-1:])[0]))
                self.assertEqual(events[1].kv_ready, length)
                self.assertEqual(slot.tokens, list(rd.turn.token_ids))
                self.assertEqual(trace[-1]["recomputed"], length-start)
                for i, ref in enumerate(full):
                    actual = d.view(i, slot, 0, length)
                    self.assertTrue(torch.equal(actual.key, ref.key))
                    self.assertTrue(torch.equal(actual.value, ref.value))
                for tensor in (d.cache.key, d.cache.value):
                    pages = tensor.view(G.layers, 2, G.max_tokens, -1)
                    self.assertTrue((pages[:, 0] == -1).all())
                    self.assertTrue((pages[:, 1, length:] == -1).all())

    async def test_p_fences_compute_without_sampling(self):
        async def blocking(device, stream, fn):
            return fn()

        ops = object.__new__(AscendDeviceOps)
        stream, model = Obj(npu_stream=3), Mock(index=0)
        ops.p, ops.p_streams, ops.torch = [model], [[stream]], model.torch
        ops.blocking, ops.trace = blocking, Mock()
        f = Obj(replica=0, stream=0, forward_id="f", prediction={},
                members=(Obj(request=Obj(request_id="rid")),))
        state = Obj(hidden=object(), lengths=(17,), start=Mock(), start_ns=1)
        await ops.finish_prefill(f, state)
        model.norm.assert_called_once_with(state.hidden, "model.norm.weight")
        model.greedy.assert_not_called()
        model.torch.npu.Event.return_value.synchronize.assert_called_once_with()
        ops.trace.assert_called_once()
