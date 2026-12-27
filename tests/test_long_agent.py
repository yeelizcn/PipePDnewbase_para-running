"""CPU-only tests: no fixture clock, device proof or model inference implied."""

import asyncio
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pd_serving.input.long_agent import Turn, Workload
from pd_serving.runtime.long_agent import Done, Round, Token, history_used, replay
from pd_serving.runtime.long_agent_backend import PipePDLongBackend
from pd_serving.runtime.long_agent_d import Arrived, ContinuousDecode
from pd_serving.runtime.long_agent_p import Mode, PrefillScheduler, VERSION_MODE, prefill_layers


def turn(identity, i, ids, *, budget=2, h=0):
    return Turn(f"{identity}-{i}", "task", identity, identity, i,
                f"{identity}-{i-1}" if i else None, "reprefill" if h else "prefill",
                tuple(ids), h, budget)


def scope(t, *, d=0, h=0, retain=False):
    return Round(t, d, t.turn_index-1 if t.turn_index else None, h, retain)


CFG = dict(d_model=64, d_ff=128, num_layers=2, projection_coeff=1e-12, linear_coeff=1e-6,
           attention_coeff=1e-11, history_coeff=1e-10, num_kv_heads=1, head_dim=16,
           bytes_per_element=2, tensor_parallel_size=1, bandwidth_bytes_per_second=1e7,
           launch_seconds=1e-6, max_group_bytes=32768, strategy="prefill_pipeline",
           reprefill_strategy="reprefill_pipeline", p_to_d_ranges=[[0, 1], [1, 2]],
           d_to_p_ranges=[[0, 1], [1, 2]])
KV_BYTES = 128


class FakeOps:
    def __init__(self):
        self.log = []
        self.block = asyncio.Event()
        self.late = None
        self.kv_seen = set()
        self.bytes = {}
        self.versions = {}
        self.finished = set()

    def decoder(self, d):
        return self

    async def reserve(self, forward):
        for m in forward.members:
            self.bytes[m.request.request_id] = [0, 0]

    async def shutdown(self):
        self.log.append(("shutdown",))

    async def import_history(self, forward, member, seg):
        rid = member.request.request_id
        self.log.append(("requested", rid, seg.start))
        if rid == self.late and seg.start == 0:
            await self.block.wait()
        if self.late is None:
            key = member.execution.turn.session_id
            if (key not in self.versions or self.versions[key] != member.execution.previous_version):
                raise RuntimeError("bad history version")
        self.bytes[rid][1] += seg.byte_size
        return tuple((rid, layer) for layer in range(seg.start, seg.end))

    async def begin(self, forward):
        return None

    async def layer(self, forward, layer, state, history):
        ids = tuple(m.request.request_id for m in forward.members)
        self.log.append(("layer", forward.forward_id, layer, ids))

        async def ready(rid):
            await asyncio.sleep(0)
            self.kv_seen.add((rid, layer))

        for m, h in zip(forward.members, history, strict=True):
            if h != ((m.request.request_id, layer) if m.request.history_tokens else None):
                raise RuntimeError("read wrong history")
        return state, tuple(((rid, layer), ready(rid)) for rid in ids)

    async def send_delta(self, forward, member, segment, data):
        assert data and all(piece in self.kv_seen for piece in data)
        self.log.append(("send", member.request.request_id, segment.start, segment.end))
        self.bytes[member.request.request_id][0] += segment.byte_size

    async def finish_prefill(self, forward, state):
        return tuple(9 for m in forward.members)

    async def destination(self, forward):
        return tuple((m.request.request_id, *self.bytes[m.request.request_id]) for m in forward.members)

    async def accept(self, arrived):
        t = arrived.request.turn
        if t.turn_index and self.versions.get(t.session_id, -1) != arrived.request.previous_version:
            raise RuntimeError("missing previous KV")

    async def step(self, step_id, batch):
        self.log.append(("decode", step_id, tuple(x[0] for x in batch)))
        return tuple(10 + (position % 3) for _, _, position in batch)

    async def commit(self, arrived, ready):
        t = arrived.request.turn
        if ready:
            self.versions[t.session_id] = t.turn_index
            return t.turn_index, ready
        self.versions.pop(t.session_id, None)
        self.finished.add(t.session_id)
        return None, 0


class LongAgentTests(unittest.IsolatedAsyncioTestCase):
    def test_history_is_page_aligned_and_limited_by_actual_computed_tokens(self):
        request = turn("x", 1, [1]*17 + [2]*20, h=32)
        self.assertEqual(history_used(request, [1]*17 + [9]*20), 16)
        self.assertEqual(history_used(request, [1]*15), 0)
        self.assertEqual(history_used(request, [1]*16), 16)
        with self.assertRaises(RuntimeError):
            history_used(request, None)

    async def test_integrated_native_path_fixture_replay_never_uses_reference_output(self):
        a = turn("x", 0, [1]*16 + [4]*6, budget=3)
        b = turn("x", 1, [1]*16 + [2]*18, h=16, budget=1)  # source preload removed
        c = turn("x", 2, [1]*16 + [2]*18 + [123]*5, h=32, budget=2)
        w = Workload("fixture", ((a, b, c),), 3, 1, 6)
        ops = FakeOps()
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"run"
            async with PipePDLongBackend(ops, CFG) as backend:
                result = await replay(w, backend, path, run_id="fixture", system="PipePD 4.1",
                                      evidence_class="cpu_fixture", kv_bytes_per_token=KV_BYTES)
            self.assertEqual((result["calls"], result["sessions"], result["output_tokens"]), (3, 1, 6))
            self.assertEqual(ops.versions, {})
            with (path/"calls.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(r["H_used"]) for r in rows], [0, 16, 32])
            self.assertEqual(rows[1]["ttst_ms"], "")
            self.assertEqual(rows[1]["null_reason"], "single_output_token")
            self.assertEqual(rows[1]["t_ready_ns"], rows[0]["t_done_ns"])
            raw = [json.loads(line) for line in (path/"events.jsonl").read_text().splitlines()]
            self.assertFalse(any("token_id" in event for event in raw))
            self.assertEqual(sum(e["event"] == "token" for e in raw), 6)
            self.assertEqual(ops.log[-1], ("shutdown",))

    async def test_missing_token_fails_and_never_materializes_a_run_manifest(self):
        class Bad:
            async def stream(self, r):
                yield Token(0, 3)
                yield Done(r.turn.request_id, r.d_replica, None, 0, 0, 0, "b", 0, 0)

        a = turn("x", 0, [1]*16, budget=2)
        w = Workload("fixture", ((a,),), 1, 1, 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"fail"
            args = dict(run_id="fixture", system="PipePD 4.1", evidence_class="cpu_fixture",
                        kv_bytes_per_token=KV_BYTES)
            with self.assertRaises(ExceptionGroup):
                await replay(w, Bad(), path, **args)
            self.assertFalse((path/"run.json").exists())
            self.assertTrue((path/"failed.json").exists())
            with self.assertRaises(FileExistsError):
                await replay(w, Bad(), path, **args)

    async def test_version_specific_forward_and_real_layer_call_membership(self):
        scheduler = PrefillScheduler(CFG, replicas=2)
        ops = FakeOps()
        for i in range(6):
            t = turn(f"case{i}", 1, [51]*(32+i), h=16)
            scheduler.submit(scope(t, h=16), 0)
        dispatch = scheduler.dispatch(0)
        self.assertTrue(dispatch)
        ids = {f.forward_id for f in dispatch}
        self.assertEqual(len(ids), len(dispatch))
        if VERSION_MODE == Mode.INDEPENDENT:
            self.assertEqual(len(dispatch), 6)
            self.assertTrue(all(len(f.members) == 1 for f in dispatch))
            late_f, peer = dispatch[:2]
            self.assertEqual(late_f.replica, peer.replica)
            ops.late = late_f.members[0].request.request_id
            await ops.reserve(late_f)
            await ops.reserve(peer)
            delayed = asyncio.create_task(prefill_layers(late_f, ops))
            try:
                await asyncio.wait_for(prefill_layers(peer, ops), 1)
                self.assertFalse(delayed.done())
                self.assertIn(("requested", ops.late, 0), ops.log)
            finally:
                ops.block.set()
                await delayed
        else:
            self.assertEqual([len(f.members) for f in dispatch], [4, 2])
            first = dispatch[0]
            self.assertEqual(len({m.request.new_tokens for m in first.members}), 4)
            ops.late = "never"
            await ops.reserve(first)
            await prefill_layers(first, ops)
            membership = tuple(m.request.request_id for m in first.members)
            self.assertEqual([(e[1], e[3]) for e in ops.log if e[0] == "layer"],
                             [(first.forward_id, membership)]*2)
        for f in dispatch:
            scheduler.finish(f)
        with self.assertRaises(RuntimeError):
            scheduler.finish(dispatch[0])

    async def test_continuous_d_replaces_finished_member_without_draining_long_one(self):
        ops = FakeOps()
        decoder = ContinuousDecode(0, ops)
        seen = []
        emit = lambda rid, t: seen.append((rid, t))

        def arrival(s, budget):
            t = turn(s, 0, [3]*16, budget=budget)
            return Arrived(scope(t), t.request_id, 9, 0, "f", KV_BYTES*16, 0)

        await decoder.admit(arrival("a", 2), emit)
        await decoder.admit(arrival("b", 4), emit)
        self.assertEqual(await decoder.step(emit), ("a-0", "b-0"))
        await decoder.admit(arrival("c", 2), emit)
        self.assertEqual(await decoder.step(emit), ("b-0", "c-0"))
        self.assertEqual(await decoder.step(emit), ("b-0",))
        self.assertEqual(tuple(decoder.live), ())
        self.assertEqual({rid for rid, event in seen if isinstance(event, Done)}, {"a-0", "b-0", "c-0"})
