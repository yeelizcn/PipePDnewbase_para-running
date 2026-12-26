"""Run production forward orchestration with CPU stand-ins for GPU operations."""

import sys
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from types import SimpleNamespace as NS
from unittest.mock import patch, MagicMock

from pd_serving.impl.forward_pool import ForwardPool, write_callback
from pd_serving.impl.transfer_pool import Channels
from pd_serving.runtime.limits import MODE


class Tensor(list):
    def view(self, *args):
        return self

    view_as = view

    def numel(self):
        return len(self)

    def split(self, *args, **kwargs):
        return self, self, self


class ForwardTest(unittest.TestCase):
    def test_delayed_history(self):
        fake = NS(
            cuda=NS(Event=MagicMock),
            int32=int,
            long=int,
            tensor=lambda data, **kwargs: Tensor(data),
            empty_like=lambda q: Tensor(),
        )
        rows = []
        expected = {}
        for i, (name, h, l, groups) in enumerate(
            [
                ("A", 128, 64, [(0, 1), (1, 3)]),
                ("B", 512, 128, [(0, 2), (2, 3)]),
                ("C", 1024, 32, [(0, 3)]),
            ]
        ):
            pages = list(range(i * 100, i * 100 + (h + l) // 16))
            rows.append(
                dict(
                    tokens=[i + 1] * (h + l),
                    load_tokens=h,
                    blocks=pages,
                    receives={},
                    sends={},
                    measurement=dict(request_id=name),
                    id=name,
                    save=dict(ranges=groups),
                    load=dict(ranges=[(0, 1), (1, 2), (2, 3)]),
                )
            )
            for layer in range(3):
                expected[name, layer] = [i + 1] * l
        delayed = Future()
        progress = Future()
        sent = {}
        calls = []
        cache = [{}, {}, {}]

        def receive(row, index, start, end):
            if row["id"] == "C" and index == 1:
                return delayed
            result = Future()
            result.set_result(True)
            return result

        def attention(attn, q, k, v, pages, md, output):
            calls.append(tuple(md.query_start_loc))
            for j, blocks in enumerate(md.block_table):
                a, b = md.query_start_loc[j : j + 2]
                pages[blocks[0]] = q[a:b]
            write_callback.get()(attn.index)
            output.extend(q)
            if attn.index == 0 and 3 in q:
                progress.set_result(True)

        def layer(i):
            att = NS(
                qkv_proj=lambda x: (x, None),
                q_size=1,
                kv_size=1,
                num_heads=1,
                num_kv_heads=1,
                head_dim=1,
                rotary_emb=lambda p, q, k: (q, k),
                attn=NS(index=i, impl=NS(forward=attention)),
                o_proj=lambda x: (x, None),
            )
            return NS(
                input_layernorm=lambda *x: x if len(x) > 1 else x[0],
                post_attention_layernorm=lambda x, r: (x, r),
                self_attn=att,
                mlp=lambda x: x,
            )

        def send(row, j, a, b, event, submitted_ns):
            event.record.assert_called_once()
            for i in range(a, b):
                key = row["id"], i
                self.assertNotIn(key, sent)
                sent[key] = cache[i][row["blocks"][0]]

        adapter = object.__new__(ForwardPool)
        adapter.model = NS(
            embed_tokens=lambda x: x, layers=[layer(i) for i in range(3)], norm=lambda x, r: x
        )
        with (
            patch.dict(sys.modules, torch=fake),
            ThreadPoolExecutor(3) as compute,
            ThreadPoolExecutor(3) as tx,
        ):
            adapter.c = NS(
                timeline_path=None,
                rank=0,
                device=0,
                caches=cache,
                block_size=16,
                tx=Channels([0, 1, 2], 6),
                sender=tx,
                _save_group=send,
                receive=receive,
            )

            def forward(batch, index):
                stream = NS(cuda_stream=index, wait_event=lambda x: None, synchronize=lambda: None)
                adapter._model(batch, index, stream, len(batch))
                for r in batch:
                    for fut in r["sends"].values():
                        fut.result(2)

            batches = [[row] for row in rows] if MODE == "independent" else [rows]
            tasks = [compute.submit(forward, b, i) for i, b in enumerate(batches)]
            try:
                progress.result(2)
                if MODE == "independent":
                    for job in tasks[:2]:
                        job.result(2)
                    self.assertIn(("A", 2), sent)
                    self.assertIn(("B", 2), sent)
                else:
                    self.assertEqual(calls, [(0, 64, 192, 224)])
                self.assertNotIn(("C", 2), sent)
            finally:
                delayed.set_result(True)
            for job in tasks:
                job.result(2)
        self.assertEqual(expected, sent)
        self.assertEqual(len(calls), 3 * len(batches))
        self.assertEqual(len(set(r["metrics"]["forward_id"] for r in rows)), len(batches))
