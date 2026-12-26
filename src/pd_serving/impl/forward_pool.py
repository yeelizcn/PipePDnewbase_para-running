"""Dedicated TP1 Qwen2 P execution; no concurrent calls to GPUModelRunner."""

from concurrent.futures import ThreadPoolExecutor, Future, wait
from contextvars import ContextVar
from itertools import accumulate
from threading import Lock
from time import monotonic_ns
from types import SimpleNamespace
from uuid import uuid4

from .kv_transport import ready_key
from .transfer_pool import Channels
from ..runtime.timeline import record_worker

write_callback = ContextVar("pd_forward_write", default=None)


def layout(rows, block):
    """Ragged query offsets and paged key boundaries; no cross-sequence attention."""
    lengths = [len(r["tokens"]) for r in rows]
    histories = [r["load_tokens"] for r in rows]
    sizes = [n - h for n, h in zip(lengths, histories)]
    width = max(len(r["blocks"]) for r in rows)
    table = [r["blocks"] + [0] * (width - len(r["blocks"])) for r in rows]
    positions = [i for n, h in zip(lengths, histories) for i in range(h, n)]
    slots = [
        r["blocks"][i // block] * block + i % block
        for r, n, h in zip(rows, lengths, histories)
        for i in range(h, n)
    ]
    return sizes, lengths, list(accumulate(sizes, initial=0)), table, positions, slots


class ForwardPool:
    def __init__(self, worker, connector):
        import torch

        self.c = c = connector
        self.model = worker.get_model().model
        if c.history_enabled or not c.limits or c.tp != 1 or not c.caches:
            raise ValueError("requires dedicated initialized P cache and TP=1")
        if getattr(worker.vllm_config.model_config, "quantization", None):
            raise ValueError("only dense unquantized Qwen2 supported")
        for layer in self.model.layers:
            rotary = layer.self_attn.rotary_emb
            rotary._match_cos_sin_cache_dtype(layer.self_attn.qkv_proj.weight)
        self.lock = Lock()
        self.jobs = {}
        self.draining = set()
        self.pages = list(range(1, min(x.shape[1] for x in c.caches.values())))
        count = c.limits["compute_streams"]
        self.pool = ThreadPoolExecutor(count, thread_name_prefix="p-compute")
        self.finish = ThreadPoolExecutor(
            c.limits["max_inflight_requests"], thread_name_prefix="p-release"
        )
        self.streams = Channels([torch.cuda.Stream(device=c.device) for _ in range(count)], count)
        self.initialized = torch.cuda.Event(enable_timing=True)
        self.initialized.record(torch.cuda.current_stream(c.device))

    def submit(self, rows):
        c = self.c
        ids = [r["save"]["namespace"] for r in rows]
        if not ids or len(set(ids)) != len(rows) or len(rows) > c.limits["width"]:
            raise ValueError("invalid forward membership")
        if c.limits["mode"] == "independent" and len(rows) != 1:
            raise ValueError("independent forward cannot combine requests")
        names = [r["measurement"]["request_id"] for r in rows]
        ns = ids + [r["load"]["namespace"] for r in rows if r["load"]]
        if len(set(names)) != len(names) or len(set(ns)) != len(ns):
            raise ValueError("duplicate request or transfer")
        forward = uuid4().hex
        for r in rows:
            tokens, source, target = r["tokens"], r["load"], r["save"]
            c._validate(target, tokens)
            h = target["token_start"]
            if source:
                c._validate(source, tokens)
            if (
                len(tokens) > c.max_model_len
                or target["token_count"] != len(tokens)
                or (source and source["token_start"])
                or h != (source["token_count"] if source else 0)
            ):
                raise ValueError("invalid prompt or history")
            meta = r["measurement"]
            if (
                meta["members"] != [x["measurement"]["request_id"] for x in rows]
                or meta["requested_L"] != len(tokens) - h
                or meta["requested_H"] != h
                or meta["batch_id"] != rows[0]["measurement"]["batch_id"]
                or meta["kind"] != rows[0]["measurement"]["kind"]
            ):
                raise ValueError("logical batch mismatch")
            if source and (
                source["token_digest"] != target["history_digest"]
                or target["history_identity"]
                != dict(session_id=meta["session_id"], turn_index=meta["turn_index"])
            ):
                raise ValueError("history identity mismatch")
            r.update(
                id=target["namespace"],
                load_tokens=h,
                receives={},
                sends={},
                published={},
                result=Future(),
                count=(len(tokens) + c.block_size - 1) // c.block_size,
            )
        with self.lock:
            if (
                set(ids).intersection(self.jobs)
                or len(self.jobs) + len(ids) > c.limits["max_inflight_requests"]
            ):
                raise RuntimeError("duplicate or excessive jobs")
            if sum(r["count"] for r in rows) > len(self.pages):
                raise MemoryError("P KV page budget exhausted")
            for r in rows:
                r["blocks"] = self.pages[-r["count"] :]
                del self.pages[-r["count"] :]
                self.jobs[r["id"]] = r["result"]
        try:
            self.pool.submit(self._run, rows, forward)
        except BaseException:
            with self.lock:
                for row in rows:
                    self.pages.extend(row["blocks"])
                    del self.jobs[row["id"]]
            raise
        return ids

    def status(self, key, release=False):
        with self.lock:
            job = self.jobs.get(key)
            if job is None:
                return {"state": "missing"}
            if not job.done():
                return {"state": "pending", "compute_done": key in self.draining}
            if release:
                self.draining.discard(key)
                del self.jobs[key]
            return job.result()

    def _run(self, rows, forward):
        import torch

        error = None
        try:
            with (
                torch.inference_mode(),
                torch.cuda.device(self.c.device),
                self.streams.lease() as (stream, active),
            ):
                with torch.cuda.stream(stream):
                    stream.wait_event(self.initialized)
                    try:
                        self._model(rows, forward, stream, active)
                    finally:
                        stream.synchronize()
        except BaseException as exc:
            error = repr(exc)
        with self.lock:
            self.draining.update(r["id"] for r in rows)
        for r in rows:
            self.finish.submit(self._release, r, error)

    def _release(self, r, error):
        c = self.c
        try:
            futures = [*r["receives"].values(), *r["sends"].values()]
            wait(futures)
            for future in futures:
                future.result()
            if error:
                raise RuntimeError(error)
            if len(r["sends"]) != len(r["save"]["ranges"]) or len(r["receives"]) != len(
                (r["load"] or {}).get("ranges", [])
            ):
                raise RuntimeError("incomplete group coverage")
            c.client.put_json(ready_key(r["save"], c.rank), r["save"])
            result = dict(
                state="done",
                pipeline_finished_ns=max(r["metrics"]["compute_end_ns"], *r["published"].values()),
                **r["metrics"],
            )
        except BaseException as exc:
            result = dict(state="failed", error=repr(exc))
        with self.lock:
            self.pages.extend(r["blocks"])
        r["result"].set_result(result)

    def _model(self, rows, forward, stream, active):
        import torch

        c = self.c
        sizes, lengths, offsets, table, pos, slots = layout(rows, c.block_size)

        def tensor(data, dtype=torch.int32):
            return torch.tensor(data, device=c.device, dtype=dtype)

        md = SimpleNamespace(
            num_actual_tokens=offsets[-1],
            use_cascade=False,
            causal=True,
            query_start_loc=tensor(offsets),
            seq_lens=tensor(lengths),
            max_query_len=max(sizes),
            max_seq_len=max(lengths),
            block_table=tensor(table),
            slot_mapping=tensor(slots, torch.long),
            scheduler_metadata=None,
            max_num_splits=0,
        )
        positions = tensor(pos, torch.long)
        tokens = tensor([x for r in rows for x in r["tokens"][r["load_tokens"] :]], torch.long)
        if tokens.numel() != offsets[-1]:
            raise RuntimeError("query count mismatch")

        def prefetch(r, i):
            if r["load"] and i < len(r["load"]["ranges"]):
                a, b = r["load"]["ranges"][i]
                r["receives"][i] = c.receive(r, i, a, b)

        scenario = getattr(c, "limits", {}).get("calibration_scenario", "duplex")
        deferred = []
        for r in rows:
            prefetch(r, 0)
        if scenario != "duplex":
            for r in rows:
                for j in range(len((r["load"] or {}).get("ranges", []))):
                    stream.wait_event(r["receives"][j].result())
                    prefetch(r, j + 1)
            stream.synchronize()
        start = monotonic_ns()
        for r in rows:
            record_worker(
                c.timeline_path,
                c.rank,
                r,
                "first_compute",
                time_ns=start,
                forward_id=forward,
                compute_stream_id=stream.cuda_stream,
            )
        x = self.model.embed_tokens(tokens)
        residual = None
        samples = []
        history_wait = 0
        host_launch = []
        waits = []
        for i, layer in enumerate(self.model.layers):
            for r in rows:
                if not r["load"] or scenario != "duplex":
                    continue
                for j, (a, b) in enumerate(r["load"]["ranges"]):
                    if a == i:
                        t = monotonic_ns()
                        stream.wait_event(r["receives"][j].result())
                        waits.append((r["id"], i, t, monotonic_ns()))
                        history_wait += monotonic_ns() - t
                        prefetch(r, j + 1)
            begin, ready, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            host_launch.append(monotonic_ns())
            begin.record(stream)
            if residual is None:
                residual = x
                x = layer.input_layernorm(x)
            else:
                x, residual = layer.input_layernorm(x, residual)
            att = layer.self_attn
            qkv, _ = att.qkv_proj(x)
            q, k, v = qkv.split([att.q_size, att.kv_size, att.kv_size], dim=-1)
            q, k = att.rotary_emb(positions, q, k)
            q = q.view(-1, att.num_heads, att.head_dim)
            k = k.view(-1, att.num_kv_heads, att.head_dim)
            v = v.view_as(k)
            out = torch.empty_like(q)
            written = False

            def on_write(index):
                nonlocal written
                if index != i or written:
                    raise RuntimeError("unexpected paged write")
                ready.record(stream)
                written = True
                for r in rows:
                    for j, (a, b) in enumerate(r["save"]["ranges"]):
                        if b == i + 1:
                            if scenario == "compute":
                                deferred.append((r, j, a, b, ready))
                            else:
                                r["sends"][j] = c.tx.submit(c.sender, c._save_group, r, j, a, b, ready)

            token = write_callback.set(on_write)
            try:
                att.attn.impl.forward(att.attn, q, k, v, c.caches[i], md, output=out)
            finally:
                write_callback.reset(token)
            if not written:
                raise RuntimeError("missing FlashAttention paged write hook")
            x, _ = att.o_proj(out.view(-1, att.q_size))
            x, residual = layer.post_attention_layernorm(x, residual)
            x = layer.mlp(x)
            end.record(stream)
            samples.append((begin, ready, end))
        self.model.norm(x, residual)
        stream.synchronize()
        finished = monotonic_ns()
        for r, j, a, b, ready in deferred:
            r["sends"][j] = c.tx.submit(c.sender, c._save_group, r, j, a, b, ready)
        for r in rows:
            r["metrics"] = dict(
                forward_id=forward,
                actual_batch_size=len(rows),
                actual_members=[m["measurement"]["request_id"] for m in rows],
                actual_L=sizes,
                actual_H=[m["load_tokens"] for m in rows],
                calibration_scenario=scenario,
                layer_start_ms=[self.initialized.elapsed_time(a) for a, _, _ in samples]
                if hasattr(self, "initialized")
                else [],
                compute_start_ns=start,
                compute_end_ns=finished,
                active_compute_requests=active if len(rows) == 1 else len(rows),
                active_compute_streams=active,
                compute_stream_id=stream.cuda_stream,
                history_wait_ms=history_wait / 1e6,
                history_wait_intervals_ns=waits,
                layer_launch_ns=host_launch,
                measured_gamma_ms=[a.elapsed_time(b) for a, _, b in samples],
                measured_kappa_ms=[a.elapsed_time(k) for a, k, _ in samples],
            )

    def shutdown(self):
        self.pool.shutdown()
        self.finish.shutdown()
