"""Numerical gates for candidate PipePD kernels; run only within an owned job."""

import asyncio
import math
from time import monotonic

from ..impl.long_agent_npu import AscendDeviceOps
from ..impl.long_agent_qwen_npu import KV, QwenKernels
from ..input.long_agent import Turn
from .long_agent import Done, Round, Token
from .long_agent_d import Arrived, ContinuousDecode
from .long_agent_p import PrefillScheduler, prefill_layers


def operator_probe(torch, torch_npu, geometry, *, report):
    g = geometry
    dev = torch.device("npu:0")
    # Exercise the exact wrapper, without loading weights or a P/D replica.
    model = object.__new__(QwenKernels)
    model.torch, model.npu, model.g = torch, torch_npu, g
    model.mask = torch.ones((2048, 2048), dtype=torch.bool, device=dev).triu_(1)
    rng = torch.Generator().manual_seed(20261228)

    def sample(n, heads):
        return (torch.randn(n, heads, g.head_dim, generator=rng)*0.2).to(torch.bfloat16)

    def gold(q, k, v):
        ratio = g.q_heads//g.kv_heads
        n_q, n_kv = len(q), len(k)
        mask = (torch.arange(n_kv)[None, :] <=
                torch.arange(n_kv-n_q, n_kv)[:, None])
        k, v = [t.transpose(0, 1).repeat_interleave(ratio, 0).float() for t in (k, v)]
        return torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).float(), k, v, attn_mask=mask).transpose(0, 1)

    def verify(label, actual, expected, **context):
        error = float((actual.cpu().float()-expected).abs().max())
        report({"event": label, "max_abs_error": error, **context})
        if not math.isfinite(error) or error > 0.003:
            raise RuntimeError(f"{label} failed tolerance {error}")

    with torch.npu.device(dev), torch.inference_mode():
        for lengths, histories in [((15, 16, 17), (0, 0, 0)), ((17, 5), (16, 32)), ((2, 5), (8176, 112))]:
            q = [sample(n, g.q_heads) for n in lengths]
            k = [sample(n+h, g.kv_heads) for n, h in zip(lengths, histories, strict=True)]
            v = [sample(n+h, g.kv_heads) for n, h in zip(lengths, histories, strict=True)]
            new, prefix = [], []
            for h, key, value in zip(histories, k, v, strict=True):
                new.append(KV(key[h:].to(dev), value[h:].to(dev)))
                prefix.append(KV(key[:h].to(dev), value[:h].to(dev)) if h else None)
            got = model.packed(torch.cat(q).to(dev), tuple(new), tuple(prefix), lengths)
            verify("npu_packed_causal_gqa", got,
                   torch.cat([gold(a, b, c) for a, b, c in zip(q, k, v, strict=True)]),
                   query_lengths=lengths, history_lengths=histories)
        lengths = (17, 16, 15, 127, 8190)
        page_counts = [(l+15)//16 for l in lengths]
        nblock = sum(page_counts)
        mapping = iter(torch.randperm(nblock, generator=rng).tolist())
        blocks = [list(next(mapping) for _ in range(n)) for n in page_counts]
        cache = KV(*(torch.zeros((nblock, 16, g.kv_heads, g.head_dim), device=dev, dtype=torch.bfloat16)
                     for _ in range(2)))
        expected = []
        queries = []
        for n, row in zip(lengths, blocks, strict=True):
            a, k, v = sample(1, g.q_heads), sample(n, g.kv_heads), sample(n, g.kv_heads)
            queries.append(a)
            expected.append(gold(a, k, v)[0])
            for i, p in enumerate(row):
                k_chunk, v_chunk = k[i*16:(i+1)*16], v[i*16:(i+1)*16]
                cache.key[p, :len(k_chunk)].copy_(k_chunk.to(dev))
                cache.value[p, :len(v_chunk)].copy_(v_chunk.to(dev))
        table = torch.tensor([row+[0]*(max(page_counts)-len(row)) for row in blocks],
                             device=dev, dtype=torch.int32)
        observed = model.paged(torch.cat(queries).to(dev), cache, table, list(lengths))
        verify("npu_paged_gqa", observed.reshape(-1, g.q_heads, g.head_dim), torch.stack(expected),
               kv_lengths=lengths)


def planning_options(g, *, bandwidth, launch_seconds, layer_seconds_per_linear_token):
    # These are scheduling estimates only, not measured kernel latency.
    return dict(d_model=g.hidden, d_ff=g.ff, num_layers=g.layers, projection_coeff=0,
                linear_coeff=layer_seconds_per_linear_token, attention_coeff=0,
                history_coeff=0, num_kv_heads=g.kv_heads, head_dim=g.head_dim,
                bytes_per_element=g.bytes_per_element, tensor_parallel_size=1,
                bandwidth_bytes_per_second=bandwidth, launch_seconds=launch_seconds,
                max_group_bytes=64*1024**2, strategy="prefill_pipeline",
                reprefill_strategy="reprefill_pipeline")


async def split_probe(model, *, report):
    """Compare all tokens in a split turn with full recomputation; probe nonzero H.

    Per-layer operator correctness (including paged blocks/GQA) is separately
    checked by operator_probe against float32 SDPA, not this same-model oracle.
    """
    trace = []
    def record(row):
        trace.append(row)
        report(row)
    device = AscendDeviceOps(model, devices=(0, 1), trace=record, verification_only=True)
    g = device.g
    # Bootstrap grouping only for G1, replaced by measured coefficients before G2.
    cfg = planning_options(g, bandwidth=1e9, launch_seconds=1e-5,
                           layer_seconds_per_linear_token=1e-5)
    d = ContinuousDecode(0, device.decoder(0))
    sched = PrefillScheduler(cfg, replicas=2)

    async def oracle(input_ids):
        p = device.p[0]
        stream = device.p_streams[0][0]
        def full():
            x = p.embed(input_ids)
            pos = p.torch.arange(len(input_ids), device=p.device, dtype=p.torch.long)
            for i in range(g.layers):
                q, kv = p.project(x, i, pos)
                x = p.residual(x, p.packed(q, (kv,), (None,), (len(input_ids),)), i)
            return int(p.greedy(x[-1:]).cpu()[0])
        return await device.blocking(p.device, stream, full)

    async def run(t, h, retain):
        rd = Round(t, 0, t.turn_index - 1 if t.turn_index else None, h, retain)
        sched.submit(rd, monotonic())
        f, = sched.dispatch(monotonic())
        if f.replica != 0:
            raise RuntimeError("G1 must use one source and one destination only")
        try:
            await device.reserve(f)
            await prefill_layers(f, device)
            member, = f.members
            slot, out, inbound = await device.destination(member)
            sched.finish_output(member)
        finally:
            sched.finish(f)
        events = []
        def emit(rid, event):
            if rid != t.request_id:
                raise RuntimeError("G1 wrong terminal or token request")
            events.append(event)
        await d.admit(Arrived(rd, slot, 0, f.forward_id, out, inbound), emit)
        while d.live:
            await d.step(emit)
        done = events.pop()
        if (not isinstance(done, Done) or len(events) != t.budget
                or done.p_to_d_bytes != (len(t.token_ids)-h)*g.kv_bytes_per_token
                or done.d_to_p_bytes != h*g.kv_bytes_per_token):
            raise RuntimeError("G1 incomplete token stream or wrong KV transfer")
        if any(not isinstance(event, Token) or event.ordinal != i for i, event in enumerate(events)):
            raise RuntimeError("G1 missing or reordered output token")
        actual = [event.token_id for event in events]
        expected = []
        for token in actual:
            gold = await oracle((*t.token_ids, *expected))
            expected.append(gold)
            if gold != token:
                raise RuntimeError(f"G1 greedy mismatch for length {len(t.token_ids)}")
        report({"event": "g1_split_equal", "length": len(t.token_ids), "h_used": h,
                "tokens_compared": len(expected), "p_to_d_bytes": out, "d_to_p_bytes": inbound})

    def call(i, j, n, *, budget=2, h=0):
        sid = f"probe-{i}"
        return Turn(f"{sid}-{j}", "synthetic", sid, sid, j, f"{sid}-{j-1}" if j else None,
                    "reprefill" if h else "prefill", tuple(100 + k % 101 for k in range(n)), h, budget)

    try:
        for i, size in enumerate((15, 16, 17, 127, 8190)):
            await run(call(i, 0, size), 0, False)
        await run(call(5, 0, 19), 0, True)
        await run(call(5, 1, 103, h=16), 16, False)
        await run(call(6, 0, 33, budget=1), 0, False)
        p = [r for r in trace if r["event"] == "p_forward"
             and len(r["members"]) == 1 and sum(r["new_tokens"]) >= 100]
        migration = [r for r in trace if r["event"] == "group_ready_on_destination"
                     and r["payload_bytes"] >= 1048576 and r["ready_ns"] > r["started_ns"]]
        if not p or not migration:
            raise RuntimeError("G1 trace cannot fit even coarse calibration")
        slopes = sorted(r["elapsed_ms"]/1000/sum(r["new_tokens"])/g.layers for r in p)
        rates = sorted(r["payload_bytes"]*1e9/(r["ready_ns"]-r["started_ns"]) for r in migration)
        measured = planning_options(g, bandwidth=rates[len(rates)//2], launch_seconds=0,
                                    layer_seconds_per_linear_token=slopes[len(slopes)//2])
        if any(not math.isfinite(x) or x <= 0 for x in (measured["bandwidth_bytes_per_second"],
                                                       measured["linear_coeff"])):
            raise RuntimeError("G1 returned invalid calibration")
        report({"event": "calibration", "transport": "pinned_host_two_leg",
                "assumptions": "median observed effective group B/s and P seconds/layer/new token; zero added intercept; G1 rank-pair only",
                "p_observations": len(p), "group_observations": len(migration), "options": measured})
        return measured
    finally:
        await device.shutdown()
