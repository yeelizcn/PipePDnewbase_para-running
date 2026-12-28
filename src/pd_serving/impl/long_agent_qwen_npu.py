"""Qwen2 tensor primitives for the candidate PipePD torch_npu adapter.

Do not import this at CPU preflight. Device support and numerical agreement are
first-stage requirements, not claims made by the presence of these methods.
"""

from dataclasses import dataclass
from itertools import accumulate
import json
from pathlib import Path


@dataclass(frozen=True, slots=True)
class KV:
    key: object
    value: object


class QwenKernels:
    """Per-card weights; stream choice and transport belong to the caller."""

    def __init__(self, geometry, model, index):
        import torch
        import torch_npu
        from safetensors import safe_open
        from torch.nn import functional

        self.torch, self.npu, self.f = torch, torch_npu, functional
        self.g = g = geometry
        self.device = torch.device(f"npu:{index}")
        self.w = {}
        self.index = index
        root = Path(model).resolve(strict=True)
        names = json.loads((root/"model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        with torch.npu.device(self.device), torch.inference_mode():
            for filename in sorted(set(names.values())):
                if Path(filename).name != filename or not filename.endswith(".safetensors"):
                    raise ValueError("index references a nonlocal or non-safetensors file")
                with safe_open(str(root/filename), framework="pt", device="cpu") as fd:
                    expected = {n for n, f in names.items() if f == filename}
                    if set(fd.keys()) != expected:
                        raise ValueError("model shard/index mismatch")
                    for key in sorted(expected):
                        tensor = fd.get_tensor(key)
                        if tensor.dtype != torch.bfloat16:
                            raise ValueError("non-BF16 frozen weight")
                        self.w[key] = tensor.to(self.device)
            # The immutable model/scratch tables are ready before a request stream can use them.
            inv = g.rope_theta ** (-torch.arange(0, g.head_dim, 2, dtype=torch.float32,
                                               device=self.device)/g.head_dim)
            p = torch.arange(g.max_tokens, dtype=torch.float32, device=self.device)
            freqs = p[:, None] * inv[None, :]
            angles = torch.cat((freqs, freqs), dim=-1)
            self.cos, self.sin = angles.cos(), angles.sin()
            self.mask = torch.ones((2048, 2048), dtype=torch.bool, device=self.device).triu_(1)
            torch.npu.current_stream(self.device).synchronize()

    def embed(self, ids):
        t = self.torch.tensor(ids, dtype=self.torch.long, device=self.device)
        return self.f.embedding(t, self.w["model.embed_tokens.weight"])

    def norm(self, x, key):
        return self.npu.npu_rms_norm(x, self.w[key], epsilon=self.g.norm_eps)[0]

    def linear(self, x, prefix, *, bias=False):
        return self.f.linear(x, self.w[prefix+".weight"], self.w[prefix+".bias"] if bias else None)

    def rope(self, x, positions):
        cos, sin = self.cos[positions][:, None, :], self.sin[positions][:, None, :]
        left, right = x.float().chunk(2, dim=-1)
        rotate = self.torch.cat((-right, left), dim=-1)
        return (x.float() * cos + rotate * sin).to(x.dtype)

    def project(self, x, layer, positions):
        g = self.g
        prefix = f"model.layers.{layer}."
        y = self.norm(x, prefix+"input_layernorm.weight")
        att = prefix+"self_attn."
        q = self.linear(y, att+"q_proj", bias=True).reshape(-1, g.q_heads, g.head_dim)
        k = self.linear(y, att+"k_proj", bias=True).reshape(-1, g.kv_heads, g.head_dim)
        v = self.linear(y, att+"v_proj", bias=True).reshape(-1, g.kv_heads, g.head_dim)
        return self.rope(q, positions), KV(self.rope(k, positions), v)

    def residual(self, x, attention, layer):
        prefix = f"model.layers.{layer}."
        y = x + self.linear(attention.reshape(-1, self.g.hidden), prefix+"self_attn.o_proj")
        z = self.norm(y, prefix+"post_attention_layernorm.weight")
        gate = self.f.silu(self.linear(z, prefix+"mlp.gate_proj"))
        up = self.linear(z, prefix+"mlp.up_proj")
        return y + self.linear(gate * up, prefix+"mlp.down_proj")

    def greedy(self, x):
        return self.linear(self.norm(x, "model.norm.weight"), "lm_head").float().argmax(dim=-1)

    def packed(self, query, writes, prefixes, lengths):
        if len(writes) != len(lengths) or len(prefixes) != len(lengths):
            raise ValueError("wrong member count")
        keys, values, kv_lengths = [], [], []
        for kv, retained, new_len in zip(writes, prefixes, lengths, strict=True):
            if kv.key.shape[0] != new_len or kv.key.shape != kv.value.shape:
                raise RuntimeError("bad new KV shape")
            if retained is not None:
                keys.append(retained.key)
                values.append(retained.value)
            keys.append(kv.key)
            values.append(kv.value)
            kv_lengths.append(new_len + (retained.key.shape[0] if retained is not None else 0))
        static = dict(head_num=self.g.q_heads, input_layout="TND", atten_mask=self.mask,
                      scale=self.g.head_dim**-0.5, keep_prob=1.0, sparse_mode=3,
                      pre_tockens=2147483647, next_tockens=0, actual_seq_qlen=list(accumulate(lengths)),
                      actual_seq_kvlen=list(accumulate(kv_lengths)))
        return self.npu.npu_fusion_attention(query.contiguous(), self.torch.cat(keys, 0),
                                            self.torch.cat(values, 0), **static)[0]

    def paged(self, query, cache, blocks, lengths):
        g = self.g
        # FIA V3 with BSH query accepts rank-3 BnBsH KV. PipePD keeps its
        # token-major page layout for slot writes and transport; fuse only the
        # two inner axes at the ABI boundary, without copying the whole arena.
        def as_bnbsh(tensor):
            if (tensor.ndim != 4 or tensor.shape[1:] != (g.page_size, g.kv_heads, g.head_dim)
                    or not tensor.is_contiguous()):
                raise ValueError("expected contiguous PipePD paged KV [block, token, head, dim]")
            return tensor.view(tensor.shape[0], g.page_size, g.kv_heads * g.head_dim)

        return self.npu.npu_fused_infer_attention_score(
            query.reshape(-1, 1, g.hidden), as_bnbsh(cache.key), as_bnbsh(cache.value), input_layout="BSH",
            num_heads=g.q_heads, num_key_value_heads=g.kv_heads, scale=g.head_dim**-0.5,
            actual_seq_lengths=[1]*len(lengths), actual_seq_lengths_kv=lengths,
            block_table=blocks, block_size=g.page_size)[0]
