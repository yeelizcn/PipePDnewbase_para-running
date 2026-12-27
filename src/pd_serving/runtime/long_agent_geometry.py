"""Frozen Qwen geometry derived from model JSON, never from GPU-era configs."""

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Geometry:
    hidden: int
    ff: int
    layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    vocabulary: int
    norm_eps: float
    rope_theta: float
    page_size: int = 16
    max_tokens: int = 8192
    bytes_per_element: int = 2

    @property
    def kv_bytes_per_token(self):
        return 2*self.layers*self.kv_heads*self.head_dim*self.bytes_per_element

    @property
    def pages_per_sequence(self):
        return self.max_tokens // self.page_size

    @classmethod
    def load(cls, model):
        src = json.loads((Path(model)/"config.json").read_text(encoding="utf-8"))
        if (src.get("model_type") != "qwen2" or src.get("torch_dtype") != "bfloat16"
                or src.get("hidden_act") != "silu" or src.get("tie_word_embeddings") is not False
                or src.get("rope_scaling") is not None or src.get("use_sliding_window") is not False
                or src["max_position_embeddings"] < 8192):
            raise ValueError("model does not match the frozen Qwen2 BF16 attention contract")
        args = [src[name] for name in ("hidden_size", "intermediate_size", "num_hidden_layers",
                                     "num_attention_heads", "num_key_value_heads", "vocab_size")]
        if any(type(x) is not int or x <= 0 for x in args):
            raise ValueError("invalid model dimensions")
        h, ff, layers, q, kv, vocab = args
        if h % q or q % kv or (h//q) % 2:
            raise ValueError("invalid GQA/RoPE shape")
        if (h, ff, layers, q, kv, vocab) != (5120, 13824, 48, 40, 8, 152064):
            raise ValueError("wrong frozen model geometry")
        return cls(h, ff, layers, q, kv, h//q, vocab, src["rms_norm_eps"], src["rope_theta"])
