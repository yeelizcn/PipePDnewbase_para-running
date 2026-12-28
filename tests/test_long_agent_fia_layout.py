"""CPU regression for PipePD's token-major KV to FIA V3 BnBsH boundary."""
from types import SimpleNamespace
from unittest.mock import Mock

import unittest

from pd_serving.impl.long_agent_qwen_npu import KV, QwenKernels


class TestFiaLayout(unittest.TestCase):
    def test_rank_three_is_zero_copy_and_preserves_slot_order(self):
        try:
            import torch
        except ImportError:
            self.skipTest('CPU torch is not installed')
        g = SimpleNamespace(page_size=16, kv_heads=8, head_dim=128, q_heads=40, hidden=5120)
        kernel = object.__new__(QwenKernels)
        kernel.g = g
        kernel.npu = Mock()
        raw = torch.arange(3 * 16 * 8 * 128).view(3, 16, 8, 128)
        key, value = raw.clone(), -raw
        query = torch.zeros(2, 40, 128)
        table = torch.tensor([[2, 0], [1, 0]], dtype=torch.int32)
        lengths = [17, 15]
        expected = object()

        def fia(q, k, v, **kwargs):
            assert q.shape == (2, 1, 5120)
            assert k.shape == v.shape == (3, 16, 1024)
            assert k.is_contiguous() and v.is_contiguous()
            assert k.data_ptr() == key.data_ptr() and v.data_ptr() == value.data_ptr()
            assert kwargs == dict(input_layout="BSH", num_heads=40, num_key_value_heads=8,
                                  scale=128**-0.5, actual_seq_lengths=[1, 1],
                                  actual_seq_lengths_kv=lengths, block_table=table, block_size=16)
            for tkn, page, slot in [(15, 2, 15), (16, 0, 0), (0, 1, 0)]:
                member = 0 if page != 1 else 1
                assert table[member, tkn // 16].item() == page
                assert torch.equal(k[page, slot].view(8, 128), key[page, slot])
                assert torch.equal(v[page, slot].view(8, 128), value[page, slot])
            return (expected, None)

        kernel.npu.npu_fused_infer_attention_score.side_effect = fia
        assert kernel.paged(query, KV(key, value), table, lengths) is expected
        with self.assertRaisesRegex(ValueError, "contiguous PipePD paged KV"):
            kernel.paged(query, KV(key.transpose(1, 2), value), table, lengths)
        with self.assertRaisesRegex(ValueError, "contiguous PipePD paged KV"):
            kernel.paged(query, KV(key[:, :, :, ::2], value), table, lengths)
        kernel.npu.npu_fused_infer_attention_score.assert_called_once()
        # All inference/migration callers keep the pre-existing slot storage.
        key.view(-1, 8, 128)[32, 2, 9] = -314
        sent_key = kernel.npu.npu_fused_infer_attention_score.call_args.args[1]
        assert sent_key[2, 0, 2 * 128 + 9].item() == -314
