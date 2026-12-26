"""离线验证多轮拆分、历史边界和流式读取数量，不下载权重。"""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pd_serving import CostModel, RequestKind
from pd_serving.input import load_dataset
from pd_serving.input.wildchat import convert_conversations, load_wildchat
from pd_serving.runtime import PDServingEngine, run_dataset
from tests.fake_impl import FakeConnector, FakeDEndpoint, FakePWorker


class TestTokenizer:
    """可精确检查前缀的测试 tokenizer，不能代替真实 Qwen 分词器。"""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return ''.join(f'<{m["role"]}>{m["content"]};' for m in messages) + (
            '<assistant>' if add_generation_prompt else ''
        )

    def encode(self, text, *, add_special_tokens):
        return list(text.encode('utf-8'))


def conversation():
    return {"conversation_hash": "sample", "conversation": [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "historical answer"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": "future answer"},
    ]}


class WildChatTests(unittest.IsolatedAsyncioTestCase):
    def test_turns_history_and_no_future_answer(self):
        records = convert_conversations([conversation()], TestTokenizer())
        first, later = records
        self.assertEqual(first.kind, RequestKind.PREFILL)
        self.assertEqual(first.history_tokens, 0)
        self.assertEqual(later.kind, RequestKind.REPREFILL)
        self.assertEqual(first.session_id, later.session_id)
        self.assertEqual(later.turn_index, 1)
        self.assertIn('historical answer', later.prompt)
        self.assertNotIn('future answer', later.prompt)
        self.assertNotIn('historical answer', first.prompt)
        self.assertEqual(later.new_tokens + later.history_tokens, len(later.prompt.encode()))
        self.assertEqual(later.arrival_time, 0.0)

    def test_streaming_is_bounded(self):
        tokenizer_factory = Mock(return_value=TestTokenizer())
        def rows():
            yield conversation()
            raise AssertionError("读取超过 limit")
        loader = Mock(return_value=rows())
        with patch.dict('sys.modules', {
            'datasets': SimpleNamespace(load_dataset=loader),
            'transformers': SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=tokenizer_factory)),
        }):
            records = load_wildchat(limit=1)
        self.assertEqual(len(records), 2)
        self.assertTrue(loader.call_args.kwargs['streaming'])
        self.assertEqual(loader.call_args.args, ('allenai/WildChat-1M',))

    def test_jsonl_roundtrip_preserves_measured_counts(self):
        records = convert_conversations([conversation()], TestTokenizer())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.jsonl'
            path.write_text('\n'.join(json.dumps(asdict(r)) for r in records), encoding='utf-8')
            self.assertEqual(load_dataset(path), records)

    def test_length_limit_and_malformed_roles(self):
        self.assertEqual(convert_conversations([conversation()], TestTokenizer(), max_prompt_tokens=1), [])
        with self.assertRaises(ValueError):
            convert_conversations([{'conversation': [{'role': 'assistant', 'content': 'orphan'}]}], TestTokenizer())

    async def test_actual_counts_change_sjf_order(self):
        rows = [{'conversation': [{'role': 'user', 'content': text}]} for text in ['long' * 50, 'short']]
        records = convert_conversations(rows, TestTokenizer())
        engine = PDServingEngine(CostModel(2, 4, .01, .1, .001, .02), FakePWorker(), FakeDEndpoint(), FakeConnector(), 5)
        result = await run_dataset(engine, records, new_tokens=999, p_gpu_count=1)
        self.assertEqual([r.request_id for r in result.completed], [records[1].request_id, records[0].request_id])

    async def test_explicit_kind_controls_queue(self):
        from pd_serving.input import RequestInput
        engine = PDServingEngine(CostModel(2, 4, .01, .1, .001, .02), FakePWorker(), FakeDEndpoint(), FakeConnector(), 5)
        engine.submit(RequestInput('r', 'x', kind=RequestKind.REPREFILL), 1)
        self.assertEqual(len(engine.prefill_queue), 0)
        self.assertEqual(len(engine.reprefill_queue), 1)
