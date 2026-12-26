"""将 WildChat 对话转换为 Qwen 格式的离线 prefill/re-prefill 工作负载。"""

from itertools import islice
from typing import Iterable

from ..scheduler import RequestKind
from .request_builder import RequestInput

DATASET_ID = "allenai/WildChat-1M"


def convert_conversations(
    rows: Iterable[dict], tokenizer, *, max_prompt_tokens: int = 8192,
) -> list[RequestInput]:
    """每个 user 消息产生一个任务；只使用它之前的历史，不泄漏未来回答。

    prompt 是带 Qwen chat template 的完整前缀。H 是上一轮回答结束后的
    历史 token 数，L 是当前完整前缀相对历史前缀新增的 token 数。
    超长对话在越界轮次截断，避免将缺失上一轮的任务当作连续会话。
    """
    if max_prompt_tokens <= 0:
        raise ValueError("max_prompt_tokens 必须大于 0")
    records = []
    for row_index, row in enumerate(rows):
        conversation = row.get("conversation")
        if not isinstance(conversation, list) or not conversation:
            raise ValueError(f"第 {row_index + 1} 段对话缺少 conversation 列表")
        session = f"wildchat-{row_index}-{row.get('conversation_hash') or 'conversation'}"
        history = []
        turn = 0
        for message in conversation:
            if not isinstance(message, dict):
                raise ValueError(f"{session}: 消息必须是对象")
            role, content = message.get("role"), message.get("content")
            if role not in {"system", "user", "assistant"} or not isinstance(content, str):
                raise ValueError(f"{session}: 无效 role/content")
            previous_role = history[-1]["role"] if history else None
            if role == "system" and history:
                raise ValueError(f"{session}: system 只能在开头")
            if role == "assistant" and previous_role != "user":
                raise ValueError(f"{session}: assistant 前必须是 user")
            if role == "user" and previous_role not in {None, "system", "assistant"}:
                raise ValueError(f"{session}: user 前必须是已完成的历史轮次")
            current = history + [{"role": role, "content": content}]
            if role == "user":
                prompt = tokenizer.apply_chat_template(
                    current, tokenize=False, add_generation_prompt=True,
                )
                full_ids = tokenizer.encode(prompt, add_special_tokens=False)
                if len(full_ids) > max_prompt_tokens:
                    break
                history_ids = []
                if turn:
                    historical_prompt = tokenizer.apply_chat_template(
                        history, tokenize=False, add_generation_prompt=False,
                    )
                    history_ids = tokenizer.encode(historical_prompt, add_special_tokens=False)
                    if full_ids[:len(history_ids)] != history_ids:
                        raise ValueError("chat template 的历史 token 不是当前输入的前缀，无法复用 KV")
                new_tokens = len(full_ids) - len(history_ids)
                if new_tokens <= 0:
                    raise ValueError("本轮没有新增 token")
                records.append(RequestInput(
                    request_id=f"{session}-turn-{turn}", prompt=prompt,
                    history_tokens=len(history_ids), arrival_time=0.0,
                    kind=RequestKind.PREFILL if turn == 0 else RequestKind.REPREFILL,
                    new_tokens=new_tokens, session_id=session, turn_index=turn,
                    messages=tuple(current),
                    token_ids=tuple(full_ids),
                ))
                turn += 1
            history = current
    return records


def load_wildchat(
    model_name: str = "Qwen/Qwen2.5-7B-Instruct", *, limit: int = 100,
    split: str = "train", revision: str = "main", model_revision: str = "main",
    cache_dir: str | None = None, max_prompt_tokens: int = 8192,
) -> list[RequestInput]:
    """流式读取前 limit 段对话，仅下载 tokenizer，不加载模型权重。"""
    if limit <= 0:
        raise ValueError("limit 必须大于 0")
    try:
        from datasets import load_dataset as hf_load_dataset
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError('请先执行 python -m pip install -e ".[data]"') from exc
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, revision=model_revision, cache_dir=cache_dir, trust_remote_code=False,
    )
    rows = hf_load_dataset(
        DATASET_ID, split=split, revision=revision, streaming=True, cache_dir=cache_dir,
    )
    return convert_conversations(
        islice(rows, limit), tokenizer, max_prompt_tokens=max_prompt_tokens,
    )
