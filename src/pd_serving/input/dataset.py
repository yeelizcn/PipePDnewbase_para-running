"""从 JSON/JSONL 文件读取 prefill 和 reprefill 请求数据。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ..scheduler import RequestKind
from .request_builder import RequestInput


def _parse_item(item: dict[str, Any], index: int) -> RequestInput:
    """校验单条数据并转换为 RequestInput。"""

    try:
        request_id = str(item["request_id"])
        prompt = str(item.get("prompt", ""))
        history_tokens = int(item.get("history_tokens", 0))
        arrival_time = float(item.get("arrival_time", 0.0))
        input_ref = item.get("input_ref")
        kind_value = item.get("kind")
        kind = RequestKind(kind_value) if kind_value is not None else None
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"第 {index + 1} 条数据格式错误: {item}") from exc
    if not request_id:
        raise ValueError(f"第 {index + 1} 条数据的 request_id 不能为空")
    if history_tokens < 0:
        raise ValueError(f"第 {index + 1} 条数据的 history_tokens 不能为负数")
    new_tokens = item.get("new_tokens")
    if new_tokens is not None and (type(new_tokens) is not int or new_tokens <= 0):
        raise ValueError("new_tokens 必须是正整数")
    budget = item.get("max_output_tokens")
    if budget is not None and (type(budget) is not int or budget <= 0):
        raise ValueError("max_output_tokens must be a positive integer")
    return RequestInput(
        max_output_tokens=budget,
        request_id=request_id,
        prompt=prompt,
        history_tokens=history_tokens,
        arrival_time=arrival_time,
        input_ref=str(input_ref) if input_ref is not None else None,
        kind=kind,
        new_tokens=new_tokens,
        session_id=item.get("session_id"),
        turn_index=item.get("turn_index"),
        messages=tuple(item.get("messages", ())),
        token_ids=tuple(item.get("token_ids", ())),
    )


def load_dataset(path: str | Path) -> list[RequestInput]:
    """加载 JSON 数组或 JSONL 文件。"""

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"数据集不存在: {dataset_path}")
    if dataset_path.suffix.lower() == ".jsonl":
        items: Iterable[Any] = (
            json.loads(line)
            for line in dataset_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    elif dataset_path.suffix.lower() == ".json":
        items = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError("JSON 数据集顶层必须是数组")
    else:
        raise ValueError("数据集格式只支持 .json 或 .jsonl")
    result = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"第 {index + 1} 条数据必须是对象")
        if item.get("mode") == "offline_reference_replay" or "reference_output_ids" in item:
            raise ValueError("Use --agent-reference to validate offline reference histories")
        result.append(_parse_item(item, index))
    return result
