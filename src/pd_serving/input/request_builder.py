"""把 API 层输入转换为调度器 Request。"""

from dataclasses import dataclass

from ..scheduler import Request, RequestKind


@dataclass(frozen=True, slots=True)
class RequestInput:
    """输入层使用的轻量请求结构，不携带实际 token 张量。"""

    request_id: str
    prompt: str
    history_tokens: int = 0
    arrival_time: float = 0.0
    input_ref: str | None = None
    kind: RequestKind | None = None
    new_tokens: int | None = None
    session_id: str | None = None
    turn_index: int | None = None
    messages: tuple[dict[str, str], ...] = ()
    token_ids: tuple[int, ...] = ()
    max_output_tokens: int | None = None


def build_request(data: RequestInput, new_tokens: int) -> Request:
    """根据输入内容构造 prefill/re-prefill 请求。"""

    # 数据集显式给出 kind 时优先使用，避免 history_tokens=0 的特殊请求被误分类。
    kind = data.kind or (
        RequestKind.REPREFILL if data.history_tokens else RequestKind.PREFILL
    )
    return Request(
        request_id=data.request_id,
        kind=kind,
        new_tokens=new_tokens,
        history_tokens=data.history_tokens,
        arrival_time=data.arrival_time,
        input_ref=data.input_ref or data.request_id,
        prompt=data.prompt,
        token_ids=data.token_ids,
        session_id=data.session_id,
        turn_index=data.turn_index,
        max_output_tokens=data.max_output_tokens,
    )
