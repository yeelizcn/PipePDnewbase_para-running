"""沿用 vLLM API server，增加经过认证的 D 历史查询/分组导出接口。"""

import re

from fastapi import HTTPException, Request
from vllm.entrypoints.openai import api_server


_CONTROLS = {"export_status", "export_cancel", "export_release"}


@api_server.router.post("/v1/pd/history/{operation}")
async def history_operation(operation: str, request: Request):
    """仅暴露固定历史操作，不开放任意 worker 方法调用。"""
    if operation not in {"p_submit","p_status","p_release","describe", "export", "export_submit", "capacity", "clear", *_CONTROLS}:
        raise HTTPException(404, "未知历史缓存操作")
    body = await request.json()
    if not isinstance(body, dict):
        raise HTTPException(400, "expected an object")
    if operation=="p_submit":
        if not isinstance(body.get("rows"),list):
            raise HTTPException(400,"expected rows")
    elif operation in _CONTROLS | {"p_status","p_release"}:
        if not re.fullmatch(r"[a-f0-9]{32}", str(body.get("handle", ""))):
            raise HTTPException(400, "invalid export handle")
    elif operation not in {"capacity", "clear"}:
        if not isinstance(body.get("session_id"), str) or not body["session_id"]:
            raise HTTPException(400, "需要非空 session_id")
        if operation != "describe" and (type(body.get("turn_index")) is not int
                or body["turn_index"] <= 0 or not isinstance(body.get("descriptor"), dict)):
            raise HTTPException(400, "export 需要 turn_index 和 descriptor")
    # Engine dispatch serializes mutations on each worker. Never hold an API
    # lock across GPU, store or collective RPC waits.
    results = await api_server.engine_client(request).collective_rpc(
        method="pd_history", args=(operation, body))
    if not results or any(not item.get("ok") for item in results):
        errors = [item.get("error", "未知错误") for item in results or [] if not item.get("ok")]
        raise HTTPException(409, "D 历史 KV 不可用：" + "; ".join(errors))
    if operation in _CONTROLS:
        # Rank progress and monotonic timestamps need not be identical.
        return {"result": [item["result"] for item in results]}
    value = results[0]["result"]
    if any(item["result"] != value for item in results):
        raise HTTPException(409, "D 各 TP rank 历史状态不一致")
    return {"result": value}


def main():
    """使用 vLLM 0.11.0 官方参数解析和服务生命周期。"""
    import uvloop
    api_server.cli_env_setup()
    parser = api_server.FlexibleArgumentParser(description="vLLM P/D 与 GPU 会话缓存服务")
    args = api_server.make_arg_parser(parser).parse_args()
    api_server.validate_parsed_serve_args(args)
    uvloop.run(api_server.run_server(args))


if __name__ == "__main__":
    main()
