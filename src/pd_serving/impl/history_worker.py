"""vLLM GPU worker 扩展：将受限历史操作转交给当前 KV connector。"""


class HistoryWorkerExtension:
    """通过 collective_rpc 在所有 TP rank 上执行相同的会话访问。"""

    def pd_history(self, operation, payload):
        """错误以结构化结果返回，避免单 rank 异常破坏多 rank RPC。"""
        from vllm.distributed.kv_transfer import get_kv_transfer_group
        try:
            group = get_kv_transfer_group()
            if operation in {"p_submit","p_status","p_release"}:
                from .forward_pool import ForwardPool
                if group.adapter is None:
                    group.adapter = ForwardPool(self, group)
                if operation=="p_submit":
                    result = group.adapter.submit(payload["rows"])
                else:
                    result = group.adapter.status(payload["handle"],operation=="p_release")
            else:
                result = group.history_rpc(operation, payload)
            return {"ok": True, "result": result}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
