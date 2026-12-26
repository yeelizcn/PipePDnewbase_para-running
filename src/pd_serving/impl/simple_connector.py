"""用于开发和测试的内存 KV connector。"""

from ..interfaces import KVBundle, KVConnector, TransferDirection


class InMemoryKVConnector:
    """不复制 payload，只记录方向并返回目标侧引用的简易 connector。"""

    def __init__(self) -> None:
        self.transfers: list[tuple[str, TransferDirection, KVBundle]] = []

    async def transfer(self, request_id: str, direction: TransferDirection, kv: KVBundle) -> KVBundle:
        """记录一次传输；生产环境替换为 NCCL/RDMA/vLLM connector。"""

        if kv.request_id != request_id:
            raise ValueError("KV bundle belongs to another request")
        self.transfers.append((request_id, direction, kv))
        return kv
