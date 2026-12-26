"""运行时引擎测试用的 P/D 假实现。"""

from pd_serving.interfaces import KVBundle, KVChunk, PrefillOutput, TransferDirection


def make_bundle(request_id: str, ref: str) -> KVBundle:
    """创建最小可用 KV bundle。"""

    return KVBundle(request_id, (KVChunk("layer-0", 0, 1, 1, 1, ref),))


class FakePWorker:
    async def execute_prefill(self, request, history_kv):
        return PrefillOutput(request.request_id, make_bundle(request.request_id, "p"))


class FakeDEndpoint:
    def __init__(self):
        self.enqueued = []

    async def export_history_kv(self, request):
        return make_bundle(request.request_id, "history")

    async def enqueue_decode(self, request, kv):
        self.enqueued.append((request.request_id, kv))


class FakeConnector:
    def __init__(self):
        self.directions = []

    async def transfer(self, request_id, direction, kv):
        self.directions.append(direction)
        return kv
