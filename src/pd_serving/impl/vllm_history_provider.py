"""读取 D 已保留的显存历史；只在导出时创建临时网络传输对象。"""

import asyncio
import time
from uuid import uuid4

from ..runtime.timeline import identity, mark
from .kv_transport import descriptor
from .vllm_service import VLLMServiceClient, make_bundle


class VLLMGPUHistoryProvider:
    """根据会话与精确历史前缀调用 D worker 按本任务层组导出。"""

    def __init__(self, config, endpoint=None):
        self.config = config
        endpoint = endpoint or config.data["d_endpoints"][0]
        self.endpoint = endpoint
        self.client = VLLMServiceClient(endpoint["url"], config)
        self.exported = {}
        self.active = set()

    async def check_existing(self, request):
        """整批调度前检查历史存在，不触发分组、KV 复制或模型计算。"""
        if not request.session_id or type(request.turn_index) is not int:
            raise ValueError("真实会话需要 session_id 和整数 turn_index")
        versions = await self.client.history("describe", {"session_id": request.session_id})
        n = request.history_tokens
        if not any(v["turn_index"] == request.turn_index - 1 and n <= v["computed_tokens"]
                   and tuple(v["token_ids"][:n]) == request.token_ids[:n] for v in versions):
            raise ValueError(f"{request.request_id}: D 没有匹配的已计算历史；检查 token 前缀、轮次和 H")

    async def export_existing(self, request):
        bundle = self.prepare_export(request)
        await self.export_prepared(request, bundle)
        return bundle

    def prepare_export(self, request):
        """GPU 页直接分组导出；缓存缺失或身份不一致时传播错误。"""
        groups = request.layer_plan.d_to_p
        desc = descriptor(uuid4().hex, request.token_ids[:request.history_tokens],
                          [(group.start, group.end) for group in groups],
                          self.config.fingerprint, self.config.tp)
        desc["group_bytes"] = [group.byte_size for group in groups]
        self.exported[request.request_id] = desc["namespace"]
        return make_bundle(request, desc, groups)

    async def export_prepared(self, request, bundle):
        desc = bundle.transfer_metadata
        body = {"session_id": request.session_id, "turn_index": request.turn_index,
                "descriptor": desc, "measurement": identity(self.config, request)}
        mark(export_requested_ns=time.monotonic_ns(), history_namespace=desc["namespace"],
             history_groups=len(desc["ranges"]))
        if self.config.data.get("history_export_mode", "async") == "locked":
            if await self.client.history("export", body) != desc:
                raise ValueError("D 导出的描述符与任务要求不一致")
            mark(export_finished_ns=time.monotonic_ns())
            return

        handle = desc["namespace"]
        self.active.add(handle)
        completed = False
        submit = asyncio.create_task(self.client.history("export_submit", body))
        try:
            # Cancellation must not overtake a still-running submission.
            if await asyncio.shield(submit) != handle:
                raise ValueError("incorrect history export handle")
            mark(export_ack_ns=time.monotonic_ns())
            async with asyncio.timeout(self.config.timeout):
                while True:
                    ranks = await self._control("export_status", handle)
                    for rank in ranks:
                        if rank["state"] not in {"pending", "done"}:
                            raise RuntimeError(rank.get("error") or "history export failed")
                    if all(r["state"] == "done" for r in ranks):
                        break
                    await asyncio.sleep(0.005)
            for rank in ranks:
                if [(g["group"], g["bytes"]) for g in rank["groups"]] != list(enumerate(desc["group_bytes"])):
                    raise ValueError("incorrect history group coverage or byte count")
            completed = True
            mark(export_submitted_ns=max(r["submitted_ns"] for r in ranks),
                 history_first_published_ns=max(r["groups"][0]["published_ns"] for r in ranks),
                 export_gpu_read_ns=max(r["groups"][-1]["gpu_read_ns"] for r in ranks),
                 export_finished_ns=max(r["done_ns"] for r in ranks), export_ranks=ranks)
        finally:
            await asyncio.gather(submit, return_exceptions=True)
            await self._drain(handle, completed=completed)

    async def _control(self, operation, handle):
        ranks = await self.client.history(operation, {"handle": handle})
        if len(ranks) != self.config.tp or any(r["handle"] != handle for r in ranks):
            raise RuntimeError("incomplete history RPC response")
        return ranks

    async def _drain(self, handle, *, completed=False):
        if handle not in self.active:
            return
        async with asyncio.timeout(self.config.timeout + 1):
            if not completed:
                while any(r["state"] == "pending" for r in await self._control("export_cancel", handle)):
                    await asyncio.sleep(0.01)
            await self._control("export_release", handle)
        self.active.remove(handle)

    async def release_export(self, request_id):
        """P/D 请求完成后只删除传输副本，保留 D GPU 历史本体。"""
        namespace = self.exported.get(request_id)
        if namespace:
            await self._drain(namespace)
            await asyncio.to_thread(self.config.store().delete, namespace)
            del self.exported[request_id]
