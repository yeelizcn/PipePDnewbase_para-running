"""D data-parallel replica pool: one complete model per replica GPU group."""

from __future__ import annotations

import asyncio
import hashlib
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass

from ..interfaces import DHistoryKVProvider, KVBundle
from ..runtime.timeline import identity, mark
from .kv_transport import PROTOCOL, token_digest
from .vllm_history_provider import VLLMGPUHistoryProvider
from .vllm_service import VLLMServiceClient


@dataclass
class _DReplica:
    """Control-plane state for one D vLLM process and its GPU history."""

    endpoint: dict
    client: VLLMServiceClient
    history_provider: DHistoryKVProvider
    lock: asyncio.BoundedSemaphore


class VLLMDClusterEndpoint:
    """Route sessions to independent D replicas with per-replica concurrency.

    Each replica owns a complete model and its GPU-resident history. A stable
    session hash keeps later re-prefill requests on the same replica, while
    different sessions can decode concurrently on different GPUs.
    """

    def __init__(self, pd_config, history_provider: DHistoryKVProvider | None = None):
        self.config = pd_config
        self.slots = getattr(pd_config,"limits",{}).get("decode_slots",1)
        self.sessions = {}
        endpoints = pd_config.data["d_endpoints"]
        self.store = pd_config.store()
        self.replicas = []
        for index, endpoint in enumerate(endpoints):
            provider = (history_provider if index == 0 and len(endpoints) == 1
                        and history_provider is not None
                        else VLLMGPUHistoryProvider(pd_config, endpoint))
            self.replicas.append(_DReplica(
                endpoint=endpoint,
                client=VLLMServiceClient(endpoint["url"], pd_config),
                history_provider=provider,
                lock=asyncio.BoundedSemaphore(self.slots),
            ))
        # Compatibility for callers that inspect the old single-endpoint fields.
        self.can_cancel_export = (history_provider is None and
                                  pd_config.data.get("history_export_mode", "async") == "async")
        self.client = self.replicas[0].client
        self.history_provider = self.replicas[0].history_provider

    def _replica(self, request) -> _DReplica:
        """Select a stable replica using session identity, never request order."""
        identity = request.session_id
        if not identity:
            raise ValueError("D data-parallel routing requires a non-empty session_id")
        return self.replicas[self.replica_index(identity)]

    def replica_index(self, session_id):
        """公开稳定路由编号，供工作负载准备与实验记录使用。"""
        digest = hashlib.sha256(session_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") % len(self.replicas)

    async def check(self):
        """Check every D replica before accepting a batch."""
        await asyncio.gather(*(replica.client.check() for replica in self.replicas))

    async def check_existing(self, request):
        """Check history on the same replica that will serve this session."""
        replica = self._replica(request)
        await replica.history_provider.check_existing(request)

    async def describe_history(self, request):
        """返回该会话真实输出 token 与已计算长度，供下一轮输入构造。"""
        return await self._replica(request).client.history(
            "describe", {"session_id": request.session_id})

    async def history_capacities(self):
        """查询各副本实际 GPU 历史页预算，而非假设配置预算全部可用。"""
        return await asyncio.gather(*(replica.client.history("capacity", {})
                                      for replica in self.replicas))

    @asynccontextmanager
    async def _export_access(self, replica):
        if self.config.data.get("history_export_mode", "async") == "locked":
            mark(export_lock_requested_ns=time.monotonic_ns())
            async with replica.lock:
                mark(export_lock_acquired_ns=time.monotonic_ns())
                yield
        else:
            yield

    @asynccontextmanager
    async def reference_window(self, requests):
        """Own only histories prepared on initially empty, dedicated D replicas."""
        histories = [r for r in requests if r.history_tokens]
        if not self.config.data.get("prepare_reference_history", False):
            for request in histories:
                await self.check_existing(request)
            yield
            return

        capacities = await self.history_capacities()
        required = [0] * len(capacities)
        seen = set()
        for request in histories:
            key = (request.session_id, request.turn_index - 1)
            if key in seen or key[1] < 0 or request.history_tokens % self.config.block:
                raise ValueError("参考历史需要唯一的前一轮版本和完整页")
            seen.add(key)
            required[self.replica_index(request.session_id)] += request.history_tokens // self.config.block
        for capacity, pages in zip(capacities, required):
            if capacity["used_blocks"] or capacity["block_size"] != self.config.block:
                raise ValueError("自动构建参考历史需要专用空缓存，且两端页大小一致")
            if pages > capacity["max_blocks"]:
                raise ValueError("本窗参考历史超过 D 页预算")
        try:
            for request in histories:
                replica = self._replica(request)
                async with replica.lock:
                    await replica.client.generate(
                        request.token_ids[:request.history_tokens], max_tokens=1,
                        retain_history={"session_id": request.session_id,
                                        "turn_index": request.turn_index - 1})
            for request in histories:
                await self.check_existing(request)
            yield
        finally:
            await self.clear_reference_history()

    async def clear_reference_history(self):
        for replica in self.replicas:
            async with replica.lock:
                result = await replica.client.history("clear", {})
                if result["used_blocks"]:
                    raise RuntimeError("D history not empty")

    async def export_history_kv(self, request):
        if request.layer_plan is None:
            raise ValueError("D 导出前必须已在入口完成分组")
        if not request.history_tokens:
            return KVBundle(request.request_id, ())
        if not request.token_ids:
            raise ValueError("缺少精确 token IDs")
        groups = request.layer_plan.d_to_p
        if not groups:
            raise ValueError("reprefill 缺少 D→P 层分组")
        replica = self._replica(request)
        async with self._export_access(replica):
            bundle = await replica.history_provider.export_existing(request)
        self._validate_history(request, bundle)
        return bundle

    def prepare_history_kv(self, request):
        if request.layer_plan is None:
            raise ValueError("D 导出前必须已在入口完成分组")
        if not request.history_tokens:
            return KVBundle(request.request_id, ())
        if not request.token_ids or not request.layer_plan.d_to_p:
            raise ValueError("D 历史导出需要精确 token IDs 和入口 D→P 分组")
        bundle = self._replica(request).history_provider.prepare_export(request)
        self._validate_history(request, bundle)
        return bundle

    async def export_prepared_history(self, request, bundle):
        if bundle.transfer_metadata is None:
            return
        replica = self._replica(request)
        async with self._export_access(replica):
            await replica.history_provider.export_prepared(request, bundle)

    def _validate_history(self, request, bundle):
        groups = request.layer_plan.d_to_p
        desc = bundle.transfer_metadata
        if bundle.request_id != request.request_id or not isinstance(desc, dict):
            raise ValueError("D 历史 KV 返回的请求 ID 或描述符不合法")
        if (desc.get("protocol") != PROTOCOL
                or desc.get("fingerprint") != self.config.fingerprint
                or desc.get("tp_size") != self.config.tp
                or desc.get("token_count") != request.history_tokens
                or desc.get("token_digest") != token_digest(request.token_ids[:request.history_tokens])):
            raise ValueError("D 历史 KV 与本次请求的模型、TP 或 token 前缀不一致")
        if desc.get("ranges") != [[group.start, group.end] for group in groups]:
            raise ValueError("D 导出的历史 KV 分组与本任务分组不一致")
        return bundle

    @asynccontextmanager
    async def _admit(self, replica, session):
        # Never occupy an active sequence while queued behind the same session.
        lock = self.sessions.setdefault(session, asyncio.Lock())
        async with lock, replica.lock:
            yield

    async def enqueue_decode(self, request, kv, *, cleanup=True):
        if kv.transfer_metadata is None:
            raise ValueError("D decode 必须接收真实 KV 描述符")
        if not request.session_id or type(request.turn_index) is not int or request.turn_index < 0:
            raise ValueError("D 保存会话需要非空 session_id 和非负整数 turn_index")
        replica = self._replica(request)
        # One lane per session, bounded by the replica admission semaphore.
        mark(decode_lock_requested_ns=time.monotonic_ns(), d_replica=replica.endpoint["url"])
        async with self._admit(replica, request.session_id):
            mark(decode_lock_acquired_ns=time.monotonic_ns())
            text = await replica.client.generate(
                request.token_ids, load=kv.transfer_metadata,
                max_tokens=getattr(request, "max_output_tokens", None) or self.config.max_output_tokens,
                retain_history={"session_id": request.session_id,
                                "turn_index": request.turn_index},
                measurement={**identity(self.config, request),
                             "read_only_history": self.config.data.get("read_only_history", False),
                             "d_replica": replica.endpoint["url"]},
            )
            mark(response_complete_ns=time.monotonic_ns())
        if cleanup:
            await self.release_pipeline(request, kv)
        return text

    async def enqueue_streaming_decode(self, request, kv):
        return await self.enqueue_decode(request, kv, cleanup=False)

    async def release_pipeline(self, request, kv):
        # Called only after both producers and the consumer have drained.
        replica = self._replica(request)
        try:
            if kv is not None and kv.transfer_metadata is not None:
                await asyncio.to_thread(self.store.delete, kv.transfer_metadata["namespace"])
        finally:
            # P→D 删除失败也必须尝试清理 D→P 临时副本；不触碰保留的 GPU 页。
            if isinstance(replica.history_provider, VLLMGPUHistoryProvider):
                await replica.history_provider.release_export(request.request_id)
