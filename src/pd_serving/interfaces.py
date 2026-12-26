"""P/D 集群与 vLLM worker 之间的数据流协议。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace, field
from enum import StrEnum
from typing import Protocol

from .scheduler import Request, RequestKind


class TransferDirection(StrEnum):
    """KV Cache 的传输方向。"""

    D_TO_P = "d_to_p"
    P_TO_D = "p_to_d"


@dataclass(frozen=True, slots=True)
class KVChunk:
    """描述一个 Transformer 层范围的 KV 数据块。"""

    chunk_id: str
    layer_start: int
    layer_end: int
    token_count: int
    byte_size: int
    payload_ref: str


@dataclass(frozen=True, slots=True)
class KVBundle:
    """描述一个请求的一组 KV 数据块。"""

    request_id: str
    chunks: tuple[KVChunk, ...]
    transfer_metadata: dict | None = None


@dataclass(frozen=True, slots=True)
class PrefillOutput:
    """保存 P 集群 prefill 结果。"""

    request_id: str
    kv: KVBundle
    output_ref: str | None = None
    decoded_text: str | None = None
    decode_task: asyncio.Task | None = field(default=None, repr=False, compare=False)


class PClusterWorker(Protocol):
    """P 集群 worker 的最小执行协议。"""

    async def execute_prefill(self, request: Request, history_kv: KVBundle | None) -> PrefillOutput: ...


class DClusterEndpoint(Protocol):
    """D 集群的历史 KV 和 decode 入队协议。"""

    async def export_history_kv(self, request: Request) -> KVBundle: ...
    async def enqueue_decode(self, request: Request, kv: KVBundle) -> str | None: ...


class DHistoryKVProvider(Protocol):
    """读取 D 中已经存在的会话历史，并按 request.layer_plan 导出。

    实现必须校验会话和 token 前缀；缓存缺失时抛错，不能调用模型重建历史。
    导出对象的存续及回收由 provider 管理，调用方不拥有历史缓存。
    当前实现保留 D 的 GPU 页，并按会话 LRU 淘汰。
    """

    async def export_existing(self, request: Request) -> KVBundle: ...


class KVConnector(Protocol):
    """P/D 之间的 KV 传输协议。"""

    async def transfer(self, request_id: str, direction: TransferDirection, kv: KVBundle) -> KVBundle: ...


async def execute_pd_flow(request: Request, p_worker: PClusterWorker, d_cluster: DClusterEndpoint, connector: KVConnector) -> PrefillOutput:
    """执行一次 D→P（仅 re-prefill）、P 计算、P→D 的完整流程。"""
    output = await execute_p_stage(request, p_worker, d_cluster, connector)
    return await execute_d_stage(request, output, d_cluster)


async def execute_p_stage(request: Request, p_worker: PClusterWorker, d_cluster: DClusterEndpoint, connector: KVConnector) -> PrefillOutput:
    """直到 P 计算和必要传输完成；返回后该 P 副本可取下一个任务。"""

    if (hasattr(p_worker, "prepare_prefill")
            and hasattr(d_cluster, "prepare_history_kv")):
        return await _execute_streaming_p_stage(request, p_worker, d_cluster, connector)
    history_kv = None
    if request.kind == RequestKind.REPREFILL:
        history_kv = await connector.transfer(
            request.request_id, TransferDirection.D_TO_P,
            await d_cluster.export_history_kv(request),
        )
    output = await p_worker.execute_prefill(request, history_kv)
    if output.request_id != request.request_id or output.kv.request_id != request.request_id:
        raise ValueError("P worker returned output for a different request")
    kv_at_d = await connector.transfer(request.request_id, TransferDirection.P_TO_D, output.kv)
    return replace(output, kv=kv_at_d)


async def execute_d_stage(request: Request, output: PrefillOutput, d_cluster: DClusterEndpoint) -> PrefillOutput:
    """D decode 独立完成，避免占用已经空闲的 P 调度槽。"""
    if output.decode_task is not None:
        try:
            decoded = await asyncio.shield(output.decode_task)
        finally:
            # Cancelling an HTTP await cannot stop the remote GPU operation.
            # Drain before deleting objects that it may still read or publish.
            await asyncio.gather(output.decode_task, return_exceptions=True)
            await d_cluster.release_pipeline(request, output.kv)
        return replace(output, decoded_text=decoded, decode_task=None)
    decoded = await d_cluster.enqueue_decode(request, output.kv)
    return replace(output, decoded_text=decoded)


async def _execute_streaming_p_stage(request, worker, d_cluster, connector):
    """Advertise immutable handles early; own and drain every remote operation."""
    try:
        history = (d_cluster.prepare_history_kv(request)
                   if request.kind == RequestKind.REPREFILL else None)
        target = worker.prepare_prefill(request)
    except BaseException:
        # prepare_history_kv 可能已经登记导出 namespace，尚无生产任务可接管清理。
        await d_cluster.release_pipeline(request, None)
        raise

    async def guarded(operation):
        try:
            return await operation
        except BaseException as exc:
            await connector.fail(history, exc)
            await connector.fail(target, exc)
            raise

    async def export():
        if history is not None:
            await d_cluster.export_prepared_history(request, history)
            await connector.transfer(request.request_id, TransferDirection.D_TO_P, history)

    exporting = asyncio.create_task(guarded(export()))
    producing = asyncio.create_task(guarded(worker.execute_prepared_prefill(request, history, target)))

    async def decode():
        # This request still requires a successful export. Unrelated sessions
        # may already be decoding on the same replica.
        await asyncio.shield(exporting)
        return await d_cluster.enqueue_streaming_decode(request, target)

    decoding = asyncio.create_task(guarded(decode()))
    try:
        output = await asyncio.shield(producing)
        await asyncio.shield(exporting)
        if output.request_id != request.request_id or output.kv != target:
            raise ValueError("P returned a different prepared KV bundle")
        await connector.transfer(request.request_id, TransferDirection.P_TO_D, target)
        return replace(output, decode_task=decoding)
    except BaseException as exc:
        # Only the handle-based provider supports explicit cancel + remote drain.
        if getattr(d_cluster, "can_cancel_export", False) and not exporting.done():
            exporting.cancel()
        await connector.fail(history, exc)
        await connector.fail(target, exc)
        await asyncio.gather(exporting, producing, decoding, return_exceptions=True)
        await d_cluster.release_pipeline(request, target)
        raise
