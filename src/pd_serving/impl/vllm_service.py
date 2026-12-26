"""vLLM HTTP 控制面；张量数据面由 GroupedKVConnector 在 GPU worker 内执行。"""

from __future__ import annotations

import asyncio
import json
from urllib.request import Request as HTTPRequest, urlopen
from urllib.error import HTTPError

from .kv_transport import PROTOCOL, ready_key, error_key
from ..runtime.timeline import mark
from ..interfaces import KVBundle, KVChunk, TransferDirection


class VLLMServiceClient:
    """请求真实 vLLM 服务；token IDs 直接入模，不重复套 chat template。"""

    def __init__(self, url, config):
        self.url, self.config = url.rstrip("/"), config

    def _http(self, path, body=None):
        headers = {"Content-Type": "application/json",
                   "Authorization": "Bearer " + self.config.token()}
        request = HTTPRequest(self.url + path,
                              data=None if body is None else json.dumps(body).encode(),
                              headers=headers)
        try:
            with urlopen(request, timeout=self.config.timeout) as response:
                return json.loads(response.read())
        except HTTPError as exc:
            raise RuntimeError(f"vLLM {self.url}{path}: HTTP {exc.code}: "
                               + exc.read(4096).decode(errors="replace")) from exc

    async def check(self):
        version = await asyncio.to_thread(self._http, "/version")
        if version.get("version") != "0.11.0":
            raise RuntimeError(f"{self.url} 需要 vLLM 0.11.0")
        models = await asyncio.to_thread(self._http, "/v1/models")
        if self.config.served_model not in [x["id"] for x in models["data"]]:
            raise RuntimeError(f"{self.url} 的模型/TP/connector 配置不匹配，请使用 runtime.serve 启动")

    async def history(self, operation, payload):
        """访问经过认证的 D GPU 会话缓存接口。"""
        response = await asyncio.to_thread(self._http, "/v1/pd/history/" + operation, payload)
        return response["result"]

    async def generate(self, tokens, *, load=None, save=None, max_tokens=1, retain_history=None,
                       measurement=None):
        response = await asyncio.to_thread(self._http, "/v1/completions", {
            "model": self.config.served_model,
            "prompt": list(tokens),
            "max_tokens": max_tokens,
            "temperature": 0, "seed": 0,
            "stream": False,
            "kv_transfer_params": {"load": load, "save": save, "retain_history": retain_history,
                                   "measurement": measurement or {}},
        })
        if not response.get("choices"):
            raise RuntimeError("vLLM 未返回 choices")
        choice = response["choices"][0]
        if retain_history:
            mark(output_tokens=(response.get("usage") or {}).get("completion_tokens"),
                 finish_reason=choice.get("finish_reason"))
        return choice["text"]


def make_bundle(request, desc, groups):
    """业务层只携带数据面句柄，不从 vLLM generate 中虚构 KV 张量。"""
    chunks = tuple(KVChunk(f"group{i}", group.start, group.end,
                           desc["token_count"] - desc["token_start"], group.byte_size,
                           f'{desc["namespace"]}/group{i}')
                   for i, group in enumerate(groups))
    return KVBundle(request.request_id, chunks, desc)


class RemoteKVConnector:
    """校验生产完成；流式路径在此之前已将描述符交给逐层加载钩子。

    双向 PUT 在对应组就绪时发生，GET 可以等待尚未发布的组。
    此方法不串行复制整模型 KV。
    """

    def __init__(self, config):
        self.config, self.client = config, config.store()

    async def transfer(self, request_id, direction, kv):
        if kv.request_id != request_id:
            raise ValueError("KV bundle 请求 ID 不匹配")
        if kv.transfer_metadata is None:
            if direction != TransferDirection.D_TO_P or kv.chunks:
                raise ValueError("缺少真实 KV 传输描述符")
            return kv  # 显式 reprefill 但 H=0
        desc = kv.transfer_metadata
        if desc["fingerprint"] != self.config.fingerprint:
            raise ValueError("KV 模型指纹不一致")
        for rank in range(self.config.tp):
            ready = await asyncio.to_thread(self.client.get_json, ready_key(desc, rank))
            if ready != desc:
                raise RuntimeError("远端 KV 未完整发布或元信息错误")
        return kv

    async def check(self):
        result = await asyncio.to_thread(self.client.health)
        if result.get("protocol") != PROTOCOL:
            raise RuntimeError("KV 服务协议不匹配")

    async def fail(self, bundle, exc):
        if bundle is not None and bundle.transfer_metadata is not None:
            try:
                await asyncio.to_thread(self.client.put_json, error_key(bundle.transfer_metadata),
                                        {"message": type(exc).__name__})
            except Exception:
                # Do not replace the original failure if the store is unavailable.
                pass
