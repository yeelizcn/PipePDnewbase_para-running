"""P vLLM 服务适配器：请求真实 prefill，并由层组 connector 异步导出 KV。"""

from dataclasses import dataclass
from uuid import uuid4

from ..runtime.timeline import identity
from ..interfaces import PrefillOutput
from .kv_transport import descriptor
from .vllm_service import VLLMServiceClient, make_bundle


@dataclass(frozen=True)
class VLLMPWorkerConfig:
    """一个真实 P 副本的地址和独占 GPU 组，PDConfig 保存全局协议参数。"""
    endpoint: str
    gpu_ids: tuple[int, ...]


class VLLMPClusterWorker:
    """P 控制面代理；KV 导出由远端 paged KV 写入就绪钩子触发。"""

    def __init__(self, config: VLLMPWorkerConfig, pd_config):
        self.config, self.pd_config = config, pd_config
        self.client = VLLMServiceClient(config.endpoint, pd_config)

    async def execute_prefill(self, request, history_kv):
        return await self.execute_prepared_prefill(request, history_kv, self.prepare_prefill(request))

    def prepare_prefill(self, request):
        if (request.layer_plan is None or not request.layer_plan.p_to_d
                or not request.token_ids):
            raise ValueError("P 执行前必须完成 tokenization 和入口分组")
        groups = request.layer_plan.p_to_d
        target = descriptor(uuid4().hex, request.token_ids,
                            [(g.start, g.end) for g in groups],
                            self.pd_config.fingerprint, self.pd_config.tp,
                            token_start=request.history_tokens,
                            history_identity=({"session_id": request.session_id,
                                               "turn_index": request.turn_index}
                                              if request.history_tokens else None))
        return make_bundle(request, target, groups)

    async def execute_prepared_prefill(self, request, history_kv, bundle):
        source = history_kv.transfer_metadata if history_kv else None
        target = bundle.transfer_metadata
        # vLLM completion 需要生成至少 1 token 才能产出响应；该 token 丢弃，
        # D 端重算最后一个不完整页后生成实际回答，生成长度不再误用 new_tokens。
        await self.client.generate(request.token_ids, load=source, save=target, max_tokens=1,
                                   measurement={**identity(self.pd_config, request),
                                                "requested_L": request.new_tokens,
                                                "requested_H": request.history_tokens})
        return PrefillOutput(request.request_id, bundle)


async def create_vllm_p_worker(config: VLLMPWorkerConfig, pd_config):
    """连接已经按指定 GPU 组启动的 P 服务，并检查模型身份。"""
    worker = VLLMPClusterWorker(config, pd_config)
    await worker.client.check()
    return worker
