"""P/D 两侧共享开源模型参数的 vLLM 加载辅助类。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class VLLMModelConfig:
    """描述 P 或 D 侧 vLLM engine 使用的同一模型配置。"""

    model_name: str
    tensor_parallel_size: int = 1
    dtype: str = "auto"
    trust_remote_code: bool = True


def load_vllm_engine(config: VLLMModelConfig, **kwargs: object) -> object:
    """加载 vLLM AsyncLLMEngine；未安装 vLLM 时给出明确错误。"""

    try:
        from vllm import AsyncEngineArgs, AsyncLLMEngine
    except ImportError as exc:
        raise RuntimeError(
            "真实模型执行需要安装 vLLM；当前可先使用 Demo worker 运行调度测试"
        ) from exc
    engine_args = AsyncEngineArgs(
        model=config.model_name,
        tensor_parallel_size=config.tensor_parallel_size,
        dtype=config.dtype,
        trust_remote_code=config.trust_remote_code,
        **kwargs,
    )
    return AsyncLLMEngine.from_engine_args(engine_args)
