"""从项目目录运行，检查全部 P/D 模型身份、vLLM 版本和 KV 协议。"""

import asyncio
import argparse
import time

from pd_serving.runtime.pd_config import PDConfig
from pd_serving.impl.vllm_service import VLLMServiceClient, RemoteKVConnector


async def main():
    config = PDConfig("configs/pd.local.yaml", "configs/model.yaml")
    config.require_deployable()
    config.timeout = min(config.timeout, 5)
    await RemoteKVConnector(config).check()
    print("OK KV", config.data["store_url"], flush=True)
    for role in ("p", "d"):
        for index, endpoint in enumerate(config.data[f"{role}_endpoints"]):
            client = VLLMServiceClient(endpoint["url"], config)
            await client.check()
            if role == "d":
                capacity = await client.history("capacity", {})
                if (type(capacity.get("max_blocks")) is not int or capacity["max_blocks"] <= 0
                        or capacity.get("block_size") != config.block):
                    raise RuntimeError("D 历史缓存容量接口返回不合法")
                print("OK D history capacity", capacity, flush=True)
                try:
                    await client.history("describe", {"session_id": "deployment-health-check"})
                except RuntimeError as exc:
                    # 空缓存按协议返回 409，只接受明确的缓存缺失，不能忽略其他错误。
                    if "HTTP 409" not in str(exc) or "D 历史缓存缺失或已被 LRU 淘汰" not in str(exc):
                        raise
                    print("OK D history route: expected cache miss", flush=True)
            print("OK", role, index, endpoint["url"], flush=True)


async def run():
    """可选轮询全部服务，包含排队和模型加载时间；到期以失败状态退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait", action="store_true", help="服务尚未就绪时自动重试")
    parser.add_argument("--timeout", type=float, default=86400, help="总等待秒数，默认 24 小时")
    parser.add_argument("--interval", type=float, default=30, help="失败后重试间隔秒数")
    args = parser.parse_args()
    if args.timeout <= 0 or args.interval <= 0:
        parser.error("timeout 和 interval 必须大于 0")
    if not args.wait:
        await main()
        return
    # 配置错误立即报错，不将配置错误当作服务尚未启动。
    config = PDConfig("configs/pd.local.yaml", "configs/model.yaml")
    config.require_deployable()
    deadline = time.monotonic() + args.timeout
    attempt = 0
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("等待 P/D 服务就绪超时，请检查平台任务状态与模型日志")
        attempt += 1
        try:
            await asyncio.wait_for(main(), timeout=min(60, remaining))
        except Exception as exc:
            print(f"WAIT 第 {attempt} 次检查未通过：{type(exc).__name__}: {exc}", flush=True)
            await asyncio.sleep(min(args.interval, max(0, deadline - time.monotonic())))
        else:
            print("READY：KV 服务与全部 P/D 副本健康检查通过", flush=True)
            return


if __name__ == "__main__":
    asyncio.run(run())
