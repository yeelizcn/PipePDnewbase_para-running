"""在指定节点启动单个真正的 vLLM 副本，不修改系统环境变量。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlparse

from .pd_config import PDConfig, VLLM_VERSION


def resolve_cuda_devices(endpoint, tp, binding, environ):
    """选择配置物理卡或保留平台设备视图；None 表示不设置设备变量。"""
    inherited = environ.get("CUDA_VISIBLE_DEVICES")
    if binding == "platform":
        # 平台可通过设备隔离而非此环境变量分配 GPU；保留未设置状态。
        return inherited
    if binding == "inherited":
        devices = [] if inherited is None else inherited.split(",")
        devices = [device.strip() for device in devices]
        if (len(devices) != tp or any(not device or device == "-1" for device in devices)
                or len(set(devices)) != len(devices)):
            raise ValueError("inherited 模式要求调度器设置 CUDA_VISIBLE_DEVICES，且恰好分配 TP 张卡；每个副本单独提交一个任务")
        return inherited
    selected = [str(device) for device in endpoint["gpu_ids"]]
    if inherited is not None:
        allocated = {device.strip() for device in inherited.split(",")}
        if not set(selected).issubset(allocated):
            raise ValueError("配置的物理 GPU 不在父进程 CUDA_VISIBLE_DEVICES 中；调度任务请用 --gpu-binding inherited，不要覆盖调度器的分配")
    return ",".join(selected)


def command(config, role, index):
    """P/D 使用相同的模型、布局和 TP，网络地址决定服务端口。"""
    endpoints = config.data["p_endpoints"] if role == "p" else config.data["d_endpoints"]
    if index < 0 or index >= len(endpoints):
        raise ValueError(f"{role} 副本 index 超出配置范围: {index}")
    endpoint = endpoints[index]
    slots = config.limits.get("decode_slots" if role=="d" else "width", 1)
    tokens = config.max_model_len
    if config.limits:
        tokens = max(tokens + slots - 1, *(config.data[k]["max_new_tokens_per_batch"] for k in ("prefill","reprefill")))
    args = [
        sys.executable, "-m", "pd_serving.runtime.vllm_api",
        "--host", "0.0.0.0", "--port", str(urlparse(endpoint["url"]).port),
        "--model", config.model["name"], "--revision", config.model["revision"],
        "--tokenizer-revision", config.model["revision"],
        "--served-model-name", config.served_model,
        "--dtype", config.model["dtype"],
        "--tensor-parallel-size", str(config.tp), "--pipeline-parallel-size", "1",
        "--block-size", str(config.block),
        "--max-model-len", str(config.max_model_len),
        "--max-num-batched-tokens", str(tokens),
        "--max-num-seqs", str(slots), "--enforce-eager",
        "--no-enable-prefix-caching", "--no-enable-chunked-prefill",
        "--no-async-scheduling",
        "--gpu-memory-utilization", str(config.data.get("gpu_memory_utilization", 0.85)),
        "--kv-transfer-config", json.dumps(config.connector_config(role)),
        "--worker-extension-cls", "pd_serving.impl.history_worker.HistoryWorkerExtension",
    ]
    if config.limits:
        return endpoint, args
    if role == "p" and config.data.get("measurement", {}).get("enabled"):
        args += ["--worker-cls", "pd_serving.impl.profiling_worker.ProfilingWorker"]
    elif role == "p" and config.data.get("timeline_path"):
        args += ["--worker-cls", "pd_serving.impl.profiling_worker.TimelineWorker"]
    return endpoint, args


def main():
    parser = argparse.ArgumentParser(description="启动分组 KV vLLM P/D 服务")
    parser.add_argument("--config", type=Path, default=Path("configs/pd.local.yaml"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model.yaml"))
    parser.add_argument("--role", choices=["p", "d"], required=True)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--gpu-binding", choices=["physical", "inherited", "platform"], default="physical",
                        help="physical 使用配置 GPU；inherited 继承可见列表；platform 保留平台设备视图并检查实际可见卡数")
    args = parser.parse_args()
    config = PDConfig(args.config, args.model_config)
    endpoint, cmd = command(config, args.role, args.index)
    cuda_devices = resolve_cuda_devices(endpoint, config.tp, args.gpu_binding, os.environ)
    if args.dry_run:
        print(json.dumps({"gpu_ids": endpoint["gpu_ids"], "gpu_binding": args.gpu_binding,
                          "CUDA_VISIBLE_DEVICES": cuda_devices, "command": cmd}, ensure_ascii=False, indent=2))
        return
    if sys.platform != "linux":
        raise RuntimeError("真实 GPU 服务需要 Linux；Windows 可运行 CLI、分组及传输服务")
    config.require_deployable()
    if args.gpu_binding == "platform":
        # 独立短进程探测，避免启动器本身初始化 CUDA；不改写任何设备变量。
        probe = subprocess.run([
            sys.executable, "-u", "-c",
            "import json,torch; "
            "print(json.dumps([{'index':i,'name':torch.cuda.get_device_properties(i).name,"
            "'uuid':str(getattr(torch.cuda.get_device_properties(i),'uuid','unavailable'))} "
            "for i in range(torch.cuda.device_count())]))",
        ], check=False, capture_output=True, text=True)
        if probe.returncode:
            raise RuntimeError("平台 GPU 探测失败：\n" + probe.stderr + probe.stdout)
        devices = json.loads(probe.stdout)
        if len(devices) != config.tp:
            raise ValueError(f"platform 模式要求实际可见卡数等于 TP={config.tp}，实际为 {len(devices)}；请检查平台分配")
        print("Platform GPU view: " + json.dumps(devices, ensure_ascii=False), flush=True)
    import vllm
    from transformers import AutoConfig
    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"请安装 vllm=={VLLM_VERSION}")
    actual = AutoConfig.from_pretrained(config.model["name"], revision=config.model["revision"],
                                       trust_remote_code=False)
    for key, value in (("num_hidden_layers", config.layers),
                       ("num_key_value_heads", config.model["num_kv_heads"]),
                       ("hidden_size", config.model["d_model"])):
        if getattr(actual, key) != value:
            raise ValueError(f"model.yaml 的 {key} 与模型真实参数不匹配")
    if actual.hidden_size // actual.num_attention_heads != config.model["head_dim"]:
        raise ValueError("head_dim 与模型不匹配")
    # 仅向新启动的子进程传递设备和服务认证配置，父进程及系统环境不变。
    child_env = os.environ.copy()
    if cuda_devices is not None:
        child_env["CUDA_VISIBLE_DEVICES"] = cuda_devices
    child_env.update(VLLM_USE_V1="1", VLLM_ATTENTION_BACKEND="FLASH_ATTN",
                     VLLM_API_KEY=config.token())
    print(f"Starting {args.role}[{args.index}] {endpoint['url']}: "
          f"gpu_binding={args.gpu_binding}, CUDA_VISIBLE_DEVICES={cuda_devices}", flush=True)
    process = subprocess.Popen(cmd, env=child_env)
    try:
        code = process.wait()
    except KeyboardInterrupt:
        process.terminate()
        code = process.wait(timeout=30)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
