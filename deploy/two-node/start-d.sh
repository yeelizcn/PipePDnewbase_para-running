#!/usr/bin/env bash
# 仅用于获准直接 SSH 使用空闲 GPU 的场景；调度平台请逐副本前台提交。
set -euo pipefail
project_dir="$HOME/qwen-pd-serving"
python_bin="$HOME/miniconda3/envs/pd-serving/bin/python"
cd "$project_dir"
mkdir -p logs

launch() {
    local session_name="$1"
    shift
    if tmux has-session -t "=$session_name" 2>/dev/null; then
        echo "Already exists: $session_name (not restarted)"
        return
    fi
    local launch_cmd
    local -a device_env
    if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
        device_env=("CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
    else
        device_env=(-u CUDA_VISIBLE_DEVICES)
    fi
    # 明确向 tmux 子进程传递设备视图和禁用代理，避免复用旧 tmux server 的环境。
    printf -v launch_cmd '%q ' env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY "${device_env[@]}" "$python_bin" "$@"
    tmux new-session -d -s "$session_name" -c "$project_dir" "$launch_cmd >> logs/$session_name.log 2>&1"
    echo "Launched $session_name; inspect logs/$session_name.log and run health checks"
}

launch pd-kv -m pd_serving.runtime.kv_server --host 0.0.0.0 --port 60010 --root kv-store --token-file secrets/pd-token.txt
launch pd-d0 -m pd_serving.runtime.serve --config configs/pd.local.yaml --model-config configs/model.yaml --role d --index 0 --gpu-binding physical
launch pd-d1 -m pd_serving.runtime.serve --config configs/pd.local.yaml --model-config configs/model.yaml --role d --index 1 --gpu-binding physical

echo "Processes launched; this does not mean the models are ready."
