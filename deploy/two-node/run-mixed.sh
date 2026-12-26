#!/usr/bin/env bash
# CPU 控制任务：下载转换数据 → 等待模型 → 预热真实历史 → 混合泊松实验。
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${PD_PYTHON:-$HOME/miniconda3/envs/pd-serving/bin/python}"
cd "$project_dir"
arrival_rate="${1:-2}"
arrival_seed="${2:-42}"
prefill_count="${3:-2}"
reprefill_count="${4:-2}"
source_limit="${5:-100}"
prompt_limit="${6:-512}"
mkdir -p outputs
run_dir="$(mktemp -d outputs/mixed-run-XXXXXXXX)"
echo "实验输出目录：$project_dir/$run_dir"
# 下载使用当前网络配置；模型服务请求单独禁用代理。
"$python_bin" -u main.py wildchat --limit "$source_limit" \
    --max-prompt-tokens "$prompt_limit" --prepare-only --output "$run_dir/source.jsonl"
service_env=(env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY)
"${service_env[@]}" "$python_bin" -u deploy/two-node/check_health.py \
    --wait --timeout 86400 --interval 30
"${service_env[@]}" "$python_bin" -u main.py "$run_dir/source.jsonl" \
    --backend vllm --pd-config configs/pd.local.yaml --mixed-workload \
    --prefill-count "$prefill_count" --reprefill-count "$reprefill_count" \
    --arrival-rate "$arrival_rate" --arrival-seed "$arrival_seed" \
    --mixed-artifacts "$run_dir/preparation" --output "$run_dir/arrivals.jsonl" \
    --plan-output "$run_dir/plans.json" --metrics-output "$run_dir/metrics.csv" \
    2>&1 | tee "$run_dir/experiment.log"

# 汇总本 P 节点历次同配置的有效测量；不改变本次调度或在线系数。
if ! "$python_bin" -u -m pd_serving.runtime.fit_cost_model \
    --input 'logs/calibration*.jsonl' --output "$run_dir/fit" \
    2>&1 | tee "$run_dir/fit.log"; then
    echo "实验数据已保留，拟合失败，请查看 $run_dir/fit.log。" >&2
    exit 1
fi
