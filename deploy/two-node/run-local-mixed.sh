#!/usr/bin/env bash
# 已有本地数据：等待所有服务，再执行一次真实混合实验；失败即退出。
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${PD_PYTHON:-$HOME/miniconda3/envs/pd-serving/bin/python}"
cd "$project_dir"
source_file="${1:-outputs/wildchat-source.jsonl}"
arrival_rate="${2:-2}"
arrival_seed="${3:-42}"
prefill_count="${4:-2}"
reprefill_count="${5:-2}"
if [[ ! -s "$source_file" ]]; then
    echo "本地数据不存在或为空：$source_file" >&2
    exit 1
fi
mkdir -p outputs
run_dir="$(mktemp -d outputs/mixed-local-XXXXXXXX)"
echo "实验输出目录：$project_dir/$run_dir"
service_env=(env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY)
"${service_env[@]}" "$python_bin" -u deploy/two-node/check_health.py \
    --wait --timeout 86400 --interval 30 2>&1 | tee "$run_dir/health.log"
echo "全部服务已就绪，开始预热和正式混合实验。"
"${service_env[@]}" "$python_bin" -u main.py "$source_file" \
    --backend vllm --pd-config configs/pd.local.yaml --mixed-workload \
    --prefill-count "$prefill_count" --reprefill-count "$reprefill_count" \
    --arrival-rate "$arrival_rate" --arrival-seed "$arrival_seed" \
    --mixed-artifacts "$run_dir/preparation" --output "$run_dir/arrivals.jsonl" \
    --plan-output "$run_dir/plans.json" --metrics-output "$run_dir/metrics.csv" \
    2>&1 | tee "$run_dir/experiment.log"
echo "实验完成：$project_dir/$run_dir"

# 汇总本 P 节点历次同配置的有效测量；不改变本次调度或在线系数。
if ! "$python_bin" -u -m pd_serving.runtime.fit_cost_model \
    --input 'logs/calibration*.jsonl' --output "$run_dir/fit" \
    2>&1 | tee "$run_dir/fit.log"; then
    echo "实验数据已保留，拟合失败，请查看 $run_dir/fit.log。" >&2
    exit 1
fi
