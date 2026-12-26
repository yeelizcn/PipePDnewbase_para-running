import json, glob, numpy as np
from collections import defaultdict

# 1. 提取真实数据
data = defaultdict(list)
for f in glob.glob('logs/calibration.*.jsonl'):
    for l in open(f):
        try:
            d = json.loads(l)
            # 针对 node1 P 节点的格式提取
            if d.get('record_type') != 'compute_interval': continue
            if d.get('scope') == 'layer' and d.get('actual_H', 0) > 0:
                data[(d['actual_L'], d['actual_H'])].append(d['cuda_seconds'])
        except: pass

# 2. 填入你最终定稿的参数
alpha_proj = 1.2e-14
alpha_attn = 2.3182e-14
gamma2 = 1.802435e-10
gamma1 = 2.25367767e-06  # 纯本地读取，无网络握手
phi0 = 0.0002953

d_model = 3584; d_ff = 18944

print(f"{'L':<5} | {'H':<5} | {'真实耗时(ms)':<12} | {'预测耗时(ms)':<12} | {'误差(ms)':<10}")
print("-" * 60)

total_mape = []
for (L, H), times in sorted(data.items()):
    t_real_ms = np.median(times) * 1000
    
    # 核心预测公式
    Xp = 8 * L * d_model**2 + 6 * L * d_model * d_ff
    Xa = 4 * d_model * (L * H + (L**2 + L) / 2)
    
    t_pred_ms = (alpha_proj * Xp + gamma2 * L + max(alpha_attn * Xa, gamma1 * H) + phi0) * 1000
    err_ms = t_pred_ms - t_real_ms
    
    total_mape.append(abs(err_ms / t_real_ms) * 100)
    print(f"{L:<5} | {H:<5} | {t_real_ms:<12.4f} | {t_pred_ms:<12.4f} | {err_ms:>+7.4f}")

if total_mape:
    print("-" * 60)
    print(f"📊 纯计算侧预测的平均相对误差 (MAPE) = {np.mean(total_mape):.2f}%")
else:
    print("未找到 Reprefill 数据")
