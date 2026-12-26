import json, glob, numpy as np
from collections import defaultdict

# 收集数据
calc_data = defaultdict(lambda: defaultdict(list))
trans_B, trans_T, d2h_sum, token_sum = [], [], 0, 0

for f in glob.glob('logs/calibration.*.jsonl'):
    for line in open(f):
        try:
            d = json.loads(line)
            if d.get('warmup'): continue
            rt = d.get('record_type')
            
            # 收集计算侧数据
            if rt == 'compute_interval' and d.get('actual_H') == 0:
                L = d['actual_L']
                calc_data[d.get('scope')][L].append(d['cuda_seconds'])
                
            # 收集网络侧数据
            elif rt == 'transfer_group' and d.get('direction') == 'd_to_p':
                b, t = d.get('wire_bytes'), d.get('ready_hook_to_published_seconds')
                dh, tok = d.get('gather_d2h_stream_seconds', 0), d.get('token_count', 0)
                if b and t: 
                    trans_B.append(b); trans_T.append(t)
                    d2h_sum += dh; token_sum += tok
        except: pass

d_model, d_ff = 3584, 18944

# 1 & 2: 拟合 alpha_proj 和 alpha_attn
def get_alpha(scope, formula):
    if scope not in calc_data: return 0
    L_arr = np.array(sorted(calc_data[scope].keys()), dtype=float)
    mask = L_arr > 20 # 过滤极短噪声
    L_arr = L_arr[mask]
    t_arr = np.array([np.median(calc_data[scope][L]) for L in L_arr])
    X = formula(L_arr)
    return np.sum(X * t_arr) / np.sum(X * X)

alpha_qkv = get_alpha('qkv_proj', lambda L: 6 * L * d_model**2)
alpha_attn = get_alpha('attention_kv', lambda L: 2 * d_model * L**2)
alpha_o = get_alpha('o_proj', lambda L: 2 * L * d_model**2)
alpha_mlp = get_alpha('mlp', lambda L: 6 * L * d_model * d_ff)

# 加权平均得出 alpha_proj (QKV:15%, O:5%, MLP:80%)
alpha_proj = (alpha_qkv * 0.15 + alpha_o * 0.05 + alpha_mlp * 0.80)

# 3 & 5: 拟合 gamma2 和 phi0 (整层减去除法，得纯线性访存和固定底噪)
L_list, t_diff_list = [], []
for L, scopes in calc_data.items():
    if all(k in scopes for k in ['layer', 'qkv_proj', 'attention_kv', 'o_proj', 'mlp']):
        t_layer = np.median(scopes['layer'])
        t_calc = np.median(scopes['qkv_proj']) + np.median(scopes['attention_kv']) + np.median(scopes['o_proj']) + np.median(scopes['mlp'])
        L_list.append(L)
        t_diff_list.append(t_layer - t_calc)

res_layer = np.linalg.lstsq(np.vstack([np.ones(len(L_list)), L_list]).T, np.array(t_diff_list), rcond=None)[0]
gamma2, phi0 = res_layer[1], res_layer[0]

# 6: 拟合 phi1 (qkv 和 attn 的纯线性斜率相加)
phi1 = 0
for scope in ['qkv_proj', 'attention_kv']:
    if scope in calc_data:
        L_arr = np.array(sorted(calc_data[scope].keys()), dtype=float)
        t_arr = np.array([np.median(calc_data[scope][L]) for L in L_arr])
        res = np.linalg.lstsq(np.vstack([np.ones(len(L_arr)), L_arr]).T, t_arr, rcond=None)[0]
        phi1 += res[1]

# 4, 7, 8: 通信侧参数
alpha_trans, bandwidth, gamma1 = 0, 0, 0
if trans_B:
    B = np.array(trans_B, dtype=float); T = np.array(trans_T, dtype=float)
    res_trans = np.linalg.lstsq(np.vstack([np.ones(len(B)), B]).T, T, rcond=None)[0]
    alpha_trans = res_trans[0]
    bandwidth = int(1 / res_trans[1])
    gamma1 = d2h_sum / token_sum if token_sum else 0

print("====== 🔬 精确拟合结果（请直接填入配置） ======\n")
print("【cost_model.yaml】")
print(f"1. projection_coeff: {alpha_proj:.4e}")
print(f"2. attention_coeff:  {alpha_attn:.4e}")
print(f"3. linear_coeff:     {gamma2:.6e}")
print(f"4. history_coeff:    {gamma1:.6e}\n")

print("【pd.local.yaml】")
print(f"5. kv_ready_intercept_seconds: {phi0:.6f}")
print(f"6. kv_ready_seconds_per_token: {phi1:.6e}")
print(f"7. launch_seconds: {alpha_trans:.6f}")
print(f"8. bandwidth_bytes_per_second: {bandwidth}")
print("\n================================================")
