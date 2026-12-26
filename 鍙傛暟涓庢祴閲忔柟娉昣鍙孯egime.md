# 双 Regime 时间模型与测量口径

## 2026-11-03补充：物理分量复测与历史网格

详细系数、工作量约定和独立验证见 `outputs/kernel-components-20261103/物理参数与独立复测.md`。冻结参数的第二轮16档长度验证：graph投影+MLP最大误差8.12%，eager attention最大9.17%；但graph QKV最大28.53%、KV写入最大18.11%。QKV的kernel/grid会随L切换，常数αqkv尚不能覆盖全部长序列。

18次真实repre覆盖L=512/1024/2000、H=64/128/224，每次检查到28层及两方向各28组。冻结分量模型的γP MAPE7.31%、κP MAPE13.71%，未达标。接收复合Event线性模型跨轮验证MAPE63.10%，不能作为纯γ1。融合attention中的历史KV读取若已包含在attention计时中，再加入γ1会有重复计数风险。

修正旧文的重叠假设：已核对安装后端在同一计算流先写paged KV、再执行attention；P→D复制与attention可重叠，不代表KV写入kernel与attention重叠。当前证据支持将该写入与attention串行累加；未经活动时间线验证不能把γ2L移到max里。κ固定项包含于层固定项，不重复累加。

新增可选 `PD_MEASUREMENT_NVTX=1` 真实服务范围标记，默认关闭。真实服务profile重启时原实验GPU UUID从可见列表消失，60002副本初始化因显存不足失败，尚未恢复；60001未操作。复测数据的UUID已核实仍为原卡。正式模型配置未改，目标仍为L≥512；下文旧的512边界及max表达式仅为历史方案，以上述实测修正为准。

## 2026-11-03：L≥512 边界标定与参数辨识状态

目标划分为 short: L<512、long: L≥512。`max_length` 在代码中为包含上界，因此候选配置将短段上界设为511。正式配置尚未替换：本轮候选没有通过独立验证，不可把边界修改等同于模型已达标。

本轮 P/A6000 GPU1 共154次请求：每个训练长度预热3次、训练4次，共10档长度；9个未见长度各预热3次；19档长度随机顺序独立验证各3次，共57次。训练取逐请求平均层时间的中位数；预热样本不训练、不评分。不剔除验证集中的慢请求。输入为固定token、H=0。

候选γP使用两个regime内的长度曲线；κP在相同H的实测点之间线性插值，替代最近邻阶跃。κP不借用其他H的点、不在标定L区间外外推：使用已配置线性模型，没有则保守回退到层完成。此修改已覆盖精确点、插值、未测H/L和重复坐标测试。

验证结果：L≥800共33次，γP MAPE=1.84%、最大9.77%；κP MAPE=3.23%、最大11.14%。但全部L≥512共57次，γP MAPE=6.83%、最大65.71%；κP MAPE=11.07%、最大125.76%。候选比旧模型在边界段更差，不自动写入正式配置。512的γP出现2.449/4.590/3.974ms；同L的±10%允许预测区间无交集，长度固定参数无法覆盖这些运行状态。

论文所需参数仍为：φr、αproj,r、αatt,r、γ2,r、γ1,r；κP另需φκ,r、αqkv,r，并复用KV写入参数γ2,r，必要时明确增加经过独立测量支持的残差项。φκ属于层路径开销，不能再叠加到γP。通信启动开销和有效带宽独立标定。

重要区别：长度曲线和κP插值只验证输出预测，不能辨识上述物理参数。固定模型的Xproj(L)与L共线，H=0层时间不能分别拟合αproj和γ2，也不能拟合γ1；κP的Xqkv(L)与L同样共线。需要分量计时、独立KV写入活动，以及H网格实验。当前Event分量含空隙，不能报告为纯kernel系数。本轮未新增可声称准确辨识的论文物理系数；原运行时linear项仍在max外，尚未据本轮实验改写目标物理公式。

详细数据和候选配置：`outputs/boundary-calibration-20261103/`。本轮是诊断性小样本验证，不替代下文每点30次、WildChat、H>0和并发条件的正式验收。

## 2026-10-31：paged KV 写入后发送与增量协议 v3

当前实现覆盖本文件中关于旧 attention 后发送钩子和完整 H+L 回传的历史描述。协议为 `pd-grouped-v3`；模型服务指纹包含协议与钩子版本，D 的 KV 服务和两端全部模型进程必须同步更新、重启，重新建立历史。

- 仅适配 vLLM 0.11.0、Qwen2、eager、FLASH_ATTN NHD。worker 内包装 FlashAttention 的 `reshape_and_cache_flash`：缓存写入操作提交后，立即在同一计算流记录 event，向后台提交组末层发送任务，然后继续 attention。发送流 `wait_event` 后才读取 cache。Python 操作返回不是 GPU 已完成；事件保障写后读依赖。官方 attention 后 `save_kv_layer` 只结束计时，不再发送；遗漏写入钩子会报错，不回退到晚发送。
- 入队前缓存逐层计算时间，SJF 出队后一次确定双向分组。P→D 网络 payload 仅包含 `[H,H+L)`，分组大小按 L 计算；pre 的 H=0。D→P 仍为 `[0,H)`。H 必须为已缓存且页对齐的前缀，上一轮未计算的 token 和不足一页的尾部计入 L，不能丢弃。
- 描述符保留 `token_count=H+L` 的完整前缀身份，新增 `token_start`、`history_identity`、`history_digest`；每层 payload 形状为 `[2,token_count-token_start,local_kv_heads*head_dim]`。D 校验会话、轮次、token 摘要后，将本机保留历史从旧 GPU 页复制到新请求页，再加载网络增量。不共享页所有权、不从网络重传 H；这不是零拷贝，D 的本机历史复制仍有成本。历史被淘汰时明确失败。
- D 仍按完整页复用，保留至少一个 token 重算以生成 logits，增量末尾未被复用的部分可能在 D 重算。同一 D 副本仍先完成历史导出 RPC，再执行本轮 D 请求。
- `timing_schema=3`，`kv_ready_path_schema=layer_entry_to_paged_kv_write_event_v3`。`kv_ready_seconds` 从 decoder 层入口到 KV 写入后的 event，包含外部历史等待；`kv_ready_excluding_external_wait_seconds` 扣除单独记录的 external_kv_wait。后者供 `fit_kappa.py` 使用；两个区间都可能包含发射空洞，不能解释为纯 kernel 时间。attention_kv 仍为复合区间。Nsight Systems 用于核对实际 kernel、事件和传输重叠。
- 拟合脚本过滤旧 schema，旧 κP 校准点不能沿用为新钩子结果。采样前清空配置中的旧 `kv_ready_calibration_points`，将旧 `kv_ready_intercept_seconds` / `kv_ready_seconds_per_token` 设为 null（保留旧实验数据供对比），采新日志后重新拟合。

本地验证覆盖写入通知先于 attention、异常后上下文清理、增量字节数及三轮 HTTP 闭环。模型和 GPU 操作为替身；尚无真实 CUDA 写入、跨流复制、双节点吞吐或 10% 预测误差的实测证明。服务器需用短/中/长输入、页边界长度、两方向不同分组，对照完整重算输出并用 Nsight 验证实际重叠。


## 1. 单层时间

对固定 GPU、模型、dtype、TP 和 vLLM 版本，单层时间使用两个长度 regime 的共享公式：

```text
gamma_P(L,H,r) = phi_r
                + alpha_proj,r * X_proj(L)
                + max(alpha_attn,r * X_attn(L,H),
                      gamma2_r * L,
                      gamma1_r * H)
```

其中：

| 参数 | 物理含义 | 测量方法 |
| --- | --- | --- |
| `X_proj` | QKV、输出投影和 MLP 的理论工作量 | 由模型维度和 L 计算 |
| `X_attn` | attention 的理论工作量 | 由 L、H 和模型维度计算 |
| `alpha_proj,r` | regime 内投影/MLP 的有效秒/FLOP | Nsight Compute kernel duration + CUDA Event 交叉校验 |
| `alpha_attn,r` | regime 内 attention 的有效秒/FLOP | Nsight Compute attention kernel duration |
| `gamma2_r` | KV 从临时显存写入 paged block 的有效秒/token | KV 写入相关 kernel 的 CUPTI/Nsight Compute duration |
| `gamma1_r` | 历史 KV 读取的有效秒/token | 独立 H 网格，结合 history load Event 和 profiler |
| `phi_r` | kernel launch、同步、调度和剩余固定开销 | 整层 CUDA Event 减去可解释 kernel 路径后的残差 |

`gamma2_r * L` 放在 `max` 中，因为 KV 写入可能被 attention 计算覆盖，不能无条件累加。

当前使用两个 regime：

```text
short: L <= 512
long:  L > 512
```

实际边界应由独立测试集验证；如果边界改变，必须同时更新配置和验证报告。

## 2. KV 就绪时间 kappa_P

```text
kappa_P(L,H,r) = phi_kappa,r
                 + alpha_qkv,r * X_qkv(L)
                 + gamma2_r * L
                 + delta_kappa,r(L,H)
```

`kappa_P` 表示从某层开始计算到该层 KV 已经写入 paged block、可以发送给 D 的时间。它不是完整层时间，也不包含 P-D 网络传输时间。

推荐用同一 CUDA stream 上的两个 Event 直接测量：

```text
kappa_P_sample = event(KV-ready) - event(layer-start)
```

该时间应保留必要的 stream 等待和同步，因为它们会影响 KV 何时真正可以发送。用 `fit_kappa.py` 按 `(L,H)` 汇总中位数，再写入 `grouping.kv_ready_calibration_points`。

## 3. 工具选择

- Nsight Systems：观察完整 CUDA 时间线、stream 空洞、attention/KV 写入重叠和 P-D 传输重叠。
- Nsight Compute：测量单个 kernel 的 duration、SM 利用率、occupancy、内存吞吐和 kernel 选择。
- CUDA Event：测量整层关键路径和 `kappa_P`。它可能包含 stream 空洞，但这正是调度关键路径的一部分。
- CUPTI：正式批量采集 kernel activity，减少手工 profiler 的抽样偏差。
- PyTorch Profiler：只用于开发定位，不作为最终参数的唯一来源，因为插桩开销较大。

## 4. 拟合和验收

每个 `(L,H,regime)` 至少重复 30 次，丢弃 warmup，使用中位数拟合，P90 用于保守调度。训练和验收必须使用不同请求批次；报告 MAPE、P90 相对误差和最大相对误差。只有独立留出集 MAPE 与 P90 相对误差都不超过 10% 时，参数才能用于论文调度结论。

## 5. 当前代码实现边界

校准日志已经记录 `layer`、`qkv_proj`、`o_proj`、`mlp`、`kv_ready`、`attention_kv` 和 `external_kv_wait` 区间，并聚合 `qkv_seconds`、`o_projection_seconds`、`mlp_seconds` 与 `projection_seconds`。`gamma_P` 可按整层 Event 观察；当前 `kv_ready` 是 `wait_for_layer_load → save_kv_layer`，不是从层入口开始，不能直接作为论文 κP。投影相关有效系数可以按分量 Event 拟合。

当前 `attention_kv` 是 connector 的辅助路径，不是纯 Attention 或纯 KV 写入 kernel。没有独立 `kv_write_start/end` hook 时，`gamma2` 不能被解释为单独的 paged-block kernel 时间，应作为有效路径参数或总时间残差处理。分量拟合使用：

```bash
python fit_formula_parameters.py "logs/calibration*.jsonl" \
  --output outputs/formula-fit.json
```

脚本不会把分量时间简单相加替代 `gamma_P`；总时间和 KV ready 时间必须继续使用完整 Event 的独立验证结果。


## 6. 双向流水线修复与参数使用限制

vLLM v0.11.0 的 `save_kv_layer` 在 attention 返回后调用，故当前发送事件记录的是该钩子处的就绪时刻。若要测量 KV 写入 kernel 刚完成时的 κP，需要新增 backend 内部事件；现有 `kv_ready_seconds` 不能替代它。新增三轮闭环测试验证了两方向提前消费及历史内容，全部 24 项本地测试通过，但模型计算为 CPU 替身，不作为 GPU 计时或拟合精度证据。

本次保留入口的两套分组，修复 P/D 接收端过晚启动的问题；具体执行顺序、失败清理和服务器验收见 [流水线修复与验收](流水线修复与验收.md)。协议 `pd-grouped-v3` 要求两端模型服务与 D 的 KV 服务一起重启。

真实组等待可能进入层 Event；`http_get_seconds` 也包含等待发布。测物理分量时用 Nsight Systems 分辨 kernel 与等待，测调度目标时保留必要依赖等待并单独建模。当前 `fit_kappa.py` 汇总的是现有钩子区间，不能把输出不加检查地解释为层入口至物理 KV-ready。

上文两段物理公式仍是目标方案：运行时 `CostModel` 的线性项目前仍在 max 外，尚未实现两套物理系数的完整替换。本次测试验证控制链和 HTTP 发布等待，不提供新的拟合误差结果，也不证明任意序列长度误差小于 10%。


## 2026-11-02：分组时机与计算时间复用

真实批处理在分入 pre/repre 队列前调用入口缓存逐层计算时间；SJF 出队后再确定分组。pre 生成 P→D 计划；repre 生成 D→P 和 P→D 计划（H=0 时无历史组）。历史导出、P 计算和 D 接收均复用此计划，不重新分组。

`TaskLayerPlan.layer_compute_seconds` 保存每层不含通信的预测计算秒数，`compute_total_seconds` 为其总和；GPU 分配、SJF 排序与请求估时直接复用总和，不重新计算 gamma。`estimated_prefill_finish` / `estimated_reprefill_finish` 包含分组通信模型，不能替代纯计算总时间。批量输入会在运行前完成整批规划，按 arrival_time 限制派发；这仍是批量实验入口，并非新增在线到达服务。单请求 `PDServingEngine.submit` 支持通过 `request_planner` 注入同一入口。

## 2026-11-02：论文分组合并策略接入

以 `PD传输流水线实现.docx` 和 GitHub MYPD 的 `4b4eb49` 为依据。合并边界经确认采用 `1 ≤ k ≤ N−2`，第一组也参与；这是相邻合并启发式，不保证任意输入的全局最优。

真实批处理在入队前仅缓存逐层纯计算时间，参与资源分配和 SJF。SJF 出队后、任何历史导出或模型 RPC 前，一次确定双向分组；随后全链路复用同一个计划，不重复求 gamma。pre 用 `prefill_pipeline`；repre 用 `reprefill_pipeline`，D→P 默认每层一组，P→D 按条件合并。显式手工区间优先。

计算每组 `t_m = launch_seconds + byte_size / bandwidth_bytes_per_second`，扫描当前组的 `τ_c(k+2) − τ_m(k) < launch_seconds`；满足且容量允许就合并 k、k+1，重算时间线并从第一组重新扫描。N≤2 时停止。P→D 仅发送新增 `[H,H+L)` 的 KV，大小按 L；D→P 发送 `[0,H)`，大小按 H。合并 P→D 不能删掉组内物理层的历史到达等待。

两种任务均使用组末层的 `layer_start + κP` 作为预测就绪点；κ 未校准时保守取该层结束，不填写假值。实际发布由 paged KV 写入后的 CUDA 事件/钩子驱动，不等待 attention 完成；预测时间不用于提前读取尚未完成的 KV。`compute_total_seconds` 只含计算，repre 的 `estimated_reprefill_finish` 含历史等待但不含出站尾部，`estimated_prefill_finish` 为计算与出站都完成的时刻。

建议配置：

```yaml
grouping:
  strategy: prefill_pipeline
  reprefill_strategy: reprefill_pipeline
```

带宽、启动开销、κ 和 GPU 编号须沿用本机有效配置并单独标定。`placeholder` 保留作每层一组基线，`auto` 保留旧 DP；它们不等同于本次论文策略。两段 gamma 公式与参数拟合未在本次改动中重新标定，不能据此声称预测误差已达 10%。测试采用 CPU 张量替身验证协议和三轮增量 KV 往返；真实双机 GPU 重叠与性能仍需实测。



## 2026-11-02：异常路径复查与修复

本轮修复四类异常路径：

- 批次失败时，等待 TaskGroup 内已派发任务全部退出，再清空未派发队列，避免残留请求污染下次批次；不自动重试失败请求。
- 准备历史 KV 或 P 目标句柄失败时，清理已登记的历史导出；此时尚未启动模型及导出任务，清理入口允许目标为 None。
- 删除 P→D 暂存失败时，仍通过 finally 尝试释放 D→P 导出暂存；保留的 GPU 历史页不属于该清理范围。存储服务不可用时清理仍可能失败。
- KV 暂存服务按 namespace 跟踪进行中的上传；上传未完成时删除返回 HTTP 409，避免删除临时文件导致容量统计错误。正常流水线先等待生产/消费任务退出，再执行清理。

新增 4 项异常路径回归测试，本地完整测试为 59 项通过。测试覆盖队列复用、准备失败、双向暂存清理和上传/删除并发；协议及增量 KV 往返仍使用 CPU 模型替身。真实双机 GPU 上的数值一致性、CUDA 流重叠、连续运行稳定性及预测误差仍需独立验收，不能由这些测试推定。


## 2026-11-03：baseline 准备（未运行）

新增 grouping.send_after_forward（默认 false，仅 P 生效）。严格 whole_forward baseline 在完整前向退出后才允许 gather/D2H/上传；单纯设置全部层一个组不足以保证这一语义。layer_by_layer 使用显式单层组，current 沿用自动分组。三者的临时 max_group_bytes 一致，支持 3000 token 的全部层 KV。正式配置不变。

已准备 WildChat 24 条真实文本 token 前缀（8 个长度，每个 3 条），每条重复 5 次，正式请求与 warmup 分开；另有明确标记的合成输入。只比较 prefill 的 P→D，尚未产生新的耗时结果。实现说明、输入来源、容量口径和后续运行步骤见 文档/Baseline比较准备与口径.md。CPU 测试共 67 项通过，CUDA 时序及真实双机收发待 GPU 恢复后验证。


## 2026-11-10 参数接入更新

已将 2026-11-03 的双段 γP 候选曲线及 19 个 κp 校准点接入正式配置路径，并同步两节点，供当前实验使用；不代表所有长度已达到 10% 误差要求。详细来源、单位、未测区域回退和误差见 [当前启用的拟合参数](文档/当前启用的拟合参数_20261110.md)。网络带宽、启动开销及历史读取系数仍为原值；空的手工分组/层权重字段是有意使用算法默认值。

