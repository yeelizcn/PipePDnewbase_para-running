# PipePD ver4.1 · 独立前向与请求级 KV 传输

PipePD 将大语言模型推理拆分为处理提示词的 P 端（Prefill / re-Prefill）和逐步生成 Token 的 D 端（Decode）。**本仓库让同一 P 副本上的多个请求分别执行前向，每个请求按自己的历史 KV 到达进度推进。**

[本版配置与启动](VER4.1.md) · [版本对照与标定](VER4_COMPARISON.md) · [ver3 基线](VER3.md) · [ver4.2 批量前向](https://github.com/yeelizcn/PipePDnewbase_batching-inde-KV_transfer)

## SWE-smith-PipePD-8192 离线参考回放

两版共用 schema v1 与 `--agent-reference`。本次更新把每次调用的输出预算从 JSONL 传到规划器、D 端生成和指标 CSV。未指定预算的旧数据仍使用配置默认值。单层耗时公式、双队列 SJF、分卡、按请求独立分组传输和 D 连续 Decode 沿用原实现。4.1 每个请求单独前向，4.2 允许多个请求共享一次变长前向。

### 数据来源和规模

原始数据为 [SWE-bench/SWE-smith-trajectories 的 ticks 分片](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories/tree/08e109b4a59eaeebf80e4675cd125d42e7ac99a4)，共 25,826 个会话、783,438 次调用。使用 [Qwen2.5-7B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28) 的聊天模板和 tokenizer。完整原轨迹能装入 8192 的候选为 1,636 个会话。构建器从对应任务的初始代码快照中按问题相关性选取 Python 片段，仅填入首轮剩余空间，后续恢复原始观察和参考回答。代码来源见 `sources.json`，筛选不要求任务解决成功。

本次联调的 **已验证快照**（`release=verified`，`status=partial` 表示来源覆盖不完整，`data.jsonl` SHA-256 为 `e1402de48b60507b5c7f1c7addc95ff9ce952c9641a1330807d915ed9dd47036`）覆盖 721 个任务、1,313 个会话、14,705 次调用，其中后续调用 13,392 次。首轮 L 中位数 8,125，后续 L 中位数 181，1,271 个首轮恰好用满 8192。另有 323 个候选缺少可核实的初始代码分支，未纳入，详见 `pending.json`。已发布的会话均完整。发布内容会更新，复现实验时固定同一文件哈希，核对 `manifest.json` 和 `stats.json`。

### 参考历史和 D→P 需求

逐行统计上述快照，无额外筛选。H 为可复用的完整页 token 数，分位数按排序后下标 `round(q × (n − 1))` 取值。

| 调用范围 | H > 0 / 调用数 | H > 0 比例 | H 的 P5 / P50 / P95 |
|---|---:|---:|---:|
| 首轮 | 0 / 1,313 | 0% | 0 / 0 / 0 |
| 第二轮 | 1,313 / 1,313 | 100% | 336 / 560 / 1,376 |
| 第三轮起 | 12,079 / 12,079 | 100% | 960 / 4,512 / 7,152 |
| 第二轮起合计 | 13,392 / 13,392 | 100% | 560 / 4,224 / 7,088 |
| 全部 | 13,392 / 14,705 | 91.07% | 0 / 3,952 / 7,040 |

首轮预加载的临时源码会移除，第二轮仅复用精确匹配的页，无法沿用全部首轮 KV。H > 0 表示回放计划需要非零 D→P 历史传输。实际命中和传输完成情况需要在服务端核验，不能从数据集推断。

### 构建与运行

构建脚本和数据位于仓库外的 `../Datasets/SWE-smith-PipePD-8192`。在独立构建目录中保留发布版脚本与 `sources.json`，按锁定的代码提交重建。已有数据和原始缓存时只需执行 `python publish.py verify` 复核。下载和构建需要网络、磁盘空间以及数据目录 README 列出的 Python 依赖。请保持 Python 断言开启。

```bash
python fetch.py
python scan.py ticks
python restore.py
python build.py sample
python batch.py
python publish.py
python publish.py verify
python test_adapters.py
python finalize.py
```

回到本仓库根目录。以下 Bash 命令适用于两版，默认选用各自的 `configs/v4.yaml`。

```bash
D=../Datasets/SWE-smith-PipePD-8192
python main.py "$D/data.jsonl" --agent-reference --prepare-only
python main.py "$D/sample.jsonl" --agent-reference --plan-only
python main.py "$D/sample.jsonl" --agent-reference --reference-start 0 --reference-count 5
PYTHONPATH=src python -m unittest discover -s tests
```

`--prepare-only` 逐行校验，两个版本均已通过上述 14,705 条数据的预检，`--plan-only` 只生成单请求计划，默认模拟后端只检查调度流程。真实运行时，从本版 v4.yaml 复制出 `configs/agent.local.yaml`，填写本地 P/D、KV 服务和凭据路径，保留 `max_model_len: 8192`、`block_size: 16`，在专用空 D 实例将 `prepare_reference_history` 和 `read_only_history` 都设为 true。按本文部署步骤用同一配置启动各服务，再执行以下命令。

```bash
python main.py "$D/sample.jsonl" --agent-reference --reference-count 5 --backend vllm --pd-config configs/agent.local.yaml --metrics-output outputs/agent.csv
```

### 回放语义和验证边界

- 一行一次调用。按 session_id 核验从 0 连续的 turn_index、previous_request_id、来源与全局唯一 request_id。H 等于当前输入与上轮 `token_ids + reference_output_ids` 的最长公共前缀向下对齐到 16，L 等于完整输入长度减 H。首轮代码移除后，下一轮可能显著缩短。样例首轮 8141 + 51 = 8192，下一轮 H=528、L=373。
- 每行 `max_output_tokens` 等于含 im_end 的参考回答长度，要求输入加预算不超过 8192。实际生成可提前停止。参考回答只用于校验和确定负载，D 端真实生成的文本不会改写后续输入。此模式没有在线执行工具或按模型实际回答驱动下一轮。禁止与混合预热或泊松重采样组合。
- 可选 `arrival_time` 是相对秒数。省略时按同会话上次到达时间加 `tool_wait_seconds`，均缺省时同时到达。当前快照没有实测到达和工具耗时，默认同时到达。`--reference-start` 按零基请求偏移定位，`--reference-count` 指定精确条数。起点大于 0 时先验证前置记录，再将所选窗口的最早到达归零。相同会话可同时有多个只读历史版本，调度完成顺序可以不同于轨迹顺序。
- `reference_window` 按 D 副本核验容量，在计时前用真实前向建立每个 H 对应的上一轮版本，退出时清理。外部已备好历史时只开只读选项，缺失、版本或前缀不符直接失败。每副本需要累计 H/16 页，另给活动 Decode 留空间。`sample.jsonl` 为主文件中的一个会话，24 条共 6,715 页，前 5 条为 448 页。默认历史上限 512 页，实际可用量还受 GPU KV 池约束。
- 指标旁的 `.meta.json` 区分历史准备时间 `history_prepare_seconds`、正式回放时间 `replay_wall_seconds` 和含清理的窗口总时间 `window_wall_seconds`。两版对照时保持输入哈希、窗口、到达、模型、设备、历史容量、预热和网络条件一致。两版各通过 104 项 CPU 测试。CPU 模拟服务下前 5 条的 P 提交大小分别为 4.1 的 [1,1,1,1,1] 和 4.2 的 [1,4]。GPU 正确性、并发重叠、真实吞吐与延迟仍需实测。

## 从 ver3 到 ver4.1

首次对照实验中，多轮会话的后续请求在出队前有较长等待。为了区分 P 端计算组织方式与 D 端排队的影响，ver4.1 和 ver4.2 **分别从 ver3 派生**，共用相同的通信机制和 Decode 准入策略。两版的主要区别在于同一 P 副本如何执行多条请求。

| 环节 | ver3 | ver4.1 · 独立前向 | ver4.2 · 批量前向 |
|---|---|---|---|
| P 端执行 | 每副本一次处理一个请求 | 多条计算流，每请求一次前向 | 单条计算流，多个请求共用一次前向 |
| 历史 KV 等待 | 当前请求按层等待 | 每个请求只等自己的当前层 | 同批成员等齐当前层所需历史 |
| KV 传输 | 单请求分组流水线 | 请求独立分组，共用有上限的收发流池 | 与 ver4.1 相同，批内成员可在不同层发送 |
| D 端生成 | 每副本单活跃序列 | 按会话互斥，副本内连续批处理 | 与 ver4.1 相同 |
| 出队后的计算估时 | 单请求公式 | 单请求估时乘可选并发修正系数 | 按实际批次估算层耗时和 KV 就绪偏移 |

### 如果请求 C 的第 5 层历史 KV 迟到

A、B、C 各自持有计算流、KV 页表、Attention 元数据和写入回调。C 等待时，A 可以进入第 6 层，B 可以发送自己的层组。三个请求共享只读权重和有限的通信资源，实际推进速度仍受显存、算力和通道竞争影响。

默认每个 P 副本最多同时执行 4 个独立前向，上限取 `max_concurrent_requests` 和 `execution.compute_streams` 的较小值。`max_batch_size` 不会把请求合并。启用并发修正后，规划器按派发时的并发估计选择 `ρ(c)`，单路取 1，未标定时默认保留原估计。验收时需对照 `forward_id`、`compute_stream_id` 和 GPU 时间线，检查 C 等待期间 A、B 的实际进度。

### 共同的调度与传输机制

- Prefill 与 re-Prefill 继续分卡、分队列。入队仍用 ver3 单请求估时、最短作业优先（SJF）和等待老化。单请求、单路运行沿用原预测公式。
- D→P 默认逐层传输历史 KV，P→D 按请求动态合并层组，只回传新增 KV。没有引入 ver3.1 的入站动态合并、Chunked Prefill 或按历史长度凑批。
- D 端按会话稳定路由，默认每副本最多 4 条活跃序列。P 端发布完成后，D 端仍需下载和安装 KV。慢传输可能影响同轮 Decode。

## 启用与验证

使用 [v4 配置模板](configs/v4.yaml) 创建 `configs/run.yaml`，按[启动说明](VER4.1.md)设置模型、服务地址、GPU 和凭据，并使用同一配置启动各服务。确认 `execution.p_mode` 为 `independent`。服务就绪后运行：

```bash
python -B main.py case.jsonl --backend vllm --pd-config configs/run.yaml --preserve-arrival-times --metrics-output case.csv
```

`case.jsonl` 的生成方法见本版启动说明。省略 `execution` 配置段会进入 ver3 兼容路径。模拟模式和 `--plan-only` 只用于基线检查。

**验证范围**　本版开发时通过 94 项 CPU 测试，覆盖延迟历史、请求隔离、连续准入和异常回收。真实 GPU 上的多流计算重叠、吞吐与预测误差仍待验证。新预测参数默认标记为 `diagnostic_only`。

---

## 历史说明

以下保留 ver3 及更早版本的部署与实验记录。运行 ver4.1 时，请以[本版文档](VER4.1.md)为准。

## PipePD_main_ver3 · 2026-12-17

[第二轮实验配置、计时与验证](VER3.md) 说明独立 CUDA Stream 导出、整请求锁对照、逐窗参考历史及同机回放。以下早期说明涉及历史导出和计时的部分以 ver3 文档为准。

## 2026-10-31：paged KV 写入后发送与增量协议 v3

当前实现覆盖本文件中关于旧 attention 后发送钩子和完整 H+L 回传的历史描述。协议为 `pd-grouped-v3`；模型服务指纹包含协议与钩子版本，D 的 KV 服务和两端全部模型进程必须同步更新、重启，重新建立历史。

- 仅适配 vLLM 0.11.0、Qwen2、eager、FLASH_ATTN NHD。worker 内包装 FlashAttention 的 `reshape_and_cache_flash`：缓存写入操作提交后，立即在同一计算流记录 event，向后台提交组末层发送任务，然后继续 attention。发送流 `wait_event` 后才读取 cache。Python 操作返回不是 GPU 已完成；事件保障写后读依赖。官方 attention 后 `save_kv_layer` 只结束计时，不再发送；遗漏写入钩子会报错，不回退到晚发送。
- 入队前缓存逐层计算时间，SJF 出队后一次确定双向分组。P→D 网络 payload 仅包含 `[H,H+L)`，分组大小按 L 计算；pre 的 H=0。D→P 仍为 `[0,H)`。H 必须为已缓存且页对齐的前缀，上一轮未计算的 token 和不足一页的尾部计入 L，不能丢弃。
- 描述符保留 `token_count=H+L` 的完整前缀身份，新增 `token_start`、`history_identity`、`history_digest`；每层 payload 形状为 `[2,token_count-token_start,local_kv_heads*head_dim]`。D 校验会话、轮次、token 摘要后，将本机保留历史从旧 GPU 页复制到新请求页，再加载网络增量。不共享页所有权、不从网络重传 H；这不是零拷贝，D 的本机历史复制仍有成本。历史被淘汰时明确失败。
- D 仍按完整页复用，保留至少一个 token 重算以生成 logits，增量末尾未被复用的部分可能在 D 重算。同一 D 副本仍先完成历史导出 RPC，再执行本轮 D 请求。
- `timing_schema=3`，`kv_ready_path_schema=layer_entry_to_paged_kv_write_event_v3`。`kv_ready_seconds` 从 decoder 层入口到 KV 写入后的 event，包含外部历史等待；`kv_ready_excluding_external_wait_seconds` 扣除单独记录的 external_kv_wait。后者供 `fit_kappa.py` 使用；两个区间都可能包含发射空洞，不能解释为纯 kernel 时间。attention_kv 仍为复合区间。Nsight Systems 用于核对实际 kernel、事件和传输重叠。
- 拟合脚本过滤旧 schema，旧 κP 校准点不能沿用为新钩子结果。采样前清空配置中的旧 `kv_ready_calibration_points`，将旧 `kv_ready_intercept_seconds` / `kv_ready_seconds_per_token` 设为 null（保留旧实验数据供对比），采新日志后重新拟合。

本地验证覆盖写入通知先于 attention、异常后上下文清理、增量字节数及三轮 HTTP 闭环。模型和 GPU 操作为替身；尚无真实 CUDA 写入、跨流复制、双节点吞吐或 10% 预测误差的实测证明。服务器需用短/中/长输入、页边界长度、两方向不同分组，对照完整重算输出并用 Nsight 验证实际重叠。


从 WildChat-1M 或本地请求集构造 prefill / reprefill 混合批次，按 DOCX 公式估时、双队列短任务优先与防饥饿调度，并按队列总负载给 P 分配独占 GPU 组。真实后端使用 vLLM 0.11.0 V1、自定义层组 KV connector，以及独立的 P/D 服务。

**验证边界：当前开发机是 Windows，尚未完成两台 Linux GPU 的端到端联调。** 现有测试和 CLI 检查验证了调度、生命周期元数据与控制逻辑，不能证明实际 GPU KV 正确性或通信重叠收益。真实模式出错不会回退模拟模式。数据集用作推理工作负载，项目不训练模型参数。

## 能否直接部署实验

当前源码具备两机部署入口，可按下文启动服务并开始 GPU 联调，但不能承诺补全分组函数后就无需调试地完成实验。分组算法不是服务启动的前置条件：现在可以用 placeholder 或手工区间测试真实数据面。替换算法后应先检查层覆盖、组容量与实际 KV 数值，再比较性能。

| 项目 | 当前状态与实验条件 |
| --- | --- |
| 输入与调度 | 已有泊松到达、整批估时比例分卡、已到达任务 SJF 与防饥饿 |
| P/D 真实路径 | 已编写 vLLM 0.11.0 自定义 connector；未在 Linux GPU 实测 |
| 分组算法 | 默认每层一组；最终优化算法待替换，手工区间可用于基线 |
| 部署环境 | 两台 Linux NVIDIA GPU 服务器，兼容的驱动/CUDA 和足够显存；模型服务与 KV 服务需互通 |
| reprefill 数据 | `--mixed-workload` 可先真实预热 D，再以实际生成 token 构造下一轮；直接提交 reprefill 仍须已有匹配的 GPU KV |
| 实验范围 | 多 P 副本、多 D 完整模型副本、HTTP 暂存传输；不是 RDMA 或多节点 TP 部署 |

P/D 分别拉取同一固定版本的模型权重，不需要共享目录。P 和 D 都可以通过 endpoint 列表增加副本；推荐 `tensor_parallel_size: 1`，此时每张卡一个完整模型。D 使用 session 固定路由，历史 KV 留在对应副本，不同 session 可在不同 D GPU 并行 decode。最终验收需要确认服务能启动、传输 KV 数值正确、历史页保留/淘汰正确，以及 profiler 中确有计算与通信重叠；前两项通过后才适合采集性能结果。

## 当前执行流程

```mermaid
flowchart TD
    SRC[WildChat 多轮数据] --> PREP[可选 mixed-workload：真实首轮预热并读取 D 历史]
    PREP --> A[混合任务集：独立新会话及真实历史下一轮]
    A --> B[精确分词与整批输入校验]
    B --> ARR[按速率与种子生成泊松到达时间 / 默认同时到达]
    ARR --> H[真实 reprefill 校验 D 已有历史]
    H --> G[入口分组并保存逐层计算时间]
    G --> C[分类为 prefill / reprefill 两队列]
    C --> E[单任务估时：复用逐层计算时间之和]
    E --> F[按两队列总耗时比例分配 P GPU 组]
    F --> S[等待实际到达：各队列 SJF / 等待超窗优先]
    S --> K{请求类型}
    K -->|prefill| P[P vLLM 前向]
    K -->|reprefill| R[D 已有 GPU 历史按本任务层组导出]
    R --> P
    P --> L[逐层加载历史 / 在组末层触发异步发送]
    L --> O[后续层计算与前面层组传输尝试重叠]
    O --> W[等待 P 必要传输完成]
    W --> NEXT[P 副本继续取下一任务]
    W --> D[D 加载 P KV 并 decode]
    D --> CACHE[保留 D 原 GPU KV 页 / 按会话 LRU 淘汰]
    D --> T[返回文本与实际时间 / 清理临时传输对象]
```

默认整批同时到达；使用 `--arrival-rate` 时，第一个任务在 0 秒到达，后续间隔服从指数分布，`--arrival-seed` 固定到达间隔（不保证 GPU 生成跨运行完全一致）。队列不会提前取走未来任务，已到达任务再按预计处理时长短任务优先，等待超过窗口的任务优先；这是非抢占式防饥饿，不是最大响应时间保证。阶段时间可用于分析排队与端到端耗时，通信重叠需要结合 connector trace 和 GPU profiler 验证。

分卡以一个 vLLM 副本的 TP GPU 组为最小单位。两队列均非空时至少需要两个 P 副本；组之间不共用 GPU。所有请求包括未来到达请求都参与整批负载估算；当前批次内配额固定，不动态转借空闲组。P 分卡只为已启动副本指定消费队列。D 使用 `d_endpoints` 配置多个完整模型副本，同一 session 固定路由到一个副本，不同副本可并行 decode；D 副本数量不要求和 P 相同。

## 真实混合实验：自动预热后统一泊松到达

完整更新、两机配置、平台资源和四个模型启动命令见 [混合实验部署与启动](deploy/two-node/混合实验部署.md)。该文档分别说明管理平台和直接 SSH 两种方式。

在 P 运行，或作为 P 上 CPU=2、内存=8GB、GPU=0 的平台任务提交：

```bash
bash /home/user/qwen-pd-serving/deploy/two-node/run-mixed.sh 2 42 2 2 100 512
```

六个参数依次是合计到达率 λ、随机种子、正式 prefill 数、正式 reprefill 数、扫描 WildChat 对话数、原始 prompt token 上限。示例下载转换数据，等待全部服务就绪，先执行 2 个真实首轮预热，再将 2 个新会话 prefill 与 2 个已有历史 reprefill 混合，正式以 λ=2 任务/秒到达。可以先提交控制任务，随后启动模型；脚本最多等待 24 小时。模型仍各自占用平台分配的一张卡，控制任务不占 GPU。

已有保留 messages 的原始 WildChat 转换文件时，可使用底层入口：

```bash
python main.py outputs/source.jsonl --backend vllm --pd-config configs/pd.local.yaml --mixed-workload --prefill-count 2 --reprefill-count 2 --arrival-rate 2 --arrival-seed 42 --metrics-output outputs/metrics.csv --plan-output outputs/plans.json
```

该入口需要两种任务数均大于零、至少两个 P 副本，以及足够多的独立会话和多轮会话。程序先查询每个 D 的实际历史页容量，保守检查整个实验的历史占用；不足直接报错，不伪造历史或静默减少任务。一次只运行一个控制任务，容量查询不是并发预留锁。

reprefill 保留 D 的原始 token IDs，拼接下一条用户消息；H 向下对齐完整 KV 页，未计算尾 token 和不完整页归入 L，在 P 重算。分组仍在正式任务出队时调用，按配置选择论文合并策略或 placeholder 每层一组。两类任务共同参与一次整批估时和比例分卡，之后只调度已到达任务；不会在批次中动态调整配额。

脚本输出在唯一的 `outputs/mixed-run-*/` 目录：`metrics.csv` 为正式批次；`preparation/运行ID/warmup.csv` 为独立预热，另有真实历史、源会话映射、实际回答、混合任务及到达时间文件。两阶段 experiment_id 不同。相同种子固定混合顺序和到达间隔，不保证不同预热运行生成完全一致的回答。重复运行会积累历史；必要时重启两个 D，再重新预热。D 重启后不能直接重放旧 reprefill 并假设历史仍在。

本次更新两机都要上传并重启四个模型进程，以加载新的历史 capacity API；已健康运行的 KV 服务可以保留。更新包不覆盖服务器 `configs/pd.local.yaml`、模型配置或认证文件。具体上传命令和配置核对见上面的部署文档。

## 三种入口

| 入口 | 行为 |
| --- | --- |
| 默认 / `--backend simulated` | 真实输入和调度、同一分组入口，P/D 与 KV 为模拟对象 |
| `--plan-only` | 离线预览层组，不连接 P/D，也不要求 D 缓存已存在 |
| `--backend vllm` | 连接两机真实 vLLM；读取真实 KV、返回实际生成文本 |

```powershell
python -m pip install -e ".[data]"
python main.py wildchat --limit 10
python main.py https://huggingface.co/datasets/allenai/WildChat-1M --limit 10
python main.py wildchat --limit 10 --output outputs/wildchat.jsonl --prepare-only
python main.py wildchat --limit 10 --plan-only --plan-output outputs/plans.json
python main.py data/example_requests.jsonl --p-gpu-count 8
python main.py data/example_requests.jsonl --arrival-rate 20 --arrival-seed 42 --p-gpu-count 8
```

`--arrival-rate` 按泊松过程生成任务到达，单位是任务/秒；`--arrival-seed` 控制可复现实验。启用后，调度器不会提前消费未来到达的任务，输出计时中的 `arrival_at` 会保留生成的到达时间。不传该参数时仍按整批同时到达运行。

需要 Python 3.11+。直接运行 main.py 不需要设置 PYTHONPATH。`limit` 是对话数，不是请求数；默认读取 100 段对话。首轮 H=0，后续轮的 H 是历史 token 前缀长度，L 是新增输入 token 数。真实模式要求 `L + H == len(token_ids)`、有效 `session_id` 和非负 `turn_index`。已有 example_requests.jsonl 是调度样例，不能冒充真实 token/KV。

## D GPU 历史缓存：已确认的语义

reprefill **只使用 D 已经存在的 GPU KV**。缺失、LRU 淘汰、历史版本或 token 前缀不匹配时明确失败，不在 D 根据历史文本临时重算。

D 正常完成 decode 后，connector 告诉 vLLM 保留原 GPU KV 页。缓存保存会话的各历史版本；达到页预算时淘汰最久未使用的整个会话，再由 vLLM scheduler 回收页。异常或取消的请求不保留。D 重启后显存缓存消失。

`history_max_tokens` 是历史页预算的 token 容量上限（默认 8192），不是会话数。实现还会为一个最大长度活动请求预留 GPU 页；实际预算取配置上限和剩余容量的较小值。若没有可用历史容量则启动报错。单个会话超过预算也会被淘汰，不保证所有生成结果都有持久历史。

最后采样出的 token 尚未经过前向，因此没有 KV。历史查询返回 `token_ids` 与 `computed_tokens`；下一轮 H 不得超过实际计算的前缀长度。未计算尾部和新输入属于下一轮 L。vLLM 完整页复用还会重算不足 16 token 的尾页；“缺失不重建历史”不表示逐 token 零重算。

**WildChat 的历史 assistant 文本通常不同于 D 实际生成的回答。** 下载数据集不会自动产生匹配的 D 显存历史。真实混合批次假设所有 reprefill 的历史在批次到来前已存在；不会依赖同批中的某个 prefill 恰好先完成。首次可提交只有首轮的真实任务，之后外部数据流根据实际生成的 token 构造后续请求。原始 WildChat 多轮文本可直接用于模拟调度或离线分组预览；在真实缓存不匹配时会失败。

历史驻留在 GPU。HTTP 暂存服务只存本次分组传输副本，发送仍经过 pinned CPU staging 和 TCP；这不是 CPU 历史缓存，也不是 GPU Direct/RDMA。

## 分组函数

真实批处理在入队前调用 `PDConfig.plan_request(..., defer_grouping=True)` 缓存纯计算向量，SJF 出队后再次调用入口复用向量确定 `TaskLayerPlan` 的分组。`p_to_d` 和 `d_to_p` 各自包含连续层区间，使用零基层号、左闭右开。worker 必须遵守该任务的分组。

模拟 CLI 同样在入队前调用该入口，以 `require_token_ids=False` 允许已有调度样例只提供 L/H。模拟 P 按 p_to_d 生成 KVChunk，模拟 D 历史按 d_to_p 生成 KVChunk；没有模型前向、实际张量或耗时模拟，不能据此估计真实通信收益。真实路径始终保留精确 token 校验。层组改变 KV 发布/加载边界，模型依旧逐层执行，不将整组 Transformer 层合并为一个 kernel。

实际分组入口为 `runtime/layer_planner.py` 的 `group_task_layers`。`plan_request` 把任务 L/H、模型维度、调度器的四个耗时系数、KV 布局和通信参数显式传给它，便于后续直接实现依赖这些参数的算法。

| 参数 | 填写位置与单位 |
| --- | --- |
| projection_coeff / attention_coeff | cost_model.yaml，秒/公式运算量；采用 DOCX 同一计算 α 时填同值 |
| linear_coeff / history_coeff | cost_model.yaml，秒/token；分别对应 γ₂ / γ₁ |
| kv_ready_intercept_seconds / kv_ready_seconds_per_token | pd.yaml 的 grouping，κ(L)=φ₀+φ₁L，分别为秒、秒/token |
| bandwidth_bytes_per_second / launch_seconds | pd.yaml 的 grouping，byte/s 和秒/组；传输 β=1/带宽，传输 α=启动开销 |
| layer_compute_weights | pd.yaml 的 grouping，逐层相对权重，null 表示等权 |

φ₀/φ₁ 必须成对填写，并满足 `0 < κ(L) ≤ 每层计算时间`。当前配置使用实测值；φ₀ 同时写入 `cost_model.layer_fixed_seconds`，用于调度 P 阶段排序，分组配置中的 κ 只表示 KV 就绪位置。κ 会随计划的 `kv_ready_seconds` 返回，目前仍不改变占位分组、旧 DP 或实际发送钩子。L/H 来自输入，模型维度/KV heads/head_dim/dtype/TP 来自配置，无需重复填写实验系数。

```yaml
grouping:
  strategy: prefill_pipeline
  reprefill_strategy: reprefill_pipeline
  bandwidth_bytes_per_second: 1000000000
  launch_seconds: 0.001
  kv_ready_intercept_seconds: null
  kv_ready_seconds_per_token: null
  max_group_bytes: 67108864
  layer_compute_weights: null
  p_to_d_ranges: null
  d_to_p_ranges: null
```

`prefill_pipeline` / `reprefill_pipeline` 实现上文论文合并策略，支持 κ 就绪预测；`placeholder` 为每层一组基线，`auto` 为旧独立双向 DP。手工连续区间优先。实际发送在组末层 paged KV 写入后触发，通信收益需实测。

`--plan-only` 会提前计算用于预览；真实运行中的 `--plan-output` 在批次成功后保存实际派发时生成的计划。

## 两台 Linux GPU 服务器部署

针对当前 P=2 x RTX A6000、D=2 x RTX A5000 的完整配置、双 D SSH 脚本、平台探测与五个任务提交命令，见 [两节点部署操作](deploy/two-node/部署操作.md)。此方案包含 P 物理 GPU 2/3、D 1/3 的初始配置；当前占用及平台隔离方式需现场核实。

固定支持 Qwen2/Qwen2.5 稠密 attention、相同模型/revision/dtype/TP、FLASH_ATTN NHD、PP=1。启动器固定 eager、关闭 prefix caching/async scheduling，每个副本 max_num_seqs=1。启动器请求关闭 chunked prefill，但兼容 vLLM 最终重新启用该开关：token budget 必须覆盖最大上下文，long_prefill_token_threshold=0，并在实际调度时校验完整 prompt 单步完成；仍不支持真正的多步分块 prefill。不支持 CUDA graph、异构 TP、MLA、抢占恢复。

真实服务的 TP 取自 pd.local.yaml 的 tensor_parallel_size，P 卡数取自 p_endpoints 的数量乘 TP，D 卡数取自 d_endpoints 的数量乘 TP；model.yaml 的 clusters 配额用于模拟入口，不决定真实服务的 TP。要让 P/D 卡数按配置扩展，使用 TP=1 并为每张卡增加一个 endpoint；TP>1 时总卡数仍须是 TP 的整数倍。Qwen2.5-7B 的 4 个 KV heads 在当前实现中要求 TP 为 1、2 或 4。每个副本的 GPU ID 必须独占，P/D ID 均使用各节点的本地物理编号，允许 P 使用 2/3 或非连续设备号；真实 runner 按 endpoint 顺序映射内部调度组。每个副本的 TP 都在单台服务器内。

例如 `tensor_parallel_size: 1` 时，P 配置 4 个 endpoint 就使用 4 张 P 卡，D 配置 2 个 endpoint 就使用 2 张 D 卡；要改成 4 张 D 卡，只需再增加两个 `d_endpoints` 项并分别设置端口和本机 GPU ID。若设置 `tensor_parallel_size: 2`，每个 endpoint 占用 2 张卡，因此 4 个 P endpoint 和 2 个 D endpoint 分别使用 8 张 P 卡和 4 张 D 卡。每个 endpoint 必须对应一个已启动的进程，`--index N` 必须与列表下标一致；运行中不能动态增删副本。

1. 两机安装项目：

```bash
python -m pip install -e ".[data,vllm]"
```

2. 两端使用相同 model.yaml，将 Qwen/Qwen2.5-7B-Instruct 的 revision 固定为相同的 40 位 commit：

```bash
python -c 'from huggingface_hub import model_info; print(model_info("Qwen/Qwen2.5-7B-Instruct").sha)'
```

3. 将 pd.yaml 复制为 pd.local.yaml，填写 P/D 地址、GPU ID、token 文件路径。P/D 各自拉取相同版本权重；无需共享目录。P 至少两个副本才能并发服务两类队列；两端 TP 一致。按实际显存调整 TP、max_model_len 和 history_max_tokens。

4. 生成一次认证文件，再安全复制到 P、D、CLI 各自配置的路径：

```bash
python -c 'import secrets; from pathlib import Path; p=Path("secrets/pd-token.txt"); p.parent.mkdir(exist_ok=True); p.write_text(secrets.token_urlsafe(32))'
```

5. D 节点启动临时传输服务，并为 `d_endpoints` 中每个副本启动一个模型进程。下面假设配置中有两个 D endpoint；如果只配置一项，只启动 `--index 0`：

```bash
python -m pd_serving.runtime.kv_server --host 0.0.0.0 --port 60010 --root kv-store --token-file secrets/pd-token.txt
python -m pd_serving.runtime.serve --config configs/pd.local.yaml --role d --index 0
python -m pd_serving.runtime.serve --config configs/pd.local.yaml --role d --index 1
```

6. P 节点分别启动各副本：

```bash
python -m pd_serving.runtime.serve --config configs/pd.local.yaml --role p --index 0
python -m pd_serving.runtime.serve --config configs/pd.local.yaml --role p --index 1
```

启动器只设置新子进程的设备/后端/认证配置，不修改系统环境变量。默认 `--gpu-binding physical` 使用配置 GPU ID，父进程设置了 CUDA_VISIBLE_DEVICES 时禁止选择列表之外的卡。调度平台每个副本独立申请 TP 张卡：`--gpu-binding inherited` 要求显式可见设备列表；`--gpu-binding platform` 原样保留平台设备视图，包括未设置 CUDA_VISIBLE_DEVICES 的情况，实际启动前通过独立 PyTorch 子进程检查可见卡数恰好为 TP，并输出 GPU UUID。已确认 gpunode1 平台勾选物理卡 2 后，任务 cuda:0 的 UUID 与物理卡 2 一致，适用 platform 模式；D 节点仍需独立确认。添加 `--dry-run` 可查看绑定模式及命令，不探测实际 GPU、不加载模型、不读取凭据。

7. 使用外部数据流准备的真实请求集运行（reprefill 历史必须已在 D）：

```bash
python main.py /path/to/requests.jsonl --backend vllm --pd-config configs/pd.local.yaml --plan-output outputs/plans.json
python main.py /path/to/requests.jsonl --backend vllm --pd-config configs/pd.local.yaml --arrival-rate 20 --arrival-seed 42 --plan-output outputs/plans.json
```

启动命令使用项目的 `runtime.vllm_api` 包装 vLLM 官方服务，增加受认证保护的 `/v1/pd/history/describe`、`/v1/pd/history/export` 和 `/v1/pd/history/capacity`，并加载 HistoryWorkerExtension。绕开此启动器直接启动普通 vLLM 不具有这些历史接口。

### 部署后验收顺序

1. 用 `--dry-run` 检查每个服务的 GPU 组、TP、端口和启动参数，再实际启动服务，确认模型身份与 KV 服务健康检查通过。
2. 用精确 token IDs 的首轮 prefill 请求和手工层组跑通 P→D；与相同模型、dtype、prompt 和采样设置的单体 vLLM 比较输出，并检查导出/导入 KV 的数值误差。
3. D 完成后通过 history/describe 获取实际 token_ids 与 computed_tokens，据此准备后续轮次。H 不超过 computed_tokens，未计算尾部和当前新增输入计入 L；检查 D→P→D 的 reprefill，以及 LRU 淘汰后确实报缓存缺失。
4. 使用相同任务集、泊松速率/种子、TP、上下文长度和输出预算，对比每层一组、手工多层组及最终算法。校准 cost_model 和通信参数，使用 trace/CUDA profiler 检查计算与拷贝/网络重叠，再记录吞吐和请求延迟。

不同的手工组要满足 max_group_bytes；真实 P→D 导出的是 [H,H+L) 增量 KV。长上下文的大组可能超过默认 64 MiB，需在实验前检查，不会自动拆分算法返回的组。

## 估时与记录

```text
gamma(L,H) = a_proj * (8*L*d² + 6*L*d*d_ff)
             + a_linear*L
             + max(a_attn*4*d*(L*H + (L²+L)/2), a_history*H)
T_task = num_layers * gamma(L,H)
```

gamma 是 DOCX 的纯公式项；运行时使用 `gamma + layer_fixed_seconds` 作为 P 单层估时，`layer_fixed_seconds` 对应 phi0。CostModel.estimate_layer 返回带固定项的单层时间；estimate 返回整任务 P 时间。该估值不包含排队、P/D 传输和 D decode。

短序列可能比中等长度更慢：FLOP 公式单调增加，但实际 CUDA 会受到 kernel 选择、发射、同步和测量扰动影响。`cost_model.yaml` 的
`calibration_points` 是同一 P GPU、模型、dtype、TP 和启动参数下的 `(L, 单层实际秒数)` 校准点。它按 log(L)/log(t) 插值后只修正
H=0 的长度残差；历史 H 仍按论文公式计算。没有足够重复测量时不要跨硬件复用这些点，可用
`python fit_layer_calibration.py test_data/data.md` 重新生成片段。校准点只保证插值训练集，最终应使用独立批次验收 MAPE 和 p95
相对误差均不超过 10%。

论文中的 `κ_P` 是单层从开始计算到 KV 可以发送的就绪时间，不是完整层时间。开启 measurement 后，P 侧会记录
`kv_ready_seconds`（当前为 `wait_for_layer_load` 到 `save_kv_layer` 的钩子区间，并非层入口到最早 KV-ready，不能直接等同论文 κP）；可用
`python fit_kappa.py 'logs/calibration*.jsonl'` 按 `(L,H)` 输出
`grouping.kv_ready_calibration_points`。配置了校准点后，P→D 分组 DP 使用
`τ_m(k)=τ_c(k)+t_c(k)-γ_P+κ_P` 的就绪时刻；没有精确点时才回退到
`kv_ready_intercept_seconds + kv_ready_seconds_per_token*L`。`κ_P` 必须和模型、GPU、dtype、TP、vLLM 参数绑定，不能跨 A6000/A5000 复用。

CLI 输出每任务 estimated_seconds、arrival_at、dispatched_at、p_started_at、p_finished_at、completed_at。时间使用同批次的相对时钟；P 时间包括 RPC/worker 等待，不等同纯 GPU kernel 时间。DatasetRunResult.timings 保存同样数据。

arrival_at 为实验到达时间，dispatched_at 在分组前记录；p_started_at 可能早于 D 历史导出完成，p_finished_at 是 P worker 返回时间，p_stage_finished_at 包含 P→D 传输后的时间。d_started_at/d_finished_at 记录 D 阶段 RPC（含锁排队），可能与 P 阶段重叠，不能将两阶段耗时相加。completed_at 在 D decode 及成功清理后记录。默认不启用逐层 QKV kernel 计时；启用下文 measurement 后，P 会输出 CUDA 层计时，D decode 仍没有逐 kernel 计时。模型下载、分词、服务检查和批次预检查不属于这些阶段计时。

## α 参数校准数据

项目可输出计算公式和传输公式两套原始数据。默认关闭测量；真实 P/D 运行时在 `pd.local.yaml` 打开：

```yaml
measurement:
  enabled: true
  path: logs/calibration
  warmup_requests: 3
```

重启 P/D 服务后运行：

```bash
python main.py requests.jsonl --backend vllm --pd-config configs/pd.local.yaml --metrics-output outputs/alpha-calibration.csv
```

任务 CSV 每行包含 `L`、`H`、`projection_work`、`attention_work`、`linear_tokens`、`history_tokens`、TP、层分组、排队、历史处理、P RPC 和端到端时间；同目录 `.meta.json` 保存模型、revision、dtype、TP、到达率、随机种子和分卡绑定。模拟模式也能输出控制面 CSV，但不能用于校准 GPU α。

P/D 节点的 `measurement.path` 会产生 `*.jsonl` 原始记录。`compute_interval` 是 P 前向每层的 CUDA Event 时间，包含 `qkv_proj`、`attention_kv`、`o_proj`、`mlp` 和 `layer`；`transfer_group` 是每个层组的字节数、拷贝、序列化和 HTTP 收发时间。记录带有 request、experiment、namespace、rank、层区间、L/H、GPU、模型 revision、TP 和 vLLM 版本，可按 namespace/group 配对两端数据。

计算侧应使用 CUDA `compute_interval` 拟合：

```text
t_layer = alpha_proj * projection_work
        + alpha_linear * linear_tokens
        + max(alpha_attn * attention_work,
             alpha_history * history_tokens)
```

共享 α 必须直接拟合 `α*projection_work + γ₂*L + max(α*attention_work, γ₁*H)`；max 分支不能预先合并为普通线性回归。传输侧用不同组大小拟合 `t = alpha_transfer + beta_transfer * wire_bytes`；不要把完整 `ready_hook_to_published_seconds` 当成纯网络时间。`warmup=true` 行应排除。CUDA hooks 会增加少量开销，校准完成后关闭 measurement 再做正式性能对比。

## 验证和已知限制

```powershell
python -m unittest discover -s tests -v
python -m compileall -q main.py src
```

已在 CLI 检查原有 17 项测试、分组调用顺序、P 不等待 D 完成、实际时间记录和缓存 LRU/历史前缀边界，未新增测试文件。GPU 原页保留/回收、各 TP rank 一致性、跨机 KV 数值正确性仍需 Linux 联调。

D 历史登记通过请求结束后的 connector metadata 传递。核对 vLLM 0.11.0 源码后确认，其无模型前向的收尾步骤也会调用 start_load_kv；因此不需要额外提交一个模型请求来登记历史。该源码检查不是实际 GPU 生命周期验收。

P→D 上传在组末层开始；D 在 P 传输 ready 后进入 decode。D→P 当前先从 D GPU 导出各组到 D 本地临时服务，再由 P 按层预取。因此不是两端同时执行的全流水最优方案。HTTP 线程存在不等于已获得加速。

发生错误会通知分组等待者，排空控制面持有的操作后清理临时对象；取消 HTTP 等待不能自动终止远程 GPU。超时或服务崩溃后的未知状态需重启相关模型进程后重新实验。成功时保留 D GPU 历史。没有自动重试或跨重启恢复。

trace_path 输出各 rank 的组就绪、发送、接收、层等待和历史保留事件。两机 monotonic 时间不能直接相减；需要用 CUDA profiler 验证计算与通信重叠，并用相同 token IDs 对照单体 vLLM 的确定性输出。

## GitHub 文件

提交 main.py、pyproject.toml、README.md、API接口说明.md、.gitignore、示例 configs、src/pd_serving 源码、tests 源码及小型 data/example_requests.jsonl。PD传输流水线.docx 为可选设计文档。

不要提交模型权重、真实数据集、secrets、*.local.yaml、kv-store、logs、outputs、虚拟环境、__pycache__ 和 *.egg-info。

两节点部署端口采用开放范围 60000–60100：D0=60000、D1=60001、P0=60001、P1=60002、KV=60010；模板使用内网 P=192.0.2.4、D=192.0.2.5。两机配置需一致，KV 监听端口须与 store_url 一致，修改后重启对应服务。服务器本地配置不会被更新包覆盖，需同步修改。

健康检查支持 `python -u deploy/two-node/check_health.py --wait --timeout 86400 --interval 30`：未就绪自动重试，默认最多等待 24 小时，每次检查上限 60 秒；全部 KV/P/D 检查通过输出 READY 并正常退出，超时失败退出。可在 P 平台提交独立 CPU 任务（1 核、2GB 内存、0 GPU），无需人工等待模型排队完成。它只检查就绪状态，不自动发起实验。

## 已有本地数据：等待服务后自动执行

在 P 上执行 `bash deploy/two-node/run-local-mixed.sh`，默认读取已验证的 `outputs/wildchat-source.jsonl`，每 30 秒检查全部 KV/P/D 服务，最多等待 24 小时；检查通过后只执行一次真实预热和 2+2 混合实验，不重新下载 WildChat。检查超时、配置错误或实验失败均以非零状态退出，不自动重跑实验。

完整参数：

```bash
bash deploy/two-node/run-local-mixed.sh outputs/wildchat-source.jsonl 2 42 2 2
```

参数依次为本地数据路径、合计到达率、随机种子、正式 prefill 数、正式 reprefill 数；相对数据路径以项目根目录为基准。可通过本次进程的 PD_PYTHON 指定解释器。服务请求单独去除代理，不修改系统环境。

使用 tmux 挂起：先 `tmux new -s pd-local-experiment`，再运行脚本；Ctrl+B 后按 D 脱离，之后 `tmux attach -t pd-local-experiment` 查看。不要同时在平台重复提交控制任务。平台也可提交此脚本，P 节点申请 CPU=2、内存=8GB、GPU=0。

日志及结果保存在唯一的 `outputs/mixed-local-*/`：health.log、experiment.log、metrics.csv、plans.json、arrivals.jsonl 和 preparation/。α 的节点原始计时仍要求启动模型前启用 measurement，保存在两机 logs/calibration*.jsonl；脚本在实验后自动拟合计算 α、γ₁、γ₂，并写入本次目录 fit/。新版计时须重启模型服务才生效。


## 混合实验自动拟合计算 α、γ₁、γ₂

原流程保持不变：真实历史准备 → prefill/reprefill 混合泊松到达 → 分类队列、估时、SJF/防饥饿和按总估时分卡 → 逐请求分组 → vLLM P 计算、分组 KV 传输、D 解码。拟合在实验结束后离线执行，不改变当前批次、分组函数或在线参数。

按论文的单层模型联合拟合三个非负参数：

```text
Xp = 8 L d² + 6 L d d_ff
Xa = 4 d [L H + L(L+1)/2]
t_layer = α Xp + γ₂ L + max(α Xa, γ₁ H)
```

- α：秒/FLOP，投影/FFN 与注意力计算共享的有效计算系数。
- γ₁：秒/历史 token，历史 GPU KV 读取项；不是 D→P 网络传输系数。
- γ₂：秒/新增 token，公式中的线性项。

P 的 `compute_interval` 层记录增加 `timing_schema=2`、`external_kv_wait_seconds` 和 `layer_model_seconds`。后者为整层 CUDA 区间减去该层历史加载等待区间，包含 QKV、注意力/KV 写入、输出投影、MLP 等工作。等待区间使用计算流上的 CUDA event 包围 connector 的历史等待，扣除的是落在该层中的等待，而不是整个 HTTP 请求时长。CUDA event 区间仍可能包含 CPU 发射间隙和并发资源竞争，不能解释为硬件单条浮点指令的延迟。按论文 FLOPs 计算，未另行修正 Qwen GQA 的实际运算量。

拟合器按物理 GPU UUID、模型/revision、dtype、TP/rank、配置指纹和 token budget 分开处理数据，默认不合并不同卡。每个完整请求的全部层取平均作为一条样本；不把每层视为独立请求。过滤预热、旧格式、实际分块、重复、异常和缺层记录。当前实验仍要求整 prompt 单步前向，不通过此修改开启 chunked prefill。

采用多初值非负稳健拟合，对不同 L/H 档位平衡权重；同会话划入同一训练或留出集，并按会话 bootstrap 输出 95% 区间。会报告参数局部可辨识性、两个 max 分支覆盖、留出误差、L/H 范围和预热/异常排除数量。这些检查用于实验诊断，不保证参数具备跨负载通用性。

固定一个模型的 `d_model/d_ff` 后，`projection_work` 与 `L` 严格共线，因此 `alpha_proj` 与 `gamma2` 没有唯一分解。拟合器实际先估计
可识别的总 token 系数，再用 `alpha_proj=token_coeff/(8*d²+6*d*d_ff), linear_coeff=0` 写成规范配置；这不会改变预测值，避免把不可识别的两个数当成物理结论。

### 更新和运行

两台服务器同步本次更新包中的源码。保留各自的 `configs/pd.local.yaml`、`configs/model.yaml`、secrets 和数据。两端本地 PD 配置启用以下测量，并重启四个模型服务；KV 存储服务无需因此重启：

```yaml
measurement:
  enabled: true
  path: logs/calibration
  warmup_requests: 3
```

只在 P 的 pd-serving 环境添加拟合依赖，使用已有本地数据运行原脚本：

```bash
cd /home/user/qwen-pd-serving
/home/user/miniconda3/envs/pd-serving/bin/python -m pip install -e '.[calibration]'
bash deploy/two-node/run-local-mixed.sh
```

此脚本仍等待服务就绪、准备真实历史、执行原混合流程，结束后自动拟合 P 本机的 `logs/calibration*.jsonl`。只改代码不能让已经运行的旧控制脚本获得新步骤；需要等它结束后手动拟合，或停止旧控制任务后重新启动一个控制任务，避免重复实验。服务启动之前设置 measurement，已经运行的服务需要重启。

默认 2+2 是流程验证，不足以验收三个参数。可以增加脚本第 4、5 个参数（pre/repre 数量），或用不同种子重复混合实验；数据源需提供足够不同会话和多轮对，D 历史容量也必须足够，容量预检查失败时不要强行运行。应覆盖多种 L、H 和两种主导分支；不是单纯增加相同长度请求的数量。每张 P 卡的分组结果单独检查：某张卡一直只执行 prefill 时，该卡的 γ₁ 不能由这些样本确定。

也可以随时仅运行离线拟合，不占模型 GPU：

```bash
/home/user/miniconda3/envs/pd-serving/bin/python -u -m pd_serving.runtime.fit_cost_model   --input 'logs/calibration*.jsonl'   --output outputs/calibration-fit --bootstrap 100 --seed 42
```

`--input` 支持多个文件名/通配符模式；通配符加引号。`--bootstrap` 默认 100，`--seed` 默认 42，`--output` 默认 outputs/calibration-fit。拟合器按 GPU UUID、GPU 型号、模型、精度、TP 和运行时版本分组，并拟合 `alpha_proj`、`alpha_attn`、`gamma1`、`gamma2` 和 `phi0`；留出集 MAPE 与 p95 相对误差都不超过 10% 才生成 candidate。不需要收集 D 日志即可拟合 P 计算参数；通信启动开销与带宽仍须单独分析 transfer_group。

### 输出与参数使用

每次自动运行在唯一的实验目录内新增 `fit.log` 和 `fit/`：

| 文件/字段 | 含义 |
| --- | --- |
| fit_result.json | 文件来源、排除统计、各卡各配置的诊断参数、样本量、区间、分支覆盖和独立验证误差 |
| group-N.csv | 每请求实际 L/H、平均单层秒数、拟合秒数、残差及留出预测（仅留出请求有值） |
| group-N.candidate.yaml | 通过全部验收条件才生成的五个 cost_model 字段，作为人工配置参考 |
| no_usable_samples | 没有新版有效测量，不产生估计 |
| diagnostic_only | 有诊断估计，但至少一项验收未通过；不能当作可靠参数 |
| candidate_available | 至少一组通过当前验收；仍需核对具体 GPU/配置与实验负载 |

`diagnostic_estimates` 中的 `alpha_proj_seconds_per_flop`、`alpha_attn_seconds_per_flop`、`gamma1_seconds_per_token`、`gamma2_seconds_per_token`、`phi0_seconds_per_layer` 为拟合结果。少于 12 个有效请求、Jacobian 秩不足、只覆盖一个主导分支、验证数据不足、留出 MAPE 或 p95 相对误差超过 10%、置信区间宽或优化未收敛，均不导出候选配置。置信区间至少需要 20 次 bootstrap；默认 100。数据不支持某个参数时，诊断估计可能随初值/样本波动，必须结合 warnings 阅读。

候选片段对应：`projection_coeff=alpha_proj`、`attention_coeff=alpha_attn`、`history_coeff=gamma1`、`linear_coeff=gamma2`、`layer_fixed_seconds=phi0`。它不是完整配置文件，不能覆盖整个 cost_model.yaml。人工审阅后只更新对应五个字段；维度、层数和其他调度配置保留，下一次实验读取新配置。拟合器不会自动修改任何运行配置，因此实验期间保持原有调度行为。重复使用同一拟合输出目录会替换报告和对应 CSV，并清除旧 candidate 文件；归档请选新目录。


## 双向流水线修复（2026-10-27）

两方向都直接使用入口 `layer_plan`，提前传递描述符、逐组等待原子发布，取消接收端启动前的全局 ready 屏障。协议升级为 `pd-grouped-v3`，D KV 服务及全部 P/D 进程必须一起更新重启。实现边界、计时变化和服务器验收见 [流水线修复与验收](流水线修复与验收.md)。本地测试不代表已完成真实 GPU 重叠验收。

## 2026-11-02：论文分组合并策略接入

以 `PD传输流水线实现.docx` 和 GitHub MYPD 的 `4b4eb49` 为依据。合并边界经确认采用 `1 ≤ k ≤ N−2`，第一组也参与；这是相邻合并启发式，不保证任意输入的全局最优。

真实批处理在入队前仅缓存逐层纯计算时间，参与资源分配和 SJF。SJF 出队后、任何历史导出或模型 RPC 前，一次确定双向分组；随后全链路复用同一个计划，不重复求 gamma。pre 用 `prefill_pipeline`；repre 用 `reprefill_pipeline`，D→P 默认每层一组，P→D 按条件合并。显式手工区间优先。

计算每组 `t_m = launch_seconds + byte_size / bandwidth_bytes_per_second`，扫描当前组的 `τ_c(k+2) − τ_m(k) < launch_seconds`；满足且容量允许就合并 k、k+1，重算时间线并从第一组重新扫描。常规扫描收敛后，若还有至少两组且容量允许，单独试合并最后两组一次。仅当 `max(P 计算结束, P→D 传输结束)` 严格提前时采用合并结果，不继续向前合并。手工指定的出站区间不参与这两步。

P→D 仅发送新增 `[H,H+L)` 的 KV，大小按 L；D→P 发送 `[0,H)`，大小按 H。合并 P→D 不能删掉组内物理层的历史到达等待。

两种任务均使用组末层的 `layer_start + κP` 作为预测就绪点；κ 未校准时保守取该层结束，不填写假值。实际发布由 paged KV 写入后的 CUDA 事件/钩子驱动，不等待 attention 完成；预测时间不用于提前读取尚未完成的 KV。`compute_total_seconds` 只含计算，repre 的 `estimated_reprefill_finish` 含历史等待但不含出站尾部，`estimated_prefill_finish` 为计算与出站都完成的时刻。

建议配置：

```yaml
grouping:
  strategy: prefill_pipeline
  reprefill_strategy: reprefill_pipeline
```

带宽、启动开销、κ 和 GPU 编号须沿用本机有效配置并单独标定。`placeholder` 保留作每层一组基线，`auto` 保留旧 DP；它们不等同于本次论文策略。两段 gamma 公式与参数拟合未在本次改动中重新标定，不能据此声称预测误差已达 10%。测试采用 CPU 张量替身验证协议和三轮增量 KV 往返；真实双机 GPU 重叠与性能仍需实测。

