# 接口说明：双队列调度、层分组与 vLLM GPU 历史

## 2026-10-31：paged KV 写入后发送与增量协议 v3

当前实现覆盖本文件中关于旧 attention 后发送钩子和完整 H+L 回传的历史描述。协议为 `pd-grouped-v3`；模型服务指纹包含协议与钩子版本，D 的 KV 服务和两端全部模型进程必须同步更新、重启，重新建立历史。

- 仅适配 vLLM 0.11.0、Qwen2、eager、FLASH_ATTN NHD。worker 内包装 FlashAttention 的 `reshape_and_cache_flash`：缓存写入操作提交后，立即在同一计算流记录 event，向后台提交组末层发送任务，然后继续 attention。发送流 `wait_event` 后才读取 cache。Python 操作返回不是 GPU 已完成；事件保障写后读依赖。官方 attention 后 `save_kv_layer` 只结束计时，不再发送；遗漏写入钩子会报错，不回退到晚发送。
- 入队前缓存逐层计算时间，SJF 出队后一次确定双向分组。P→D 网络 payload 仅包含 `[H,H+L)`，分组大小按 L 计算；pre 的 H=0。D→P 仍为 `[0,H)`。H 必须为已缓存且页对齐的前缀，上一轮未计算的 token 和不足一页的尾部计入 L，不能丢弃。
- 描述符保留 `token_count=H+L` 的完整前缀身份，新增 `token_start`、`history_identity`、`history_digest`；每层 payload 形状为 `[2,token_count-token_start,local_kv_heads*head_dim]`。D 校验会话、轮次、token 摘要后，将本机保留历史从旧 GPU 页复制到新请求页，再加载网络增量。不共享页所有权、不从网络重传 H；这不是零拷贝，D 的本机历史复制仍有成本。历史被淘汰时明确失败。
- D 仍按完整页复用，保留至少一个 token 重算以生成 logits，增量末尾未被复用的部分可能在 D 重算。同一 D 副本仍先完成历史导出 RPC，再执行本轮 D 请求。
- `timing_schema=3`，`kv_ready_path_schema=layer_entry_to_paged_kv_write_event_v3`。`kv_ready_seconds` 从 decoder 层入口到 KV 写入后的 event，包含外部历史等待；`kv_ready_excluding_external_wait_seconds` 扣除单独记录的 external_kv_wait。后者供 `fit_kappa.py` 使用；两个区间都可能包含发射空洞，不能解释为纯 kernel 时间。attention_kv 仍为复合区间。Nsight Systems 用于核对实际 kernel、事件和传输重叠。
- 拟合脚本过滤旧 schema，旧 κP 校准点不能沿用为新钩子结果。采样前清空配置中的旧 `kv_ready_calibration_points`，将旧 `kv_ready_intercept_seconds` / `kv_ready_seconds_per_token` 设为 null（保留旧实验数据供对比），采新日志后重新拟合。

本地验证覆盖写入通知先于 attention、异常后上下文清理、增量字节数及三轮 HTTP 闭环。模型和 GPU 操作为替身；尚无真实 CUDA 写入、跨流复制、双节点吞吐或 10% 预测误差的实测证明。服务器需用短/中/长输入、页边界长度、两方向不同分组，对照完整重算输出并用 Nsight 验证实际重叠。


## 模块职责

| 模块 | 职责 |
| --- | --- |
| scheduler.py | 单层/整任务估时、分类、比例分卡、SJF 与等待窗口 |
| input/ | WildChat/JSONL 转换、泊松到达时间生成，保留精确 token IDs、会话和轮次 |
| runtime/dataset_runner.py | 整批入队、独占 P 组并发、派发时分组、D 独立完成、实际计时 |
| runtime/engine.py | 通用提交和单任务完整 P/D 执行 |
| runtime/layer_planner.py | LayerGroup、TaskLayerPlan 和可选实验性 DP |
| runtime/measurements.py | 任务 CSV、配置快照和节点 JSONL 原始数据输出 |
| runtime/pd_config.py | 配置/指纹校验，默认占位分组，连接器配置 |
| runtime/mixed_workload.py | 真实首轮预热、D 容量检查、精确 token 下一轮构造及混合实验产物 |
| runtime/real_runner.py | 真实输入校验、历史预检查、真实服务接线 |
| runtime/serve.py、runtime/vllm_api.py | 启动 vLLM 并提供受认证保护的历史接口 |
| impl/grouped_vllm_connector.py | vLLM scheduler/worker 钩子、CUDA 层组传输、原 GPU 页保留与回收 |
| impl/profiling_worker.py | 可选 P worker CUDA Event 计时，输出逐层计算原始数据 |
| impl/gpu_history.py | GPU 页表索引与按会话 LRU；不保存 CPU KV |
| impl/history_worker.py | TP 各 rank 的受限历史 RPC 扩展 |
| impl/vllm_history_provider.py | 读取 D 既有历史并按本任务分组导出 |
| impl/vllm_service.py | vLLM HTTP 客户端、描述符和 ready 校验 |
| impl/vllm_p_worker.py、impl/vllm_d_endpoint.py | P 前向代理、D 历史与 decode 代理 |
| impl/kv_transport.py、runtime/kv_server.py | 两机间 HTTP 临时对象服务，无共享目录 |
| impl/simple_connector.py | 显式模拟传输，供原调度验证 |

固定 vLLM 0.11.0 V1。当前没有两机 GPU 联调结果，不应把控制逻辑测试写成真实部署验收。

## 部署与实验边界

源码提供真实 P/D 服务启动、历史访问和分组 KV 传输，可在两台 Linux GPU 服务器按 README 开始联调。最终分组算法不是运行基线的必要条件；placeholder/手工分组可先验证数据面。但仅补全分组函数不能替代 vLLM 启动兼容性、KV 数值、GPU 页保留/回收、TP 一致性和通信重叠的实际验收。

当前部署支持 P 和 D 的多个独占 TP 副本；每个副本 PP=1、max_num_seqs=1。真实 TP 来自 pd.local.yaml，P GPU 数为 len(p_endpoints) × TP，D GPU 数为 len(d_endpoints) × TP。推荐 TP=1，即每张卡一份完整模型；增加 endpoint 项即可按参数增加卡数。D 按 session hash 固定路由，同一副本内请求串行，不同副本可并行 decode。当前要求 num_kv_heads % TP == 0；Qwen2.5-7B 允许 TP=1/2/4。P/D 分别拉取同一固定版本权重，无共享目录，HTTP KV 暂存服务需两端可达。

配置契约：`tensor_parallel_size: 1` 时，一个 endpoint 对应一张独立完整模型卡；例如 4 个 `p_endpoints` 与 2 个 `d_endpoints` 对应 P=4 卡、D=2 卡。TP=2 时每个 endpoint 必须列出 2 个 GPU ID，4 个 P endpoint 与 2 个 D endpoint 对应 P=8 卡、D=4 卡。每个 endpoint 都要单独执行 `runtime.serve --role {p|d} --index N`，其中 `N` 是列表下标；副本数量只能在重启前通过配置修改，不能由运行中的调度器动态改变。

整批请求含未来到达任务共同参与比例分配；运行期间只选择已到达任务。分配结果指定各个已启动 P 副本消费哪个队列，不动态改变 TP、模型副本数或批内配额。D 副本通过 `d_endpoints` 配置，session 固定路由保证历史 GPU 页不迁移；同一 D 副本内 decode 串行，不同 D 副本可并行。没有 D 历史迁移、RDMA 或端到端联合流水。

## GPU 绑定与平台部署

`PDConfig` 不再要求 P GPU ID 从 0 连续编号；同一集群内 GPU 组仍必须独占、每组大小等于 TP。`run_real_dataset` 按 p_endpoints 顺序建立内部连续调度编号与配置 GPU 组的映射，返回 bindings/timings 时转换回配置标签，不修改通用 run_dataset 的模拟编号规则。

`runtime.serve --gpu-binding physical|inherited|platform` 默认 physical。`resolve_cuda_devices(endpoint, tp, binding, environ)` 返回供子进程使用的 CUDA_VISIBLE_DEVICES（str 或 None），不修改父进程。physical 使用 endpoint.gpu_ids，父环境已有可见列表时要求配置组是其子集；inherited 要求父环境显式提供恰好 TP 个不同、非空、非 -1 的设备项，原样保留字符串，支持 GPU UUID。platform 保留平台现有设备变量，包括未设置状态；实际启动前在独立 PyTorch 子进程检查可见 GPU 数等于 TP 并输出逻辑编号、名称、UUID，数量不符立即拒绝。该模式依赖平台已有隔离，不创建隔离或猜测物理卡。平台任务中的 gpu_ids 仅为配置标签，实际 GPU/UUID 应另行记录。

`--dry-run` 同时输出 gpu_binding、配置 gpu_ids、传给子进程的 CUDA_VISIBLE_DEVICES（null 表示未设置）和完整启动命令；dry-run 不执行实际 GPU 数量探测，不读取认证内容或加载模型。部署材料见 [两节点部署操作](deploy/two-node/部署操作.md)，包括完整配置和启动脚本。D 列表长度或顺序变化可能改变 session hash 路由；当前无历史迁移，应在重启后的新实验中重建会话历史。

## 输入、估时和调度

RequestInput 保存 request_id、prompt、kind、history_tokens、new_tokens、arrival_time、input_ref、session_id、turn_index、messages、token_ids。build_request 将这些调度字段带到 Request；Request 另有 layer_plan。

真实模式要求精确 token IDs（或可精确分词的 prompt）、L+H 等于 token 数、session_id 非空、turn_index 为非负整数，prefill 的 H=0。reprefill 只能使用较早轮次、精确 token 前缀匹配的 D 缓存。原始 WildChat 历史回答不自动等同实际生成回答。

`CostModel(..., num_layers=1)` 最后一个参数保持旧调用兼容。main.py 从 model.yaml 填入真实层数。

- `estimate_layer(request)`：DOCX 的单层 gamma(L,H)。
- `estimate(request)`：num_layers × gamma。

`CostModel.calibration_points` 可选地保存同一硬件的单层实测校准点。估时先按论文公式计算 H 相关项，再把 H=0 的长度残差加回
模型；H 不为 0 时不会被校准曲线放大。校准点只对采集它们的 GPU/模型/dtype/TP/启动参数有效，不能把 A6000 的点复制给 A5000。
- `build_plan(requests, cost_model, p_gpu_count)`：两队列、各任务估时和比例分配结果。
- `QueueScheduler.pop_next(now)`：只从 arrival_time <= now 的请求中选择；超窗者按到达/提交顺序优先，否则最短任务优先。没有已到达任务时返回 None，不表示未来队列为空。
- `QueueScheduler.next_arrival_time()`：返回队列中最早到达时间；只有队列为空才返回 None。

批量调度先把 P 卡数换算为 TP 资源组，按负载比例四舍五入，两队列非空时各保底一组，再换回物理卡数。

## 任务分组接口

`PDConfig.plan_request(request, cost_model, *, require_token_ids=True, defer_grouping=False) -> Request` 只附加 layer_plan，不修改已排队任务身份或 L/H。真实批处理入队前用 defer_grouping=True 缓存计算向量，出队后用默认 False 复用向量生成分组。真实路径始终使用默认 True，检查 token IDs、L+H 和上下文长度；仅模拟 CLI 使用 False，允许只给出 L/H 的调度样例调用同一个分组函数。

它是配置接线层，实际调用下面的 `group_task_layers`。四个公式系数直接来自调度器同一个 CostModel，不维护独立副本；d_model/d_ff/num_layers 不一致时拒绝运行。

```python
group_task_layers(
    request_id, *, new_tokens, history_tokens,             # L、H
    d_model, d_ff, num_layers,                            # 模型维度和层数
    projection_coeff, linear_coeff, attention_coeff, history_coeff,
    num_kv_heads, head_dim, bytes_per_element, tensor_parallel_size,
    bandwidth_bytes_per_second, launch_seconds,
    calibration_points=(),
    kv_ready_intercept_seconds=None,                      # phi0，秒
    kv_ready_seconds_per_token=None,                      # phi1，秒/token
    layer_compute_weights=None,
    strategy="placeholder", max_group_bytes=64 * 1024 * 1024,
    p_to_d_ranges=None, d_to_p_ranges=None,
) -> TaskLayerPlan
```

未来分组算法主要替换此函数。它使用同一个 CostModel.estimate_layer 计算 gamma，避免复制时间公式；再按权重分配逐层时间，按 KV heads/head_dim/dtype/TP 计算各层字节数。DOCX 的计算 α 对应 projection_coeff/attention_coeff（使用同一个 α 时两项同值），γ₂ 对应 linear_coeff，γ₁ 对应 history_coeff。传输 α 对应 launch_seconds，传输 β 为 bandwidth_bytes_per_second 的倒数，不能与计算 α 混淆。

φ₀/φ₁ 在 configs/pd.yaml 的 grouping 中预留为 null，实验后一起填写；null 代表未知而非 0。二者存在时计算 κ(L)=φ₀+φ₁L，验证为正且不超过各层时长，并写入 TaskLayerPlan.kv_ready_seconds；未提供时该字段为 None。论文两种策略用组末层入口 + κ 预测就绪；未配置时用整层结束。配置不改变 CUDA 钩子的真实触发点。其余系数位置、单位见 README 参数表。

示例配置 grouping.strategy=prefill_pipeline，reprefill_strategy=reprefill_pipeline；函数缺省仍保留 placeholder 每层一组以兼容旧调用。手工 p_to_d_ranges / d_to_p_ranges 优先。显式选择 auto 才启用原有独立双向 DP；它不实现 DOCX 的 κ 层内就绪点或双向联合最优。

```python
plan_task_layers(
    request_id, *, compute_seconds, output_bytes, history_bytes,
    bandwidth_bytes_per_second, launch_seconds,
    max_group_bytes=64 * 1024 * 1024,
    p_to_d_ranges=None, d_to_p_ranges=None,
) -> TaskLayerPlan
```

这是底层 DP/手工区间评估函数；group_task_layers 将原始公式参数转换为逐层输入，占位策略通过显式传入每层一组实现。外部配置仍经 plan_request 接线。

`LayerGroup(start, end, byte_size, transfer_seconds)` 是零基左闭右开区间，字节数按每个 TP rank 计算。`TaskLayerPlan(request_id, p_to_d, d_to_p, estimated_prefill_finish, estimated_reprefill_finish, kv_ready_seconds=None)` 可通过 to_dict 输出。prefill 的 d_to_p 为空。

分组必须连续、无遗漏覆盖全部层，且每组不超过 max_group_bytes。两个预计结束值仅属于简化分组模型，不是实测完成时间。

分组改变 KV 导出/加载的边界，不改变 Transformer 逐层前向，也不把多层合并成单个 kernel。模拟 P 生成与 p_to_d 对应的 KVChunk，模拟 D 历史生成与 d_to_p 对应的 KVChunk；这些是假 payload，模拟运行没有 GPU kernel、真实 KV 数值或真实计算/通信耗时模型。

`prepare_requests(records, config, cost_model, *, plan_layers=False)` 默认只校验和构造请求。仅 plan-only 使用 plan_layers=True 预览；真实运行通过派发回调生成分组。

## P/D 数据流协议

```python
PClusterWorker.execute_prefill(request, history_kv) -> PrefillOutput
DClusterEndpoint.export_history_kv(request) -> KVBundle
DClusterEndpoint.enqueue_decode(request, kv) -> str | None
DHistoryKVProvider.export_existing(request) -> KVBundle
KVConnector.transfer(request_id, direction, kv) -> KVBundle
```

以上都是 async。DHistoryKVProvider 必须读取已经存在的真实历史，缺失不允许重建。默认 VLLMGPUHistoryProvider 调用 D GPU worker，仍允许注入其他遵守协议的 provider。

`KVChunk` 保存层组范围、token 数、字节数和 payload_ref；`KVBundle(request_id, chunks, transfer_metadata=None)` 携带真实传输描述符。`PrefillOutput(request_id, kv, output_ref=None, decoded_text=None, decode_task=None)` 携带 P 结果和最终 D 文本。

真实 D 集群使用 `d_endpoints` 列表。每项启动一个独立 vLLM 副本并拥有自己的 GPU 历史页；TP=1 时每项对应一张完整模型卡。`VLLMDClusterEndpoint` 对 `session_id` 做稳定 hash，保证同一会话的 describe/export/decode 都访问同一 D 副本；不同会话可由不同副本并行处理。旧的单项 `d_endpoint` 配置会自动转换为一项列表。

- `execute_p_stage`：真实适配器提前准备双向描述符，并发历史导出与 P；历史 RPC 完成后提前启动 D。等待 P 和发送完成再返回，随后可复用 P 副本。模拟适配器保留串行兼容路径。
- `execute_d_stage`：等待已有的 D decode 任务并清理；兼容适配器在这里启动 D。返回最终文本。
- `execute_pd_flow`：按顺序调用上述两阶段，兼容单请求执行。

RemoteKVConnector.transfer 的返回只表明对象已发布 ready，不代表 CUDA 已加载。实际预取和逐层等待在 vLLM worker 内进行。

P 使用 max_tokens=1 驱动 prefill，该辅助文本丢弃。D 生成真正回答，同时请求保留该会话 GPU 页。D 不再根据 request.token_ids[:H] 调用 generate 重算历史。成功后删除 P 输出和 D 导出的临时 HTTP 对象，不删除 D GPU 历史本体。

真实 P→D 输出包含 [H,H+L) 增量 KV，D→P 只导出 H 的历史前缀。完整页复用会保留至少一个待前向 token，并可能重算不足一个 block 的尾部；不是逐 token 完全不重算。

## D 显存历史生命周期

`GPUHistoryIndex(max_blocks)` 仅保存页表和 token 身份元数据。sessions 按访问顺序维护，每个会话可有多个 turn_index 版本。

- `retain(row)`：登记正常结束的真实 decode 页，预算超限时淘汰最久未使用的整个会话。
- `lookup(session, next_turn, descriptor)`：校验较早版本、已计算长度、精确前缀，成功则更新 LRU。
- `describe(session)`：返回版本、token_ids 和 computed_tokens，成功则更新 LRU。
- `drain_released()`：一次性返回淘汰的 vLLM 请求 ID，供 scheduler 回收页。

D connector 的 request_finished 返回 True，阻止 scheduler 立即回收原页；页表与实际已计算 token 数通过下一步 metadata 交给 GPU worker，包括没有模型前向的步骤。vLLM 0.11.0 的 kv_connector_no_forward 仍绑定 metadata 并调用 start_load_kv，因此历史登记不需要再执行一个新模型请求。淘汰后 get_finished 返回 released IDs，scheduler 才释放页。正常持有期间不复制成 CPU 历史，不伪造 GPU 张量。此路径已按上游源码核对，仍需实际 GPU 验收。

对已保留请求的迟到 abort/重复 finish 不提前释放页；update_connector_output 收到 worker 淘汰确认后才移除持有标记，避免页被复用后历史索引仍指向旧地址。

预算取 history_max_tokens 的页数与“实际 KV 总页数减一个最大长度活动请求预留页数”的较小值；保留额外一页余量。预算不足时启动失败。超预算大请求可立即被 LRU 淘汰，随后查询会报缺失。不同 TP rank 必须拥有一致缓存状态。

最后采样 token 没做前向，computed_tokens 不包含它。下一轮 H 必须位于已计算前缀内；其余 token 属于 L。完整页复用仍可能重算尾页，这不是缓存缺失时重建历史。

## D 历史 HTTP 接口

项目 runtime.vllm_api 复用 vLLM 官方 API 服务，新增接口受相同 Bearer token 保护；不开放任意 collective_rpc 方法。HistoryWorkerExtension.pd_history 只转发到当前 connector。

```text
POST /v1/pd/history/describe
{"session_id": "session-1"}

返回：{"result": [{"turn_index": 0, "computed_tokens": 123,
                    "token_ids": [/* 精确 prompt + 输出 token IDs */]}]}
```

外部数据流可据此取得真实历史版本。computed_tokens 可能小于 token_ids 长度。后续 prompt 必须保留同一精确前缀，不能把回答文本重新分词后假定 token 身份不变。

```text
POST /v1/pd/history/export
{"session_id": "session-1", "turn_index": 1, "descriptor": { /* 本任务描述符 */ }}
```

成功返回同一 descriptor；每个 TP rank 从保留的 GPU 页读取指定前缀，按 descriptor.ranges 导出至临时 HTTP 服务。缺失/不匹配返回 HTTP 409，非法参数返回 400。导出期间 worker RPC 串行占用，页不会被中途回收。它会暂停该 D worker 的模型执行，是当前基线的性能限制。

VLLMGPUHistoryProvider.check_existing 在真实批次入队前仅查询元数据，入队前缓存估时，出队后确定分组并实际导出；预检查不能保证缓存稍后不被其他请求淘汰，所以导出时再次校验。

## KV 传输与 vLLM 钩子

描述符包含 namespace(UUID)、token_count、token_digest、ranges、fingerprint、tp_size、protocol(pd-grouped-v3)。指纹包含模型名、固定 revision、dtype、布局、TP、层数和版本。每组 payload 使用 safetensors，逐层形状为 `[2, token_count, local_kv_heads * head_dim]`。

对象 key：namespace/rankN_groupG。某 rank 的所有组成功后才写 namespace/rankN_ready；控制面检查所有 TP rank。重复 PUT 不覆盖，写入原子化，有对象和总容量限制。

| 钩子 | 行为 |
| --- | --- |
| get_num_new_matched_tokens | 校验模型/token/分组描述符，返回可复用页长度；组未发布时由 worker 等待 |
| update_state_after_alloc | 记录外部 KV token 数 |
| build_connector_meta | 发送活动请求的页表/描述符，以及已完成请求的保留页表 |
| register_kv_caches | 登记真实 GPU 层 cache，建立受容量限制的历史索引 |
| start_load_kv | 应用历史保留信息；启动当前任务的分组接收 |
| wait_for_layer_load | 等待所属组加载和 CUDA event |
| kv_write_ready | paged KV 写入提交后记录 event，组末层触发后台收集和上传 |
| save_kv_layer | attention 后结束复合区间计时，不再发送 |
| wait_for_save | 等本步所有后台读写完成，发布 ready |
| request_finished | D 正常完成则延迟释放；P 和异常请求按正常路径释放 |
| get_finished | 只报告已淘汰的历史，允许 vLLM 回收原页 |
| shutdown | 等待传输线程收尾 |

发送使用独立 CUDA stream、pinned CPU staging 和 HTTP。接收用后台 GET/H2D，在对应层建立 event 依赖。P→D 与后续 P 计算可尝试重叠；D→P 先导出到 D 本地服务再由 P 网络预取。未实现端到端联合流水优化。

## 批量运行与计时

`run_dataset(..., request_planner=None, dispatch_planner=None, preserve_arrival_times=False)`：request_planner 在分队列、估时与入队前调用，且只能改变 layer_plan；dispatch_planner 在 SJF 出队后、传输前调用，只能改变计划并必须保留同一请求的缓存计算向量。所有请求先一起入队参与规划；尚未到达的任务不能被取走。默认将整批到达时间统一为 start_time；启用 preserve_arrival_times 后，到达时间为 start_time + record.arrival_time。消费者在没有已到达任务但队列未空时等待最早到达时间，不会提前退出。

`run_real_dataset(records, config, cost_model, window, planned, *, preserve_arrival_times=False)`：检查全部 P/D 副本服务和历史预检查后，向 run_dataset 传递到达模式，分别使用入队前估时与出队后分组两个回调调用 PDConfig.plan_request。CLI 的模拟路径也设置分组回调。直接使用 PDServingEngine.submit 的调用方可通过构造参数 request_planner 注入 PDConfig 分组入口；submit 在入队前调用它，execute_next 复用计划。未来任务的等待仍由调用方安排。

`DatasetRunResult` 包含 completed、submitted、plan、bindings、timings。`RequestTiming` 包含 estimated_seconds、arrival_at、dispatched_at、p_started_at、p_finished_at、completed_at。使用同一批次的相对 perf_counter 时钟；排队时间可用 dispatched_at-arrival_at，P RPC 时长为 p_finished_at-p_started_at。成功任务结束时记录，失败批次抛异常，不生成完整结果。

`apply_poisson_arrivals(records, *, rate, seed=0, start_time=0.0)`：返回新 RequestInput 列表，不修改原对象、不打乱输入顺序。第一个任务在 start_time 到达，后续间隔服从参数为 rate（任务/秒）的指数分布；rate 必须为正有限数，seed 为整数。通常生成时使用 start_time=0，再让 run_dataset 将其解释为相对到达时间。下载和转换整个工作负载后再开始实验时钟，不是在线持续拉取无限任务流。

CLI 提供 --arrival-rate 时生成到达时间并启用 preserve_arrival_times，--output/--prepare-only 可保存这些时间；不提供到达率时按同时到达运行，即使本地 JSONL 已写 arrival_time 也会被覆盖。重放已保存的相对到达时间可以直接调用 run_dataset(..., preserve_arrival_times=True)，当前 CLI 没有单独的重放开关。

arrival_at 和 dispatched_at 可计算排队时间；dispatched_at 在分组之前记录，p_started_at 在 D 历史导出之后记录，p_finished_at 为 P RPC 返回时间，completed_at 在 D 返回和正常清理之后记录。默认没有逐层 QKV 实测时间；启用 measurement 后会输出 P 的 CUDA 层计时，但 D decode 仍无逐 kernel 计时。阶段时间不能证明通信重叠，需使用 connector trace 和 GPU profiler；两机 monotonic 时间不能直接相减。

P 消费者在必要传输结束后为 D 创建独立任务，可继续派发；TaskGroup 等所有 D 任务结束才返回。最多 2×P 副本数 请求在途。D decode 在 endpoint 锁内串行，导出通过 D worker RPC 执行。

异常取消本地任务不等于远程任务停止；在途 urllib/GPU 操作不能立即回收。失败对象保留，人工清理前须确认操作结束。GPU 页、TP 状态和数值正确性尚需实际 Linux GPU 验证。

## 实验计时与 α 校准

`measurement.enabled` 默认关闭。启用并重启服务后，P 使用 `pd_serving.impl.profiling_worker.ProfilingWorker` 添加 CUDA Event hooks，P/D connector 输出逐组传输 JSONL；`measurement.path` 是各节点本地路径，不要求共享目录。

```yaml
measurement:
  enabled: true
  path: logs/calibration
  warmup_requests: 3
```

`main.py --metrics-output outputs/alpha.csv` 输出任务级 CSV 和 `.meta.json`。CSV 的 `projection_work`、`attention_work`、`linear_tokens`、`history_tokens` 是 gamma 的自变量；`p_rpc_seconds` 是控制面墙钟时间，不能用于计算 α。节点上的 `compute_interval` JSONL 包含每层 `qkv_proj`、`attention_kv`、`o_proj`、`mlp`、`layer` 的 `cuda_seconds`；`transfer_group` JSONL 包含层区间、`raw_kv_bytes`、`wire_bytes`、CUDA 拷贝、序列化、HTTP 和 worker 时间。

计算侧按 `t_layer = alpha_proj*projection_work + alpha_linear*linear_tokens + max(alpha_attn*attention_work, alpha_history*history_tokens)` 回归；共享 α 时对两项施加同一系数约束，直接拟合带 max 的完整公式，不能预先合并特征。传输侧按不同组大小拟合 `t = alpha_transfer + beta_transfer*wire_bytes`。`warmup=true` 只是预热标记，数据仍保留，拟合时应排除。测量 hooks 会扰动延迟，校准后关闭；D decode 暂无逐 kernel 数据。

## CLI

```text
--backend simulated|vllm    默认 simulated
--pd-config PATH           默认 configs/pd.yaml
--plan-only                离线预览分组，不检查 D 既有历史
--plan-output PATH         保存预览计划或成功批次的实际派发计划
--arrival-rate RATE        按泊松过程生成任务到达，单位任务/秒
--arrival-seed SEED        泊松过程随机种子
--metrics-output PATH      保存任务级 CSV 与配置快照；GPU 原始 JSONL 由 measurement.path 控制
```

部署命令与 GitHub 文件范围见 README。无需修改系统环境变量，无共享目录；模型和缓存本体均不存入 GitHub。

两节点部署端口采用开放范围 60000–60100：D0=60000、D1=60001、P0=60001、P1=60002、KV=60010；模板使用内网 P=192.0.2.4、D=192.0.2.5。两机配置需一致，KV 监听端口须与 store_url 一致，修改后重启对应服务。服务器本地配置不会被更新包覆盖，需同步修改。

健康检查支持 `python -u deploy/two-node/check_health.py --wait --timeout 86400 --interval 30`：未就绪自动重试，默认最多等待 24 小时，每次检查上限 60 秒；全部 KV/P/D 检查通过输出 READY 并正常退出，超时失败退出。可在 P 平台提交独立 CPU 任务（1 核、2GB 内存、0 GPU），无需人工等待模型排队完成。它只检查就绪状态，不自动发起实验。

启动兼容：若 vLLM 0.11.0 最终启用 chunked-prefill 开关，connector 不再仅依据该布尔值拒绝启动；要求 max_num_batched_tokens >= max_model_len、long_prefill_token_threshold=0、max_num_seqs=1，且实际调度仍须完整 prompt 单步完成。真正的多步分块仍拒绝；需两机同步更新 impl/grouped_vllm_connector.py 并重启模型任务。

## 真实混合工作负载准备接口

部署操作及平台/SSH 两种完整命令见 [混合实验部署](deploy/two-node/混合实验部署.md)。该功能在原调度器之前准备真实工作负载，不改变估时、SJF、防饥饿及派发时层分组的契约。

### CLI 参数

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| --mixed-workload | 关闭 | 先真实预热，再构造独立新会话与已有历史下一轮的混合批次；要求 backend=vllm，禁止与 prepare-only/plan-only 同用 |
| --prefill-count | 2 | 正式批次的新会话数，必须大于零 |
| --reprefill-count | 2 | 预热会话数及正式下一轮请求数，必须大于零 |
| --mixed-artifacts | outputs/mixed | 准备产物根目录，内部再创建唯一运行 ID 目录 |
| --arrival-rate | 未设置 | 正式两类任务合计每秒到达率；首任务在零时刻，后续指数间隔；不设置则同时到达 |
| --arrival-seed | 0（脚本默认 42） | 混合顺序和到达间隔种子；不保证不同预热运行回答完全一致 |

`deploy/two-node/run-mixed.sh [rate] [seed] [pre] [repre] [source_limit] [prompt_limit]` 封装下载、等待健康、预热和正式实验。默认参数为 2、42、2、2、100、512。`check_health.py --wait --timeout 86400 --interval 30` 等待 KV 和全部 P/D 副本，并验证 D 历史接口及容量；旧 D 进程必须重启后才有 capacity 操作。

### runtime/mixed_workload.py

- `async prepare_mixed_workload(records, config, cost_model, window, *, prefill_count, reprefill_count, seed, artifacts)`：返回 `(formal_records, artifact_dir)`。选择有第二轮的会话进行真实首轮预热，选择另一批独立会话作为正式 prefill；至少两个 P 副本。会话使用唯一运行 ID，初始均匀分配到 D，后续仍按原 session hash 固定路由。
- `next_turn_suffix(first, following, tokenizer)`：根据 Qwen 模板构造回答结束标记、下一条 user 和 assistant 起始标记，并验证首轮 token 前缀。
- `build_reprefill(first, following, version, suffix, config, tokenizer)`：保留 D 原始 token_ids，避免 decode→encode 改写；补一次结束标记，H=floor(computed_tokens/block_size)×block_size，L=新输入总长-H。验证首轮身份、已计算长度、上下文长度与有效完整页。返回同会话 turn_index=1 的 reprefill 输入。
- `save_records(path, records)`：保存精确 token JSONL，供审计和分析；不能替代 D 的显存历史。

预热通过现有 `run_real_dataset` 完成真实 P计算、KV传输、D解码和 GPU 页保留。查询历史失败直接终止，不用原始 WildChat 回答冒充实际输出，不在 D 重算缺失历史。预热结束后才生成正式混合任务的泊松时间；正式执行使用新的 experiment_id。D 历史预检查也在正式计时前完成。

### D 集群代理与容量 HTTP API

- `VLLMDClusterEndpoint.replica_index(session_id)`：返回 SHA256 前八字节整数对副本数取模的固定路由编号。
- `async describe_history(request)`：查询该会话所在 D 的实际 token_ids、computed_tokens 和轮次。
- `async history_capacities()`：按 d_endpoints 顺序返回各 D 的实际容量。

新增受原认证保护的 `POST /v1/pd/history/capacity`，请求 JSON 为 `{}`，不需要 session_id。成功响应示例：

```json
{"result": {"max_blocks": 256, "used_blocks": 0, "block_size": 16}}
```

`max_blocks` 是配置历史预算和 GPU 实际可用页预算的较小值，`used_blocks` 是历史索引当前占用；均以 KV 页为单位。该查询不触碰会话 LRU，使用已有受限 worker RPC 并校验各 TP rank 一致。其他历史操作仍要求非空 session_id。

准备器按预热版本、正式下一轮及新会话输出的保守页上限检查每个 D 的空闲容量；不足先报错，不静默丢任务。此检查是快照，未实现跨控制进程的容量预留锁；同一套 P/D 一次只运行一个控制任务。D 重启、LRU 淘汰或拓扑变化后需要重新预热。

### 实验产物

准备目录保存 manifest.json（源映射、路由、模型、容量）、warmup.jsonl、warmup.csv 及元数据、warmup_results.jsonl、histories.jsonl 和 mixed.jsonl。脚本另外保存 source.jsonl、arrivals.jsonl、正式 metrics.csv、plans.json、experiment.log。预热与正式指标分开，实际 CUDA/通信原始计时仍按各模型节点 measurement.path 输出，不能用 RPC 墙钟替代计算系数的 CUDA 测量。文件含会话内容，默认留在 outputs/ 不上传 GitHub。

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

固定 `d_model/d_ff` 后，`projection_work` 与 `L` 严格共线，`alpha_proj` 和 `gamma2` 没有唯一分解。拟合器先拟合可识别的总 token
系数，再以 `alpha_proj=token_coeff/(8*d²+6*d*d_ff)`、`linear_coeff=0` 写入候选配置；这只改变参数表示，不改变预测值。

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

`--input` 支持多个文件名/通配符模式；通配符加引号。`--bootstrap` 默认 100，`--seed` 默认 42，`--output` 默认 outputs/calibration-fit。不需要收集 D 日志即可拟合计算参数；通信启动开销与带宽仍须单独分析 transfer_group，当前拟合器不拟合它们。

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


## 流水线 v2 接口补充（2026-10-27）

P 适配器新增 `prepare_prefill`、`execute_prepared_prefill`；D 新增 `prepare_history_kv`、`export_prepared_history`、`enqueue_streaming_decode` 和 `release_pipeline`。`PrefillOutput.decode_task` 仅供进程内接续 D 任务，最终结果置回 None。使用分离阶段接口时必须调用 `execute_d_stage` 完成任务所有权交接。

KV GET 支持 `?wait_seconds=T`，由服务端条件变量在原子 PUT 后唤醒；超时返回 408，namespace 的 error 对象发布后返回 424，认证错误不重试。`RemoteKVConnector.transfer` 的全局 ready 校验保留在生产结束处，不阻挡接收端提前启动。`http_get_seconds` 包含发布等待，不是纯下载时间。完整契约与验收见 [流水线修复与验收](流水线修复与验收.md)。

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

