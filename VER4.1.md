# PipePD ver4.1 独立前向

每 P 副本可用槽为 min(max_concurrent_requests, execution.compute_streams)。max_batch_size 不参与合批。每个请求独立提交一次前向，多个线程各租一条 CUDA 计算流，共享模型权重，独占页表、位置、slot mapping、残差、局部 Attention 元数据、事件和 ContextVar 写回回调。直接调用 vLLM 的 embedding、QKV、旋转位置编码、FlashAttentionImpl、输出投影、MLP 与 norm，避免并发重入同一 GPUModelRunner 的 InputBatch 和全局 forward context。版本兼容性需实测。

排队估时和 c=1 保留原式。并发修正开启且命中 prediction.rho 的字符串并发键时，γᵢ(c)=ρ(c)γᵢ(1)，ρ(1)=1。缺值回退单请求并显式标识。κ 沿用原偏移，超出修正后层长时退到层末。c 为派发时占用估计，不能代替实测相交区间。每请求独立递推层开始时刻 max(前层结束, 本层历史到达)。通信方向独立选参，出站按本请求 KV 就绪和前组发送完成两者较晚值起传。

GPU 验收应使用 A/B/C 三条 (H,L)=(128,64)、(512,128)、(1024,32)，延迟 C 的中间层并采集 Nsight Systems。核对三个 forward_id 与计算流、层级 Event 和 KV 内容，确认 C 等待期间 A/B 后续层与发送推进，且同卡实际有不同流的计算交错或重叠。仅有不同 RPC 或不同流编号不足以通过。

## 运行边界与数据流

从 ver3 独立复制。原有 main.py、CostModel、单请求规划器及 79 项旧测试不变。使用 vllm 后端并显式传 configs/v4.yaml 才启用新调度。模拟模式及 plan-only 只能验证原有单请求基线。版本与 p_mode 绑定，错误组合报错。无执行段时走 ver3 兼容路径。

入口保留双队列、SJF、老化、分卡和 Session 稳定哈希。分组在出队后计算。每次 P 提交包含精确 token、历史及新增描述符，P 通过受限 worker RPC 执行。P 只产出 KV，D 重算未利用的尾页并采样。P 进程专用，不能同时接普通生成。TP=PP=1，vLLM 0.11.0 V1 eager，非量化稠密 Qwen2/2.5、FlashAttention NHD、半精度，禁止前缀缓存、分块及异步调度。详见 REVIEW.md。任一不兼容或缺失写入钩子应停止实验。

每请求持有独立 Namespace、页、接收与发送 Future。D→P 默认逐层，P 先取首组，等待当前层的写入事件后预取下一组。P→D 每请求独立使用原 merge_outgoing，末层 paged write 钩子记录事件，通信流等待后 gather、D2H、序列化、PUT。按组发布，确认任务全部完成才发布 ready。计算流释放与输出传输分离。页和临时缓冲保持到对应任务排空。慢组仍可能因共享池饱和引起背压。

D 只接纳已完整发布的请求，随后按会话锁和副本信号量进入原生 vLLM 连续调度。发布、D 准入、GET 和实际 GPU 安装是不同阶段。D 按层等待安装，慢 GET/H2D 仍可能阻塞同轮已有 Decode。只以最后一组安装完成记 KV ready。历史保留、pin、淘汰与版本/前缀检查沿用原机制。每轮输入必须有已经存在的历史，或选择预热模式。不要在同一窗口并行生成有先后依赖的会话轮次。

全局在途从准入到清理计数。取消通过 PDConfig.cancel_requests 加入请求 ID，在 D 准入前检查。已提交的共享前向排空后跳过取消成员，其余成员继续，窗口最后抛 CancelledError。外部取消等待已提交工作自然排空。没有远端强制中断接口。RPC 断连无法确认释放时应隔离现场，查明 worker 和 store 状态后再清理，禁止复用旧 Namespace。

## 配置与运行

在 Linux 各节点使用同一目录内容、同一模型版本及依赖。复制 configs/v4.yaml 为 configs/run.yaml，填入真实 endpoints、GPU ID、store_url、token_file。凭据自行在受保护路径部署。核对 configs/model.yaml 的模型路径、revision 和硬件。不要将两个版本同时指向同一服务。建议先用同主机不同 GPU，统一绝对 timeline_path 与单调时钟域。多主机不能直接相减 monotonic_ns，未完成时钟对齐前将 timeline_path 设为 null，缺少 t_SLO 等指标的结果不能用于正式验收。

- prefill、reprefill 分别配置宽度和新增 Token 预算。默认 4、4096。batch_wait_ms 固定 0。execution 中三项禁用开关保持 false。
- communication 中四类流各 4，发送、接收、历史导出各 4 线程，待传输上限 32，双向各一半。grouping.max_group_bytes 为 64 MiB。默认两向 ranges 为 null。禁止引入入站动态合并。
- admission 为全局在途 24、历史导出 8、待输出 16、每 D 上限 8。decode.max_active_sequences 默认 4，取双上限较小者，关闭 continuous_batching 后为 1。三个字节预算 null 对应每进程原始 KV 512 MiB、锁页 512 MiB、GPU 中转 2 GiB，按方向均分，通道数还受最坏暂存尺寸限制。预算不含模型激活、HTTP 副本或框架工作区。
- D 还预留 (2×Decode 槽数 + 有效导出上限)×(ceil(max_model_len/block_size)+1) 页，再从余量分配历史。保守估计可能导致 24 GB 卡启动失败。先用上下文 2048、两路计算和 Decode、两路历史导出做冒烟，并保证 H+L+输出不超长，H 按页对齐。容量不足应减小上限。禁止靠抢占恢复。
- 历史样本可同时设 prepare_reference_history 和 read_only_history 为 true，只在独占、可重置的测试服务使用。默认均 false，要求已存在相符历史。measurement.enabled 可另存复制和 HTTP 分段数据。

在根目录执行，各长驻命令使用独立终端，按配置为每个副本启动一次。示例假设 D 节点提供存储，端口和密钥路径须与 run.yaml 匹配。

~~~bash
export PYTHONPATH="$PWD/src:$PWD"
python -B -m unittest discover -s tests -t . -v
python -B -m pd_serving.runtime.serve --config configs/v4.yaml --role p --gpu-binding platform --dry-run
python -B -m pd_serving.impl.kv_transport --host 0.0.0.0 --port 60010 --root /tmp/pipepd-demo-kv --token-file secrets/pd-token.txt
python -B -m pd_serving.runtime.serve --config configs/run.yaml --role d --index 0
python -B -m pd_serving.runtime.serve --config configs/run.yaml --role p --index 0
python -B -m pd_serving.runtime.serve --config configs/run.yaml --role p --index 1
python -B deploy/calibrate_v4.py workload independent 0 > case.jsonl
python -B main.py case.jsonl --backend vllm --pd-config configs/run.yaml --metrics-output case.csv --preserve-arrival-times
~~~

仅在受控网络开放服务。若只配一个 P，省去第二个 P 命令，分开运行两种任务。回退时将两队列宽度、计算流、通信流、线程和 Decode 槽设为 1，可保留 v4 执行路径进行单路检查。完全回退则从 configs/pd.yaml 生成独立配置，移除 execution 等 v4 扩展，重启全部服务和驱动。pd.local.yaml 是公开模板的测试副本，不含可用部署地址。

## 验证报告

Windows CPU，基线独立副本 79/79，本目录 94/94。验证日志及哈希见 verification/。基线初次因缺少 pd.local.yaml 报错，补入公开模板后重测。CPU 测试包含原模拟 HTTP 多轮往返、版本和前缀、异常回收，新测试包含三请求延迟、分组数据隔离、配置和预测、取消、重复窗口、池饱和、页耗尽、六请求 Decode 槽位轮替及本机 HTTP 探针。模拟注意力只验证分段与控制依赖。独立进程对照 5 组计划、描述符和参考 KV 摘要一致。该摘要使用确定性参考函数，未比较 GPU 张量。服务 dry-run 和单例 plan-only 通过。

真实 GPU 已验证项为零。待验收包括直接调用模型子模块的 ABI、权重只读与工作区安全、真实注意力隔离、GPU 页生命周期、并发、数值、OOM 余量、D 迭代调度、跨机吞吐及误差目标。没有自动跨机校时、GPU 抢占恢复、运行中强制撤回共享前向、崩溃后自动清孤儿或自动系数拟合上线。不能把单机 HTTP 结果视为 GPU 性能。标定和正式矩阵详见 VER4_COMPARISON.md。
