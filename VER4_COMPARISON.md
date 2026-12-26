# PipePD ver3 / 4.1 / 4.2 对照与验收

|项目|ver3|4.1|4.2|
|---|---|---|---|
|P 每副本|单请求|独立计算流，每前向一个请求|单流显式变长批|
|出队限制|单消费者|max_concurrent_requests 与 compute_streams|max_batch_size 与新增 Token 预算|
|计算估时|原单请求|原式乘可选 ρ(c)|批次特征与共享 γ、κ|
|通信|原方向资源|按请求分流|与 4.1 一致|
|D|单序列|会话互斥，副本多序列|与 4.1 一致|

两树分别从 ver3 复制。共享实现均在各自目录中。src/pd_serving 下 scheduler.py 支持剩余预算，runtime 的 dataset_runner、real_runner、dispatch_v4 实现到达、调度和回收，pd_config、limits、serve 管理配置和服务，prediction 只在分派后修正，vllm_api 与 impl/history_worker 承载 RPC，timeline 汇总事件。impl 的 forward_pool 管理前向与页，grouped_vllm_connector、transfer_pool、history_exports 管理收发和保留，vllm_d_endpoint 管理副本。新增 deploy 三脚本、tests/test_v4*.py。版本差异集中在 configs/v4.yaml、runtime/limits.py 的版本及模式和相应文档。两份源中保留相同算法分支以控制无关变量，模式由版本校验锁定。历史默认逐层，只对新增方向动态合并。

## 标定

从各自版本文档开始。以下命令使用 Linux 根目录，PYTHONPATH 含 src 和根目录。4.1 使用 independent，4.2 使用 batched。

~~~bash
python -B deploy/calibrate_v4.py matrix batched > matrix.jsonl
python -B deploy/calibrate_v4.py workload batched 0 > probe.jsonl
python -B deploy/calibrate_v4.py samples case.csv > samples.jsonl
python -B deploy/calibrate_v4.py channels channels.jsonl > rates.jsonl
python -B deploy/probe_links.py configs/run.yaml --route P0:D0 --label idle > link.jsonl
python -B deploy/calibrate_v4.py score train.jsonl validation.jsonl > errors.jsonl
python -I -B deploy/verify_single.py . > single.jsonl
~~~

1. matrix 以零起始行号选样，workload 只用于含 pairs 的计算行。每次设置对应宽度、Token 总预算和 execution.calibration_scenario，并重启服务。compute 在计时前放好历史且计算后才发送，preloaded 先装历史再计算并发送，duplex 为常规流水线。按版本文档的 main 命令回放。用单 P 避免分摊样本。检查每次实际成员、流及重叠，不能假设目标宽度已达到。16 路样本需同步上调历史、在途、输出、Token 及页预算。表中覆盖等长、异长、相同总量 1024 的五种组成。预热和正式采样分文件，保留失败与不符目标的记录。
2. 4.1 在同卡相同形状比较并发与单路实测 γ 比值，prediction.concurrency_correction_enabled 开启后 rho 按字符串 c 索引。4.2 取 b、ΣL、ΣH、Σ(LH+L(L+1)/2)，按版本文档公式拟合。batch_calibration_enabled 开启后在 batch_bins 按顺序匹配 fingerprint、hardware 与 domain 的四对闭区间。hardware 同时填到 prediction.hardware。beta 顺序为固定、投影、线性、注意力、历史，另填 beta_b、delta、phi 三系数，单位秒。单路仍复用原值。未覆盖形状显式标记。通信和计算缺参数可设 allow_uncalibrated_fallback 为 false 使多路规划报错。
3. probe_links 从 P 主机对 D 本地测试 Store 运行 GET、PUT、双向，每方向 1/2/4/8 路。concurrent 标签只在另有真实模型负载且确认相交时使用。报告多尺寸线性截距与斜率、单路和整体带宽。HTTP 负载字节不含 TCP 头。负截距、非正斜率或不稳定拟合须复测。对照 timeline_path.channels.pid*.rank*.jsonl 的实际路径日志，按同一主机和采样窗口汇总，分别看获取通道前排队、实际收发、GPU 读写。不能将长轮询耗时当纯链路时间。开启 communication_calibration_enabled 后 links 示例为 {"p_to_d:2:P0:D0":[0.001,100000000]}，仅为格式，数值按实测替换。方向另一键为 d_to_p。使用 α+字节/B，默认引用 ver3，规划并发用派发槽位或批宽代理，未实现逐时刻竞争预测。
4. CSV events 保存请求计时和计算事件。samples 按 forward_id 去重 γ、κ，每请求保留流水线。流水线实测从 P 计算入口至计算和末次发布完成，含历史等待，不含之前预取、D 安装和后续 RPC。compute 场景只评估计算。layer_launch_ns 是主机发起，layer_start_ms 是相对该 P 初始化事件的 GPU 偏移，不能直接相减。CUDA Event 区间可能包含发射空隙，需 Nsight 区分 kernel 和排队。按区间并集计算忙时。t_SLO 和 E2E 均从 P 到达起算，分别止于 D 实际安装与响应完成，清理另计。
5. 独立运行训练和验证窗口，提前固定负载划分、参数、硬件与路由。合并各自 samples、link 的 JSONL，score 检查 ID 无交集，仍需人工保证数据划分独立。按 γ、κ、通信、流水线分别给 MAE、RMSE、MAPE、相对误差中位次序统计、P95、最大值和 ≤10% 比例。相对值用小数。缺预测或 MAPE、P95 任一超过 0.1 标为 diagnostic_only。未做真实标定，不声称达标。

## 正式对照

A 用 ver3 原调度。B 用 4.1 单计算槽、独立通信、单 Decode。C 在 B 基础开启连续 Decode。D 用 4.1 多计算槽，E 用 4.2 统一批量，D/E 均启用连续 Decode。分别扫描宽度 1/2/4/8 与通信流 1/2/4。固定模型 revision、GPU 型号数量和放置、TP、输入及到达、输出上限、EOS、路由、在途与副本上限、线程、显存、历史准备和预热。先等资源比较，再分别调优。记录有效并发、吞吐、时延分位、误差和失败。B/C 相对 A 也改变 P 模型执行入口，另做单流控制以识别这一影响。

当前证据只支持 CPU 控制与公式一致性。尚无实际 GPU 数值、计算重叠、连续迭代或性能结论。多机时钟、直接调用内部 API、显存上限与慢 D 安装是优先验收项。