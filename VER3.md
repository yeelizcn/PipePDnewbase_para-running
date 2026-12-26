# PipePD ver3 · 第二轮实验

依据 Obsidian 中 2026-12-14 首次实验的《03 w48 · 原因复盘》和《04 第二轮实验 · 改动计划》，在 ver2 本地工作副本上实现 PipePD 侧改动。保留 SJF 与老化、静态 P 分工、会话 SHA-256 路由、每副本 `max_num_seqs=1`、原单请求层组规划及成本模型。两个 P 副本对应四个全局在途名额。

## 如何切换实验组

| 组 | 输入 | `history_export_mode` |
|---|---|---|
| A | 原 w48 | `locked` |
| B | 1∶1 配对输入 | `locked` |
| C | 原 w48 | `async` |
| D | 1∶1 配对输入 | `async` |

`async` 是 ver3 的默认模式。每个 D Worker 使用一个专用导出线程和一个独立 CUDA Stream。提交返回 namespace 作为句柄。后台线程等待保留历史页时记录的 CUDA 事件，依次完成每组 GPU 读取、D2H、序列化和上传。P 端按组等待。只有所有 rank 完成才确认整个请求导出成功。`locked` 保留原来的整请求互斥和同步导出，使用相同的回放入口与计时。它是 ver3 内的锁对照，其他修复和埋点同样生效。

历史按 `(session_id, turn_index - 1)`、已计算长度和前缀摘要校验。缺失时回放拒绝启动。在线多轮调用方应先等上一轮历史就绪。历史页在后台任务结束前保留引用，淘汰或替换只会延后向 vLLM 上报可释放的请求。取消时先停止后续分组，等待已发起的复制和 PUT 退出，再释放句柄和临时对象。若远端失联且无法确认排空，驱动会报错，需检查服务和存储后再运行下一窗。

## 单机逐窗回放

将 `configs/pd.yaml` 复制到实际部署配置。沿用实验机器已验证的模型、端口、GPU 映射、标定参数、密钥和容量。仓库中的地址及硬件参数是示例。首次方案 A 为两个 TP=1 的 P 副本和两个 TP=1 的 D 副本。下面给出专用同机回放的配置片段。

```yaml
history_export_mode: async
read_only_history: true
prepare_reference_history: true
history_max_tokens: 81920
timeline_path: /tmp/pipepd-ver3/replay
```

- `timeline_path` 是文件名前缀。驱动和所有 P/D 进程需使用同一主机时钟和同一可读写目录。默认 `null`，关闭时不会产生 Worker 侧 `t_SLO_ms`。启用时间线无需开启完整 CUDA 标定。更新代码及配置后重启 KV Store 和所有 P/D 服务。
- `prepare_reference_history` 默认为 `false`。打开后要求 `read_only_history: true`，使用空缓存的专用 D 实例。驱动先校验每个副本的预算，按 `token_ids[:H]` 做真实前向并保存上一轮版本，逐条检查，计时阶段禁止在线生成覆盖历史。退出窗口时清空此次参考历史索引，实际页释放由 vLLM 的 `get_finished` 路径完成。已有外部准备流程时只打开 `read_only_history`，由外部流程管理清理。在线生成历史时两项均关闭。
- 每次传入一个窗口的 PipePD JSONL，使用相对窗首的 `arrival_time` 秒数。首轮 `H=0`，后续轮按 16 token 对齐，`H + L = len(token_ids)`。保留真实会话、轮次和输出预算。`--preserve-arrival-times` 和 `--arrival-rate` 互斥。

```bash
python main.py window_001/requests.jsonl --backend vllm \
  --pd-config configs/pd.local.yaml --preserve-arrival-times \
  --metrics-output results/C/001.csv --plan-output results/C/001.groups.json
```

## 结果与验收

`result.timings[request_id].events` 保留单调纳秒时间戳。CSV 单列常用指标，`events` 保存完整 JSON。`*.csv.meta.json` 的 `replay` 记录窗口 ID、历史准备、整窗实耗及有效吞吐。Worker 的原始 JSONL 由窗口 ID、进程号和 TP rank 区分。

| 字段 | 口径 |
|---|---|
| `p_arrival_ns` | 开放式投递协程实际入队前的时间，计划时间另存 `arrival_at` |
| `first_compute_ns` | P Worker 首个 Qwen 解码层的前向入口，取最早 rank。此处为 CPU 钩子时间，不能解释为 GPU kernel 启动时间 |
| `history_first_ready_ns` | P 上第 0 组历史完成 H2D 的最晚 rank 时间 |
| `kv_d_ready_ns` | D 端所有预期组和 rank 的接收 CUDA 事件同步完成后的最晚时间，缺组、重复或时序异常会报错 |
| `response_complete_ns` | 驱动收到完整非流式生成结果，早于临时 KV 清理 |
| `t_SLO_ms`、`E2E_ms`、`post_kv_ms` | 分别从实际入口到 D 就绪、实际入口到完整响应、D 就绪到完整响应 |
| `history_effective_MB_s` | 单请求 D→P 总线传字节数除以首个 rank 提交至最后一组发布的秒数，含排队与序列化 |
| `history_replay_MB_s` | 窗内 D→P 总线传字节数除以有效回放秒数，含空闲时段 |

有效回放从第一条实际入队到最后一条响应完成。跨窗吞吐使用总完成量除以各窗有效秒数之和。`output_tokens` 和 `finish_reason` 来自服务响应。历史准备、清理和缺失的 GPU 事件均不用于推算 E2E。

本地可运行 `python -m pytest -q`。真实服务器先用同一 D 的两个会话验证 B 的 `export_worker_start_ns`、`export_gpu_read_ns` 是否早于 A 的 `response_complete_ns`，结合 GPU 时间线确认设备并发，再做跨副本对照和输出校验。CPU 测试不能证明 GPU 并发或性能收益。数据集重采样、DistServe 回放、四卡连续监测和配对分析属于独立实验步骤。
