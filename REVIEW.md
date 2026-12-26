# ver3 审查与改造清单
 main → real_runner → dataset_runner：保留估时和分卡，替换单消费者与 2×在途限制。
 interfaces 的单请求控制面保留供兼容；新路径按请求持有 namespace、任务与清理责任。
 serve / grouped_vllm_connector：区分 P 专用执行与 D 原生多序列。原 step、loads、sends、单计时器不能跨前向共享。
 history_exports / gpu_history / endpoint：扩展导出线程，保留 pin；活跃序列预留多份页，按会话保护 Decode。
 服务器 rtx3090 的 pp-env 中 vllm-0.11.0：forward_context.py:289/324 全局可变，
 gpu_model_runner.py:310 共用 InputBatch；不可并发重入 execute_model。
 自定义 P 仅用单卡 eager 非量化 Qwen2 权重与 paged FlashAttention，绕开共享 runner 工作区和图捕获。
 D 仍由 vLLM 按迭代调度，不在并行线程调用其模型。真实 CUDA 并发与插件 ABI 需实机验证。
 