"""连接输入、调度器和 P/D 执行适配器。"""

from dataclasses import replace

from ..interfaces import DClusterEndpoint, KVConnector, PClusterWorker, PrefillOutput, execute_pd_flow
from ..input import RequestInput, build_request
from ..scheduler import CostModel, QueueScheduler, Request, RequestKind


class PDServingEngine:
    """PD serving 运行时：构造请求、估算耗时、排队并执行数据流。"""

    def __init__(self, cost_model: CostModel, p_worker: PClusterWorker, d_cluster: DClusterEndpoint, connector: KVConnector, starvation_window_seconds: float, *, request_planner=None) -> None:
        self.request_planner = request_planner
        self.cost_model = cost_model
        self.p_worker = p_worker
        self.d_cluster = d_cluster
        self.connector = connector
        self.prefill_queue = QueueScheduler(starvation_window_seconds)
        self.reprefill_queue = QueueScheduler(starvation_window_seconds)
        self.batch_running = False

    def plan_request(self, request, planner=None):
        """仅在入队前附加计划，禁止改变请求的 token、类型和到达时间。"""
        planner = planner or self.request_planner
        if planner is None or request.layer_plan is not None:
            return request
        grouped = planner(request)
        if grouped.layer_plan is None or replace(grouped, layer_plan=None) != request:
            raise ValueError("分组函数只能附加 layer_plan，不能改变请求")
        return grouped

    def submit(self, data: RequestInput, new_tokens: int) -> Request:
        """把输入构造成 Request，估算耗时后放入对应队列。"""

        if self.batch_running:
            raise RuntimeError("当前批次运行中，请在本批完成后再提交新任务")
        request = self.plan_request(build_request(data, new_tokens))
        queue = self.reprefill_queue if request.kind == RequestKind.REPREFILL else self.prefill_queue
        queue.submit(request, self.cost_model.estimate(request))
        return request

    def finalize_request(self, request, planner):
        """SJF 出队后的分组只能改变边界，不能重写计算向量或请求身份。"""
        grouped = planner(request)
        if (grouped.layer_plan is None or not grouped.layer_plan.p_to_d
                or replace(grouped, layer_plan=None) != replace(request, layer_plan=None)
                or request.layer_plan is None
                or grouped.layer_plan.layer_compute_seconds != request.layer_plan.layer_compute_seconds
                or grouped.layer_plan.request_id != request.request_id):
            raise ValueError("出队分组必须保留请求与缓存的逐层计算时间，并提供完整出站计划")
        return grouped

    async def execute_next(
        self, now: float, reprefill: bool = False, *,
        p_worker: PClusterWorker | None = None,
    ) -> PrefillOutput | None:
        """从指定队列取出一个请求并执行完整 P/D 数据流。"""

        queue = self.reprefill_queue if reprefill else self.prefill_queue
        request = queue.pop_next(now)
        if request is None:
            return None
        return await execute_pd_flow(
            request, self.p_worker if p_worker is None else p_worker,
            self.d_cluster, self.connector,
        )
