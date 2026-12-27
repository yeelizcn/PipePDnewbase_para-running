"""数据集入口：运行双队列调度、模拟/真实 P/D，或离线预览层分组。"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any
from uuid import uuid4

# 支持从源码目录直接运行脚本，无需先安装项目或配置 PYTHONPATH。
_PROJECT_ROOT = Path(__file__).resolve().parent
_SRC_ROOT = _PROJECT_ROOT / "src"
if not _SRC_ROOT.is_dir():
    raise RuntimeError(f"找不到项目源码目录: {_SRC_ROOT}")
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from pd_serving import CostModel
from pd_serving.impl import InMemoryKVConnector
from pd_serving.input import apply_poisson_arrivals, load_dataset, load_wildchat
from pd_serving.input.wildchat import DATASET_ID
from pd_serving.interfaces import KVBundle, KVChunk, PrefillOutput
from pd_serving.runtime import PDServingEngine, run_dataset


class DatasetPWorker:
    """数据集运行用 P worker；完整请求计算后一次性生成 KV。"""

    async def execute_prefill(self, request, history_kv) -> PrefillOutput:
        """模拟 P 集群按入口层计划完成计算并生成分组 KV bundle。"""

        plan = request.layer_plan
        if plan is None:
            raise ValueError("模拟 P 执行前必须完成入口分组")
        groups = plan.p_to_d

        kv = KVBundle(
            request.request_id,
            tuple(KVChunk(
                f"p-{request.request_id}-{group.start}-{group.end}",
                group.start, group.end, request.new_tokens, 0,
                f"dataset://p/{request.request_id}/{group.start}-{group.end}",
            ) for group in groups),
        )
        return PrefillOutput(request.request_id, kv, request.input_ref)


class DatasetDEndpoint:
    """数据集运行用 D endpoint，保存传回 D 的 KV。"""

    def __init__(self) -> None:
        self.decode_requests: list[str] = []

    async def export_history_kv(self, request) -> KVBundle:
        """提供 re-prefill 所需的历史 KV。"""

        plan = request.layer_plan
        if plan is None:
            raise ValueError("模拟 reprefill 执行前必须完成入口分组")
        groups = plan.d_to_p

        return KVBundle(
            request.request_id,
            tuple(KVChunk(
                f"d-{request.request_id}-{group.start}-{group.end}",
                group.start, group.end, request.history_tokens, 0,
                f"dataset://d/{request.request_id}/{group.start}-{group.end}",
            ) for group in groups),
        )

    async def enqueue_decode(self, request, kv: KVBundle) -> None:
        """记录 KV 已一次性到达 D，随后可进入 decode。"""

        self.decode_requests.append(request.request_id)


def _read_yaml(path: Path) -> dict[str, Any]:
    """读取 YAML 配置。"""

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("请先安装 PyYAML: python -m pip install pyyaml") from exc
    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是对象: {path}")
    return data


def build_engine(root: Path) -> PDServingEngine:
    """根据配置创建当前简化执行模式的运行时引擎。"""

    model_config = _read_yaml(root / "configs" / "model.yaml")
    cost_config = _read_yaml(root / "configs" / "cost_model.yaml")
    model = model_config["model"]
    costs = cost_config["cost_model"]
    raw_points = costs.get("calibration_points", [])
    if not isinstance(raw_points, list):
        raise ValueError("cost_model.calibration_points 必须是列表")
    calibration_points = tuple(
        (int(point[0]), float(point[1]))
        for point in raw_points
        if isinstance(point, (list, tuple)) and len(point) == 2
    )
    if len(calibration_points) != len(raw_points):
        raise ValueError("calibration_points 的每项必须是 [L, seconds]")
    raw_regimes = costs.get("calibration_regimes", [])
    regimes = []
    for regime in raw_regimes:
        if not isinstance(regime, dict) or "points" not in regime:
            raise ValueError("calibration_regimes 每项必须包含 points")
        points = tuple((int(p[0]), float(p[1])) for p in regime["points"]
                       if isinstance(p, (list, tuple)) and len(p) == 2)
        if len(points) != len(regime["points"]):
            raise ValueError("calibration_regimes.points 必须是 [L, seconds]")
        regimes.append((regime.get("max_length"), points))
    cost_model = CostModel(
        int(model["d_model"]), int(model["d_ff"]),
        float(costs["projection_coeff"]), float(costs["linear_coeff"]),
        float(costs["attention_coeff"]), float(costs["history_coeff"]),
        num_layers=int(model["num_layers"]),
        layer_fixed_seconds=float(costs.get("layer_fixed_seconds", 0.0)),
        calibration_points=calibration_points,
        calibration_regimes=tuple(regimes),
    )
    return PDServingEngine(
        cost_model, DatasetPWorker(), DatasetDEndpoint(), InMemoryKVConnector(),
        float(costs["starvation_window_seconds"]),
    )


def _is_wildchat_source(source: str | None) -> bool:
    """判断 CLI 输入是否表示 Hugging Face WildChat-1M。"""

    if source is None:
        return True
    normalized = source.rstrip("/")
    return normalized in {
        "wildchat",
        DATASET_ID,
        f"https://huggingface.co/datasets/{DATASET_ID}",
    }


def _write_jsonl(path: Path, records: list[Any]) -> None:
    """将已转换的请求保存为可离线复用的 JSONL。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


async def run(
    root: Path,
    dataset: str | None,
    *,
    limit: int,
    split: str,
    revision: str,
    model_revision: str | None,
    cache_dir: str | None,
    max_prompt_tokens: int,
    output: Path | None,
    prepare_only: bool,
    p_gpu_count: int | None,
    gpus_per_worker: int | None,
    backend: str = "simulated",
    pd_config_path: Path | None = None,
    plan_only: bool = False,
    plan_output: Path | None = None,
    arrival_rate: float | None = None,
    arrival_seed: int = 0,
    preserve_arrival_times: bool = False,
    metrics_output: Path | None = None,
    agent_reference: bool = False,
    reference_start: int = 0,
    reference_count: int | None = None,
    mixed_workload: bool = False,
    prefill_count: int = 2,
    reprefill_count: int = 2,
    mixed_artifacts: Path = Path("outputs/mixed"),
) -> None:
    """读取 WildChat 或本地数据，生成调度计划并执行全部请求。"""

    if mixed_workload and (backend != "vllm" or prepare_only or plan_only):
        raise ValueError("真实混合模式需要 backend=vllm，不能与 prepare-only/plan-only 同用")
    model_config = _read_yaml(root / "configs" / "model.yaml")
    model = model_config["model"]
    if backend == "vllm" or plan_only or agent_reference:
        from pd_serving.runtime.pd_config import PDConfig
        default_config = "v4.yaml" if agent_reference else "pd.yaml"
        config = PDConfig(pd_config_path or root / "configs" / default_config,
                          root / "configs" / "model.yaml")
        if backend == "vllm" and not plan_only and not prepare_only:
            config.require_deployable()
    if agent_reference:
        from pd_serving.input.agent_reference import check_config, iter_reference, load_reference
        if not dataset or mixed_workload or arrival_rate is not None or output is not None:
            raise ValueError("agent reference requires a local trace without rewriting or resampling")
        check_config(config, executing=backend == "vllm" and not (prepare_only or plan_only))
        if prepare_only:
            total = sum(1 for _ in iter_reference(dataset, start=reference_start, count=reference_count))
            print(f"Validated {total} offline reference requests")
            return
        records = load_reference(dataset, start=reference_start, count=reference_count)
        preserve_arrival_times = True
        print(f"Offline reference replay: {len(records)} requests, "
              f"{sum(r.history_tokens for r in records) // 16} history pages")
    elif reference_start or reference_count is not None:
        raise ValueError("window selection requires --agent-reference")
    elif _is_wildchat_source(dataset):
        records = load_wildchat(
            str(model["name"]), limit=limit, split=split, revision=revision,
            model_revision=(model_revision or str(model.get("revision", "main"))),
            cache_dir=cache_dir, max_prompt_tokens=max_prompt_tokens,
        )
    else:
        records = load_dataset(Path(dataset).expanduser().resolve())
    if not records:
        raise RuntimeError("数据集没有转换出可执行请求，请检查 limit、split 或数据内容")
    if mixed_workload:
        from pd_serving.runtime.mixed_workload import prepare_mixed_workload
        if arrival_rate is not None:
            # 提前校验，避免预热完成后才发现到达参数错误。
            apply_poisson_arrivals([], rate=arrival_rate, seed=arrival_seed)
        if model_revision is not None and model_revision != config.model["revision"]:
            raise ValueError("真实混合模式 tokenizer revision 必须与 P/D 模型一致")
        if ((p_gpu_count is not None and p_gpu_count != len(config.data["p_endpoints"]) * config.tp)
                or (gpus_per_worker is not None and gpus_per_worker != config.tp)):
            raise ValueError("真实混合模式卡数/TP 必须与已配置的 P endpoint 一致")
        engine = build_engine(root)
        records, artifact_dir = await prepare_mixed_workload(
            records, config, engine.cost_model, engine.prefill_queue.max_wait_seconds,
            prefill_count=prefill_count, reprefill_count=reprefill_count,
            seed=arrival_seed, artifacts=mixed_artifacts)
        output = output or artifact_dir / "arrivals.jsonl"
    if arrival_rate is not None:
        records = apply_poisson_arrivals(records, rate=arrival_rate, seed=arrival_seed)
        print(f"已生成泊松到达过程: rate={arrival_rate:g} tasks/s, seed={arrival_seed}", flush=True)
    if output is not None:
        _write_jsonl(output.resolve(), records)
        print(f"已保存转换后的请求: {output.resolve()}")
    if prepare_only:
        print(f"已转换请求: {len(records)}")
        return

    engine = build_engine(root)
    experiment_id = uuid4().hex
    planned = {}
    new_tokens = int(_read_yaml(root / "configs" / "cost_model.yaml")["cost_model"]["default_new_tokens"])
    clusters = model_config.get("clusters", {}).get("p", {})
    cards = int(clusters.get("gpu_count", 2) if p_gpu_count is None else p_gpu_count)
    cards_per_worker = int(
        clusters.get("gpus_per_worker", 1) if gpus_per_worker is None else gpus_per_worker
    )
    if backend == "vllm" or plan_only:
        from pd_serving.runtime.real_runner import prepare_requests, run_real_dataset
        config.experiment_id = experiment_id
        if model_revision is not None and model_revision != config.model["revision"]:
            raise ValueError("真实模式 tokenizer revision 必须与 P/D 模型 revision 相同")
        actual_cards = len(config.data["p_endpoints"]) * config.tp
        if ((p_gpu_count is not None and p_gpu_count != actual_cards)
                or (gpus_per_worker is not None and gpus_per_worker != config.tp)):
            raise ValueError("真实模式卡数/TP 必须与 pd.yaml 中已启动的 endpoint 一致")
        records, planned = prepare_requests(records, config, engine.cost_model, plan_layers=plan_only)
        if plan_only:
            plans = [request.layer_plan.to_dict() for request in planned.values()]
            if plan_output:
                plan_output.parent.mkdir(parents=True, exist_ok=True)
                plan_output.write_text(json.dumps(plans, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"task_layer_plans": plans}, ensure_ascii=False, indent=2), flush=True)
            print("仅生成入口分组，未调用 P/D 服务。")
            return
        print("执行模式: 真实 vLLM P/D，按层组传输 KV", flush=True)
        window = engine.prefill_queue.max_wait_seconds
        result = await run_real_dataset(
            records, config, engine.cost_model, window, planned,
            preserve_arrival_times=preserve_arrival_times or arrival_rate is not None,
        )
        plans = [request.layer_plan.to_dict() for request in planned.values()]
        if plan_output:
            plan_output.parent.mkdir(parents=True, exist_ok=True)
            plan_output.write_text(json.dumps(plans, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        print("执行模式: 模拟 P/D（不加载模型、不传输真实 KV）", flush=True)
        from pd_serving.runtime.pd_config import PDConfig
        simulated_config = config if agent_reference else PDConfig(
            pd_config_path or root / "configs" / "pd.yaml",
            root / "configs" / "model.yaml",
        )

        def group_simulated(request):
            """模拟模式也走同一个可替换分组入口，只跳过真实 token 校验。"""
            grouped = simulated_config.plan_request(
                request, engine.cost_model, require_token_ids=False,
            )
            planned[request.request_id] = grouped
            return grouped

        result = await run_dataset(
            engine, records, new_tokens, p_gpu_count=cards,
            gpus_per_worker=cards_per_worker,
            worker_factory=lambda _kind, _gpu_ids: DatasetPWorker(),
            request_planner=group_simulated,
            preserve_arrival_times=preserve_arrival_times or arrival_rate is not None,
        )
    if agent_reference:
        result.summary.update(replay_mode="offline_reference_replay", reference_start=reference_start,
                              reference_count=len(records))
    if metrics_output:
        from pd_serving.runtime.measurements import write_request_metrics
        write_request_metrics(metrics_output, result, engine.cost_model,
                              experiment_id=experiment_id, backend=backend, model=model,
                              tp=config.tp if backend == "vllm" else cards_per_worker,
                              arrival_rate=arrival_rate, arrival_seed=arrival_seed, plans=planned)
        print(f"已保存实验任务数据: {metrics_output.resolve()}，experiment_id={experiment_id}")
    print(f"已提交请求: {result.submitted}")
    print(f"已完成请求: {len(result.completed)}")
    print(
        "分卡结果:",
        f"prefill={result.plan.allocation.prefill_gpus},",
        f"reprefill={result.plan.allocation.reprefill_gpus}",
    )
    print("完成顺序:", ", ".join(item.request_id for item in result.completed))
    for item in result.completed:
        print(json.dumps({"request_id": item.request_id,
                          "timing": asdict(result.timings[item.request_id])}, ensure_ascii=False))
        if item.decoded_text is not None:
            print(json.dumps({"request_id": item.request_id, "text": item.decoded_text}, ensure_ascii=False))


def main() -> None:
    """解析数据源和运行参数，启动一次数据集运行。"""

    parser = argparse.ArgumentParser(description="运行 WildChat-1M 或本地 prefill/reprefill 数据集")
    parser.add_argument(
        "dataset", nargs="?",
        help="默认读取 Hugging Face WildChat-1M；也可传 wildchat、数据集 URL 或本地 .json/.jsonl",
    )
    parser.add_argument("--agent-reference", action="store_true",
                        help="Replay offline SWE-smith JSONL with read-only reference histories")
    parser.add_argument("--reference-start", type=int, default=0, help="Zero-based request offset")
    parser.add_argument("--reference-count", type=int, help="Exact number of requests to replay")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--limit", type=int, default=100, help="WildChat 读取的对话数")
    parser.add_argument("--split", default="train", help="Hugging Face 数据集 split")
    parser.add_argument("--revision", default="main", help="Hugging Face 数据集 revision")
    parser.add_argument("--model-revision", default=None, help="tokenizer revision，默认使用配置值")
    parser.add_argument("--cache-dir", default=None, help="Hugging Face 缓存目录")
    parser.add_argument("--max-prompt-tokens", type=int, default=8192)
    parser.add_argument("--output", type=Path, help="保存转换后的 JSONL 路径")
    parser.add_argument("--prepare-only", action="store_true", help="只下载并转换数据，不执行调度")
    parser.add_argument("--p-gpu-count", type=int, default=None, help="覆盖配置中的 P 集群 GPU 数")
    parser.add_argument("--gpus-per-worker", type=int, default=None, help="覆盖每个 P worker 的 GPU 数")
    parser.add_argument("--backend", choices=["simulated", "vllm"], default="simulated")
    parser.add_argument("--pd-config", type=Path, help="真实 P/D 服务与层分组配置")
    parser.add_argument("--plan-only", action="store_true", help="返回每个任务的层分组，不调用 GPU 服务")
    parser.add_argument("--plan-output", type=Path, help="保存层分组计划 JSON")
    arrivals = parser.add_mutually_exclusive_group()
    arrivals.add_argument("--arrival-rate", type=float, default=None,
                          help="按泊松过程生成任务到达率（任务/秒）")
    arrivals.add_argument("--preserve-arrival-times", action="store_true",
                          help="按输入 arrival_time 相对秒数开放式投递，默认整批同时到达")
    parser.add_argument("--arrival-seed", type=int, default=0,
                        help="泊松到达过程的随机种子")
    parser.add_argument("--metrics-output", type=Path,
                        help="保存任务 CSV 与配置快照；GPU/通信原始计时需另启用 measurement")
    parser.add_argument("--mixed-workload", action="store_true",
                        help="真实预热历史后构造 prefill/reprefill 混合实验，需要所有 P/D 服务就绪")
    parser.add_argument("--prefill-count", type=int, default=2, help="混合实验的新会话任务数")
    parser.add_argument("--reprefill-count", type=int, default=2, help="混合实验的预热会话下一轮任务数")
    parser.add_argument("--mixed-artifacts", type=Path, default=Path("outputs/mixed"),
                        help="混合准备的源映射、预热指标和精确 token 工作负载目录")
    args = parser.parse_args()
    if args.mixed_workload and (args.backend != "vllm" or args.prepare_only or args.plan_only):
        parser.error("--mixed-workload 需要 --backend vllm，不能与 prepare-only/plan-only 同用")
    if args.mixed_workload and (args.prefill_count <= 0 or args.reprefill_count <= 0):
        parser.error("混合任务数量必须大于 0")
    if args.prepare_only and args.plan_only:
        parser.error("--prepare-only 与 --plan-only 不能同时使用")
    if args.metrics_output and (args.prepare_only or args.plan_only):
        parser.error("--metrics-output 只用于实际执行批次，不能与 prepare-only/plan-only 同用")
    if args.plan_output and args.backend != "vllm" and not args.plan_only:
        parser.error("--plan-output 需要 --plan-only 或 --backend vllm")
    asyncio.run(run(
        args.root.resolve(), args.dataset, limit=args.limit, split=args.split,
        revision=args.revision, model_revision=args.model_revision, cache_dir=args.cache_dir,
        max_prompt_tokens=args.max_prompt_tokens, output=args.output,
        prepare_only=args.prepare_only, p_gpu_count=args.p_gpu_count,
        gpus_per_worker=args.gpus_per_worker,
        backend=args.backend, pd_config_path=args.pd_config,
        plan_only=args.plan_only, plan_output=args.plan_output,
        arrival_rate=args.arrival_rate, arrival_seed=args.arrival_seed,
        preserve_arrival_times=args.preserve_arrival_times,
        metrics_output=args.metrics_output,
        agent_reference=args.agent_reference, reference_start=args.reference_start,
        reference_count=args.reference_count,
        mixed_workload=args.mixed_workload, prefill_count=args.prefill_count,
        reprefill_count=args.reprefill_count, mixed_artifacts=args.mixed_artifacts,
    ))


if __name__ == "__main__":
    main()
