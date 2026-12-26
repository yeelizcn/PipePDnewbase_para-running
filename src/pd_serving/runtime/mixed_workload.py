"""真实混合实验准备：预热 D 历史，用实际 token 构造下一轮，再交给原调度器。"""

from dataclasses import asdict, replace
import json
from pathlib import Path
import random
from uuid import uuid4

from ..input import build_request
from ..scheduler import RequestKind
from ..impl.vllm_d_endpoint import VLLMDClusterEndpoint
from .measurements import write_request_metrics
from .real_runner import prepare_requests, run_real_dataset


def next_turn_suffix(first, following, tokenizer):
    """从 Qwen 模板取得结束回答、下一条 user 及 assistant 起始标记。"""
    if not first.messages or not following.messages or following.messages[-1]["role"] != "user":
        raise ValueError("混合准备需要保留 messages 的 WildChat 转换记录")
    messages = [*first.messages, {"role": "assistant", "content": ""}, following.messages[-1]]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tuple(tokenizer.encode(text, add_special_tokens=False))
    if ids[:len(first.token_ids)] != first.token_ids:
        raise ValueError("模板的首轮 token 前缀不一致，不能拼接真实历史")
    suffix = ids[len(first.token_ids):]
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not suffix or suffix[0] != end_id:
        raise ValueError("当前混合构造仅支持以 <|im_end|> 结束回答的 Qwen2 模板")
    return suffix


def build_reprefill(first, following, version, suffix, config, tokenizer):
    """保留 D 的原始 token IDs，尾部未计算/不完整页在 P 上重算。"""
    tokens = tuple(version["token_ids"])
    computed = version["computed_tokens"]
    if (version["turn_index"] != 0 or tokens[:len(first.token_ids)] != first.token_ids
            or type(computed) is not int or not len(first.token_ids) <= computed <= len(tokens)):
        raise ValueError("D 返回的首轮历史身份或已计算长度不匹配")
    # D 可能已采样结束标记；模板只补一次，禁止 decode→encode 改写历史前缀。
    tail = suffix[1:] if tokens and tokens[-1] == suffix[0] else suffix
    ids = tokens + tail
    history = computed // config.block * config.block
    if history <= 0:
        raise ValueError("首轮历史不足一个 KV 页，请选择更长的首轮输入")
    if len(ids) + config.max_output_tokens > config.max_model_len:
        raise ValueError("真实回答加下一轮输入超过上下文，请缩短输入或扩大 max_model_len")
    return replace(following, request_id=first.session_id + "-turn-1",
                   session_id=first.session_id, turn_index=1, kind=RequestKind.REPREFILL,
                   token_ids=ids, history_tokens=history, new_tokens=len(ids) - history,
                   prompt=tokenizer.decode(ids, skip_special_tokens=False),
                   messages=(), arrival_time=0.0)


def save_records(path, records):
    """保存精确 token 工作负载；包含会话内容，按实验数据保管。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(row), ensure_ascii=False) + "\n"
                            for row in records), encoding="utf-8")


async def prepare_mixed_workload(records, config, cost_model, window, *,
                                 prefill_count, reprefill_count, seed, artifacts):
    """在正式计时前完成预热；不静默丢弃任务或伪造缓存缺失的历史。"""
    if prefill_count <= 0 or reprefill_count <= 0:
        raise ValueError("混合实验的 prefill 和 reprefill 数量都必须大于 0")
    if len(config.data["p_endpoints"]) < 2:
        raise ValueError("混合分离实验至少需要两个 P 模型副本")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.model["name"],
                                              revision=config.model["revision"],
                                              trust_remote_code=False)
    records, _ = prepare_requests(records, config, cost_model)
    firsts = [r for r in records if r.kind == RequestKind.PREFILL and r.turn_index == 0]
    following = {r.session_id: r for r in records if r.turn_index == 1}
    pairs = [(r, following[r.session_id]) for r in firsts if r.session_id in following]
    if len(pairs) < reprefill_count:
        raise ValueError("可用多轮会话不足；增大 --limit 或 --max-prompt-tokens")
    pairs = pairs[:reprefill_count]
    warm_sources = {r.session_id for r, _ in pairs}
    fresh = [r for r in firsts if r.session_id not in warm_sources][:prefill_count]
    if len(fresh) != prefill_count:
        raise ValueError("独立新会话不足；增大 --limit")
    run_id = uuid4().hex
    artifacts = Path(artifacts) / run_id
    artifacts.mkdir(parents=True, exist_ok=False)
    cluster = VLLMDClusterEndpoint(config)
    await cluster.check()
    capacities = await cluster.history_capacities()
    reserved = [0] * len(capacities)
    manifest, warm, specs, formal = [], [], [], []

    def renamed(row, index, phase):
        # 均匀选择初始会话的归属副本，此后仍由生产路由固定该会话。
        target = index % len(capacities)
        attempt = 0
        while True:
            session = f"mixed-{run_id}-{phase}-{index}-{attempt}"
            if cluster.replica_index(session) == target:
                break
            attempt += 1
        manifest.append({"source_session": row.session_id, "session_id": session,
                         "phase": phase, "d_replica": target})
        return replace(row, session_id=session, request_id=session + "-turn-0", arrival_time=0.0)

    def reserve(row, prompt_upper):
        index = cluster.replica_index(row.session_id)
        # 包括输出和一个保守额外页；保留所有版本至实验结束也不超过预算。
        blocks = (prompt_upper + config.max_output_tokens + config.block - 1) // config.block + 1
        reserved[index] += blocks

    for index, (first, second) in enumerate(pairs):
        row = renamed(first, index, "warmup")
        suffix = next_turn_suffix(first, second, tokenizer)
        upper = len(row.token_ids) + config.max_output_tokens + len(suffix)
        if upper + config.max_output_tokens > config.max_model_len:
            raise ValueError("预热回答的保守上限加下一轮超长；降低输入上限或 max_output_tokens")
        reserve(row, len(row.token_ids))
        reserve(row, upper)
        warm.append(row)
        specs.append((row, second, suffix))
    for index, row in enumerate(fresh):
        row = renamed(row, index, "fresh")
        reserve(row, len(row.token_ids))
        formal.append(row)
    for index, capacity in enumerate(capacities):
        if capacity["block_size"] != config.block:
            raise ValueError("D 实际页大小与配置不一致")
        available = capacity["max_blocks"] - capacity["used_blocks"]
        if reserved[index] > available:
            raise ValueError(f"D{index} 历史预算不足：本实验保守需 {reserved[index]} 页，"
                             f"当前空闲 {available} 页；减少任务数，或增大 history_max_tokens 后重启 D。"
                             "实际预算还受 GPU KV 页容量限制；旧历史可通过重启 D 清空。")
    (artifacts / "manifest.json").write_text(json.dumps({
        "run_id": run_id, "fingerprint": config.fingerprint,
        "model": config.model, "max_model_len": config.max_model_len,
        "max_output_tokens": config.max_output_tokens,
        "d_endpoints": config.data["d_endpoints"], "source_mapping": manifest,
        "initial_capacity": capacities, "reserved_blocks": reserved,
        "note": "工作负载含真实生成回答；同 seed 不保证跨预热运行得到相同历史。",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    save_records(artifacts / "warmup.jsonl", warm)
    print(f"WARMUP：开始 {len(warm)} 个首轮任务，结果目录 {artifacts}", flush=True)
    warm, plans = prepare_requests(warm, config, cost_model)
    result = await run_real_dataset(warm, config, cost_model, window, plans)
    (artifacts / "warmup_results.jsonl").write_text("".join(json.dumps({
        "request_id": row.request_id, "decoded_text": row.decoded_text,
    }, ensure_ascii=False) + "\n" for row in result.completed), encoding="utf-8")
    write_request_metrics(artifacts / "warmup.csv", result, cost_model,
                          experiment_id=config.experiment_id, backend="vllm-warmup",
                          model=config.model, tp=config.tp, arrival_rate=None,
                          arrival_seed=seed, plans=plans)
    histories = []
    for first, second, suffix in specs:
        request = build_request(first, first.new_tokens)
        versions = await cluster.describe_history(request)
        version = next((v for v in versions if v["turn_index"] == 0), None)
        if version is None:
            raise ValueError("预热历史已缺失，禁止以重算历史代替 reprefill")
        histories.append({"session_id": first.session_id, **version})
        formal.append(build_reprefill(first, second, version, suffix, config, tokenizer))
    (artifacts / "histories.jsonl").write_text("".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in histories), encoding="utf-8")
    random.Random(seed).shuffle(formal)
    save_records(artifacts / "mixed.jsonl", formal)
    print(f"MIXED READY：prefill={prefill_count}, reprefill={reprefill_count}；"
          "即将开始正式到达计时，预热不计入正式 CSV", flush=True)
    return formal, artifacts
