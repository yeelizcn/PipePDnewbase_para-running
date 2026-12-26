"""Run in isolated Python against exactly one source tree, never write into it."""

import sys
from pathlib import Path
from dataclasses import asdict
import json
import hashlib
import os

root = Path(sys.argv[1]).resolve()
os.chdir(root)
sys.path[:0] = [str(root / "src"), str(root)]
from main import build_engine
from pd_serving.runtime.pd_config import PDConfig
from pd_serving.scheduler import Request, RequestKind
from pd_serving.impl.vllm_p_worker import VLLMPClusterWorker, VLLMPWorkerConfig
from tests.test_pipeline_roundtrip import reference

v4 = (root / "configs/v4.yaml").exists()
if v4:
    from pd_serving.runtime.prediction import predict
cfg = PDConfig("configs/v4.yaml" if v4 else "configs/pd.yaml", "configs/model.yaml")
cost = build_engine(root).cost_model
worker = VLLMPClusterWorker(VLLMPWorkerConfig("http://unused", (0,)), cfg)
for h, l in [(0, 1), (0, 128), (128, 64), (512, 128), (1024, 32)]:
    ids = tuple(range(h + l))
    req = Request(
        "a",
        RequestKind.REPREFILL if h else RequestKind.PREFILL,
        l,
        h,
        session_id="s",
        turn_index=int(h > 0),
        token_ids=ids,
    )
    deferred = cfg.plan_request(req, cost, defer_grouping=True)
    req = cfg.plan_request(deferred, cost)
    if v4:
        req = predict([req], cfg, cost, 1, ["P0:D0"])[0][0]
    desc = worker.prepare_prefill(req).transfer_metadata.copy()
    del desc["namespace"]
    cache = {}
    for g in req.layer_plan.p_to_d:
        for i in range(g.start, g.end):
            prefix = reference(ids[:h], i)
            cache[i] = prefix + reference(ids, i)[h:]
    assert len(cache) == cfg.layers
    print(
        json.dumps(
            dict(
                H=h,
                L=l,
                plan=asdict(req.layer_plan),
                desc=desc,
                reference_kv=hashlib.sha256(json.dumps(cache, sort_keys=True).encode()).hexdigest(),
            ),
            sort_keys=True,
        )
    )
for name, module in list(sys.modules.items()):
    if name.startswith(("pd_serving", "tests.")) or name == "main":
        assert Path(module.__file__).resolve().is_relative_to(root), name
