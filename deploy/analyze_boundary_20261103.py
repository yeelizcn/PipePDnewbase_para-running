"""Train only on train phases; score locked interpolants on validation phase."""
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
import numpy as np
import yaml
import main
from src.pd_serving.scheduler import Request, RequestKind
from src.pd_serving.runtime.layer_planner import group_task_layers

out = Path('outputs/boundary-calibration-20261103')
groups = defaultdict(list)
for path in Path('logs').glob('calibration-long-20261103*.jsonl'):
    for line in path.open():
        r = json.loads(line)
        if (r.get('request_id','').startswith('boundary-')
                and r.get('record_type')=='compute_interval' and r.get('scope')=='layer'):
            groups[(r['experiment_id'],r['vllm_request_id'])].append(r)
samples=[]
for rows in groups.values():
    assert len(rows)==28 and len({r['layer'] for r in rows})==28
    r=rows[0]
    assert r['actual_H']==0 and r['timing_schema']==3 and not r['warmup']
    samples.append(dict(id=r['request_id'],L=r['actual_L'],gpu_uuid=r['gpu_uuid'],
        gamma=float(np.mean([s['layer_model_seconds'] for s in rows])),
        kappa=float(np.mean([s['kv_ready_excluding_external_wait_seconds'] for s in rows])),
        intervals={key:float(np.mean([s[key] for s in rows])) for key in
                   ('qkv_seconds','o_projection_seconds','mlp_seconds','attention_kv_seconds')}))
train=[s for s in samples if s['id'].startswith('boundary-train')]
test=[s for s in samples if s['id'].startswith('boundary-validation-')]
assert len(train)==40 and len(test)==57
lengths=sorted({s['L'] for s in train})
gp=tuple((l,float(np.median([s['gamma'] for s in train if s['L']==l]))) for l in lengths)
kp=tuple((l,0,float(np.median([s['kappa'] for s in train if s['L']==l]))) for l in lengths)
old=main.build_engine(Path('.')).cost_model
model=replace(old,calibration_regimes=((511,old.calibration_regimes[0][1]),(None,gp)))
cfg=yaml.safe_load(Path('configs/cost_model.yaml').read_text())
cfg['cost_model']['calibration_regimes']=[dict(max_length=511,points=[list(p) for p in old.calibration_regimes[0][1]]),dict(max_length=None,points=[list(p) for p in gp])]
(out/'cost_model.candidate.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
pd=yaml.safe_load(Path('outputs/long-diagnostic-20261103/gpu1.yaml').read_text())
pd['grouping'].update(kv_ready_intercept_seconds=None,kv_ready_seconds_per_token=None,
                     kv_ready_calibration_points=[list(p) for p in kp])
(out/'pd.candidate.yaml').write_text(yaml.safe_dump(pd,sort_keys=False))
for s in test:
    req=Request('eval',RequestKind.PREFILL,s['L'],0)
    s['old_gamma']=old.estimate_layer(req)
    s['pred_gamma']=model.estimate_layer(req)
    plan=group_task_layers('eval',new_tokens=s['L'],history_tokens=0,d_model=model.d_model,
        d_ff=model.d_ff,num_layers=28,projection_coeff=model.projection_coeff,
        linear_coeff=model.linear_coeff,attention_coeff=model.attention_coeff,
        history_coeff=model.history_coeff,num_kv_heads=4,head_dim=128,bytes_per_element=2,
        tensor_parallel_size=1,bandwidth_bytes_per_second=1e9,launch_seconds=.001,
        precomputed_compute_seconds=[s['pred_gamma']]*28,kv_ready_calibration_points=kp,
        defer_grouping=True)
    s['pred_kappa']=plan.kv_ready_seconds

def score(rows,pred,target):
    e=np.array([abs(s[pred]/s[target]-1)*100 for s in rows])
    return dict(n=len(rows),mape=float(e.mean()),p95=float(np.percentile(e,95)),
        maximum=float(e.max()),within10=int(sum(e<=10)))

summary=[]
for l in sorted({s['L'] for s in test}):
    rows=[s for s in test if s['L']==l]
    summary.append(dict(L=l,unseen_length=l not in lengths,
        gamma_ms=float(np.mean([s['gamma'] for s in rows]))*1000,
        pred_gamma_ms=rows[0]['pred_gamma']*1000,
        kappa_ms=float(np.mean([s['kappa'] for s in rows]))*1000,
        pred_kappa_ms=rows[0]['pred_kappa']*1000,
        gamma=score(rows,'pred_gamma','gamma'),kappa=score(rows,'pred_kappa','kappa')))
result=dict(training=train,validation=test,gamma_points=gp,kappa_points=kp,summary=summary,
    metrics={name:{'old_gamma':score(rows,'old_gamma','gamma'),
                   'gamma':score(rows,'pred_gamma','gamma'),
                   'kappa':score(rows,'pred_kappa','kappa')}
             for name,rows in [('all',test),('unseen',[s for s in test if s['L'] not in lengths]),
                               ('boundary',[s for s in test if s['L']<=800]),
                               ('ge800',[s for s in test if s['L']>=800]),
                               ('ge1024',[s for s in test if s['L']>=1024])]})
# A fixed predictor must belong to every [0.9*actual,1.1*actual] interval.
# Empty intersection proves no length-only constant can meet this sample goal.
result['fixed_length_feasibility']={str(l):{
    target:dict(lower=max(.9*s[target] for s in test if s['L']==l),
                upper=min(1.1*s[target] for s in test if s['L']==l),
                feasible=max(.9*s[target] for s in test if s['L']==l)
                         <=min(1.1*s[target] for s in test if s['L']==l))
    for target in ('gamma','kappa')} for l in sorted({s['L'] for s in test})}
result['activation_gate'] = dict(
    approved=all(result['metrics']['all'][key]['maximum']<=10 for key in ('gamma','kappa')),
    criterion='Both gamma and kappa: every held-out request error <=10% for L>=512,H=0',
    formal_configs_modified=False)
(out/'analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps(dict(summary=summary,metrics=result['metrics']),indent=2))
