"""Evaluate frozen predictors on independent request lengths; run on P node."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import main
from src.pd_serving.scheduler import Request, RequestKind

out = Path('outputs/long-validation-512-20261103')
old = json.loads(Path('outputs/long-diagnostic-20261103/analysis.json').read_text())
model = main.build_engine(Path('.')).cost_model
groups = defaultdict(list)
for path in Path('logs').glob('calibration-long-20261103*.jsonl'):
    for line in path.open():
        row = json.loads(line)
        if (row.get('request_id', '').startswith('long512-')
                and row.get('record_type') == 'compute_interval'
                and row.get('scope') == 'layer'):
            groups[(row['experiment_id'], row['vllm_request_id'])].append(row)
samples = []
for rows in groups.values():
    assert len(rows) == 28 and len({r['layer'] for r in rows}) == 28
    r = rows[0]
    length = r['actual_L']
    x = length / 1000
    samples.append(dict(request_id=r['request_id'], L=length, H=r['actual_H'],
        warmup=r['warmup'], gpu_uuid=r['gpu_uuid'],
        actual=float(np.mean([v['layer_model_seconds'] for v in rows])),
        kappa=float(np.mean([v['kv_ready_excluding_external_wait_seconds'] for v in rows])),
        existing=model.estimate_layer(Request('eval', RequestKind.PREFILL, length, 0)),
        polynomial=sum(c*x**i for i,c in enumerate(old['coefficients']))))
samples.sort(key=lambda s:(s['L'],s['request_id']))
assert len(samples) == 15 and not any(s['warmup'] for s in samples)
# Kappa regression is trained ONLY on earlier, non-warmup measurements.
train = [s for s in old['samples'] if not s['warmup']]
kc = np.linalg.lstsq(np.array([[1,s['L']/1000] for s in train]),
                     np.array([s['kappa'] for s in train]), rcond=None)[0]
for s in samples:
    s['kappa_predicted'] = float(kc[0]+kc[1]*s['L']/1000)

def metrics(rows, prediction, target='actual'):
    errors = np.array([abs(s[prediction]/s[target]-1)*100 for s in rows])
    return dict(n=len(rows), mape=float(errors.mean()), p95=float(np.percentile(errors,95)),
                maximum=float(errors.max()), within10=int(sum(errors<=10)))

summary=[]
for length in sorted({s['L'] for s in samples}):
    rows = [s for s in samples if s['L']==length]
    actual = float(np.mean([s['actual'] for s in rows]))
    summary.append(dict(L=length, actual_ms=actual*1000,
        cv_pct=float(np.std([s['actual'] for s in rows])/actual*100),
        existing_ms=rows[0]['existing']*1000,
        existing_mean_error_pct=(rows[0]['existing']/actual-1)*100,
        polynomial_ms=rows[0]['polynomial']*1000,
        polynomial_mean_error_pct=(rows[0]['polynomial']/actual-1)*100,
        kappa_ms=float(np.mean([s['kappa'] for s in rows]))*1000))
result=dict(samples=samples, summary=summary, polynomial_coefficients=old['coefficients'],
    kappa_linear_coefficients=kc.tolist(),
    metrics={name:metrics(samples,name) for name in ('existing','polynomial')},
    metrics_ge800={name:metrics([s for s in samples if s['L']>=800],name)
                   for name in ('existing','polynomial')},
    kappa_metrics=metrics(samples,'kappa_predicted','kappa'))
(out/'analysis.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
