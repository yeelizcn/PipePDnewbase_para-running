"""Audit real repre history experiments and score separately held-out repeats."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.optimize import nnls

out = Path('outputs/history-grid-20261103')
out.mkdir(parents=True, exist_ok=True)
groups = defaultdict(list)
for path in Path('logs').glob('calibration-long-20261103*.jsonl'):
    for line in path.open():
        row = json.loads(line)
        name = row.get('request_id', '')
        if name.startswith('hgrid-') and name.endswith('-repre'):
            groups[name].append(row)
samples = []
for name, rows in sorted(groups.items()):
    layers = [r for r in rows if r.get('record_type') == 'compute_interval' and r.get('scope') == 'layer']
    receives = [r for r in rows if r.get('operation') == 'receive' and r.get('direction') == 'd_to_p']
    sends = [r for r in rows if r.get('operation') == 'send' and r.get('direction') == 'p_to_d']
    assert len(layers) == 28 and {r['layer'] for r in layers} == set(range(28)), name
    assert len(receives) == len(sends) == 28, name
    first = layers[0]
    l, h = first['actual_L'], first['actual_H']
    assert all(r['actual_L'] == l and r['actual_H'] == h for r in layers)
    assert all(r['loaded_tokens'] == h for r in receives)
    assert all(r['transferred_tokens'] == l for r in sends)
    s = dict(id=name, repeat=int(name.split('-')[1]), L=l, H=h,
             gpu_uuid=first['gpu_uuid'], layers=len(layers), received_groups=len(receives), sent_groups=len(sends))
    for key, field in [('gamma', 'layer_model_seconds'), ('kappa', 'kv_ready_excluding_external_wait_seconds'),
                       ('wait', 'external_kv_wait_seconds'), ('qkv', 'qkv_seconds'),
                       ('mlp', 'mlp_seconds'), ('attention_kv', 'attention_kv_seconds')]:
        s[key] = float(np.mean([r[field] for r in layers]))
    for key in ('h2d_scatter_stream_seconds', 'http_get_seconds', 'receive_worker_seconds'):
        s[key] = float(np.mean([r[key] for r in receives]))
    samples.append(s)
assert len(samples) == 18

def score(points):
    e = np.array([abs(p['predicted']/p['actual']-1)*100 for p in points])
    return dict(n=len(points), mape=float(e.mean()), maximum=float(e.max()), within10=int(sum(e <= 10)))

# Pure physical component models remain frozen from the earlier independent experiment.
models = json.loads(Path('outputs/kernel-components-20261103/fit.json').read_text())
serving = json.loads(Path('outputs/boundary-calibration-20261103/analysis.json').read_text())
d, ff = 3584, 18944
def work(scope, l, h):
    return dict(projection=8*l*d*d+6*l*d*ff, qkv=6*l*d*d, kv_write=l,
                attention=4*d*(l*h+l*(l+1)/2))[scope]

evaluations = {}
for mode in ('graph', 'eager'):
    def component(scope, l, h):
        m = models['models'][mode][scope]
        return m['intercept_seconds'] + m['seconds_per_unit'] * work(scope, l, h)
    for target, scopes in [('gamma', ('projection', 'attention', 'kv_write')), ('kappa', ('qkv', 'kv_write'))]:
        def base(l, h):
            return sum(component(scope, l, h) for scope in scopes)
        overhead = max(0, float(np.median([s[target]-base(s['L'], 0) for s in serving['training']])))
        points = [dict(id=s['id'], L=s['L'], H=s['H'], actual=s[target],
                       predicted=overhead+base(s['L'], s['H'])) for s in samples]
        evaluations[mode+'_'+target] = dict(overhead_seconds=overhead, metrics=score(points), points=points)

# This identifies only an effective composite receive-stream slope, NOT physical gamma1.
train = [s for s in samples if s['repeat'] == 0]
test = [s for s in samples if s['repeat'] == 1]
design = np.array([[1, s['H']/224] for s in train])
c = nnls(design, np.array([s['h2d_scatter_stream_seconds'] for s in train]))[0]
points = [dict(id=s['id'], actual=s['h2d_scatter_stream_seconds'], predicted=float(c[0]+c[1]*s['H']/224)) for s in test]
composite = dict(intercept_seconds=float(c[0]), seconds_per_history_token=float(c[1]/224),
                 heldout=score(points), points=points,
                 interpretation='Composite H2D+scatter+stream gaps; cannot be deployed as pure gamma1')
result = dict(samples=samples, frozen_component_verification=evaluations, composite_receive_fit=composite,
              limitations=['Only H<=224 because running D history budget is 256.',
                           '28 layers of one request are correlated; requests are the validation units.',
                           'Transfer records prove group execution, not independent network correctness or token accuracy.',
                           'No formal configuration was modified.'])
(out/'analysis.json').write_text(json.dumps(result, indent=2))
print(json.dumps(dict(samples=samples, verification={k:v['metrics'] for k,v in evaluations.items()},
                      receive_fit={k:v for k,v in composite.items() if k!='points'}), indent=2))
