"""Identify measured component coefficients; never fill unidentified parameters."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import nnls

root=Path('outputs/kernel-components-20261103')
raw=json.loads((root/'raw.json').read_text())
rows=raw['rows']
train_lengths={512,600,800,1024,1200,1600,2000,2500,3000}
d,ff=3584,18944
def feature(scope,l,h):
    return {'qkv':6*l*d*d,'o_projection':2*l*d*d,
        'mlp':6*l*d*ff,'projection':8*l*d*d+6*l*d*ff,
        'kv_write':l,'attention':4*d*(l*h+l*(l+1)/2)}[scope]

result={'metadata':raw['metadata'],'models':{}}
for mode in ('graph','eager'):
    selected=[dict(L=r['L'],H=r['H'],scope=r['scope'],time=float(np.median(r[mode]))) for r in rows]
    for l in sorted({r['L'] for r in rows}):
        selected.append(dict(L=l,H=0,scope='projection',time=sum(r['time'] for r in selected
            if r['L']==l and r['H']==0 and r['scope'] in ('qkv','o_projection','mlp'))))
    models={}
    for scope in ('qkv','o_projection','mlp','projection','kv_write','attention'):
        training=[r for r in selected if r['scope']==scope and r['L'] in train_lengths]
        test=[r for r in selected if r['scope']==scope and r['L'] not in train_lengths]
        # Scale the feature for a numerically well-conditioned design matrix.
        scale=max(feature(scope,r['L'],r['H']) for r in training)
        design=np.array([[1,feature(scope,r['L'],r['H'])/scale] for r in training])
        c=nnls(design,np.array([r['time'] for r in training]))[0]
        def predict(l,h): return float(c[0]+c[1]*feature(scope,l,h)/scale)
        def metrics(data):
            errors=np.array([abs(predict(r['L'],r['H'])/r['time']-1)*100 for r in data])
            return dict(n=len(data),mape=float(errors.mean()),maximum=float(errors.max()),
                        within10=int(sum(errors<=10)))
        models[scope]=dict(intercept_seconds=float(c[0]),seconds_per_unit=float(c[1]/scale),
            unit='token' if scope=='kv_write' else 'paper_FLOP',
            training=metrics(training),unseen_lengths=metrics(test),
            test_points=[dict(**r,predicted=predict(r['L'],r['H'])) for r in test])
    result['models'][mode]=models

# Separate test of physical-scope coefficients against real serving intervals.
serving=json.loads(Path('outputs/boundary-calibration-20261103/analysis.json').read_text())
models=result['models']['graph']
def component(scope,l,h):
    m=models[scope]
    return m['intercept_seconds']+m['seconds_per_unit']*feature(scope,l,h)
def baseline(target,l):
    if target=='gamma': return sum(component(s,l,0) for s in ('projection','attention','kv_write'))
    return component('qkv',l,0)+component('kv_write',l,0)
verification={}
for target in ('gamma','kappa'):
    residuals=[s[target]-baseline(target,s['L']) for s in serving['training']]
    overhead=max(0,float(np.median(residuals)))
    points=[dict(L=s['L'],id=s['id'],actual=s[target],predicted=baseline(target,s['L'])+overhead)
            for s in serving['validation']]
    def metrics(data):
        e=np.array([abs(s['predicted']/s['actual']-1)*100 for s in data])
        return dict(n=len(data),mape=float(e.mean()),maximum=float(e.max()),within10=int(sum(e<=10)))
    verification[target]=dict(serving_residual_intercept_seconds=overhead,
        all=metrics(points),ge800=metrics([s for s in points if s['L']>=800]),points=points)
result['serving_verification']=verification
result['limitations']=[
    'graph and eager are separate execution modes; graph scopes are not serving critical paths',
    'paper QKV work uses full d_model; actual GQA output width is 4608, not 3*d_model',
    'attention is measured by actual FlashAttention2 paged kernels at H=0,256,768',
    'gamma1 (history receive/read path) is not identified by attention timing',
    'kv_write is serialized before attention in the installed backend; additive component model tested',
    'nonnegative residual intercepts are effective overhead, not pure fixed layer noise',
    'no formal configuration is changed by this script']
(root/'fit.json').write_text(json.dumps(result,indent=2))
print(json.dumps(dict(models={mode:{scope:{k:v for k,v in m.items() if k!='test_points'}
    for scope,m in models.items()} for mode,models in result['models'].items()},
    serving_verification={k:{x:y for x,y in v.items() if x!='points'}
    for k,v in verification.items()}),indent=2))
