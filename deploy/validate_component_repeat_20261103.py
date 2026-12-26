"""Validate frozen coefficients on a separate run, including seven new lengths."""
import json
from pathlib import Path
import numpy as np

root=Path('outputs/kernel-components-20261103')
raw=json.loads((root/'repeated-independent.json').read_text())
fit=json.loads((root/'fit.json').read_text())
d,ff=3584,18944
old_lengths={512,600,800,1024,1200,1600,2000,2500,3000,544,704,896,1400,2200,2800}
def feature(scope,l,h):
    return dict(qkv=6*l*d*d,o_projection=2*l*d*d,mlp=6*l*d*ff,
                projection=8*l*d*d+6*l*d*ff,kv_write=l,
                attention=4*d*(l*h+l*(l+1)/2))[scope]
def metrics(points):
    e=np.array([abs(p['predicted']/p['actual']-1)*100 for p in points])
    return dict(n=len(points),mape=float(e.mean()),maximum=float(e.max()),within10=int(sum(e<=10)))
results={}
for mode in ('graph','eager'):
    rows=[dict(L=r['L'],H=r['H'],scope=r['scope'],actual=float(np.median(r[mode]))) for r in raw['rows']]
    for l in sorted({r['L'] for r in rows}):
        rows.append(dict(L=l,H=0,scope='projection',actual=sum(r['actual'] for r in rows
                    if r['L']==l and r['scope'] in ('qkv','o_projection','mlp'))))
    for scope,m in fit['models'][mode].items():
        points=[dict(**r,predicted=m['intercept_seconds']+m['seconds_per_unit']*feature(scope,r['L'],r['H']))
                for r in rows if r['scope']==scope]
        results[mode+'_'+scope]=dict(all=metrics(points),
            new_lengths=metrics([r for r in points if r['L'] not in old_lengths]),points=points)
result=dict(metadata=raw['metadata'],frozen_source='fit.json; no coefficients refitted',results=results)
(root/'repeat-validation.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:{x:y for x,y in v.items() if x!='points'} for k,v in results.items()},indent=2))
