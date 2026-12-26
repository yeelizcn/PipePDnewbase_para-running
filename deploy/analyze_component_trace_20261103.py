"""Compare NVTX-scoped GPU activity sums to graph/eager event observations."""
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median

root=Path('outputs/kernel-components-20261103')
c=sqlite3.connect(root/'nsys-components.sqlite')
names=dict(c.execute('select id,value from StringIds'))
kernels=c.execute('select start,end,demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ from CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
raw=json.loads((root/'profiled.json').read_text())
rows=[]
for start,end,label in c.execute('select start,end,text from NVTX_EVENTS where eventType=59 and text is not null'):
    if not label or len(label.split('/'))!=4: continue
    l,h,scope,mode=label.split('/')
    matches=[k for k in kernels if start<=k[0] and k[1]<=end]
    if not matches: continue
    source=next(r for r in raw['rows'] if r['L']==int(l) and r['H']==int(h) and r['scope']==scope)
    repeats=len(source[mode])
    activity=defaultdict(lambda:dict(count=0,seconds=0.,grid_shapes=set()))
    for a,b,n,*shape in matches:
        v=activity[names[n]];v['count']+=1;v['seconds']+=(b-a)/1e9
        v['grid_shapes'].add(tuple(shape))
    for v in activity.values():v['grid_shapes']=sorted(v['grid_shapes'])
    rows.append(dict(L=int(l),H=int(h),scope=scope,mode=mode,repeats=repeats,
        kernel_count=len(matches),kernel_seconds_per_replay=sum(k[1]-k[0] for k in matches)/1e9/repeats,
        event_median_seconds=median(source[mode]),kernels=dict(activity)))
assert len(rows)==len(raw['rows'])*2
(root/'activity.json').write_text(json.dumps(rows,indent=2))
print(json.dumps([{k:v for k,v in r.items() if k!='kernels'} for r in rows],indent=2))
