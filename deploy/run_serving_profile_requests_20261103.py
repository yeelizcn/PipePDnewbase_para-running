"""Collect real serving requests during the bounded Nsight window."""
import json
from pathlib import Path
import random
import subprocess
import time
import urllib.request

out=Path('outputs/serving-profile-20261103')
for _ in range(90):
    try:
        with urllib.request.urlopen('http://127.0.0.1:60002/health',timeout=2) as response:
            if response.status==200: break
    except Exception:
        pass
    time.sleep(1)
else:
    raise RuntimeError('P GPU1 did not become healthy')
lengths=[512]*5+random.Random(20261103).sample([512,600,800,1024,2000]*2,10)
for i,l in enumerate(lengths):
    name=f'serving-profile-{i}-{l}-20261103'
    path=out/f'{name}.jsonl'
    path.write_text(json.dumps(dict(request_id=name,kind='prefill',prompt='',token_ids=[0]*l,
                                    new_tokens=l,history_tokens=0,session_id=name,turn_index=0))+'\n')
    with (out/f'{name}.log').open('w') as log:
        subprocess.run(['python','main.py',str(path),'--backend','vllm','--pd-config',
                        'outputs/long-diagnostic-20261103/gpu1.yaml','--metrics-output',str(out/f'{name}.csv')],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    print('completed',name,flush=True)
