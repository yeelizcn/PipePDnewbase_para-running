"""Validate existing long gamma curve on unseen lengths, without refitting."""
import json
import subprocess
from pathlib import Path
import numpy as np
import main

out = Path('outputs/long-validation-512-20261103')
out.mkdir(parents=True, exist_ok=True)
for repeat in range(3):
    rows=[]
    for length in (512, 600, 1024, 1600, 2500):
        name=f'long512-{repeat}-{length}-20261103'
        rows.append(dict(request_id=name, kind='prefill', prompt='', token_ids=[0]*length,
                         new_tokens=length, session_id=name, turn_index=0, arrival_time=0))
    data=out/f'inputs-{repeat}.jsonl'
    data.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with (out/f'run-{repeat}.log').open('w') as log:
        subprocess.run(['python','main.py',str(data),'--backend','vllm',
                        '--pd-config','outputs/long-diagnostic-20261103/gpu1.yaml',
                        '--metrics-output',str(out/f'metrics-{repeat}.csv')],
                       stdout=log,stderr=subprocess.STDOUT,check=True)
    print(f'completed {repeat}',flush=True)
