"""Seed real D history, then run real D->P->D re-prefill on P GPU1."""
import json
import subprocess
from pathlib import Path

out=Path('outputs/history-grid-20261103');out.mkdir(parents=True,exist_ok=True)
config='outputs/long-diagnostic-20261103/gpu1.yaml'
def run(name,kind,length,history,session,turn):
    row=dict(request_id=name,kind=kind,prompt='',token_ids=[0]*(length+history),
        new_tokens=length,history_tokens=history,session_id=session,turn_index=turn)
    path=out/f'{name}.jsonl';path.write_text(json.dumps(row)+'\n')
    with (out/f'{name}.log').open('w') as log:
        subprocess.run(['python','main.py',str(path),'--backend','vllm',
            '--pd-config',config,'--metrics-output',str(out/f'{name}.csv')],
            stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    for repeat in range(2):
        for length in (512,1024,2000):
            for history in (64,128,224):
                session=f'hgrid-{repeat}-{length}-{history}-20261103'
                run(session+'-seed','prefill',history,0,session,0)
                run(session+'-repre','reprefill',length,history,session,1)
                print(f'completed {session}',flush=True)
