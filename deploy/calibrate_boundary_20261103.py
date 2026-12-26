"""Shape warmup, training and separately identified validation; no service restart."""
import json
import random
import subprocess
from pathlib import Path

out = Path('outputs/boundary-calibration-20261103')
out.mkdir(parents=True, exist_ok=True)
config = 'outputs/long-diagnostic-20261103/gpu1.yaml'

def run(phase, lengths):
    rows = []
    for i, length in enumerate(lengths):
        name = f'boundary-{phase}-{i}-{length}-20261103'
        rows.append(dict(request_id=name, kind='prefill', prompt='', token_ids=[0]*length,
                         new_tokens=length, session_id=name, turn_index=0, arrival_time=0))
    data = out / f'{phase}.jsonl'
    data.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with (out / f'{phase}.log').open('w') as log:
        subprocess.run(['python', 'main.py', str(data), '--backend', 'vllm',
                        '--pd-config', config, '--metrics-output', str(out/f'{phase}.csv')],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'completed {phase}: {len(rows)} requests', flush=True)

if __name__ == '__main__':
    train_lengths = (512,600,704,800,1024,1200,1600,2000,2500,3000)
    for length in train_lengths:
        run(f'warm{length}', [length]*3)
        run(f'train{length}', [length]*4)
    # Warm unseen shapes separately; these samples are never fitted or scored.
    unseen = (544,576,640,672,752,896,1400,2200,2800)
    for length in unseen:
        run(f'warm{length}', [length]*3)
    validation = list(train_lengths + unseen)*3
    random.Random(20261103).shuffle(validation)
    run('validation', validation)
