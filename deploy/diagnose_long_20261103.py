"""Isolated-worker long-sequence diagnostic; does not change deployed services."""
import json
import subprocess
from pathlib import Path
import yaml

root = Path.cwd()
out = root / 'outputs' / 'long-diagnostic-20261103'
out.mkdir(parents=True, exist_ok=True)
cfg = yaml.safe_load(Path('/tmp/pd-long-20261103.yaml').read_text())
cfg['p_endpoints'] = [cfg['p_endpoints'][1]]
config = out / 'gpu1.yaml'
config.write_text(yaml.safe_dump(cfg))
for repeat in range(4):
    data = out / f'inputs-{repeat}.jsonl'
    rows = []
    for length in (800, 1200, 2000, 3000):
        name = f'isolated-long-{repeat}-{length}-20261103'
        rows.append(dict(request_id=name, kind='prefill', prompt='',
                         token_ids=[0]*length, new_tokens=length,
                         session_id=name, turn_index=0, arrival_time=0))
    data.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with (out / f'run-{repeat}.log').open('w') as log:
        subprocess.run(['python', 'main.py', str(data), '--backend', 'vllm',
                        '--pd-config', str(config), '--metrics-output',
                        str(out / f'metrics-{repeat}.csv')], stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    print(f'completed repeat {repeat}', flush=True)
