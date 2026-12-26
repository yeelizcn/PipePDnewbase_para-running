"""Fair three-way prefill comparison within the deployed 64 MiB group limit."""
import json
import subprocess
from pathlib import Path
import yaml

out = Path('outputs/group-mode-benchmark-20261103/fair-512-1024')
out.mkdir(parents=True, exist_ok=True)
base = yaml.safe_load(Path('/tmp/pd-long-20261103.yaml').read_text())
base['p_endpoints'] = [base['p_endpoints'][0]]
base['measurement'] = dict(base.get('measurement', {}), enabled=False)
base['trace_path'] = 'logs/kv-groups-benchmark-fair-20261103'
base['grouping'] = dict(base['grouping'], bandwidth_bytes_per_second=1_000_000_000,
                        launch_seconds=0.001, kv_ready_intercept_seconds=None,
                        kv_ready_seconds_per_token=None, kv_ready_calibration_points=[],
                        max_group_bytes=64 * 1024 * 1024)
modes = {
    'current': dict(strategy='prefill_pipeline', reprefill_strategy='reprefill_pipeline', p_to_d_ranges=None),
    'layer_by_layer': dict(strategy='placeholder', reprefill_strategy='placeholder', p_to_d_ranges=None),
    'whole_forward': dict(strategy='prefill_pipeline', reprefill_strategy='reprefill_pipeline', p_to_d_ranges=[[0, 28]]),
}
for mode, override in modes.items():
    cfg = dict(base, grouping=dict(base['grouping'], **override))
    config = out / f'{mode}.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    for repeat in range(3):
        rows = []
        for length in (512, 800, 1024):
            name = f'fair-{mode}-{repeat}-{length}-20261103'
            rows.append(dict(request_id=name, kind='prefill', prompt='', token_ids=[0] * length,
                             new_tokens=length, history_tokens=0, session_id=name, turn_index=0,
                             arrival_time=0))
        inputs = out / f'{mode}-inputs-{repeat}.jsonl'
        metrics = out / f'{mode}-metrics-{repeat}.csv'
        inputs.write_text(''.join(json.dumps(x) + '\n' for x in rows))
        with (out / f'{mode}-run-{repeat}.log').open('w') as log:
            subprocess.run(['python', 'main.py', str(inputs), '--backend', 'vllm',
                            '--pd-config', str(config), '--metrics-output', str(metrics),
                            '--plan-output', str(out / f'{mode}-plans-{repeat}.json')],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print(f'completed {mode} repeat {repeat}', flush=True)
