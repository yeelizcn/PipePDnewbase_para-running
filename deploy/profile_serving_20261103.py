"""Controlled restart of our exact P GPU1 service under a bounded Nsight capture."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

root=Path.home()/'qwen-pd-serving'
os.chdir(root)
out=root/'outputs/serving-profile-20261103'
out.mkdir(parents=True,exist_ok=True)
# Refuse to signal a recycled PID or a process owned by someone else.
api_pid=4057917
proc=Path('/proc')/str(api_pid)
args=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
assert proc.stat().st_uid==os.getuid()
assert 'pd_serving.runtime.vllm_api' in args and '--port 60002 ' in args
assert (Path('/proc/4058756')/'status').read_text().split('PPid:')[1].split()[0]==str(api_pid)
os.kill(api_pid,signal.SIGINT)
for _ in range(60):
    if not proc.exists(): break
    time.sleep(1)
else:
    raise RuntimeError('Original API did not exit; no replacement started')
# API shutdown must release the EngineCore before any model allocation.
for _ in range(30):
    if not Path('/proc/4058756').exists(): break
    time.sleep(1)
else:
    raise RuntimeError('Original EngineCore still exists; no replacement started')
env=os.environ.copy()
env['PYTHONPATH']=str(root/'src')
env['PD_MEASUREMENT_NVTX']='1'
for name in ('http_proxy','https_proxy','all_proxy','HTTP_PROXY','HTTPS_PROXY','ALL_PROXY'):
    env.pop(name,None)
cmd=['/usr/local/cuda-12.4/bin/nsys','profile','--trace=cuda,nvtx',
     '--sample=none','--cpuctxsw=none','--cuda-graph-trace=node',
     '--duration=240','--kill=none','--force-overwrite=true',
     '-o',str(out/'serving'),str(Path.home()/'miniconda3/envs/pd-serving/bin/python'),
     '-m','pd_serving.runtime.serve','--config','/tmp/pd-long-20261103.yaml',
     '--model-config','configs/model.yaml','--role','p','--index','1','--gpu-binding','physical']
with (out/'service.log').open('w') as log:
    p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
(out/'launch.json').write_text(json.dumps(dict(nsys_pid=p.pid,command=cmd,started_unix=time.time()),indent=2))
print('Launched bounded profile; service continues after capture, PID',p.pid,flush=True)
