"""在调度平台的任务内部运行，确认它实际提供的 CUDA 设备视图。"""

import os
import socket
import subprocess
import sys

print("host:", socket.gethostname(), flush=True)
print("python:", sys.executable, flush=True)
for name in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "NVIDIA_VISIBLE_DEVICES",
             "SLURM_JOB_ID", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS"):
    print(f"{name}={os.environ.get(name, '<unset>')}", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used",
                "--format=csv"], check=True)
import torch

print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("visible GPU count:", torch.cuda.device_count())
for index in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(index)
    print("CUDA logical index:", index, "name:", props.name,
          "uuid:", getattr(props, "uuid", "unavailable"),
          "total GiB:", round(props.total_memory / 1024**3, 2))
