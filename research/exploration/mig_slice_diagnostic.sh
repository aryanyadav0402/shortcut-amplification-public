#!/bin/bash
# One-off diagnostic: what does Slurm expose for an H200 MIG slice, and does vLLM's device lookup cope?
source slurm/env.sh
echo "SLURM_CVD=[$CUDA_VISIBLE_DEVICES]"
echo "--- nvidia-smi -L"; nvidia-smi -L
echo "--- nvidia-smi query"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
probe() {
  echo "--- probe: $1"
  python - <<'EOF'
import os
print("  CVD seen by python:", repr(os.environ.get("CUDA_VISIBLE_DEVICES")))
try:
    import torch
    n = torch.cuda.device_count()
    print("  torch device_count:", n)
    if n:
        free, total = torch.cuda.mem_get_info(0)
        props = torch.cuda.get_device_properties(0)
        print("  torch name:", torch.cuda.get_device_name(0), "| total GiB:", round(total / 2**30, 1),
              "| free GiB:", round(free / 2**30, 1), "| uuid:", getattr(props, "uuid", "n/a"))
except Exception as e:
    print("  torch FAILED:", type(e).__name__, str(e)[:200])
try:
    from vllm.platforms import current_platform as p
    print("  vllm platform:", type(p).__name__)
    print("  vllm get_device_name:", p.get_device_name(0))
    print("  vllm get_device_total_memory GiB:", round(p.get_device_total_memory(0) / 2**30, 1))
except Exception as e:
    print("  vllm FAILED:", type(e).__name__, str(e)[:200])
EOF
}
probe "CUDA_VISIBLE_DEVICES as set by Slurm"
unset CUDA_VISIBLE_DEVICES; probe "CUDA_VISIBLE_DEVICES unset"
export CUDA_VISIBLE_DEVICES=0; probe "CUDA_VISIBLE_DEVICES=0"
echo "DIAG_DONE"
