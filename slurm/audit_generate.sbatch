#!/bin/bash
#SBATCH --job-name=sa-audit-gen
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi -L   # under MIG the query above reports the parent GPU; this line shows the slice
# the resources actually granted (command-line options override the #SBATCH lines above); goes into the manifest
export SA_TRES="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | tr ' ' '\n' | grep -E '^(TresPerNode|ReqTRES)=' | tr '\n' ' ')"
python scripts/audit_generate.py --out-dir "${AUDIT_DIR:-$RUNS/audit}" ${AUDIT_ARGS:-}
