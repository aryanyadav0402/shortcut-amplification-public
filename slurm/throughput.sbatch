#!/bin/bash
#SBATCH --job-name=sa-throughput
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python scripts/throughput.py --out "$RUNS/throughput.json" --score-workers "$SLURM_CPUS_PER_TASK"
