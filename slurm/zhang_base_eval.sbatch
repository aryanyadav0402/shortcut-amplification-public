#!/bin/bash
#SBATCH --job-name=sa-zhang-eval
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$SA_ROOT/third_party/rlvr-leaky-suite"
python src/eval/oracle_eval.py --split-file frozen_splits/split.json --tag base_k8_repro \
  --out "$RUNS/oracle_eval_base_k8_repro.json"
python -m shortcut_amp.parity "$RUNS/oracle_eval_base_k8_repro.json" runs/oracle_eval_base_k8_a.json
