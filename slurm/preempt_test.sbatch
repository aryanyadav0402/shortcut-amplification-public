#!/bin/bash
#SBATCH --job-name=sa-preempt
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@180
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source slurm/env.sh
echo "=== start $(date -Is) restart=${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
OUT="${PREEMPT_OUT:-$RUNS/preempt_test}"
source "$SA_ROOT/slurm/forward_signals.sh"
# signal the batch shell only (scancel --batch --signal=USR1); it relays to the trainer, not to scorer workers
forward_signals python -m shortcut_amp.train --arm leaky --smoke --max-steps "${PREEMPT_STEPS:-40}" --save-steps 10 \
  --vllm-mode colocate --out "$OUT"
rc=$?
if [ "$rc" -eq 85 ]; then
  if ! scontrol requeue "$SLURM_JOB_ID"; then
    echo "REQUEUE_FAILED"
    # opt-in only: resubmitting unconditionally would duplicate a job Slurm is already requeueing
    if [ "${PREEMPT_FALLBACK_SBATCH:-0}" = 1 ]; then
      sbatch -p "$SLURM_JOB_PARTITION" --export=ALL "$SA_ROOT/slurm/preempt_test.sbatch"
    fi
  fi
fi
exit "$rc"
