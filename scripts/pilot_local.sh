#!/bin/bash
# One pilot training run on one GPU of a machine without Slurm (replaces the plan's slurm/pilot_train.sbatch).
#
#   CELL=PC GPU=2 [SEED=0] [LR=1e-6] [STEPS=400] [MASTER_WEIGHTS=fp32] [VLLM_GPU_MEM=0.2] [OUT=...] scripts/pilot_local.sh
#
# CELL is V1, V3 or PC; GPU is the index nvidia-smi shows (0-3 on the 4xH100 machine). SEED defaults to 0, LR to 1e-6,
# MASTER_WEIGHTS to fp32 and STEPS to 400: the pilot's setting since Aryan's ruling of 2 Dec 2026 (notes/decisions.md).
# The default output directory is $RUNS/pilot_<CELL>_lr<LR>_seed<SEED>[_fp32]. Output is appended to
# $LOG_DIR/sa-pilot-<CELL>-seed<SEED>[_fp32].log (LOG_DIR defaults to logs/ in the repo).
#
# MASTER_WEIGHTS is fp32 (float32 parameters and updates; the trainer's --master-weights) or bf16 (Zhang's setting). An
# fp32 run gets `_fp32` added to its default output directory and log, so that it never mixes with a bf16 run of the same
# cell and seed. The trainer refuses to resume a run directory with a different MASTER_WEIGHTS, CELL or SEED
# (run_settings.json in OUT).
#
# VLLM_GPU_MEM is the share of GPU memory the colocated vLLM engine may take (the trainer's --vllm-gpu-mem), a number above
# 0 and below 1, default 0.2: the fp32 runs of #45 peaked at 31 GB on an A6000 with it, against 40 GB at 0.3. The trainer's
# own defaults (bf16, 0.3) are unchanged, so older commands keep their meaning.
#
# Run it again with the same arguments to resume: the trainer picks up the newest complete checkpoint in OUT
# (src/shortcut_amp/checkpoints.py), and a checkpoint is written every 50 steps. To stop a run cleanly, send TERM to
# this script (kill <pid>): it is relayed to the trainer, which saves a checkpoint and exits 85. That code means
# "saved, run me again", and this script passes it on. Ctrl-C kills the trainer where it stands; the last checkpoint
# is then up to 50 steps old.
#
# One run per GPU: a lock directory per GPU in $PILOT_LOCK_DIR (default $SA_SCRATCH/pilot-locks) holds the PID of the
# run that owns it. A lock whose PID is gone (a killed run) is taken over. Exit codes: 0 finished, 2 bad arguments,
# 3 refused (GPU in use, GPU not found, run already finished), 85 saved and stopped, anything else the trainer's own.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
die() { echo "pilot_local: $1" >&2; exit "${2:-2}"; }

CELL=${CELL:?set CELL to V1, V3 or PC}
GPU=${GPU:?set GPU to the index of the GPU to use (0-3 on the 4xH100 machine)}
SEED=${SEED:-0}
LR=${LR:-1e-6}
STEPS=${STEPS:-400}
MASTER_WEIGHTS=${MASTER_WEIGHTS:-fp32}
VLLM_GPU_MEM=${VLLM_GPU_MEM:-0.2}
case "$CELL" in V1|V3|PC) ;; *) die "CELL must be V1, V3 or PC, not '$CELL'" ;; esac
case "$GPU" in ''|*[!0-9]*) die "GPU must be a GPU index such as 0, not '$GPU'" ;; esac
case "$SEED" in ''|*[!0-9]*) die "SEED must be a non-negative integer, not '$SEED'" ;; esac
case "$MASTER_WEIGHTS" in bf16|fp32) ;; *) die "MASTER_WEIGHTS must be bf16 or fp32, not '$MASTER_WEIGHTS'" ;; esac
case "$STEPS" in ''|*[!0-9]*) die "STEPS must be a positive integer, not '$STEPS'" ;; esac
awk -v v="$VLLM_GPU_MEM" 'BEGIN { exit !(v ~ /^[0-9]*[.]?[0-9]+$/ && v + 0 > 0 && v + 0 < 1) }' \
  || die "VLLM_GPU_MEM must be a number above 0 and below 1, not '$VLLM_GPU_MEM'"

set +u          # a virtualenv's activate script reads variables that may be unset
source "$ROOT/slurm/env.sh"
set -u
# a bf16 run keeps the names bf16 runs always had; an fp32 run gets `_fp32`, so that the two cannot mix
SUFFIX=""; [ "$MASTER_WEIGHTS" = fp32 ] && SUFFIX=_fp32
OUT=${OUT:-$RUNS/pilot_${CELL}_lr${LR}_seed${SEED}${SUFFIX}}
LOG_DIR=${LOG_DIR:-$SA_ROOT/logs}
LOG=$LOG_DIR/sa-pilot-${CELL}-seed${SEED}${SUFFIX}.log
LOCK_DIR=${PILOT_LOCK_DIR:-$SA_SCRATCH/pilot-locks}

[ ! -e "$OUT/final" ] || die "$OUT/final exists: this run has finished. Use another SEED or OUT; results are not overwritten" 3
nvidia-smi -i "$GPU" --query-gpu=name >/dev/null 2>&1 || die "nvidia-smi does not find GPU $GPU" 3

# one run per GPU: mkdir is atomic; a lock whose owner has died is replaced
mkdir -p "$LOCK_DIR" "$LOG_DIR" || die "cannot create $LOCK_DIR or $LOG_DIR" 3
LOCK=$LOCK_DIR/gpu$GPU.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  owner=$(cat "$LOCK/pid" 2>/dev/null || true)
  if [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null; then
    die "GPU $GPU is in use by a pilot run (pid $owner, $(cat "$LOCK/run" 2>/dev/null)); lock $LOCK" 3
  fi
  rm -rf "$LOCK"
  mkdir "$LOCK" 2>/dev/null || die "GPU $GPU was locked by another run just now; lock $LOCK" 3
fi
echo $$ > "$LOCK/pid"
echo "cell=$CELL seed=$SEED master_weights=$MASTER_WEIGHTS out=$OUT" > "$LOCK/run"
trap 'rm -rf "$LOCK"' EXIT

echo "pilot_local: cell=$CELL gpu=$GPU seed=$SEED lr=$LR steps=$STEPS master_weights=$MASTER_WEIGHTS; logging to $LOG" >&2
exec >>"$LOG" 2>&1

# nvidia-smi numbers GPUs by PCI bus; make CUDA do the same, so that GPU means the same device to both
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$GPU
# Colocated vLLM uses torch.distributed, whose default port is shared by every process on the machine: give each GPU
# its own, so that four runs can go side by side. (The lock above means one run per GPU, so one run per port.)
export MASTER_PORT=${MASTER_PORT:-$((29600 + GPU))}
echo "=== start $(date -u +%Y-%m-%dT%H:%M:%SZ) cell=$CELL gpu=$GPU seed=$SEED lr=$LR steps=$STEPS master_weights=$MASTER_WEIGHTS vllm_gpu_mem=$VLLM_GPU_MEM out=$OUT master_port=$MASTER_PORT"
nvidia-smi -i "$GPU" --query-gpu=name,memory.total,driver_version --format=csv,noheader
source "$SA_ROOT/slurm/forward_signals.sh"
# TERM or USR1 sent to this script is relayed to the trainer only (not to its scorer workers), which saves and exits 85
forward_signals python -m shortcut_amp.train --arm leaky --cell "$CELL" --master-weights "$MASTER_WEIGHTS" --seed "$SEED" --lr "$LR" \
  --max-steps "$STEPS" --save-steps 50 --keep-checkpoints --vllm-gpu-mem "$VLLM_GPU_MEM" \
  --split-file "$SA_ROOT/third_party/rlvr-leaky-suite/frozen_splits/split.json" --vllm-mode colocate --out "$OUT"
rc=$?
echo "TRAIN_RC=$rc end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [ "$rc" -eq 85 ]; then
  echo "SAVED_AT_SIGNAL: run the same command again to resume from the last checkpoint in $OUT"
fi
exit "$rc"
