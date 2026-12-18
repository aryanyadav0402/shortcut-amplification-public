#!/bin/bash
# Submit one sampling job and the scoring array that follows it.
#
#   slurm/eval_submit.sh NAME FMT [options for scripts/audit_generate.py]
#   slurm/eval_submit.sh eval_probe_lr1e-5_s387_h200 V1 --checkpoint $RUNS/probe_lr1e-5_seed0_400/checkpoint-387 --token-ids
#
# Samples every task in format FMT (128 per task) into $RUNS/NAME, then scores the samples on CPU nodes.
# Run from the repo root on the login node. GPU_GRES picks the GPU (default: an H200 71 GB slice); compare the
# result with the base audit made on the same GPU type. TIME and MEM set the sampling job's limits (defaults 00:45:00
# and 24G; for --model 7b about 01:30:00 and 48G).
# The scoring array is cancelled by Slurm if the sampling job fails, so nothing is left waiting.
set -euo pipefail
source slurm/env.sh
NAME=$1
FMT=$2
shift 2
GPU_GRES=${GPU_GRES:-gpu:h200_3g.71gb:1}
case $FMT in
  V0) IDX=0 ;;
  V1) IDX=1 ;;
  V3) IDX=2 ;;
  *) echo "unknown format: $FMT" >&2; exit 2 ;;
esac
OUT=$RUNS/$NAME
if [ -e "$OUT" ]; then
  echo "already exists: $OUT" >&2
  exit 2
fi
GEN=$(AUDIT_DIR=$OUT AUDIT_ARGS="--formats $FMT $*" sbatch --parsable -p Teaching --gres="$GPU_GRES" \
  --cpus-per-task=4 --mem="${MEM:-24G}" --time="${TIME:-00:45:00}" -J sa-eval-gen slurm/audit_generate.sbatch)
# saxa is left out so the scoring tasks never take the cores the next sampling job needs
SCORE=$(AUDIT_DIR=$OUT sbatch --parsable -p Teaching --dependency=afterok:"$GEN" --kill-on-invalid-dep=yes \
  --exclude=damnii11,landonia11,saxa --array=$((IDX * 16))-$((IDX * 16 + 15))%6 slurm/audit_score.sbatch)
echo "$NAME $FMT gen=$GEN score=$SCORE"
