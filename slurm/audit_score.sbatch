#!/bin/bash
#SBATCH --job-name=sa-audit-score
# damnii11 has no /home mount (9 Oct 2026): jobs there die at launch with ExitCode 0:53 and no log file.
# landonia11 is the only A6000 node and has 12 CPU cores for 8 GPUs: keep CPU-only work off it.
#SBATCH --exclude=damnii11,landonia11
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source slurm/env.sh
N_SHARDS=${N_SHARDS:-16}
FORMATS=(V0 V1 V3)
FMT=${FORMATS[$((SLURM_ARRAY_TASK_ID / N_SHARDS))]}
SHARD=$((SLURM_ARRAY_TASK_ID % N_SHARDS))
# half as many workers as cores, so that the child processes evalplus starts for each check do not compete for them and
# turn correct programs into timeouts (#75); WORKERS overrides
HALF=$((SLURM_CPUS_PER_TASK / 2)); [ "$HALF" -ge 1 ] || HALF=1
python scripts/audit_score.py --fmt "$FMT" --shard "$SHARD" --n-shards "$N_SHARDS" \
  --audit-dir "${AUDIT_DIR:-$RUNS/audit}" --workers "${WORKERS:-$HALF}"
