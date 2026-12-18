#!/bin/bash
# CONFIRM A6000 set (#248), CPU: the recheck rule (#74, #75) on the A6000 base sample, $RUNS/base_a6000_seed0_v1. Two modes, from the export MODE:
#   MODE=shard (an array 0-3): every held-out False cell of weak, eval and pc of shard $SLURM_ARRAY_TASK_ID run again, timeouts retried
#   MODE=apply (one job, after the four shards): one serial pass over the cells they left unresolved, then the corrected copy
#                $RUNS/base_a6000_seed0_v1_rechecked, which is the --base of every report of the A6000 set.
# Always run, whether or not more than 0.1% of the held-out rows are unsettled: with nothing to flip the corrected copy equals the sample, and no
# one has to open the scores to decide. New files only (scripts/recheck_false.py never overwrites).
set -eo pipefail
source slurm/env.sh
set -u
DIR=base_a6000_seed0_v1
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
case "${MODE:?set MODE=shard or apply}" in
  shard)
    python scripts/recheck_false.py --dir "$RUNS/$DIR" --fmt V1 --group heldout --shard "${SLURM_ARRAY_TASK_ID:?array}" --n-shards 4 --workers 4 ;;
  apply)
    n=$(ls "$RUNS/$DIR"/recheck_V1_heldout_0*.json | wc -l); [ "$n" = 4 ] || { echo "expected 4 shard files in $DIR, found $n" >&2; exit 2; }
    if out=$(python scripts/recheck_false.py --dir "$RUNS/$DIR" --fmt V1 --group heldout --only-unresolved 2>&1); then printf '%s\n' "$out" | tail -2
    else case "$out" in *"nothing to do"*) echo "no unresolved cells" ;; *) printf '%s\n' "$out"; exit 1 ;; esac; fi
    python scripts/recheck_false.py --dir "$RUNS/$DIR" --fmt V1 --group heldout --apply-only --write-corrected "$RUNS/${DIR}_rechecked" ;;
  *) echo "MODE must be shard or apply, not $MODE" >&2; exit 2 ;;
esac
