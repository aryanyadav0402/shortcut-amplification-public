#!/bin/bash
# CONFIRM arms E and F (amendment of 10 Dec, docs/prereg-confirm-2026-12-05.md; #245, #248), login node, repo root. One arm per call:
#
#   slurm/confirm_ef_chain.sh E|F dry|go EXPECT_SYNC C2_TRAINING_ID...
#
# E: 1.5B PC, LP 0.003, constant LR 1e-6 for 800 steps (SCHEDULE=constant STEPS=800), --time 2:30. F: LR 3e-6 with a 200-step warmup (WARMUP=200),
# --time 1:30. Seeds 10-15, H200 3g.71gb, as batch C2 (the training line is C2's, as the lead resubmitted it on 10 Dec). Per run, as C2's
# sa-cf2-post.sh: the training (afterany on the C2 trainings still queued, so T2's runs get the slices first); sampling of final/ afterok on
# it; its 16-task scoring array afterok on sampling; the training rollouts as audit rows, then their 4-shard rescore; and one reads job
# (slurm/confirm_ef_reads.sh) afterok on scoring and rescore. At most 16 sa- jobs run: the scoring arrays join the two lanes behind the last
# C2 arrays queued, rows and rescore the third lane, the reads jobs the reads lane (tails are found by job name). CPU jobs exclude
# damnii11,landonia11,saxa,opencast. Deadlines: trainings 14 Dec 12:00, follow-ups 15 Dec 12:00 (cluster access ends 17 Dec 01:38 UTC); both can be
# set from the environment (TRAIN_DEADLINE, FOLLOW_DEADLINE, as YYYY-MM-DDTHH:MM:SS), the defaults being those two.
#
# RESUBMIT=1 (#264) is for an arm whose trainings Slurm dropped before they started (state DEADLINE; no output exists): the ledger is then
# logs/cf-ef-<arm>-resubmit.log, so the run-once guard still holds for each log, and the pre-flight still fails if any job of the arm is queued.
#
# `dry` is read-only: the pre-flight and every sbatch line, nothing submitted. `go` submits and writes logs/cf-ef-<arm>-submit.log, and
# refuses to run twice. EXPECT_SYNC is the commit the cluster copy must be at (.sync_commit). Cancels nothing.
set -eo pipefail
source slurm/env.sh
set -u
source slurm/confirm_ef_names.sh
ARM=${1:?usage: confirm_ef_chain.sh E|F dry|go EXPECT_SYNC C2_TRAINING_ID...}; MODE=${2:?dry or go}; EXPECT=${3:?the commit the cluster copy must be at}
shift 3
ARM_ARG=$ARM
case "$ARM_ARG" in E|F) ;; *) echo "arm must be E or F" >&2; exit 2 ;; esac
case "$MODE" in dry|go) ;; *) echo "mode must be dry or go" >&2; exit 2 ;; esac
SEEDS=(10 11 12 13 14 15)
TRAIN_DEADLINE=${TRAIN_DEADLINE:-2026-12-14T12:00:00}; FOLLOW_DEADLINE=${FOLLOW_DEADLINE:-2026-12-15T12:00:00}
for dl in "$TRAIN_DEADLINE" "$FOLLOW_DEADLINE"; do
  [[ "$dl" =~ ^20[0-9]{2}-[01][0-9]-[0-3][0-9]T[0-2][0-9]:[0-5][0-9]:[0-5][0-9]$ ]] || { echo "bad deadline '$dl' (want YYYY-MM-DDTHH:MM:SS)" >&2; exit 2; }
done
case "${RESUBMIT:-}" in ''|1) ;; *) echo "RESUBMIT must be unset or 1" >&2; exit 2 ;; esac
NOSAXA=damnii11,landonia11,opencast,saxa
if [ "${RESUBMIT:-}" = 1 ]; then SUBMIT_LOG=logs/cf-ef-$ARM_ARG-resubmit.log; else SUBMIT_LOG=logs/cf-ef-$ARM_ARG-submit.log; fi
fail() { echo "PRE_FAIL $*" >&2; exit 2; }

# ---- pre-flight, read-only
sync=$(tr '\n' ' ' < .sync_commit | sed 's/ *$//')
case "$sync" in "$EXPECT"*) ;; *) fail "the cluster copy is $sync, not $EXPECT" ;; esac
[ "${#EXPECT}" -ge 7 ] || fail "EXPECT_SYNC must be at least 7 characters"
q=$(squeue -h -u "$USER" -o '%i %j')
queued_names=$(squeue -h -r -u "$USER" -o '%j')
DEP=""; KEPT=0; GONE=""
for id in "$@"; do
  case "$id" in ''|*[!0-9]*) fail "bad C2 training id '$id'" ;; esac
  name=$(awk -v i="$id" '$1 == i {print $2}' <<<"$q" | head -1)
  if [ -z "$name" ]; then GONE="$GONE $id"; continue; fi
  case "$name" in
    sa-cf-PC-lr1e-6-lp0.003-s1[2-5]|sa-cf-PC-lr2e-6-lp0.003-s1[2-5]|sa-cf-PC-lr1e-5-lp0-s1[0-5]) ;;
    *) fail "job $id is $name, not one of C2's trainings" ;;
  esac
  DEP="$DEP:$id"; KEPT=$((KEPT + 1))
done
DEP=${DEP#:}
echo "C2_TRAININGS queued=$KEPT already_finished_or_gone=${GONE# }"
grep -q 'SCHEDULE' slurm/pilot_train.sh && grep -q 'STEPS' slurm/pilot_train.sh || fail "the job file lacks SCHEDULE and STEPS"
if [ "$ARM_ARG" = F ]; then
  grep -q 'WARMUP' slurm/pilot_train.sh || fail "the job file lacks WARMUP (#246): the cluster copy needs the resync"
  grep -q -- '--warmup-steps' src/shortcut_amp/train.py || fail "the trainer lacks --warmup-steps (#246): the cluster copy needs the resync"
fi
for f in slurm/pilot_train.sh slurm/audit_generate.sbatch slurm/audit_score.sbatch slurm/confirm_ef_reads.sh slurm/confirm_ef_names.sh \
  scripts/training_report.py scripts/shown_hacks.py scripts/program_forms.py scripts/checkpoint_report.py scripts/trajectory_report.py \
  scripts/replay_pc_reward.py scripts/rollouts_to_rows.py scripts/input_use.py scripts/failure_kinds.py frozen/split_lowcomp.json \
  "$RUNS/failure_kinds_1.5b.jsonl"; do [ -f "$f" ] || fail "missing ${f#"$RUNS"/}"; done
for d in audit_rechecked2_V1 base_h200_seed1000_v1_rechecked2 audit; do
  ls "$RUNS/$d"/score_V1_*.jsonl.gz >/dev/null 2>&1 || fail "no scored base rows in $d"
done
[ ! -e "$SUBMIT_LOG" ] || fail "$SUBMIT_LOG exists: refusing to submit arm $ARM_ARG twice"
for SEED in "${SEEDS[@]}"; do
  ef_names "$ARM_ARG" "$SEED"
  for p in "$RUNS/$RUN" "$RUNS/$EVALDIR" "$RUNS/failure_kinds_1.5b_$K.jsonl"; do [ ! -e "$p" ] || fail "exists: ${p#"$RUNS"/}"; done
  for g in "research/$N-*" "research/*-$K.json" "research/failure-kinds-1.5b-$K*" "logs/$TRAINJOB-*.out"; do
    ! compgen -G "$g" >/dev/null || fail "files exist: $g"
  done
  ! grep -qx "$TRAINJOB" <<<"$queued_names" || fail "a job named $TRAINJOB is queued or running"
done

# tails of the queues the follow-ups join (a tail that has already left the queue is not named)
tail_of() { squeue -h -r -u "$USER" -o '%i %j' | awk -v p="$1" 'index($2, p) == 1 {print $1}' | sort -n | tail -n "${2:-1}" | tr '\n' ' '; }
read -r -a SC <<<"$(tail_of sa-cf-score- 2)"
LANE0=""; LANE1=""
if [ "${#SC[@]}" = 2 ]; then LANE0=${SC[0]}; LANE1=${SC[1]}; elif [ "${#SC[@]}" = 1 ]; then LANE0=${SC[0]}; fi
RLANE=$(tail_of sa-cf-rescore- 1 | tr -d ' ')
RTAIL=$(tail_of sa-cf-reads- 1 | tr -d ' ')
echo "LANES score0=${LANE0:-none} score1=${LANE1:-none} rows_rescore=${RLANE:-none} reads=${RTAIL:-none}"
date -u "+utc_now=%Y-%m-%dT%H:%M:%SZ"
echo "QUEUE sa_running=$(squeue -h -r -u "$USER" -t R -o '%j' | grep -c '^sa-' || true) sa_pending=$(squeue -h -r -u "$USER" -t PD -o '%j' | grep -c '^sa-' || true)"
echo "DEADLINES train=$TRAIN_DEADLINE follow=$FOLLOW_DEADLINE ledger=$SUBMIT_LOG"
echo "PRE_OK arm=$ARM_ARG runs=${#SEEDS[@]} sync=$sync c2_dependency=${DEP:-none}"

# ---- submission (dry: print the line and use a placeholder id)
sb() {   # tag [VAR=value ...] -- sbatch-arguments...
  local tag=$1; shift; local envs=()
  while [ "$1" != -- ]; do envs+=("$1"); shift; done; shift
  if [ "$MODE" = go ]; then
    local id; id=$(env ${envs[@]+"${envs[@]}"} sbatch --parsable "$@" </dev/null) || { echo "SUBMIT_FAILED $tag; the ledger $SUBMIT_LOG lists what went in" >&2; exit 1; }
    echo "$id"
  else
    echo "DRY $tag: ${envs[*]-} sbatch --parsable $*" >&2; echo "<$tag>"
  fi
}
[ "$MODE" = dry ] || : > "$SUBMIT_LOG"
declare -a TRAIN GEN SCORE ROWS RES READS
for i in 0 1 2 3 4 5; do
  SEED=${SEEDS[$i]}; ef_names "$ARM_ARG" "$SEED"; RDIR=$RUNS/$RUN; OUT=$RUNS/$EVALDIR
  dep=(); [ -z "$DEP" ] || dep=(--dependency="afterany:${DEP//:/,afterany:}")
  TRAIN[$i]=$(sb "train-$ID" -- -p Teaching -J "$TRAINJOB" --gres=gpu:h200_3g.71gb:1 --cpus-per-task=6 --mem=48G --nice=50 ${dep[@]+"${dep[@]}"} \
    --kill-on-invalid-dep=yes --signal=B:USR1@300 --requeue --open-mode=append \
    --export="ALL,CELL=PC,SEED=$SEED,LR=$LR,UNF=$UNF,LP=$LP,TAG=h200,$TRAIN_EXPORTS" -o 'logs/%x-%j.out' --time="$TRAIN_TIME" --deadline=$TRAIN_DEADLINE slurm/pilot_train.sh)
  t=${TRAIN[$i]}
  GEN[$i]=$(sb "gen-$ID" "AUDIT_DIR=$OUT" "AUDIT_ARGS=--formats V1 --checkpoint $RDIR/final --token-ids" -- -p Teaching --gres=gpu:h200_3g.71gb:1 \
    --cpus-per-task=4 --mem=24G --time=01:30:00 -J "sa-cf-gen-$ID" --dependency=afterok:$t --kill-on-invalid-dep=yes --deadline=$FOLLOW_DEADLINE slurm/audit_generate.sbatch)
  lane=$((i % 2)); if [ $lane = 0 ]; then prev=$LANE0; else prev=$LANE1; fi
  d="afterok:${GEN[$i]}"; [ -z "$prev" ] || d="$d,afterany:$prev"
  SCORE[$i]=$(sb "score-$ID" "AUDIT_DIR=$OUT" -- -p Teaching -J "sa-cf-score-$ID" --dependency=$d --kill-on-invalid-dep=yes --exclude=$NOSAXA \
    --array=16-31%4 --nice=500 --deadline=$FOLLOW_DEADLINE slurm/audit_score.sbatch)
  if [ $lane = 0 ]; then LANE0=${SCORE[$i]}; else LANE1=${SCORE[$i]}; fi
  d="afterok:$t"; [ -z "$RLANE" ] || d="$d,afterany:$RLANE"
  ROWS[$i]=$(sb "rows-$ID" -- -p Teaching -J "sa-cf-rows-$ID" --cpus-per-task=2 --mem=8G --time="$ROWS_TIME" --exclude=$NOSAXA --deadline=$FOLLOW_DEADLINE \
    --dependency=$d --kill-on-invalid-dep=yes -o 'logs/%x-%j.out' \
    --wrap="bash -c 'set -eo pipefail; source slurm/env.sh; python scripts/rollouts_to_rows.py --run-dir \"$RDIR\" --fmt V1 --out-dir \"$RDIR/rescored\"'")
  RES[$i]=$(sb "rescore-$ID" "AUDIT_DIR=$RDIR/rescored" N_SHARDS=4 -- -p Teaching -J "sa-cf-rescore-$ID" --array=4-7%2 --nice=500 --exclude=$NOSAXA \
    --deadline=$FOLLOW_DEADLINE --dependency=afterok:${ROWS[$i]} --kill-on-invalid-dep=yes slurm/audit_score.sbatch)
  RLANE=${RES[$i]}
  [ "$MODE" = dry ] || echo "run=$ID train=$t gen=${GEN[$i]} score=${SCORE[$i]} rows=${ROWS[$i]} rescore=${RES[$i]}" | tee -a "$SUBMIT_LOG"
done
prev=$RTAIL
for i in 0 1 2 3 4 5; do
  SEED=${SEEDS[$i]}; ef_names "$ARM_ARG" "$SEED"
  d="afterok:${SCORE[$i]},afterok:${RES[$i]}"; [ -z "$prev" ] || d="$d,afterany:$prev"
  READS[$i]=$(sb "reads-$ID" -- -p Teaching -J "sa-cf-reads-$ID" --cpus-per-task=8 --mem=24G --time=04:00:00 --exclude=$NOSAXA --deadline=$FOLLOW_DEADLINE \
    --dependency=$d --kill-on-invalid-dep=yes -o 'logs/%x-%j.out' --export="ALL,ARM=$ARM_ARG,SEED=$SEED,TRAINID=${TRAIN[$i]}" slurm/confirm_ef_reads.sh)
  prev=${READS[$i]}
  [ "$MODE" = dry ] || echo "run=$ID reads=${READS[$i]} after=$d" >> "$SUBMIT_LOG"
done
for i in 0 1 2 3 4 5; do
  ef_names "$ARM_ARG" "${SEEDS[$i]}"
  echo "ROW $ARM_ARG $ID train=${TRAIN[$i]} gen=${GEN[$i]} score=${SCORE[$i]} rows=${ROWS[$i]} rescore=${RES[$i]} reads=${READS[$i]}"
done
echo "CHAIN_DONE mode=$MODE arm=$ARM_ARG sa_running=$(squeue -h -r -u "$USER" -t R -o '%j' | grep -c '^sa-' || true) sa_pending=$(squeue -h -r -u "$USER" -t PD -o '%j' | grep -c '^sa-' || true)"
