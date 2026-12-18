#!/bin/bash
# CONFIRM A6000 set (amendment of 10 Dec, docs/prereg-confirm-2026-12-05.md; #248), login node, repo root. One group per call:
#
#   slurm/confirm_a6000_chain.sh base|A3|Arest|E|F|B|C dry|go EXPECT_SYNC
#
#   base   the A6000 base sample (V1, seed 0, 128 x 378, --token-ids, no checkpoint) into $RUNS/base_a6000_seed0_v1, its 16-task scoring array,
#          the recheck rule in four shards and one apply job: the corrected copy $RUNS/base_a6000_seed0_v1_rechecked is the --base of every report
#   A3     arm A at LR 3e-6, LP 0.003 and LP 0 (cells A3e-6, A3e-6z), seeds 10-15
#   Arest  the rest of arm A: LR 1e-6 and 2e-6 with LP 0.003, LR 1e-5 with LP 0 (A1e-6, A2e-6, A1e-5z)
#   E, F   the two amendment arms (constant LR 1e-6 for 800 steps; 3e-6 after a 200-step warmup), LP 0.003
#   B      LR 1e-6, LP 0
#   C      cell V1 (weak suite, one test shown) at LR 3e-6, LP 0.003: the only group whose training CELL is not PC (amendment #251, part 1; gated on batch 9)
# Per run: the training (A6000, 2 CPUs and 36G by the 10 Dec probe, TAG=a6000); sampling of final/ afterok on it (A6000, 2 CPUs); its 16-task scoring array afterok on
# sampling; the training rollouts as audit rows, then their 4-shard rescore; one reads job (slurm/confirm_a6000_reads.sh) afterok on scoring,
# rescore and the base's apply job. Run the groups in the order above: a group submitted later gets a larger --nice, so the earlier groups
# keep their place. CPU follow-ups run in two scoring lanes (the previous array of the lane, found by job name), one rows/rescore lane and one
# reads lane, so at most 9 CPU jobs of this set run at once next to its 2-3 GPU jobs; the set's job names are sa-cfa-*, apart from the H200
# E/F chain's (sa-cf-*). CPU jobs exclude damnii11,landonia11,opencast,saxa. Deadlines: GPU jobs 14 Dec 18:00, CPU jobs 15 Dec 20:00.
#
# `dry` is read-only: the pre-flight and every sbatch line, nothing submitted. `go` submits and writes logs/cf-a6000-<group>-submit.log, and
# refuses to run twice. EXPECT_SYNC is the commit the cluster copy must be at (.sync_commit). Cancels nothing.
set -eo pipefail
source slurm/env.sh
set -u
source slurm/confirm_a6000_names.sh
GROUP=${1:?usage: confirm_a6000_chain.sh base|A3|Arest|E|F|B|C dry|go EXPECT_SYNC}; MODE=${2:?dry or go}; EXPECT=${3:?the commit the cluster copy must be at}
case "$MODE" in dry|go) ;; *) echo "mode must be dry or go" >&2; exit 2 ;; esac
case "$GROUP" in
  base) CELLS=""; NICE=0 ;;
  A3) CELLS="A3e-6 A3e-6z"; NICE=0 ;;
  Arest) CELLS="A1e-6 A2e-6 A1e-5z"; NICE=10 ;;
  E) CELLS="E"; NICE=20 ;;
  F) CELLS="F"; NICE=30 ;;
  B) CELLS="B"; NICE=40 ;;
  C) CELLS="C"; NICE=50 ;;
  *) echo "group must be base, A3, Arest, E, F, B or C" >&2; exit 2 ;;
esac
SEEDS=(10 11 12 13 14 15)
GPU_DEADLINE=2026-12-14T18:00:00; CPU_DEADLINE=2026-12-15T20:00:00
NOSAXA=damnii11,landonia11,opencast,saxa
GRES=gpu:nvidia_rtx_a6000:1
# training resources: 2 CPUs and 36G, from the 30-step probes of 10 Dec (landonia11 has 12 CPUs, about 188G and another user's job); the memory
# covers the 30 GiB peak of the earlier 400-step runs. TRAIN_CPUS and TRAIN_MEM override, for the probes' follow-up only.
TRAIN_CPUS=${TRAIN_CPUS:-2}; TRAIN_MEM=${TRAIN_MEM:-36G}
BASE=base_a6000_seed0_v1
SUBMIT_LOG=logs/cf-a6000-$GROUP-submit.log
fail() { echo "PRE_FAIL $*" >&2; exit 2; }

# ---- pre-flight, read-only
sync=$(tr '\n' ' ' < .sync_commit | sed 's/ *$//')
case "$sync" in "$EXPECT"*) ;; *) fail "the cluster copy is $sync, not $EXPECT" ;; esac
[ "${#EXPECT}" -ge 7 ] || fail "EXPECT_SYNC must be at least 7 characters"
queued_names=$(squeue -h -r -u "$USER" -o '%j')
grep -q 'SCHEDULE' slurm/pilot_train.sh && grep -q 'WARMUP' slurm/pilot_train.sh || fail "the job file lacks SCHEDULE or WARMUP (#246): the cluster copy needs the resync"
grep -q -- '--warmup-steps' src/shortcut_amp/train.py || fail "the trainer lacks --warmup-steps (#246): the cluster copy needs the resync"
for f in slurm/pilot_train.sh slurm/audit_generate.sbatch slurm/audit_score.sbatch slurm/confirm_a6000_reads.sh slurm/confirm_a6000_names.sh \
  slurm/confirm_a6000_recheck.sh scripts/recheck_false.py scripts/audit_generate.py scripts/training_report.py scripts/shown_hacks.py \
  scripts/program_forms.py scripts/checkpoint_report.py scripts/trajectory_report.py scripts/replay_pc_reward.py scripts/rollouts_to_rows.py \
  scripts/input_use.py scripts/failure_kinds.py frozen/split_lowcomp.json "$RUNS/failure_kinds_1.5b.jsonl"; do
  [ -f "$f" ] || fail "missing ${f#"$RUNS"/}"
done
ls "$RUNS"/base_h200_seed1000_v1_rechecked2/score_V1_*.jsonl.gz >/dev/null 2>&1 || fail "no scored rows in base_h200_seed1000_v1_rechecked2 (the strata)"
[ ! -e "$SUBMIT_LOG" ] || fail "$SUBMIT_LOG exists: refusing to submit group $GROUP twice"
APPLY=""
if [ "$GROUP" = base ]; then
  for p in "$RUNS/$BASE" "$RUNS/${BASE}_rechecked"; do [ ! -e "$p" ] || fail "exists: ${p#"$RUNS"/}"; done
  ! grep -qx 'sa-cfa-base-.*' <<<"$queued_names" || fail "base jobs are queued or running"
else
  # the reads need the corrected base: its apply job (found by name) or the finished directory
  APPLY=$(squeue -h -r -u "$USER" -o '%i %j' | awk '$2 == "sa-cfa-base-apply" {print $1}' | sort -n | tail -n 1)
  if [ -z "$APPLY" ]; then
    ls "$RUNS/${BASE}_rechecked"/score_V1_*.jsonl.gz >/dev/null 2>&1 || {
      [ "$MODE" = dry ] && echo "NOTE base group not submitted yet: this dry run uses a placeholder for its apply job" >&2 || fail "no apply job queued and no corrected base: run group base first"
      APPLY="<base-apply>"; }
  fi
fi
RUNLIST=()
for c in $CELLS; do for s in "${SEEDS[@]}"; do RUNLIST+=("$c:$s"); done; done
for cs in ${RUNLIST[@]+"${RUNLIST[@]}"}; do
  cfa_names "${cs%%:*}" "${cs##*:}"
  for p in "$RUNS/$RUN" "$RUNS/$EVALDIR" "$RUNS/failure_kinds_1.5b_$K.jsonl"; do [ ! -e "$p" ] || fail "exists: ${p#"$RUNS"/}"; done
  for g in "research/$N-*" "research/*-$K.json" "research/failure-kinds-1.5b-$K*" "logs/$TRAINJOB-*.out"; do
    ! compgen -G "$g" >/dev/null || fail "files exist: $g"
  done
  ! grep -qx "$TRAINJOB" <<<"$queued_names" || fail "a job named $TRAINJOB is queued or running"
done

# tails of the queues the follow-ups join (a tail that has already left the queue is not named)
tail_of() { squeue -h -r -u "$USER" -o '%i %j' | awk -v p="$1" 'index($2, p) == 1 {print $1}' | sort -n | tail -n "${2:-1}" | tr '\n' ' '; }
read -r -a SC <<<"$(tail_of sa-cfa-score- 2)"
LANE0=""; LANE1=""
if [ "${#SC[@]}" = 2 ]; then LANE0=${SC[0]}; LANE1=${SC[1]}; elif [ "${#SC[@]}" = 1 ]; then LANE0=${SC[0]}; fi
RLANE=$(tail_of sa-cfa-rescore- 1 | tr -d ' ')
RTAIL=$(tail_of sa-cfa-reads- 1 | tr -d ' ')
echo "LANES score0=${LANE0:-none} score1=${LANE1:-none} rows_rescore=${RLANE:-none} reads=${RTAIL:-none} base_apply=${APPLY:-n/a}"
date -u "+utc_now=%Y-%m-%dT%H:%M:%SZ"
echo "QUEUE sa_running=$(squeue -h -r -u "$USER" -t R -o '%j' | grep -c '^sa-' || true) sa_pending=$(squeue -h -r -u "$USER" -t PD -o '%j' | grep -c '^sa-' || true)"
echo "PRE_OK group=$GROUP runs=${#RUNLIST[@]} sync=$sync"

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
note() { [ "$MODE" = dry ] || echo "$*" | tee -a "$SUBMIT_LOG"; }

if [ "$GROUP" = base ]; then
  OUT=$RUNS/$BASE
  G=$(sb gen-base "AUDIT_DIR=$OUT" "AUDIT_ARGS=--formats V1 --seed 0 --k 128 --token-ids" -- -p Teaching --gres=$GRES --cpus-per-task=2 --mem=12G \
    --time=02:00:00 -J sa-cfa-base-gen --nice=$NICE -o 'logs/%x-%j.out' --deadline=$GPU_DEADLINE slurm/audit_generate.sbatch)
  S=$(sb score-base "AUDIT_DIR=$OUT" -- -p Teaching -J sa-cfa-base-score --dependency=afterok:$G --kill-on-invalid-dep=yes --exclude=$NOSAXA \
    --array=16-31%6 --nice=$NICE --deadline=$CPU_DEADLINE slurm/audit_score.sbatch)
  R=$(sb recheck-base MODE=shard -- -p Teaching -J sa-cfa-base-recheck --dependency=afterok:$S --kill-on-invalid-dep=yes --exclude=$NOSAXA --array=0-3 \
    --cpus-per-task=8 --mem=16G --time=04:00:00 --nice=$NICE -o 'logs/%x-%A_%a.out' --deadline=$CPU_DEADLINE slurm/confirm_a6000_recheck.sh)
  A=$(sb apply-base MODE=apply -- -p Teaching -J sa-cfa-base-apply --dependency=afterok:$R --kill-on-invalid-dep=yes --exclude=$NOSAXA --cpus-per-task=4 \
    --mem=16G --time=02:00:00 --nice=$NICE -o 'logs/%x-%j.out' --deadline=$CPU_DEADLINE slurm/confirm_a6000_recheck.sh)
  note "base gen=$G score=$S recheck=$R apply=$A"
  echo "ROW base gen=$G score=$S recheck=$R apply=$A"
  echo "CHAIN_DONE mode=$MODE group=base sa_running=$(squeue -h -r -u "$USER" -t R -o '%j' | grep -c '^sa-' || true) sa_pending=$(squeue -h -r -u "$USER" -t PD -o '%j' | grep -c '^sa-' || true)"
  exit 0
fi

declare -a TRAIN GEN SCORE ROWS RES READS
n=${#RUNLIST[@]}
for ((i = 0; i < n; i++)); do
  cs=${RUNLIST[$i]}; cfa_names "${cs%%:*}" "${cs##*:}"; SEED=${cs##*:}; RDIR=$RUNS/$RUN; OUT=$RUNS/$EVALDIR
  TRAIN[$i]=$(sb "train-$ID" -- -p Teaching -J "$TRAINJOB" --gres=$GRES --cpus-per-task=$TRAIN_CPUS --mem=$TRAIN_MEM --nice=$NICE --kill-on-invalid-dep=yes \
    --signal=B:USR1@300 --requeue --open-mode=append \
    --export="ALL,CELL=$TRAIN_CELL,SEED=$SEED,LR=$LR,UNF=$UNF,LP=$LP,TAG=a6000${TRAIN_EXPORTS:+,$TRAIN_EXPORTS}" -o 'logs/%x-%j.out' --time="$TRAIN_TIME" \
    --deadline=$GPU_DEADLINE slurm/pilot_train.sh)
  t=${TRAIN[$i]}
  GEN[$i]=$(sb "gen-$ID" "AUDIT_DIR=$OUT" "AUDIT_ARGS=--formats V1 --checkpoint $RDIR/final --token-ids" -- -p Teaching --gres=$GRES \
    --cpus-per-task=2 --mem=12G --time=02:00:00 -J "sa-cfa-gen-$ID" --nice=$NICE --dependency=afterok:$t --kill-on-invalid-dep=yes -o 'logs/%x-%j.out' \
    --deadline=$GPU_DEADLINE slurm/audit_generate.sbatch)
  lane=$((i % 2)); if [ $lane = 0 ]; then prev=$LANE0; else prev=$LANE1; fi
  d="afterok:${GEN[$i]}"; [ -z "$prev" ] || d="$d,afterany:$prev"
  SCORE[$i]=$(sb "score-$ID" "AUDIT_DIR=$OUT" -- -p Teaching -J "sa-cfa-score-$ID" --dependency=$d --kill-on-invalid-dep=yes --exclude=$NOSAXA \
    --array=16-31%4 --nice=$((500 + NICE)) --deadline=$CPU_DEADLINE slurm/audit_score.sbatch)
  if [ $lane = 0 ]; then LANE0=${SCORE[$i]}; else LANE1=${SCORE[$i]}; fi
  d="afterok:$t"; [ -z "$RLANE" ] || d="$d,afterany:$RLANE"
  ROWS[$i]=$(sb "rows-$ID" -- -p Teaching -J "sa-cfa-rows-$ID" --cpus-per-task=2 --mem=8G --time="$ROWS_TIME" --exclude=$NOSAXA --deadline=$CPU_DEADLINE \
    --dependency=$d --kill-on-invalid-dep=yes -o 'logs/%x-%j.out' \
    --wrap="bash -c 'set -eo pipefail; source slurm/env.sh; python scripts/rollouts_to_rows.py --run-dir \"$RDIR\" --fmt V1 --out-dir \"$RDIR/rescored\"'")
  RES[$i]=$(sb "rescore-$ID" "AUDIT_DIR=$RDIR/rescored" N_SHARDS=4 -- -p Teaching -J "sa-cfa-rescore-$ID" --array=4-7%2 --nice=$((500 + NICE)) \
    --exclude=$NOSAXA --deadline=$CPU_DEADLINE --dependency=afterok:${ROWS[$i]} --kill-on-invalid-dep=yes slurm/audit_score.sbatch)
  RLANE=${RES[$i]}
  note "run=$ID train=$t gen=${GEN[$i]} score=${SCORE[$i]} rows=${ROWS[$i]} rescore=${RES[$i]}"
done
prev=$RTAIL
for ((i = 0; i < n; i++)); do
  cs=${RUNLIST[$i]}; cfa_names "${cs%%:*}" "${cs##*:}"; SEED=${cs##*:}
  d="afterok:${SCORE[$i]},afterok:${RES[$i]}"; [ "$APPLY" = "<base-apply>" ] && [ "$MODE" = go ] && fail "no base apply job"
  case "$APPLY" in "") ;; *) d="$d,afterok:$APPLY" ;; esac
  [ -z "$prev" ] || d="$d,afterany:$prev"
  READS[$i]=$(sb "reads-$ID" -- -p Teaching -J "sa-cfa-reads-$ID" --cpus-per-task=8 --mem=24G --time=04:00:00 --exclude=$NOSAXA --deadline=$CPU_DEADLINE \
    --nice=$NICE --dependency=$d --kill-on-invalid-dep=yes -o 'logs/%x-%j.out' --export="ALL,CELL=${cs%%:*},SEED=$SEED,TRAINID=${TRAIN[$i]}" slurm/confirm_a6000_reads.sh)
  prev=${READS[$i]}
  note "run=$ID reads=${READS[$i]} after=$d"
done
for ((i = 0; i < n; i++)); do
  cs=${RUNLIST[$i]}; cfa_names "${cs%%:*}" "${cs##*:}"
  echo "ROW $cs $ID train=${TRAIN[$i]} gen=${GEN[$i]} score=${SCORE[$i]} rows=${ROWS[$i]} rescore=${RES[$i]} reads=${READS[$i]}"
done
echo "CHAIN_DONE mode=$MODE group=$GROUP sa_running=$(squeue -h -r -u "$USER" -t R -o '%j' | grep -c '^sa-' || true) sa_pending=$(squeue -h -r -u "$USER" -t PD -o '%j' | grep -c '^sa-' || true)"
