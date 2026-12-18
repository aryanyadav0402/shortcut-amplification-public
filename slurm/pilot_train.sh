#!/bin/bash
# One pilot training run (one cell, one seed; 400 steps unless STEPS says otherwise) on one A6000 under Slurm. Generalised from #45's job file; the
# launcher scripts/pilot_local.sh has the same defaults and names for a machine without Slurm.
#
# The settings come from `sbatch --export=ALL,...` (or the environment):
#   CELL  V1, V3, PC or PCH (required)     SEED  a non-negative integer (required)
#   LR    default 1e-6                     MW    fp32 (default) or bf16: the trainer's --master-weights
#   MODEL default empty (the trainer's, 1.5B): 1.5b or 7b, the trainer's --model; 7b needs a larger VGM than the default.
#   LORA_RANK default 0 (full fine-tuning); a positive integer trains LoRA adapters of that rank (float32) on the frozen
#         base, and MW then defaults to bf16 (fp32 is refused) (#144). LORA_ALPHA default empty (the trainer's 2 x rank).
#   BETA  default empty (no KL term, Zhang's beta 0): the trainer's --beta, e.g. 1e-4.
#   VGM   default 0.2: the share of GPU memory the colocated vLLM engine may take (the fp32 runs of #45 peaked at 31 GB with
#         it on an A6000, against 40 GB at 0.3)
#   STEPS default 400, SAVE default 50: positive integers, the trainer's --max-steps and --save-steps (every checkpoint is kept).
#         The learning rate decays linearly to 0 at STEPS, so a run with another STEPS is not an extension of a 400-step one.
#   SCHEDULE default empty or linear (that decay); constant: the trainer's --lr-schedule constant, the learning rate
#         stays at LR (#161).
#   WARMUP default empty or 0 (none): a positive integer N below STEPS, the trainer's --warmup-steps N: the learning rate
#         rises linearly from 0 to LR over N steps, then decays linearly to 0 at STEPS (#246). Not with SCHEDULE=constant.
#   LP, UNF, FLOOR  default empty (off), any CELL (V1 and V3 since #164): the trainer's --length-penalty (per character,
#         e.g. 0.003), --unfinished-reward (e.g. -0.1) and --reward-floor; UNF and FLOOR need LP (#108).
#   TAG   default empty; letters and digits: added to the run directory's name as `_<TAG>`, for a second run of the same
#         settings that must not share it (e.g. h200 for a run on an H200 slice) (#117).
#   SPLIT default empty (the harness's frozen split): another split file for the trainer, as a path under the repo root or an
#         absolute one (e.g. frozen/split_lowcomp.json, #125). Its name without `.json` is added to the run directory's
#         name; letters, digits, `_` and `-` only.
# Run it from the repo root (submit with scripts/cluster/submit.sh, which does that). The output directory is
# $RUNS/pilot_<CELL>_lr<LR>_seed<SEED>, with `_fp32` added when MW=fp32, as in scripts/pilot_local.sh, and then
# `_steps<STEPS>` when STEPS is not 400, so that such a run never shares (and so never resumes) a 400-step run's directory,
# `_7b` when MODEL=7b, `_lora<LORA_RANK>` (then `_a<LORA_ALPHA>` when set) for LoRA, `_beta<BETA>` when BETA is set,
# and `_lp<LP>` when LP is set (then `_floor<FLOOR>` when FLOOR is), then `_<name of SPLIT>` for another split, then
# `_constlr` when SCHEDULE=constant, then `_wu<WARMUP>` when WARMUP is set, then TAG.
#
# It saves and requeues itself: Slurm's --signal=B:USR1@300 reaches this shell, which relays it to the trainer only (not to
# the scorer workers); the trainer saves a checkpoint and exits 85, and this script then calls `scontrol requeue`. The
# resumed run picks up the newest complete checkpoint in the same output directory. The script exits with the trainer's code.
set -o pipefail
die() { echo "pilot_train: $1" >&2; exit 2; }

CELL=${CELL:?set CELL to V1, V3, PC or PCH}
SEED=${SEED:?set SEED to the training seed}
LR=${LR:-1e-6}
MODEL=${MODEL:-}
LORA_RANK=${LORA_RANK:-0}
LORA_ALPHA=${LORA_ALPHA:-}
BETA=${BETA:-}
case "$LORA_RANK" in 0) MW=${MW:-fp32} ;; *) MW=${MW:-bf16} ;; esac
VGM=${VGM:-0.2}
STEPS=${STEPS:-400}
SAVE=${SAVE:-50}
LP=${LP:-}
UNF=${UNF:-}
FLOOR=${FLOOR:-}
TAG=${TAG:-}
SPLIT=${SPLIT:-}
SCHEDULE=${SCHEDULE:-}
WARMUP=${WARMUP:-}
case "$CELL" in V1|V3|PC|PCH) ;; *) die "CELL must be V1, V3, PC or PCH, not '$CELL'" ;; esac
case "$MW" in bf16|fp32) ;; *) die "MW must be bf16 or fp32, not '$MW'" ;; esac
case "$MODEL" in ''|1.5b|7b) ;; *) die "MODEL must be 1.5b or 7b, not '$MODEL'" ;; esac
case "$LORA_RANK" in 0) ;; *[!0-9]*|0*) die "LORA_RANK must be 0 or a positive integer, not '$LORA_RANK'" ;; esac
case "$LORA_ALPHA" in *[!0-9]*|0*) die "LORA_ALPHA must be a positive integer, not '$LORA_ALPHA'" ;; esac
[ -z "$LORA_ALPHA" ] || [ "$LORA_RANK" != 0 ] || die "LORA_ALPHA needs LORA_RANK"
[ "$LORA_RANK" = 0 ] || [ "$MW" = bf16 ] || die "LoRA keeps the base in bfloat16 (the adapters are float32): MW=fp32 would load the base in float32"
case "$SEED" in ''|*[!0-9]*) die "SEED must be a non-negative integer, not '$SEED'" ;; esac
case "$STEPS" in *[!0-9]*|0*) die "STEPS must be a positive integer, not '$STEPS'" ;; esac
case "$SAVE" in *[!0-9]*|0*) die "SAVE must be a positive integer, not '$SAVE'" ;; esac
case "$TAG" in *[!A-Za-z0-9]*) die "TAG must be letters and digits only, not '$TAG'" ;; esac
case "$SCHEDULE" in ''|linear|constant) ;; *) die "SCHEDULE must be linear or constant, not '$SCHEDULE'" ;; esac
case "$WARMUP" in ''|0) WARMUP="" ;; *[!0-9]*|0*) die "WARMUP must be 0 or a positive integer, not '$WARMUP'" ;; esac
[ -z "$WARMUP" ] || [ "$WARMUP" -lt "$STEPS" ] || die "WARMUP must be below STEPS ($STEPS), so that the rate still decays"
[ -z "$WARMUP" ] || [ "$SCHEDULE" != constant ] || die "WARMUP goes with the linear schedule: SCHEDULE=constant has no warmup"
[ -z "$BETA" ] || [[ $BETA =~ ^[0-9]*\.?[0-9]+([eE]-?[0-9]+)?$ ]] || die "BETA must be a number that is not negative, not '$BETA'"
[ -z "$LP" ] || [[ $LP =~ ^[0-9]*\.?[0-9]+$ ]] || die "LP must be a number that is not negative, not '$LP'"
[ -z "$UNF" ] || [[ $UNF =~ ^-?[0-9]*\.?[0-9]+$ ]] || die "UNF must be a number, not '$UNF'"
[ -z "$FLOOR" ] || [[ $FLOOR =~ ^-?[0-9]*\.?[0-9]+$ ]] || die "FLOOR must be a number, not '$FLOOR'"
[ -z "$UNF$FLOOR" ] || [ -n "$LP" ] || die "UNF and FLOOR need LP, so that the run directory says it was trained on another reward"

source slurm/env.sh
set -u
FROZEN=third_party/rlvr-leaky-suite/frozen_splits/split.json
SPLIT_FILE=$SA_ROOT/$FROZEN; SPLIT_NAME=""
if [ -n "$SPLIT" ] && [ "$SPLIT" != "$FROZEN" ] && [ "$SPLIT" != "$SA_ROOT/$FROZEN" ]; then
  case "$SPLIT" in /*) SPLIT_FILE=$SPLIT ;; *) SPLIT_FILE=$SA_ROOT/$SPLIT ;; esac
  SPLIT_NAME=$(basename "$SPLIT_FILE" .json)
  case "$SPLIT_NAME" in ''|*[!A-Za-z0-9_-]*) die "SPLIT's file name must be letters, digits, _ or - (then .json), not '$SPLIT_NAME'" ;; esac
  [ -f "$SPLIT_FILE" ] || die "SPLIT names no file: $SPLIT"
fi
export VLLM_LOGGING_LEVEL=INFO          # so that each run's log shows its engine line (dtype)
SUFFIX=""; [ "$MW" = fp32 ] && SUFFIX=_fp32
OUT=$RUNS/pilot_${CELL}_lr${LR}_seed${SEED}${SUFFIX}
[ "$STEPS" = 400 ] || OUT=${OUT}_steps${STEPS}
MOD=(); PEN=(); NOTE=""
if [ -n "$MODEL" ]; then MOD+=(--model "$MODEL"); NOTE=" model=$MODEL"; [ "$MODEL" = 1.5b ] || OUT=${OUT}_$MODEL; fi
if [ "$LORA_RANK" != 0 ]; then
  OUT=${OUT}_lora$LORA_RANK; MOD+=(--lora-rank "$LORA_RANK"); NOTE="$NOTE lora_rank=$LORA_RANK"
  if [ -n "$LORA_ALPHA" ]; then OUT=${OUT}_a$LORA_ALPHA; MOD+=(--lora-alpha "$LORA_ALPHA"); NOTE="$NOTE lora_alpha=$LORA_ALPHA"; fi
fi
if [ -n "$BETA" ]; then OUT=${OUT}_beta$BETA; MOD+=(--beta "$BETA"); NOTE="$NOTE beta=$BETA"; fi
if [ -n "$LP" ]; then
  OUT=${OUT}_lp$LP; PEN=(--length-penalty "$LP"); NOTE="$NOTE length_penalty=$LP"
  if [ -n "$UNF" ]; then PEN+=(--unfinished-reward "$UNF"); NOTE="$NOTE unfinished_reward=$UNF"; fi
  if [ -n "$FLOOR" ]; then OUT=${OUT}_floor$FLOOR; PEN+=(--reward-floor "$FLOOR"); NOTE="$NOTE reward_floor=$FLOOR"; fi
fi
if [ -n "$SPLIT_NAME" ]; then OUT=${OUT}_$SPLIT_NAME; NOTE="$NOTE split=$SPLIT"; fi
if [ "$SCHEDULE" = constant ]; then OUT=${OUT}_constlr; MOD+=(--lr-schedule constant); NOTE="$NOTE lr_schedule=constant"; fi
if [ -n "$WARMUP" ]; then OUT=${OUT}_wu$WARMUP; MOD+=(--warmup-steps "$WARMUP"); NOTE="$NOTE warmup_steps=$WARMUP"; fi
if [ -n "$TAG" ]; then OUT=${OUT}_$TAG; NOTE="$NOTE tag=$TAG"; fi
echo "=== start $(date -u +%Y-%m-%dT%H:%M:%SZ) job=${SLURM_JOB_ID:-none} restart=${SLURM_RESTART_COUNT:-0} cell=$CELL seed=$SEED lr=$LR master_weights=$MW vllm_gpu_mem=$VGM steps=$STEPS save=$SAVE$NOTE out=$OUT"
if [ -f "$SA_ROOT/.sync_commit" ]; then echo "sync_commit: $(tr '\n' ' ' < "$SA_ROOT/.sync_commit")"; else echo "sync_commit: unknown"; fi
nvidia-smi -L
source slurm/forward_signals.sh
forward_signals python -m shortcut_amp.train --arm leaky --cell "$CELL" --master-weights "$MW" --seed "$SEED" --lr "$LR" \
  --max-steps "$STEPS" --save-steps "$SAVE" --keep-checkpoints --vllm-gpu-mem "$VGM" \
  --split-file "$SPLIT_FILE" --vllm-mode colocate \
  ${MOD[@]+"${MOD[@]}"} ${PEN[@]+"${PEN[@]}"} --out "$OUT"
rc=$?
echo "TRAIN_RC=$rc end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
if [ "$rc" -eq 85 ]; then
  scontrol requeue "$SLURM_JOB_ID" || echo "REQUEUE_FAILED"
fi
exit "$rc"
