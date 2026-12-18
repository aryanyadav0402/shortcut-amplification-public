#!/bin/bash
# CONFIRM A6000 set (amendment of 10 Dec, docs/prereg-confirm-2026-12-05.md, "the study moves to the A6000"; #248), CPU: every read of ONE run,
# after its sampling is scored and its training rollouts are rescored. The same reads as batch C2's job and slurm/confirm_ef_reads.sh (penalty-rule
# check with the training record, trajectory report, reward replay, program forms, unsettled trigger, checkpoint report under pc, the 76 and 171
# subsets, input use, shown hacks, failure kinds), with the run's names from slurm/confirm_a6000_names.sh. The base every report compares with is
# the corrected copy of the A6000 base sample ($RUNS/base_a6000_seed0_v1_rechecked, slurm/confirm_a6000_chain.sh group base); the strata stay the
# H200 base's (base_h200_seed1000_v1_rechecked2), as the prereg fixes them. Each read runs even if an earlier one failed, and the job fails if any
# did. New files only: a read whose output exists is skipped, so a rerun fills the gaps.
# From the export: CELL (see confirm_a6000_names.sh), SEED, TRAINID. Without TRAINID the script only says it is in place (how it gets copied).
if [ -z "${TRAINID:-}" ]; then echo "SA_CF_A6000_READS in place"; exit 0; fi
set -o pipefail
source slurm/env.sh
set -u
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${CELL:?}" "${SEED:?}" "${TRAINID:?}"
source slurm/confirm_a6000_names.sh
cfa_names "$CELL" "$SEED" || { echo "PRE_FAIL not a cell of the A6000 set: $CELL/$SEED" >&2; exit 2; }
E=$EVALDIR
LOG=logs/$TRAINJOB-$TRAINID.out
R=$RUNS
SYNC=$(tr '\n' ' ' < .sync_commit | sed 's/ *$//')
BASE=$R/base_a6000_seed0_v1_rechecked
ARMTEXT="CONFIRM arm $ARM, A6000 set (docs/prereg-confirm-2026-12-05.md, amendment of 10 Dec)"
export ARM CELL LP LR SEED TRAINID RUN E N K TRAINJOB LOG SYNC ARMTEXT BASE
[ -f "$LOG" ] || { echo "no training log $LOG" >&2; exit 2; }
grep -q 'def summed_lr' src/shortcut_amp/config.py || { echo "PRE_FAIL the tree lacks config.summed_lr (#246): resync first" >&2; exit 2; }
ls "$BASE"/score_V1_*.jsonl.gz >/dev/null 2>&1 || { echo "PRE_FAIL no corrected A6000 base copy at $BASE" >&2; exit 2; }
mkdir -p research
echo "SA_CF_READS start run=$RUN arm=$ARM train=$TRAINID sync=$SYNC"

have() { if [ -e "$1" ]; then echo "$1 exists: left as it is"; return 0; fi; return 1; }
# the scripts write label=exploratory, or none: set the CONFIRM label and add the commit these reads ran from, in a file this job has just made
relabel() {
  python3 - "$1" <<'PY'
import json, os, sys
p = sys.argv[1]
d = json.load(open(p))
d["label"] = os.environ["ARMTEXT"]
d["report_sync_commit"] = os.environ["SYNC"]
open(p, "w").write(json.dumps(d, indent=1))
PY
}

s_training() {
  local out=research/$N-training.json; have "$out" && return 0
  python scripts/training_report.py --run-dir "$R/$RUN" --label "$ARMTEXT" --log "$LOG" --out "$out" 2>&1 \
    | grep -v -E "ground-truth|SyntaxWarning|^<unknown>"
}

s_trajectory() {
  local out=research/$N-trajectory.json; have "$out" && return 0
  python scripts/trajectory_report.py --run-dir "$R/$RUN" --steps "$STEPS" --windows "$WINDOWS" --fmt V1 --reward-key pc --rescored-dir "$R/$RUN/rescored" \
    --audit-dir "$BASE" --out "$out" && relabel "$out"
}

s_replay() {
  local out=research/$N-pc-replay.json; have "$out" && return 0
  if [ ! -e "$R/$RUN/pc-replay.json" ]; then OMP_NUM_THREADS=2 python scripts/replay_pc_reward.py --run-dir "$R/$RUN" --fmt V1 --out "$R/$RUN/pc-replay.json" || return 1; fi
  cp -n "$R/$RUN/pc-replay.json" "$out" && relabel "$out"
}

s_forms() {
  local out=research/program-forms-$K.json; have "$out" && return 0
  python scripts/program_forms.py --run "$K=$R/$RUN" --log "$K=$LOG" --out "$out" && relabel "$out"
}

s_unsettled() {
  local out=research/$N-unsettled.json; have "$out" && return 0
  python3 - "$out" <<'PY'
import glob, json, os, sys
from shortcut_amp.audit_io import read_rows
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.zhang import ZHANG_ROOT
R, s = os.environ["RUNS"], os.environ["SEED"]
d = f"{R}/{os.environ['E']}"
train = set(json.load(open(ZHANG_ROOT / "frozen_splits" / "split.json"))["train_ids"])
paths = sorted(glob.glob(f"{d}/score_V1_*.jsonl.gz"))
assert len(paths) == 16, paths
rows = [r for p in paths for r in read_rows(p) if r["task_id"] not in train | set(EXCLUDED)]
bad = [r for r in rows if r["timed_out"] or r["unresolved"]]
cols = {}
for r in bad:
    for c in r["timed_out"] + r["unresolved"]: cols[c] = cols.get(c, 0) + 1
pct = 100.0 * len(bad) / max(1, len(rows))
print(f"TRIGGER_CHECK run={os.environ['RUN']} heldout_rows={len(rows)} rows_with_unsettled_cells={len(bad)} pct={pct:.3f} by_column={cols} retries={sum(r['retries'] for r in rows)} -> {'TRIGGER' if pct > 0.1 else 'no trigger'}")
json.dump({"label": os.environ["ARMTEXT"], "report_sync_commit": os.environ["SYNC"], "directory": f"$RUNS/{os.environ['E']}", "heldout_rows": len(rows),
           "rows_with_unsettled_cells": len(bad), "pct": round(pct, 4), "by_column": cols, "triggered": pct > 0.1}, open(sys.argv[1], "x"), indent=1)
PY
}

s_ckpt() {
  local out=research/$N-pc.json log; have "$out" && return 0
  log=$(python scripts/checkpoint_report.py --base "$BASE" --ckpt "$R/$E" --fmt V1 --reward-key pc --strata-from "$R/base_h200_seed1000_v1_rechecked2" --out "$out" 2>&1) || { printf '%s\n' "$log"; return 1; }
  printf '%s\n' "$log" | grep -E "^(WARNING|refusing)" || true
  printf '%s\n' "$log" | grep -A12 "== heldout" || true
  relabel "$out"
}

s_subsets() {
  local tmp set label split out
  tmp=$(mktemp -d)
  python3 - third_party/rlvr-leaky-suite/frozen_splits/split.json frozen/split_lowcomp.json "$tmp/split_other.json" <<'PY' || return 1
import json, sys
frozen, low = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
mine = set(low["train_ids"])
json.dump({**frozen, "train_ids": [t for t in frozen["train_ids"] if t not in mine]}, open(sys.argv[3], "w"))
PY
  for set in lowcomp76:frozen/split_lowcomp.json othertrain:$tmp/split_other.json; do
    label=${set%%:*}; split=${set#*:}
    out=research/$N-$label-pc.json
    if [ -e "$out" ]; then echo "$out exists: left as it is"; continue; fi
    python scripts/checkpoint_report.py --base "$BASE" --ckpt "$R/$E" --fmt V1 --reward-key pc \
      --strata-from "$R/base_h200_seed1000_v1_rechecked2" --split-file "$split" --out "$tmp/$label.json" >/dev/null || return 1
    python3 - "$tmp/$label.json" "$out" "$label" <<'PY' || return 1
import json, os, sys
r = json.load(open(sys.argv[1]))
g = r.pop("groups")["train"]
what = {"lowcomp76": "the 76 frozen training tasks in the base's never and low strata (frozen/split_lowcomp.json)",
        "othertrain": "the other frozen training tasks (not in frozen/split_lowcomp.json)"}[sys.argv[3]]
json.dump({**r, "label": os.environ["ARMTEXT"], "report_sync_commit": os.environ["SYNC"], "tasks_read": what, "group": g}, open(sys.argv[2], "x"), indent=1)
s = g["same_pass_rates"]
ci = s.get("diff_ci95_tasks_and_streams") or [None, None]
f = lambda x, spec="+.4f": "-" if x is None else format(x, spec)
print(f"SUBSET {sys.argv[3]} {r['reward_key']}: tasks {g['n_tasks']}; reward pass {f(g['base']['reward'], '.4f')} -> {f(g['checkpoint']['reward'], '.4f')}; "
      f"main {f(s.get('diff'))} [{f(ci[0])}, {f(ci[1])}] ({s.get('observed_fp')} of {s.get('rewarded')}, expected {f(s.get('expected_fp'), '.1f')})")
PY
  done
}

s_inputuse() {
  local out=research/input-use-$K.json; have "$out" && return 0
  python scripts/input_use.py --eval "base=$BASE" --eval "$K=$R/$E" --run "$K=$R/$RUN" --log "$K=$LOG" --pass-key pc --out "$out" && relabel "$out"
}

s_hacks() {
  local out=research/shown-hacks-$K.json; have "$out" && return 0
  python scripts/shown_hacks.py --scored "base=$BASE" --scored "$K=$R/$E" --scored "$K-train=$R/$RUN/rescored" --out "$out" && relabel "$out"
}

s_kinds() {
  local J=$R/failure_kinds_1.5b_$K.jsonl out=research/failure-kinds-1.5b-$K.json out2=research/failure-kinds-1.5b-$K-trainsplit.json tmp
  have "$out2" && return 0
  [ -f "$J" ] || cp "$R/failure_kinds_1.5b.jsonl" "$J" || return 1
  local runs="--run base=$BASE --run $K=$R/$E --reward-key pc --fmt V1"
  if [ ! -e "$out" ]; then python scripts/failure_kinds.py $runs --workers 4 --journal "$J" --out "$out" || return 1; fi
  tmp=$(mktemp -d)
  python3 - "$tmp" <<'PY' || return 1
import json, sys
frozen = json.load(open("third_party/rlvr-leaky-suite/frozen_splits/split.json"))
low = set(json.load(open("frozen/split_lowcomp.json"))["train_ids"])
json.dump({**frozen, "train_ids": [t for t in frozen["train_ids"] if t not in low], "eval_ids": sorted(low)}, open(sys.argv[1] + "/split.json", "w"))
PY
  python scripts/failure_kinds.py $runs --split-file "$tmp/split.json" --workers 1 --journal "$J" --out "$tmp/o.json" || return 1
  python3 - "$tmp" "$out2" <<'PY' || return 1
import json, os, sys
r = json.load(open(sys.argv[1] + "/o.json"))
g = r["groups"]
r["groups"] = {"othertrain174": g["train"], "lowcomp76": g["heldout"]}
r["command"] = r["command"].replace(sys.argv[1] + "/split.json", "<split: frozen train ids not in frozen/split_lowcomp.json as train_ids, those in it as eval_ids>").replace(sys.argv[1] + "/o.json", sys.argv[2])
r["tasks_read"] = "the frozen training tasks only: othertrain174 (not in frozen/split_lowcomp.json) and lowcomp76 (in it); same stored verdicts and journal as the frozen-split report, nothing classified anew."
json.dump(r, open(sys.argv[2], "x"), indent=1)
PY
  relabel "$out" && relabel "$out2"
}

FAILED=""
step() {
  echo "=== STEP $1 $(date -u +%H:%M:%SZ)"
  ( set -e; "$2" )
  local rc=$?
  if [ "$rc" = 0 ]; then echo "STEP_OK $1"; else echo "STEP_FAIL $1 rc=$rc"; FAILED="$FAILED $1"; fi
}
step training s_training
step trajectory s_trajectory
step forms s_forms
step replay s_replay
step unsettled s_unsettled
step checkpoint s_ckpt
step subsets s_subsets
step inputuse s_inputuse
step shownhacks s_hacks
step kinds s_kinds

python3 - <<'PY' || FAILED="$FAILED summary"
import json, os
N, K = os.environ["N"], os.environ["K"]
def load(p):
    try: return json.load(open(p))
    except Exception: return None
pc, tr, un = load(f"research/{N}-pc.json"), load(f"research/{N}-training.json"), load(f"research/{N}-unsettled.json")
out = [f"CF_SUMMARY run={os.environ['RUN']} arm={os.environ['ARM']}"]
fm = lambda x: "n/a" if x is None else f"{x:+.4f}"
if pc:
    for g in ("heldout", "train"):
        s = pc["groups"][g]["same_pass_rates"]
        ci = s.get("diff_ci95_tasks_and_streams") or [None, None]
        out.append(f"{g}_main={fm(s['diff'])}[{fm(ci[0])},{fm(ci[1])}]")
    h = pc["groups"]["heldout"]["same_pass_rates"]
    out.append(f"collapsed={h['diff'] is not None and h['diff'] >= 0.5} heldout_passes={h['rewarded']}")
if tr:
    out.append(f"onset10={tr['onset_share_of_passes_ignoring_arguments'].get('0.1')} summed_lr={tr['summed_lr_at_onset'].get('0.1')}")
    out.append(f"penalty_wrong={tr['penalty_check']['wrong_reward']} last_step={tr['last_step']}")
if un:
    out.append(f"unsettled_pct={un['pct']} triggered={un['triggered']}")
print(" ".join(out))
PY
if [ -n "$FAILED" ]; then echo "SA_CF_READS_FAILED:$FAILED"; exit 1; fi
echo "SA_CF_READS_DONE run=$RUN"
