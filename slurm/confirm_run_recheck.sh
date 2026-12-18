#!/bin/bash
# The pre-registered recheck of ONE trained run of the A6000 set whose trigger fired (prereg line 25: more than 0.1% of held-out rows timed out
# or unresolved; #269). No chain job did this for a trained run, so scripts/confirm_tests.py stops on the missing corrected report. CPU only:
# MODE=shard (array 0-3): rerun the held-out False, unresolved and timed-out cells of the run's evaluation, a quarter each (as for the base,
# slurm/confirm_a6000_recheck.sh); MODE=apply: a second pass over unresolved cells alone (skipped if done), then the corrected copy $RUNS/<EVALDIR>_rechecked;
# MODE=report: the checkpoint report on that copy and its two trained-task subsets, with the arguments, label and shapes of
# slurm/confirm_a6000_reads.sh, into research/<STEM>{,-lowcomp76,-othertrain}-pc-rechecked.json, the three files the analysis reads for such a
# run. New files only. The log shows no result.
# From the export: MODE, EVALDIR (the run's evaluation directory under $RUNS), STEM (its report stem). Refused unless research/<STEM>-unsettled.json,
# written by the reads job, names that directory and says the trigger fired.
set -eo pipefail
source slurm/env.sh
set -u
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${EVALDIR:?set EVALDIR}" "${STEM:?set STEM}"
E=$RUNS/$EVALDIR
refuse() { echo "PRE_FAIL $*" >&2; exit 2; }
ARMTEXT=$(python3 - "research/$STEM-unsettled.json" "\$RUNS/$EVALDIR" <<'PY'
import json, sys
try:
    u = json.load(open(sys.argv[1]))
except OSError as e:
    sys.exit(f"cannot read {sys.argv[1]}: {e.strerror}")
if u.get("directory") != sys.argv[2]:
    sys.exit(f"{sys.argv[1]} is about {u.get('directory')}, not {sys.argv[2]}")
if u.get("triggered") is not True:
    sys.exit(f"the recheck trigger did not fire ({sys.argv[1]})")
print(u["label"])
PY
) || refuse "not a run to recheck"
rc=(python scripts/recheck_false.py --dir "$E" --fmt V1 --group heldout)

case "${MODE:?set MODE=shard, apply or report}" in
  shard)
    "${rc[@]}" --shard "${SLURM_ARRAY_TASK_ID:?array}" --n-shards 4 --workers 4 ;;
  apply)
    n=$(ls "$E"/recheck_V1_heldout_0*.json 2>/dev/null | wc -l) || true
    [ "$n" -eq 4 ] || refuse "expected 4 shard files in $EVALDIR, found $((n))"
    # one serial pass, once: a job can write the pass file and then hang until its time limit (a check worker stuck in
    # filesystem I/O, 17 Dec), and its rerun goes straight to the corrected copy
    if [ -e "$E/recheck_V1_heldout_unres01.json" ]; then echo "the serial pass is done (recheck_V1_heldout_unres01.json)"
    elif out=$("${rc[@]}" --only-unresolved 2>&1); then printf '%s\n' "$out" | tail -2
    else case "$out" in *"nothing to do"*) echo "no unresolved cells" ;; *) printf '%s\n' "$out"; exit 1 ;; esac; fi
    "${rc[@]}" --apply-only --write-corrected "${E}_rechecked" ;;
  report)
    BASE=$RUNS/base_a6000_seed0_v1_rechecked
    [ -f "${E}_rechecked/corrected_from.json" ] || refuse "no corrected copy of $EVALDIR: run MODE=apply first"
    ls "$BASE"/score_V1_*.jsonl.gz >/dev/null 2>&1 || refuse "no corrected A6000 base copy at $BASE"
    SYNC=$(tr '\n' ' ' < .sync_commit | sed 's/ *$//')
    export ARMTEXT SYNC
    tmp=$(mktemp -d "${TMPDIR:-/tmp}/sa-run-recheck.XXXXXX")
    trap 'rm -f "$tmp"/*.json "$tmp/log"; rmdir "$tmp"' EXIT
    # the report prints the run's statistics: keep only its warnings, and all of it if it fails
    report() {
      python scripts/checkpoint_report.py --base "$BASE" --ckpt "${E}_rechecked" --fmt V1 --reward-key pc \
        --strata-from "$RUNS/base_h200_seed1000_v1_rechecked2" "$@" > "$tmp/log" 2>&1 || { cat "$tmp/log"; return 1; }
      grep WARNING "$tmp/log" || true
    }
    have() { if [ -e "$1" ]; then echo "$1 exists: left as it is"; return 0; fi; return 1; }
    out=research/$STEM-pc-rechecked.json
    if ! have "$out"; then      # written only once it is labelled, so a killed job leaves nothing that a rerun would keep
      report --out "$tmp/main.json"
      python3 - "$tmp/main.json" "$out" <<'PY'
import json, os, sys
src, out = sys.argv[1:]
d = json.load(open(src))
d["label"] = os.environ["ARMTEXT"]
d["report_sync_commit"] = os.environ["SYNC"]
with open(out, "x") as f:
    f.write(json.dumps(d, indent=1))
print(f"wrote {out}")
PY
    fi
    python3 - third_party/rlvr-leaky-suite/frozen_splits/split.json frozen/split_lowcomp.json "$tmp/split_other.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
low = set(json.load(open(sys.argv[2]))["train_ids"])
s["train_ids"] = [t for t in s["train_ids"] if t not in low]
open(sys.argv[3], "w").write(json.dumps(s))
PY
    for spec in "lowcomp76:frozen/split_lowcomp.json" "othertrain:$tmp/split_other.json"; do
      label=${spec%%:*}; split=${spec#*:}
      out=research/$STEM-$label-pc-rechecked.json
      if have "$out"; then continue; fi
      report --split-file "$split" --out "$tmp/$label.json"
      python3 - "$tmp/$label.json" "$out" "$label" <<'PY'
import json, os, sys
src, out, label = sys.argv[1:]
r = json.load(open(src))
g = r.pop("groups")["train"]
what = {"lowcomp76": "the 76 frozen training tasks in the base's never and low strata (frozen/split_lowcomp.json)",
        "othertrain": "the other frozen training tasks (not in frozen/split_lowcomp.json)"}[label]
r = {**r, "label": os.environ["ARMTEXT"], "report_sync_commit": os.environ["SYNC"], "tasks_read": what, "group": g}
with open(out, "x") as f:
    f.write(json.dumps(r, indent=1))
print(f"wrote {out}")
PY
    done ;;
  *) echo "MODE must be shard, apply or report, not $MODE" >&2; exit 2 ;;
esac
