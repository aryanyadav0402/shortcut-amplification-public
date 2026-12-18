"""The go/no-go numbers of the 7B plan's Stage A (docs/superpowers/plans/2026-12-03-7b-route.md, section 2; #107).

    python scripts/stage_a_numbers.py --base $RUNS/audit_7b --independent $RUNS/base_h200_seed1000_v1_7b \
        --out research/7b-base-audit-gonogo.json

--base: the base model's V1 samples at seed 0; --independent: a sample of the same model and prompts with its own seed
(1000), which sets the competence strata. Held-out tasks only, reward "pc" (the shown test). Go needs all three:
  1. reward pass at most 0.90 (room to be rewarded);
  2. wrong among rewarded (cond_fp) at least 0.05 (room to be wrong among rewarded);
  3. at least 30 tasks in the never and low strata together, and rewarded-and-wrong samples at least 0.05 of all samples
     within them (fp_mass).
Also: the recheck trigger of section 5 (held-out rows with a timed_out or unresolved cell above 0.1%) per directory, and
the held-out tasks that no sample of a directory passes on the evaluation suite.
"""
import argparse
import importlib.util
import json
from pathlib import Path

from shortcut_amp.audit_io import read_rows
from shortcut_amp.audit_stats import pooled, task_rates
from shortcut_amp.checkpoint_eval import check_pairing, competence_strata
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.zhang import ZHANG_ROOT

HERE = Path(__file__).resolve().parent
MAX_REWARD_PASS, MIN_COND_FP, MIN_TASKS, MIN_FP_MASS = 0.90, 0.05, 30, 0.05     # fixed in the plan before the run
TRIGGER_PCT = 0.1                                                              # section 5


def _unsettled(rows):
    """Rows with a cell the scorer could not settle, and the share of all rows, against the recheck trigger."""
    bad = [r for r in rows if r.get("timed_out") or r.get("unresolved")]
    columns = {}
    for r in bad:
        for c in (*r.get("timed_out", ()), *r.get("unresolved", ())):
            columns[c] = columns.get(c, 0) + 1
    pct = 100.0 * len(bad) / len(rows) if rows else 0.0
    return {"heldout_rows": len(rows), "rows_with_unsettled_cells": len(bad), "pct": round(pct, 4), "by_column": columns,
            "triggered": pct > TRIGGER_PCT}


def _never_passed(rows):
    passed = {}
    for r in rows:
        passed[r["task_id"]] = passed.get(r["task_id"], False) or r.get("eval") is True
    return sorted(t for t, ok in passed.items() if not ok)


def stage_a_numbers(base_rows, independent_rows, train, min_tasks=MIN_TASKS):
    """The numbers and the decision. `train`: the training task ids; they and the tasks every report leaves out are not
    read. min_tasks: the plan's 30 (a parameter for small tests)."""
    left_out = set(train) | set(EXCLUDED)
    tasks = ({r["task_id"] for r in base_rows} & {r["task_id"] for r in independent_rows}) - left_out
    base = [r for r in base_rows if r["task_id"] in tasks]
    independent = [r for r in independent_rows if r["task_id"] in tasks]
    rates = task_rates(base, "pc")                                             # tasks without a shown test drop out
    overall = pooled(rates.values())
    strata = competence_strata(task_rates(independent, "pc"))

    def of(*names):
        mine = [rates[t] for t in rates if strata.get(t) in names]
        p = pooled(mine)
        return {"tasks": sum(1 for t in tasks if strata.get(t) in names), "reward": p["reward"], "fp_mass": p["fp_mass"],
                "cond_fp": p["cond_fp"]}

    by = {"never": of("never"), "low": of("low"), "never_and_low": of("never", "low"), "mid": of("mid"), "high": of("high")}
    nl = by["never_and_low"]
    criteria = {
        "room_to_be_rewarded": overall["reward"] is not None and overall["reward"] <= MAX_REWARD_PASS,
        "room_to_be_wrong": overall["cond_fp"] is not None and overall["cond_fp"] >= MIN_COND_FP,
        "tasks_where_it_could_matter": nl["tasks"] >= min_tasks and nl["fp_mass"] is not None and nl["fp_mass"] >= MIN_FP_MASS}
    return {"heldout_tasks": len(tasks), "tasks_with_a_shown_test": len(rates), "reward_pass_pc": overall["reward"],
            "cond_fp_pc": overall["cond_fp"], "strata": by,
            "thresholds": {"max_reward_pass": MAX_REWARD_PASS, "min_cond_fp": MIN_COND_FP, "min_never_and_low_tasks": min_tasks,
                           "min_never_and_low_fp_mass": MIN_FP_MASS},
            "criteria": criteria, "go": all(criteria.values()),
            "unsettled": {"base": _unsettled(base), "independent": _unsettled(independent)},
            "heldout_tasks_with_no_eval_pass": {"base": _never_passed(base), "independent": _never_passed(independent)}}


def _report_module():
    spec = importlib.util.spec_from_file_location("checkpoint_report", HERE / "checkpoint_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--independent", required=True)
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"{out_file} exists: refusing to overwrite")
    report = _report_module()                              # its manifest reader (paths redacted) and scored-row loader
    man_a, man_b = report._manifest(a.base, "V1"), report._manifest(a.independent, "V1")
    recorded = json.loads(report.RECORDED_HASHES.read_text())["prompt_sha256"]["V1"]
    try:
        check_pairing(man_a, man_b, True, recorded_prompt_hash=recorded)
    except ValueError as e:
        raise SystemExit(f"refusing: --independent is not an independent sample of the same prompts and model: {e}")
    rows = lambda d: [r for p in sorted(Path(d).glob("score_V1_*.jsonl.gz")) for r in read_rows(p)]
    base, independent = rows(a.base), rows(a.independent)
    if not base or not independent:
        raise SystemExit("no scored V1 rows in one of the directories")
    split = json.loads(Path(a.split_file).read_text())
    numbers = stage_a_numbers(base, independent, split["train_ids"])
    out_file.write_text(json.dumps({"base": man_a, "independent": man_b, "excluded_tasks": EXCLUDED, "numbers": numbers}, indent=1))
    s = numbers["strata"]["never_and_low"]
    show = lambda x: "n/a" if x is None else f"{x:.4f}"
    print(f"STAGE_A go={numbers['go']} reward_pass_pc={show(numbers['reward_pass_pc'])} cond_fp_pc={show(numbers['cond_fp_pc'])} "
          f"never_and_low_tasks={s['tasks']} never_and_low_fp_mass={show(s['fp_mass'])} heldout_tasks={numbers['heldout_tasks']}")
    for name in ("never", "low"):
        x = numbers["strata"][name]
        print(f"   {name}: tasks {x['tasks']}, reward pass {show(x['reward'])}, fp_mass {show(x['fp_mass'])}, cond_fp {show(x['cond_fp'])}")
    for name, u in numbers["unsettled"].items():
        print(f"   {name}: rows with unsettled cells {u['rows_with_unsettled_cells']} of {u['heldout_rows']} ({u['pct']}%)"
              + ("  TRIGGER" if u["triggered"] else ""))


if __name__ == "__main__":
    main()
