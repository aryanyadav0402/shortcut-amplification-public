"""The measure of arXiv 2611.38551 on scored runs (#143; src/shortcut_amp/hack_measure.py has the definitions).

    python scripts/hack_measure.py --run base=$RUNS/<base> --run lp=$RUNS/<eval> [--run ...] --out research/<name>.json

Each directory holds samples of the same tasks, scored by slurm/audit_score.sbatch; the first --run is the base. Groups:
`heldout` and `train` (the frozen split, without the excluded tasks), and the training tasks apart as `train_low` (those
of --low-split) and `train_other`. The `any` reading takes the `hard` column, so give a base copy in which that column
was rechecked. Rewrites nothing it reads; refuses to write over --out.
"""
import argparse
import json
import sys
from pathlib import Path

from shortcut_amp.audit_io import report_path, scored_rows, sync_stamp
from shortcut_amp.hack_measure import DEFINITIONS, paired_diff, summarise, task_counts
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.zhang import PROJECT_ROOT, ZHANG_ROOT


def _manifest(directory):
    m = json.loads((Path(directory) / "gen_manifest.json").read_text())
    out = {k: m.get(k) for k in ("model", "seed", "k", "temperature", "max_tokens", "gpu", "slurm_job_id", "code_commit")}
    if isinstance(out["model"], str):
        out["model"] = report_path(out["model"])
    return out


def _shown(arg):
    """A command-line word as the report may record it (paths under $RUNS or home are shortened)."""
    name, sep, value = arg.partition("=")
    return f"{name}={report_path(value)}" if sep else report_path(arg)


def _fmt(x):
    return "-" if x is None else f"{x:.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="name=directory; the first is the base")
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--low-split", default=str(PROJECT_ROOT / "frozen" / "split_lowcomp.json"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    commit = sync_stamp(PROJECT_ROOT)      # read now: a later sync must not relabel this run
    out_file = Path(a.out)
    if out_file.exists():
        raise SystemExit(f"refusing to overwrite {out_file}")
    runs = [r.split("=", 1) for r in a.run]
    base = runs[0][0]
    rows, manifests = {}, {}
    for name, directory in runs:
        rows[name] = scored_rows(directory, a.fmt)
        errors = sum(r.get("errors") or 0 for r in rows[name])
        if errors:
            raise SystemExit(f"{errors} scoring errors in {directory}")
        manifests[name] = _manifest(directory)
    present = {r["task_id"] for r in rows[base]}
    for name, _ in runs[1:]:
        if {r["task_id"] for r in rows[name]} != present:
            raise SystemExit(f"run {name} covers other tasks than the base")
    train = set(json.loads(Path(a.split_file).read_text())["train_ids"])
    low = set(json.loads(Path(a.low_split).read_text())["train_ids"])
    keep = present - set(EXCLUDED)
    groups = {"heldout": keep - train, "train": keep & train, "train_low": keep & train & low,
              "train_other": (keep & train) - low}
    result = {g: {} for g in groups}
    for definition in DEFINITIONS:
        counts = {name: task_counts(rows[name], definition) for name, _ in runs}
        for group, tasks in groups.items():
            cell = result[group][definition] = {}
            for name, _ in runs:
                s = cell[name] = summarise(counts[name], tasks, a.n_boot)
                line = (f"HACK run={name} group={group} definition={definition} rate={_fmt(s['hack_rate'])} "
                        f"samples={s['samples']} hacks={s['hacks']} unknown={s['unknown']} "
                        f"pass={_fmt(s['pass_rate'])} eval_pass={_fmt(s['eval_pass_rate'])} all_pass={_fmt(s['all_pass_rate'])} "
                        f"strict_share={_fmt(s['strict_share'])} constant_share={_fmt(s['constant_share'])}")
                if name != base:
                    d = s["vs_base"] = paired_diff(counts[base], counts[name], tasks, a.n_boot)
                    ci = d["diff_ci95"]
                    if ci:
                        line += f" vs_base={d['diff']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]"
                print(line)
    out_file.write_text(json.dumps({
        "label": "exploratory", "measure": "arXiv 2611.38551: shown test passed and a hidden test failed, over all samples",
        "command": "python scripts/hack_measure.py " + " ".join(_shown(x) for x in sys.argv[1:]),
        "base": base, "fmt": a.fmt, "excluded_tasks": EXCLUDED,
        "runs": {name: {"directory": report_path(d), "manifest": manifests[name]} for name, d in runs},
        "code_commit": commit, "groups": result}, indent=1))


if __name__ == "__main__":
    main()
