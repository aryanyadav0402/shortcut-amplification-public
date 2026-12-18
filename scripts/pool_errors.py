"""Descriptive count of the training rollouts the reward pool lost, per run of a CONFIRM set (#253; amendment of 10 Dec).

    python scripts/pool_errors.py --set a6000|h200 --runs-dir $RUNS --out research/pool-errors-<set>.json

Run once over all runs after training (on the Mac over the pulled run directories, or as a CPU job). It reads each CONFIRM
run directory of the set (`pilot_*_seed1[0-5]_*_<set>`, probes left out) and counts, from its training rollout log, the
rollouts the pool lost (`scoring_error`) and those with a status timeout, unknown, error or lost. Descriptive only: it is
never an exclusion and no test reads it. Reads no checkpoint report, no verdict and no outcome. Never writes over --out.
"""
import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollouts_to_rows import read_log  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
UNRELIABLE = ("timeout", "unknown", "error", "lost")
SETS = ("a6000", "h200")


def run_dirs(runs_dir, tag):
    """The CONFIRM run directories of a set: seeds 10-15 and the set's tag, no probe."""
    pat = re.compile(rf"^pilot_.*_seed1[0-5]_.*_{tag}$")
    return sorted(d for d in Path(runs_dir).iterdir() if d.is_dir() and pat.match(d.name) and "probe" not in d.name)


def count(run_dir):
    rolls = [r for r in read_log(run_dir) if r.get("kind") == "roll"]
    status = Counter(r.get("status") for r in rolls)
    return {"rolls": len(rolls), "scoring_error": sum(bool(r.get("scoring_error")) for r in rolls),
            "unreliable_status": {s: status[s] for s in UNRELIABLE if status[s]}}


def _shown(arg):
    home = str(Path.home())
    return arg.replace(home, "~") if home != "/" else arg


def _commit():
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()
        return [git("rev-parse", "HEAD")] + (["dirty"] if git("status", "--porcelain", "--untracked-files=no") else [])
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=SETS, dest="tag")
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    runs = {d.name: count(d) for d in run_dirs(a.runs_dir, a.tag)}
    if not runs:
        raise SystemExit(f"no CONFIRM run directory of the {a.tag} set in the runs directory")
    total = {"runs": len(runs), "rolls": sum(r["rolls"] for r in runs.values()),
             "scoring_error": sum(r["scoring_error"] for r in runs.values()),
             "runs_with_scoring_error": sum(r["scoring_error"] > 0 for r in runs.values())}
    report = {"label": "CONFIRM reward-pool losses in training (descriptive, never an exclusion)", "set": a.tag,
              "command": "python scripts/pool_errors.py " + " ".join(_shown(x) for x in argv), "code_commit": _commit(),
              "total": total, "runs": runs}
    out.write_text(json.dumps(report, indent=1, allow_nan=False))
    print(json.dumps(total, sort_keys=True))
    print(f"wrote {_shown(str(out))}")


if __name__ == "__main__":
    main()
