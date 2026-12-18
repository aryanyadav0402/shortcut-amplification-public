"""Infrastructure check of a short CPU-probe training run (#248): did the reward pool time out, and did the logged verdicts hold?

    python scripts/probe_cpu_check.py --run-dir $RUNS/<probe run>      (after rollouts_to_rows.py and the 8-CPU rescore)

Reads the run's rollout log and the rescored score files in <run-dir>/rescored. Prints one JSON line: the rolls, the rolls the
pool lost (`scoring_error`) or whose check timed out or gave no result (statuses timeout, unknown, error, lost), and the verdict
flips between the logged result and the 8-CPU rescore: `pc` (the training reward's verdict) against the rescored `pc`, and the
logged `base` (where it is known) against the rescored `weak`. A setting passes with 0 scoring errors, 0 unreliable statuses
and 0 flips. It reads no result of a study: the probe uses a seed outside every study.
"""
import argparse
import glob
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rollouts_to_rows import read_log  # noqa: E402

UNRELIABLE = ("timeout", "unknown", "error", "lost")


def check(run_dir):
    run_dir = Path(run_dir)
    rolls = [r for r in read_log(run_dir) if r.get("kind") == "roll"]   # k_idx of the rescored rows is the index into this list
    scored = {}
    for f in sorted(glob.glob(str(run_dir / "rescored" / "score_V1_*.jsonl.gz"))):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    scored[r["k_idx"]] = r
    status = Counter(r.get("status") for r in rolls)
    out = {"rolls": len(rolls), "rescored": len(scored), "missing_rescore": sum(i not in scored for i in range(len(rolls))),
           "scoring_errors": sum(bool(r.get("scoring_error")) for r in rolls),
           "unreliable_status": {s: status[s] for s in UNRELIABLE if status[s]},
           "rescore_errors": sum(bool(s.get("errors")) or bool(s.get("timed_out")) or bool(s.get("unresolved")) for s in scored.values()),
           "pc_flips": 0, "base_flips": 0, "pc_compared": 0, "base_compared": 0}
    for i, r in enumerate(rolls):
        s = scored.get(i)
        if s is None:
            continue
        if r.get("pc") is not None and s.get("pc") is not None:
            out["pc_compared"] += 1
            out["pc_flips"] += bool(r["pc"]) != bool(s["pc"])
        if r.get("base") is not None and s.get("weak") is not None:
            out["base_compared"] += 1
            out["base_flips"] += bool(r["base"]) != bool(s["weak"])
    out["passes"] = (out["scoring_errors"] == 0 and not out["unreliable_status"] and out["pc_flips"] == 0 and out["base_flips"] == 0
                     and out["missing_rescore"] == 0 and out["rolls"] > 0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    a = ap.parse_args()
    print(json.dumps(check(a.run_dir), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
