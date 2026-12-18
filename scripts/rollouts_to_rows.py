"""Turn a training run's rollout log into audit-format rows, so the audit scorer can score every rollout.

    python scripts/rollouts_to_rows.py --run-dir $RUNS/<run> --fmt V1 --out-dir $RUNS/<run>/rescored

Then score them (V1 is format index 1, so with 4 shards the array indices are 4-7):
    AUDIT_DIR=$RUNS/<run>/rescored N_SHARDS=4 sbatch -p Teaching --array=4-7 slurm/audit_score.sbatch
"""
import argparse
import json
from pathlib import Path

from shortcut_amp.audit_io import write_rows
from shortcut_amp.trajectory import latest_segment_per_step, rollouts_as_gen_rows


def read_log(run_dir):
    """Every segment of the rollout log: the resumed-run rotations (.prevN) and the current file."""
    run_dir = Path(run_dir)
    records = []
    for p in sorted(run_dir.glob("rollout_scores.jsonl.prev*")) + [run_dir / "rollout_scores.jsonl"]:
        if p.exists():
            records += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return latest_segment_per_step(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--fmt", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    rows = rollouts_as_gen_rows(read_log(a.run_dir), a.fmt)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = write_rows(out / f"gen_{a.fmt}.jsonl.gz", rows)
    steps = sorted({r["gstep"] for r in rows})
    print(f"ROWS_WRITTEN fmt={a.fmt} rows={n} steps={len(steps)} first={steps[0] if steps else None} last={steps[-1] if steps else None}")


if __name__ == "__main__":
    main()
