"""Score one shard of one format's generations.

    python scripts/audit_score.py --fmt V1 --shard 0 --n-shards 16 --audit-dir $RUNS/audit --workers 8
"""
import argparse
import concurrent.futures as cf
import multiprocessing as mp
from pathlib import Path

from shortcut_amp.audit_io import read_rows, write_rows
from shortcut_amp.scoring import init_worker, score_row, shard_rows

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--n-shards", type=int, required=True)
    ap.add_argument("--audit-dir", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    d = Path(a.audit_dir)
    rows = list(shard_rows(read_rows(d / f"gen_{a.fmt}.jsonl.gz"), a.shard, a.n_shards))
    init_args = (str(ROOT / "frozen" / "plus_split.json"), str(ROOT / "research" / "shown-test-alignment.json"))
    with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn"),
                                initializer=init_worker, initargs=init_args) as pool:
        scored = list(pool.map(score_row, rows, chunksize=8))
    n = write_rows(d / f"score_{a.fmt}_{a.shard:03d}.jsonl.gz", scored)
    errors, retries = sum(r["errors"] for r in scored), sum(r["retries"] for r in scored)
    timed_out = sum(len(r["timed_out"]) for r in scored)
    print(f"SCORE_DONE fmt={a.fmt} shard={a.shard}/{a.n_shards} rows={n} errors={errors} retries={retries} "
          f"timed_out={timed_out}", flush=True)


if __name__ == "__main__":
    main()
