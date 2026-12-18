"""Compare two scorings of the same samples cell by cell (#75).

    python scripts/score_agreement.py --a $RUNS/<new scoring> --b $RUNS/<corrected copy> --fmt V1 --out research/<name>.json

`a` is a scoring by the current scorer, `b` an earlier one, usually a corrected copy made by
scripts/recheck_false.py --write-corrected, whose corrected_from.json names the cells it never settled. A difference in a
cell that either side could not settle is counted apart; the rest are listed.
"""
import argparse
import json
from pathlib import Path

from shortcut_amp.audit_io import read_rows, report_path
from shortcut_amp.audit_stats import unsettled_counts
from shortcut_amp.recheck import column_agreement


def _rows(d, fmt):
    files = sorted(d.glob(f"score_{fmt}_*.jsonl.gz"))
    if not files:
        raise SystemExit(f"no scored rows for {fmt} in {d}")
    return [r for p in files for r in read_rows(p)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    a_dir, b_dir = Path(args.a), Path(args.b)
    out_file = Path(args.out)
    if out_file.exists():
        raise SystemExit(f"{out_file} exists: refusing to overwrite")
    a, b = _rows(a_dir, args.fmt), _rows(b_dir, args.fmt)
    record = b_dir / "corrected_from.json"
    cells = json.loads(record.read_text())["unresolved_cells"] if record.exists() else []
    unsettled = {(c["task_id"], c["k_idx"], c["column"]) for c in cells}
    try:
        res = column_agreement(a, b, unsettled)
    except ValueError as e:
        raise SystemExit(f"refusing to compare: {e}")
    res = {"a": report_path(a_dir), "b": report_path(b_dir), "fmt": args.fmt, "a_unsettled": unsettled_counts(a),
           "b_unsettled_cells": len(unsettled), **res}
    out_file.write_text(json.dumps(res, indent=1))
    for c, s in res["columns"].items():
        print(f"{c}: " + " ".join(f"{k}={v}" for k, v in s.items()))
    print(f"AGREEMENT rows={res['rows']} settled_differences={len(res['settled_differences'])}")


if __name__ == "__main__":
    main()
