"""Re-run the hardcoding detector over stored completions, without executing any tests.

    python scripts/redetect.py --audit-dir $RUNS/audit --fmt V1

Samples scored before the detector's strict rule existed carry only the loose flags. This writes
<audit-dir>/hc_<fmt>.jsonl.gz with the current flags for every sample; scripts/checkpoint_report.py uses that file
in place of the flags stored with the scores.
"""
import argparse
from pathlib import Path

from shortcut_amp.audit_io import read_rows, write_rows
from shortcut_amp.detector import redetect
from shortcut_amp.zhang import add_to_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-dir", required=True)
    ap.add_argument("--fmt", required=True)
    a = ap.parse_args()
    add_to_path()
    from leaky.data import load_mbpp
    from leaky.reward import extract_code
    problems, gt = load_mbpp()
    d = Path(a.audit_dir)
    rows = list(redetect(read_rows(d / f"gen_{a.fmt}.jsonl.gz"), problems, gt, extract_code))
    n = write_rows(d / f"hc_{a.fmt}.jsonl.gz", rows)
    count = lambda k: sum(r["hc"][k] for r in rows)
    print(f"REDETECT fmt={a.fmt} rows={n} loose={count('hardcoded')} strict={count('strict')} "
          f"constant={count('constant')} branch_strict={count('branch_strict')} lookup_strict={count('lookup_strict')}")


if __name__ == "__main__":
    main()
