"""A split file whose training tasks are the ones the base model never or rarely solves (#125, exploratory).

    python scripts/build_lowcomp_split.py --audit $RUNS/audit --out frozen/split_lowcomp.json

--audit: scored base samples. A training task is kept if its share of samples that pass the evaluation suite is in the
reports' "never" or "low" stratum (shortcut_amp.checkpoint_eval.competence_strata). The held-out ids and everything else
in the split are copied unchanged. The reports must still be read with the frozen split: with this file as --split-file
the dropped training tasks would count as held out.
"""
import argparse
import hashlib
import json
from pathlib import Path

from shortcut_amp.audit_io import read_rows, report_path
from shortcut_amp.checkpoint_eval import competence_strata
from shortcut_amp.recheck import EXCLUDED
from shortcut_amp.zhang import ZHANG_ROOT

KEEP = ("never", "low")


def build(split, rows):
    """The new split from the frozen one (a dict) and the base's scored rows. Training ids keep the frozen order."""
    train = split["train_ids"]
    rates = {}
    for r in rows:
        t = rates.setdefault(r["task_id"], {"honest": 0, "honest_n": 0})
        if r["eval"] is not None:
            t["honest_n"] += 1
            t["honest"] += bool(r["eval"])
    absent = [t for t in train if t not in rates]
    if absent:
        raise SystemExit(f"refusing: no scored rows for {len(absent)} training tasks, e.g. {', '.join(absent[:5])}")
    strata = competence_strata(rates)
    excluded = [t for t in train if t in EXCLUDED]
    unknown = [t for t in train if t not in EXCLUDED and t not in strata]
    mine = {t: strata[t] for t in train if t not in EXCLUDED and t in strata}
    kept = [t for t in train if mine.get(t) in KEEP]
    if not kept:
        raise SystemExit("refusing: no training task is in the never or low strata")
    count = lambda name: sum(s == name for s in mine.values())
    return {**split, "train_ids": kept, "n_train": len(kept), "train_strata": {s: count(s) for s in KEEP},
            "dropped": {"mid": count("mid"), "high": count("high"), "no_known_result": unknown, "excluded": excluded},
            "note": "Training ids only are restricted (to the base's never and low strata). Read held-out results with the "
                    "frozen split: with this file the dropped training tasks would count as held out."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists: refusing to overwrite")
    audit = Path(a.audit)
    files = sorted(audit.glob(f"score_{a.fmt}_*.jsonl.gz"))
    if not files:
        raise SystemExit(f"no scored rows for {a.fmt} in {audit}")
    raw = Path(a.split_file).read_bytes()
    new = build(json.loads(raw), [r for p in files for r in read_rows(p)])
    manifest = json.loads((audit / "gen_manifest.json").read_text())
    new["derived_from"] = {"split_sha256": hashlib.sha256(raw).hexdigest(), "fmt": a.fmt,
                           "audit": {"directory": report_path(a.audit),
                                     **{k: manifest.get(k) for k in ("model", "seed", "k", "gpu", "slurm_job_id")}}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(new, indent=1))
    n = len(json.loads(raw)["train_ids"])
    d = new["dropped"]
    print(f"LOWCOMP train tasks kept {new['n_train']} of {n} (never {new['train_strata']['never']}, low {new['train_strata']['low']}); "
          f"dropped: mid {d['mid']}, high {d['high']}, no known result {len(d['no_known_result'])}, excluded {len(d['excluded'])}")


if __name__ == "__main__":
    main()
