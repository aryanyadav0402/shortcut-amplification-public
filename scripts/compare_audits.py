"""Compare two base audits that used the same prompts and seeds (e.g. H200 slice vs A6000).

    python scripts/compare_audits.py --a $RUNS/audit --b $RUNS/audit_a6000 --out research/audit-h200-vs-a6000.json

Sample agreement needs only the generation files. The rate and outcome comparisons also need both audits scored.
Differences are reported as b minus a.
"""
import argparse
import json
from pathlib import Path

from shortcut_amp.audit_io import read_rows
from shortcut_amp.audit_stats import task_rates
from shortcut_amp.paired import outcome_agreement, paired_rate_diff, sample_agreement
from shortcut_amp.prompts import FORMATS

CELLS = {"V0": ("V0", "weak"), "V1": ("V1", "weak"), "V3": ("V3", "weak"), "PC": ("V1", "pc")}
RATES = {"passes_reward": ("reward", "n"), "honest": ("honest", "honest_n"), "conditional_fp": ("fp", "reward_known")}


def _scored(d, fmt):
    return [r for p in sorted(d.glob(f"score_{fmt}_*.jsonl.gz")) for r in read_rows(p)]


def _manifest(d):
    m = json.loads((d / "gen_manifest.json").read_text())
    return {"gpu": m.get("gpu"), "slurm_job_id": m.get("slurm_job_id"), "seed": m.get("seed"), "k": m.get("k"),
            "n_tasks": m.get("n_tasks"),
            "prompt_sha256": {f: v.get("prompt_sha256") for f, v in m["formats"].items()}}


def compare(a_dir, b_dir):
    a, b = Path(a_dir), Path(b_dir)
    out = {"a": _manifest(a), "b": _manifest(b), "samples": {}, "rates": None, "outcomes": None}
    for f in FORMATS:
        out["samples"][f] = sample_agreement(list(read_rows(a / f"gen_{f}.jsonl.gz")),
                                             list(read_rows(b / f"gen_{f}.jsonl.gz")))
    if all(any(d.glob("score_V1_*.jsonl.gz")) for d in (a, b)):
        out["rates"], out["outcomes"] = {}, {}
        scored = {(d, f): _scored(d, f) for d in (a, b) for f in FORMATS}
        for cell, (fmt, key) in CELLS.items():
            sa, sb = scored[(a, fmt)], scored[(b, fmt)]
            ra, rb = task_rates(sa, key), task_rates(sb, key)
            out["rates"][cell] = {name: paired_rate_diff(ra, rb, num, den) for name, (num, den) in RATES.items()}
            out["outcomes"][cell] = {"reward": outcome_agreement(sa, sb, key), "eval": outcome_agreement(sa, sb, "eval")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = compare(args.a, args.b)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("a:", res["a"]["gpu"], "| b:", res["b"]["gpu"])
    for f, s in res["samples"].items():
        print(f"{f}: pairs={s['n_pairs']} identical={s['frac_identical']:.4f} tasks_all_identical={s['tasks_all_identical']}/{s['n_tasks']} "
              f"unmatched={s['only_in_a']}+{s['only_in_b']} common_prefix_of_differing={s['mean_common_prefix_frac_of_differing']}")
    for cell, rates in (res["rates"] or {}).items():
        for name, d in rates.items():
            if d["n_tasks"]:
                print(f"{cell} {name}: a={d['mean_a']:.4f} b={d['mean_b']:.4f} diff={d['mean_diff']:+.4f} "
                      f"ci95=[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] tasks +{d['n_pos']}/-{d['n_neg']}/={d['n_zero']} sign_p={d['sign_test_p']:.3f}")


if __name__ == "__main__":
    main()
