"""The two GPU-type sets of the CONFIRM study together (amendment #251 part 2; #253).

    python3 scripts/confirm_both.py --a6000 research/<a6000 analysis>.json --h200 research/<h200 analysis>.json --out research/<name>.json

Reads the outputs of `scripts/confirm_tests.py --set a6000` and `--set h200` and writes three things:
  - each set's T1 (primary in both sets);
  - "shown on both": T1 supported in each set (`claim_A_supported`: significant, and at least 4 of 6 collapsed with LP 0.003);
  - the pooled T1 (secondary): an exact test stratified by GPU type. Its statistic is the summed count of collapses in the
    LP 0.003 arms at LR 3e-6 over the two sets. Its null is the convolution of each set's hypergeometric distribution (the
    LP 0.003 arm's collapses, given that set's margins: its arm sizes and its total collapses). p is one-sided,
    P(sum >= observed). A set with no collapse in either arm, or with every run collapsed, contributes nothing: its
    distribution is a single point. It is computed only when both sets' T1 runs are all in (or declared missing);
    otherwise it says which set is incomplete. A set that is not done is reported incomplete, never dropped.
Pure Python, no packages. Never writes over --out.
"""
import argparse
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05


def hypergeometric(a, n1, b, n2):
    """{x: probability} of x collapses among the n1 runs of the first arm, given a + b collapses among n1 + n2 runs, as
    exact fractions."""
    k, n = a + b, n1 + n2
    total = math.comb(n, n1)
    return {x: Fraction(math.comb(k, x) * math.comb(n - k, n1 - x), total) for x in range(max(0, k - n2), min(k, n1) + 1)}


def convolve(dists):
    out = {0: Fraction(1)}
    for d in dists:
        nxt = {}
        for x, p in out.items():
            for y, q in d.items():
                nxt[x + y] = nxt.get(x + y, Fraction(0)) + p * q
        out = nxt
    return out


def pooled_test(t1s):
    """The stratified exact test from each set's T1 (as confirm_tests.py writes it, status done)."""
    counts = [t["collapsed"] for t in t1s]
    firsts = [c["LP 0.003"] for c in counts]
    seconds = [c["LP 0"] for c in counts]
    observed = sum(a for a, _ in firsts)
    null = convolve([hypergeometric(a, n1, b, n2) for (a, n1), (b, n2) in zip(firsts, seconds)])
    p = sum(q for x, q in null.items() if x >= observed)
    return {"status": "done", "role": "secondary, uncorrected",
            "test": "one-sided exact test stratified by GPU type: the summed LP 0.003 collapse count at LR 3e-6, null the "
                    "convolution of each set's hypergeometric distribution under its margins (alpha 0.05)",
            "statistic": observed, "collapsed_per_set": counts, "p_one_sided": float(p), "significant": float(p) < ALPHA,
            "support_of_the_null": [min(null), max(null)]}


def combine(sets):
    """`sets` maps "a6000" and "h200" to their confirm_tests.py outputs."""
    t1 = {name: out["tests"]["T1"] for name, out in sets.items()}
    waiting = {name: t["waiting_for"] for name, t in t1.items() if t["status"] != "done"}
    if waiting:
        shown = {"status": "incomplete", "role": "primary in each set", "incomplete_sets": sorted(waiting), "waiting_for": waiting}
        pooled = {"status": "incomplete", "role": "secondary, uncorrected", "incomplete_sets": sorted(waiting),
                  "waiting_for": waiting}
    else:
        supported = {name: bool(t["claim_A_supported"]) for name, t in t1.items()}
        shown = {"status": "done", "role": "primary in each set", "supported_in": supported, "shown_on_both": all(supported.values())}
        pooled = pooled_test([t1["a6000"], t1["h200"]])
    return {"T1_by_set": t1, "shown_on_both": shown, "pooled_T1": pooled}


def _commit():
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()
        return [git("rev-parse", "HEAD")] + (["dirty"] if git("status", "--porcelain", "--untracked-files=no") else [])
    except (OSError, subprocess.CalledProcessError):
        return None


def _shown(arg):
    home = str(Path.home())
    return arg.replace(home, "~") if home != "/" else arg


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--a6000", required=True, help="the output of confirm_tests.py --set a6000")
    ap.add_argument("--h200", required=True, help="the output of confirm_tests.py --set h200")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    sets = {}
    for name in ("a6000", "h200"):
        path = Path(getattr(a, name))
        if not path.exists():
            raise SystemExit(f"no {path.name}: run confirm_tests.py --set {name} first")
        sets[name] = json.loads(path.read_text())
        if sets[name].get("set") != name:
            raise SystemExit(f"{path.name} is the output of the {sets[name].get('set')!r} set, not {name!r}")
    report = {"label": "CONFIRM, both sets (amendment #251 part 2)",
              "command": "python scripts/confirm_both.py " + " ".join(_shown(x) for x in argv), "code_commit": _commit(),
              **combine(sets)}
    for name, t in report["T1_by_set"].items():
        print(f"T1 {name}: " + (f"{t['collapsed']} p={t['p_one_sided']:.4g} supported={t['claim_A_supported']}" if t["status"] == "done"
                               else f"incomplete, waiting for {len(t['waiting_for'])} runs"))
    s, p = report["shown_on_both"], report["pooled_T1"]
    print("shown on both: " + (str(s["shown_on_both"]) if s["status"] == "done" else f"incomplete ({', '.join(s['incomplete_sets'])})"))
    print("pooled T1: " + (f"statistic={p['statistic']} p={p['p_one_sided']:.4g}" if p["status"] == "done"
                           else f"incomplete ({', '.join(p['incomplete_sets'])})"))
    out.write_text(json.dumps(report, indent=1, allow_nan=False))
    print(f"wrote {_shown(str(out))}")


if __name__ == "__main__":
    main()
