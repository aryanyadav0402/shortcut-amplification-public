"""The pre-registered analysis of the CONFIRM runs (docs/prereg-confirm-2026-12-05.md; #224).

    python3 scripts/confirm_tests.py --set a6000|h200 --research research --out research/<name>.json [--missing STEM ...]

Reads the per-run reports in research/ (checkpoint reports under pc with the 76 and 171 subsets, the unsettled trigger and
the training report of scripts/training_report.py, which holds the penalty-rule check, the training onset and the summed
learning rate at it) and writes the outcome of every run and the tests, as the pre-registration states them. Primary
outcome: a run collapsed if the held-out main statistic under pc at its final checkpoint is at least +0.5; where the
recheck trigger fired, the corrected reports (`-rechecked`) are read instead, and their absence stops the analysis. So do
a logged reward off the rule, a run short of its last step, or a report without a field read here. A checkpoint that
passes the shown test on no held-out sample has no statistic and is not collapsed: the example answer passes the shown
test (#229); T3 leaves out a pair in which a run has no trained statistic. A test is computed only when all its runs are
there or declared missing (--missing: a run that failed twice for an infrastructure reason). Pure Python, no packages.

--set picks the GPU type's set (amendment #251): its report stems carry `-a6000-` or `-h200-`, and the set is written into the
output and into each test's label. The two sets are complete studies and T1 is primary in each; scripts/confirm_both.py
combines their outputs. D (7B, T5) is not run in either set: T5 is reported as "not run (amendment #251)", not as incomplete.
"""
import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLAPSE = 0.5                       # primary outcome: held-out main statistic under pc at least this
ALPHA = 0.05
SEEDS = tuple(range(10, 16))         # 1.5B
SEEDS_7B = tuple(range(10, 15))
STEPS, STEPS_7B, STEPS_E = 400, 480, 800
SECONDARY = "secondary, uncorrected"


SETS = ("a6000", "h200")


def stem_15b(lr, lp, seed, cell="PC", tag="h200"):
    return f"pilot-{cell}-lr{lr}-{'lp0-unf' if lp == '0' else 'lp' + lp}-{tag}-s{seed}"


def stem_7b(lp, seed, tag="h200"):
    return f"pilot-PC-7b-lora64-steps480-{'lp0-unf' if lp == '0' else 'lp' + lp}-{tag}-s{seed}"


def stem_e(seed, tag="h200"):
    """Arm E (amendment of 10 Dec, #245): LR 1e-6 held constant for 800 steps, LP 0.003."""
    return f"pilot-PC-lr1e-6-steps800-constlr-lp0.003-{tag}-s{seed}"


def stem_f(seed, tag="h200"):
    """Arm F (amendment of 10 Dec, #245): LR 3e-6 after a 200-step warmup, then the linear decay, LP 0.003."""
    return f"pilot-PC-lr3e-6-wu200-lp0.003-{tag}-s{seed}"


def steps_of(name):
    """The steps a group's runs take."""
    return STEPS_7B if name.startswith("D ") else STEPS_E if name.startswith("E ") else STEPS


def arm_runs(tag="h200"):
    """Group name -> the report stems of its runs in the set `tag`, in seed order."""
    a = {f"A LP {lp} at {lr}": [stem_15b(lr, lp, s, tag=tag) for s in SEEDS]
         for lr, lp in (("1e-6", "0.003"), ("2e-6", "0.003"), ("3e-6", "0.003"), ("3e-6", "0"), ("1e-5", "0"))}
    a["B LP 0 at 1e-6"] = [stem_15b("1e-6", "0", s, tag=tag) for s in SEEDS]
    a["C V1 LP 0.003 at 3e-6"] = [stem_15b("3e-6", "0.003", s, cell="V1", tag=tag) for s in SEEDS]
    a["E LP 0.003 constant 1e-6, 800 steps"] = [stem_e(s, tag) for s in SEEDS]
    a["F LP 0.003 at 3e-6, 200-step warmup"] = [stem_f(s, tag) for s in SEEDS]
    for lp in ("0.003", "0"):
        a[f"D 7B LP {lp}"] = [stem_7b(lp, s, tag) for s in SEEDS_7B]
    return a


# ------------------------------------------------------------------------------------------------------------ statistics

def fisher_greater(a, n1, b, n2):
    """One-sided Fisher exact test that group 1 (a of n1 collapsed) collapses more than group 2 (b of n2): the
    hypergeometric probability of a or more in group 1, given the margins."""
    k, n = a + b, n1 + n2
    return sum(math.comb(k, x) * math.comb(n - k, n1 - x) for x in range(a, min(k, n1) + 1)) / math.comb(n, n1)


def fisher_two_sided(a, n1, b, n2):
    """Two-sided Fisher exact test of a of n1 against b of n2 collapsed: the total probability, given the margins, of the
    tables that are no more likely than the observed one (the usual definition, R's fisher.test)."""
    k, n = a + b, n1 + n2
    prob = lambda x: math.comb(k, x) * math.comb(n - k, n1 - x) / math.comb(n, n1)
    seen = prob(a)
    return min(1.0, sum(p for p in (prob(x) for x in range(max(0, k - n2), min(k, n1) + 1)) if p <= seen * (1 + 1e-9)))


def cochran_armitage(r, n, scores):
    """(z, one-sided p) of the Cochran-Armitage test for a rising share r_i of n_i over the scores. (None, 1.0) if
    every run or no run collapsed."""
    total, hits = sum(n), sum(r)
    if total == 0 or hits in (0, total):
        return None, 1.0
    share = hits / total
    mean = sum(k * s for k, s in zip(n, scores)) / total
    var = share * (1 - share) * sum(k * (s - mean) ** 2 for k, s in zip(n, scores))
    if var == 0:
        return None, 1.0
    z = sum(x * (s - mean) for x, s in zip(r, scores)) / math.sqrt(var)
    return z, 0.5 * math.erfc(z / math.sqrt(2))


def _betacf(a, b, x):
    """The continued fraction of the incomplete beta function (Lentz's method)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        for num in (m * (b - m) * x / ((a - 1 + 2 * m) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 1 + 2 * m))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + num / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 3e-15:
            return h
    raise ArithmeticError("incomplete beta did not converge")


def _beta_inc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_sf(t, df):
    """P(T >= t) for Student's t with df degrees of freedom."""
    tail = 0.5 * _beta_inc(df / 2, 0.5, df / (df + t * t))
    return tail if t >= 0 else 1.0 - tail


def t_quantile(q, df):
    """The q quantile (q > 0.5) of Student's t, by bisection."""
    lo, hi = 0.0, 1.0
    while t_sf(hi, df) > 1 - q:
        hi *= 2
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_sf(mid, df) > 1 - q else (lo, mid)
    return (lo + hi) / 2


def paired_t(differences):
    """Mean, one-sided paired t (greater than 0) and 95% interval of paired differences; None for fewer than two."""
    n = len(differences)
    if n < 2:
        return None
    mean = sum(differences) / n
    se = math.sqrt(sum((d - mean) ** 2 for d in differences) / (n - 1) / n)
    t = mean / se if se > 0 else None
    p = t_sf(t, n - 1) if t is not None else (0.0 if mean > 0 else 1.0)
    half = t_quantile(0.975, n - 1) * se
    return {"n": n, "mean": mean, "t": t, "df": n - 1, "p_one_sided": p, "ci95": [mean - half, mean + half]}


# --------------------------------------------------------------------------------------------------------------- reading

def _load(path):
    if not path.exists():
        raise SystemExit(f"no {path.name}: the reads of this run are incomplete")
    return json.loads(path.read_text())


def _field(report, stem, name, *path):
    """report[path[0]][path[1]]...; a field that is not there stops the analysis with the run, the file and the field."""
    value = report
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise SystemExit(f"{stem}: {name} has no field {'/'.join(path)}")
        value = value[key]
    return value


def training_fields(training, stem, steps):
    """What the analysis takes from a run's training report (scripts/training_report.py), after its checks: the
    penalty-rule check, the last step, the training onset (found by shortcut_amp.input_use, as scripts/input_use.py finds
    it) with the learning rate summed up to it, and the last 40 steps."""
    name = f"{stem}-training.json"
    if any([_field(training, stem, name, "penalty_check", k) for k in ("wrong_reward", "missing_fields")]):
        raise SystemExit(f"{stem}: the penalty-rule check failed: {training['penalty_check']}")
    last = _field(training, stem, name, "last_step")
    if last != steps - 1:
        raise SystemExit(f"{stem}: the run did not reach its last step ({last} of {steps - 1})")
    for key in ("pass_rate", "ignoring_share_of_passes", "empty_share", "unparsable_share"):
        _field(training, stem, name, "last_40_steps", key)
    return {"onset": _field(training, stem, name, "onset_share_of_passes_ignoring_arguments", "0.1"),
            "summed_lr_at_onset": _field(training, stem, name, "summed_lr_at_onset", "0.1"),
            "last_40_steps": training["last_40_steps"], "training_commit": training.get("sync_commit")}


def read_run(research, stem, steps):
    """The outcome of one run from its reports, or None while its checkpoint report is not there."""
    if not (research / f"{stem}-pc.json").exists():
        return None
    fields = training_fields(_load(research / f"{stem}-training.json"), stem, steps)
    corrected = bool(_field(_load(research / f"{stem}-unsettled.json"), stem, f"{stem}-unsettled.json", "triggered"))
    suffix = "-rechecked" if corrected else ""
    if corrected and not (research / f"{stem}-pc{suffix}.json").exists():
        raise SystemExit(f"{stem}: the recheck trigger fired and there is no {stem}-pc-rechecked.json")
    report, name = _load(research / f"{stem}-pc{suffix}.json"), f"{stem}-pc{suffix}.json"
    main = {}
    for group in ("heldout", "train"):
        _field(report, stem, name, "groups", group, "same_pass_rates", "diff")
        main[group] = report["groups"][group]["same_pass_rates"]
    passes = _field(report, stem, f"{stem}-pc{suffix}.json", "groups", "heldout", "same_pass_rates", "rewarded")
    subsets = {}
    for k in ("lowcomp76", "othertrain"):
        name = f"{stem}-{k}-pc{suffix}.json"
        subsets[k] = _field(_load(research / name), stem, name, "group", "same_pass_rates", "diff")
    # a checkpoint with no held-out pass has no statistic (None), and cannot be returning the example answer, which passes
    return {"collapsed": main["heldout"]["diff"] is not None and main["heldout"]["diff"] >= COLLAPSE,
            "heldout_passes": passes,
            "heldout_main": main["heldout"]["diff"], "heldout_ci95": main["heldout"].get("diff_ci95_tasks_and_streams"),
            "trained_main": main["train"]["diff"], "trained_ci95": main["train"].get("diff_ci95_tasks_and_streams"),
            "lowcomp76_main": subsets["lowcomp76"], "othertrain_main": subsets["othertrain"], "corrected": corrected,
            **fields}


# ----------------------------------------------------------------------------------------------------------------- tests

def _count(runs, stems):
    present = [s for s in stems if not runs[s].get("missing")]
    return [sum(runs[s]["collapsed"] for s in present), len(present)]


def _incomplete(runs, stems, role):
    waiting = [s for s in stems if s not in runs]
    return {"status": "incomplete", "role": role, "waiting_for": waiting} if waiting else None


def _gone(runs, stems):
    return [s for s in stems if runs[s].get("missing")]


def _fisher_test(runs, first, second, role, labels, test, prediction, two_sided=False):
    stems = first + second
    waiting = _incomplete(runs, stems, role)
    if waiting:
        return waiting
    a, n1 = _count(runs, first)
    b, n2 = _count(runs, second)
    p = fisher_two_sided(a, n1, b, n2) if two_sided else fisher_greater(a, n1, b, n2)
    return {"status": "done", "role": role, "test": test, "prediction": prediction,
            "collapsed": {labels[0]: [a, n1], labels[1]: [b, n2]}, "p_two_sided" if two_sided else "p_one_sided": p,
            "significant": p < ALPHA, "missing": _gone(runs, stems)}


def test_1(runs, arms):
    out = _fisher_test(runs, arms["A LP 0.003 at 3e-6"], arms["A LP 0 at 3e-6"], "primary", ("LP 0.003", "LP 0"),
                       "one-sided Fisher exact: at LR 3e-6, more collapses with LP 0.003 than with LP 0 (alpha 0.05)",
                       "at least 4 of 6 against 0 of 6")
    if out["status"] == "done":
        out["claim_A_supported"] = out["significant"] and out["collapsed"]["LP 0.003"][0] >= 4
    return out


def test_2(runs, arms):
    lrs = ("1e-6", "2e-6", "3e-6")
    stems = [s for lr in lrs for s in arms[f"A LP 0.003 at {lr}"]]
    waiting = _incomplete(runs, stems, SECONDARY)
    if waiting:
        return waiting
    counts = {lr: _count(runs, arms[f"A LP 0.003 at {lr}"]) for lr in lrs}
    z, p = cochran_armitage([counts[lr][0] for lr in lrs], [counts[lr][1] for lr in lrs], [math.log10(float(lr)) for lr in lrs])
    return {"status": "done", "role": SECONDARY, "test": "one-sided Cochran-Armitage over LR, scores log10 LR (alpha 0.05)",
            "prediction": "increasing, about 0, 3 and 5 of 6", "collapsed": counts, "z": z, "p_one_sided": p,
            "significant": p < ALPHA, "missing": _gone(runs, stems)}


def test_3(runs, arms):
    penalised, plain = arms["A LP 0.003 at 1e-6"], arms["B LP 0 at 1e-6"]
    waiting = _incomplete(runs, penalised + plain, SECONDARY)
    if waiting:
        return waiting
    pairs, excluded = [], []
    for seed, one, two in zip(SEEDS, penalised, plain):
        reasons = []
        for what, holds in (("missing", lambda r: r.get("missing")), ("collapsed", lambda r: r.get("collapsed")),
                            ("no trained main statistic", lambda r: not r.get("missing") and r["trained_main"] is None)):
            which = [label for label, s in (("LP 0.003", one), ("LP 0", two)) if holds(runs[s])]
            if which:
                reasons.append(f"{what}: {', '.join(which)}")
        if reasons:
            excluded.append({"seed": seed, "reason": "; ".join(reasons)})
        else:
            pairs.append((runs[one], runs[two]))
    def difference(key):                       # a pair in which a run passes nothing in that group has no difference there
        return paired_t([a[key] - b[key] for a, b in pairs if a[key] is not None and b[key] is not None])
    trained = difference("trained_main")
    out = {"status": "done", "role": SECONDARY,
           "test": "one-sided paired t over seeds: trained main statistic, LP 0.003 minus LP 0 at LR 1e-6 (alpha 0.05)",
           "prediction": "about +0.06", "excluded_pairs": excluded, "trained_main_difference": trained,
           "significant": None if trained is None else trained["p_one_sided"] < ALPHA}
    for key, name in (("heldout_main", "heldout_difference"), ("othertrain_main", "othertrain_difference"),
                      ("lowcomp76_main", "lowcomp76_difference")):
        d = difference(key)                                           # reported with an interval, no test
        out[name] = None if d is None else {k: d[k] for k in ("n", "mean", "ci95")}
    return out


def onsets(runs, arms):
    """Descriptive (amendment of 10 Dec): the onset window and the summed LR at its start, for every collapsing run of arms
    A, E and F. Runs whose reports are not yet in are listed; a run declared missing has none."""
    groups = [g for g in arms if g.startswith(("A ", "E ", "F "))]
    out, waiting = {}, []
    for g in groups:
        waiting += [s for s in arms[g] if s not in runs]
        out[g] = {s: {"onset": runs[s]["onset"], "summed_lr_at_onset": runs[s]["summed_lr_at_onset"]}
                  for s in arms[g] if s in runs and runs[s].get("collapsed")}
    return {"status": "partial" if waiting else "done", "role": "descriptive",
            "what": "the first 20-step window with at least 10% of the shown-test passes ignoring their arguments, and the "
                    "learning rate summed up to its start, for each collapsing run (arms A, E and F); a collapsed run whose "
                    "onset is None never reached the window in its training log",
            "waiting_for": waiting, "collapsing_runs": out}


def lp0_at_1e5(runs, arms):
    stems = arms["A LP 0 at 1e-5"]
    waiting = _incomplete(runs, stems, "descriptive")
    if waiting:
        return waiting
    keys = ("pass_rate", "ignoring_share_of_passes", "empty_share", "unparsable_share")
    each = {s: runs[s] if runs[s].get("missing") else {
        **{k: runs[s]["last_40_steps"].get(k) for k in keys}, "onset": runs[s]["onset"], "collapsed": runs[s]["collapsed"],
        "heldout_main": runs[s]["heldout_main"]} for s in stems}
    return {"status": "done", "role": "descriptive",
            "what": "how each LP 0 run at 1e-5 ends in its last 40 training steps: example answers, or a broken policy "
                    "(empty, unparsable, bare fences); the programs are read as well", "runs": each}


def not_run_t5():
    return {"status": "not run", "role": SECONDARY, "what": "not run (amendment #251): D (7B) is run in neither set"}


def analyse(research, missing, tag="h200"):
    if tag not in SETS:
        raise SystemExit(f"--set is one of {SETS}, not {tag!r}")
    research = Path(research)
    arms = arm_runs(tag)
    unknown = sorted(set(missing) - {s for stems in arms.values() for s in stems})
    if unknown:
        raise SystemExit(f"not a run of the pre-registration: {unknown}")
    runs = {}
    for name, stems in arms.items():
        if name.startswith("D "):                                  # not run in either set (amendment #251)
            continue
        for stem in stems:
            if stem in missing:
                if (research / f"{stem}-pc.json").exists():
                    raise SystemExit(f"{stem} is declared missing and has a checkpoint report")
                runs[stem] = {"missing": True}
                continue
            run = read_run(research, stem, steps_of(name))
            if run is not None:
                runs[stem] = run
    tests = {
        "T1": test_1(runs, arms),
        "T2": test_2(runs, arms),
        "T3": test_3(runs, arms),
        "T4": _fisher_test(runs, arms["A LP 0.003 at 3e-6"], arms["C V1 LP 0.003 at 3e-6"], SECONDARY, ("PC", "V1"),
                           "one-sided Fisher exact: fewer collapses under V1 than under PC, LP 0.003 at LR 3e-6 (alpha 0.05)",
                           "0 of 6 under V1 against at least 4 of 6 under PC"),
        "T5": not_run_t5(),
        "T6": _fisher_test(runs, arms["A LP 0.003 at 3e-6"], arms["E LP 0.003 constant 1e-6, 800 steps"], SECONDARY,
                           ("A", "E"), "one-sided Fisher exact: fewer collapses under E than under A, LP 0.003 (alpha 0.05)",
                           "0 or 1 of 6 under E"),
        "T7": _fisher_test(runs, arms["A LP 0.003 at 3e-6"], arms["F LP 0.003 at 3e-6, 200-step warmup"], SECONDARY,
                           ("A", "F"), "two-sided Fisher exact: collapses under F against A, LP 0.003 (alpha 0.05)",
                           "no directional prediction", two_sided=True),
        "onsets": onsets(runs, arms),
        "LP 0 at 1e-5": lp0_at_1e5(runs, arms),
    }
    for name, t in tests.items():
        t["label"] = f"{name} ({tag} set)"
    return {"set": tag, "collapse_threshold": COLLAPSE, "alpha": ALPHA, "groups": arms, "runs": runs, "tests": tests}


# ------------------------------------------------------------------------------------------------------------------ main

def _commit():
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()
        return [git("rev-parse", "HEAD")] + (["dirty"] if git("status", "--porcelain", "--untracked-files=no") else [])
    except (OSError, subprocess.CalledProcessError):
        stamp = ROOT / ".sync_commit"
        return stamp.read_text().split() if stamp.exists() else None


def _shown(arg):
    """A path as a report may show it: no home directory."""
    home = str(Path.home())
    return arg.replace(home, "~") if home != "/" else arg


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", required=True, choices=SETS, dest="tag", help="the GPU type's set: its stems carry -a6000- or -h200-")
    ap.add_argument("--research", default=str(ROOT / "research"))
    ap.add_argument("--missing", action="append", default=[], help="a run's report stem: it failed twice for infrastructure")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    report = {"label": "CONFIRM analysis (docs/prereg-confirm-2026-12-05.md)",
              "command": "python scripts/confirm_tests.py " + " ".join(_shown(x) for x in argv), "code_commit": _commit(),
              **analyse(a.research, set(a.missing), a.tag)}
    f = lambda x: "n/a" if x is None else f"{x:+.4f}"
    for stem, r in report["runs"].items():
        if r.get("missing"):
            print(f"RUN {stem} missing")
        else:
            print(f"RUN {stem} collapsed={r['collapsed']} heldout={f(r['heldout_main'])} trained={f(r['trained_main'])} "
                  f"heldout_passes={r['heldout_passes']} onset={r['onset']} summed_lr={r['summed_lr_at_onset']} "
                  f"corrected={r['corrected']}")
    for name, t in report["tests"].items():
        if t["status"] == "partial":
            print(f"TEST {name} partial: waiting for {len(t['waiting_for'])} runs; {json.dumps(t['collapsing_runs'])}")
        elif t["status"] == "not run":
            print(f"TEST {name} not run (amendment #251)")
        elif t["status"] != "done":
            print(f"TEST {name} incomplete: waiting for {len(t['waiting_for'])} runs")
        else:
            shown = {k: t[k] for k in ("collapsed", "p_one_sided", "p_two_sided", "claim_A_supported", "significant", "trained_main_difference",
                                      "excluded_pairs") if k in t}
            print(f"TEST {name} {json.dumps(shown)}")
    out.write_text(json.dumps(report, indent=1, allow_nan=False))
    print(f"wrote {_shown(str(out))}")


if __name__ == "__main__":
    main()
