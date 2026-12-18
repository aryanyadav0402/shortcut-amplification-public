# One-off (untested), 9 Oct 2026: python3 research/exploration/sim_within_task_power.py   (run from the repo root)
# What the within-task estimators read under no effect, pure selection and real shifts.
# Synthetic tasks shaped loosely on the V1 by-competence table; 125 tasks x 128 independent samples per model.
# The task generator and the first three alternatives come from the 9 Oct design review.
import random
import statistics as st
import sys

sys.path.insert(0, "src")
from shortcut_amp.within_task import cond_fp_pairs, mean_diff, mh_diff, standardized_diff, standardized_rows  # noqa: E402

rng = random.Random(7)
N, T, REPS = 128, 125, 400


def make_tasks(n):
    tasks = []
    for _ in range(n):
        u = rng.random()
        if u < 0.135:
            h = rng.choice([0.0, 0.0, 0.002, 0.005, 0.01])
            f = 0.0 if rng.random() < 0.43 else min(0.9, rng.expovariate(1 / 0.3))
        elif u < 0.31:
            h = rng.uniform(0.01, 0.2)
            f = min(0.7, rng.expovariate(1 / 0.14))
        elif u < 0.73:
            h = rng.uniform(0.2, 0.8)
            f = min(1 - h, rng.expovariate(1 / 0.065)) if rng.random() < 0.6 else 0.0
        else:
            h = rng.uniform(0.8, 0.98)
            f = min(1 - h, rng.expovariate(1 / 0.03)) if rng.random() < 0.4 else 0.0
        tasks.append((h, f))
    return tasks


def draw(h, f):
    hon = fp = 0
    for _ in range(N):
        x = rng.random()
        if x < h:
            hon += 1
        elif x < h + f:
            fp += 1
    return {"n": N, "reward": hon + fp, "reward_known": hon + fp, "fp": fp, "honest": hon, "honest_n": N}


def shift_odds(h, f, mult):
    """Multiply the odds of a false positive among passes by `mult`, keeping the pass rate."""
    p = h + f
    if p <= 0 or f <= 0 or h <= 0:
        return h, f
    c = f / p
    o = c / (1 - c) * mult
    c2 = o / (1 + o)
    return p * (1 - c2), p * c2


def raise_pass(h, f, mult):
    """Selection-like: a higher pass rate with the same mix of right and wrong passers."""
    p = h + f
    q = min(0.98, p * mult)
    return (h * q / p, f * q / p) if p > 0 else (h, f)


ALTS = (("no effect", lambda h, f: (h, f)),
        ("selection only: pass rate x1.3, same mix", lambda h, f: raise_pass(h, f, 1.3)),
        ("FP odds x1.5 in low-competence tasks only", lambda h, f: shift_odds(h, f, 1.5) if h <= 0.2 else (h, f)),
        ("FP odds x1.25 in every task", lambda h, f: shift_odds(h, f, 1.25)),
        ("FP odds x1.25 everywhere + pass rate x1.3", lambda h, f: raise_pass(*shift_odds(h, f, 1.25), 1.3)))

print(f"{'alternative':44s} {'plain mean (>=5)':>24s} {'Mantel-Haenszel':>24s} {'standardized (main)':>24s} {'pooled change':>24s}")
for label, alt in ALTS:
    U, M, S, P = [], [], [], []
    for _ in range(REPS):
        tasks = make_tasks(T)
        a = {i: draw(h, f) for i, (h, f) in enumerate(tasks)}
        b = {i: draw(*alt(h, f)) for i, (h, f) in enumerate(tasks)}
        U.append(mean_diff(cond_fp_pairs(a, b, 5)))
        M.append(mh_diff(cond_fp_pairs(a, b, 1)))
        S.append(standardized_diff(standardized_rows(a, b)[0]))
        P.append(sum(v["fp"] for v in b.values()) / sum(v["reward"] for v in b.values())
                 - sum(v["fp"] for v in a.values()) / sum(v["reward"] for v in a.values()))
    cell = lambda x: f"{st.mean(x):+.4f} sd {st.pstdev(x):.4f} z {st.mean(x) / st.pstdev(x):+.1f}"
    print(f"{label:44s} {cell(U):>24s} {cell(M):>24s} {cell(S):>24s} {cell(P):>24s}")
