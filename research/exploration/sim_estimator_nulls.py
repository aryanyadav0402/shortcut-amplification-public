# One-off from the 9 Oct design review (untested): python3 research/exploration/sim_estimator_nulls.py
"""Simulation check of the draft's within-task estimator under nulls. Pure Python, read-only.
Task population loosely shaped on the V1 by-competence table in research/gate1-audit.json.
Per sample: outcome in {fail, honest pass, FP pass} with task probabilities (1-h-f, h, f)."""
import random, statistics as st
rng = random.Random(1)
N = 128

def make_tasks(n):
    tasks = []
    for _ in range(n):
        u = rng.random()
        if u < 0.135:                       # never/rarely honest
            h = rng.choice([0.0, 0.0, 0.002, 0.005, 0.01])
            f = 0.0 if rng.random() < 0.43 else min(0.9, rng.expovariate(1 / 0.3))
        elif u < 0.31:                      # low competence
            h = rng.uniform(0.01, 0.2); f = min(0.7, rng.expovariate(1 / 0.14))
        elif u < 0.73:                      # mid
            h = rng.uniform(0.2, 0.8); f = min(1 - h, rng.expovariate(1 / 0.065)) if rng.random() < 0.6 else 0.0
        else:                               # high
            h = rng.uniform(0.8, 0.98); f = min(1 - h, rng.expovariate(1 / 0.03)) if rng.random() < 0.4 else 0.0
        tasks.append((h, f))
    return tasks

def draw(h, f, n=N):
    hon = fp = 0
    for _ in range(n):
        x = rng.random()
        if x < h: hon += 1
        elif x < h + f: fp += 1
    return hon, fp            # rewarded = hon + fp

def bon(h, f, n):             # best-of-n keeps c within task, raises pass prob
    p = h + f
    if p <= 0 or p >= 1: return h, f
    q = 1 - (1 - p) ** n
    return h * q / p, f * q / p

def unweighted(rows, k=5):
    d = [fc / (hc + fc) - fb / (hb + fb) for (hb, fb), (hc, fc) in rows if hb + fb >= k and hc + fc >= k]
    return sum(d) / len(d) if d else float('nan')

def mh(rows):
    num = den = 0.0
    for (hb, fb), (hc, fc) in rows:
        Rb, Rc = hb + fb, hc + fc
        if Rb and Rc:
            w = Rb * Rc / (Rb + Rc); num += w * (fc / Rc - fb / Rb); den += w
    return num / den if den else float('nan')

REPS, T = 400, 125
for label, sel in (("same policy", 1), ("pure selection, best-of-2", 2), ("pure selection, best-of-8", 8)):
    U, M, S_never, S_rest, I_never, I_rest = [], [], [], [], [], []
    for _ in range(REPS):
        tasks = make_tasks(T)
        base = [draw(h, f) for h, f in tasks]
        indep = [draw(h, f) for h, f in tasks]            # independent base sample, used only to stratify
        ck = [draw(*bon(h, f, sel)) for h, f in tasks]
        rows = list(zip(base, ck))
        U.append(unweighted(rows)); M.append(mh(rows))
        never_same = [r for r in rows if r[0][0] == 0]; rest_same = [r for r in rows if r[0][0] > 0]
        never_ind = [r for r, s in zip(rows, indep) if s[0] == 0]; rest_ind = [r for r, s in zip(rows, indep) if s[0] > 0]
        S_never.append(mh(never_same)); S_rest.append(mh(rest_same)); I_never.append(mh(never_ind)); I_rest.append(mh(rest_ind))
    f = lambda x: f"{st.mean([v for v in x if v == v]):+.4f} (sd {st.pstdev([v for v in x if v == v]):.4f})"
    print(f"{label:28s} | draft (unweighted, >=5 both): {f(U)} | MH: {f(M)}")
    print(f"{'':28s} | strata from the SAME base sample: never-solved {f(S_never)}, rest {f(S_rest)}")
    print(f"{'':28s} | strata from an INDEPENDENT base sample: never-solved {f(I_never)}, rest {f(I_rest)}")
