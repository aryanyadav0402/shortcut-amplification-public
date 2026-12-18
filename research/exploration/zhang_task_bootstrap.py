# One-off from the 9 Oct design review (untested): python3 research/exploration/zhang_task_bootstrap.py third_party/rlvr-leaky-suite
"""Task-cluster bootstrap SE of within-task estimators per seed vs between-seed SD, on Zhang's five V1 seeds.
Also a leave-one-task-out range and a split-half null (visit 1 samples split 4/4). Read-only."""
import json, random, statistics as st, sys
from collections import defaultdict
ROOT = sys.argv[1]

def load(p):
    rolls, plus = [], {}
    for line in open(p):
        line = line.strip()
        if not line: continue
        r = json.loads(line)
        if r.get('kind') == 'plus': plus[r['uid']] = r.get('plus')
        elif r.get('kind') == 'roll': rolls.append(r)
    return rolls, plus

def per_task(rolls, plus):
    by = defaultdict(lambda: defaultdict(list))
    for r in rolls: by[r['task_id']][r['call']].append(r)
    out = {}
    for t, calls in by.items():
        vs = []
        for c in sorted(calls):
            rs = calls[c]
            vs.append([(bool(r['base']), (r['base'] and plus.get(r['uid']) is False)) for r in rs])
        out[t] = vs
    return out

def cnt(samples):
    return sum(1 for b, f in samples if b), sum(1 for b, f in samples if f)

def mh(pairs):
    num = den = 0.0
    for (Ra, Fa), (Rb, Fb) in pairs:
        if Ra and Rb:
            w = Ra * Rb / (Ra + Rb); num += w * (Fb / Rb - Fa / Ra); den += w
    return num / den if den else float('nan')

def unw(pairs, k):
    d = [Fb / Rb - Fa / Ra for (Ra, Fa), (Rb, Fb) in pairs if Ra >= k and Rb >= k]
    return sum(d) / len(d) if d else float('nan')

rng = random.Random(0)
est = defaultdict(list); bse = defaultdict(list)
for s in range(5):
    v = per_task(*load(f'{ROOT}/runs/grid/leaky_s{s}/rollout_scores.jsonl'))
    tasks = sorted(v)
    pairs = {t: (cnt(v[t][0]), cnt(v[t][2])) for t in tasks}
    P = [pairs[t] for t in tasks]
    e_mh, e_u5, e_u3 = mh(P), unw(P, 5), unw(P, 3)
    bm, b5, b3 = [], [], []
    for _ in range(2000):
        samp = [P[rng.randrange(len(P))] for _ in P]
        bm.append(mh(samp)); b5.append(unw(samp, 5)); b3.append(unw(samp, 3))
    # leave-one-task-out range for MH
    loo = [mh(P[:i] + P[i+1:]) for i in range(len(P))]
    # split-half null inside visit 1: first 4 vs last 4 rollouts of the same visit (same policy)
    nullP = [(cnt(v[t][0][:4]), cnt(v[t][0][4:])) for t in tasks]
    informative = sum(1 for (Ra, Fa), (Rb, Fb) in P if Ra and Rb and not (Fa == 0 and Fb == 0) and not (Fa == Ra and Fb == Rb))
    print(f"seed {s}: MH {e_mh:+.4f} (task-boot SE {st.pstdev(bm):.4f}, LOO range {min(loo):+.4f}..{max(loo):+.4f}) | "
          f"unw>=5 {e_u5:+.4f} (boot SE {st.pstdev(b5):.4f}) | unw>=3 {e_u3:+.4f} (boot SE {st.pstdev(b3):.4f}) | "
          f"split-half null MH {mh(nullP):+.4f} | tasks with any within-task information: {informative}/{len(P)}")
    est['mh'].append(e_mh); est['u5'].append(e_u5); est['u3'].append(e_u3)
    bse['mh'].append(st.pstdev(bm)); bse['u5'].append(st.pstdev(b5)); bse['u3'].append(st.pstdev(b3))
for k in est:
    print(f"{k}: between-seed SD {st.stdev(est[k]):.4f} vs mean task-bootstrap SE {st.mean(bse[k]):.4f}")
