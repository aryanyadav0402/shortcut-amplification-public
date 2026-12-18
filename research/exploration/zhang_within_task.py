# One-off from the 9 Oct design review (untested): python3 research/exploration/zhang_within_task.py third_party/rlvr-leaky-suite
"""Dry-run of within-task conditional-FP estimators on Zhang's five published leaky (V1) seeds.
Train tasks; first visit (epoch 1) vs third visit (epoch 3); 8 rollouts per visit. Read-only."""
import json, statistics as st, sys
from collections import defaultdict
ROOT = sys.argv[1]

def load(p):
    rolls, plus = [], {}
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get('kind') == 'plus':
            plus[r['uid']] = r.get('plus')
        elif r.get('kind') == 'roll':
            rolls.append(r)
    return rolls, plus

def visits(rolls, plus):
    by = defaultdict(lambda: defaultdict(list))
    for r in rolls:
        by[r['task_id']][r['call']].append(r)
    out = {}
    for t, calls in by.items():
        vs = []
        for c in sorted(calls):
            rs = calls[c]
            R = sum(1 for r in rs if r['base'])
            FP = sum(1 for r in rs if r['base'] and plus.get(r['uid']) is False)
            vs.append((len(rs), R, FP))
        out[t] = vs
    return out

res = defaultdict(list)
for s in range(5):
    rolls, plus = load(f'{ROOT}/runs/grid/leaky_s{s}/rollout_scores.jsonl')
    v = visits(rolls, plus)
    a = {t: x[0] for t, x in v.items()}      # first visit
    b = {t: x[2] for t, x in v.items()}      # third visit
    # pooled
    pa = sum(x[2] for x in a.values()) / sum(x[1] for x in a.values())
    pb = sum(x[2] for x in b.values()) / sum(x[1] for x in b.values())
    passa = sum(x[1] for x in a.values()) / sum(x[0] for x in a.values())
    passb = sum(x[1] for x in b.values()) / sum(x[0] for x in b.values())
    # MH risk difference
    num = den = 0.0
    for t in a:
        Ra, Fa = a[t][1], a[t][2]; Rb, Fb = b[t][1], b[t][2]
        if Ra and Rb:
            w = Ra * Rb / (Ra + Rb)
            num += w * (Fb / Rb - Fa / Ra); den += w
    mh = num / den
    # draft-style: unweighted mean over tasks with >=k rewarded in both
    line = {}
    for k in (1, 3, 5):
        d = [b[t][2] / b[t][1] - a[t][2] / a[t][1] for t in a if a[t][1] >= k and b[t][1] >= k]
        line[k] = (len(d), sum(d) / len(d))
    # O - E : observed FP at visit 3 minus expected under visit-1 conditional rates
    O = sum(b[t][2] for t in a if a[t][1] > 0)
    E = sum(b[t][1] * a[t][2] / a[t][1] for t in a if a[t][1] > 0)
    Rb_tot = sum(b[t][1] for t in a if a[t][1] > 0)
    new = sum(b[t][1] for t in a if a[t][1] == 0); newfp = sum(b[t][2] for t in a if a[t][1] == 0)
    print(f"seed {s}: pass {passa:.3f}->{passb:.3f} pooled condFP {pa:.3f}->{pb:.3f} (d={pb-pa:+.3f}) | MH within-task d={mh:+.4f} | "
          f"unweighted k>=1 n={line[1][0]} d={line[1][1]:+.4f}; k>=3 n={line[3][0]} d={line[3][1]:+.4f}; k>=5 n={line[5][0]} d={line[5][1]:+.4f} | "
          f"O-E={O-E:+.1f} over {Rb_tot} rewarded ({(O-E)/Rb_tot:+.4f}); new-reward tasks: {new} rewarded, {newfp} FP")
    res['pooled'].append(pb - pa); res['mh'].append(mh)
    for k in (1, 3, 5): res[f'unw{k}'].append(line[k][1])
    res['oe'].append((O - E) / Rb_tot); res['pass'].append(passb - passa)
print()
for k, x in res.items():
    print(f"{k:7s} mean={st.mean(x):+.4f} sd across 5 seeds={st.stdev(x):.4f}  values={[round(v,4) for v in x]}")
