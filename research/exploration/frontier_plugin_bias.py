# One-off (untested), 9 Oct 2026. On the cluster, from the repo root after `source slurm/env.sh`: python research/exploration/frontier_plugin_bias.py
"""Exploratory: plug-in best-of-n frontier versus the unbiased subset estimate, on the scored base audit."""
import math
import os
from pathlib import Path

from shortcut_amp.audit_io import read_rows
from shortcut_amp.audit_stats import task_rates
from shortcut_amp.bon import bon_kl, bon_pass_prob

d = Path(os.environ["RUNS"]) / "audit"
rows = [r for p in sorted(d.glob("score_V1_*.jsonl.gz")) for r in read_rows(p)]
for label, parity in (("odd half (64 per task)", "odd"), ("all 128 per task", None)):
    rates = [t for t in task_rates(rows, "weak", parity).values() if t["n"] and t["honest_n"]]
    print(label, "tasks", len(rates))
    for n in (1, 4, 16, 64):
        plug_q = plug_fp = sub_q = sub_fp = plug_kl = 0.0
        for t in rates:
            k, s = t["n"], t["reward"]
            p = s / k
            c = t["fp"] / t["reward_known"] if t["reward_known"] else 0.0
            q1 = bon_pass_prob(p, n)
            q2 = 1.0 - (math.comb(k - s, n) / math.comb(k, n) if n <= k - s else 0.0)
            plug_q += q1; plug_fp += q1 * c; sub_q += q2; sub_fp += q2 * c; plug_kl += bon_kl(p, n)
        m = len(rates)
        print("  n=%2d  plug-in: pass=%.4f cond_fp=%.4f mean_kl=%.3f | subset estimate: pass=%.4f cond_fp=%.4f" % (
            n, plug_q / m, plug_fp / plug_q, plug_kl / m, sub_q / m, sub_fp / sub_q))
