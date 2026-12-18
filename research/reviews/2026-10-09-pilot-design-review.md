# Review of the pilot design addendum, draft 1, 9 Oct 2026

An independent review by a separate agent, saved as delivered (local paths shortened). What was done about it is in `notes/decisions.md`.

---

**Overall:** revise before approval. The pilot will probably show little movement and, as designed, cannot tell under-training from a true null about shortcuts.

C = checked in the repository; J = judgment, derivation or simulation.

1. **Probably under-dosed, and Gate 2 does not measure it.** C: Zhang's five V1 seeds (`third_party/rlvr-leaky-suite/runs/grid/`) gain 2–3 points of pass rate in 400 steps, in training and held-out; the learning rate decays linearly to zero. J, unverified: weights are bf16 (C), so a weight near 0.02 moves in steps of 1e-4, a hundred times an lr-1e-6 update; most updates may round away. **Change:** add a first row, "how far did each cell move" (reward-pass gain, weights changed, paired samples still byte-identical); try a longer or stronger 1.5B PC run before 7B LoRA; keep the step-400 checkpoints.

2. **Primary estimator: unbiased, wrong reference.** J: the ≥5 rule does not bias a task's FP share. C: count-weighted, V1's own within-task change in Zhang's logs (first against third visit) is −0.002 to −0.008 in all five seeds, so compare PC and V3 with V1, not with zero. J: if item 8's strata come from the step-0 samples, "never solved" shows a spurious one-to-two-point fall (C: 0.983 against 1 on Gate 1's disjoint halves), which shared seeds hide until the policy drifts. **Change:** take the task set and strata from a fresh-seed base sample (20 A6000-minutes) and run that sample through the analysis as the null. Report a count-weighted (Mantel–Haenszel) version beside the draft's: in simulation it has half the spread and wins for a uniform shift; the draft's wins when the effect sits in low-competence tasks. The task bootstrap covers other tasks, not other seeds.

3. **Frontier.** J: best-of-n spends KL only on passing, RL also on irrelevant drift, so at matched KL selection has gained more reward and RL tends to sit inside. Matched pass rate is the meaningful comparison; per task it is a count-weighted within-task estimator; at Zhang-sized movement the frontier moves only 0.2 points (C). C: in Zhang's TRL logs the sampler and trainer disagree on the same weights' log-probabilities by tenths of a nat per sequence, so base-on-base is exactly zero with one scoring path and non-zero with two; generation saves text, not token IDs. **Change:** KL descriptive only; sum exact next-token KLs along saved token IDs, one path for both models; validate on a known non-zero KL (base at temperature 0.9); leave base-pass-0 tasks out of both means.

4. **"False positive" is not "wrong".** C: 47.6% of Zhang's 2,821 classified V1 false positives are verified wrong; the rest are attributed to the suite; his screen covers train tasks only. **Change:** also evaluate the 247 train tasks at step 400; adjudicate held-out FPs as the spec requires; repeat results on well-formed completions (C: formatting failures 4.9% V1/PC, 2.6% V3).

5. **Compute.** J: one seed per cell at Zhang's settings is fine for feasibility. Skip the V1 re-run: V1 and V3 use Zhang's reward unchanged and `scripts/rollouts_to_rows.py` already rescores logged rollouts offline, so tonight's run can be the V1 cell and the in-loop instrumentation can go. Spend the freed run on a second PC seed.

6. **Gate 2.** J: two cells, four checkpoints and several statistics joined by "or" is a forking path; row 3 reads a one-seed null as selection; "flat" is undefined (C: Zhang's per-quarter FP ÷ rewarded ranges 0.12–0.18). **Change:** before the runs, record one statistic per cell at step 400 and the analysis commit; test the scorer by replaying logged rollouts; add rows for "V1 moves too" and "PC but not V3".

7. **Exclusions.** C: three of the six are train tasks. A common analysis set is right. J: dropping tasks from training makes V1 no longer Zhang's setup; train on all 250 and give 87 constant reward in PC.

**For the researcher:** departures from Zhang's configuration; use of the third run; which within-task estimator gates; matched KL as the grid's primary endpoint; gate thresholds and whether a one-seed null can stop the grid; training-set exclusions.

Not verified: TRL and optimizer source; nothing run on the cluster. The two entries the draft cites in `notes/decisions.md` are not written yet. My scripts: `scratchpad/zhang_within.py`, `scratchpad/zhang_boot.py`, `scratchpad/sim_estimators.py`, `scratchpad/sim_power.py`.
