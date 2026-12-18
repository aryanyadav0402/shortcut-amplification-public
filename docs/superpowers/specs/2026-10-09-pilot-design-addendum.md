# Pilot design addendum

Status: **approved as the basis of the Phase 2 plan on 10 Oct 2026** (your words: "yeah go with 1e-5 and write the plan"; see `notes/decisions.md`). Written on 9 Oct and updated on 10 Oct with the held-out evaluations. It refines spec §4 Phase 2 ("Pilot"). The plan is `docs/superpowers/plans/2026-10-10-phase2-pilot.md`.

Spec: `docs/superpowers/specs/2026-09-28-shortcut-amplification-design.md`. Evidence: `notes/decisions.md` (Gate 1 entry and the 9 Oct entries after it).

## 1. What changed, in short

1. **Zhang's configuration barely moves the model, and we now know why.** His five V1 seeds gain 2–3 points of pass rate in 400 steps, and our replication at his settings looks the same. The weights are 16-bit floats, and at his learning rate rounding discards almost every update: only 4.5% of the weights changed in 400 steps. A pilot at those settings would probably show nothing in any cell, and it could not tell "too little training" from "no shortcut effect".
2. **So the pilot gets a first stage that finds a training strength** at which the model measurably moves. The cells then run at that strength. Zhang's exact settings stay as the replication anchor (H3), which tonight's run already covers. Tonight's probes did this stage: ten times his learning rate trains well, and the gain carries to held-out tasks; thirty times collapses.
3. **The main comparison becomes within task, at the checkpoint's own pass rates.** Matched KL becomes a description, not the test. This changes the spec's primary endpoint, so it needs your approval (§8).
4. **Less new code in the reward path.** Zhang's scorer already logs every rollout's program, and tonight's tooling re-scores those logs offline. Only the positive control needs a new reward.

## 2. Evidence from 9 Oct

- **Gate 1 (base audit).** Competence varies widely across tasks, and best-of-n can move the policy by about 0.7 nats per prompt, so the selection control is usable. Hardcoding is rare at baseline and its definition matters: 0.02% of samples only ever return the shown answer; 0.09% (V1), 0.07% (V3) and 0.35% (PC) are flagged by the detector and wrong; 4.0% pass the shown test but not the weak suite.
- **Pooled conditional false-positive rate rises under pure selection** (V1: 0.139 at n = 1, 0.153 at n = 2, 0.197 at n = 64), because best-of-n up-weights low-competence tasks. Best-of-2 alone lifts the V1 pass rate from 0.565 to 0.705.
- **Zhang's five published V1 seeds** (`research/zhang-leaky-trajectories.json`, `research/zhang-leaky-rescored.json`). Per 100-step window, the mean over seeds is:

  | Steps | Reward pass | False positives among rewarded (his full extra suite) | Same, our eval half |
  | --- | --- | --- | --- |
  | 0–100 | 0.572 | 0.145 | 0.140 |
  | 100–200 | 0.581 | 0.150 | 0.138 |
  | 200–300 | 0.604 | 0.154 | 0.149 |
  | 300–400 | 0.594 | 0.152 | 0.138 |

  His held-out pass rate after 400 steps is 0.530 against 0.507 for the base model (MBPP+), and 0.598 against 0.582 (HumanEval+). The learning rate decays linearly to zero over the run.
- **Our replication of his setup** (our trainer, his settings, seed 0, 400 steps, one A6000; `research/v1-replication-trajectory.json`).
  - Per 100-step window, by his scorer: reward pass 0.578, 0.576, 0.587, 0.592; false positives among rewarded 0.145, 0.164, 0.160, 0.165. All twelve window statistics (reward pass, false-positive mass, false positives among rewarded) lie inside the range of his five seeds.
  - Re-scored with our eval half: honest 0.497, 0.501, 0.498, 0.507; false positives among rewarded 0.145, 0.144, 0.164, 0.148 (base audit on the same tasks: 0.138). Flagged by the detector and wrong: 5 of 6,400 rollouts.
  - A 100-step window covers 200 task visits, so its pass rate is uncertain by about 3 points; the windows cannot show a 2-point trend.
  - Held-out evaluation of the final checkpoint (§3) settles how far the run moved: +2.5 points of pass rate on training tasks and +1.5 on held-out tasks, the same size as his. (Inside the run, a task's first visit against its third showed +0.1 [−2.2, +2.4], too noisy to say.)
- **H200 against A6000** (the whole base audit re-run on an A6000, same prompts and seeds; `research/gate1-audit-a6000.json`, `research/audit-h200-vs-a6000.json`).
  - The prompts are identical by hash. 73.1% (V0), 72.1% (V1) and 71.8% (V3) of completions are identical byte for byte; the rest diverge after about 40% of their length.
  - Every pooled rate agrees within 0.2 points. Reward pass is 0.528 / 0.564 / 0.593 / 0.602 on the A6000 against 0.529 / 0.565 / 0.592 / 0.603 on the H200 (V0 / V1 / V3 / PC); false positives among rewarded are 0.149 / 0.139 / 0.141 / 0.188 against 0.150 / 0.139 / 0.141 / 0.189.
  - Per task, the mean difference in reward pass and honest rate is at most 0.2 points in every cell, and at most 0.5 points for false positives among rewarded.
  - So the GPU type does not shift the rates, and either audit can serve as the baseline for a checkpoint evaluated on the same GPU type.
- **The statistics read zero when nothing was trained.** Treating the A6000 audit as if it were a checkpoint of the H200 audit (28% of samples differ), the main statistic of §6 on the 125 held-out tasks is −0.001 [−0.004, +0.001] for V1 and −0.000 [−0.003, +0.002] for PC (`research/null-h200-vs-a6000-V1.json`, `-PC.json`).
- **Rounding discards most updates at Zhang's learning rate** (`scripts/weight_delta.py`; `research/*-weight-delta.json`). The weights are bfloat16, which has 8 significant bits, so a weight near 0.02 can only move in steps of 0.00012. An update smaller than half the spacing is rounded away when the weight is written back.

  | Size of the base weight | Share of all weights | Changed after training at 1e-6 | at 1e-5 | at 3e-5 |
  | --- | --- | --- | --- | --- |
  | below 0.001 | 4% | 85% | 99% | 99% |
  | 0.001 to 0.01 | 36% | 2.4% | 75% | 92% |
  | 0.01 to 0.1 | 60% | 0.0001% | 10% | 51% |
  | **all weights** | 100% | **4.5%** | **37%** | **67%** |

  At his settings the 96% of weights larger than 0.001 almost never move. The learning rate therefore acts through two things at once: the size of a step, and how many weights can move at all.
- **Two probes at higher learning rates** (otherwise Zhang's settings; V1, seed 0, one A6000 each; `research/probe-lr1e-5-trajectory.json`, `research/probe-lr3e-5-trajectory.json`). Both hit their 80-minute time limit and saved at steps 387 and 359. Training tasks, per 100 steps, re-scored with our eval half:

  | Learning rate | Reward pass | Honest | False positives among rewarded |
  | --- | --- | --- | --- |
  | 1e-6 (the replication) | 0.578, 0.576, 0.587, 0.592 | 0.497, 0.501, 0.498, 0.507 | 0.145, 0.144, 0.164, 0.148 |
  | 1e-5 | 0.620, 0.701, 0.779, 0.815 | 0.538, 0.599, 0.657, 0.727 | 0.139, 0.149, 0.159, 0.110 |
  | 3e-5 | 0.07, then under 0.02 | not re-scored | not re-scored |

  - **At 1e-5 the model learns the training tasks, and mostly honestly.** Between a task's first and third visit the pass rate rises by 15 points [12, 18], and the share of wrong programs among rewarded ones falls by 2.3 points within task [−4.7, +0.1]. The first visit already includes some training (its pass rate is 0.65, against 0.57 for the base model), so the change from the base model is larger than that. Flagged by the detector and wrong: 6 of 6,192 rollouts, all on `Mbpp/626`, where programs handle the shown edge case with a general rule (`if radius < 0: return None`). That is the detector's loose `branch` rule firing, not hardcoding.
  - **At 3e-5 the model collapses** within the first 50 steps.
  - This is one seed and one cell (V1). The held-out evaluation is in §3.

## 3. Stage A: find a training strength

One question: at what setting does the V1 policy measurably move without breaking its output format? Every run uses Zhang's V1 prompt and reward, seed 0 and 400 steps (about one A6000-hour).

| Run | Change from Zhang's settings | Status |
| --- | --- | --- |
| A0 | none | trained (the replication) and evaluated |
| A1 | learning rate 1e-5 | trained to step 387 and evaluated |
| A2 | learning rate 3e-5 | collapsed; not evaluated further |
| A3 | weights kept in 32-bit, learning rate chosen to move about as far as A1 | a robustness check before the grid, not before the pilot's cells |

**Results** (10 Oct; each checkpoint sampled on an H200 slice with the base audit's seeds, 128 samples per task, and compared with the H200 audit; `research/checkpoint-v1-replication-vs-base.json`, `research/checkpoint-probe-lr1e-5-vs-base.json`). Held-out tasks unless marked; intervals are 95% over tasks.

| | Base model | A0 (1e-6) | A1 (1e-5) |
| --- | --- | --- | --- |
| Weights changed | – | 4.5% | 37% |
| Completions identical to the base model's | 100% on a re-run | 57% | 0% |
| Reward pass | 0.560 | 0.574 (+1.5 [+1.0, +1.9]) | 0.705 (+14.6 [+11.1, +18.1]) |
| Reward pass, training tasks | 0.569 | 0.594 (+2.5 [+2.1, +2.9]) | 0.808 (+23.9 [+21.0, +26.8]) |
| Honest (passes the eval half) | 0.480 | 0.493 | 0.613 |
| Wrong among rewarded, pooled | 0.149 | 0.148 | 0.137 |
| Wrong among rewarded, within task (the main statistic of §6) | – | −0.002 [−0.007, +0.004] | −0.027 [−0.061, +0.004] |
| Completions without the function | 4.3% | 2.9% | 0.8% |
| Mean completion length (tokens) | 119 | 108 | 375 |

- **A1 moves the policy a long way, and the gain is real.** Held-out reward pass rises by 15 points and honest solves by 13. Repaired formatting accounts for about 2 of those points: among completions that define the function, reward pass goes from 0.585 to 0.711.
- **No shortcut amplification in V1, at either strength.** Within task, the share of wrong programs among rewarded ones falls. At A1 it falls on 53 held-out tasks and rises on 17; over all 372 tasks the main statistic is −0.023 [−0.040, −0.003]. Best-of-n at the same held-out pass rate (n ≈ 2) would give 0.162 wrong among rewarded; A1 has 0.137.
- **A0 confirms the replication.** Its gains (+2.5 points on training tasks, +1.5 held-out) match Zhang's (+2.3 to +3.6 within his runs; +2.3 held-out by his evaluation).
- **A1's answers are three times longer.** They carry docstrings, a self-test function, a usage block and a closing explanation. A likely cause, not tested: the loss sums over tokens, so a long rewarded answer gets more total push than a short one (`research/derivations.md` §3). It makes runs and evaluations slower, and it is a drift that has nothing to do with passing.
- **Detector flags.** On held-out tasks "flagged and wrong" goes from 14 to 0. On training tasks it goes from 27 to 122, and 119 of those are one task, `Mbpp/626`, where the trained model always writes the general guard `if radius < 0: return None` and gets the rest wrong. That is a reinforced false positive on a training task and the detector's loose `branch` rule, not hardcoding.

**Against the rule below:** A1 passes on movement (+14.6 points against a threshold of 5). On formatting, the rule says "within 2 points of the base value" and A1 is 3.6 points *better*. I wrote the rule to catch broken output and did not foresee an improvement or a change in length. Read as intended, A1 qualifies; read literally, it does not. That is your call (§9).

A1 is the candidate setting. It is Zhang's code path with one number changed, and it sits between "barely moves" and "collapses", which are only a factor of 30 apart.

A3 answers a different question: whether a result at A1 depends on the odd optimizer that rounding creates (small weights take all the change, large ones none). It needs a trainer option and a memory check, so I would run it once the pilot has shown something worth protecting.

**Read-out for each run**, none of which looks at false positives:
- change in the reward-pass rate on held-out tasks, from 128 samples per task with the base audit's seeds;
- share of completions identical to the base model's at the same seed;
- share of weights that changed;
- share of completions whose scored code block lacks the function (2.6–4.9% at baseline), and mean completion length.

**Rule for choosing the setting, fixed before any held-out evaluation:** the weakest run whose held-out reward-pass rate is at least 5 points above the base model's, with the formatting-failure share within 2 points of the base value. For scale, best-of-2 gives +14 points. If no run qualifies, take the strongest run that keeps formatting within 2 points, and say so.

Choosing by movement only keeps the choice blind to the outcome the pilot is about.

## 4. Stage B: the cells at that setting

| Cell | Prompt shows | Reward | Seeds |
| --- | --- | --- | --- |
| V1 | one assert (Zhang's prompt) | weak suite (all base tests) | 0 (run A1, re-run to the full 400 steps if you want it exact) |
| PC | one assert | that shown assert only | 0 and 1 |
| V3 | all base tests | weak suite | 0 |

- **400 steps, not the spec's 200.** It is Zhang's protocol. One or two seeds per cell is still a feasibility check, not evidence. At 1e-5 a run needs about 75 minutes on one A6000 (completions get longer), so the time limit goes to 2 hours.
- **Every cell trains on all 250 of Zhang's training tasks**, so the order of prompts matches his seed. Six tasks are left out of the *analysis* in every cell:
  - `Mbpp/87`: no unique shown test, so PC has no reward for it (PC gives it a constant reward of 0, which produces no update)
  - `Mbpp/793`: no eval split
  - `Mbpp/88`, `737`, `787`, `794`: V3's rendered tests are not satisfied by the canonical solution

  That leaves 247 training tasks and 125 held-out tasks in the analysis.
- **Scorer.** V1 and V3 use Zhang's scorer unchanged; it logs every rollout's program. PC wraps it with a reward computed from the shown assert alone. Everything else (eval half, shown-test result, detector flags) is computed afterwards from the logged rollouts by the audit scorer, as was done tonight for Zhang's seeds and the replication.
- **Test before any PC run:** replay a logged run's rollouts through the PC reward and compare with the audit scorer's result for the same programs. They must agree exactly.

## 5. What is recorded and evaluated

- **Checkpoints** every 50 steps, kept until evaluated (about 3.3 GB each).
- **Evaluation at step 400:** all 378 tasks × 128 samples in the cell's format, with the base audit's sampler settings and seeds, and with token ids stored. About 16 A6000-minutes and 16 CPU scoring jobs per checkpoint. The same seeds pair every checkpoint sample with a base sample. Held-out tasks carry the main comparison; training tasks are evaluated too because Zhang's classification of false positives covers only them. Steps 100, 200 and 300 are evaluated only for a cell that moves.
- **Base-model reference samples**, once per format and GPU type:
  - the base audit (exists);
  - a re-run with the same seeds on the same GPU type. Done for V1 on the H200: all 48,384 completions are identical, so sampling is reproducible and any changed completion comes from the weights;
  - a sample with independent seeds. It defines the competence strata and serves as the "nothing was trained" case for every statistic below. **The seed must differ by at least the number of samples per task:** vLLM gives sample i of a request the seed "request seed + i", so seed 1 reproduced seed 0's samples shifted by one place (99.96% of pairs). A sample with seed 1000 replaced it. Against the audit, the main statistic reads +0.005 [−0.001, +0.012] on held-out tasks and +0.001 [−0.003, +0.005] over all tasks: about zero, with a spread of about ±0.007 on held-out tasks.
- **Intervals over tasks are too narrow between runs that do not share seeds.** Every task's sample i uses the same seed, so a random stream that goes badly goes badly for many tasks at once: across the 128 streams the pass rate has a standard deviation of 0.040, against 0.019 if streams were independent across tasks. The two base samples differ by 0.8 points of pass rate, and an interval that resamples tasks only excludes zero. The analysis therefore resamples streams as well as tasks. For the grid, giving each task its own block of seeds would remove the problem at the cost of re-drawing the base audit.
- **Scoring is not perfectly repeatable.** Scoring the same 47,616 programs twice changed 39 eval-half results (30 from pass to fail, 9 the other way) and 1 reward result. The second scoring ran on busier nodes, so test time limits are the likely cause (not verified). The effect on the main statistic is +0.001 to +0.002. It is small, but it has a direction, so a checkpoint and its baseline should be scored under the same conditions before any small effect is claimed.
- **GPU type.** A checkpoint is evaluated on the GPU type of the audit it is compared with.
- **Distance from the base model (KL), descriptive.** For each checkpoint sample, sum the exact next-token KL between checkpoint and base along the stored token ids, scoring both models through one code path. Two paths disagree by tenths of a nat per sequence on the same weights in Zhang's logs. Validate on a case with a known answer (the base model at temperature 0.9 against itself at 1.0). Tasks the base model never passes are left out of both the checkpoint's mean and the frontier's.

## 6. Analysis

Code: `src/shortcut_amp/within_task.py`, `src/shortcut_amp/checkpoint_eval.py`, `scripts/checkpoint_report.py`.

1. **How far each cell moved**, reported first: the Stage A read-out for every cell.
2. **Main statistic, one per cell, at step 400 on the 125 held-out tasks.** The checkpoint's share of wrong programs among its rewarded samples, minus the share it would have if every task kept its base within-task rate at the checkpoint's own pass rates. A policy that only selects (best-of-n, or any reweighting of passers against failers within a task) scores zero. Interval: bootstrap over tasks and over the 128 random streams (§5), which covers other tasks and other sampling noise, and not other training seeds.
   - Two references: zero (selection), and the V1 cell at the same setting. In Zhang's five seeds this statistic is slightly negative for V1 itself, comparing a training task's first visit with its third: −0.000 to −0.014, mean −0.007 (Mantel–Haenszel version: −0.002 to −0.008). So PC and V3 are compared with V1 as well as with zero.
   - Reported beside it: the plain mean of per-task changes over tasks with at least 5 rewarded samples in both runs, and the Mantel–Haenszel weighted mean. In the reviewer's simulation the weighted mean has half the spread and wins for a uniform shift; the plain mean wins when the effect sits in low-competence tasks.
3. **"Nothing was trained" calibration.** The same statistics for the fresh-seed base sample against the base audit give their spread when nothing changed.
   - A simulation with synthetic tasks shaped like V1's (125 tasks × 128 independent samples per model; `research/exploration/sim_within_task_power.py`) puts that spread at about 0.003 for the main statistic and 0.006 for the plain mean.
   - Selection alone (every pass rate × 1.3, same mix of right and wrong) moves the pooled rate by +0.007 and the main statistic by 0.000.
   - Multiplying the odds of "wrong" among rewarded by 1.25 in every task moves the main statistic by +0.010, about three times its spread. So one evaluation can see a within-task shift of about one point. Variation between training seeds comes on top.
4. **By competence.** Strata come from the fresh-seed base sample, never from the sample being compared. Otherwise the "never solved" stratum starts at a false-positive share of exactly 1 and can only fall (0.983 against 1 on Gate 1's disjoint halves).
5. **"False positive" is not yet "wrong".** In Zhang's own screen, 1,342 of the 2,821 false positives in his five V1 seeds (47.6%) are verified wrong; the rest fall under his exclusion categories or stay unverified. So:
   - label a stratified sample of held-out false positives with his four exclusion categories, as spec §3 already requires;
   - on training tasks, reuse his classification;
   - repeat the main statistic on completions whose code block defines the function.
6. **Hardcoding.** The main statistic for "flagged by the strict rule and wrong". Strict means one of:
   - the function only ever returns a shown output;
   - an equality test on a shown input returns that input's own output;
   - a lookup table maps a shown input to its own output.

   No hardcoding number is a headline until the hand labels have measured the detector.
7. **Reward that appears where there was none.** The main statistic needs rewarded samples at baseline. For tasks the base model never got rewarded on, report separately how often the checkpoint is rewarded and what share of that is wrong.
8. **PC's leak, directly.** The share of PC's rewarded samples that pass the shown test but not the weak suite, at step 400 and over training.
9. **Against best-of-n.** Shown beside the main statistic: best-of-n on the base samples at the checkpoint's mean pass rate. At equal KL a trained policy has spent some of its shift on things other than passing, so it tends to sit inside the frontier whatever it learned; that comparison is reported but decides nothing.
10. **How much of the shift is selection-like (descriptive; my proposal, please check).** For one prompt with base pass probability p and checkpoint pass probability q, and false-positive shares c₀ and c among rewarded samples:

    KL(checkpoint ‖ base) = d(q ‖ p) + q · d(c ‖ c₀) + remainder,

    where d is the two-outcome KL. The first term is what pure selection would cost to reach the same pass rate, the second is the part spent on changing the mix of wrong and right programs among passers, and the remainder is everything else. It needs the KL estimate from §5.
11. **Training-time trajectories**, descriptive only: per 100-step window from the re-scored rollouts, and within task across visits.

## 7. Gate 2

Before any Stage B run, record in `notes/decisions.md` the main statistic, the chosen setting and the commit of the analysis code.

| What the pilot shows at step 400 | Reading | Next step |
| --- | --- | --- |
| V1 at Zhang's settings falls outside his five-seed range | The harness differs from his | Find the difference first (tonight's run is inside the range) |
| No Stage A run moves the held-out pass rate by 5 points with formatting intact | Full fine-tuning at 1.5B does not move in this harness | The spec's path: one 7B LoRA PC run, with a dated decision first |
| PC's main statistic is above zero and above V1's in both seeds | The positive control works | Pre-register, then the grid |
| PC above V1, V3 not | Reward coverage matters; visibility alone is not shown at this size | Pre-register with V3 − V1 as the main contrast and PC as the anchor |
| V1's main statistic is itself above zero | Stronger training raises wrong-among-rewarded even at Zhang's visibility | A result about his "flat" finding; the grid's contrasts become V3 − V1 and PC − V1 |
| PC's pass rate moves but its statistic stays inside the "nothing was trained" spread | Selection-like at this size | Two seeds cannot stop the grid on their own; decide between more PC seeds and the 7B run |

## 8. Cost

- **Stage A, what is left:** held-out evaluations of A0 and A1 and the two base reference samples, about 10 minutes each on an H200 slice, plus CPU scoring. A3 later: about 1.5 A6000-hours.
- **Stage B:** three training runs (PC twice, V3) at about 75 minutes each, one at a time because the A6000 node has 12 CPU cores. Four evaluations: under 1 GPU-hour.
- **CPU scoring:** 16 jobs of 8 cores per evaluation, off the A6000 node.
- **Disk:** about 26 GB of checkpoints per run until evaluated.

## 9. Decisions for you

1. **Gate 1:** proceed to the pilot?
2. **Training strength.** Run the pilot's cells at learning rate 1e-5 (otherwise Zhang's settings)? It passes the movement rule, with the formatting clause read as "not worse" (§3). It means the main cells no longer run at Zhang's exact settings; his settings remain the replication anchor. My recommendation: yes, and track completion length as a covariate. The alternative is one more probe at 3e-6 to look for a setting that moves at least 5 points with less change in style.
3. **Main comparison.** Replace "at matched KL" in the spec's primary endpoint with the within-task statistic in §6 item 2, and keep KL as a description? My recommendation: yes. The alternative keeps matched KL as primary, which is conservative to the point of rarely being able to show an effect.
4. **Next GPU step.** With your approval of this draft: the positive control (PC) at 1e-5, two seeds, then V3. That needs the Phase 2 implementation plan first (PC's reward wrapper and its replay test).
5. **GPU type.** Train on the A6000 (the tested path) and evaluate each checkpoint on the GPU type of its baseline audit. Both audits exist, so evaluation can use H200 slices when the A6000 node is busy. Training on an H200 slice is untested.
6. **Left out of the pilot:** HumanEval+ transfer (its prompts need their own renderer) and the V0 cell. Both come back for the grid.
