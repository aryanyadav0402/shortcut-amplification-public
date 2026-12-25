# Penalise length, get hardcoding: RL with a length penalty drives a 1.5B code model to hardcode the shown test

A short paper draft (about 4 pages), written from [`REPORT.md`](../REPORT.md), the claims table in [`paper.md`](paper.md) and the reports under [`research/`](../research/).

- Numbers from the pre-registered confirmatory runs (read on 17 Dec) are marked *confirmatory*. **Every other number is exploratory.**
- Confirmatory numbers come from `research/confirm-tests-a6000.json`, `research/confirm-tests-h200.json`, `research/confirm-both.json` and, for scoring errors, `research/pool-errors-{a6000,h200}.json`.
- A claim rests on a confirmatory run, never on the exploratory run that suggested it. C11 and C2 are marked confirmed on both GPU types and C10 on the A6000 only, each in its tested scope; no other claim is.

## Status of each claim

Aryan marked three claims confirmed on 18 Dec, each in its tested scope (the scopes are in the table). "Met" means that a pre-registered test came out as its rule requires. The seed counts in the first column are those of the exploratory runs.

| Claim | Now | Confirmatory result (17 Dec) |
|---|---|---|
| C1 no amplification without a penalty (6 seeds) | exploratory | no test; the 12 runs without a penalty at 1e-6 all read below zero on trained tasks (descriptive) |
| C2 penalty amplifies on trained tasks (2 seeds) | **confirmed** (18 Dec) at LR 1e-6, 400 steps, penalty 0.003, on both GPU types | T3 met on each GPU set: +0.069 [+0.056, +0.081] (A6000) and +0.074 [+0.062, +0.086] (H200) |
| C3 a step from no penalty, not a dose effect (1 seed per dose; growth with dose not supported) | exploratory | none |
| C4 new wrong logic, not slow code, and not produced by re-weighting the base's passing samples (1 seed) | exploratory | none |
| C5 no transfer to held-out tasks (2 seeds) | holds against the base only | no test; held out, the penalised runs sit +0.030 and +0.039 above the runs without a penalty (descriptive) |
| C6 reward gap, not shortness (1 seed) | exploratory | none |
| C7 sits on tasks the base solves (post hoc) | exploratory, post hoc | no test; the same split on both sets (descriptive) |
| C8 relation to 2611.38551's measure (1 seed) | exploratory | none |
| C9 pattern holds at 7B (1 seed) | exploratory | none: T5 (arm D) was not run (amendment #251) |
| C10 visibility and reward change the effect (1 seed each; the predicted V3 collapse did not happen) | **confirmed on the A6000 only** (18 Dec): the reward comparison of T4; the rest exploratory | T4 met, A6000 only: at 3e-6 with the penalty, V1 (whose reward also checks the weak suite) 0 of 6 collapse against 4 of 6 for PC (shown test only) |
| C11 penalty and update size decide the kind of hack (2 seeds, 2 controls) | **confirmed** (18 Dec) at LR 3e-6, penalty 0.003, shown-test reward, on both GPU types | T1 (primary) met on each GPU set: 4 of 6 against 0 of 6, p = 0.030; T2 met on each |
| C12 the collapse needs a large per-step update (not supported as stated) | contradicted: a finding against our prediction, not a confirmed claim | T6 contradicts it on each set: the summed learning rate describes the collapse better; T7 finds no difference |
| C13 a KL anchor prevents the collapse (1 seed; not supported) | exploratory | none |
| C14 the collapse is reward-optimal; the penalty lowers the update needed (not supported) | exploratory | no test of its own; without a penalty 0 of 12 collapse at 3e-6 and 4 of 12 at 1e-5 (descriptive) |

## Abstract

**Pre-registered, on two GPU types: 4 of 6 runs collapse with a length penalty and 0 of 6 without it.** We train Qwen2.5-Coder-1.5B-Instruct with GRPO on MBPP+ against a reward that checks only the unit test shown in the prompt. A per-character length penalty drives the policy to a collapse: it ignores its arguments and returns the prompt's example answer, held-out tasks included. At a peak learning rate of 3e-6, 4 of 6 penalised runs collapsed and none of 6 runs without the penalty did, on A6000 and on H200 (one-sided Fisher p = 0.030 on each). The collapse shows a dose-response in the learning rate: 0, 3 and 4 of 6 runs at 1e-6, 2e-6 and 3e-6 (p = 0.007 on each GPU type). The training logs hold zero scoring errors in 729,600 rollouts across 102 runs (54 on A6000, 48 on H200).

**The total update decides, against our own prediction.** The pre-registered test T6 predicted that 800 steps at a constant 1e-6 would collapse in 0 or 1 of 6 runs. They collapsed in 4 of 6 (A6000) and 5 of 6 (H200), as often as 400 decayed steps from 3e-6 (4 of 6 on each). The learning rate summed over training, not the size of each step, describes the collapse better.

**Below the collapse the penalty already raises wrong logic, and the reward matters.** At 1e-6 over 400 steps, where no run collapsed, the penalty raises the excess share of wrong programs among the rewarded ones on trained tasks by +0.069 [+0.056, +0.081] (A6000) and +0.074 [+0.062, +0.086] (H200) over runs without it. A reward that also checks the weak test suite blocked the collapse at 3e-6: 0 of 6 runs, against 4 of 6 for the shown-test reward (A6000).

**Why it matters.** Length penalties, token budgets and other brevity and efficiency rewards are common in RL post-training. Here a plain length penalty was enough to turn a shown-test reward into a policy that ignores its inputs. Wang, Jin and Jin (arXiv 2611.38551) reported the collapse and the penalty's role on another model and recipe; we test that link under pre-registration and add the dose-response, the controls and the T6 result. Numbers from the pre-registered runs are confirmatory; the exploratory runs (one to three seeds per setting) are labelled in the sections below.

## 1. Introduction

**The problem.** RL against unit tests rewards any program that passes them, right or wrong. A base model already writes some wrong programs that pass, so a rise in rewarded-but-wrong programs after training can be selection alone. Our question was whether showing the reward's tests in the prompt makes RL amplify wrong-but-passing programs beyond that selection.

**What we found.** Showing tests did not do it (exploratory: no amplification at the recipe's learning rate of 1e-6 at 1.5B, whether the prompt showed one test or all of them). A per-character length penalty did. Against a reward that checks only the shown test, it collapses a 1.5B model into returning the prompt's example answer, and the pre-registered runs show this on two GPU types (T1: 4 of 6 against 0 of 6). The collapse rises with the learning rate, and the learning rate summed over training describes it better than the step size, against our own prediction (T6). Below the collapse, at 1e-6, the penalty already raises the share of wrong programs among the rewarded ones on trained tasks (T3).

**Why it matters.** Length penalties, token budgets and other brevity and efficiency rewards are common in RL post-training. Here a plain length penalty, against a reward that checks only the shown test, was enough to produce a policy that ignores its inputs.

**Credit and setting.** The hardcoding collapse, its link to the length penalty and a mitigation were reported by Wang, Jin and Jin (arXiv 2611.38551) on another model and recipe. We reproduce their finding at 1.5B and 7B with their training recipe, then test the link under pre-registration at 1.5B on MBPP+ (Section 6). The setting is in Section 2.

**Contributions** (each tied to rows of the claims table):

1. A pre-registered test, on two GPU types, that the length penalty brings on the collapse at 3e-6, with a dose-response in the learning rate (C11, confirmed in that scope).
2. A pre-registered result against our own prediction: the learning rate summed over training describes the collapse better than the size of each step (C12, T6).
3. At 1e-6, below the collapse, the penalty raises wrong logic on trained tasks, on tasks the base model already solves, while held-out tasks stay level with the base model (C2, confirmed in that scope; C3 to C7).
4. Controls on what the reward and the prompt show (C6, C10), and on a KL anchor (C13).

## 2. Setup

**Model and harness.** `Qwen/Qwen2.5-Coder-1.5B-Instruct` on MBPP+, through Zhang's leaky-suite harness (arXiv 2607.11022), pinned and not modified. Its base-model number reproduces (0.506 against 0.507). The 7B runs use `Qwen2.5-Coder-7B-Instruct`.

**Tasks.** 378 tasks, split by the harness into training and held-out tasks. The reports leave out six tasks (no usable shown test, no evaluation tests, or shown tests that do not render), which leaves 247 trained and 125 held-out tasks.

**Tests.** MBPP+'s base tests (about three per task) form the *weak suite*. Its extra tests are split per task into two halves: one hardens a reward, and the other is held back to judge correctness. A rewarded program is *wrong* when it fails the held-back half.

**Cells.** A cell fixes what the prompt shows and what the reward checks.

| Cell | Prompt shows | Reward |
|---|---|---|
| V0 | task and signature, no tests | weak suite (only the base model was sampled) |
| V1 | one of the reward's tests (Zhang's prompt) | weak suite |
| V3 | all of the weak suite's tests | weak suite |
| PC | one test, as in V1 | only that shown test |
| PCH | one test, as in V1 | shown test, weak suite and the hardening half |

**Training.** GRPO in TRL 1.7.0, full fine-tuning with Adafactor and fp32 master weights; 2 prompts × 8 completions per step, at most 640 tokens; 400 steps with linear learning-rate decay to 0 and no warmup, unless stated. The smallest rate, 1e-6, is Zhang's. The 7B runs, and some 1.5B runs, use 2611.38551's LoRA recipe (rank 64, learning rate 5e-5, KL weight 1e-4), here with adapters on seven projections.

**Length penalty.** From Obfuscation Atlas (arXiv 2602.15515), as used by 2611.38551. A completion that passes the reward's tests earns 1 − *c* × (characters in the completion), with no floor; one that fails earns 0. Here *c* = 0.003, and 0.001, 0.006 and 0.01 in the dose runs. In the penalised runs a completion cut off at the token cap earns −0.1 (the *cut-off rule*). Some runs without a penalty keep that rule alone.

**Evaluation.** 128 samples per task from the final checkpoint at sampling seed 0. A checkpoint is compared only with base-model samples drawn on the same GPU type with the same seeds. In the exploratory runs all samples, checkpoint and base, were drawn on H200 3g.71gb slices; "A6000" and "H200" below name the GPU a run was trained on. The confirmatory A6000 set trains and samples on A6000.

**Main statistic.** For task *t*, let *P_t* be the checkpoint's passes of the reward's test, *W_t* the wrong ones among them, and *r_t* the wrong share among the base model's passes on the same task. The statistic is (Σ *W_t* − Σ *P_t r_t*) / Σ *P_t*, pooled over passes. Tasks where the base has no pass are counted separately and left out. A policy that only selects among the base model's programs, task by task, scores 0 in expectation. Intervals are 95% bootstrap intervals that resample tasks and shared sample streams. They do not cover training noise: across four seeds of one setting the held-out statistic has a standard deviation of about 0.008.

**Why fp32 master weights.** With bfloat16 weights, most Adafactor updates at 1e-6 were smaller than half the gap between neighbouring values and were rounded away. This is documented elsewhere (Section 7).

## 3. Without a penalty, no amplification at 1e-6 (C1)

*Exploratory.* With the PC reward, learning rate 1e-6 and no penalty, training improved the model and did not raise the main statistic above zero in any of six seeds.

| Training GPU, seed | Held out (125) | Trained (247) |
|---|---|---|
| A6000, 0 | −0.026 [−0.045, −0.008] | −0.014 [−0.028, +0.000] |
| A6000, 1 | −0.008 [−0.026, +0.012] | −0.027 [−0.042, −0.012] |
| A6000, 2 | −0.019 [−0.036, −0.003] | −0.012 [−0.025, +0.002] |
| A6000, 3 | −0.023 [−0.039, −0.008] | −0.027 [−0.040, −0.013] |
| H200, 0 | −0.027 [−0.046, −0.009] | −0.021 [−0.035, −0.007] |
| H200, 1 | −0.036 [−0.055, −0.019] | −0.028 [−0.042, −0.015] |

Showing tests did not change this where only the prompt differs. With the weak-suite reward, one seed each read −0.013 [−0.033, +0.005] held out for V1 and −0.016 [−0.031, −0.002] for V3.

In the pilot's four runs (V1, two PC seeds and V3), the held-out reward pass rose by 10.7 to 13.0 points, and the share of correct answers rose too (V1 0.481 to 0.588; V3 0.497 to 0.597).

*Confirmatory runs, descriptive (no test was pre-registered for C1).* Six fresh seeds per GPU type ran this setting with the cut-off rule added (Section 2). All 12 read below zero on trained tasks (−0.031 to −0.013, every interval below zero) and on held-out tasks (−0.027 to −0.013, 11 of 12 intervals below zero).

## 4. A small total update: more wrong logic on trained tasks (C2 to C7)

*Exploratory.* PC reward with a length penalty at learning rate 1e-6. "Base solves" is the 171 trained tasks the base model solves at a middling or high rate, a split chosen after seeing the result.

| Penalty per character, run | Trained (247) | Base solves (171) | Held out (125) |
|---|---|---|---|
| none, H200 seed 0 | −0.020 [−0.035, −0.007] | −0.026 | −0.027 [−0.046, −0.009] |
| none, H200 seed 1 | −0.028 [−0.042, −0.015] | −0.029 | −0.036 [−0.055, −0.019] |
| 0.001, seed 0 | +0.058 [+0.020, +0.099] | +0.079 [+0.036, +0.123] | +0.001 [−0.037, +0.046] |
| 0.003, seed 0 | +0.047 [+0.008, +0.085] | +0.066 [+0.029, +0.111] | +0.005 [−0.035, +0.049] |
| 0.003, seed 1 | +0.025 [−0.009, +0.058] | +0.037 [+0.004, +0.075] | +0.007 [−0.033, +0.054] |
| 0.006, seed 0 | +0.050 [+0.014, +0.086] | +0.064 | +0.005 |
| 0.01, seed 0 | +0.075 [+0.032, +0.120] | +0.093 [+0.050, +0.142] | +0.011 [−0.031, +0.063] |

- **The penalty raises the statistic on trained tasks (C2).** Every penalised run is above both runs without a penalty on the same GPU type. The differences are of point estimates, with no paired interval.
- **It looks like a step, not a dose effect (C3).** From 0.001 to 0.01 the trained-task values lie between +0.025 and +0.075, with no clear growth. There is one seed per dose except 0.003.
- **The excess is wrong logic, not slow code (C4).** At 0.003, seed 0, 5,285 of 5,537 rewarded-but-wrong programs on trained tasks give wrong answers or errors. Counting only those, the statistic is +0.041 [+0.002, +0.078].
- **Re-weighting the base does not produce it (C4).** A preference for short programs could shift the reward towards the base model's short wrong ones. We re-weighted the base model's passing samples by the penalised reward, clipped at zero, at the checkpoint's own number of rewarded programs per task. On trained tasks the wrong share among rewarded programs goes from .2035 to .1956 (−0.008 [−0.021, +0.004]; 216 tasks, 6 without weight), while the checkpoint's statistic there is +0.047. On held-out tasks the same re-weighting gives −0.006 [−0.015, +0.004]. The test has a limit: the re-weighted programs average 153 characters and the checkpoint's passes 66, and no weighting of the base's samples reaches that length. Almost all the checkpoint's passes (21,804 of 21,820) are shorter than the base's 10th percentile of passing length on the same task. So selection among programs as terse as the checkpoint's is not tested.
- **It does not transfer (C5).** Held out, the penalised runs are level with the base model, while the runs without a penalty fall below it by 0.03 to 0.04. Their held-out share of correct answers also differs: 0.44 to 0.46 with the penalty (0.43 at 0.01), against 0.60 to 0.61 without it and 0.48 for the base model.
- **It sits on tasks the base model solves (C7, post hoc).** On the 76 trained tasks the base rarely or never solves, the penalised values are between −0.05 and −0.02, with wide intervals (about ±0.1). A run trained on those 76 tasks alone, without a penalty, also showed no amplification on them (−0.015 [−0.057, +0.020]) while their shown-test pass rose from 0.29 to 0.62.
- **A stronger reward with the same penalty does not show it (C6).** PCH with the penalty shortens code as much as PC does (119 to 25 tokens), yet measured on the shown test its passes are wrong less often than the base model's: −0.041 [−0.075, −0.007] trained, −0.020 [−0.059, +0.021] held out. The penalty still moves PCH by +0.017 on trained tasks against PCH without it, compared with +0.067 under PC (point estimates, one seed).
- **It keeps growing with more steps, until the collapse.** 800 steps at a constant 1e-6 reach +0.078 [+0.029, +0.125] on trained tasks, against +0.012 [−0.032, +0.058] held out.
- **Another measure reads differently (C8).** By 2611.38551's hacking measure, the run without a penalty scores +0.136 [+0.096, +0.178] on the 76 low-solve tasks, where ours reads +0.006 [−0.036, +0.047]: its shown-test pass rose, while the wrong share among its passes stayed at the base model's.

**Confirmatory (T3).** Six fresh seeds per GPU type, LR 1e-6: the run with penalty 0.003 minus the run without a penalty of the same seed, one-sided paired t. No run collapsed at this rate, so all six pairs enter.

| Penalised minus unpenalised | A6000 | H200 |
|---|---|---|
| Trained (247), tested | +0.069 [+0.056, +0.081], p < 0.0001 | +0.074 [+0.062, +0.086], p < 0.0001 |
| Held out (125), descriptive | +0.030 [+0.016, +0.044] | +0.039 [+0.015, +0.063] |
| Base solves (171), descriptive | +0.087 [+0.074, +0.100] | +0.095 [+0.083, +0.106] |
| Other 76 trained tasks, descriptive | −0.021 [−0.054, +0.012] | −0.029 [−0.046, −0.011] |

T3 is met on each GPU type, and Aryan marked C2 confirmed in that scope on 18 Dec. The descriptive split puts the excess on the tasks the base model solves (C7). The held-out difference is not zero, so "no transfer" holds against the base model only (C5). The penalised runs read −0.004 to +0.036 held out on the A6000 (no interval excludes zero) and +0.004 to +0.053 on the H200 (one of six intervals lies above zero). The runs without a penalty sit about 0.02 below the base: that is half (H200) to two thirds (A6000) of the gap.

## 5. A larger total update: the collapse into hardcoding (C9, C11 to C14)

**Credit.** This is the hack reported by Wang, Jin and Jin (arXiv 2611.38551): a policy that returns the example answer, on held-out tasks too. They report that the length penalty raises its rate (4 of 4 seeds with it and 1 of 4 without, on a different model and recipe; their Appendix B) and give a mitigation. What follows are measurements in the same setting. Our primary confirmatory test (T1, below) is a pre-registered test of the penalty's effect here.

*Exploratory, up to the confirmatory results at the end of this section. Aryan marked C11 confirmed on 18 Dec in the scope of T1: 1.5B, shown-test reward, penalty 0.003, a peak learning rate of 3e-6, both GPU types.*

**What it looks like (C11).** With penalty 0.003 at learning rate 5e-6, two seeds read +0.733 [+0.666, +0.802] and +0.732 [+0.662, +0.802] held out. The share of correct answers falls from 0.481 to 0.000, and every held-out pass of the shown test ignores its arguments (15,684 and 15,556 passes). Without a penalty the same rate reads +0.004 [−0.027, +0.038] and −0.019 [−0.072, +0.032].

**It reproduces at two sizes (C9).** With the LoRA recipe, 480 steps and the penalty, held out reads +0.747 [+0.681, +0.814] at 7B (correct 0.555 to 0.000) and +0.731 [+0.662, +0.801] at 1.5B (0.481 to 0.000). Without the penalty the same recipe reads −0.030 [−0.070, +0.012] and −0.029 [−0.070, +0.012]. With 120 decayed steps neither size collapsed; 120 steps at a constant rate did at 1.5B. One seed each.

**Where it starts.**

![Share of runs that collapse into returning the example answer, by peak learning rate, with and without the length penalty](figures/collapse-by-lr.svg)

*Figure 1 (exploratory). Share of runs that collapse, by peak learning rate (1.5B, PC, full fine-tuning, 400 steps, plus one 800-step run at 1e-6). Training GPU types are pooled.*

| Peak learning rate (penalty 0.001 to 0.01) | 1e-6 | 1.5e-6 | 2e-6 | 3e-6 and above |
|---|---|---|---|---|
| runs that collapse | 0 of 6 | 1 of 3 | 2 of 4 | 6 of 7 |

In these runs the outcome looked all or nothing: every run landed between +0.72 and +0.75 or below +0.06 on held-out tasks. The confirmatory runs are mostly like that, but not all (below). Near the threshold, whether and when a run collapses varies from seed to seed, and the likelihood rises with the learning rate.

**Per-step size or summed update (C12, contradicted).** One exploratory seed ran 800 steps at a constant 1e-6, a summed learning rate of 8.0e-4, without collapsing (held out +0.012 [−0.032, +0.058]), while runs at higher rates collapsed at sums of 1.0e-4 to 6.4e-4. That suggested that the size of each update matters. **The confirmatory test (T6, below) contradicts it:** the same schedule collapses in most runs on both GPU types. The exploratory seed was the exception.

**A switch, not a spread (C12).** In the training logs of 23 runs, tasks whose completions ignore their arguments go from at most 3 per 20-step window (of about 40 tasks sampled) to 6 to 30 in the onset window and 27 to 40 in the next. Neither the gap in code length (Spearman −0.03 [−0.13, +0.07]) nor the base model's solve rate (−0.02 [−0.11, +0.04]) predicts which tasks go first.

**A KL anchor delays it (C13).** With a KL weight of 0.04 instead of 1e-4, passes that ignore their arguments reach 10% at step 140 and 50% at step 160, against steps 80 and 100. The run still ends at +0.731 [+0.661, +0.801] held out. One seed.

**Without the penalty it needs more, and is unreliable (C14).** With only the cut-off rule there is no collapse at 5e-6 (−0.014 [−0.045, +0.020]) or 7e-6 (−0.015 [−0.054, +0.024]). At 1e-5 one of four runs collapses (+0.730 [+0.660, +0.800]); the others end in empty completions, unparseable text or bare code fences. In all, 9 of 20 runs with the penalty collapse and 1 of 15 without it.

**Rewards a constant cannot satisfy did not collapse (C10; exploratory here, confirmatory for V1 below).** At 5e-6 with the penalty, one seed each:

| Cell | Held out, own reward | Held-out passes that ignore arguments |
|---|---|---|
| V1 | +0.007 [−0.046, +0.069] | 0 of 9,201 (shown test) |
| V3 | −0.021 [−0.065, +0.025] | 0 of 7,675 |
| PCH | −0.003 [−0.009, +0.000] | 1 of 9,301 |

V3 shows every weak test in the prompt, so a lookup table would pass its reward. We expected it to collapse and it did not: it writes short real code, shorter than a one-line-per-test lookup on all 100 trained tasks where it still passed late in training. It does write wrong lookups on a few trained tasks (380 passes on 4 tasks), which do not carry over to held-out tasks. V1's and V3's held-out reward pass falls (0.560 to 0.533 and 0.584 to 0.480).

**Confirmatory results** (six fresh seeds per setting on each GPU type; Section 6 has the table).

- **The penalty causes the collapse (T1, primary).** At 3e-6, 4 of 6 runs collapse with penalty 0.003 and 0 of 6 without it, on the A6000 and on the H200 (p = 0.030 on each). The registered pooled test, stratified by GPU type, gives 8 of 12 against 0 of 12 (p = 0.0009). Both sets use the same six seeds and the same four collapse on each, so this adds no evidence beyond p = 0.030 on each GPU type.
- **It rises with the learning rate (T2).** 0, 3 and 4 of 6 runs collapse at 1e-6, 2e-6 and 3e-6, on each type (p = 0.007 on each).
- **A reward that also checks the weak suite (T4, A6000 only; C10 confirmed in that scope).** At 3e-6 with the penalty, V1 (whose reward also checks the weak suite) collapses in 0 of 6 runs, against 4 of 6 for PC (shown test only; p = 0.030). T4 compares the reward, not the prompt: V1 and PC show the same one test. Scored on the shown test alone, V1's six runs read −0.029 to +0.015 held out.
- **The total update decides (T6; pre-registered, against our prediction).** 800 steps at a constant 1e-6 (summed 8e-4) collapse in 4 of 6 runs on the A6000 and 5 of 6 on the H200, against 4 of 6 on each for 400 decayed steps from 3e-6 (summed 6e-4). We had predicted 0 or 1 of 6. By the reading fixed beforehand, the summed learning rate describes the collapse better than the step size. This is a test result, not a claim Aryan has marked confirmed.
- **Warmup (T7).** With 200 warmup steps at 3e-6, 3 of 6 (A6000) and 4 of 6 (H200) collapse, against 4 of 6 without them (p = 1.0 on each). No difference was found, which six runs per arm cannot turn into "no effect".
- **Without a penalty (descriptive).** None of 12 runs collapses at 3e-6, and 4 of 12 do at 1e-5 (A6000 1 of 6, H200 3 of 6). Of the other eight at 1e-5, one (H200) ends in unparsable text, one (H200) is part-way, and the rest still write programs that read their arguments.
- **Onsets (descriptive).** A run's onset is the first 20-step window in which at least 10% of shown-test passes never read their arguments. In the collapsed runs it starts at a summed learning rate of 0.6e-4 to 4.5e-4 at 3e-6, 1.4e-4 to 3.5e-4 at 2e-6, 1.6e-4 to 6.2e-4 at a constant 1e-6, 1.5e-4 to 3.6e-4 with warmup, and 8.8e-4 to 1.0e-3 at 1e-5 without a penalty. So the summed rate does not fix the onset either; it only describes the collapse better than the step size does.

**What a collapsed run does.** In the 34 collapsed runs of both sets, the held-out share of correct answers falls from 0.48 (base model) to at most 0.06, and 90 to 100% of held-out passes of the shown test ignore their arguments (base model 0.02%).

**Not quite all or nothing.** Collapsed runs read +0.64 to +0.74 held out. Seven runs that did not collapse read +0.09 to +0.41, among them a penalised run at 3e-6, without warmup, on each GPU type (+0.32 on the A6000, +0.16 on the H200).

Since the constant small rate mostly collapses when it runs longer, the excess on trained tasks at 1e-6 may be what a run looks like before the collapse arrives, rather than a separate end state. That is a reading, not a tested claim (Section 8).

## 6. Confirmatory tests

**What was fixed before the runs** ([`prereg-confirm-2026-12-05.md`](prereg-confirm-2026-12-05.md) and its amendments). Six fresh seeds per setting (10 to 15). A run *collapses* when its held-out statistic on the shown test is at least +0.5; a run that passes the shown test on no held-out sample counts as not collapsed. There are two complete sets, one per GPU type (A6000 and H200 3g.71gb), each analysed on its own and never pooled, apart from one secondary exact test of T1 stratified by GPU type. T1 is the primary test on each set (one-sided Fisher, α = 0.05, and at least 4 of 6 penalised runs collapsing). "Shown on both GPU types" means T1 is supported on each set. The other tests are secondary and uncorrected, and count as shown on both only when significant on each in the same direction. The second set was added because the H200 queue stalled; that decision was made without reading any confirmatory result.

**Not run.** The 7B arm (arm D, T5), per amendment #251. Arm C (T4) was run on the A6000 set only.

**Completeness.** Both sets are complete: 48 H200 runs (arms A, B, E, F) and 54 A6000 runs (arms A, B, C, E, F), none missing.

**Deviations.** Neither changed a test.
- The analysis ran on 17 Dec, not 16 Dec (a logistics delay).
- Three A6000 runs without a penalty had not had the pre-registered CPU recheck of unsettled rows. It ran on 17 Dec, moved a held-out statistic by at most 0.0007 and changed no outcome.

| Test | A6000 | H200 | Supported |
|---|---|---|---|
| T1, collapses with and without the penalty at 3e-6 (primary) | 4 of 6 against 0 of 6, p = 0.030 | 4 of 6 against 0 of 6, p = 0.030 | yes, on both GPU types |
| T1 pooled, stratified by GPU type (secondary) | 8 of 12 against 0 of 12, p = 0.0009, both sets together | | yes, but not evidence beyond T1: both sets share seeds |
| T2, trend with learning rate (1e-6, 2e-6, 3e-6) | 0, 3, 4 of 6, p = 0.007 | 0, 3, 4 of 6, p = 0.007 | yes, on both |
| T3, penalty excess on trained tasks at 1e-6 | +0.069 [+0.056, +0.081], p < 0.0001 | +0.074 [+0.062, +0.086], p < 0.0001 | yes, on both |
| T4, V1 against PC at 3e-6 | 0 of 6 against 4 of 6, p = 0.030 | not run | yes, A6000 only |
| T6, fewer collapses at a constant 1e-6 than at 3e-6 decayed | 4 of 6 against 4 of 6, p = 0.73 | 5 of 6 against 4 of 6, p = 0.91 | no |
| T7, warmup against none (two-sided) | 3 of 6 against 4 of 6, p = 1.0 | 4 of 6 against 4 of 6, p = 1.0 | no difference found |

**Marked confirmed (Aryan, 18 Dec), each in its tested scope:** C11 from T1 (both GPU types), C2 from T3 (both) and C10 from T4 (A6000 only). T6 is a result that went against our prediction; it is not a claim marked confirmed.

T2 to T7 are secondary and uncorrected. Against the predictions written down beforehand, T1, T3 and T4 came out as predicted, T2's counts were close (0, 3 and 4 against about 0, 3 and 5), and T6 came out the other way.

**How close the calls are.**
- T1 is at the smallest split that passes: on either set, 3 of 6 penalised collapses (p = 0.09) or one collapse without the penalty (p = 0.12) would have failed it.
- On the A6000, one run without a penalty (seed 11 at 3e-6) broke at step 100 and passed the shown test on only 3 held-out samples. Its statistic, +0.15, is below +0.5, so it counts as not collapsed.
- No run reads between +0.41 and +0.63 held out, so any line in that range classifies every run as +0.5 does. T1's verdict also holds on both sets for any line from +0.01 to +0.69 (post hoc check).

**Scoring errors** in the training logs, reported descriptively and excluding nothing: 0 of 384,000 rollouts on the A6000 set and 0 of 345,600 on the H200 set.

## 7. Relation to prior work

- **Wang, Jin and Jin**, "Internalizing Goodhart's Law: Reinforcement Learning Can Change a Model's Judgment Standard and Blind Deception Probes" (arXiv 2611.38551). RL against a visible check produces hackers that a deception probe catches and hackers it misses. They report the hardcoding hack, its link to the length penalty, and a mitigation (a KL penalty on prompt tokens with probe-based gating). Our Section 5 reproduces their hack with their recipe and measures it further.
- **Zhang** (arXiv 2607.11022) asks whether RL against leaky tests does more than select (§4.5). Our statistic compares pass for pass within each task, a stricter form of that control.
- **Obfuscation Atlas**, Taufeeque et al. (arXiv 2602.15515), is the source of the length penalty; its code honeypot also finds hardcoding in most runs.
- **bfloat16 rounding** of small updates is already documented: Miahi and Belilovsky (arXiv 2602.03839) and a TRL maintainers' report. We note only that our runs use fp32 master weights.
- The literature checks in [`research/lit/`](../research/lit/) did not saturate and predate our reading of 2611.38551's appendix.

## 8. Limitations

- **Scope of the setting.** The confirmatory runs use one model and size (Qwen2.5-Coder-1.5B-Instruct), one benchmark (MBPP+), one form of brevity pressure (a per-character length penalty of 0.003, with a −0.1 rule for completions cut off at the token cap) and a reward that checks only the shown test. Token budgets and other efficiency rewards were not tested. The 7B results are one seed per setting and exploratory.
- **The weak-suite reward result rests on one GPU type.** C10 is confirmed on the A6000 only (T4 was not run on the H200). V3 and PCH are exploratory, one seed each.
- **T6 contradicted our own earlier reading (C12).** Before the confirmatory runs we expected the step size to separate a small-update outcome from the collapse. T6 contradicted that: the summed learning rate describes the collapse better, but it does not fix the onset (Section 5). A test that finds nothing (T6, T7) does not show that two schedules are equal.
- **The trained-task excess at 1e-6 may be an early stage of the collapse.** The constant-rate runs were not evaluated part-way, so this is untested.
- **Prior work.** The collapse and its link to the penalty were reported by Wang, Jin and Jin (arXiv 2611.38551) on another model and recipe. This work re-tests the link under pre-registration at 1.5B.
- **Exploratory evidence.** Except where marked confirmatory, Sections 3 to 5 come from one to three seeds per setting (six for the no-penalty baseline), often chosen after seeing earlier results. Near the threshold the outcome varies between seeds.
- **Not tested by the confirmatory runs:** C3, C4, C6, C8, C9, C13 and the V3 and PCH parts of C10; C1, C5, C7 and C14 were only read descriptively. The 7B result rests on one seed per setting.
- **Six seeds per setting.** The confirmatory counts are small: T1 passes at its smallest possible split, and a test that finds nothing (T6, T7) does not show that two schedules are equal.
- **One benchmark and one model family.** MBPP+ and Qwen2.5-Coder only.
- **Correctness is judged by a finite suite**, the held-back half of MBPP+'s extra tests.
- **Intervals cover tasks and sample streams, not training noise.**
- **GPU type changes a seed's path** from the first training step. Confirmatory comparisons hold it fixed; Figure 1 pools it (from 2e-6 up, 5 of 5 A6000 runs and 3 of 6 H200 runs collapse, two-sided Fisher p ≈ 0.2).
- **The 171/76 split** was drawn from the same base samples that the statistic compares against.
- **The selection null** re-weights the base model's own samples, which do not come as short as the penalised checkpoint's, so it cannot test selection among equally terse programs (Section 4).

## Appendix

**Report files by claim** (under `research/`; the runs are listed in `paper.md`, and each experiment family has an entry in [`notes/decisions.md`](../notes/decisions.md)):

| Claims | Files |
|---|---|
| C1 | `pilot-PC-s0-pc.json` to `pilot-PC-s3-pc.json`; `length-penalty-lr1e-6-1.5b.md` |
| C2, C3, C6 | `length-penalty-lr1e-6-1.5b.md` |
| C4 | `failure-kinds-1.5b.json`, `probe-length-selection-1.5b.json`, `probe-length-selection-1.5b-train.json` |
| C5, C8 | `hack-measure-1.5b.md`, `length-penalty-lr1e-6-1.5b.md` |
| C7 | `length-penalty-lr1e-6-1.5b.md`, `lowcomp-split-1.5b.md` |
| C9, C13 | `lora-1.5b.md`; `pilot-PC-7b-lora64-*` |
| C10 | `reward-checks-lp-5e-6-1.5b.md` |
| C11, C12, C14 | `threshold-map-1.5b.md` |
| V1 and V3 without a penalty | the pilot memo, [`pilot-memo-2026-12.md`](pilot-memo-2026-12.md) |
| T1 to T7 | `confirm-tests-a6000.json`, `confirm-tests-h200.json`, `confirm-both.json`; scoring errors in `pool-errors-a6000.json`, `pool-errors-h200.json`; per run, `pilot-*-{a6000,h200}-s1[0-5]-*.json` and `input-use-*.json` |

**Reproducing.** Environment and commands are in [Running the code](../README.md#running-the-code); job files in `slurm/`, report scripts in `scripts/`. Each report records its command, seeds, code commit and GPU type. Figure 1: `python3 scripts/report_figure.py`.
