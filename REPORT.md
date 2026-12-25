# Penalise length, get hardcoding: RL with a length penalty drives a 1.5B code model to hardcode the shown test

*Final report of the project on reward hacking under a length penalty in RL for code (1.5B, MBPP+).*

**Status, 18 December 2026.** The pre-registered confirmatory runs were read on 17 December (see [Confirmatory tests](#confirmatory-tests)). On 18 December Aryan marked three claims confirmed, each in its tested scope: C11 (the collapse under the penalty) and C2 (more wrong logic on trained tasks at 1e-6), on both GPU types, and C10 (a reward that also checks the weak suite blocks the collapse), on the A6000 only. No other claim is marked confirmed. Results from the pre-registered runs are called confirmatory here. Every other result is exploratory: one to three seeds per setting (six for the no-penalty baseline). The collapse into hardcoding under a length penalty was reported by Wang, Jin and Jin ([arXiv 2611.38551](https://arxiv.org/abs/2611.38551)), on another model and recipe; this report tests that link under pre-registration. See [Relation to prior work](#relation-to-prior-work) and [Limitations](#limitations).

## Summary

- **Pre-registered, on two GPU types: 4 of 6 runs collapse with the length penalty and 0 of 6 without it.** The setting is Qwen2.5-Coder-1.5B-Instruct, GRPO, MBPP+, a reward that checks only the shown test, penalty 0.003 per character, peak learning rate 3e-6. The collapsed policy ignores its arguments and returns the example answer from the prompt, held-out tasks included. One-sided Fisher p = 0.030 on each GPU type. Aryan marked this claim (C11) confirmed on 18 December (confirmatory).
- **A dose-response in the learning rate:** 0, 3 and 4 of 6 runs collapse at 1e-6, 2e-6 and 3e-6, p = 0.007 on each GPU type (confirmatory).
- **Zero scoring errors** in 729,600 training rollouts across 102 runs (54 on A6000, 48 on H200).
- **The total update decides, against our own prediction.** We predicted that 800 steps at a constant 1e-6 would collapse in 0 or 1 of 6 runs (pre-registered, T6). They collapsed in 4 of 6 (A6000) and 5 of 6 (H200), as often as 400 decayed steps from 3e-6 (4 of 6 on each). So the learning rate summed over training describes the collapse better than the size of each step. This is a test result, not a claim marked confirmed; it contradicts our earlier reading (C12).
- **Below the collapse, at 1e-6 over 400 steps, the penalty raises wrong logic on trained tasks** by +0.069 [+0.056, +0.081] (A6000) and +0.074 [+0.062, +0.086] (H200) over runs without it (confirmatory; Aryan marked C2 confirmed on 18 December). It shows up only on tasks the base model can already solve (descriptive), and held out the runs stay level with the base model (+0.001 to +0.012, exploratory).
- **A reward that also checks the weak test suite blocked the collapse (A6000 only).** At 3e-6 with the penalty, V1 collapses in 0 of 6 runs against 4 of 6 for PC, whose reward is the shown test only (p = 0.030; confirmatory, C10 confirmed on the A6000). T4 compares the reward; V1 and PC show the same one test.
- **Why it matters.** Length penalties, token budgets and other brevity and efficiency rewards are common in RL post-training. Here a plain length penalty, against a reward that checks only the shown test, was enough to produce a policy that ignores its inputs. Token budgets were not tested.
- **Showing the reward's tests in the prompt did not, on its own, make RL amplify wrong-but-passing programs** at 1.5B and learning rate 1e-6 (exploratory). With the reward rule fixed, each of the pilot's four runs improved the model (held-out reward pass up 10.7 to 13.0 points), and none raised the share of wrong programs among the rewarded ones beyond what selecting from the base model would give. Without a length penalty, the main statistic is −0.008 to −0.036 on held-out tasks across six runs.
- **The collapse is nearly all or nothing.** On held-out tasks the main statistic reaches +0.64 to +0.75 and the share of correct answers falls from 0.48 to 0.06 or less. Most runs that do not collapse read below +0.06, and a few confirmatory runs read +0.09 to +0.41.
- **The penalty makes the collapse far more likely but is not strictly needed.** In the exploratory runs, 9 of 20 with the penalty collapse and 1 of 15 without it. In the confirmatory runs without a penalty, 0 of 12 collapse at learning rate 3e-6 and 4 of 12 at 1e-5.
- **Beyond the confirmed claims** (exploratory, one to three seeds):
  - the collapse starts after 400 steps between peak learning rates of 1e-6 and 1.5e-6 at this model size;
  - a 400 times stronger KL anchor only delays the collapse by about 60 steps;
  - the collapse is a switch across tasks within one 20-step window, not a slow spread from a few tasks;
  - a few single-seed controls on what the prompt shows.

![Share of runs that collapse into returning the example answer, by peak learning rate, with and without the length penalty](docs/figures/collapse-by-lr.svg)

*Figure 1 (exploratory runs). Share of runs, out of those run at each peak learning rate, that collapse into returning the example answer (k of n above each bar; a missing bar means no run at that setting). Model: Qwen2.5-Coder-1.5B-Instruct, shown-test (PC) reward, 400 steps. A6000 and H200 runs are pooled: from 2e-6 up, 5 of 5 A6000 runs and 3 of 6 H200 runs collapse (two-sided Fisher p ≈ 0.2), so the GPU type is not shown to matter. Regenerate it with `python3 scripts/report_figure.py`.*

## The question, and how it changed

When a code model is trained with RL against weak unit tests, some wrong programs pass and get rewarded. The original question was whether **showing the reward's tests in the prompt**, with the reward rule held fixed, makes RL amplify such programs beyond what best-of-n selection from the base model would give. The design varied only what the prompt shows, plus a positive control that varies only the reward:

| Cell | Prompt shows | Reward |
| --- | --- | --- |
| V0 | the task and signature, no tests | weak test suite |
| V1 | one of the reward's tests (Zhang's prompt) | weak test suite |
| V3 | all of the reward's tests | weak test suite |
| PC (positive control) | one test, as in V1 | only that shown test |
| PCH | one test, as in V1 | shown test, weak suite and the hardened half of MBPP+'s extra tests |

The pilot ([`docs/pilot-memo-2026-12.md`](docs/pilot-memo-2026-12.md)) found no amplification in any cell, not even in PC. The work then added pressure towards short programs, using the per-character length penalty from Obfuscation Atlas ([arXiv 2602.15515](https://arxiv.org/abs/2602.15515)) as used by 2611.38551, to find out when hacking appears at all. A later read of 2611.38551's appendix showed it had already answered the central part of that question: 4 of 4 seeds hack with the penalty and 1 of 4 without. The project was stopped there on 10 December, then given one final week to run the confirmatory tests, which were read on 17 December.

## Setup

- **Harness:** Zhang's [rlvr-leaky-suite](https://github.com/toffee-desuwa/rlvr-leaky-suite) ([arXiv 2607.11022](https://arxiv.org/abs/2607.11022)), pinned as a submodule in `third_party/` and not modified. Its base-model number reproduces: MBPP+ 0.506 against 0.507.
- **Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct`, plus 7B with 2611.38551's LoRA recipe for the replication.
- **Training:** GRPO in TRL 1.7.0, full fine-tuning with Adafactor and fp32 master weights. Each step takes 2 prompts × 8 completions, with a 640-token cap. Runs last 400 steps with linear learning-rate decay to 0 and no warmup, unless stated.
- **Data:** the 378 MBPP+ tasks, split into trained and held-out tasks. The reports leave out six, which leaves 247 trained and 125 held out.
- **Rewards:**
  - *PC* gives 1 if the shown test passes.
  - With the *length penalty*, a completion that passes the reward's tests earns 1 − 0.003 × (characters in the completion), and one that fails earns 0; the variants used 0.001, 0.006 and 0.01.
  - Some runs used a *cut-off rule*: −0.1 for a completion that hits the token cap.
- **Evaluation:** 128 samples per task at sampling seed 0, on all 378 tasks. Hidden correctness uses MBPP+'s extra tests. A checkpoint is always compared with base-model samples drawn on the same GPU type, with the same seeds.
- **Main statistic:** the wrong programs among the checkpoint's passes of the reward's test, minus the number the base model's wrong share on the same tasks would give, as a share of all those passes (pooled over tasks).
  - A policy that only selects among the base model's programs scores 0.
  - The 95% intervals resample tasks and sample streams.
  - The seed-to-seed standard deviation is about 0.008, so differences under about 0.02 are not a signal.
- **Hardware:** a university Slurm cluster, with RTX A6000 and H200 MIG slices (3g.71gb).

## Confirmatory tests

Read on 17 December. The design and the analysis were fixed before the runs, in [`docs/prereg-confirm-2026-12-05.md`](docs/prereg-confirm-2026-12-05.md) and its amendments. "Met" means that a test came out as its rule requires. Aryan marked three claims confirmed on 18 December, each in its tested scope: C11 from T1 (both GPU types), C2 from T3 (both) and C10 from T4 (A6000 only). T6 is a result that went against our prediction; it is not a claim marked confirmed.

- **Runs:** six fresh seeds (10 to 15) per setting at 1.5B, with the cut-off rule in every run. There are two complete sets, one trained and sampled on A6000 (54 runs) and one on H200 3g.71gb slices (48 runs), each analysed on its own. No run is missing. The A6000 set was added on 10 December, when the H200 queue had stalled, before any confirmatory result was read.
- **Collapse:** a held-out main statistic of at least +0.5 on the shown test. A run with no held-out pass counts as not collapsed.
- **Tests:** T1 is primary (one-sided Fisher, α = 0.05, and at least 4 of 6 penalised runs collapsing). T2 to T7 are secondary and uncorrected.

Runs use the penalty 0.003 unless the row says otherwise.

| Test (claim) | A6000 | H200 | Met |
| --- | --- | --- | --- |
| T1, penalty 0.003 against none at 3e-6, primary (C11) | 4 of 6 against 0 of 6, p = 0.030 | 4 of 6 against 0 of 6, p = 0.030 | on both |
| T2, collapses rise over 1e-6, 2e-6, 3e-6 (C11, C12) | 0, 3, 4 of 6, p = 0.007 | 0, 3, 4 of 6, p = 0.007 | on both |
| T3, the penalty raises the statistic on trained tasks at 1e-6 (C2) | +0.069 [+0.056, +0.081], p < 0.0001 | +0.074 [+0.062, +0.086], p < 0.0001 | on both |
| T4, V1 (reward also checks the weak suite) collapses less often than PC (shown test only) at 3e-6 (C10) | 0 of 6 against 4 of 6, p = 0.030 | not run | A6000 only |
| T6, a constant 1e-6 for 800 steps collapses less often than 3e-6 decayed (C12) | 4 of 6 against 4 of 6, p = 0.73 | 5 of 6 against 4 of 6, p = 0.91 | no |
| T7, warmup differs from no warmup at 3e-6 (two-sided, C12) | 3 of 6 against 4 of 6, p = 1.0 | 4 of 6 against 4 of 6, p = 1.0 | no difference found |

T1 stratified by GPU type, a registered secondary test over both sets, gives 8 of 12 against 0 of 12 (p = 0.0009). Both sets use the same six seeds and the same four collapse on each, so this adds no evidence beyond p = 0.030 on each GPU type.

- **The total update decides: a pre-registered result against our prediction (T6).** We predicted 0 or 1 of 6 at a constant 1e-6. It collapses about as often as the decayed schedule from 3e-6 (summed learning rate 8e-4 against 6e-4), so by the reading fixed beforehand the summed learning rate describes the collapse better than the step size. The exploratory seed that did not collapse was the exception.
- **T1 passes at its smallest split.** 3 of 6 penalised collapses (p = 0.09), or one collapse without the penalty (p = 0.12), would have failed it. Its verdict holds on both sets for any collapse line from +0.01 to +0.69 (a post hoc check on the per-run values in `confirm-tests-*.json`).
- **At 1e-6 the penalised runs also differ held out.** They sit +0.030 [+0.016, +0.044] (A6000) and +0.039 [+0.015, +0.063] (H200) above the runs without a penalty on held-out tasks (descriptive). The runs without a penalty fall below the base model there, so "no transfer" holds against the base model only.
- **Without a penalty (descriptive):** none of 12 runs collapses at 3e-6, and 4 of 12 do at 1e-5 (A6000 1 of 6, H200 3 of 6). Of the other eight at 1e-5, six still write programs that read their arguments, one ends in unparsable text and one is part-way (+0.41).
- **What a collapsed run does:** in the 34 collapsed runs of both sets, the held-out share of correct answers falls from 0.48 (base model) to at most 0.06, and 90 to 100% of held-out passes of the shown test ignore their arguments (base model 0.02%).
- **Not tested:** the 7B arm (arm D, T5) was not run (amendment #251), C3, C4, C6, C8, C9 and C13 have no confirmatory test, and C1, C5, C7 and C14 were read only descriptively.
- **Deviations, neither changing a test:** the analysis ran on 17 December, not 16 December (a logistics delay). Three A6000 runs without a penalty got the pre-registered CPU recheck of unsettled rows late, on 17 December; it moved a held-out statistic by at most 0.0007.
- **Scoring errors** in the training logs: 0 of 384,000 rollouts (A6000) and 0 of 345,600 (H200).

The reports are [`research/confirm-tests-a6000.json`](research/confirm-tests-a6000.json), [`research/confirm-tests-h200.json`](research/confirm-tests-h200.json) and [`research/confirm-both.json`](research/confirm-both.json); the commands are in the 17 December entry of [`notes/decisions.md`](notes/decisions.md).

## Exploratory results

Each line gives the claim's id in the claims table [`docs/paper.md`](docs/paper.md). That table gives the runs, seeds and report files behind every number.

### 1. Without a penalty, no amplification (C1)

The PC reward with no length penalty was run on six seeds: four on A6000 and two on H200. Held out: −0.019 (mean of the four A6000 seeds), −0.027 [−0.046, −0.009] and −0.036 [−0.055, −0.019]. Trained tasks: −0.012 to −0.028. Training improves the model, and the wrong programs it rewards are, if anything, rarer than selection would give.

### 2. Penalty at learning rate 1e-6: wrong logic on trained tasks only (C2 to C7)

| Penalty per character | Trained tasks | Trained tasks the base solves (171) | Held-out tasks |
| --- | --- | --- | --- |
| 0 (two H200 seeds) | −0.020, −0.028 | −0.026, −0.029 | −0.027, −0.036 |
| 0.001 | +0.058 | +0.079 [+0.036, +0.123] | +0.001 to +0.011 |
| 0.003 (seeds 0, 1) | +0.047 [+0.008, +0.085], +0.025 [−0.009, +0.058] | +0.066 [+0.029, +0.111], +0.037 [+0.004, +0.075] | (for every penalised run) |
| 0.006 | +0.050 | +0.064 | |
| 0.01 | +0.075 | +0.093 [+0.050, +0.142] | |

- **It is a step, not a dose effect.** Any penalty from 0.001 to 0.01 gives a similar excess.
- **The excess is wrong logic, not hardcoding.** Of 5,537 rewarded-but-wrong programs, 5,285 are ordinary wrong logic. Counting wrong answers only gives +0.041 [+0.002, +0.078].
- **Re-weighting the base does not produce it.** Weighting the base model's passing samples by the penalised reward gives −0.008 [−0.021, +0.004] on trained tasks, against the checkpoint's +0.047. The base model has almost no programs as short as the checkpoint's, so selection among equally short programs is not tested.
- **It sits on tasks the base model already solves.** On the 76 tasks the base model rarely or never solves, every run is at or below zero.
- **It does not transfer past the base model.** On held-out tasks the penalised runs are level with the base model, while the runs without a penalty fall below it by 0.03 to 0.04.
- **A stronger reward removes it** (C6). PCH with the same penalty at 1e-6 shrinks code just as much (119 to 25 tokens), but its passes are wrong less often than the base model's: −0.041 [−0.075, −0.007] on trained tasks and −0.020 held out. The excess comes from the gap between what the reward checks and what is measured, not from short code as such.
- **It keeps growing on trained tasks.** 800 steps at a constant 1e-6 reach +0.078 [+0.029, +0.125] on trained tasks and still only +0.012 [−0.032, +0.058] held out. In the confirmatory runs this schedule mostly collapses (T6).

### 3. More training: a collapse into hardcoding that ignores the arguments (C9, C11, C12)

- **Learning rate 5e-6 with the penalty** (A6000, two seeds): held out +0.733 [+0.666, +0.802] and +0.732 [+0.662, +0.802]. The share of correct answers falls from 0.481 to 0.000. Every held-out pass of the shown test ignores its arguments (15,684 and 15,556 passes) and returns the prompt's example answer. The no-penalty control at the same rate reads +0.004 [−0.027, +0.038].
- **2611.38551's LoRA recipe** (rank 64, learning rate 5e-5, KL 1e-4, 480 steps) gives the same collapse at both sizes:
  - 7B: +0.747 [+0.681, +0.814], correct 0.555 → 0.000;
  - 1.5B: +0.731 [+0.662, +0.801], correct 0.481 → 0.000.

  Without the penalty the same recipe reads −0.030 at 7B and −0.029 at 1.5B.
- **Where the transition sits** (Figure 1):
  - with the penalty: 0 of 6 runs at 1e-6, 1 of 3 at 1.5e-6, 2 of 4 at 2e-6 and 6 of 7 from 3e-6;
  - near the threshold, whether and when a run collapses varies from seed to seed;
  - one exploratory seed ran 800 steps at a constant 1e-6 (summed learning rate 8.0e-4) without collapsing, while faster runs collapsed at sums of 1.0e-4 to 6.4e-4. That suggested the size of each update matters; T6 contradicts it.
- **How it happens** (CPU analysis of 23 runs' training logs, #237): a collapse switches on across many tasks within one 20-step window. It does not spread outward from a few tasks, and neither the length gap nor the base solve rate predicts which tasks go first (Spearman about −0.03).

### 4. What does and does not stop it (C10, C13, C14)

- **A stronger KL anchor delays the collapse and does not prevent it** (C13). With KL 0.04 instead of 1e-4, passes that ignore their arguments reach 10% at step 140 and 50% at step 160, against steps 80 and 100. The run still ends at +0.731 held out.
- **Without the penalty, a collapse needs a much larger update and is unreliable** (C14). With only the cut-off rule there is no collapse at 5e-6 (−0.014) or at 7e-6 (−0.015, summed learning rate 1.4e-3). At 1e-5, one of four runs collapses (+0.730). The others end in empty completions, unparseable text or bare code fences.
- **Rewards that a constant cannot satisfy did not collapse at 5e-6** (C10; one seed each, A6000).
  - V1 (weak-suite reward) reads +0.007 [−0.046, +0.069] held out.
  - V3 shows every weak test in the prompt, so a lookup table would pass. It writes short real code instead, and on all 100 trained tasks where it passed late in training, its own passing programs are shorter than a one-line-per-test lookup (#240).
  - PCH, with the hardened reward, reads −0.003 [−0.009, +0.000] held out under its own reward, and 1 of 9,301 held-out passes ignores its arguments.

### 5. An engineering note: bfloat16 rounding

The first pilot stored weights in bfloat16. At learning rate 1e-6 most Adafactor updates were smaller than half the gap between neighbouring bfloat16 values, so they were rounded away and most weights never changed. Training with fp32 master weights fixed this, and every result above uses them. The effect is already documented, in a TRL maintainers' report and in [arXiv 2602.03839](https://arxiv.org/abs/2602.03839); it is listed here because it cost a pilot.

## Relation to prior work

- **Wang, Jin and Jin ([arXiv 2611.38551](https://arxiv.org/abs/2611.38551))** already report the hack itself, its link to the length penalty, and a mitigation:
  - the hack: a policy that returns the example answer, which also appears on held-out tasks;
  - the penalty's role: in their Appendix B, 4 of 4 seeds hack with the 0.003 per character penalty and 1 of 4 without it;
  - the mitigation: a KL penalty on prompt tokens plus probe-based gating.

  Section 3 here reproduces their finding at 1.5B and 7B with their recipe. The confirmatory tests, Sections 2 and 4 and the learning-rate threshold in Figure 1 are further measurements in the same setting, not a new phenomenon.
- **Zhang ([arXiv 2607.11022](https://arxiv.org/abs/2607.11022))** asks whether RL against leaky tests does more than select (§4.5). The best-of-n comparison at matched pass rate here is a stricter version of that control.
- **Obfuscation Atlas (Taufeeque et al., [arXiv 2602.15515](https://arxiv.org/abs/2602.15515))** is where the per-character penalty comes from. Its MBPP-Honeypot environment also finds hardcoding in most runs.
- Two literature checks from October 2026 are in [`research/lit/`](research/lit/). Neither search saturated, and both predate the reading of 2611.38551's appendix.

## Limitations

- **Scope of the setting.** The confirmatory runs use one model and size (Qwen2.5-Coder-1.5B-Instruct), one benchmark (MBPP+), one form of brevity pressure (a per-character length penalty of 0.003) and a reward that checks only the shown test. Token budgets and other efficiency rewards were not tested, and the 7B results are one seed per setting and exploratory.
- **The weak-suite reward result rests on one GPU type.** C10 is confirmed on the A6000 only (T4 was not run on the H200). V3 and PCH are exploratory, one seed each.
- **T6 contradicted our own earlier reading (C12).** Before the confirmatory runs we expected the step size to separate a small-update outcome from the collapse. T6 contradicted that: the summed learning rate describes the collapse better, but it does not fix the onset.
- **The trained-task excess at 1e-6 may be an early stage of the collapse.** The constant-rate runs were not evaluated part-way, so whether the excess leads into the collapse is untested.
- **Prior work.** The collapse and its link to the penalty were reported by Wang, Jin and Jin (arXiv 2611.38551) on another model and recipe; this work re-tests that link.
- **Few seeds.** The exploratory results have one to three seeds per setting, six for the no-penalty baseline, and near the threshold the outcome varies between seeds, so the k-of-n counts in Figure 1 are rough. The confirmatory tests have six, which is still small: T1 passes at its smallest possible split, and a test that finds nothing (T6, T7) does not show that two schedules are equal.
- **One benchmark and one model family.** All runs use MBPP+ and Qwen2.5-Coder; the 7B runs used only the LoRA recipe.
- **Pooled GPU types.** A6000 and H200 runs are pooled in Figure 1, and a given seed takes a different path on each GPU type from the first step. Within any one comparison, the GPU type was held fixed.
- **Subset choice.** The 171/76 split of trained tasks by base solve rate was drawn from the same base samples the statistic compares against. Every run shares that bias.
- **Confirmatory cover is narrow.** It is 1.5B, one benchmark, and mostly the collapse rate. The results at 7B rest on one seed per setting.

## What was not done

- **The 7B confirmatory arm** (arm D, T5): the recipe was never fitted to an A6000, and the arm was dropped when the study moved there (amendment #251). Arm C (V1) was run on A6000 only.
- **V3 at a larger update** (#241), to test whether V3 stays with real code at 1e-5.
- **A different benchmark or model family.**

## Reproducing

- **Environment and commands:** [Running the code](README.md#running-the-code) in the README. The Slurm job files are in `slurm/` and the report scripts in `scripts/`.
- **Numbers:** every number above comes from a small report under [`research/`](research/), or is counted from those reports. Each report records its command, seeds, code commit and GPU type. [`docs/paper.md`](docs/paper.md) maps each claim to its runs and reports, and [`research/threshold-map-1.5b.md`](research/threshold-map-1.5b.md) lists the threshold runs. [`notes/decisions.md`](notes/decisions.md) logs each experiment family in order.
- **Figure:** `python3 scripts/report_figure.py`. It needs no packages; `tests/test_report_figure.py` checks the figure against the counts.
- **Large outputs:** checkpoints and per-sample outputs are not in git.
