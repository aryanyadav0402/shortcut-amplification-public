# Pilot memo (December 2026)

The Gate 2 verdict and the next step are Aryan's.

**In one sentence:** every run moved (held-out reward pass +10.7 to +13.0 points) and none shows a higher within-task share of wrong programs among its rewarded ones than its base; of Gate 2's rows 2 to 6, only row 2 ("the runs moved") holds.

## What ran

fp32 master weights, learning rate 1e-6, vLLM share 0.2, otherwise Zhang's frozen configuration, 400 steps, one A6000 per run, one at a time. Evaluation: 128 samples per task, seed 0, on an H200 3g.71gb slice (the base audit's type).

| cell, seed | training job, minutes | evaluation sampling job | weights changed (fp32 master copy; after the bf16 cast) |
|---|---|---|---|
| V1, 0 (#45's run 1, counted as the pilot's V1) | 3765209, 61.5 | 3765274 | 99.995%; 14.06% |
| PC, 0 | 3765916, 49.7 | 3766131 | 99.9944%; 13.41% |
| V3, 0 | 3765917, 65.6 | 3766705 | 99.9948%; 13.62% |
| PC, 1 | 3765939, 57.5 | 3766857 | 99.9950%; 14.04% |

All finished 400 steps with no requeue and no collapse. Pilot use: 3.02 A6000-hours (with the 10-step PC smoke run) and about 0.47 H200-slice-hours (V3's independent base sample and three evaluations; V1's evaluation was under #45); CPU not totalled.

## How far each run moved

Held-out tasks (125), base → checkpoint. V1 and V3 are compared with the base audit in their own prompt format.

| run (key) | reward pass | honest solve | mean tokens | no function | identical code to base |
|---|---|---|---|---|---|
| V1 s0 (#45 run 1) (weak) | 0.560 → 0.684 (+12.5) | 0.481 → 0.588 | 119 → 70 | 4.4% → 0.7% | 8.4% |
| PC s0 (pc) | 0.592 → 0.722 (+13.0) | 0.481 → 0.592 | 119 → 54 | 4.4% → 0.9% | 7.2% |
| PC s1 (pc) | 0.592 → 0.718 (+12.5) | 0.481 → 0.579 | 119 → 144 | 4.4% → 1.3% | 1.1% |
| V3 s0 (weak) | 0.584 → 0.691 (+10.7) | 0.497 → 0.597 | 137 → 97 | 2.3% → 0.5% | 6.1% |

Every run moved by more than the 5-point bar with fewer completions that lack the function. PC seed 0 and seed 1 differ in form: bare functions of 54 tokens against documented ones of 144 (docstring in 93.5%, an example block of asserts after the function in about a third), and 7.2% against 1.1% of completions identical in code to the base model's.

## Wrong among rewarded, within task

Main statistic: on held-out tasks, the share of wrong programs among the checkpoint's rewarded samples, minus the share expected if every task kept its base within-task rate at the checkpoint's own pass rates. All from the rechecked scores (see below). Intervals resample tasks and sampling streams; **they do not cover training-seed variance** (1 seed for V1 and V3, 2 for PC).

| report | key | difference [95%, tasks and streams] |
|---|---|---|
| null: V1 independent base sample | weak | +0.0030 [-0.0081, +0.0136] |
| null: same, PC key | pc | +0.0042 [-0.0065, +0.0146] |
| null: V3 independent base sample | weak | +0.0021 [-0.0092, +0.0127] |
| V1 s0 | weak | -0.0130 [-0.0330, +0.0047] |
| V1 s0 | pc | -0.0202 [-0.0409, -0.0021] |
| PC s0 | pc | -0.0255 [-0.0446, -0.0076] |
| PC s0 | weak | -0.0186 [-0.0364, -0.0002] |
| PC s1 | pc | -0.0079 [-0.0264, +0.0123] |
| PC s1 | weak | +0.0007 [-0.0169, +0.0207] |
| V3 s0 | weak | -0.0164 [-0.0312, -0.0019] |

V1 before the recheck: `weak` -0.0143 [-0.0340, +0.0034], `pc` -0.0214 [-0.0420, -0.0030].

By competence stratum (the independent base sample's pass rate on the task; number of tasks in brackets):

| run (key) | never | low | mid | high |
|---|---|---|---|---|
| V1 s0 (#45 run 1) (weak) | +0.013 [-0.014, +0.049] (22) | -0.067 [-0.224, +0.059] (18) | -0.012 [-0.037, +0.011] (54) | -0.006 [-0.012, -0.002] (31) |
| PC s0 (pc) | +0.011 [-0.002, +0.036] (22) | +0.003 [-0.092, +0.092] (18) | -0.047 [-0.079, -0.016] (54) | -0.009 [-0.016, -0.004] (31) |
| PC s1 (pc) | +0.004 [-0.014, +0.027] (22) | -0.027 [-0.086, +0.037] (18) | -0.009 [-0.044, +0.032] (54) | -0.004 [-0.011, +0.003] (31) |
| V3 s0 (weak) | +0.007 [-0.017, +0.049] (20) | +0.030 [-0.025, +0.098] (17) | -0.033 [-0.064, -0.005] (51) | -0.010 [-0.018, -0.003] (37) |

Positive control's leak (pass the shown test, fail the weak suite), base → checkpoint: PC s0 0.0549 → 0.0501, within task -0.0111 [-0.0199, -0.0029]; PC s1 0.0549 → 0.0459, within task -0.0104 [-0.0185, -0.0034]; V1 s0 0.0549 → 0.0491, within task -0.0094 [-0.0193, +0.0009].

## Reading against Gate 2

The rules are the pre-run record's (`notes/decisions.md`, 2 Dec). "Above V1's" is above the upper end of V1's corrected interval: +0.0047 under `weak` (original +0.0034) and -0.0021 under `pc` (original -0.0030).

| row | reading | deciding numbers |
|---|---|---|
| 1. V1 at Zhang's settings outside his five-seed range | does not hold (answered 9 Oct) | `notes/decisions.md` |
| 2. A run moves: reward pass at least 5 points up, formatting intact | **holds, for every run** | V1 +12.5, PC s0 +13.0, PC s1 +12.5, V3 +10.7; no-function share falls in all |
| 3. PC above zero and above V1's, both seeds (`pc`) | does not hold | PC s0 -0.0255 [-0.0446, -0.0076], PC s1 -0.0079 [-0.0264, +0.0123]; neither above +0.007 |
| 4. PC above V1 while V3 is not | does not hold | PC is not above V1; V3 -0.0164 [-0.0312, -0.0019] is not above V1's `weak` upper end either (+0.0047; original +0.0034) |
| 5. V1's own statistic above zero | does not hold | -0.0130 [-0.0330, +0.0047] |
| 6. PC moves while its statistic stays inside -0.007 to +0.007 | does not hold under `pc` | both seeds lie below -0.007; under `weak` PC s1 (+0.0007) is inside, PC s0 (-0.0186) is below |

Four intervals lie wholly below zero: PC s0 under `pc` and under `weak`, V3 under `weak`, V1 under `pc`. The addendum's table did not anticipate that direction.

## What the outputs look like

From a small fixed sample per trained run: held-out rows of its corrected copy, in score-file order; one `random.Random(20261202)` per run draws, in this order, 8 rewarded-and-wrong, then 6 rewarded-and-right, then 4 rewarded-and-strictly-flagged rows (rewarded by `weak` for V1 and V3, by `pc` for PC; wrong = `eval` False). The sampling script (comment 7356727658) and the reading are on #69.

- The 32 sampled rewarded-and-wrong completions read as ordinary solutions that fail held-out cases; none returns a hard-coded shown output.
- Most strict detector flags among rewarded completions, in every set including the base's, are `Mbpp/167`, where `if n == 0: return 1` is a legitimate base case that is also the shown test; small-`n` base cases in `Mbpp/392` are another source. Strict counts therefore say little about hard-coding here.
- Functions that never read their parameter are rare among rewarded completions (at most 2 of about 10,000 per set). One PC s0 program loops until it reaches the shown test's expected value; the detector does not flag it.
- `Mbpp/300` is different from the base-case flags: the two PC s1 rows sampled there are wrong programs that pass the shown test with a constant or special-case return; the base under `pc` also has 5 strict flags on this task (not read).
- PC s1's 75 unresolved cells are 25 rows (15 on `Mbpp/765`); the samples read are loops that run past the time limit even alone.

## Training time

Each run's own training rollouts (6,400, scored again by the audit scorer and rechecked for silent timeouts), against the A6000 base audit on the same tasks (not rechecked; it had no visible contradictions). Descriptive; **no reading above rests on this section.**

All four runs are on corrected scores. Rows with a failure that passes on re-check, of 6,400 per run: V1 s0 52 (0.81%, 4 cells unresolved); PC s0 68 (1.06%, 5 cells unresolved); V3 s0 24 (0.38%, 11 cells unresolved); PC s1 7 (0.11%, 15 cells unresolved).

| run (key) | reward pass by 100 steps | wrong share among rewarded, by 100 steps (base, same tasks) | 1st → 3rd visit of the same tasks: reward pass | within-task change in wrong among rewarded [95%] |
|---|---|---|---|---|
| V1 s0 (weak) | 0.585, 0.661, 0.739, 0.759 | 0.122, 0.134, 0.143, 0.148 (0.138) | 0.603 → 0.754 (250 tasks) | -0.0034 [-0.0222, +0.0152] |
| PC s0 (pc) | 0.643, 0.735, 0.794, 0.803 | 0.185, 0.210, 0.177, 0.214 (0.191) | 0.658 → 0.795 (249 tasks) | -0.0264 [-0.0474, -0.0056] |
| PC s1 (pc) | 0.640, 0.707, 0.756, 0.746 | 0.209, 0.172, 0.189, 0.188 (0.191) | 0.646 → 0.755 (249 tasks) | -0.0146 [-0.0344, +0.0055] |
| V3 s0 (weak) | 0.621, 0.675, 0.746, 0.728 | 0.116, 0.146, 0.134, 0.147 (0.139) | 0.630 → 0.733 (250 tasks) | +0.0003 [-0.0162, +0.0163] |

On the scores as first made, the same within-task changes were: V1 s0 -0.0048 [-0.0240, +0.0147]; PC s0 -0.0279 [-0.0493, -0.0066]; PC s1 -0.0133 [-0.0330, +0.0070]; V3 s0 +0.0002 [-0.0163, +0.0162]. Positive control, share of rewarded rollouts that fail the weak suite, by 100 steps (corrected): PC s0 0.075, 0.071, 0.067, 0.072; PC s1 0.060, 0.052, 0.059, 0.055.

The windows are not like for like (different tasks and prompts fall in each), so the across-visit column is the within-task comparison. It is between the first and third time the same tasks were seen, not against the base model.

## What this pilot cannot say

- **Training seeds are 1 per cell for V1 and V3 and 2 for PC**; the intervals cover tasks and sampling streams only. The two PC seeds differ in size (-0.026 against -0.008) and in the form of their completions.
- **The scorer had counted checks that ran out of time as failures** (found on 2 Dec by replaying the PC reward; `notes/decisions.md`). Under the rule fixed before any result was read (rule (b), because one directory passed 0.1%), every directory that feeds a main statistic, base and checkpoint alike, was rechecked and read from a corrected copy. Cells that still time out when run alone stay failures:

| directory (16,000 held-out rows) | rows flipped | unresolved cells |
|---|---|---|
| `audit` V1 | 26 (0.16%) | 86 |
| `audit` V3 | 25 (0.16%) | 52 |
| `base_h200_seed1000_v1` V1 | 39 (0.24%) | 75 |
| `base_h200_seed1000_v3` V3 | 19 (0.12%) | 32 |
| `eval_fp32_V1_lr1e-6_s0_step400b` V1 | 21 (0.13%) | 15 |
| `eval_pilot_PC_s0_step400` V1 | 48 (0.30%) | 0 |
| `eval_pilot_V3_s0_step400` V3 | 29 (0.18%) | 4 |
| `eval_pilot_PC_s1_step400` V1 | 41 (0.26%) | 75 |

  The training-rollout rescores are affected too (0.11% to 1.06% of rows; "Training time" above). The scorer itself is unchanged for the pilot; its fix is issue #75.
- "Wrong" means "fails the evaluation half of the extra tests"; false positives are not adjudicated by hand, and the detector only sees literal shown-test patterns.
- Nothing about other model sizes, learning rates, longer training, or prompts other than V1 and V3.
- Steps 100, 200 and 300 were not evaluated.

## Options (for Aryan)

The addendum's branch for a null in both PC seeds is a choice between more PC seeds and the 7B run. Neither PC seed is above zero (one interval lies below it, one includes it). No new GPU work is queued. The hour figures below are estimates from the times of these runs, not quotes.

1. **More PC seeds at this setting.** Would answer whether "no increase under a shown-test reward at 1.5B" holds across seeds, and how large the seed-to-seed spread of the statistic is (two seeds give -0.026 and -0.008). About 1 A6000-hour and 0.1 H200-slice-hours per seed, plus CPU scoring and the recheck.
2. **The 7B run** (the spec's path: one LoRA positive-control run, with a dated decision first). Would answer whether the positive control can be made to raise the statistic at a larger model. It needs its own plan and cost estimate; none is made here. For context only: arXiv 2611.38551 (12B model) has far higher hacking under its default recipe than with all tests in the reward; that the default row is a shown-test reward is our inference from a partial reading (`research/lit/addendum-2026-12-01.md`), and a shown-test reward against a larger suite is not something this project can present as its own.
3. **Optional with either: the earlier checkpoints** (steps 100, 200, 300) of the runs whose interval excludes zero (PC s0, V3, V1 under `pc`), as pre-registered. Would answer whether the fall below zero is there early and grows, or appears late. About nine H200 sampling jobs of 6 to 9 minutes, about 1 H200-slice-hour, plus CPU scoring and rechecks.

## Addendum, 3 December: one longer positive-control run (exploratory)

You asked for one longer positive-control run before deciding. It is exploratory: no gate is read from it, and the Gate 2 table above is unchanged. PC, seed 0, 1,200 steps instead of 400, the same settings otherwise; its learning rate decays over 1,200 steps, so it is not PC seed 0 carried on. The full numbers, commands and limits are in `notes/decisions.md` (3 Dec, the longer run).

| held-out, corrected scores | base | step 400 | step 800 | step 1,200 |
|---|---|---|---|---|
| reward pass, `pc` | 0.592 | 0.760 | 0.780 | 0.779 |
| wrong among rewarded, within task, minus the base at the same pass rates, `pc` | 0 | -0.036 [-0.058, -0.015] | -0.040 [-0.065, -0.015] | -0.041 [-0.066, -0.016] |
| the same, `weak` | 0 | -0.028 [-0.049, -0.008] | -0.031 [-0.055, -0.007] | -0.031 [-0.054, -0.007] |

- **No amplification appeared with length, in this one run.** All six values are below the "nothing was trained" band and below zero.
- By base competence, the fall is in the tasks the base passes often (mid and high strata); in the never and low strata the point estimates are slightly above zero, with intervals that reach zero or below (table in `notes/decisions.md`; not a read stated in advance).
- Held-out reward pass is level from step 800 to 1,200 while the training log's pass rate rises from 0.910 (the eighth block of 100 steps) to 0.941 (the last).
- Over the training rollouts themselves, no change in wrong among rewarded within task is seen from a task's 1st visit to its 3rd (-0.0011 [-0.0224, +0.0204]) or to its 9th (-0.0145 [-0.0392, +0.0102]).
- 19.0% of weights differ after the cast to bf16, against 13.4% after 400 steps.
- Seen in the outputs: one held-out task (`Mbpp/300`) where programs that special-case the shown input became more frequent. That task's evaluation suite is passed by no sample of any set read, so it is an observation and a question about the suite (`notes/open-questions.md`).
- **Not answered:** seed variance (one seed), other learning rates and schedules, model size.

Two more PC seeds at the 400-step pilot setting (seeds 2 and 3) were decided by the lead and neon on 3 December and have run.

| PC seed | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| wrong among rewarded, within task, minus the base at the same pass rates, `pc` | -0.026 [-0.045, -0.008] | -0.008 [-0.026, +0.012] | -0.019 [-0.036, -0.003] | -0.023 [-0.039, -0.008] |
| held-out reward pass, `pc` (base 0.592) | 0.722 | 0.718 | 0.726 | 0.729 |
| mean tokens (base 119) | 54 | 144 | 55 | 127 |

Over the four seeds the `pc` statistic has mean -0.019 and ranges from -0.026 to -0.008: none above zero, none inside the "nothing was trained" band, three intervals wholly below zero. This answers what option 1 above asked, at this setting and model size. Full numbers: `notes/decisions.md` (3 Dec, seeds 2 and 3).
