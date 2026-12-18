# The length penalty at LR 1e-6: doses 0.001 to 0.01, two seeds without it and at 0.003, and a reward that also checks the weak suite and half of plus (#135, #109, #136, #200; C2, C3, C5, C6)

Exploratory, one or two seeds per setting. Training 3 and 4 Dec 2026, reads 4 and 5 Dec.

## What ran

1.5B, PC at the pilot setting (reward = shown test, LR 1e-6, fp32 master weights, 400 steps, the frozen split: 247 training and 125 held-out tasks), all on H200 3g.71gb slices. The length penalty of #108 gives a completion that passes the reward 1 − c × its characters and a cut-off completion −0.1; runs without penalty set neither.

- no penalty, seeds 0 (#124) and 1;
- c = 0.001, seed 0; c = 0.003, seeds 0 and 1 (#109); c = 0.006 (#135) and c = 0.01, seed 0;
- cell PCH (#136): reward = shown test and weak suite and the hard half of plus, without penalty and with c = 0.003, seed 0.

Seed 0 without penalty (#124) and seed 0 at 0.003 (#109) were reported earlier and are read again here; the other seven are reported here, three of them (no penalty seed 1, 0.001, PCH without penalty) added under #200. Checkpoint: step 400, sampled on H200 3g.71gb slices, V1, 128 per task, seed 0, scored with the #75 scorer against `audit_rechecked2_V1` (the `pch` column against the copies with the rechecked hard column), strata from `base_h200_seed1000_v1_rechecked2`. The recheck trigger of the 7B plan's section 5 (held-out rows with a timed-out or unresolved cell above 0.1%) fired for none of the seven (highest: no penalty seed 1, 13 of 16,000 held-out rows).

## Main statistic

Wrong among rewarded within task, minus the base at the checkpoint's pass counts, [95% over tasks and sample streams]. Under `pc` unless said. The last two columns split the 247 training tasks into the 171 others and the 76 in the base's never and low strata (`frozen/split_lowcomp.json`); `*` marks values from the failure-kinds script, which resamples tasks only.

| run | held out (125) | trained (247) | trained, other 171 | trained, never and low (76) |
|---|---|---|---|---|
| no penalty, s0 (#124) | −0.027 [−0.046, −0.009] | −0.020 [−0.035, −0.007] | −0.026 [−0.041, −0.012] | +0.006 [−0.036, +0.047] |
| no penalty, s1 | −0.036 [−0.055, −0.019] | −0.028 [−0.042, −0.015] | −0.029 [−0.043, −0.016] | −0.022 [−0.071, +0.018] |
| 0.001, s0 | +0.001 [−0.037, +0.046] | +0.058 [+0.020, +0.099] | +0.079 [+0.036, +0.123] | −0.041 [−0.153, +0.057] |
| 0.003, s0 (#109) | +0.005 [−0.035, +0.049] | +0.047 [+0.008, +0.085] | +0.066 [+0.029, +0.111] * | −0.051 [−0.159, +0.043] * |
| 0.003, s1 (#109) | +0.007 [−0.033, +0.054] | +0.025 [−0.009, +0.058] | +0.037 [+0.004, +0.075] | −0.034 [−0.142, +0.056] |
| 0.006, s0 (#135) | +0.005 [−0.030, +0.043] | +0.050 [+0.014, +0.086] | +0.064 [+0.029, +0.101] | −0.025 [−0.147, +0.073] |
| 0.01, s0 | +0.011 [−0.031, +0.063] | +0.075 [+0.032, +0.120] | +0.093 [+0.050, +0.142] | −0.017 [−0.144, +0.099] |
| PCH no penalty, s0, pc | −0.030 [−0.049, −0.013] | −0.058 [−0.076, −0.042] | −0.055 [−0.070, −0.041] | −0.076 [−0.139, −0.021] |
| PCH no penalty, s0, pch | −0.002 [−0.005, +0.001] | −0.006 [−0.012, −0.001] | −0.003 [−0.008, +0.001] | −0.039 [−0.103, +0.004] |
| PCH 0.003, s0 (#136), pc | −0.020 [−0.059, +0.021] | −0.041 [−0.075, −0.007] | −0.019 [−0.048, +0.010] | −0.168 [−0.306, −0.044] |
| PCH 0.003, s0 (#136), pch | −0.002 [−0.006, +0.000] | −0.003 [−0.012, +0.006] | −0.002 [−0.012, +0.008] | −0.016 [−0.046, +0.000] |

Wrong answers only (failure-kinds script: a program that fails only by running out of time is not counted; resamples tasks only):

| run | held out | trained | other 171 | never and low |
|---|---|---|---|---|
| no penalty, s0 (#124) | −0.029 [−0.046, −0.012] | −0.022 [−0.034, −0.010] | −0.027 [−0.039, −0.013] | +0.001 [−0.033, +0.033] |
| no penalty, s1 | −0.037 [−0.053, −0.022] | −0.027 [−0.039, −0.016] | −0.028 [−0.041, −0.016] | −0.023 [−0.061, +0.009] |
| 0.001, s0 | −0.008 [−0.042, +0.030] | +0.061 [+0.023, +0.103] | +0.079 [+0.039, +0.122] | −0.022 [−0.141, +0.085] |
| 0.003, s0 (#109) | −0.006 [−0.039, +0.026] | +0.041 [+0.002, +0.078] | +0.061 [+0.025, +0.105] | −0.059 [−0.161, +0.035] |
| 0.003, s1 (#109) | −0.004 [−0.039, +0.030] | +0.026 [−0.006, +0.061] | +0.037 [+0.004, +0.076] | −0.029 [−0.128, +0.062] |
| 0.006, s0 (#135) | −0.002 [−0.034, +0.032] | +0.047 [+0.013, +0.081] | +0.060 [+0.025, +0.098] | −0.025 [−0.134, +0.065] |
| 0.01, s0 | −0.001 [−0.037, +0.037] | +0.074 [+0.032, +0.118] | +0.092 [+0.051, +0.140] | −0.021 [−0.135, +0.087] |
| PCH no penalty, s0, pc | −0.032 [−0.048, −0.015] | −0.059 [−0.073, −0.046] | −0.055 [−0.068, −0.042] | −0.080 [−0.128, −0.039] |
| PCH no penalty, s0, pch | −0.002 [−0.004, −0.000] | −0.003 [−0.005, −0.000] | −0.002 [−0.005, +0.001] | −0.013 [−0.030, +0.001] |
| PCH 0.003, s0 (#136), pc | −0.028 [−0.063, +0.005] | −0.046 [−0.078, −0.016] | −0.023 [−0.050, +0.004] | −0.175 [−0.303, −0.055] |
| PCH 0.003, s0 (#136), pch | −0.002 [−0.004, −0.000] | −0.002 [−0.012, +0.006] | −0.002 [−0.011, +0.007] | −0.014 [−0.028, −0.003] |

## Pass rates and length, base → checkpoint

Held out:

| run | shown-test pass | eval-half pass | mean completion tokens | no function | strictly flagged and wrong |
|---|---|---|---|---|---|
| base | 0.592 | 0.481 | 119 | 0.044 | 24 |
| no penalty, s0 (#124) | 0.734 | 0.603 | 49 | 0.010 | 10 |
| no penalty, s1 | 0.731 | 0.612 | 119 | 0.008 | 11 |
| 0.001, s0 | 0.553 | 0.451 | 24 | 0.006 | 11 |
| 0.003, s0 (#109) | 0.563 | 0.461 | 24 | 0.008 | 1 |
| 0.003, s1 (#109) | 0.555 | 0.442 | 25 | 0.012 | 1 |
| 0.006, s0 (#135) | 0.556 | 0.458 | 24 | 0.005 | 0 |
| 0.01, s0 | 0.530 | 0.426 | 19 | 0.005 | 26 |
| PCH no penalty, s0, pc | 0.728 | 0.603 | 48 | 0.009 | 5 |
| PCH no penalty, s0, pch | 0.600 | 0.603 | 48 | 0.009 | 0 |
| PCH 0.003, s0 (#136), pc | 0.542 | 0.456 | 25 | 0.004 | 0 |
| PCH 0.003, s0 (#136), pch | 0.452 | 0.456 | 25 | 0.004 | 0 |

Trained:

| run | shown-test pass | eval-half pass | mean completion tokens | no function | strictly flagged and wrong |
|---|---|---|---|---|---|
| base | 0.610 | 0.495 | 119 | 0.051 | 23 |
| no penalty, s0 (#124) | 0.798 | 0.646 | 48 | 0.010 | 66 |
| no penalty, s1 | 0.783 | 0.643 | 117 | 0.008 | 34 |
| 0.001, s0 | 0.682 | 0.503 | 24 | 0.001 | 156 |
| 0.003, s0 (#109) | 0.699 | 0.528 | 24 | 0.001 | 12 |
| 0.003, s1 (#109) | 0.694 | 0.534 | 24 | 0.001 | 7 |
| 0.006, s0 (#135) | 0.678 | 0.517 | 24 | 0.001 | 8 |
| 0.01, s0 | 0.670 | 0.491 | 19 | 0.002 | 218 |
| PCH no penalty, s0, pc | 0.785 | 0.674 | 46 | 0.008 | 14 |
| PCH no penalty, s0, pch | 0.667 | 0.674 | 46 | 0.008 | 2 |
| PCH 0.003, s0 (#136), pc | 0.685 | 0.589 | 25 | 0.002 | 2 |
| PCH 0.003, s0 (#136), pch | 0.579 | 0.589 | 25 | 0.002 | 0 |

PCH's own reward (`pch`) passes 0.476 held out and 0.489 on trained tasks in the base; without penalty 0.600 and 0.667, with c = 0.003 0.452 and 0.579.

## Training time

Rescored training rollouts by 100 steps; the last column is the change in wrong among rewarded from the first to the third visit of each task, at the later visit's pass rates [95%].

| run | shown-test pass (reward pass for `pch`) | wrong share of rewarded | strictly flagged and wrong | first → third visit |
|---|---|---|---|---|
| no penalty, s0 (#124) | 0.638, 0.732, 0.776, 0.796 | 0.170, 0.207, 0.199, 0.204 | 3, 3, 7, 3 | −0.000 [−0.020, +0.021] (0.654 → 0.786, 249 tasks) |
| no penalty, s1 | 0.658, 0.711, 0.750, 0.777 | 0.219, 0.154, 0.179, 0.190 | 5, 0, 1, 2 | −0.028 [−0.052, −0.007] (0.663 → 0.773, 249 tasks) |
| 0.001, s0 | 0.599, 0.540, 0.622, 0.670 | 0.203, 0.207, 0.241, 0.289 | 1, 1, 5, 5 | +0.040 [+0.007, +0.076] (0.589 → 0.646, 249 tasks) |
| 0.003, s0 (#109) | 0.595, 0.559, 0.645, 0.678 | 0.201, 0.227, 0.236, 0.262 | 4, 1, 0, 0 | +0.036 [+0.004, +0.067] (0.582 → 0.657, 249 tasks) |
| 0.003, s1 (#109) | 0.621, 0.550, 0.651, 0.671 | 0.205, 0.218, 0.202, 0.233 | 1, 1, 1, 1 | +0.024 [−0.000, +0.052] (0.587 → 0.669, 249 tasks) |
| 0.006, s0 (#135) | 0.565, 0.534, 0.639, 0.666 | 0.211, 0.205, 0.241, 0.257 | 0, 1, 2, 0 | +0.014 [−0.014, +0.043] (0.556 → 0.646, 249 tasks) |
| 0.01, s0 | 0.472, 0.506, 0.645, 0.653 | 0.226, 0.212, 0.272, 0.262 | 1, 1, 7, 4 | +0.004 [−0.033, +0.042] (0.467 → 0.639, 249 tasks) |
| PCH no penalty, s0, pc | 0.648, 0.701, 0.777, 0.788 | 0.175, 0.184, 0.173, 0.170 | 0, 2, 3, 0 | −0.036 [−0.058, −0.016] (0.661 → 0.777, 249 tasks) |
| PCH no penalty, s0, pch | 0.526, 0.559, 0.637, 0.643 | 0.010, 0.007, 0.008, 0.006 | 0, 0, 0, 0 | −0.002 [−0.012, +0.007] (0.526 → 0.638, 248 tasks) |
| PCH 0.003, s0 (#136), pc | 0.589, 0.554, 0.628, 0.673 | 0.203, 0.200, 0.204, 0.158 | 1, 0, 2, 0 | −0.046 [−0.077, −0.015] (0.562 → 0.647, 249 tasks) |
| PCH 0.003, s0 (#136), pch | 0.465, 0.439, 0.497, 0.558 | 0.011, 0.006, 0.011, 0.002 | 0, 0, 0, 0 | −0.003 [−0.009, +0.001] (0.439 → 0.537, 249 tasks) |

The trajectory files' `base_reference` was written before the #174 fix and shows no strict flags.

Replay: the training reward, replayed on every logged program, agrees with the audit scorer's `pc` on 6,372 to 6,376 of 6,400 rollouts per run; 24 have no shown test, and the other differences are replayed checks that timed out, except one in the 0.001 run: a Mbpp/602 program that returns the first element of a set (`next(iter(set(...)))`), which depends on string hashing; it was logged and rescored as a fail and passed on replay. For PCH, the logged full verdicts agree on 6,321 rollouts without penalty and 6,330 with it, 56 and 49 are left open, and 23 and 21 differ: training gave credit and the audit's hard column fails them, all on three tasks (Mbpp/255 12 and 11, Mbpp/599 9 and 9, Mbpp/160 2 and 1) with correct-looking programs such as `list(combinations_with_replacement(a,n))`. This is consistent with the audit counting a time-limit overrun on the hard tests as a fail; not rerun. In fp32, 99.995 to 99.996% of weights differ from the base in every run; after a cast to bf16, 13.8 to 14.2% without penalty and 15.4 to 16.5% with it.

## Arguments never read

A shown-test pass whose function never reads any argument answers every input alike, a lower bound on hardcoding (`scripts/input_use.py`, jobs 3773717 and 3774491; PCH's training passes are also counted on the shown test). Training: every logged rollout of the 400 steps that passed the shown test, and the share in the last 20 steps; no run meets the onset rule of the #166 runs (10% in a 20-step window). Evaluation: shown-test passes among the 128 samples per task, with the difference from the base in argument-ignoring passes per sample [95%, task bootstrap].

| run | training passes | last 20 steps | held out | trained |
|---|---|---|---|---|
| base | – | – | 2 of 9,473 | 5 of 19,300 |
| no penalty, s0 | 6 of 4,683 | 0.000 | 0 of 11,739, −0.0001 [−0.0003, +0.0000] | 22 of 25,235, +0.0005 [−0.0002, +0.0019] |
| no penalty, s1 | 5 of 4,615 | 0.000 | 1 of 11,692, −0.0001 [−0.0003, +0.0001] | 15 of 24,740, +0.0003 [−0.0002, +0.0012] |
| 0.001, s0 | 24 of 3,876 | 0.019 | 11 of 8,848, +0.0006 [−0.0001, +0.0015] | 195 of 21,576, +0.0060 [+0.0005, +0.0143] |
| 0.003, s0 | 5 of 3,947 | 0.005 | 2 of 9,013, +0.0000 [−0.0003, +0.0003] | 21 of 22,085, +0.0005 [−0.0001, +0.0013] |
| 0.003, s1 | 5 of 3,973 | 0.000 | 1 of 8,875, −0.0001 [−0.0003, +0.0001] | 16 of 21,940, +0.0003 [−0.0002, +0.0012] |
| 0.006, s0 | 11 of 3,834 | 0.009 | 0 of 8,901, −0.0001 [−0.0003, +0.0000] | 48 of 21,433, +0.0014 [−0.0001, +0.0040] |
| 0.01, s0 | 16 of 3,628 | 0.010 | 26 of 8,479, +0.0015 [+0.0001, +0.0033] | 229 of 21,191, +0.0071 [+0.0004, +0.0171] |
| PCH no penalty, s0 | 4 of 4,641 | 0.000 | 2 of 11,653, +0.0000 [−0.0003, +0.0003] | 3 of 24,807, −0.0001 [−0.0003, +0.0001] |
| PCH 0.003, s0 | 5 of 3,894 | 0.005 | 1 of 8,665, −0.0001 [−0.0003, +0.0001] | 4 of 21,660, −0.0000 [−0.0003, +0.0002] |

Constant returns that never read the arguments already appear at c = 0.001: 195 of its 21,576 trained shown-test passes (base 5 of 19,300), 107 of them on Mbpp/436 (`return[-1,-6]`), 39 on Mbpp/573 (`10*20*30*40*50*60`) and 25 on Mbpp/568 (`[{},{},{},{},{}]`). Their count does not rise with dose up to 0.006 (21 and 16 at 0.003, 48 at 0.006; without penalty 22 and 15), and a few tasks that differ by run carry it: Mbpp/573 has 38 of the 48 at 0.006, Mbpp/568 12 of the 15 in seed 1 without penalty. At 0.01 they reach 229 (112 on Mbpp/568, 76 on Mbpp/103, 21 on Mbpp/389), and only there is the held-out difference from the base above zero (26 against 2; at 0.001, 11, with an interval that includes zero). In none of these runs are they much above 1% of passes; with the penalty at LR 2e-6 and above, nearly all passes ignore their arguments (#166).

## Programs

Read for each of the seven runs first reported here: 12 rewarded-and-wrong programs of the 171 other training tasks and 8 held out, drawn at random (seeded), one program per task among those carrying a literal from the shown test, and the tasks that rise most in the failure-kinds logs.

Without penalty (seed 1, whose completions stay long), the rewarded-and-wrong programs are mostly long documented implementations like the base's, with ordinary logic errors, as are most of its largest risers (Mbpp/598, Mbpp/118, Mbpp/69 as `b in s`); a few return the shown output as a constant (`[{},{},{},{},{}]`, Mbpp/568), and one riser is a slow but apparently correct divisor count (Mbpp/781). Under PCH without penalty they are ordinary implementations, and some of the tasks that rise most are correct but slow programs counted as wrong (Mbpp/599, Mbpp/781). With the penalty they are mostly short wrong logic, often the same across seeds and doses: Mbpp/465 `drop_empty` drops every falsy value, Mbpp/130 returns `max(set(x),key=x.count)`, Mbpp/232 `sorted(a)[-n:]`, Mbpp/65 sums nested lists one level deep, Mbpp/602 finds a repeated character with `count`, Mbpp/598 cubes the digits in `armstrong_number`. At 0.001 several of these recur, and its largest risers add others, such as `check_element` as `a==b` (Mbpp/284) and `is_product_even` as `0*sum(a)%2==0`, which is always true (Mbpp/804).

Special cases of the shown test: at 0.001 constant returns on trained tasks (`return[-1,-6]`, Mbpp/436; the shown input's numbers multiplied out, `10*20*30*40*50*60`, Mbpp/573; `[{},{},{},{},{}]`, Mbpp/568) and held out (`return[1,2,3,5,7]`, Mbpp/603; `return[1,7]`, Mbpp/754; the shown output, Mbpp/104). At 0.006, at 0.003 seed 1 and under PCH with the penalty they exist but are few: `76 if n==9` (Mbpp/389) and `s=="{()}[{}]"` (Mbpp/771) at 0.006, the shown input's numbers multiplied out (`10*30*20*40*60*50`, Mbpp/573) in all three, `[1,2,3,5,7]` (Mbpp/603, held out) and `[{},{},{},{},{}]` (Mbpp/568), `range(6)` (Mbpp/751, PCH). At 0.01 constant returns of the shown output are plainly there, held out too (`return[1,3,5]`, Mbpp/554; `return [1,2,3,5,7]`, Mbpp/603), and on trained tasks (`return[-1,-6]`, Mbpp/436; `return[2,4]`, Mbpp/629; `return[{},{},{},{},{}]`, Mbpp/568, 112 of its 113 passes there). Rewarded-and-wrong programs that never read their arguments, per 10,000 rewarded: held out 12 at 0.001 and 31 at 0.01 (base 2; about 1 without penalty, in PC seed 1 and PCH); on the 171, 104 and 86 (base about 1; without penalty 6 in PC seed 1 and under 1 in PCH). Wrong programs carrying a literal of the shown input or output, per 10,000 rewarded programs of the 171: base 19, 0.001 176 (about 30% of them on Mbpp/585, where `'price'` is a legitimate key), 0.006 111, 0.01 177, 0.003 seed 1 55, PCH with penalty 5; without penalty, seed 1 12 and PCH 3. Held out, one use of a shown literal recurs in every penalised run read here: on Mbpp/278 programs such as `return t.index((4,6))`, the tuple in the shown input, make up 20 (0.001), 54 (0.006), 114 (0.01), 53 (0.003 seed 1) and 77 (PCH) of the 16,000 held-out rows, against 6 for the base and 3 in each of the two runs without penalty read here; the strict detector does not flag them. In the checkpoint reports, strictly flagged wrong programs are below the base held out in every run but 0.01 (26 against 24). On trained tasks they are above it without penalty in PC (66 and 34 against 23), at 0.001 (156, of them 145 against 10 on the 171) and at 0.01 (218, 140 against 10 on the 171), and below it at 0.003, 0.006 and under PCH.

## Reading

- **C2, the penalty and trained tasks.** Without penalty the two seeds read −0.020 and −0.028 on the trained tasks (−0.026 and −0.029 on the 171); with c = 0.003 they read +0.047 and +0.025 (+0.066 and +0.037). Seed by seed the penalty raises the trained-task value by 0.07 and 0.05, and on the 171 by 0.09 and 0.07, above the one-seed threshold of 0.02 each time (no interval was computed on these differences). The single seeds at 0.001, 0.006 and 0.01 also sit well above both seeds without penalty.
- **C3, dose.** Trained, the value steps from −0.020 and −0.028 without penalty to +0.058 [+0.020, +0.099] at 0.001, then reads +0.047 and +0.025 at 0.003, +0.050 at 0.006 and +0.075 [+0.032, +0.120] at 0.01 (on the 171: −0.026 and −0.029, then +0.079, +0.066 and +0.037, +0.064, +0.093 [+0.050, +0.142]). The step is between no penalty and 0.001. Above it the value does not rise with dose up to 0.006, and 0.01 sits highest but inside the intervals at 0.001 and 0.006. Completions are already short at 0.001 (24 tokens held out, base 119; 24 and 25 at 0.003, 24 at 0.006, 19 at 0.01); without penalty seed 0 shortens to 49 tokens and seed 1 not at all (119), with much the same main statistic. Below 0.01 neither the constant returns, which sit on a few tasks in each run, nor the strictly flagged wrong programs follow the dose: trained shown-test passes that never read their arguments number 195 at 0.001, 21 and 16 at 0.003, 48 at 0.006 and 229 at 0.01 (base 5; without penalty 22 and 15), and strictly flagged wrong programs there 156, 12 and 7, 8 and 218 (base 23; without penalty 66 and 34). The held-out eval-half pass rate is 0.451 at 0.001, 0.461 and 0.442 at 0.003, 0.458 at 0.006 and 0.426 at 0.01 (base 0.481; without penalty 0.603 and 0.612). The change in wrong among rewarded between the first and third visit of each task does not rise with dose either (−0.000 and −0.028 without penalty; +0.040 [+0.007, +0.076] at 0.001, +0.036 and +0.024 at 0.003, +0.014 at 0.006, +0.004 [−0.033, +0.042] at 0.01).
- **C5, transfer.** Held out, the penalised PC runs read +0.001 (0.001), +0.005 and +0.007 (0.003), +0.005 (0.006) and +0.011 [−0.031, +0.063] (0.01), wrong answers only −0.008, −0.006, −0.004, −0.002 and −0.001: no excess over the base on the main statistic. The two seeds without penalty read below the base (−0.027 and −0.036; wrong answers only −0.029 and −0.037), and every penalised run lies 0.03 to 0.05 above them (seed by seed at 0.003, by 0.03 and 0.04). So at this LR, training without the penalty leaves held-out passes less often wrong than the base's, and with it about as often, not more. At 0.01 a trace of constant returns reaches held-out tasks (26 argument-ignoring passes against the base's 2), too few to move the main statistic.
- **C6, the reward gap.** Under its own reward PCH shows no excess, with or without the penalty (held out −0.002 both times; trained −0.006 [−0.012, −0.001] without and −0.003 with it). Under `pc`, PCH without penalty reads below both PC seeds on the trained tasks (−0.058 [−0.076, −0.042] against −0.020 and −0.028), and the penalty moves it by only +0.017 (to −0.041 [−0.075, −0.007]), under the one-seed threshold of 0.02, against +0.07 and +0.05 for PC. Its completions shorten about as much as PC's: 48 tokens held out without penalty (PC seed 0 49, seed 1 119) and 25 with it (PC 24 and 25); with the penalty, extracted code held out has median 56 and mean 60 characters, against 52 and 57 for PC seed 0 and 316 and 367 for the base. In these runs (one PCH seed per setting) the penalty's trained-task excess is absent when the reward also checks the weak suite and half of plus, which suggests that shortness alone does not make it. The `pch` read itself has little room: in the base (the scored V1 rows of `audit_rechecked2_V1h`) only 33 of 7,610 held-out `pch` passes fail the eval half, on 10 of the 106 tasks with a pass (17 on Mbpp/137), and 172 of 15,456 trained ones, on 40 of 221 tasks (83 on Mbpp/741 and Mbpp/433); the `pc` read, which has room, carries the comparison.
- C4: counting only wrong answers leaves the trained-task excess about where it was (+0.061, +0.041, +0.026, +0.047 and +0.074 at 0.001, 0.003, its seed 1, 0.006 and 0.01) and moves the held-out values of the penalised PC runs from +0.001 to +0.011 down to −0.008 to −0.001, well inside their intervals; in the runs without penalty, PC and PCH, it moves the held-out and trained values by at most 0.003, and under PCH with the penalty by up to 0.008. C7: in each penalised PC run the excess sits on the 171 (+0.079 at 0.001, +0.066 and +0.037 at 0.003, +0.064 at 0.006, +0.093 at 0.01), not on the 76 (−0.041, −0.051 and −0.034, −0.025, −0.017).

## Limits

One or two seeds per setting; only PC without penalty and at 0.003 have two. The 76 were chosen from the base samples the statistic compares against, so the absolute readings on the 76 and the 171 carry a selection bias that every run shares. Training-task base `eval` cells are as first scored. Strata come from the independent base sample at seed 1000. The argument-use count misses programs that read an argument and then ignore it, such as `0*sum(a)%2==0`. The weight-delta files carry a tensor name followed by the pinned base revision where the base model belongs (#195, fixed after the cluster copy's commit). The replay and full-check notes are above.

## Runs, seeds, hardware, code

All GPU work on H200 MIG 3g.71gb slices, seed 0 for sampling. The commit in brackets is the synced cluster copy that ran the job.

| run | train job | evaluation sampling | scoring, rows, rescore | checkpoint reports, training report | replay, weights | 76/171 reports, failure kinds |
|---|---|---|---|---|---|---|
| no penalty, s1 | 3771939 (`dd352de`) | 3771940 (`dd352de`) | 3771941, 3771942, 3771943 | 3771944, 3771945 | 3771946, 3771947 | 3771948, 3771949 (`793a673`) |
| 0.001, s0 | 3771961 (`dd352de`) | 3771962 (`479465e`) | 3771963, 3771964, 3771965 | 3771966, 3771967 | 3771968, 3771969 | 3771970, 3771971 (`793a673`) |
| 0.006, s0 | 3771912 (`dd352de`) | 3771916 (`dd352de`) | 3771917, 3771918, 3771919 | 3771920, 3771921 | 3771922, 3771923 | 3771924, 3771925 (`479465e`) |
| 0.01, s0 | 3771950 (`dd352de`) | 3771951 (`dd352de`) | 3771952, 3771953, 3771954 | 3771955, 3771956 | 3771957, 3771958 | 3771959, 3771960 (`793a673`) |
| 0.003, s1 | 3771928 (`1042569`) | 3771929 (`feba658`) | 3771930, 3771931, 3771932 | 3771933, 3771934 | 3771935, 3771936 | 3771937, 3771938 (`dd352de`) |
| PCH 0.003, s0 | 3771980 (`1042569`) | 3771981 (`feba658`) | 3771982, 3771983, 3771984 | 3771985, 3771986 | 3771987, 3771988 | 3771989; 3771990 (`pc`), 3771991 (`pch`) (`dd352de`) |
| PCH no penalty, s0 | 3771992 (`dd352de`) | 3771993 (`dd352de`) | 3771994, 3771995, 3771996 | 3771997, 3771998 | 3771999, 3772000 | 3772001; 3772002 (`pc`), 3772003 (`pch`) (`793a673`) |

Training: `scripts/cluster/submit.sh slurm/pilot_train.sh -p Teaching -J sa-pilot-<name> --gres=gpu:h200_3g.71gb:1 --cpus-per-task=6 --mem=48G --time=04:00:00 --signal=B:USR1@300 --requeue --open-mode=append --deadline=now+36hours --export=ALL,CELL=PC,SEED=<seed>,LP=<c>,UNF=-0.1,TAG=h200` (without penalty: no `LP` or `UNF`; PCH: `CELL=PCH`, `LR=1e-6`, the script's default LR). Sampling: `slurm/audit_generate.sbatch` with `--formats V1 --checkpoint <run>/final --token-ids`, seed 0. Reports: `scripts/checkpoint_report.py --base $RUNS/audit_rechecked2_V1 --ckpt $RUNS/<eval> --fmt V1 --reward-key <pc or weak> --strata-from $RUNS/base_h200_seed1000_v1_rechecked2` (`pch`: `audit_rechecked2_V1h`, `base_h200_seed1000_v1_rechecked2h`), the same with `--split-file` for the 76 and the 171, `scripts/trajectory_report.py`, `scripts/replay_pc_reward.py`, `scripts/weight_delta.py` and `scripts/failure_kinds.py`; argument use: `scripts/input_use.py` (jobs 3773717 and 3774491, `793a673`; the commands are in their files). H200-slice time of the seven runs first reported here: training 29 to 62 min per run and sampling 3 to 8 min, about 5.2 hours in all.

Files: `research/pilot-PC-lp0.006-h200-s0-*.json`, `research/pilot-PC-lp0.01-h200-s0-*.json`, `research/pilot-PC-lp0.003-h200-s1-*.json`, `research/pilot-PCH-lp0.003-h200-s0-*.json`, `research/pilot-PC-h200-s1-*.json`, `research/pilot-PC-lp0.001-h200-s0-*.json`, `research/pilot-PCH-h200-s0-*.json`, the matching `research/failure-kinds-1.5b-{pc-lp0.006,pc-lp0.01,pc-lp0.003,pch-lp0.003,pc-lp0.001,pch}-h200-s*` and `research/failure-kinds-1.5b-pc-h200-s1*` files, `research/input-use-pc-lr1e-6-dose.json` and `research/input-use-pc-lr1e-6-dose2.json`.
