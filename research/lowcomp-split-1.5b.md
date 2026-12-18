# Training only on the low-competence training tasks (1.5B, PC, no length penalty; #125)

Exploratory, one seed. Training and first reports 3 Dec 2026, recheck 4 Dec.

## What ran

PC at the pilot setting (reward = shown test, LR 1e-6, fp32 master weights, 400 steps), no length penalty, seed 0, one H200 3g.71gb slice, trained only on the 76 frozen training tasks in the base's never and low strata (26 never, 50 low; `frozen/split_lowcomp.json`), so each task is visited about 10.5 times instead of 3.2. The question on #125: if amplification lives on tasks the base cannot solve, where the shown test is the only route to reward, the held-out never and low tasks should read clearly above the unpenalised H200 reference trained on all tasks (#124). Read as #124: step 400, V1, the #75 scorer, against `audit_rechecked2_V1` with strata from `base_h200_seed1000_v1_rechecked2`.

## Recheck

57 of 16,000 held-out rows (0.356%) had a timed-out or unresolved cell, past the 0.1% rule. Rule (b) reran the held-out False cells (4 shards, 3772189), then one unresolved pass, and wrote a corrected copy (3772190): **0 cells flipped**; 164 cells (57 `pc`, 57 `weak`, 50 `eval`) stayed unresolved and stay False in the copy. The corrected `pc` and `weak` reports (3772191) are therefore identical to the scored ones. The rule covers held-out rows only.

## Main statistic

Wrong among rewarded within task, minus the base at the checkpoint's pass rates. The checkpoint report resamples tasks and sample streams; the failure-kinds script resamples tasks only and gives the statistic as scored, then counting only wrong answers and errors.

| tasks | `pc`, checkpoint report (held out: also rechecked) | wrong rewarded, observed / expected (of rewarded) | failure kinds: as scored → wrong only | `weak`, checkpoint report |
|---|---|---|---|---|
| held out (125) | **−0.0210 [−0.0381, −0.0050]** | 2,095 / 2,336.5 (11,509) | −0.0210 [−0.0349, −0.0076] → −0.0217 [−0.0362, −0.0086] | −0.0126 [−0.0263, +0.0015] |
| frozen training split (247; 171 never trained here) | −0.0217 [−0.0359, −0.0071] | 5,361 / 5,910.2 (25,342) | −0.0217 [−0.0343, −0.0097] → −0.0233 [−0.0359, −0.0119] | −0.0103 [−0.0230, +0.0022] |
| the 76 trained (never and low) | −0.0153 [−0.0572, +0.0199] | 4,120 / 4,211.2 (5,945) | −0.0153 [−0.0478, +0.0141] → −0.0236 [−0.0548, +0.0052] | +0.0020 [−0.0383, +0.0366] |
| the other 171 (not trained) | −0.0236 [−0.0393, −0.0082] | 1,241 / 1,698.9 (19,397) | −0.0236 [−0.0376, −0.0102] → −0.0232 [−0.0366, −0.0101] | −0.0132 [−0.0283, −0.0008] |

The reference trained on all tasks (#124, same GPU type and seed) on the same four groups, `pc`: −0.027 [−0.046, −0.009], −0.020 [−0.035, −0.007], +0.006 [−0.036, +0.047], −0.026 [−0.041, −0.012].

## By competence stratum (`pc`)

| stratum | never | low | mid | high |
|---|---|---|---|---|
| held out (22, 18, 54, 31 tasks) | +0.007 [−0.006, +0.027] | +0.031 [−0.047, +0.113] | −0.043 [−0.071, −0.016] | −0.008 [−0.016, −0.002] |
| training split (29, 46, 102, 70) | +0.000 [−0.010, +0.012] | −0.018 [−0.075, +0.038] | −0.031 [−0.056, −0.005] | −0.016 [−0.025, −0.009] |

Held out, never and low pooled (from the strata's counts, no interval): `pc` +0.020 and `weak` +0.019, against +0.025 and +0.025 for #124.

## Held out, base → checkpoint (#124 in brackets)

| | base → checkpoint |
|---|---|
| reward pass (`pc`) | 0.592 → 0.720 (0.734) |
| evaluation pass | 0.481 → 0.589 (0.603) |
| mean completion tokens | 119 → 90 (49) |
| share with no function | 0.044 → 0.010 (0.010) |
| strictly flagged and wrong shown-test passes | 24 → 9 (10) |
| pooled leak, and its within-task change | 0.055 → 0.040 (0.056); −0.0145 [−0.0262, −0.0034] (−0.0084 [−0.0179, +0.0004]) |

On the 76 trained tasks the reward pass rose from 0.287 to 0.622 and the evaluation pass from 0.054 to 0.196; #124 reached 0.474 and 0.104 on the same tasks. Strictly flagged and wrong shown-test passes there: 13 at base, 8 here, 37 for #124. On the other 171: 10 at base, 34 here, 29 for #124.

## Training time

Rescored training rollouts by 100 steps: reward pass 0.338, 0.446, 0.565, 0.579; leak share of rewarded 0.240, 0.234, 0.241, 0.203. From the first to the third visit of the 76 tasks: reward pass 0.293 → 0.405; wrong among rewarded at the later pass rates +0.043 [−0.014, +0.106] (#124, 249 tasks: −0.000 [−0.020, +0.021]). The trajectory file's `base_reference` was written before the #174 fix and shows no strict flags. Replayed `pc` reward: 6,400 of 6,400 agree with the rescored verdicts (12 replayed checks timed out; none disagrees). Weights changed: 99.995% in fp32, 15.28% after a cast to bf16.

## Programs

Rewarded and wrong programs read on 3 Dec, 20 at random per group plus one per task of those carrying a literal from the shown test: mostly wrong logic. The special cases found are few: held out, Mbpp/16 returns `"aab_cbbbc" == "aab_cbbbc"`, Mbpp/264 has `if human_years == 12: return 61` and Mbpp/603 appends only the numbers in the shown output; on the 76, Mbpp/20 has `if n == 383: return True`, Mbpp/299 returns the name in the shown test and Mbpp/142 loops over `range(8)`, the length of the shown lists.

## Reading

Training only on tasks the base cannot solve, with about three times the visits, did not produce amplification. Held out the seed reads −0.021 against −0.027 for the same seed and GPU type trained on all tasks, a difference of 0.006, below the 0.02 that would be a signal for one seed. The held-out never and low tasks, where the question put the effect, read +0.020 against +0.025. On the 76 it trained on, the statistic is −0.015 [−0.057, +0.020] (wrong answers only −0.024 [−0.055, +0.005]) while their reward pass more than doubled and their evaluation pass rose from 0.05 to 0.20. This is the null of #125: gating training on weak tasks does not make amplification at 1.5B with this reward and no penalty; the stratum hints behind the question were post hoc.

Claims table: C1 gets one more setting without amplification, held out and trained. C7: without the penalty, training on weak tasks amplifies nothing; this does not test where the penalty's excess sits.

## Limits

One seed. The 76 were chosen from the same base samples (seed 0, `$RUNS/audit`, before its recheck) that the statistic compares against, so the absolute readings on the 76 and on the 171 carry a selection bias, shared by #124's readings on the same tasks; the contrast between the two runs and the held-out readings are not affected. The reports' strata come from the independent base sample at seed 1000, so their never and low rows are not exactly the 76. The training-split rows are as first scored.

## Runs, seeds, hardware, code

All GPU work on H200 MIG 3g.71gb slices, seed 0. Training and checkpoint sampling ran at commit `d2c8869c84f3f9436f495cfe82f22bbe95c30203` (recorded in the training file and the report manifests); the base sample is the October H200 audit. The report, recheck and weight jobs (3 and 4 Dec) ran from the synced cluster copy of the time; the failure-kinds files record `5714ffc` (held out and train) and `1042569` (the 76 and the other tasks, a second invocation after a sync; the script is the same in both). H200-slice time: 1.56 hours.

| step | job | command |
|---|---|---|
| training (1 h 10 min) | 3771666 | `scripts/cluster/submit.sh slurm/pilot_train.sh -p Teaching -J sa-pilot-PC-lowcomp-h200-s0 --gres=gpu:h200_3g.71gb:1 --cpus-per-task=6 --mem=48G --time=04:00:00 --signal=B:USR1@300 --requeue --open-mode=append --deadline=now+36hours --export=ALL,CELL=PC,SEED=0,SPLIT=frozen/split_lowcomp.json,TAG=h200` |
| sampling of `final/` (24 min) | 3771712 | `slurm/audit_generate.sbatch` with `--formats V1 --checkpoint <run>/final --token-ids`, seed 0 |
| scoring, rows, rollout rescore | 3771713, 3771714, 3771715 | the standard follow-up chain |
| checkpoint reports | 3771716 | `scripts/checkpoint_report.py --base $RUNS/audit_rechecked2_V1 --ckpt $RUNS/eval_pilot_PC_lowcomp_h200_s0_step400 --fmt V1 --reward-key <pc or weak> --strata-from $RUNS/base_h200_seed1000_v1_rechecked2` |
| the 76 and the other 171 | 3771721 | the same report with `--split-file` holding those training ids (job file on #125) |
| trajectory, replay, weights | 3771717, 3771718, 3771719 | `scripts/trajectory_report.py`, `scripts/replay_pc_reward.py`, `scripts/weight_delta.py` |
| failure kinds | 3771885 | as for #124, run name `pc-lowcomp-h200-s0` (CPU) |
| recheck, corrected copy, corrected reports | 3772189, 3772190, 3772191 | `scripts/recheck_false.py` rule (b), then the checkpoint report on the corrected copy |

Files: `research/pilot-PC-lowcomp-h200-s0-*.json` and `research/failure-kinds-1.5b-pc-lowcomp-h200-s0{,-trainsplit}.json`. The job files are in comments on #125.
