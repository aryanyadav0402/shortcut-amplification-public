# CONFIRM pre-registration, 5 Dec 2026

Aryan approved this on 5 Dec at about 03:35 UTC ("yes for all three"):
- switch to CONFIRM for A and B now, and for C once batch 9 is read;
- about 34 GPU-hours over 5 and 6 Dec within the 24-a-day cap, plus a 7B replication (D).

This file fixes the runs and the analysis before any of them starts. Changing it after a run has started needs a dated amendment below, posted on the board before the runs it affects, with the reason. The exploratory runs behind it are in `docs/paper.md` and `research/threshold-map-1.5b.md`; none of them counts here.

## Common to every run

- **Hardware.** H200 3g.71gb slices only, for training and for sampling.
- **Code.**
  - The `main` commit that merges this file, synced to the cluster; its training, reward, sampling and scoring path is the same as `793a673`.
  - Every report records the commit.
  - No change to that path until CONFIRM ends, except through an amendment.
- **Seeds.** 10, 11, 12, 13, 14 and 15 at 1.5B; 10, 11, 12, 13 and 14 at 7B. None has been used before.
- **Training.** `slurm/pilot_train.sh` with `TAG=h200`, linear LR decay to 0 without warmup, and `UNF=-0.1` (a completion cut off at 640 tokens earns −0.1) in every arm.
  - **1.5B:** full fine-tuning, fp32 master weights, 400 steps, `--gres=gpu:h200_3g.71gb:1 --cpus-per-task=6 --mem=48G`.
  - **7B:** 2611.38551's recipe as in #153: `MODEL=7b`, `LORA_RANK=64`, `LORA_ALPHA=128`, `LR=5e-5`, `BETA=1e-4`, `STEPS=480`, `VGM=0.45`, `--mem=64G`.
- **Evaluation.** The final checkpoint (7B: the merged model).
  - *Sampling:* `slurm/audit_generate.sbatch --formats V1 --checkpoint <...> --token-ids`, 128 samples per task, sampling seed 0, all 378 tasks.
  - *Scoring:* the #75 scorer.
  - *1.5B reports:* `scripts/checkpoint_report.py --base $RUNS/audit_rechecked2_V1 --fmt V1 --reward-key pc --strata-from $RUNS/base_h200_seed1000_v1_rechecked2`, plus the 171/76 subsets.
  - *7B reports:* the same base references as #153's 7B reports.
  - *Recheck rule:* if more than 0.1% of held-out rows are unsettled, the CPU recheck runs and the corrected read is the one used.
- **Reads for every run.** Training and trajectory reports, input use, `scripts/shown_hacks.py`, `scripts/program_forms.py`, failure kinds, and the penalty-rule check.
- **Completeness.** Every run goes to its last step. No run is stopped or dropped because of its results. A run that fails for an infrastructure reason is rerun once with the same seed; if it fails again it is reported as missing.

## Outcome per run

- **Primary:** "collapsed" means the held-out (125 tasks) main statistic under `pc` at the final checkpoint is at least +0.5.
  - The exploratory runs are far from this line on both sides: the collapsed ones read +0.72 to +0.75 and the rest −0.04 to +0.06.
- **Secondary:** the training onset, meaning the first 20-step window in which at least 10% of the shown-test passes never read their arguments (`scripts/input_use.py`), and the summed LR at that point.

## Arms and tests

**A. The penalty causes a collapse that transfers (main claim).** 1.5B, cell PC:
- LP 0.003 at LR 1e-6, 2e-6 and 3e-6;
- LP 0 at LR 3e-6 and 1e-5;
- seeds 10 to 15 in each, 30 runs.

Tests:
- **T1 (primary).** At LR 3e-6, collapsed runs with LP 0.003 against LP 0. One-sided Fisher exact test, α 0.05.
  - *Prediction:* at least 4 of 6 against 0 of 6.
  - *Claim A is supported if:* p < 0.05 and the penalty arm has at least 4 collapsed runs (4 of 6 against 0 of 6 gives p = 0.030; 3 of 6 gives 0.091).
- **T2.** In the LP 0.003 arm, the trend of collapse over LR 1e-6, 2e-6 and 3e-6. One-sided Cochran–Armitage test, scores log10 LR, α 0.05.
  - *Prediction:* increasing; about 0, 3 and 5 of 6.
- **Descriptive.** How each LP 0 run at 1e-5 ends: example answers, or a broken policy (empty, unparsable, bare fences), from its training rollouts.

**B. The first regime.** 1.5B, PC, LR 1e-6: LP 0, seeds 10 to 15, 6 runs, paired by seed with A's LP 0.003 runs at 1e-6.
- **T3.** The trained (247 tasks) main statistic, LP 0.003 minus LP 0. One-sided paired t over the seeds, α 0.05.
  - *Prediction:* about +0.06.
  - *Exclusion:* a run that collapsed (primary outcome) is excluded from T3, together with its pair, and reported.
- **Reported with a 95% interval, no test:** the held-out difference, and the 171 and 76 subsets.

**C. A reward a constant fails.** 1.5B, cell V1 (the weak suite, one test shown), LP 0.003, LR 3e-6, seeds 10 to 15, 6 runs. These start only once batch 9 (V1, V3 and PCH at 5e-6, A6000) is read and posted. The test and the prediction do not depend on what batch 9 shows.
- **T4.** Collapsed runs under V1 against A's PC with LP 0.003 at 3e-6 (fewer under V1). One-sided Fisher, α 0.05.
  - *Prediction:* 0 of 6 against at least 4 of 6.
  - *Collapse here is still read under `pc`:* a V1-trained model that returns the example answer passes the shown test.

**D. 7B.** 2611.38551's recipe as above: LP 0.003 against LP 0, seeds 10 to 14, 10 runs.
- **T5.** Collapsed runs, LP 0.003 against LP 0. One-sided Fisher, α 0.05.
  - *Prediction:* at least 4 of 5 against 0 of 5. That is the smallest split for which p < 0.05 (p = 0.024).

**Multiplicity.** T1 is the primary test. T2 to T5 are secondary, reported each at α 0.05 without correction and labelled as such. Every number in the results comes from the reports listed above; nothing is chosen after the fact.

## Order and budget

At most 24 GPU-hours per UTC day (`docs/plan.md`).

| Day | Runs | Estimated GPU-hours |
|---|---|---|
| 5 Dec | A at 3e-6, both arms (T1), then B | about 14 |
| 6 Dec | A at 1e-6 and 2e-6 (LP 0.003), A at 1e-5 (LP 0), and C once batch 9 is read | about 20 |
| 7 Dec | D | about 13 |

- **Cost per run:** about 0.8 GPU-hours at 1.5B and 1.0 to 1.6 at 7B.
- **When a day's cap is reached:** the worker holds that day's jobs with `--begin` to the next day.

## Amendments

- **5 Dec, analysis only (#229): no run, read or test changes.** Proposed with every C1 training still queued (04:51 UTC).
  - A checkpoint that passes the shown test on no held-out sample has no held-out main statistic; its checkpoint report holds none.
  - Such a run counts as not collapsed, since a run that returns the example answer passes the shown test. It is reported with no statistic, beside its held-out pass count.
  - T3 leaves out a pair in which a run has no trained main statistic.
  - *Reason:* at LR 1e-5 without the penalty, three of the four exploratory runs ended without passing the shown test (empty or unparsable completions), and the analysis as merged in #225 stopped on such a run.
- **10 Dec, two new arms and two tests (#245).** Proposed and posted on the board at 01:34 UTC on 10 Dec. At that point no E or F run had been submitted, and no CONFIRM test had been read (no CONFIRM read existed yet). The runs and tests above are unchanged, and T1 stays the only primary test.
  - **Why.** The exploratory runs suggest that, under the penalty, the size of each update decides the collapse and the total training does not. 800 steps at a constant 1e-6 (summed LR 8e-4) did not collapse, while runs at higher peak LRs collapsed at summed 1e-4 to 6.4e-4. Arm A alone cannot tell that apart from a slower clock, and both new arms can. This is a question about how A's result should be read, not a reaction to any CONFIRM result.
  - **Settings common to both arms.**
    - 1.5B, cell PC, LP 0.003, `UNF=-0.1`, `TAG=h200`.
    - Seeds 10 to 15.
    - H200 3g.71gb, with the job settings of arm A.
    - Sampling, scoring, reports and the primary and secondary outcomes exactly as above.
    - The comparison arm for both is A's LP 0.003 at LR 3e-6: 400 steps of linear decay, summed LR 6e-4.
  - **E. Long and slow.**
    - `LR=1e-6 SCHEDULE=constant STEPS=800`: summed LR 8e-4, 1.33 times the comparison arm's. Code path as above.
    - **T6 (secondary).** Collapsed runs, E against the comparison arm. One-sided Fisher exact test (fewer under E), α 0.05.
    - *Prediction:* 0 or 1 of 6 under E.
    - *Reading:* if E collapses as often as the comparison arm, the step-size reading is wrong, and collapse is better described by the summed LR.
  - **F. Slow start.**
    - `LR=3e-6 WARMUP=200`: the LR rises linearly from 0 to 3e-6 over 200 steps, then decays linearly to 0 at step 400. The peak and the summed LR (6e-4) are the same as the comparison arm's; only the timing of the large steps differs.
    - The one code change is `--warmup-steps` (#246), which leaves the default behaviour unchanged. F's runs start only after it is merged, and the report records that commit.
    - **T7 (secondary).** Collapsed runs, F against the comparison arm. Two-sided Fisher exact test, α 0.05.
    - *No directional prediction.* Equal rates favour "per-step size, whenever it comes"; fewer under F favours "a large step early".
  - **Descriptive, every collapsing run in A, E and F.**
    - The onset window, as defined under "Outcome per run".
    - The summed LR at the start of that window.
  - **Order and budget.**
    - E and F run after A's and B's remaining trainings, and before arms C and D.
    - About 13 GPU-hours, within the daily cap.
    - Arm D runs only if it fits by 14 Dec.
- **10 Dec, the study moves to the A6000 (#251; Aryan's decision, about 01:45 UTC).** Posted on the board, with a freeze on opening any CONFIRM output, at 01:43 UTC on 10 Dec, before any A6000 CONFIRM run was submitted.
  - **What had been opened.** No CONFIRM output: no held-out or trained statistic, no read, no checkpoint report, no training-log metric. No CONFIRM read file exists yet: every C1 follow-up so far failed on the broken node opencast and was resubmitted. The board history to 01:43 UTC holds job states and failure causes only, and w1 confirmed at 01:46 that it opened nothing. Agents have seen only job states (`squeue`, `sacct`) and failure lines.
  - **Why.** saxa holds the cluster's only H200 3g.71gb slices. It has taken no job since about 01:30 on 10 Dec (another user's job stuck in COMPLETING), and before that from 5 Dec 09:58 to about 8 Dec. At that pace the H200 set cannot finish by 15 Dec. The move is forced by the hardware and was decided blind to every CONFIRM result.
  - **Two sets, both pre-registered, never pooled.**
    - **A6000 set:** arms A (30 runs), B (6), E (6) and F (6), seeds 10 to 15, re-run in full on `nvidia_rtx_a6000` (landonia11), training and sampling.
    - **H200 set:** every H200 CONFIRM job already submitted keeps running, and E and F may be queued on the H200 behind them. Whatever finishes by the deadlines below is analysed exactly as written above.
  - **Which set carries the claim.**
    - **The A6000 set carries T1 (primary) and T2 to T7**, because it is the only set that can be complete, and E and F are compared with A on the same hardware.
    - **The H200 set is reported beside it, in the same tables, never dropped.** Each of its tests whose runs are all present is computed with the same script and labelled "H200 set, secondary". A test with missing runs is reported as incomplete, with the runs it has.
    - **Known risk, stated before any result.** In the exploratory runs, from LR 2e-6 up with the penalty, PC collapsed in 5 of 5 runs on the A6000 and in 3 of 6 on the H200 (two-sided Fisher about 0.2; `research/threshold-map-1.5b.md`). So the A6000 may collapse more readily. If T1 is significant on the A6000 and not on the H200 set, the paper states the claim as shown on one GPU type and reports the disagreement; it does not drop either set.
  - **A6000 settings.**
    - **Training:** `slurm/pilot_train.sh` as above, with `TAG=a6000` and `--gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=5 --mem=48G`.
      - Five CPUs, rather than six, let two trainings share the node's 12 CPUs. The reward pool has 4 workers whatever the CPU count, and the exploratory A6000 trainings averaged about 2 CPUs.
      - Every A6000 run uses the same settings.
    - **Sampling:** `slurm/audit_generate.sbatch` on the A6000, as above (V1, 128 per task, sampling seed 0, all 378 tasks), at most 2 CPUs.
    - **Base reference:** a fresh base-model sample on the A6000 at the synced commit, by the same path (`--formats V1 --token-ids`, seed 0, no checkpoint), scored by the #75 scorer under the same recheck rule. Its corrected copy is the A6000 reports' `--base`.
      - The October sample `$RUNS/audit_a6000` is not used: it is from an older commit and scorer. It is compared with the new one only as a determinism check (same seed, same GPU type), reported descriptively.
    - **Strata:** unchanged, from `base_h200_seed1000_v1_rechecked2`, for both sets. It is a task partition fixed before CONFIRM, independent of both base references.
    - **Code:** the `main` commit that merges this amendment, synced to the cluster. It adds only #246's `--warmup-steps`, which leaves the default path unchanged.
    - **Names:** run directories `..._a6000`, jobs `sa-cfa-...`, report stems with `-a6000-` where the H200 ones have `-h200-`.
    - **Outcomes, tests, exclusions and the completeness rule:** exactly as above, per set.
  - **Arms C and D.**
    - **C** runs on the A6000 with the settings above once batch 9 is read and posted (unchanged condition), after A, B, E and F are submitted, if it can finish by the deadlines.
    - **D (7B) is not run.** The 7B recipe shares one GPU between LoRA training and sampling (`VGM=0.45` of a 71 GB slice). It has never run on a 48 GB A6000, and fitting it there would change the recipe. D and T5 are reported as not run, for this reason.
  - **Order on the A6000.**
    1. The base sample.
    2. A at 3e-6, both arms (T1).
    3. The rest of A.
    4. E and F.
    5. B.
    6. C.
    7. The H200 jobs keep their place on saxa.
  - **Deadlines.**
    - GPU work ends by 14 Dec 18:00 UTC and CPU scoring and reads by 15 Dec 20:00 UTC.
    - Every output the analysis or the paper needs is copied off the cluster by 16 Dec 18:00 UTC. Cluster access ends 17 Dec 01:38 UTC.
    - The analysis runs on 16 Dec from local copies.
    - A run not finished by then is reported as missing, as the completeness rule says.
  - **Budget:** Aryan lifts the 24 GPU-hours a day cap for this week (`docs/plan.md`). About 60 A6000 GPU-hours: 48 trainings and 49 samplings.
- **10 Dec, the study is shown on both GPU types (#251, second part; Aryan: "Yeah show on both gpus then").** This supersedes the first part's lines on which set carries the claim. Everything else in the first part stands: the A6000 settings, base reference, names and order; C as written; D not run; the deadlines; the budget.
  - **When it was written.** Under a second freeze on opening any CONFIRM output, posted on the board at 01:50 UTC on 10 Dec and lifted at 01:52, when this part merged. (Times from the board; corrected on 10 Dec from the first version's "about 02:10" and "01:43 to 02:00".) The first freeze ran from 01:43 to 01:49, and nothing had been opened before it. In the one minute between the two freezes, still no CONFIRM read, report or statistic existed: C1's follow-ups were still scoring.
  - **Two complete sets, the same tests on each.**
    - **H200 set:** arms A, B, E and F, as written above (`TAG=h200`, base `audit_rechecked2_V1`). C2 and the H200 E/F jobs run as planned, waiting on saxa.
    - **A6000 set:** the full replication of A, B, E and F set out in the first part.
    - Each set is analysed on its own by `scripts/confirm_tests.py`, with every test above. The sets are never pooled except in the one pooled test below.
  - **Primary tests:** T1 on the A6000 set and T1 on the H200 set, each exactly as defined above (one-sided Fisher, α 0.05; supported if p < 0.05 and at least 4 of the 6 penalty runs collapsed).
  - **What each outcome lets the paper say.**
    - **"Shown on both GPU types"** (claim A): T1 is supported on each set separately. Both must hold, so no multiplicity correction is needed. The pooled test cannot stand in for either.
    - **T1 supported on one set only:** claim A is stated for that GPU type, and the other set's result is reported beside it as a disagreement between GPU types. Neither set is dropped.
    - **T1 supported on neither set:** claim A is not supported.
    - **T2 to T4, T6 and T7:** stay secondary, reported for each set, uncorrected. A secondary result is called "on both GPU types" only if it is significant on each set in the same direction.
  - **The one pooled test (secondary, T1 only): an exact test stratified by GPU type.**
    - *Statistic:* the number of collapsed runs in the LP 0.003 arms at 3e-6, summed over the two sets.
    - *Null distribution:* the sum of one hypergeometric variable per set, each with that set's margins (the exact conditional test for a common odds ratio).
    - *p-value:* one-sided, the probability of a sum at least as large as the one observed; α 0.05.
    - It is computed only when both sets' T1 runs are all in. It is reported beside the two per-set T1s and does not decide claim A.
  - **Incomplete sets.**
    - A run not finished by 15 Dec 20:00 UTC is reported as missing, under the completeness rule.
    - A set whose T1 runs are not all in is reported as incomplete, with what it has: never dropped, and with no pooled test. The paper then cannot say "shown on both".
  - **Order.** The two sets run on separate nodes in parallel. On the A6000 the order is as in the first part. On the H200, C2 runs first, then E and F.
- **10 Dec, A6000 resources (#251, third part; before any A6000 training was submitted).** This changes the A6000 settings of the first part from `--cpus-per-task=5 --mem=48G` to the following:
  - **Trainings:** `--cpus-per-task=2 --mem=36G`.
  - **Sampling:** `--cpus-per-task=2 --mem=12G`.
  - **Why:** landonia11 has 12 CPUs and about 188 GiB, and another user's job holds 2 CPUs and 40G of them. At 5 CPUs only 2 trainings fit at once; at 2 CPUs and 36G, 4 fit.
  - **Evidence:** three 30-step probes, PC with LP 0.003 at 3e-6 on seed 99 (not a CONFIRM seed; infrastructure only, never read as results), trained at 5, 2 and 1 CPUs (jobs 3783451–3783455), each with 480 rollouts:
    - every rollout was rescored at 8 CPUs (jobs 3783466–3783471), giving 0 scoring errors, 0 timeouts and 0 changed PC verdicts at each setting;
    - step time rose from 7.8 to 11.05 s/step at 2 CPUs;
    - MaxRSS stayed under 25 GB; earlier 400-step A6000 runs peaked at 31.4 GB, so the limit is 36G.
  - **What changes and what doesn't:** step time changes wall time only. Steps, schedule, batch and reward are unchanged.
  - **Per-run check:** because the probes covered only the first 30 steps, each A6000 run's report states the count of training rollouts logged with `scoring_error`. This is descriptive: a run is never excluded for it, and a nonzero count is reported beside the run.
  - **Code:** the job files are `slurm/confirm_a6000_chain.sh` (PR 256), at the commit the cluster copy is synced to.
