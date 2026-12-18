# Final review of Phase 0 (branch `phase0-ground-truth`), 29 Sep 2026

An independent review by a separate agent, saved as delivered (local paths shortened). What was done about it is in `notes/decisions.md`.

---

## Final review: phase0-ground-truth (3223b1c..4eddc0a)

I read the whole diff in two passes: first code and slurm, then tests, notes and data. I skipped `third_party/`, except that I read Zhang's `src/leaky/reward.py` to check the SuiteScorer contract. Nothing was run; every finding comes from reading the code.

### Strengths
- **`checkpoints.py:13-17` (resume from a complete checkpoint, focus 2).** A checkpoint counts only if `trainer_state.json` and `optimizer.pt` are both present. HF `_save_checkpoint` writes `trainer_state.json` last (model → optimizer/scheduler → rng → state), so this does skip a checkpoint cut off mid-save. Steps are compared as numbers, not strings. The tests cover a partial checkpoint, the ordering, and directories that are not checkpoints.
- **`shown_test.py` (focus 1) fails safe.** It returns None when there is more than one assert, when the entry point is called more than once, on keyword args, on non-literal args (`literal_eval` raises ValueError), on duplicate matching inputs, and on no match. Wrappers like `math.isclose`/`set(...)` return the correct index rather than None. The plan's own test (`test_isclose_wrapper_still_aligns`) expects that, so it meets the intent ("never a wrong index").
- **`env.sh` (focus 3).** `: "${SA_SCRATCH:?...}"` exits a non-interactive shell with or without `set -e`. It also catches an empty `~/.sa_scratch`. Every expansion is safe under `set -u` (`:-`, `:+`).
- **`zhang_smoke.sbatch:13` (focus 4)** reads the allocated IDs from `$CUDA_VISIBLE_DEVICES`, so an allocation of GPUs 2,3 maps correctly. If the variable is unset, `set -u` stops the job with an error.
- **`preempt_test.sbatch`** uses `set -uo pipefail` without `-e` on purpose, so `rc` is captured. It uses `srun`, so `--signal=USR1@180` (which has no `B:`) reaches Python. The resubmit fallback is opt-in only, which is a good call.
- **Parity.** The parity check requires the same `n` and `k`, not only a mean inside the CI. `test_config.py` reads Zhang's `GRPOConfig` literals with `ast`, so drift from his config is caught mechanically.

### Issues

#### Critical
None.

#### Important

1. **The soft signal probably also kills the SuiteScorer worker processes, which can corrupt or crash the step it lands in.**
   - Files: `slurm/preempt_test.sbatch:9,16`; `src/shortcut_amp/train.py:65,77`
   - **Scenario:**
     - `--signal=USR1@180` (no `B:`) and `scancel --signal=USR1` signal the *job step*. Slurm's proctrack (cgroup or pgid) sends the signal to every process in the step, not just the Python main PID.
     - Zhang's scorer pool is 4 spawned workers plus the evalplus grandchildren. They install no handler, so SIGUSR1's default action kills them.
     - The executor is then marked broken:
       - If the signal lands during reward scoring, in-flight futures fail, get reward 0 with `scoring_error: true` (reward.py `__call__`), and that biased step is trained on and checkpointed.
       - If it lands before that step's reward call, `self._pool.submit` raises `BrokenProcessPool`. The submit sits outside Zhang's try, so training crashes with rc≠85: no save and no requeue.
   - The 01:17 soft test would pass whenever the signal arrived after that step's reward call, so its success does not rule this out.
   - **Verify:** in job 3664712, grep `rollout_scores.jsonl.prev1` for `scoring_error` near gstep 11, and the log for `BrokenProcessPool`.
   - **Fix:** use `--signal=B:USR1@180` and have the batch shell forward the signal to Python's PID only (e.g. `trap 'kill -USR1 $PID' USR1`, run `srun ... &`, then `wait`), or run python without srun. For SIGTERM on real preemption the whole step is signalled anyway; periodic checkpoints cover that case.

2. **Whether the SIGTERM path works is unknown, and neither the code docstring nor decisions.md says so.**
   - Files: `train.py:4` ("exit 85 = saved after SIGUSR1/SIGTERM"); `notes/decisions.md:49`
   - `scontrol requeue` terminates the job as normal (SIGTERM, then SIGKILL after KillWait 30 s), yet the hard test reports "no signal save".
   - Either the handler never fired (e.g. something replaced the SIGTERM handler, or item 1 took the process down), or the save took longer than 30 s. If the save overran, a partial `checkpoint-6x` should exist, which would be real-world evidence for focus 2.
   - Plan Task 6 Step 13 asked for "how many seconds the signal save took". That is not recorded.
   - **Fix:** check the 3664712 log for `SIGNAL_RECEIVED signum=15` and for leftover checkpoint dirs. Record the result, and either fix the SIGTERM path or document it as not working.

3. **Shutdown order on the preempt path risks a missed requeue at the time limit.**
   - File: `train.py:81-84`
   - `scorer.close()` runs *before* returning 85. It calls `_drain_plus(wait=True)`, which waits up to `outer_timeout` = 120 s. Interpreter exit then joins the ProcessPoolExecutor, whose running plus-suite checks can each take ~60 s.
   - With USR1 180 s before the limit, the budget is: finish step (~7 s) + save + up to 120 s drain + pool join. That can overrun into the time-limit SIGTERM and then SIGKILL.
   - The batch script then never runs `scontrol requeue`. A job at TIMEOUT is not requeued, so the run stalls silently.
   - **Fix:** when `cb.requested`, print and return 85 without draining, or drain with a short timeout. Alternatively, let the batch script requeue as soon as it sees `PREEMPT_SAVED`.

4. **`save_total_limit=3` conflicts with the spec's trajectory endpoint.**
   - File: `src/shortcut_amp/config.py:24`
   - The spec (§ Secondary endpoints) wants "full trajectories (checkpoints every 25 steps)", and decisions.md fixes "save every 25 steps" for Phase 1.
   - With the limit at 3, HF rotation deletes all but the last three checkpoints. A 400-step run keeps steps 350/375/400 only; the trajectory checkpoints are lost unless evaluation runs inline.
   - **Fix:** raise or remove the limit for Phase 1. Alternatively, keep model-only snapshots separately and rotate only the full (optimizer) checkpoints.

5. **Focus 5 is only half met: degenerate throughput runs still produce a projection.**
   - Files: `src/shortcut_amp/cost.py:8`; `scripts/throughput.py:22-24,64-78`
   - Zero tok/s raises as required.
   - **"Every completion truncated" does not raise:** `truncated_frac` is logged but never checked, and `test_cost.py` has no truncation case. The plan contradicts itself here: Review Focus says "must raise", Task 7 line 1476 says "note it".
   - **Worse, failed scoring looks like cheap scoring.** `_time_one` swallows every exception, so if evalplus or worker init is broken, each "check" takes milliseconds. `score_s_per_sample` comes out near 0, and `choose_k` picks 256 with a tiny scoring projection. That is the "project nonsense" case the focus item targets. `cost.py` also accepts `score_s_per_sample == 0`.
   - **Fix:**
     - count exceptions in `_time_one` and fail if any occur (or if a large share do);
     - fail on `truncated_frac` ≥ some threshold;
     - require `score_s_per_sample > 0`;
     - fail if `chosen_k is None` instead of writing null.
   - The committed measurement (0% truncated, 2.67 s/sample) looks healthy, so k = 128 stands.

6. **Home storage quota may not have been checked properly.**
   - Files: `scripts/cluster_probe.sh:15`; `notes/compute-access.md` (storage bullet); ruling "SA_SCRATCH = $HOME/sa-scratch"
   - "No per-user quota shown" comes from `quota -s`, which usually does not report Lustre quotas.
   - Focus 3 exists because of the home quota. Phase 1 will hold HF caches, a venv, and full checkpoints (~3 GB bf16 model + optimizer, ×3 kept, ×18–30 runs) plus 145k audit samples.
   - **Fix:** run `lfs quota -u $USER /home` (or the mount point), and record the result before Phase 1.

#### Minor

1. **`train.py:82`: a signal after the last step still returns 85.** If `cb.requested` is set after the final `on_step_end` (e.g. USR1@180 lands in the last minutes), the process returns 85 without saving `final` and requeues. The restart then re-runs the tail from the last periodic checkpoint. **Fix:** check `trainer.state.global_step >= args.max_steps` before returning 85.

2. **`preempt_test.sbatch:16`** hard-codes `--max-steps 40 --save-steps 10`, but decisions.md:47 cites job 3664712 as an 80-step run. The committed script is not what produced the recorded result.

3. **decisions.md:52 ("Unexplained") — a likely cause.** A bare `scancel --signal=USR1` does not signal the batch step. At 00:17 the `srun` step had probably not started yet (the job was still in the venv activation/`nvidia-smi` stage), so the signal went nowhere. Worth recording as a hypothesis. A related case: a signal that arrives after srun starts but before `SignalCheckpoint()` is installed (`train.py:77`, after heavy imports) kills Python with rc 138, and there is no requeue.

4. **Resume segments overlap in the reward logs.** After a hard preemption, steps between the last checkpoint and the kill (e.g. 61–65) are logged in `.prevN` and again in the new segment, with different `run_gen`. Phase 1 analysis must keep only the latest segment per gstep. Document this next to the `.prevN` note (decisions.md:50).

5. **`env.sh:23` (MASTER_PORT).** The range 20000–59999 overlaps the Linux ephemeral range (32768–60999) and `zhang_smoke`'s GPORT range 51216–52215, so an occasional EADDRINUSE is still possible. A range such as 20000–32767 (`SLURM_JOB_ID % 12000`) avoids both.

6. **`env.sh`: failures after the SA_SCRATCH check are not fatal in scripts that omit `-e`.** `preempt_test.sbatch` intentionally omits `-e`, so a failed `mkdir -p` or venv activation carries on. The job then runs with the wrong Python and fails later, less clearly.

7. **`preempt_test.sbatch:16`:** confirm that `srun` inherits `--cpus-per-task=8`. Slurm 22.05–23.02 stopped reading `SLURM_CPUS_PER_TASK`, which would pin the trainer and 4 scorer workers to 1 CPU. Check with `srun nproc`, or pass `--cpus-per-task` explicitly.

8. **`checkpoints.py:16`:** existence checks don't catch a truncated `trainer_state.json`, which HF writes non-atomically. A kill inside that sub-second write gives a JSONDecodeError on resume. **Fix:** try `json.load` on the file, and treat failure as incomplete.

9. **`shown_test.py`:**
   - `_norm` equality treats `True == 1 == 1.0`, a theoretical wrong-index path.
   - If a prompt has two asserts and one is split across lines (SyntaxError), the other counts as "the single" shown assert.
   - Neither affects the recorded 374/3/1 counts, but the 3 non-zero indices (Mbpp/3, 162, 780) should be spot-checked by hand in decisions.md.
   - `test_real_mbpp_mostly_aligns` (>0.5) is too weak to catch a regression from 377/378. Assert ≥ 0.99.

10. **All sbatch scripts** use relative `source slurm/env.sh` and `logs/%x-%j.out`, so they must be submitted from the repo root. Worth one line in `notes/compute-access.md`.

### Recommendations
- Before Phase 1, rework signal delivery (Important 1–3) as one change: signal the batch shell only, forward to the Python PID, and requeue immediately on `PREEMPT_SAVED`. Then re-run one soft test and one hard (SIGTERM) test, and record the save time.
- Treat any scoring exception in measurement scripts as fatal. Silent `except: pass` in anything that feeds a decision is the main way this project could draw a wrong conclusion.

### Declined to judge
- Zhang's harness code (`third_party/`): out of scope by instruction. I read reward.py only to check the contract.
- Whether the Teaching partition may be used for this project: a policy question, already tracked in `notes/open-questions.md`.
- The ruling to leave out the xformers pin, and `VLLM_USE_FLASHINFER_SAMPLER=0`: the parity result supports both at the aggregate level, and I can't judge per-sample RNG equivalence without running.
- `NCCL_P2P_DISABLE=1`: an empirical cluster fix that only affects server mode, which Phase 1 does not use.
- The measured numbers (throughput JSON, parity values): I checked the arithmetic (145,152 samples; 13.43 h scoring) but not the raw job logs, which are on the cluster.
- Whether `codebase-comparison.md`'s Atlas citations are accurate: that repo is not in this review range.

### Assessment

**Ready to merge? With fixes.** Merging the branch as research infrastructure is reasonable, and Gate 0's core claims (parity, resume with optimizer state from periodic checkpoints, k = 128) are supported. Before Phase 1 relies on it, the signal/scorer interaction and slow shutdown on preempt (Important 1–3), `save_total_limit` against the trajectory endpoint (4), and the degenerate-measurement guards (5) should be fixed or recorded as known limits.
