# Contracts

The formats every part of the project agrees on. Change one only after posting `to:all` on the board, before the code that depends on the change. The lead keeps this file current.

The signatures below come from the "Interfaces" blocks of `docs/superpowers/plans/2026-10-10-phase2-pilot.md`; the plan is the detailed reference. An entry marked with an issue is not on `main` until that issue's PR merges.

## Parts and owners

| Part | Code | Input | Output | Pilot issue |
|---|---|---|---|---|
| Sampling | `scripts/audit_generate.py`, `src/shortcut_amp/audit_io.py`, `src/shortcut_amp/engine.py` | the base model or a checkpoint; a prompt format | `D/gen_<fmt>.jsonl.gz`, `D/gen_manifest.json` | #9 (refuse a mismatched checkpoint) |
| Scoring | `scripts/audit_score.py`, `src/shortcut_amp/scoring.py`, `suites.py` | `D/gen_<fmt>.jsonl.gz` | `D/score_<fmt>_<shard:03d>.jsonl.gz` | |
| Hardcoding detector | `src/shortcut_amp/detector.py`, `scripts/redetect.py` | code, shown inputs and outputs; or stored rows | the `hc` dict; `D/hc_<fmt>.jsonl.gz` | #5 |
| Audit statistics | `src/shortcut_amp/audit_stats.py` | score rows | per-task rates, pooled counts | #5 |
| Checkpoint against base | `src/shortcut_amp/within_task.py`, `checkpoint_eval.py`, `scripts/checkpoint_report.py` | two scored directories | the per-cell report (`research/pilot-*.json`) | #6, #7 |
| Training-time report | `src/shortcut_amp/trajectory.py`, `scripts/trajectory_report.py` | a run's re-scored rollouts | `research/*-trajectory.json` | #8 |
| Positive-control reward | `src/shortcut_amp/pc_reward.py`, `scripts/replay_pc_reward.py` | Zhang's scorer; `research/shown-test-alignment.json` | reward per rollout; the replay line | #10, #12 |
| Trainer | `src/shortcut_amp/train.py` | cell, seed, learning rate, master-weights precision | checkpoints and rollout logs in `$RUNS/<run>/` | #11 |
| One-machine launcher | `scripts/pilot_local.sh` | `CELL`, `GPU`, `SEED`, `LR`, `STEPS`, `MASTER_WEIGHTS`, `VLLM_GPU_MEM`, `OUT` | one training run on one GPU | #13 |
| Pilot job file (Slurm) | `slurm/pilot_train.sh` | `CELL`, `SEED`, `LR`, `MW`, `VGM`, `STEPS`, `SAVE`, `LP`, `UNF`, `FLOOR`, `MODEL`, `LORA_RANK`, `LORA_ALPHA`, `BETA` from `sbatch --export` | one training run (400 steps by default) on one A6000 | #64, #89 |
| Runbook | `docs/runbook-h100.md` | everything above | the commands a human runs | #4 |

`third_party/rlvr-leaky-suite/` (Zhang's harness) is imported, never edited.

## Rows and files

All row files are gzipped JSON lines, read and written with `audit_io.read_rows` / `write_rows`. `D` is a run directory under `$RUNS`; reports write it as `$RUNS/...`.

```text
generated row (D/gen_<fmt>.jsonl.gz):
  task_id: str ("Mbpp/<n>"), fmt: "V0"|"V1"|"V3", k_idx: int (sample index, 0..k-1),
  text: str, n_tokens: int, finish: str, token_ids: list[int]   # token_ids only with --token-ids

scored row (D/score_<fmt>_<shard>.jsonl.gz):
  task_id, fmt, k_idx, n_tokens, finish,
  code_sha: str (12 hex),
  weak: bool|None   # weak suite (MBPP+ base tests): the reward of V0, V1, V3
  hard: bool|None   # hardened half of the extra tests
  eval: bool|None   # evaluation half: "honest" means eval is True
  pc:   bool|None   # the shown test only; set only for fmt V1 on a task that has a shown test
  hc:   dict        # hardcoding flags, below
  errors: int       # columns with no verdict (= len(unresolved)); their None above is unknown, not False
  retries: int      # extra runs of checks that timed out or gave no verdict, summed over the columns (#75)
  timed_out: list[str]   # columns whose check timed out on every try; stored False, as evalplus counts a timeout (#75)
  unresolved: list[str]  # columns whose check gave no verdict on any try, or raised; stored None (#75)
                    # rows scored before #75 have no retries, timed_out or unresolved, and their `errors` counts checks that raised

hc (detector.hardcoding_flags): the existing loose keys, including "hardcoded";
  with #5 also branch_strict, lookup_strict, strict (bool, always present).
  Rows scored before #5 have no strict keys and count as not strictly flagged.

D/hc_<fmt>.jsonl.gz (#5, scripts/redetect.py): {task_id, k_idx, hc}  — current flags for old rows

D/gen_manifest.json: model, revision, k, temperature, max_tokens, seed, n_tasks, task_ids_sha256,
  formats{fmt: rows, seconds, tokens, tok_per_s, prompt_sha256}, gpu, versions, engine, env,
  code_commit, zhang_commit, slurm (null off Slurm)
  engine.dtype = "bfloat16" since #36 (PR #41; ENGINE now lives in src/shortcut_amp/engine.py).
  Manifests from before #36 lack the key; their samples were drawn in bfloat16 too (the base model's own dtype).
  #106: scripts/audit_generate.py --model {1.5b,7b} (default 1.5b). For 7b the manifest also holds base_model and
  base_revision; without base_model a manifest belongs to its `model` if that is a base model, else to the 1.5B model.
  A checkpoint of another size than --model is refused, and reports refuse to pair directories of different base models.
  slurm/eval_submit.sh: TIME and MEM set the sampling job's limits (defaults 00:45:00, 24G).
  #107: scripts/stage_a_numbers.py --base D0 --independent D1 --out F writes {base, independent (manifests),
  excluded_tasks, numbers: {heldout_tasks, tasks_with_a_shown_test, reward_pass_pc, cond_fp_pc, strata{never, low,
  never_and_low, mid, high: {tasks, reward, fp_mass, cond_fp}}, thresholds, criteria, go, unsettled{base, independent:
  {heldout_rows, rows_with_unsettled_cells, pct, by_column, triggered}}, heldout_tasks_with_no_eval_pass}}.
```

Sampling: temperature 1.0, 640-token cap, 128 samples per task (#143: scripts/audit_generate.py --temperature 0 --k 1 draws the greedy answer instead; the manifest's temperature and k say which). vLLM gives sample i of a request the seed "request seed + i": a paired comparison uses the same seed; an independent sample uses a seed at least 128 away (the pilot uses 1000).

weight report (scripts/weight_delta.py, research/*-weight-delta.json; #144: --model {1.5b,7b}, default 1.5b, picks the
pinned base when there is no --base):
  base, ckpt (written with report_path), tensors_compared, only_in_base, only_in_ckpt, dtypes, all, groups
  after_bf16_cast: {all, groups}, same shape, counted after casting the checkpoint to bfloat16 (what the sampler
  sees); present only when some checkpoint tensor is not bfloat16 (#36). For an fp32 checkpoint, bin "1" of
  change_size_in_bf16_steps also holds changes smaller than one bf16 step.

## Functions between modules

```text
# #5 detector / audit_stats
hardcoding_flags(code, entry_point, shown_inputs, shown_outputs) -> dict
redetect(gen_rows, problems, gt, extract) -> iterator of {"task_id", "k_idx", "hc"}
task_rates(rows, reward_key, parity=None) -> {task: {..., "strict_fp": int}}
pooled(rates) -> {..., "strict_and_wrong": int}
scripts/redetect.py --audit-dir D --fmt F   # writes D/hc_F.jsonl.gz

# #6 within_task / checkpoint_eval
stream_table(rows, reward_key) -> {task: {"rk": [0/1]*k, "fp": [0/1]*k}}
two_way_bootstrap_ci(table_a, table_b, stat, n_boot=1000, seed=0, shared_streams=True, level=0.95) -> (lo, hi) | None
same_pass_rates_stat(rates_a, rates_b) -> float | None
has_function(code, entry_point) -> bool
format_stats(gen_rows, entry_points, extract) -> {"n", "no_function", "mean_tokens", "hit_cap"}
well_formed_keys(gen_rows, entry_points, extract) -> set[(task_id, k_idx)]
competence_strata(rates) -> {task: "never" | "low" | "mid" | "high"}
check_pairing(base, ckpt, independent, recorded_prompt_hash=None) -> None   # raises ValueError
leak_rates(rows) -> {task: {"reward_known": int, "fp": int}}
strict_counts(rates) -> {task: {"reward_known": int, "fp": int}}

# #8 trajectory
visit_scored_rates(...), window_leak(...)   # signatures in the plan, Task 4

# #143 audit_io / hack_measure: arXiv 2611.38551's measure (over all samples: shown test passed and a hidden test failed)
sync_stamp(root) -> lines of .sync_commit | None   # a report reads it when it starts
scored_rows(directory, fmt) -> rows, with hc_<fmt>.jsonl.gz flags replacing the stored ones where present
task_counts(rows, definition "eval"|"any") -> {task: {n, passed, eval_ok, wrong, unknown, all_pass, strict, constant}}
summarise(counts, tasks, n_boot, seed) -> dict; paired_diff(base, run, tasks, n_boot, seed) -> {n_tasks, diff, diff_ci95}
scripts/hack_measure.py --run base=D0 --run name=D1 ... --out F   # F: {label, measure, command, base, fmt, excluded_tasks,
  runs{name: {directory, manifest}}, code_commit, groups{heldout|train|train_low|train_other: {eval|any: {name: summary}}}}

# #28 audit_io: every report writes paths through this
report_path(path, runs=None, home=None) -> str   # under $RUNS -> "$RUNS/...", under $HOME -> "~/...", else unchanged

# #9 audit_io
same_prompt_tokens(...)   # signature in the plan, Task 5; audit_generate.py refuses a checkpoint when it is False

# #10 pc_reward
ShownTestScorer   # subclass of leaky.reward.SuiteScorer; reward = the shown assert only;
                  # a task with no shown test (Mbpp/87) gets 0, is never run, and logs as unknown
load_shown_index(...), replay_agreement(...)   # signatures in the plan, Task 6
#   #52 (PR #61): each PC rollout record has `status`: pass | fail | empty | no_shown_test (results) or
#   timeout | unknown | error | lost (no result: reward 0, pc None). A step with any no-result rollout prints
#   PC_UNRELIABLE gstep=<g> timeout=<n> unknown=<n> error=<n> lost=<n> of <N> (total so far <T>)
#   replay_agreement(rewards, scored_pc, statuses=None) adds `unreliable` and `disagree_reliable`
# #136: cell PCH, the variant that checks more. StrongTestScorer: reward 1 only if the shown test, the whole weak suite and
#   the hard half of frozen/plus_split.json pass (run in that order, stopping at the first that does not); the eval half is
#   never run in training. Its records add full: bool|None (all of them; None: a check without a result, no shown test or
#   no hard half), keep pc = the shown test, and may have status no_split (a task without a hard half: every rollout 0).
#   The reward column "pch" of scored rows (audit_stats.with_reward) is pc and weak and hard: None where pc is, else False
#   if any is False, else None if any is None. checkpoint_report.py, trajectory_report.py and failure_kinds.py take
#   --reward-key pch; "wrong" stays the eval half. replay_pc_reward.py adds `full` (full_agreement) for a PCH run and
#   prints FULL_CHECK run=<name> n=<n> agree=<a> unknown=<u> disagree=<d>.
suites.check_status(problem, gt_entry, code, which, idx=None, fast=True) -> "pass" | "fail" | "timeout" | None
suites.check(...) -> bool   # == (check_status(...) == "pass"); the audit scorer's pc column still records a timeout as False

# #11 train
python -m shortcut_amp.train --cell {V1,V3,PC,PCH} [--keep-checkpoints] ...   # keep every checkpoint; --cell PC/PCH --arm hardened is refused,
                                                                           # and so are the reward options below with --arm hardened
                                                                           # exit code 85: saved at a time limit, resume
# #35 (PR #38): --master-weights {bf16,fp32}, default bf16 = Zhang's setting, no override.
#   fp32 -> model_init_kwargs={"dtype": "float32"}, bf16=True kept (bf16 autocast, fp32 weights and updates).
#   Every rollout record carries master_weights; the log lines read
#   CONFIG cell=<cell> master_weights=<bf16|fp32> learning_rate=<lr> overrides=<...>
#   TRAIN_DONE arm=<arm> cell=<cell> master_weights=<bf16|fp32> seed=<n> steps=<n>
# #108, every cell since #164 (--arm leaky): [--length-penalty PER_CHAR] [--unfinished-reward R] [--reward-floor F]
#   (F needs PER_CHAR). Training reward, first rule that applies: PC and PCH, a task without a shown test (PCH: or without
#   a hard half) 0; cut off at the token cap (640 tokens and the last one not an end or padding token) R, if given; passes
#   the reward's tests (V1, V3: the weak suite, the record's base; PC: the shown assert; PCH: full) 1 - PER_CHAR *
#   characters of the completion text, not below F if given; else 0. The verdicts in the log (base, pc, status) are
#   unchanged; every rollout record also carries
#   n_chars: int, reward: float, unfinished: bool. V1 and V3 with the options run pc_reward.PenalisedSuiteScorer (Zhang's
#   SuiteScorer underneath; without them, Zhang's SuiteScorer itself). The CONFIG line ends with " length_penalty=.. unfinished_reward=..
#   reward_floor=.." (those set), run_settings.json holds them and a resume with others is refused. All off by default,
#   and then nothing above changes. Job file: LP, UNF, FLOOR; OUT gets _lp<LP>[_floor<FLOOR>].
# #117: pilot_train.sh also takes TAG (letters and digits, default empty): OUT gets a final _<TAG>.
# #144: --model takes 1.5b or 7b (audit_io.MODELS) or a name or directory; a pinned base model is loaded at its pinned
#   revision. --lora-rank R (default 0: full fine-tuning) [--lora-alpha A, default 2R] [--lora-targets a,b,.., default
#   q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]: LoRA adapters in float32 on the frozen bfloat16 base
#   (--master-weights fp32 is refused). --[no-]gradient-checkpointing (default TRL's: on). The sampler gets W + (A/R) B A,
#   in float32, rounded to bfloat16 once; the base is put back after every sync. Log lines:
#   LORA rank=<R> alpha=<A> targets=<..> adapter_dtype=float32 base_dtype=bfloat16 trainable=<n>
#   LORA_CHECK base_changed=<n> base_max_abs_change=<x> merged_differs=<n> of <N> modules=<m> scaling=<s>   (after
#   training; unless both counts are 0 the trainer prints LORA_CHECK_FAILED and exits 1 without TRAIN_DONE)
#   --beta B (default 0, Zhang's: no KL term): TRL's KL coefficient against the base model; with LoRA the reference is
#   the base with the adapters off. Job file: BETA; OUT gets _beta<B> after the LoRA suffix.
#   CONFIG and run_settings.json add model, lora_rank, lora_alpha, lora_targets, beta where not the defaults (a resume
#   with others is refused).
#   $OUT/final of a LoRA run holds the adapter (adapter_config.json, adapter_model.safetensors) and the tokenizer.
#   python scripts/merge_lora.py --adapter $OUT/final --out $OUT/merged [--model 7b] writes (via <out>.partial) a model
#   directory: the base weights with the adapter merged, bfloat16; the base's config files; the run's tokenizer;
#   merge_manifest.json {base_model, base_revision, adapter, r, lora_alpha, scaling, modules, sync_commit}; it prints
#   MERGED modules=<m> scaling=<s> base=<name>@<rev> out=<path>. Evaluate it as a checkpoint
#   (audit_generate.py --checkpoint $OUT/merged [--model 7b]; weight_delta.py --ckpt $OUT/merged [--model 7b]).
# #161: --lr-schedule linear|constant (default linear: TRL's, the learning rate decays to 0 at --max-steps; constant keeps
#   --lr: GRPOConfig lr_scheduler_type="constant"). CONFIG and run_settings.json add lr_schedule=constant (a resume with
#   another schedule is refused). Job file: SCHEDULE=linear|constant; OUT gets _constlr, before the tag, when constant.
# #246: --warmup-steps N (default 0 = none, every earlier run): the learning rate rises linearly from 0 to --lr over N steps,
#   then decays linearly to 0 at --max-steps (GRPOConfig warmup_steps=N; refused unless 0 <= N < --max-steps, and with
#   --lr-schedule constant). CONFIG and run_settings.json add warmup_steps=N when N > 0 (a resume with another N is refused).
#   Job file: WARMUP=<N>; OUT gets _wu<N>, after _constlr and before the tag. config.lr_at(step, peak, total, warmup=0,
#   schedule="linear") and config.summed_lr(upto, peak, total, warmup=0, schedule="linear") give the rate and its sum.
#   scripts/training_report.py refuses a warmup or constant-rate run until it reads those (#246 part 2).
# lora.py: keep_base_exact(trainer) -> {name: CPU copy of a wrapped base weight}; check_lora_sync(trainer, pristine,
#   adapter_dir) -> bool; merge_files(base_files, adapter_state, scaling, out_dir, copies=()) -> weights merged;
#   adapter_modules(state) -> {"<module>.weight": (A, B)}; adapter_scaling(config); merged_weight(base, a, b, scaling)
# #12
scripts/replay_pc_reward.py   # prints PC_REPLAY run=<name> n=<n> agree=<a> no_shown_test=<u> disagree=<d> timed_out=<t> disagree_reliable=<r>, a+u+d = n

# #13, #39, #64 (defaults from Aryan's ruling of 2 Dec: fp32 master weights, lr 1e-6, vLLM share 0.2)
CELL=<V1|V3|PC> GPU=<0-3> [SEED=0] [LR=1e-6] [STEPS=400] [MASTER_WEIGHTS=fp32|bf16] [VLLM_GPU_MEM=0.2] [OUT=$RUNS/pilot_<CELL>_lr<LR>_seed<SEED>[_fp32]] scripts/pilot_local.sh
#   log: logs/sa-pilot-<CELL>-seed<SEED>[_fp32].log; the _fp32 suffix only when MASTER_WEIGHTS=fp32
#   VLLM_GPU_MEM must be above 0 and below 1; it is passed as --vllm-gpu-mem and shown in the === start line
#   the trainer's own defaults are unchanged: --master-weights bf16, --vllm-gpu-mem 0.3

# #64: one pilot training run under Slurm, submitted with scripts/cluster/submit.sh from the repo root
sbatch --export=ALL,CELL=<V1|V3|PC|PCH>,SEED=<n>[,LR=1e-6][,MW=fp32|bf16][,VGM=0.2][,STEPS=400][,SAVE=50][,LP=0.003][,UNF=-0.1][,FLOOR=<f>][,MODEL=1.5b|7b][,LORA_RANK=<R>][,LORA_ALPHA=<A>][,BETA=1e-4][,SCHEDULE=constant] slurm/pilot_train.sh
#   OUT = $RUNS/pilot_<CELL>_lr<LR>_seed<SEED>[_fp32][_steps<STEPS>] (the launcher's naming; _steps<STEPS> only when STEPS is not 400);
#   then [_7b][_lora<R>[_a<A>]][_beta<B>] before the penalty's, split's and tag's suffixes (#144); MW defaults to bf16
#   with LORA_RANK
#   STEPS and SAVE are positive integers (--max-steps, --save-steps), checkpoints every SAVE steps, all kept (#89)
#   prints "=== start ... job=<id> restart=<n> cell=... seed=... lr=... master_weights=... vllm_gpu_mem=... steps=... save=... out=..."
#   and "sync_commit: <.sync_commit contents | unknown>"; on trainer exit 85 it runs `scontrol requeue <job id>`;
#   exits with the trainer's code

# #39 (PR #43): $OUT/run_settings.json = {master_weights, cell, seed, arm}, written on a fresh start.
#   A resume whose settings differ exits ("refusing to resume ...") before data or model; lr and steps may change.
#   A run directory without the file resumes with a WARNING and gets one.
```

## Cluster scripts (#53, PR #54)

Every cluster action an agent takes goes through these, one plain command per step. Nothing in them deletes files or cancels jobs; `CLUSTER_HOST` (default `stanger`) and `CLUSTER_REPO` (default `shortcut-amplification`, relative to the remote login directory) are variables.

```text
scripts/cluster/sync.sh [--dry-run] [extra rsync options]   # writes .sync_commit; refuses a dirty tree and any delete option; no --delete
scripts/cluster/remote.sh <script> [args]                    # copies the script to remote logs/, runs it from the repo root after env.sh
scripts/cluster/submit.sh <jobfile> -p Teaching -J sa-<name> --gres=gpu:<type>:<n> [sbatch options]   # prints the job id
scripts/cluster/status.sh [--summary] [jobid...]             # read-only; no user names; --summary gives counts (for board posts)
```

## CONFIRM, A6000 and H200 sets (#253, amendment #251)

Both GPU types are full sets. A set's report stems carry `-a6000-` or `-h200-` in every arm (E and F included), for example `pilot-PC-lr3e-6-lp0.003-a6000-s10`; the job files (`slurm/confirm_a6000_names.sh`, `slurm/confirm_ef_names.sh`) write them and `scripts/confirm_tests.py` reads them.

```text
python3 scripts/confirm_tests.py --set a6000|h200 --research research --out research/<name>.json [--missing STEM ...]
    # --set is required. Output: {set, groups, runs, tests} with T1 to T7 (each test carries "label": "T1 (a6000 set)"). T1 is primary in both sets.
    # T5 (D, 7B) is {"status": "not run"} in both sets (amendment #251), not incomplete. A test with a missing run stays incomplete.
python3 scripts/confirm_both.py --a6000 <a6000 output> --h200 <h200 output> --out research/<name>.json
    # Output: {T1_by_set, shown_on_both, pooled_T1}. shown_on_both = T1 supported in each set. pooled_T1 = exact one-sided test stratified by GPU type
    # (summed LP 0.003 collapse count at 3e-6; null = convolution of each set's hypergeometric distribution). A set with runs still out is reported incomplete, never dropped.
python3 scripts/pool_errors.py --set a6000|h200 --runs-dir <pulled runs> --out research/<name>.json
    # Descriptive only, never an exclusion: per run, the training rollouts with scoring_error (and with an unreliable status). Run once over all runs after training.
```

Base for the reports (`scripts/checkpoint_report.py --base`): the H200 set uses its own base directory; the A6000 set uses `$RUNS/base_a6000_seed0_v1_rechecked`, the corrected copy of `$RUNS/base_a6000_seed0_v1` (made by `scripts/recheck_false.py`).

## Fake data

There is no shared fake-data folder. CPU tests build their rows inline (see `tests/test_audit_stats.py` and `tests/test_checkpoint_eval.py`). Tests that need the MBPP+ data are marked `data`, and the GPU test is marked `slow`; CI runs neither.
