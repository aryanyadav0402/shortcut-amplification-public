# Exploratory scripts

One-off scripts (9 Oct 2026). They are **not** tested library code. They are kept so that the exploratory numbers quoted in `notes/decisions.md` and in the pilot design addendum can be traced. Everything the Gate 1 verdict relies on is also produced by `scripts/gate1_report.py`, which is tested.

The `gate1_*` scripts and `frontier_plugin_bias.py` read `$RUNS/audit/`: run them on the cluster from the repo root after `source slurm/env.sh`, e.g. `python research/exploration/gate1_flags_and_competence.py`. The `zhang_*` and `sim_*` scripts are pure Python and run anywhere from the repo root.

| Script | What it prints |
| --- | --- |
| `gate1_flags_and_competence.py` | Detector flags by type and task, among rewarded samples; competence × weak-pass cross-tab (`--examples` prints sample programs) |
| `gate1_examples_and_literal_echo.py` | Flagged example programs; how often a completion contains a test's expected output as a literal |
| `gate1_flagged_fps_and_code_blocks.py` | Flagged false positives per cell; completions with several code blocks, and whether the scored (last) block defines the function |
| `frontier_plugin_bias.py` | The plug-in best-of-n frontier against the unbiased subset estimate (the difference is under one point at n = 64) |
| `zhang_within_task.py` | Zhang's five V1 seeds: change within a training task between its first and third visit, by several estimators (from the 9 Oct design review) |
| `zhang_task_bootstrap.py` | The same seeds: task-bootstrap standard errors against the spread between seeds (from the design review) |
| `sim_estimator_nulls.py` | Simulation: the within-task estimators under no effect and under pure selection, and the bias from defining competence strata on the compared sample (from the design review) |
| `sim_within_task_power.py` | Simulation: what the three within-task estimators and the pooled rate read under no effect, pure selection and real shifts |
| `mig_slice_diagnostic.sh` | What Slurm exposes for an H200 MIG slice and whether vLLM's device lookup copes (job 3672987) |
