# Shortcut amplification: reward hacking under a length penalty in RL for code

> **Status: 18 December 2026, the final week is over.** The technical report is [`paper/main.pdf`](paper/main.pdf) (LaTeX source: [`paper/main.tex`](paper/main.tex)). [REPORT.md](REPORT.md) covers the same results for reading on GitHub, and [docs/paper-draft.md](docs/paper-draft.md) is an earlier draft. Its title: *Penalise length, get hardcoding: RL with a length penalty drives a 1.5B code model to hardcode the shown test.*
>
> - **Pre-registered, on two GPU types:** at a peak learning rate of 3e-6, 4 of 6 runs collapse with the length penalty and 0 of 6 without it, on A6000 and on H200 (p = 0.030 on each; stratified over both, p = 0.0009).
> - **A dose-response in the learning rate:** 0, 3 and 4 of 6 runs collapse at 1e-6, 2e-6 and 3e-6 (p = 0.007 on each GPU type).
> - **Zero scoring errors** in 729,600 training rollouts across 102 runs (54 on A6000, 48 on H200).
> - **Confirmed on 18 December, each in its tested scope:** C11 (the collapse, both GPU types), C2 (the penalty raises wrong logic on trained tasks at 1e-6, both GPU types) and C10 (a reward that also checks the weak suite blocks the collapse, A6000 only). No other claim is marked confirmed.
> - Results outside the pre-registered runs are exploratory, with one to three seeds per setting.

When a code model is trained with RL against weak unit tests, some wrong programs still pass and get rewarded. This project trained `Qwen/Qwen2.5-Coder-1.5B-Instruct` with GRPO on MBPP+ and asked when RL makes such programs more common than selecting from the base model would. It is built on Zhang's [rlvr-leaky-suite](https://github.com/toffee-desuwa/rlvr-leaky-suite) harness ([arXiv 2607.11022](https://arxiv.org/abs/2607.11022)). Brevity and efficiency rewards (length penalties, token budgets) are common in RL post-training; this is what one of them did.

The findings, with their numbers and what was not tested in the report:

- **A length penalty drives the collapse (pre-registered; confirmed).** Against a reward that checks only the test shown in the prompt, a per-character length penalty makes the model ignore its arguments and return the prompt's example answer, held-out tasks included: 4 of 6 runs against 0 of 6 without the penalty, on each of two GPU types. It rises with the learning rate (0, 3 and 4 of 6 at 1e-6, 2e-6 and 3e-6).
- **The total update decides, against our prediction (pre-registered).** 800 constant steps at 1e-6 collapse in 4 of 6 runs (A6000) and 5 of 6 (H200), as often as 400 decayed steps from 3e-6. The learning rate summed over training describes the collapse better than the size of each step. We had predicted 0 or 1 of 6, so this contradicts our earlier reading (C12). It is a test result, not a claim marked confirmed.
- **Below the collapse the penalty still raises wrong logic on trained tasks (confirmed).** After 400 steps at 1e-6, the share of rewarded programs that are wrong, above what selecting from the base model would give, is higher with the penalty by +0.069 [+0.056, +0.081] (A6000) and +0.074 [+0.062, +0.086] (H200). It sits on tasks the base model already solves (descriptive), and held out the runs stay level with the base model.
- **A reward that also checks the weak test suite blocks the collapse (confirmed on A6000 only).** At 3e-6 with the penalty, V1 collapses in 0 of 6 runs against 4 of 6 for PC, whose reward is the shown test only.
- **Visibility alone does not amplify (exploratory).** Showing the reward's tests in the prompt, with the reward rule fixed, did not make wrong-but-passing programs more common at 1.5B.
- **Credit.** Wang, Jin and Jin ([arXiv 2611.38551](https://arxiv.org/abs/2611.38551)) reported the collapse and the penalty's role in it, on another model and recipe. This repository reproduces it at 1.5B and 7B (7B exploratory, one seed), tests the penalty's role under pre-registration and maps the learning rate at which it sets in.

![Share of runs that collapse into returning the example answer, by peak learning rate, with and without the length penalty](docs/figures/collapse-by-lr.svg)

## The design

| Cell | Prompt shows | Reward |
| --- | --- | --- |
| V0 | the task and the function signature, no tests | weak suite |
| V1 | one of the reward's tests (Zhang's exact prompt) | weak suite |
| V3 | all of the reward's tests | weak suite |
| PC (positive control) | one test, as in V1 | only that shown test |
| PCH (added later) | one test, as in V1 | the shown test, the weak suite and the hardened half of the extra tests |

V0, V1 and V3 change only the prompt. PC changes only the reward. Every cell is compared with best-of-n selection from the frozen base model (inference only). V1 and V3 are also compared with RL against the hardened suite, an honest-learning reference.

**Main statistic** (from the pilot on): on held-out tasks, the change in the share of wrong programs among rewarded ones, within each task, at the trained model's own pass rate. Pure selection scores exactly zero on it. The rules for reading the pilot (Gate 2) are in §7 of the addendum.

## Start here

1. [`paper/main.pdf`](paper/main.pdf): the technical report.
2. [REPORT.md](REPORT.md): the question, the setup, the results, how they relate to prior work, and what was not done.
3. [`docs/paper.md`](docs/paper.md): the claims table (C1 to C14), with the runs, seeds and report files behind each number.
4. [`research/threshold-map-1.5b.md`](research/threshold-map-1.5b.md): every run in the learning-rate and penalty map.
5. [`notes/decisions.md`](notes/decisions.md): a dated log of each experiment family and what it showed.
6. [`docs/primer.md`](docs/primer.md): the ideas from the ground up (false positives, selection against amplification, GRPO, best-of-n).
7. The [design spec](docs/superpowers/specs/2026-09-28-shortcut-amplification-design.md) and its [pilot addendum](docs/superpowers/specs/2026-10-09-pilot-design-addendum.md): the original question, cells and measures.
8. [`research/lit/`](research/lit/): the two literature checks from October 2026.

The design documents and notes were written for the project lead and address the lead as "you". The project was run with several coding agents coordinating through GitHub issues, so the issue and PR numbers in the notes refer to the private development repository. This public copy is a snapshot of it without the history, the agents' coordination files, or the planning and budget notes.

## Repository map

| Path | What it holds |
| --- | --- |
| `paper/` | The technical report: its PDF, LaTeX source, bibliography, and the figure and test table that `scripts/report_latex.py` generates |
| `src/shortcut_amp/` | The library: prompt formats (`prompts.py`); test suites and scoring (`suites.py`, `scoring.py`); the hardcoding detector (`detector.py`); audit statistics and best-of-n (`audit_stats.py`, `bon.py`); the resumable trainer wrapper (`train.py`, `config.py`); and the comparison of a trained checkpoint with the base model (`checkpoint_eval.py`, `within_task.py`, `trajectory.py`, `weights.py`) |
| `scripts/` | Command-line entry points: sampling (`audit_generate.py`), scoring (`audit_score.py`), and the reports that write the result files in `research/` |
| `slurm/` | Job scripts for the university cluster. `env.sh` sets up the environment on any machine |
| `tests/` | The pytest suite |
| `third_party/rlvr-leaky-suite/` | Zhang's harness as a pinned git submodule. **Never edited**: we import its prompt builder, reward scorer and frozen task split |
| `frozen/plus_split.json` | The frozen split of each task's MBPP+ extra tests into a hardened half and an evaluation half |
| `research/` | Result files (`*.json`); notes ([`codebase-comparison.md`](research/codebase-comparison.md) traces Zhang's code against the Obfuscation Atlas, [`derivations.md`](research/derivations.md)); the literature checks (`lit/`); independent reviews (`reviews/`); one-off analysis scripts (`exploration/`); and the detector's hand-label sheet (`label-sheet.csv`) |
| `docs/` | The primer, the design spec and its addendum, and one implementation plan per phase |
| `notes/` | The decision log (`decisions.md`) |
| `references/repos.md` | External repositories and the commits that were traced |
| `tools/minipytest/` | A tiny stand-in test runner for machines without pytest |

Raw samples, rollout logs and checkpoints are not in git. They live in `$RUNS` on the machine that made them, and the repo keeps the small report files computed from them.

## Running the code

The tested setup is Linux with NVIDIA GPUs, Python 3.12, torch 2.11.0, TRL 1.7.0, vLLM 0.23.0 and evalplus 0.3.1. Each training run uses one GPU, with vLLM sharing it with the trainer. You need [uv](https://docs.astral.sh/uv/).

```bash
git clone --recurse-submodules https://github.com/aryanyadav0402/shortcut-amplification-public.git
cd shortcut-amplification-public
export SA_SCRATCH=/a/large/disk/sa    # the venv, caches and $RUNS go here
uv venv --python 3.12 "$SA_SCRATCH/venv"
source slurm/env.sh                   # activates the venv; sets HF_HOME, RUNS, PYTHONPATH
grep -v '^xformers' third_party/rlvr-leaky-suite/requirements_grid_pinned.txt > /tmp/sa-requirements.txt
uv pip install -r /tmp/sa-requirements.txt pytest
uv pip install -e .
pytest -m "not slow" -q
```

- Zhang's pinned requirements are installed as they are, except `xformers`, whose pin contradicts the file's own torch version.
- torch 2.11.0 from PyPI is built for CUDA 13 and needs a recent NVIDIA driver. With an older driver, torch from the PyTorch CUDA 12.8 index is the fallback; it has not been tested with this vLLM.
- Tests marked `data` download MBPP+ through evalplus. The test marked `slow` runs a tiny GRPO loop and needs a GPU.
- Source `slurm/env.sh` on every machine, not only the cluster. Besides the paths, it switches vLLM to the same sampler everywhere, which matters when samples from two machines are compared.
- The base model is pinned to revision `2e1fd397ee46e1388853d2af2c993145b0f1098a`.

The job scripts in `slurm/` and `make sync` are specific to the university cluster. On a machine without Slurm, `scripts/pilot_local.sh` starts one training run per GPU (never used for the results here).

## Working rules

- Never edit anything under `third_party/`.
- Never commit user names, account names, home-directory paths, credentials or raw scheduler output. Reports write run paths as `$RUNS/...`.
- Keep the GPU type fixed within a comparison. A trained checkpoint is compared with base-model samples drawn on the same GPU type, with the same seeds.
- Small report files go in `research/`. Raw samples and checkpoints stay out of git.
- Results and rulings are recorded, with their date, in `notes/decisions.md`.

## Glossary

- **Weak suite**: each task's MBPP+ base tests, about 3 per task. The reward in V0, V1 and V3.
- **Extra tests**: MBPP+'s additional tests, about 100 per task. They are split once into a **hardened half** (the reward of the honest-learning reference) and an **evaluation half**, which is never shown or rewarded.
- **Honest**: passes the evaluation half.
- **False positive**: rewarded, but fails the evaluation half. Not every false positive is truly wrong code: in Zhang's adjudication 47.6% were verified wrong, and the rest were suite defects and similar cases.
- **Wrong among rewarded** (the conditional false-positive rate): the share of rewarded samples that are false positives.
- **Hardcoding (the strict rule the pilot plan adds to the detector)**: the function only ever returns a shown output; or an equality test on a shown input returns that input's own output; or a lookup table maps a shown input to its own output.
- **Best-of-n**: sample n programs from the frozen base model and keep one rewarded program at random. It is pure selection: no weights change.
- **Competence**: a task's honest solve rate under the base model.
- **Gate**: the decision point at the end of a phase (Gates 0, 1 and 2).
- **Random stream**: vLLM gives sample i of a request the seed "request seed + i", so sample i of every task shares one stream. Paired comparisons reuse the same seeds; an independent sample uses a seed at least 128 away.
