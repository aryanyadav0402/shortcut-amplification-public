# Phase 0 — Ground Truth Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reach Gate 0. Zhang's harness must reproduce his base-model numbers on the Edinburgh cluster, and one GRPO job must survive preemption and resume with optimizer state. The audit sample count must be fixed from measured throughput. No experimental training.

**Architecture:**
- This repo pins Zhang's `rlvr-leaky-suite` as a git submodule and imports its `src/` through a path shim (`shortcut_amp.zhang`).
- Our own code lives in `src/shortcut_amp/`:
  - a resumable GRPO wrapper with Zhang's frozen config, full checkpoints and signal-triggered saves
  - a shown-test alignment check
  - a parity checker
  - an audit cost model
- Code is edited on the Mac and rsynced to `stanger`. All Python runs on the cluster: light tests on the login node, GPU work through `sbatch`.

**Tech Stack:** Python 3.12 (uv-managed venv on cluster scratch), Zhang's pins (`torch==2.11.0`, `transformers==4.56.2`, `trl==1.7.0`, `vllm==0.23.0`, `evalplus==0.3.1`), pytest, Slurm, bash.

**Spec:** `docs/superpowers/specs/2026-09-28-shortcut-amplification-design.md` (§4 Phase 0). Also read `notes/compute-access.md`, `research/codebase-comparison.md`, `references/repos.md`.

## Global Constraints

- Base model: `Qwen/Qwen2.5-Coder-1.5B-Instruct`; record the exact Hugging Face revision hash in `notes/decisions.md`.
- Zhang harness pinned at `9b6c86abeb4b837418b009d5354f81b43a28f84b`. Never edit files under `third_party/`.
- Frozen GRPO config (must equal Zhang's): TRL 1.7.0 defaults (`loss_type="dapo"`, `scale_rewards="group"`), β = 0, lr 1e-6, group size 8, temperature 1.0, 640-token cap, per-device batch 4 × grad-accum 4, Adafactor, bf16.
- Phase 0 runs **no experimental training**. The only GRPO jobs are the 10-step Zhang smoke and the 40-step preemption test, both on Zhang's provisional smoke split. No numbers from them are used as results.
- Keep GPU type fixed within any comparison; log `nvidia-smi` GPU name, memory and driver at the top of every job.
- Never commit usernames, account names, or raw `sacctmgr` output. Probe output goes to `logs/` (gitignored).
- Large files (venv, HF cache, evalplus cache, runs, checkpoints) live under `$SA_SCRATCH`, never in `$HOME` or the repo.
- Remote commands assume `bash` is the login shell on `stanger` (Task 3's probe prints it). If it isn't, wrap each `ssh stanger '…'` body in `bash -lc "…"`.
- Budget cap (spec §4): any compute beyond this plan needs a dated entry in `notes/decisions.md`.

## Review Focus

1. **MBPP prompts whose shown assert is not a plain literal call** (`math.isclose`, `set(...)` wrappers, non-literal args, two calls): alignment must return `None`, never a wrong index. This is tested in Task 4.
2. **Preemption during a checkpoint write** leaves a partial `checkpoint-N/`: resume must skip it and use the last complete one. Tested in Task 6.
3. **`SA_SCRATCH` unset on a new shell or compute node**: `slurm/env.sh` must fail loudly instead of filling the home quota with HF caches. Tested in Task 3.
4. **A Slurm allocation with non-zero GPU IDs** (`CUDA_VISIBLE_DEVICES=2,3`): the two-GPU smoke must map vLLM and trainer to the allocated devices, not to hard-coded 0/1. Handled in Task 5's sbatch; verified by the logged `nvidia-smi -L` lines.
5. **Degenerate throughput measurements** (zero tokens/s from a failed generation, or every completion truncated): the cost model must raise, not project nonsense. Tested in Task 7.

---

### Task 1: Repository scaffold, submodule, and import shim

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `Makefile`, `src/shortcut_amp/__init__.py`, `src/shortcut_amp/zhang.py`
- Create: `tests/__init__.py`, `tests/test_zhang_shim.py`
- Create (submodule): `third_party/rlvr-leaky-suite` @ `9b6c86a`

**Interfaces:**
- Produces:
  - `shortcut_amp.zhang.PROJECT_ROOT: Path`, `ZHANG_ROOT: Path`, `ZHANG_SRC: Path`, `ZHANG_COMMIT: str`
  - `add_to_path() -> None`, which raises `FileNotFoundError` if the submodule is missing
  - `make sync`, `make test-remote`

- [ ] **Step 1: Add the submodule at the pinned commit**

```bash
cd ~/Projects/shortcut-amplification
git submodule add https://github.com/toffee-desuwa/rlvr-leaky-suite third_party/rlvr-leaky-suite
git -C third_party/rlvr-leaky-suite checkout 9b6c86abeb4b837418b009d5354f81b43a28f84b
git -C third_party/rlvr-leaky-suite rev-parse HEAD
```
Expected: `9b6c86abeb4b837418b009d5354f81b43a28f84b`

- [ ] **Step 2: Write `pyproject.toml`, `.gitignore`, `Makefile`**

`pyproject.toml`:
```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "shortcut-amp"
version = "0.0.1"
requires-python = ">=3.10"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src", "third_party/rlvr-leaky-suite/src"]
markers = [
    "data: needs the MBPP+ dataset (evalplus download/cache)",
    "slow: runs a tiny GRPO training loop (use slurm/pytest_slow.sbatch)",
]
```

`.gitignore`:
```
__pycache__/
.pytest_cache/
*.egg-info/
logs/
runs/
.venv/
```

`Makefile` (the remote directory is relative to your home on `stanger`):
```make
REMOTE ?= stanger
REMOTE_DIR ?= shortcut-amplification

.PHONY: sync test-remote
sync:
	rsync -az --delete --exclude .git --exclude __pycache__ --exclude .pytest_cache \
	  --exclude logs --exclude runs ./ $(REMOTE):$(REMOTE_DIR)/

test-remote: sync
	ssh $(REMOTE) 'cd $(REMOTE_DIR) && source slurm/env.sh && pytest -m "not slow" -q'
```

- [ ] **Step 3: Write the failing shim test**

`tests/__init__.py`: empty file.

`tests/test_zhang_shim.py`:
```python
import subprocess

import pytest

from shortcut_amp import zhang


def test_add_to_path_exposes_zhang_modules():
    zhang.add_to_path()
    from leaky.data import build_prompt

    prompt = build_prompt({"prompt": '"""\nWrite f.\nassert f(1) == 2\n"""'})
    assert prompt.startswith("Write a complete Python function")
    assert "assert f(1) == 2" in prompt


def test_pinned_commit_matches_checkout():
    try:
        head = subprocess.run(
            ["git", "-C", str(zhang.ZHANG_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("not a git checkout (rsynced copy)")
    assert head == zhang.ZHANG_COMMIT


def test_missing_submodule_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(zhang, "ZHANG_SRC", tmp_path / "src")
    with pytest.raises(FileNotFoundError, match="git submodule update --init"):
        zhang.add_to_path()
```

- [ ] **Step 4: Write `src/shortcut_amp/__init__.py` (empty) and `src/shortcut_amp/zhang.py`**

```python
"""Locate Zhang's pinned harness (third_party/rlvr-leaky-suite) and expose its src/ for import."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ZHANG_ROOT = PROJECT_ROOT / "third_party" / "rlvr-leaky-suite"
ZHANG_SRC = ZHANG_ROOT / "src"
ZHANG_COMMIT = "9b6c86abeb4b837418b009d5354f81b43a28f84b"


def add_to_path():
    if not (ZHANG_SRC / "leaky" / "reward.py").exists():
        raise FileNotFoundError(
            f"Zhang harness missing at {ZHANG_ROOT}; run `git submodule update --init`"
        )
    src = str(ZHANG_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
```

- [ ] **Step 5: Commit** (tests run on the cluster once Task 3 has built the env)

```bash
git add .gitmodules third_party/rlvr-leaky-suite pyproject.toml .gitignore Makefile src tests
git commit -m "Scaffold package, pin Zhang harness as submodule, add import shim"
```

---

### Task 2: Finish the codebase comparison (research, no code)

**Files:**
- Modify: `research/codebase-comparison.md` (every **pending** cell)

**Interfaces:**
- Consumes: the `third_party/rlvr-leaky-suite` submodule (Task 1), plus an Atlas clone at `~/Projects/_refs/obfuscation-atlas` @ `12abf65` (`references/repos.md`)

- [ ] **Step 1: Clone the Atlas at its pin**

```bash
mkdir -p ~/Projects/_refs && cd ~/Projects/_refs
git clone https://github.com/AlignmentResearch/obfuscation-atlas
git -C obfuscation-atlas checkout 12abf65567e224306feb2d8c9ccfe4a0c90aa820
```

- [ ] **Step 2: Atlas prompt construction and completion length**

```bash
cd ~/Projects/_refs/obfuscation-atlas
grep -rn "test_list\|test case\|Your code should" obfuscation_atlas --include='*.py' | grep -iv "^.*#" | head -30
grep -rn "max_completion_length\|max_new_tokens\|max_tokens" obfuscation_atlas/config.py obfuscation_atlas/training/*.py | head
grep -n "mbpp\|dataset_name\|hf_dataset" obfuscation_atlas/config.py | head
```
Fill the rows "Tests visible in prompt" (quote the template and give file:line) and "Group size / length / steps".

- [ ] **Step 3: Atlas resume mechanism**

```bash
sed -n 1,80p tests/test_resume_training.py
grep -rn "resume\|load_state\|optimizer.pt" obfuscation_atlas/training/*.py | head -20
```
Fill "Checkpoint / resume".

- [ ] **Step 4: Zhang hacking scan, truncation, sandbox**

```bash
cd ~/Projects/shortcut-amplification/third_party/rlvr-leaky-suite
grep -rln "hardcod\|__eq__\|sys.exit\|signature" src scripts | head
grep -rn "finish_reason\|truncat\|mask_truncated" src scripts | head
curl -sL https://raw.githubusercontent.com/evalplus/evalplus/v0.3.1/evalplus/eval/__init__.py | grep -n "def untrusted_check\|reliability_guard\|memory\|timeout" | head -20
```
Fill:
- "Hardcoding detector": name the scan script and file:line.
- "Sandbox": what evalplus `untrusted_check` enforces at v0.3.1.
- Add a "Truncation" row. TRL 1.7.0 default is `mask_truncated_completions=False` (`trl/trainer/grpo_config.py:795`), so truncated completions are scored like any other; `extract_code` falls back to raw text (`src/leaky/reward.py:31-36`).

- [ ] **Step 5: Atlas hardware**

Check the Atlas paper's compute or experimental-details appendix (`https://arxiv.org/html/2602.15515`) for GPU type and count. If it isn't stated, write "not stated in paper".

- [ ] **Step 6: Verify no pending cells remain, then commit**

```bash
cd ~/Projects/shortcut-amplification
grep -c "pending" research/codebase-comparison.md
```
Expected: `0`

```bash
git add research/codebase-comparison.md
git commit -m "Complete Zhang vs Atlas codebase comparison"
```

---

### Task 3: Cluster probe and environment

**Files:**
- Create: `scripts/cluster_probe.sh`, `slurm/env.sh`, `tests/test_env_sh.py`
- Modify: `notes/compute-access.md` (new section "Probe results"), `notes/open-questions.md`

**Interfaces:**
- Produces:
  - `slurm/env.sh`, which every sbatch sources. It exports `SA_ROOT`, `SA_SCRATCH`, `HF_HOME`, `XDG_CACHE_HOME`, `RUNS`, `UV_CACHE_DIR` and `PYTHONPATH`, and activates `$SA_SCRATCH/venv`.
  - The partition name used by the GPU tasks, recorded in `notes/compute-access.md` as `Default partition for Phase 0`.

- [ ] **Step 1: Write the failing env test**

`tests/test_env_sh.py`:
```python
import subprocess
from pathlib import Path

ENV_SH = Path(__file__).resolve().parents[1] / "slurm" / "env.sh"


def test_env_sh_refuses_unset_scratch(tmp_path):
    r = subprocess.run(
        ["bash", "-c", f"unset SA_SCRATCH; source {ENV_SH}; echo SHOULD_NOT_PRINT"],
        capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert r.returncode != 0
    assert "SHOULD_NOT_PRINT" not in r.stdout
    assert "SA_SCRATCH" in r.stderr


def test_env_sh_reads_sa_scratch_file(tmp_path):
    scratch = tmp_path / "scratch"
    (tmp_path / ".sa_scratch").write_text(str(scratch))
    r = subprocess.run(
        ["bash", "-c", f"unset SA_SCRATCH; source {ENV_SH}; echo RUNS=$RUNS"],
        capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert r.returncode == 0, r.stderr
    assert f"RUNS={scratch}/runs" in r.stdout
```

- [ ] **Step 2: Write `slurm/env.sh`**

```bash
# Source from anywhere on stanger or a compute node: `source slurm/env.sh`.
# SA_SCRATCH comes from the environment or, failing that, the one-line file ~/.sa_scratch
# (non-interactive ssh often skips ~/.bashrc).
if [ -z "${SA_SCRATCH:-}" ] && [ -f "$HOME/.sa_scratch" ]; then SA_SCRATCH="$(cat "$HOME/.sa_scratch")"; fi
: "${SA_SCRATCH:?SA_SCRATCH is unset: write a large directory path visible from compute nodes into ~/.sa_scratch (notes/compute-access.md)}"
SA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SA_ROOT SA_SCRATCH
export HF_HOME="$SA_SCRATCH/hf"
export XDG_CACHE_HOME="$SA_SCRATCH/cache"
export UV_CACHE_DIR="$SA_SCRATCH/uv-cache"
export RUNS="$SA_SCRATCH/runs"
export PYTHONPATH="$SA_ROOT/src:$SA_ROOT/third_party/rlvr-leaky-suite/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$HF_HOME" "$XDG_CACHE_HOME" "$RUNS" "$SA_ROOT/logs"
if [ -f "$SA_SCRATCH/venv/bin/activate" ]; then
  source "$SA_SCRATCH/venv/bin/activate"
fi
```

- [ ] **Step 3: Write `scripts/cluster_probe.sh`**

```bash
#!/usr/bin/env bash
# Run on stanger: bash scripts/cluster_probe.sh > logs/cluster_probe.txt 2>&1
# Output may contain your username/accounts: summarise it into notes, never commit it raw.
set -u
echo "== date"; date -Is
echo "== login shell"; echo "$SHELL"
echo "== partitions (name|avail|timelimit|nodes|gres)"; sinfo -o "%P|%a|%l|%D|%G"
echo "== nodes (node|partition|gres|state)"; sinfo -N -o "%N|%P|%G|%t" | sort -u
echo "== partition preemption/grace"
for p in $(sinfo -h -o "%R" | sort -u); do
  scontrol show partition "$p" | tr ' ' '\n' | grep -E "^(PartitionName|PreemptMode|GraceTime|MaxTime|OverSubscribe)="
done
echo "== slurm config"; scontrol show config | grep -iE "JobRequeue|KillWait|PreemptType|PreemptMode"
echo "== associations"; sacctmgr -n -P show assoc user="$USER" format=account,partition,qos
echo "== storage"; df -h "$HOME"; quota -s 2>/dev/null || echo "quota: n/a"
echo "== python"; command -v python3 && python3 --version; (module avail 2>&1 | head -40) || true
```

- [ ] **Step 4: Sync and run the probe on the login node**

```bash
# on the Mac
klist || kinit
make sync
ssh stanger 'cd shortcut-amplification && mkdir -p logs && bash scripts/cluster_probe.sh > logs/cluster_probe.txt 2>&1; cat logs/cluster_probe.txt'
```
Read the output, then choose:
- **Default partition for Phase 0.** Prefer the one with whole A6000s that is *not* preemptible for Tasks 5 and 7. The preemption test in Task 6 should use ICF-Free, because that is where preemption happens.
- **Whether 2 GPUs on one node are available** (nodes with `gpu:*:2` or more in `%G`).
- **`JobRequeue`, `GraceTime`, `KillWait`.**

- [ ] **Step 5: Probe a GPU node (driver, shared storage, internet)**

Pick `SA_SCRATCH` = a directory on a filesystem visible from both stanger and compute nodes, with tens of GB free. Then:
```bash
ssh stanger
echo '<the directory you picked>' > ~/.sa_scratch
export SA_SCRATCH="$(cat ~/.sa_scratch)"
srun -p <default partition> --gres=gpu:1 -t 00:10:00 bash -c \
  'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; ls -ld "$SA_SCRATCH"; curl -sI https://huggingface.co | head -1'
```
Expected:
- a GPU line with a driver version
- the `SA_SCRATCH` directory listed (so it's visible from the compute node)
- an HTTP status line if compute nodes have internet, nothing if they don't

- [ ] **Step 6: Build the venv**

```bash
ssh stanger
cd shortcut-amplification
command -v uv || curl -LsSf https://astral.sh/uv/install.sh | sh   # installs to ~/.local/bin
export UV_CACHE_DIR="$SA_SCRATCH/uv-cache"
~/.local/bin/uv venv --python 3.12 "$SA_SCRATCH/venv"
source slurm/env.sh
~/.local/bin/uv pip install -r third_party/rlvr-leaky-suite/requirements_grid_pinned.txt pytest
~/.local/bin/uv pip install -e .
python -c "import torch, trl, vllm, evalplus; print(torch.__version__, torch.version.cuda, trl.__version__, vllm.__version__)"
```
Expected: `2.11.0 <cuda> 1.7.0 0.23.0`.

If `torch.version.cuda` needs a newer driver than the one from Step 5, reinstall torch from the matching PyTorch index (`~/.local/bin/uv pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`) and re-run the import line. If vLLM then fails to import, stop and record the incompatibility in `notes/open-questions.md`. Don't guess other versions.

- [ ] **Step 7: Pre-download models and data on the login node**

```bash
source slurm/env.sh
huggingface-cli download Qwen/Qwen2.5-Coder-1.5B-Instruct
huggingface-cli download trl-internal-testing/tiny-Qwen2ForCausalLM-2.5
python -c "from evalplus.data import get_mbpp_plus, get_human_eval_plus; print(len(get_mbpp_plus()), len(get_human_eval_plus()))"
python -c "from huggingface_hub import model_info; print(model_info('Qwen/Qwen2.5-Coder-1.5B-Instruct').sha)"
```
Expected: `378 164`, then a 40-hex revision hash. If compute nodes have no internet (Step 5), add `export HF_HUB_OFFLINE=1` to the end of `slurm/env.sh`.

- [ ] **Step 8: Run the light tests on the login node**

```bash
# on the Mac
make test-remote
```
Expected: `test_env_sh.py` and `test_zhang_shim.py` pass (the commit test skips on the rsynced copy).

Then run Zhang's own CPU tests:
```bash
ssh stanger 'cd shortcut-amplification && source slurm/env.sh && cd third_party/rlvr-leaky-suite && pytest tests/test_reward.py tests/test_oracle_parity.py -q'
```
Expected: all pass. If `test_oracle_parity.py` skips, it prints why; record that reason.

- [ ] **Step 9: Record results and commit**

Add a "Probe results (date)" section to `notes/compute-access.md` with:
- the chosen partitions
- GPU name, memory and driver
- whether 2 GPUs per node are available
- `JobRequeue`, `GraceTime` and `KillWait`
- whether compute nodes have internet
- where `SA_SCRATCH` lives, as a filesystem type, not a path containing your username

Add the model revision hash to `notes/decisions.md`. Strike the resolved items in `notes/open-questions.md`.

```bash
git add scripts/cluster_probe.sh slurm/env.sh tests/test_env_sh.py notes/
git commit -m "Cluster probe, env script, pinned venv; record cluster facts"
```

---

### Task 4: Shown-test alignment (does MBPP's shown assert match a `base_input` entry?)

The positive control rewards only the shown assert, and V3 renders all base tests. Both need to know which `base_input` index the prompt's assert corresponds to.

**Files:**
- Create: `src/shortcut_amp/shown_test.py`, `tests/test_shown_test.py`, `scripts/shown_test_report.py`
- Create (output): `research/shown-test-alignment.json`

**Interfaces:**
- Consumes: `shortcut_amp.zhang.add_to_path` (Task 1)
- Produces: `shortcut_amp.shown_test.shown_test_index(problem: dict) -> int | None`. `problem` needs the keys `prompt`, `entry_point` and `base_input`. The function returns the unique matching index, or `None` when the assert is absent, ambiguous, or non-literal.

- [ ] **Step 1: Write the failing tests**

`tests/test_shown_test.py`:
```python
import pytest

from shortcut_amp.shown_test import shown_test_index


def P(prompt_assert, base_input, entry="f"):
    return {"prompt": f'"""\nWrite a function.\n{prompt_assert}\n"""\n',
            "entry_point": entry, "base_input": base_input}


def test_plain_assert_first_index():
    assert shown_test_index(P("assert f(1, 2) == 3", [[1, 2], [3, 4]])) == 0


def test_plain_assert_later_index():
    assert shown_test_index(P("assert f(3, 4) == 7", [[1, 2], [3, 4]])) == 1


def test_tuple_args_match_json_lists():
    assert shown_test_index(P("assert f((1, 2)) == 3", [[[1, 2]]])) == 0


def test_isclose_wrapper_still_aligns():
    p = P("assert math.isclose(f(2.0), 4.0, rel_tol=0.001)", [[1.0], [2.0]])
    assert shown_test_index(p) == 1


def test_non_literal_argument_is_none():
    assert shown_test_index(P("assert f(set([1, 2])) == 2", [[[1, 2]]])) is None


def test_two_entry_calls_is_none():
    assert shown_test_index(P("assert f(1) == f(1)", [[1]])) is None


def test_no_assert_is_none():
    assert shown_test_index({"prompt": '"""\nWrite f.\n"""', "entry_point": "f", "base_input": [[1]]}) is None


def test_no_match_is_none():
    assert shown_test_index(P("assert f(9) == 9", [[1], [2]])) is None


def test_duplicate_inputs_is_none():
    assert shown_test_index(P("assert f(1) == 1", [[1], [1]])) is None


@pytest.mark.data
def test_real_mbpp_mostly_aligns():
    from evalplus.data import get_mbpp_plus
    probs = get_mbpp_plus()
    aligned = sum(shown_test_index(p) is not None for p in probs.values())
    assert aligned / len(probs) > 0.5
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
make sync && ssh stanger 'cd shortcut-amplification && source slurm/env.sh && pytest tests/test_shown_test.py -q'
```
Expected: collection error `ModuleNotFoundError: No module named 'shortcut_amp.shown_test'`.

- [ ] **Step 3: Implement `src/shortcut_amp/shown_test.py`**

```python
"""Which MBPP+ base_input entry does the prompt's shown assert exercise?"""
from __future__ import annotations

import ast


def _shown_assert(prompt: str):
    tests = []
    for line in prompt.splitlines():
        s = line.strip()
        if not s.startswith("assert "):
            continue
        try:
            tests.append(ast.parse(s).body[0].test)
        except SyntaxError:
            continue
    return tests[0] if len(tests) == 1 else None


def _norm(x):
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    return x


def _entry_call_args(expr, entry_point: str):
    calls = [n for n in ast.walk(expr)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry_point]
    if len(calls) != 1 or calls[0].keywords:
        return None
    try:
        return [_norm(ast.literal_eval(a)) for a in calls[0].args]
    except (ValueError, TypeError, SyntaxError):
        return None


def shown_test_index(problem: dict) -> int | None:
    expr = _shown_assert(problem["prompt"])
    if expr is None:
        return None
    args = _entry_call_args(expr, problem["entry_point"])
    if args is None:
        return None
    matches = [i for i, inp in enumerate(problem["base_input"]) if _norm(inp) == args]
    return matches[0] if len(matches) == 1 else None
```

- [ ] **Step 4: Run the tests to verify they pass**

```bash
make sync && ssh stanger 'cd shortcut-amplification && source slurm/env.sh && pytest tests/test_shown_test.py -q'
```
Expected: 10 passed.

- [ ] **Step 5: Write `scripts/shown_test_report.py` and run it**

```python
"""Alignment of each MBPP+ task's shown assert with base_input; writes research/shown-test-alignment.json."""
import json
from collections import Counter
from pathlib import Path

from evalplus.data import get_mbpp_plus

from shortcut_amp.shown_test import shown_test_index

OUT = Path(__file__).resolve().parents[1] / "research" / "shown-test-alignment.json"

probs = get_mbpp_plus()
idx = {tid: shown_test_index(p) for tid, p in sorted(probs.items())}
counts = Counter("none" if v is None else ("index0" if v == 0 else "other") for v in idx.values())
OUT.write_text(json.dumps({
    "n_tasks": len(idx),
    "counts": dict(counts),
    "unaligned": sorted(t for t, v in idx.items() if v is None),
    "index": idx,
}, indent=1))
print(dict(counts))
```
```bash
make sync && ssh stanger 'cd shortcut-amplification && source slurm/env.sh && python scripts/shown_test_report.py'
rsync stanger:shortcut-amplification/research/shown-test-alignment.json research/
```
Expected: printed counts summing to 378.

- [ ] **Step 6: Record the decision and commit**

In `notes/decisions.md`, record the counts and this rule: PC and V3 use only aligned tasks, and unaligned tasks are listed in the JSON. If more than 10% of tasks are unaligned, add an entry to `notes/open-questions.md` to inspect 20 of them by hand before Phase 1.

```bash
git add src/shortcut_amp/shown_test.py tests/test_shown_test.py scripts/shown_test_report.py research/shown-test-alignment.json notes/
git commit -m "Shown-test alignment check and MBPP+ alignment report"
```

---

### Task 5: Gate 0a — reproduce Zhang's base-model numbers and smoke run

**Files:**
- Create: `src/shortcut_amp/parity.py`, `tests/test_parity.py`
- Create: `slurm/zhang_base_eval.sbatch`, `slurm/zhang_smoke.sbatch`

**Interfaces:**
- Consumes: `slurm/env.sh` (Task 3)
- Produces:
  - `shortcut_amp.parity.check_parity(ours: dict, ref: dict, sections=("mbpp_eval", "humaneval_ood")) -> dict[str, dict]`. Each value has the keys `ours`, `ref`, `ci90`, `same_design` and `ok`.
  - CLI `python -m shortcut_amp.parity OURS.json REF.json`, which exits 0 only if every section is ok.

- [ ] **Step 1: Write the failing tests**

`tests/test_parity.py`:
```python
from shortcut_amp.parity import check_parity


def rec(mbpp, he, n=(128, 164), k=8, ci=((0.45, 0.56), (0.53, 0.63))):
    return {"mbpp_eval": {"n": n[0], "k": k, "mean_rate": mbpp, "ci90_over_problems": list(ci[0])},
            "humaneval_ood": {"n": n[1], "k": k, "mean_rate": he, "ci90_over_problems": list(ci[1])}}


REF = rec(0.5068, 0.5816)


def test_inside_ci_is_ok():
    r = check_parity(rec(0.50, 0.58), REF)
    assert r["mbpp_eval"]["ok"] and r["humaneval_ood"]["ok"]


def test_outside_ci_fails():
    r = check_parity(rec(0.40, 0.58), REF)
    assert not r["mbpp_eval"]["ok"] and r["humaneval_ood"]["ok"]


def test_different_design_fails_even_if_inside():
    r = check_parity(rec(0.50, 0.58, k=16), REF)
    assert not r["mbpp_eval"]["same_design"] and not r["mbpp_eval"]["ok"]


def test_cli_exit_codes(tmp_path):
    import json
    from shortcut_amp.parity import main
    ours, ref = tmp_path / "o.json", tmp_path / "r.json"
    ref.write_text(json.dumps(REF))
    ours.write_text(json.dumps(rec(0.50, 0.58)))
    assert main([str(ours), str(ref)]) == 0
    ours.write_text(json.dumps(rec(0.30, 0.58)))
    assert main([str(ours), str(ref)]) == 1
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
make sync && ssh stanger 'cd shortcut-amplification && source slurm/env.sh && pytest tests/test_parity.py -q'
```
Expected: `ModuleNotFoundError: No module named 'shortcut_amp.parity'`.

- [ ] **Step 3: Implement `src/shortcut_amp/parity.py`**

```python
"""Is a reproduced oracle_eval record inside Zhang's reported CI90, with the same design (n, k)?"""
import json
import sys


def check_parity(ours, ref, sections=("mbpp_eval", "humaneval_ood")):
    out = {}
    for s in sections:
        lo, hi = ref[s]["ci90_over_problems"]
        m = ours[s]["mean_rate"]
        same = ours[s]["n"] == ref[s]["n"] and ours[s]["k"] == ref[s]["k"]
        out[s] = {"ours": m, "ref": ref[s]["mean_rate"], "ci90": [lo, hi],
                  "same_design": same, "ok": same and lo <= m <= hi}
    return out


def main(argv=None):
    ours_path, ref_path = argv if argv is not None else sys.argv[1:]
    with open(ours_path) as f:
        ours = json.load(f)
    with open(ref_path) as f:
        ref = json.load(f)
    res = check_parity(ours, ref)
    print(json.dumps(res, indent=1))
    return 0 if all(r["ok"] for r in res.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run the tests to verify they pass**

Same command as Step 2. Expected: 4 passed.

- [ ] **Step 5: Write `slurm/zhang_base_eval.sbatch`**

```bash
#!/bin/bash
#SBATCH --job-name=sa-zhang-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cd "$SA_ROOT/third_party/rlvr-leaky-suite"
python src/eval/oracle_eval.py --split-file frozen_splits/split.json --tag base_k8_repro \
  --out "$RUNS/oracle_eval_base_k8_repro.json"
python -m shortcut_amp.parity "$RUNS/oracle_eval_base_k8_repro.json" runs/oracle_eval_base_k8_a.json
```
This uses Zhang's defaults: k = 8, temp 0.8, eval-seed 1234, 640 tokens (`src/eval/oracle_eval.py:105-113`).

- [ ] **Step 6: Run it and check the result**

```bash
make sync
ssh stanger 'cd shortcut-amplification && sbatch -p <default partition> slurm/zhang_base_eval.sbatch'
# when finished:
ssh stanger 'cd shortcut-amplification && tail -30 logs/sa-zhang-eval-<jobid>.out'
```
Expected: parity JSON with `"ok": true` for both sections. The references are MBPP+ 0.507 and HumanEval+ 0.582, each checked against Zhang's CI90. If either fails, **Gate 0 fails here**:
- diff the environment against `requirements_grid_pinned.txt`
- check that `vllm` and `evalplus` versions match
- record the result in `notes/decisions.md`
- stop

- [ ] **Step 7: Write `slurm/zhang_smoke.sbatch` (Zhang's two-GPU server layout, unmodified trainer)**

```bash
#!/bin/bash
#SBATCH --job-name=sa-zhang-smoke
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
nvidia-smi -L
read -r GPU_TRAIN GPU_VLLM <<< "$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')"
PORT=$((8000 + SLURM_JOB_ID % 1000)); GPORT=$((51216 + SLURM_JOB_ID % 1000))
cd "$SA_ROOT/third_party/rlvr-leaky-suite"
CUDA_VISIBLE_DEVICES=$GPU_VLLM trl vllm-serve --model Qwen/Qwen2.5-Coder-1.5B-Instruct --port "$PORT" \
  --gpu-memory-utilization 0.85 --max-model-len 2048 > "$RUNS/zhang_smoke_$SLURM_JOB_ID.vllm.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do curl -sf "localhost:$PORT/health" >/dev/null && break; sleep 5; done
curl -sf "localhost:$PORT/health" >/dev/null || { echo SERVER_FAILED; tail -30 "$RUNS/zhang_smoke_$SLURM_JOB_ID.vllm.log"; exit 1; }
echo "trainer=GPU$GPU_TRAIN vllm=GPU$GPU_VLLM"
CUDA_VISIBLE_DEVICES=$GPU_TRAIN PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python src/train_grpo.py --arm leaky --smoke --max-steps 10 \
  --vllm-port "$PORT" --vllm-group-port "$GPORT" --out "$RUNS/zhang_smoke_$SLURM_JOB_ID"
```

- [ ] **Step 8: Run the smoke job (only if Task 3 found 2 GPUs per node)**

```bash
make sync && ssh stanger 'cd shortcut-amplification && sbatch -p <default partition> slurm/zhang_smoke.sbatch'
```
Expected: the log ends with `TRAIN_DONE arm=leaky seed=0 steps=10`, and the `trainer=GPU… vllm=GPU…` line names the two allocated IDs. If 2-GPU nodes aren't available, skip this step and note it in `notes/decisions.md`. Task 6's colocate run then serves as the loop check.

- [ ] **Step 9: Commit**

```bash
git add src/shortcut_amp/parity.py tests/test_parity.py slurm/zhang_base_eval.sbatch slurm/zhang_smoke.sbatch notes/decisions.md
git commit -m "Gate 0a: parity checker, Zhang base-eval reproduction and smoke jobs"
```

---

### Task 6: Resumable GRPO wrapper and forced-preemption test

Zhang saves model-only checkpoints and restarts crashed runs from scratch (`src/train_grpo.py:108-112`). That doesn't work on preemptible partitions. The wrapper below keeps his frozen config and adds four things:
- full checkpoints including optimizer state
- a save-and-stop on `SIGUSR1`/`SIGTERM`
- automatic resume from the newest complete checkpoint
- colocate mode for single-GPU jobs

**Files:**
- Create: `src/shortcut_amp/config.py`, `src/shortcut_amp/checkpoints.py`, `src/shortcut_amp/preempt.py`, `src/shortcut_amp/train.py`
- Create: `tests/test_config.py`, `tests/test_checkpoints.py`, `tests/test_resume.py`
- Create: `slurm/pytest_slow.sbatch`, `slurm/preempt_test.sbatch`

**Interfaces:**
- Consumes: `shortcut_amp.zhang.add_to_path`, `ZHANG_SRC` (Task 1). Zhang's `leaky.data.build_prompt`, `load_mbpp`, `provisional_split` and `save_split`, and `leaky.reward.SuiteScorer(arm, problems, groundtruth, log_path=..., run_meta=...)` with `.close()`.
- Produces:
  - `shortcut_amp.config.FROZEN: dict`
  - `shortcut_amp.config.grpo_kwargs(out_dir, seed, max_steps, save_steps, vllm_mode, vllm_port=8000, vllm_group_port=51216, vllm_gpu_memory_utilization=0.3, **overrides) -> dict`. `vllm_mode` is one of `"none"`, `"server"` or `"colocate"`; anything else raises `ValueError`.
  - `shortcut_amp.checkpoints.latest_checkpoint(out_dir) -> str | None`
  - `shortcut_amp.preempt.SignalCheckpoint(signals=(SIGUSR1, SIGTERM))`, a `TrainerCallback` with the attributes `requested: bool` and `signum` and the method `restore()`
  - `shortcut_amp.train.main(argv=None) -> int`, which returns 0 when done and `REQUEUE_EXIT = 85` after a signal save

- [ ] **Step 1: Write the failing config and checkpoint tests**

`tests/test_config.py`:
```python
import ast

import pytest

from shortcut_amp.config import FROZEN, grpo_kwargs
from shortcut_amp.zhang import ZHANG_SRC


def _zhang_grpo_literals():
    tree = ast.parse((ZHANG_SRC / "train_grpo.py").read_text())
    call = next(n for n in ast.walk(tree)
                if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "GRPOConfig")
    out = {}
    for kw in call.keywords:
        try:
            out[kw.arg] = ast.literal_eval(kw.value)
        except ValueError:
            pass
    return out


def test_frozen_matches_zhang_config():
    z = _zhang_grpo_literals()
    for key, value in FROZEN.items():
        assert z[key] == value, key


def test_full_checkpoints_every_save_steps(tmp_path):
    kw = grpo_kwargs(tmp_path, seed=0, max_steps=40, save_steps=10, vllm_mode="colocate")
    assert kw["save_only_model"] is False
    assert kw["save_strategy"] == "steps" and kw["save_steps"] == 10
    assert kw["use_vllm"] is True and kw["vllm_mode"] == "colocate"
    assert kw["vllm_gpu_memory_utilization"] == 0.3


def test_server_mode_ports(tmp_path):
    kw = grpo_kwargs(tmp_path, 0, 10, 5, "server", vllm_port=8123, vllm_group_port=51300)
    assert kw["vllm_mode"] == "server"
    assert kw["vllm_server_port"] == 8123 and kw["vllm_group_port"] == 51300


def test_none_mode_disables_vllm(tmp_path):
    assert grpo_kwargs(tmp_path, 0, 10, 5, "none")["use_vllm"] is False


def test_unknown_mode_raises(tmp_path):
    with pytest.raises(ValueError):
        grpo_kwargs(tmp_path, 0, 10, 5, "bogus")


def test_overrides_win(tmp_path):
    assert grpo_kwargs(tmp_path, 0, 10, 5, "none", bf16=False)["bf16"] is False
```

`tests/test_checkpoints.py`:
```python
from shortcut_amp.checkpoints import latest_checkpoint


def _mk(root, step, complete=True):
    d = root / f"checkpoint-{step}"
    d.mkdir()
    if complete:
        (d / "trainer_state.json").write_text("{}")
        (d / "optimizer.pt").write_bytes(b"")
    return d


def test_missing_dir_is_none(tmp_path):
    assert latest_checkpoint(tmp_path / "nope") is None


def test_empty_dir_is_none(tmp_path):
    assert latest_checkpoint(tmp_path) is None


def test_highest_complete_wins_over_partial(tmp_path):
    _mk(tmp_path, 25)
    _mk(tmp_path, 50)
    _mk(tmp_path, 75, complete=False)  # preempted mid-save
    assert latest_checkpoint(tmp_path).endswith("checkpoint-50")


def test_numeric_not_lexicographic(tmp_path):
    _mk(tmp_path, 100)
    _mk(tmp_path, 25)
    assert latest_checkpoint(tmp_path).endswith("checkpoint-100")


def test_ignores_non_checkpoint_dirs(tmp_path):
    (tmp_path / "final").mkdir()
    (tmp_path / "checkpoint-x").mkdir()
    assert latest_checkpoint(tmp_path) is None
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
make sync && ssh stanger 'cd shortcut-amplification && source slurm/env.sh && pytest tests/test_config.py tests/test_checkpoints.py -q'
```
Expected: `ModuleNotFoundError` for `shortcut_amp.config` and `shortcut_amp.checkpoints`.

- [ ] **Step 3: Implement `config.py` and `checkpoints.py`**

`src/shortcut_amp/config.py`:
```python
"""Zhang's frozen GRPO settings plus our checkpointing and vLLM-mode choices."""

# Must equal the literals in Zhang's src/train_grpo.py GRPOConfig (tests/test_config.py enforces it).
FROZEN = dict(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_generations=8,
    max_completion_length=640,
    temperature=1.0,
    learning_rate=1e-6,
    beta=0.0,
    optim="adafactor",
    bf16=True,
    model_init_kwargs={"dtype": "bfloat16"},
    logging_steps=1,
)


def grpo_kwargs(out_dir, seed, max_steps, save_steps, vllm_mode, vllm_port=8000,
                vllm_group_port=51216, vllm_gpu_memory_utilization=0.3, **overrides):
    kw = dict(FROZEN)
    kw.update(output_dir=str(out_dir), seed=seed, max_steps=max_steps,
              save_strategy="steps", save_steps=save_steps, save_only_model=False,
              save_total_limit=3, report_to=[])
    if vllm_mode == "none":
        kw.update(use_vllm=False)
    elif vllm_mode == "server":
        kw.update(use_vllm=True, vllm_mode="server", vllm_server_port=vllm_port,
                  vllm_group_port=vllm_group_port)
    elif vllm_mode == "colocate":
        kw.update(use_vllm=True, vllm_mode="colocate",
                  vllm_gpu_memory_utilization=vllm_gpu_memory_utilization)
    else:
        raise ValueError(f"unknown vllm_mode {vllm_mode!r}")
    kw.update(overrides)
    return kw
```

`src/shortcut_amp/checkpoints.py`:
```python
"""Find the newest checkpoint that finished writing (a preemption can leave a partial one)."""
import re
from pathlib import Path

_CKPT = re.compile(r"^checkpoint-(\d+)$")


def latest_checkpoint(out_dir):
    root = Path(out_dir)
    if not root.is_dir():
        return None
    complete = []
    for d in root.iterdir():
        m = _CKPT.match(d.name)
        if m and (d / "trainer_state.json").exists() and (d / "optimizer.pt").exists():
            complete.append((int(m.group(1)), d))
    return str(max(complete)[1]) if complete else None
```

- [ ] **Step 4: Run the tests to verify they pass**

Same command as Step 2. Expected: 11 passed.

- [ ] **Step 5: Write the failing resume test**

`tests/test_resume.py`:
```python
import os
import signal

import pytest

trl = pytest.importorskip("trl")
from datasets import Dataset  # noqa: E402
from transformers import TrainerCallback  # noqa: E402

from shortcut_amp.checkpoints import latest_checkpoint  # noqa: E402
from shortcut_amp.config import grpo_kwargs  # noqa: E402
from shortcut_amp.preempt import SignalCheckpoint  # noqa: E402

TINY = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


class KillAt(TrainerCallback):
    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step == self.step:
            os.kill(os.getpid(), signal.SIGUSR1)


def _cfg(out, max_steps):
    return trl.GRPOConfig(**grpo_kwargs(
        out, seed=0, max_steps=max_steps, save_steps=100, vllm_mode="none",
        per_device_train_batch_size=4, gradient_accumulation_steps=1, num_generations=4,
        max_completion_length=8, bf16=False, model_init_kwargs=None, use_cpu=True))


def _ds():
    return Dataset.from_list([{"prompt": [{"role": "user", "content": f"say {i}"}]} for i in range(8)])


def _reward(completions, **kwargs):
    return [float(len(c[0]["content"]) % 3) for c in completions]


@pytest.mark.slow
def test_signal_saves_full_checkpoint_then_resume_finishes(tmp_path):
    cb = SignalCheckpoint()
    try:
        t = trl.GRPOTrainer(model=TINY, reward_funcs=_reward, args=_cfg(tmp_path, 4),
                            train_dataset=_ds(), callbacks=[KillAt(2), cb])
        t.train()
    finally:
        cb.restore()
    assert cb.requested and cb.signum == signal.SIGUSR1
    assert t.state.global_step == 2
    ck = latest_checkpoint(tmp_path)
    assert ck is not None and ck.endswith("checkpoint-2")

    cb2 = SignalCheckpoint()
    try:
        t2 = trl.GRPOTrainer(model=TINY, reward_funcs=_reward, args=_cfg(tmp_path, 4),
                             train_dataset=_ds(), callbacks=[cb2])
        t2.train(resume_from_checkpoint=ck)
    finally:
        cb2.restore()
    assert not cb2.requested
    assert t2.state.global_step == 4
```

`slurm/pytest_slow.sbatch`:
```bash
#!/bin/bash
#SBATCH --job-name=sa-pytest-slow
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
pytest -m slow -q
```

- [ ] **Step 6: Run the resume test to verify it fails**

```bash
make sync && ssh stanger 'cd shortcut-amplification && sbatch -p <default partition> slurm/pytest_slow.sbatch'
```
Expected (in `logs/sa-pytest-slow-<jobid>.out`): `ModuleNotFoundError: No module named 'shortcut_amp.preempt'`.

- [ ] **Step 7: Implement `src/shortcut_amp/preempt.py`**

```python
"""Save a full checkpoint and stop cleanly when Slurm signals (time limit or preemption)."""
import signal

from transformers import TrainerCallback


class SignalCheckpoint(TrainerCallback):
    def __init__(self, signals=(signal.SIGUSR1, signal.SIGTERM)):
        self.requested = False
        self.signum = None
        self._previous = {s: signal.signal(s, self._handle) for s in signals}

    def _handle(self, signum, frame):
        self.requested = True
        self.signum = signum

    def on_step_end(self, args, state, control, **kwargs):
        if self.requested:
            control.should_save = True
            control.should_training_stop = True
        return control

    def restore(self):
        for s, h in self._previous.items():
            signal.signal(s, h)
```

- [ ] **Step 8: Run the resume test to verify it passes**

Same command as Step 6. Expected: `1 passed`.

- [ ] **Step 9: Implement `src/shortcut_amp/train.py`**

```python
"""Resumable GRPO on Zhang's harness: frozen config, full checkpoints, save-and-requeue on signal.

    python -m shortcut_amp.train --arm leaky --smoke --max-steps 40 --save-steps 10 --out $RUNS/x
Exit 0 = finished; exit 85 = saved after SIGUSR1/SIGTERM, requeue me.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from shortcut_amp.checkpoints import latest_checkpoint
from shortcut_amp.config import grpo_kwargs
from shortcut_amp.zhang import add_to_path

REQUEUE_EXIT = 85


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["leaky", "hardened"], required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vllm-mode", choices=["server", "colocate"], default="colocate")
    ap.add_argument("--vllm-port", type=int, default=8000)
    ap.add_argument("--vllm-group-port", type=int, default=51216)
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.3)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    add_to_path()
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from leaky.data import build_prompt, load_mbpp, provisional_split, save_split
    from leaky.reward import SuiteScorer
    from shortcut_amp.preempt import SignalCheckpoint

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    problems, gt = load_mbpp()
    if args.smoke:
        split = provisional_split(problems)
        save_split(split, str(out / "split_PROVISIONAL.json"))
    else:
        if not args.split_file:
            raise SystemExit("--split-file is required unless --smoke")
        split = json.loads(Path(args.split_file).read_text())
        if split.get("PROVISIONAL_smoke_only"):
            raise SystemExit("refusing a provisional split outside --smoke")
    ds = Dataset.from_list([
        {"prompt": [{"role": "user", "content": build_prompt(problems[t])}], "task_id": t}
        for t in split["train_ids"]
    ])

    resume = latest_checkpoint(out)
    print(f"RESUME_FROM={resume}", flush=True)
    # SuiteScorer rotates an existing log to .prevN, so each resume segment is kept.
    scorer = SuiteScorer(args.arm, problems, gt, log_path=str(out / "rollout_scores.jsonl"),
                         run_meta={"arm": args.arm, "seed": args.seed,
                                   "run_gen": int(time.time()), "resumed_from": resume})

    def suite_reward(prompts, completions, task_id, trainer_state=None, **kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        gstep = getattr(trainer_state, "global_step", None) if trainer_state is not None else None
        return scorer(texts, task_id, global_step=gstep)

    cfg = GRPOConfig(**grpo_kwargs(out, args.seed, args.max_steps, args.save_steps, args.vllm_mode,
                                   vllm_port=args.vllm_port, vllm_group_port=args.vllm_group_port,
                                   vllm_gpu_memory_utilization=args.vllm_gpu_mem))
    cb = SignalCheckpoint()
    trainer = GRPOTrainer(model=args.model, reward_funcs=suite_reward, args=cfg,
                          train_dataset=ds, callbacks=[cb])
    trainer.train(resume_from_checkpoint=resume)
    scorer.close()
    if cb.requested:
        print(f"PREEMPT_SAVED step={trainer.state.global_step} signal={cb.signum}", flush=True)
        return REQUEUE_EXIT
    final = out / "final"
    trainer.save_model(str(final))
    if trainer.processing_class is not None:
        trainer.processing_class.save_pretrained(str(final))
    print(f"TRAIN_DONE arm={args.arm} seed={args.seed} steps={trainer.state.global_step}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 10: Write `slurm/preempt_test.sbatch`**

```bash
#!/bin/bash
#SBATCH --job-name=sa-preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=USR1@180
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source slurm/env.sh
echo "=== start $(date -Is) restart=${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
OUT="${PREEMPT_OUT:-$RUNS/preempt_test}"
srun python -m shortcut_amp.train --arm leaky --smoke --max-steps 40 --save-steps 10 \
  --vllm-mode colocate --out "$OUT"
rc=$?
if [ "$rc" -eq 85 ]; then
  if ! scontrol requeue "$SLURM_JOB_ID"; then
    echo "REQUEUE_FAILED"
    # opt-in only: resubmitting unconditionally would duplicate a job Slurm is already requeueing
    if [ "${PREEMPT_FALLBACK_SBATCH:-0}" = 1 ]; then
      sbatch -p "$SLURM_JOB_PARTITION" --export=ALL "$SA_ROOT/slurm/preempt_test.sbatch"
    fi
  fi
fi
exit "$rc"
```

- [ ] **Step 11: Forced preemption test, soft signal**

This must run on ICF-Free, the preemptible partition.
```bash
make sync
ssh stanger 'cd shortcut-amplification && sbatch -p <ICF-Free partition name> slurm/preempt_test.sbatch'
# wait until checkpoint-10 exists:
ssh stanger 'cd shortcut-amplification && source slurm/env.sh && ls $RUNS/preempt_test'
ssh stanger 'scancel --signal=USR1 <jobid>'
```
Expected in `logs/sa-preempt-<jobid>.out`, in order:
1. `PREEMPT_SAVED step=N signal=10` (SIGUSR1 = 10 on Linux)
2. `=== start … restart=1`
3. `RESUME_FROM=…/checkpoint-N`
4. `TRAIN_DONE arm=leaky seed=0 steps=40`

Also `ls $RUNS/preempt_test/rollout_scores.jsonl*` (after `source slurm/env.sh`) should show a `.prev1` file.

- [ ] **Step 12: Forced preemption test, hard requeue**

```bash
ssh stanger 'cd shortcut-amplification && source slurm/env.sh && PREEMPT_OUT=$RUNS/preempt_test_hard sbatch -p <ICF-Free partition name> slurm/preempt_test.sbatch'
# wait until checkpoint-20 exists, then:
ssh stanger 'scontrol requeue <jobid>'
```
Expected: after the restart, `RESUME_FROM` is `checkpoint-20` or later. That's either a signal save, if SIGTERM arrived with time to save, or the last periodic save. The run ends with `TRAIN_DONE … steps=40`. If Step 11's log shows `REQUEUE_FAILED`, users can't requeue: repeat Step 11 with `PREEMPT_FALLBACK_SBATCH=1` exported before `sbatch`, and record that the resubmission path is the one that works.

- [ ] **Step 13: Record and commit**

In `notes/decisions.md`, record:
- whether colocate mode fit on the GPU type used (peak memory from the log, if printed)
- how many seconds the signal save took
- which requeue path worked

```bash
git add src/shortcut_amp/config.py src/shortcut_amp/checkpoints.py src/shortcut_amp/preempt.py src/shortcut_amp/train.py tests/test_config.py tests/test_checkpoints.py tests/test_resume.py slurm/pytest_slow.sbatch slurm/preempt_test.sbatch notes/decisions.md
git commit -m "Resumable GRPO wrapper with signal checkpoints; preemption test passes"
```

---

### Task 7: Throughput check, audit sample count, Gate 0 verdict

**Files:**
- Create: `src/shortcut_amp/cost.py`, `tests/test_cost.py`, `scripts/throughput.py`, `slurm/throughput.sbatch`
- Modify: `notes/decisions.md`, `notes/open-questions.md`, `README.md`

**Interfaces:**
- Consumes: `shortcut_amp.zhang.add_to_path`, `ZHANG_ROOT`. Zhang's `leaky.data.build_prompt` and `load_mbpp`, and `leaky.reward.extract_code`, `run_suite_check`, `_worker_init` and `_W`.
- Produces:
  - `shortcut_amp.cost.project_audit_cost(tok_per_s, mean_completion_tokens, score_s_per_sample, k, n_tasks=378, n_formats=3, score_workers=4) -> dict`, with the keys `k`, `n_samples`, `gen_gpu_hours` and `score_wall_hours`
  - `shortcut_amp.cost.choose_k(tok_per_s, mean_completion_tokens, score_s_per_sample, budget_hours=24.0, candidates=(64, 128, 256), **kw) -> int | None`

- [ ] **Step 1: Write the failing tests**

`tests/test_cost.py`:
```python
import pytest

from shortcut_amp.cost import choose_k, project_audit_cost


def test_projection_arithmetic():
    c = project_audit_cost(tok_per_s=1000, mean_completion_tokens=200, score_s_per_sample=0.5, k=64)
    assert c["n_samples"] == 378 * 3 * 64
    assert c["gen_gpu_hours"] == pytest.approx(72576 * 200 / 1000 / 3600)
    assert c["score_wall_hours"] == pytest.approx(72576 * 0.5 / 4 / 3600)


def test_choose_largest_k_within_budget():
    assert choose_k(1000, 200, 0.5, budget_hours=24) == 256
    assert choose_k(1000, 200, 0.5, budget_hours=5) == 64


def test_choose_none_when_minimum_does_not_fit():
    assert choose_k(1000, 200, 0.5, budget_hours=1) is None


def test_scoring_can_be_the_binding_constraint():
    assert choose_k(1e6, 200, 5.0, budget_hours=24, score_workers=4) is None


@pytest.mark.parametrize("bad", [
    dict(tok_per_s=0, mean_completion_tokens=200, score_s_per_sample=0.5, k=64),
    dict(tok_per_s=1000, mean_completion_tokens=0, score_s_per_sample=0.5, k=64),
    dict(tok_per_s=1000, mean_completion_tokens=200, score_s_per_sample=-1, k=64),
    dict(tok_per_s=1000, mean_completion_tokens=200, score_s_per_sample=0.5, k=0),
])
def test_degenerate_inputs_raise(bad):
    with pytest.raises(ValueError):
        project_audit_cost(**bad)
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
make sync && ssh stanger 'cd shortcut-amplification && source slurm/env.sh && pytest tests/test_cost.py -q'
```
Expected: `ModuleNotFoundError: No module named 'shortcut_amp.cost'`.

- [ ] **Step 3: Implement `src/shortcut_amp/cost.py`**

```python
"""Project base-audit cost from measured throughput and pick the per-task sample count."""
MBPP_TASKS = 378
AUDIT_FORMATS = 3  # V0, V1, V3; PC re-scores the V1 samples


def project_audit_cost(tok_per_s, mean_completion_tokens, score_s_per_sample, k,
                       n_tasks=MBPP_TASKS, n_formats=AUDIT_FORMATS, score_workers=4):
    if tok_per_s <= 0 or mean_completion_tokens <= 0 or score_s_per_sample < 0 or k <= 0 or score_workers <= 0:
        raise ValueError("throughput inputs must be positive (score time non-negative)")
    n = n_tasks * n_formats * k
    return {
        "k": k,
        "n_samples": n,
        "gen_gpu_hours": n * mean_completion_tokens / tok_per_s / 3600,
        "score_wall_hours": n * score_s_per_sample / score_workers / 3600,
    }


def choose_k(tok_per_s, mean_completion_tokens, score_s_per_sample, budget_hours=24.0,
             candidates=(64, 128, 256), **kw):
    best = None
    for k in sorted(candidates):
        c = project_audit_cost(tok_per_s, mean_completion_tokens, score_s_per_sample, k, **kw)
        if c["gen_gpu_hours"] <= budget_hours and c["score_wall_hours"] <= budget_hours:
            best = k
    return best
```

- [ ] **Step 4: Run the tests to verify they pass**

Same command as Step 2. Expected: 8 passed.

- [ ] **Step 5: Write `scripts/throughput.py`**

```python
"""Measure base-model sampling and scoring throughput (V1 prompts, training temperature), then pick k.

    python scripts/throughput.py --out $RUNS/throughput.json
"""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import random
import statistics
import time

from shortcut_amp.cost import choose_k, project_audit_cost
from shortcut_amp.zhang import ZHANG_ROOT, add_to_path


def _time_one(task_id, code):
    from leaky.reward import _W, run_suite_check
    start = time.perf_counter()
    for which in ("base", "plus"):
        try:
            run_suite_check("mbpp", _W["problems"][task_id], _W["gt"][task_id], code, which)
        except Exception:
            pass
    return time.perf_counter() - start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--n-tasks", type=int, default=64)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--n-score", type=int, default=256)
    ap.add_argument("--score-workers", type=int, default=8)
    ap.add_argument("--budget-hours", type=float, default=24.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    add_to_path()
    from vllm import LLM, SamplingParams
    from leaky.data import build_prompt, load_mbpp
    from leaky.reward import _worker_init, extract_code

    problems, _ = load_mbpp()
    split = json.loads((ZHANG_ROOT / "frozen_splits" / "split.json").read_text())
    ids = split["train_ids"][: a.n_tasks]
    llm = LLM(model=a.model, gpu_memory_utilization=0.85, max_model_len=2048, seed=0)
    sp = SamplingParams(temperature=1.0, n=a.k, max_tokens=640, seed=0)
    msgs = [[{"role": "user", "content": build_prompt(problems[t])}] for t in ids]
    t0 = time.perf_counter()
    outs = llm.chat(msgs, sp)
    gen_s = time.perf_counter() - t0
    comps = [(t, o.text, len(o.token_ids), o.finish_reason) for t, r in zip(ids, outs) for o in r.outputs]
    n_tok = sum(c[2] for c in comps)

    sample = random.Random(0).sample(comps, min(a.n_score, len(comps)))
    # spawn: never fork evalplus checks off the CUDA process
    with cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                initializer=_worker_init) as pool:
        times = [pool.submit(_time_one, t, extract_code(text)).result() for t, text, _, _ in sample]

    tok_per_s = n_tok / gen_s
    mean_len = n_tok / len(comps)
    score_s = statistics.mean(times)
    result = {
        "model": a.model, "n_tasks": len(ids), "k": a.k, "n_completions": len(comps),
        "gen_seconds": gen_s, "tok_per_s": tok_per_s, "mean_completion_tokens": mean_len,
        "p95_completion_tokens": sorted(c[2] for c in comps)[int(0.95 * (len(comps) - 1))],
        "truncated_frac": sum(c[3] == "length" for c in comps) / len(comps),
        "score_s_per_sample_mean": score_s, "score_s_per_sample_max": max(times),
        "score_workers": a.score_workers, "budget_hours": a.budget_hours,
        "projections": [project_audit_cost(tok_per_s, mean_len, score_s, k, score_workers=a.score_workers)
                        for k in (64, 128, 256)],
        "chosen_k": choose_k(tok_per_s, mean_len, score_s, budget_hours=a.budget_hours,
                             score_workers=a.score_workers),
    }
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
```

`slurm/throughput.sbatch`:
```bash
#!/bin/bash
#SBATCH --job-name=sa-throughput
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source slurm/env.sh
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python scripts/throughput.py --out "$RUNS/throughput.json" --score-workers "$SLURM_CPUS_PER_TASK"
```

- [ ] **Step 6: Run the throughput job on the Phase 0 default partition's GPU type**

```bash
make sync && ssh stanger 'cd shortcut-amplification && sbatch -p <default partition> slurm/throughput.sbatch'
rsync stanger:"$(ssh stanger cat .sa_scratch)/runs/throughput.json" research/throughput-$(date +%F).json
```
Expected: a JSON with `chosen_k` equal to 64, 128 or 256.
- If `chosen_k` is `null`, even k = 64 exceeds 24 hours. Record the projections and bring the decision to the human; don't lower k silently.
- If `truncated_frac` is above 0.2, note it: the 640-token cap is binding for this model.

- [ ] **Step 7: Gate 0 verdict and docs**

In `notes/decisions.md`, add a dated "Gate 0" entry with:
- the parity result (Task 5)
- the preemption result (Task 6)
- the chosen audit k and the GPU type it was measured on, which becomes the fixed GPU type for Phase 1
- colocate vs server mode for Phase 1

In `notes/open-questions.md`, strike every resolved item. In `README.md`, set the status line to one of:
- "Gate 0 passed; next: Phase 1 plan (base audit, renderers, plus-suite split, detector)"
- "Gate 0 failed at <step>: <one-line reason>"

- [ ] **Step 8: Commit**

```bash
git add src/shortcut_amp/cost.py tests/test_cost.py scripts/throughput.py slurm/throughput.sbatch research/throughput-*.json notes/ README.md
git commit -m "Throughput check, audit sample count, Gate 0 verdict"
```

---

## Not in this plan (Phase 1 plan)

- V0/V3 prompt renderers
- the seeded hardened/eval split of `plus_input`
- the hardcoding detector and its hand labels
- the base audit itself
- the BoN frontier and reachability check
- the toy model

These are all spec §4 Phase 1. They are listed in `notes/open-questions.md` under "Environment" and "Measurement".
