import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, *args, gres=None):
    """Run slurm/eval_submit.sh with a fake sbatch that records its arguments and the variables it was given."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "sbatch.log"
    fake = bin_dir / "sbatch"
    fake.write_text('#!/bin/bash\n'
                    f'n=$(( $(wc -l < "{log}" 2>/dev/null || echo 0) + 1 ))\n'
                    f'echo "ARGS=$* | AUDIT_DIR=$AUDIT_DIR | AUDIT_ARGS=${{AUDIT_ARGS:-}}" >> "{log}"\n'
                    'echo $((1000 + n))\n')
    fake.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch")}
    if gres:
        env["GPU_GRES"] = gres
    r = subprocess.run(["bash", "slurm/eval_submit.sh", *args], cwd=ROOT, capture_output=True, text=True, env=env)
    return r, (log.read_text().splitlines() if log.exists() else [])


def test_submits_sampling_then_a_scoring_array_that_waits_for_it(tmp_path):
    r, calls = run(tmp_path, "eval_x", "V1", "--checkpoint", "/ckpt/dir", "--token-ids")
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "eval_x V1 gen=1001 score=1002"
    gen, score = calls
    out = f"{tmp_path}/scratch/runs/eval_x"
    assert f"AUDIT_DIR={out}" in gen and "AUDIT_ARGS=--formats V1 --checkpoint /ckpt/dir --token-ids" in gen
    assert "--gres=gpu:h200_3g.71gb:1" in gen and "slurm/audit_generate.sbatch" in gen
    assert "--dependency=afterok:1001" in score and "--kill-on-invalid-dep=yes" in score
    assert "--array=16-31%6" in score                 # V1 is the second format: shards 16 to 31
    assert "saxa" in score and "landonia11" in score  # scoring stays off both GPU nodes
    assert f"AUDIT_DIR={out}" in score and "slurm/audit_score.sbatch" in score


def test_array_range_follows_the_format_and_the_gpu_can_be_chosen(tmp_path):
    r, calls = run(tmp_path, "eval_y", "V3", gres="gpu:nvidia_rtx_a6000:1")
    assert r.returncode == 0, r.stderr
    assert "--gres=gpu:nvidia_rtx_a6000:1" in calls[0] and "AUDIT_ARGS=--formats V3" in calls[0]
    assert "--array=32-47%6" in calls[1]


def test_refuses_an_existing_output_directory_and_an_unknown_format(tmp_path):
    (tmp_path / "scratch" / "runs" / "eval_z").mkdir(parents=True)
    r, calls = run(tmp_path, "eval_z", "V1")
    assert r.returncode != 0 and "already exists" in r.stderr and calls == []
    r, calls = run(tmp_path, "eval_new", "V2")
    assert r.returncode != 0 and "unknown format" in r.stderr and calls == []
