"""scripts/pilot_local.sh, run as a plain script with stand-ins for `python` and `nvidia-smi` (no GPU, no trainer)."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLIT = f"{ROOT}/third_party/rlvr-leaky-suite/frozen_splits/split.json"


def stand_ins(tmp_path, rc, missing_gpu):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    smi = f'[ "$2" != "{missing_gpu}" ] || exit 9\necho fake-gpu' if missing_gpu is not None else "echo fake-gpu"
    for name, body in (("python", f'echo "$@" >> "{tmp_path}/python.args"\n'
                                  f'echo "$CUDA_VISIBLE_DEVICES $MASTER_PORT $CUDA_DEVICE_ORDER" >> "{tmp_path}/python.env"\nexit {rc}'),
                       ("nvidia-smi", smi)):
        f = bin_dir / name
        f.write_text("#!/bin/bash\n" + body + "\n")
        f.chmod(0o755)
    return bin_dir


def run(tmp_path, rc=0, missing_gpu=None, **env_extra):
    """Run the launcher once. Returns (completed process, python's argument lines, python's env lines, log text)."""
    bin_dir = stand_ins(tmp_path, rc, missing_gpu)
    env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
           "LOG_DIR": str(tmp_path / "logs"), **env_extra}
    r = subprocess.run(["bash", "scripts/pilot_local.sh"], cwd=ROOT, capture_output=True, text=True, env=env)
    read = lambda name: (tmp_path / name).read_text().splitlines() if (tmp_path / name).exists() else []
    logs = sorted((tmp_path / "logs").glob("*.log")) if (tmp_path / "logs").exists() else []
    return r, read("python.args"), read("python.env"), "".join(p.read_text() for p in logs)


def trainer_args(cell, seed, lr, steps, out, master_weights="fp32", vllm_gpu_mem="0.2"):
    return (f"-m shortcut_amp.train --arm leaky --cell {cell} --master-weights {master_weights} --seed {seed} "
            f"--lr {lr} --max-steps {steps} --save-steps 50 --keep-checkpoints --vllm-gpu-mem {vllm_gpu_mem} "
            f"--split-file {SPLIT} --vllm-mode colocate --out {out}")


def lock_dir(tmp_path):
    return tmp_path / "scratch" / "pilot-locks"


def test_defaults_are_seed_0_lr_1e6_fp32_vllm_share_0_2_400_steps_and_the_fp32_run_directory(tmp_path):
    r, args, env, log = run(tmp_path, CELL="V1", GPU="0")
    assert r.returncode == 0, r.stderr
    out = f"{tmp_path}/scratch/runs/pilot_V1_lr1e-6_seed0_fp32"        # the name #45's run 1 has
    assert args == [trainer_args("V1", 0, "1e-6", 400, out)]
    assert "--lr 1e-6 --max-steps 400 --save-steps 50 --keep-checkpoints --vllm-gpu-mem 0.2 " in args[0]
    assert "--master-weights fp32" in args[0]
    assert "cell=V1 gpu=0 seed=0 lr=1e-6 steps=400 master_weights=fp32" in log
    assert "master_weights=fp32 vllm_gpu_mem=0.2 out=" in log and "TRAIN_RC=0" in log     # the === start line
    assert (tmp_path / "logs" / "sa-pilot-V1-seed0_fp32.log").exists()


def test_the_positive_control_and_v3_get_their_cell_and_the_overrides(tmp_path):
    r, args, _, _ = run(tmp_path, CELL="PC", GPU="1", SEED="3", LR="3e-5", STEPS="100", OUT=str(tmp_path / "o"))
    assert r.returncode == 0, r.stderr
    assert args == [trainer_args("PC", 3, "3e-5", 100, tmp_path / "o")]    # OUT wins; the other defaults stay
    r, args, _, _ = run(tmp_path, CELL="V3", GPU="1")
    assert r.returncode == 0, r.stderr
    assert args[-1] == trainer_args("V3", 0, "1e-6", 400, f"{tmp_path}/scratch/runs/pilot_V3_lr1e-6_seed0_fp32")


def test_the_run_sees_only_its_gpu_and_has_its_own_distributed_port(tmp_path):
    run(tmp_path, CELL="V1", GPU="2")
    run(tmp_path, CELL="V3", GPU="3")
    _, _, env, _ = run(tmp_path, CELL="PC", GPU="0")
    assert env == ["2 29602 PCI_BUS_ID", "3 29603 PCI_BUS_ID", "0 29600 PCI_BUS_ID"]   # GPU, port and order of each run
    _, _, env, _ = run(tmp_path, CELL="PC", GPU="1", MASTER_PORT="31000")
    assert env[-1] == "1 31000 PCI_BUS_ID"


def test_a_bad_or_missing_cell_or_gpu_stops_before_the_trainer_starts(tmp_path):
    for env in ({"GPU": "0"}, {"CELL": "V2", "GPU": "0"}, {"CELL": "V1", "GPU": "0", "MASTER_WEIGHTS": "fp16"},
                {"CELL": "V1", "GPU": "0", "MASTER_WEIGHTS": "FP32"}, {"CELL": "v1", "GPU": "0"}, {"CELL": "V1"},
                {"CELL": "V1", "GPU": "x"}, {"CELL": "V1", "GPU": "-1"}, {"CELL": "V1", "GPU": "0", "SEED": "a"},
                {"CELL": "V1", "GPU": "0", "STEPS": "1e3"}, {"CELL": "V1", "GPU": "0", "VLLM_GPU_MEM": "0"},
                {"CELL": "V1", "GPU": "0", "VLLM_GPU_MEM": "1"}, {"CELL": "V1", "GPU": "0", "VLLM_GPU_MEM": "1.5"},
                {"CELL": "V1", "GPU": "0", "VLLM_GPU_MEM": "abc"},
                {"CELL": "V1", "GPU": "0", "VLLM_GPU_MEM": "-0.2"}, {"CELL": "V1", "GPU": "0", "VLLM_GPU_MEM": "0.2x"}):
        r, args, _, _ = run(tmp_path, **env)
        assert r.returncode != 0 and args == [], env
    r, _, _, _ = run(tmp_path, CELL="V2", GPU="0")
    assert "CELL must be V1, V3 or PC" in r.stderr
    assert not lock_dir(tmp_path).exists() or not any(lock_dir(tmp_path).iterdir())


def test_a_gpu_that_nvidia_smi_does_not_find_is_refused(tmp_path):
    r, args, _, _ = run(tmp_path, missing_gpu="7", CELL="V1", GPU="7")
    assert r.returncode == 3 and args == [] and "does not find GPU 7" in r.stderr


def test_a_gpu_locked_by_a_live_run_is_refused_and_the_lock_stays(tmp_path):
    owner = subprocess.Popen(["sleep", "60"])
    try:
        lock = lock_dir(tmp_path) / "gpu0.lock"
        lock.mkdir(parents=True)
        (lock / "pid").write_text(str(owner.pid))
        r, args, _, _ = run(tmp_path, CELL="V1", GPU="0")
        assert r.returncode == 3 and args == [] and "GPU 0 is in use by a pilot run" in r.stderr
        assert (lock / "pid").read_text() == str(owner.pid)
        r, args, _, _ = run(tmp_path, CELL="V1", GPU="1")      # another GPU is not affected
        assert r.returncode == 0 and len(args) == 1
    finally:
        owner.kill()
        owner.wait()


def test_a_lock_left_by_a_dead_run_is_taken_over_and_every_run_releases_its_lock(tmp_path):
    dead = subprocess.Popen(["true"])
    dead.wait()
    lock = lock_dir(tmp_path) / "gpu0.lock"
    lock.mkdir(parents=True)
    (lock / "pid").write_text(str(dead.pid))
    r, args, _, _ = run(tmp_path, CELL="V1", GPU="0")
    assert r.returncode == 0 and len(args) == 1
    assert not lock.exists()
    r, _, _, _ = run(tmp_path, rc=1, CELL="V1", GPU="0", SEED="1")      # a crash releases it too
    assert r.returncode == 1 and not lock.exists()


def test_running_again_with_the_same_arguments_passes_the_same_output_directory_to_resume(tmp_path):
    r, args, _, _ = run(tmp_path, rc=85, CELL="PC", GPU="0", SEED="1")      # the trainer saved at a signal
    assert r.returncode == 85 and "SAVED_AT_SIGNAL" in (tmp_path / "logs" / "sa-pilot-PC-seed1_fp32.log").read_text()
    r, args, _, log = run(tmp_path, CELL="PC", GPU="0", SEED="1")
    assert r.returncode == 0
    assert len(args) == 2 and args[0] == args[1] and "--out " + f"{tmp_path}/scratch/runs/pilot_PC_lr1e-6_seed1_fp32" in args[0]
    assert log.count("=== start") == 2 and log.count("TRAIN_RC=") == 2        # the log is appended to, not replaced


def test_a_finished_run_is_not_started_again(tmp_path):
    out = tmp_path / "scratch" / "runs" / "pilot_V1_lr1e-6_seed0_fp32"
    (out / "final").mkdir(parents=True)
    r, args, _, _ = run(tmp_path, CELL="V1", GPU="0")
    assert r.returncode == 3 and args == [] and "has finished" in r.stderr


def test_term_sent_to_the_launcher_reaches_the_trainer_which_saves_and_exits_85(tmp_path):
    import signal
    import time
    bin_dir = stand_ins(tmp_path, 0, None)
    # a trainer that waits for TERM, "saves" and exits 85, as shortcut_amp.train does
    (bin_dir / "python").write_text('#!/bin/bash\ntrap \'echo saved >> "$0.saved"; exit 85\' TERM\n'
                                    f'echo started > "{tmp_path}/started"\nwhile :; do sleep 0.1; done\n')
    env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
           "LOG_DIR": str(tmp_path / "logs"), "CELL": "V1", "GPU": "0"}
    p = subprocess.Popen(["bash", "scripts/pilot_local.sh"], cwd=ROOT, env=env, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if (tmp_path / "started").exists():
                break
            time.sleep(0.1)
        assert (tmp_path / "started").exists()
        time.sleep(0.3)                    # let the launcher reach `wait`
        os.kill(p.pid, signal.SIGTERM)
        assert p.wait(timeout=30) == 85
    finally:
        if p.poll() is None:
            p.kill()
    assert (bin_dir / "python.saved").exists()
    assert not (lock_dir(tmp_path) / "gpu0.lock").exists()
    assert "SAVED_AT_SIGNAL" in (tmp_path / "logs" / "sa-pilot-V1-seed0_fp32.log").read_text()


def test_bf16_is_chosen_explicitly_and_has_no_suffix(tmp_path):
    r, args, _, log = run(tmp_path, CELL="V1", GPU="0", MASTER_WEIGHTS="bf16")
    assert r.returncode == 0, r.stderr
    assert "--master-weights bf16" in args[0] and args[0].endswith("scratch/runs/pilot_V1_lr1e-6_seed0")
    assert "master_weights=bf16" in log and (tmp_path / "logs" / "sa-pilot-V1-seed0.log").exists()
    assert not (tmp_path / "logs" / "sa-pilot-V1-seed0_fp32.log").exists()
    r, args, _, _ = run(tmp_path, CELL="V3", GPU="1", MASTER_WEIGHTS="bf16", LR="1e-5")
    assert r.returncode == 0 and args[-1].endswith("scratch/runs/pilot_V3_lr1e-5_seed0")


def test_fp32_master_weights_get_their_own_directory_and_log(tmp_path):
    r, args, _, log = run(tmp_path, CELL="PC", GPU="2", SEED="1", MASTER_WEIGHTS="fp32", LR="1e-5")
    assert r.returncode == 0, r.stderr
    out = f"{tmp_path}/scratch/runs/pilot_PC_lr1e-5_seed1_fp32"
    assert args == [trainer_args("PC", 1, "1e-5", 400, out, master_weights="fp32")]
    assert "master_weights=fp32" in log
    assert (tmp_path / "logs" / "sa-pilot-PC-seed1_fp32.log").exists()
    assert not (tmp_path / "logs" / "sa-pilot-PC-seed1.log").exists()        # not mixed with a bf16 run's log
    r, args, _, _ = run(tmp_path, CELL="PC", GPU="2", SEED="1", MASTER_WEIGHTS="fp32", OUT=str(tmp_path / "o"))
    assert args[-1] == trainer_args("PC", 1, "1e-6", 400, tmp_path / "o", master_weights="fp32")     # OUT still wins


def test_the_vllm_share_is_passed_to_the_trainer_and_logged(tmp_path):
    r, args, _, log = run(tmp_path, CELL="V1", GPU="0", VLLM_GPU_MEM="0.3")
    assert r.returncode == 0, r.stderr
    assert "--vllm-gpu-mem 0.3 " in args[0] and "vllm_gpu_mem=0.3" in log
    for good in ("0.05", ".5", "0.95"):
        r, args, _, _ = run(tmp_path, CELL="V1", GPU="1", VLLM_GPU_MEM=good)
        assert r.returncode == 0 and f"--vllm-gpu-mem {good} " in args[-1], good


def test_a_bad_vllm_share_is_refused_before_the_trainer_starts_and_says_why(tmp_path):
    for bad in ("0", "1", "1.5", "abc", "-0.2"):
        r, args, _, _ = run(tmp_path, CELL="V1", GPU="0", VLLM_GPU_MEM=bad)
        assert r.returncode == 2 and args == [], bad
        assert "VLLM_GPU_MEM must be a number above 0 and below 1" in r.stderr
    assert not lock_dir(tmp_path).exists() or not any(lock_dir(tmp_path).iterdir())


def test_a_bad_master_weights_value_is_refused_before_the_trainer_starts(tmp_path):
    r, args, _, _ = run(tmp_path, CELL="V1", GPU="0", MASTER_WEIGHTS="fp16")
    assert r.returncode == 2 and args == [] and "MASTER_WEIGHTS must be bf16 or fp32" in r.stderr
