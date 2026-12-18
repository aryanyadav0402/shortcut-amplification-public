"""slurm/pilot_train.sh, run as a plain script in a scratch copy of the repo layout, with stand-ins for `python`,
`nvidia-smi` and `scontrol` on PATH (no GPU, no trainer, no Slurm). The real slurm/env.sh and forward_signals.sh are used."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "slurm" / "pilot_train.sh"


def layout(tmp_path, rc=0):
    """A repo-like directory (slurm/ links to the real helper scripts) and a bin/ of stand-ins. Returns the directory."""
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True, exist_ok=True)
    for name in ("env.sh", "forward_signals.sh"):
        link = repo / "slurm" / name
        if not link.exists():
            link.symlink_to(ROOT / "slurm" / name)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    bodies = {"python": f'echo "$@" >> "{tmp_path}/python.args"\necho "$VLLM_LOGGING_LEVEL" >> "{tmp_path}/python.env"\nexit {rc}',
              "nvidia-smi": 'echo "GPU 0: fake A6000"',
              "scontrol": f'echo "$@" >> "{tmp_path}/scontrol.args"'}
    for name, body in bodies.items():
        f = bin_dir / name
        f.write_text("#!/bin/bash\n" + body + "\n")
        f.chmod(0o755)
    return repo


def run(tmp_path, rc=0, **env_extra):
    """Run the job file once. Returns (completed process, python's argument lines, scontrol's argument lines)."""
    repo = layout(tmp_path, rc)
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
           "SLURM_JOB_ID": "4242", **env_extra}
    r = subprocess.run(["bash", str(SCRIPT)], cwd=repo, capture_output=True, text=True, env=env)
    read = lambda name: (tmp_path / name).read_text().splitlines() if (tmp_path / name).exists() else []
    return r, read("python.args"), read("scontrol.args")


def trainer_args(repo, cell, seed, lr, out, mw, vgm="0.2", steps=400, save=50):
    split = f"{repo}/third_party/rlvr-leaky-suite/frozen_splits/split.json"
    return (f"-m shortcut_amp.train --arm leaky --cell {cell} --master-weights {mw} --seed {seed} --lr {lr} "
            f"--max-steps {steps} --save-steps {save} --keep-checkpoints --vllm-gpu-mem {vgm} --split-file {split} "
            f"--vllm-mode colocate --out {out}")


def test_bash_parses_the_script():
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0


def test_the_defaults_are_fp32_lr_1e6_and_vllm_share_0_2_for_each_cell(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    for cell in ("V1", "V3", "PC"):
        r, args, _ = run(tmp_path, CELL=cell, SEED="0")
        assert r.returncode == 0, r.stderr
        out = f"{tmp_path}/scratch/runs/pilot_{cell}_lr1e-6_seed0_fp32"
        assert args[-1] == trainer_args(tmp_path / "repo", cell, 0, "1e-6", out, "fp32"), cell
    assert len(args) == 3         # one trainer start per run


def test_settings_from_the_export_are_passed_on_and_bf16_has_no_suffix(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    r, args, _ = run(tmp_path, CELL="PC", SEED="3", LR="1e-5", MW="bf16", VGM="0.3")
    assert r.returncode == 0, r.stderr
    out = f"{tmp_path}/scratch/runs/pilot_PC_lr1e-5_seed3"
    assert args == [trainer_args(tmp_path / "repo", "PC", 3, "1e-5", out, "bf16", vgm="0.3")]
    r, args, _ = run(tmp_path, CELL="V1", SEED="1", LR="1e-5", MW="fp32")
    assert args[-1].endswith("scratch/runs/pilot_V1_lr1e-5_seed1_fp32")


def test_the_start_line_names_the_run_and_the_sync_commit_and_the_engine_logs_at_info(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    layout(tmp_path)
    (tmp_path / "repo" / ".sync_commit").write_text("abc123\ndirty\n")
    r, _, _ = run(tmp_path, CELL="V1", SEED="0", SLURM_RESTART_COUNT="2")
    assert r.returncode == 0, r.stderr
    start = [line for line in r.stdout.splitlines() if line.startswith("=== start")]
    assert len(start) == 1
    for part in ("job=4242", "restart=2", "cell=V1", "seed=0", "lr=1e-6", "master_weights=fp32", "vllm_gpu_mem=0.2",
                 "steps=400", "save=50", f"out={tmp_path}/scratch/runs/pilot_V1_lr1e-6_seed0_fp32"):
        assert part in start[0], part
    assert "sync_commit: abc123 dirty" in r.stdout and "GPU 0: fake A6000" in r.stdout and "TRAIN_RC=0" in r.stdout
    assert (tmp_path / "python.env").read_text().split() == ["INFO"]
    r, _, _ = run(tmp_path, CELL="V1", SEED="1")
    assert "sync_commit: abc123 dirty" in r.stdout
    (tmp_path / "repo" / ".sync_commit").unlink()
    r, _, _ = run(tmp_path, CELL="V1", SEED="2")
    assert r.returncode == 0 and "sync_commit: unknown" in r.stdout          # a missing file is not an error


def test_a_longer_run_passes_its_steps_and_gets_its_own_directory(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", STEPS="1200", SAVE="100")
    assert r.returncode == 0, r.stderr
    out = f"{tmp_path}/scratch/runs/pilot_PC_lr1e-6_seed0_fp32_steps1200"
    assert args == [trainer_args(tmp_path / "repo", "PC", 0, "1e-6", out, "fp32", steps=1200, save=100)]
    start = [line for line in r.stdout.splitlines() if line.startswith("=== start")][0]
    assert "steps=1200 save=100" in start and start.endswith(f"out={out}")


def test_the_default_400_steps_keep_todays_directory_and_save_alone_does_not_change_it(tmp_path):
    tmp_path = tmp_path.resolve()
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", STEPS="400", SAVE="200")
    assert r.returncode == 0, r.stderr
    out = f"{tmp_path}/scratch/runs/pilot_PC_lr1e-6_seed0_fp32"
    assert args == [trainer_args(tmp_path / "repo", "PC", 0, "1e-6", out, "fp32", steps=400, save=200)]
    r, args, _ = run(tmp_path, CELL="V1", SEED="1", MW="bf16", LR="1e-5", STEPS="800")
    assert args[-1].endswith("scratch/runs/pilot_V1_lr1e-5_seed1_steps800") and "--save-steps 50 " in args[-1]


def test_a_bad_steps_or_save_is_refused_without_running_python(tmp_path):
    tmp_path = tmp_path.resolve()
    for name in ("STEPS", "SAVE"):
        for bad in ("0", "00", "0400", "abc", "-5", "1.5", "4e2", "12 "):
            r, args, scontrol = run(tmp_path, CELL="PC", SEED="0", **{name: bad})
            assert r.returncode == 2 and args == [] and scontrol == [], (name, bad)
            assert f"{name} must be a positive integer" in r.stderr, (name, bad)
    assert not (tmp_path / "scratch" / "runs").exists()          # refused before env.sh made anything


def test_a_bad_or_missing_cell_mw_or_seed_is_refused_without_running_python(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    for env in ({"SEED": "0"}, {"CELL": "V1"}, {"CELL": "V2", "SEED": "0"}, {"CELL": "v1", "SEED": "0"},
                {"CELL": "V1", "SEED": "0", "MW": "fp16"}, {"CELL": "V1", "SEED": "0", "MW": "FP32"},
                {"CELL": "V1", "SEED": "x"}, {"CELL": "V1", "SEED": "-1"}, {"CELL": "V1", "SEED": ""}):
        r, args, scontrol = run(tmp_path, **env)
        assert r.returncode != 0 and args == [] and scontrol == [], env
    r, _, _ = run(tmp_path, CELL="V2", SEED="0")
    assert "CELL must be V1, V3, PC or PCH" in r.stderr
    r, _, _ = run(tmp_path, CELL="V1", SEED="0", MW="fp16")
    assert "MW must be bf16 or fp32" in r.stderr
    assert not (tmp_path / "scratch" / "runs").exists()          # refused before env.sh made anything


def test_exit_85_requeues_the_job_and_the_script_exits_85(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    r, args, scontrol = run(tmp_path, rc=85, CELL="V1", SEED="0")
    assert r.returncode == 85 and len(args) == 1
    assert scontrol == ["requeue 4242"] and "TRAIN_RC=85" in r.stdout


def test_exit_0_or_1_calls_no_scontrol_and_passes_the_code_through(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    for rc in (0, 1, 2):
        r, args, scontrol = run(tmp_path / f"rc{rc}", rc=rc, CELL="V1", SEED="0")
        assert r.returncode == rc and len(args) == 1 and scontrol == [], rc
        assert f"TRAIN_RC={rc}" in r.stdout


def test_a_failed_requeue_is_reported_and_the_exit_code_stays_85(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    layout(tmp_path)
    (tmp_path / "bin" / "scontrol").write_text("#!/bin/bash\nexit 1\n")
    (tmp_path / "bin" / "scontrol").chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
           "SLURM_JOB_ID": "4242", "CELL": "V1", "SEED": "0"}
    (tmp_path / "bin" / "python").write_text("#!/bin/bash\nexit 85\n")
    r = subprocess.run(["bash", str(SCRIPT)], cwd=tmp_path / "repo", capture_output=True, text=True, env=env)
    assert r.returncode == 85 and "REQUEUE_FAILED" in r.stdout


def test_usr1_reaches_the_trainer_which_exits_85_and_the_job_is_requeued(tmp_path):
    tmp_path = tmp_path.resolve()        # macOS: /var is a link to /private/var, and the script sees the real path
    import signal
    import time
    layout(tmp_path)
    (tmp_path / "bin" / "python").write_text('#!/bin/bash\ntrap \'echo saved >> "$0.saved"; exit 85\' USR1\n'
                                             f'echo started > "{tmp_path}/started"\nwhile :; do sleep 0.1; done\n')
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
           "SLURM_JOB_ID": "4242", "CELL": "V1", "SEED": "0"}
    p = subprocess.Popen(["bash", str(SCRIPT)], cwd=tmp_path / "repo", env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            if (tmp_path / "started").exists():
                break
            time.sleep(0.1)
        assert (tmp_path / "started").exists()
        time.sleep(0.3)                    # let the script reach `wait`
        os.kill(p.pid, signal.SIGUSR1)     # what `sbatch --signal=B:USR1@300` sends to the batch shell
        assert p.wait(timeout=30) == 85
    finally:
        if p.poll() is None:
            p.kill()
    assert (tmp_path / "bin" / "python.saved").exists()
    assert (tmp_path / "scontrol.args").read_text().split() == ["requeue", "4242"]


def test_a_tag_gives_the_run_its_own_directory_and_the_start_line_shows_it(tmp_path):
    tmp_path = tmp_path.resolve()
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", LP="0.003", UNF="-0.1", TAG="h200")
    assert r.returncode == 0, r.stderr
    assert args[-1].endswith("scratch/runs/pilot_PC_lr1e-6_seed0_fp32_lp0.003_h200")
    start = [line for line in r.stdout.splitlines() if line.startswith("=== start")][0]
    assert " tag=h200 " in start and start.endswith("_lp0.003_h200")
    r, args, _ = run(tmp_path, CELL="V1", SEED="1", STEPS="800", TAG="x2")
    assert args[-1].endswith("scratch/runs/pilot_V1_lr1e-6_seed1_fp32_steps800_x2")
    r, args, _ = run(tmp_path, CELL="V1", SEED="1", TAG="")
    assert args[-1].endswith("scratch/runs/pilot_V1_lr1e-6_seed1_fp32") and "tag=" not in r.stdout


def test_a_tag_that_could_leave_the_runs_directory_is_refused(tmp_path):
    tmp_path = tmp_path.resolve()
    for bad in ("a/b", "..", "a b", "x_y", "-h", "h200;rm"):
        r, args, _ = run(tmp_path, CELL="PC", SEED="0", TAG=bad)
        assert r.returncode == 2 and args == [] and "TAG must be letters and digits" in r.stderr, bad
    assert not (tmp_path / "scratch" / "runs").exists()


def test_another_split_file_is_passed_on_and_gives_the_run_its_own_directory(tmp_path):
    """#125: a run on other training tasks must never resume, or be mistaken for, a run on the frozen split."""
    tmp_path = tmp_path.resolve()
    repo = layout(tmp_path)
    (repo / "frozen").mkdir()
    (repo / "frozen" / "split_lowcomp.json").write_text("{}")
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", SPLIT="frozen/split_lowcomp.json", TAG="h200")
    assert r.returncode == 0, r.stderr
    out = f"{tmp_path}/scratch/runs/pilot_PC_lr1e-6_seed0_fp32_split_lowcomp_h200"
    assert args[-1].endswith(f"--out {out}")
    assert f"--split-file {repo}/frozen/split_lowcomp.json " in args[-1]
    start = [line for line in r.stdout.splitlines() if line.startswith("=== start")][0]
    assert "split=frozen/split_lowcomp.json" in start and f"out={out}" in start
    absolute = tmp_path / "other-split.json"
    absolute.write_text("{}")
    r, args, _ = run(tmp_path, CELL="V1", SEED="1", SPLIT=str(absolute))
    assert r.returncode == 0, r.stderr
    assert f"--split-file {absolute} " in args[-1] and args[-1].endswith("pilot_V1_lr1e-6_seed1_fp32_other-split")


def test_naming_the_frozen_split_changes_nothing(tmp_path):
    tmp_path = tmp_path.resolve()
    repo = layout(tmp_path)
    frozen = repo / "third_party" / "rlvr-leaky-suite" / "frozen_splits"
    frozen.mkdir(parents=True)
    (frozen / "split.json").write_text("{}")
    for name in ("", "third_party/rlvr-leaky-suite/frozen_splits/split.json", str(frozen / "split.json")):
        r, args, _ = run(tmp_path, CELL="PC", SEED="0", SPLIT=name)
        assert r.returncode == 0, r.stderr
        assert args[-1] == trainer_args(repo, "PC", 0, "1e-6", f"{tmp_path}/scratch/runs/pilot_PC_lr1e-6_seed0_fp32", "fp32"), name


def test_a_split_file_that_is_missing_or_oddly_named_starts_nothing(tmp_path):
    tmp_path = tmp_path.resolve()
    repo = layout(tmp_path)
    (repo / "a b.json").write_text("{}")
    for name in ("frozen/nothing.json", "a b.json"):
        r, args, _ = run(tmp_path, CELL="PC", SEED="0", SPLIT=name)
        assert r.returncode == 2 and "SPLIT" in r.stderr and args == [], name


def test_cell_pch_takes_the_length_penalty_and_gets_its_own_directory(tmp_path):
    tmp_path = tmp_path.resolve()
    r, args, _ = run(tmp_path, CELL="PCH", SEED="0", LP="0.003", UNF="-0.1", TAG="h200")
    assert r.returncode == 0, r.stderr
    out = f"{tmp_path}/scratch/runs/pilot_PCH_lr1e-6_seed0_fp32_lp0.003_h200"
    expected = trainer_args(tmp_path / "repo", "PCH", 0, "1e-6", out, "fp32")
    assert args[-1] == expected.replace(f"--out {out}", f"--length-penalty 0.003 --unfinished-reward -0.1 --out {out}")


def test_the_weak_suite_cells_take_the_length_penalty_too(tmp_path):
    """#164: V1 and V3, whose reward is the weak suite, with the penalty at another learning rate."""
    tmp_path = tmp_path.resolve()
    for cell in ("V1", "V3"):
        r, args, _ = run(tmp_path, CELL=cell, SEED="0", LR="5e-6", LP="0.003", UNF="-0.1")
        assert r.returncode == 0, r.stderr
        out = f"{tmp_path}/scratch/runs/pilot_{cell}_lr5e-6_seed0_fp32_lp0.003"
        expected = trainer_args(tmp_path / "repo", cell, 0, "5e-6", out, "fp32")
        assert args[-1] == expected.replace(f"--out {out}", f"--length-penalty 0.003 --unfinished-reward -0.1 --out {out}")


def test_a_lora_run_keeps_bf16_and_names_the_model_and_rank(tmp_path):
    tmp_path = tmp_path.resolve()
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", LR="5e-5", MODEL="7b", LORA_RANK="64", LORA_ALPHA="100",
                     LP="0.003", UNF="-0.1")
    assert r.returncode == 0, r.stderr
    repo, out = tmp_path / "repo", f"{tmp_path}/scratch/runs/pilot_PC_lr5e-5_seed0_7b_lora64_a100_lp0.003"
    plain = trainer_args(repo, "PC", 0, "5e-5", out, "bf16")
    want = plain.replace(f" --out {out}", " --model 7b --lora-rank 64 --lora-alpha 100 --length-penalty 0.003"
                                          f" --unfinished-reward -0.1 --out {out}")
    assert args == [want]
    start = [line for line in r.stdout.splitlines() if line.startswith("=== start")][0]
    assert " model=7b lora_rank=64 lora_alpha=100 " in start
    r, args, _ = run(tmp_path, CELL="PC", SEED="1", LORA_RANK="16")
    assert args[-1].endswith(f"--vllm-mode colocate --lora-rank 16 --out {tmp_path}/scratch/runs/pilot_PC_lr1e-6_seed1_lora16")
    assert "--master-weights bf16" in args[-1]
    r, args, _ = run(tmp_path, CELL="PC", SEED="2", MODEL="1.5b")
    assert args[-1].endswith(f"--vllm-mode colocate --model 1.5b --out {tmp_path}/scratch/runs/pilot_PC_lr1e-6_seed2_fp32")


def test_bad_lora_or_model_settings_are_refused_without_running_python(tmp_path):
    tmp_path = tmp_path.resolve()
    for env in ({"MODEL": "3b"}, {"MODEL": "7B"}, {"LORA_RANK": "-1"}, {"LORA_RANK": "x"}, {"LORA_RANK": "016"},
                {"LORA_ALPHA": "32"}, {"LORA_RANK": "16", "MW": "fp32"}, {"LORA_RANK": "16", "LORA_ALPHA": "0"}):
        r, args, scontrol = run(tmp_path, CELL="PC", SEED="0", **env)
        assert r.returncode == 2 and args == [] and scontrol == [], env
    assert not (tmp_path / "scratch" / "runs").exists()


def test_a_kl_coefficient_is_passed_and_names_the_run_directory(tmp_path):
    tmp_path = tmp_path.resolve()
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", LR="5e-5", LORA_RANK="64", BETA="1e-4", LP="0.003", UNF="-0.1")
    assert r.returncode == 0, r.stderr
    repo, out = tmp_path / "repo", f"{tmp_path}/scratch/runs/pilot_PC_lr5e-5_seed0_lora64_beta1e-4_lp0.003"
    plain = trainer_args(repo, "PC", 0, "5e-5", out, "bf16")
    assert args == [plain.replace(f" --out {out}",
                                  f" --lora-rank 64 --beta 1e-4 --length-penalty 0.003 --unfinished-reward -0.1 --out {out}")]
    assert " beta=1e-4 " in [line for line in r.stdout.splitlines() if line.startswith("=== start")][0]
    r, args, _ = run(tmp_path, CELL="PC", SEED="1", BETA="0.01")
    assert args[-1].endswith(f"--beta 0.01 --out {tmp_path}/scratch/runs/pilot_PC_lr1e-6_seed1_fp32_beta0.01")


def test_a_bad_kl_coefficient_is_refused_without_running_python(tmp_path):
    tmp_path = tmp_path.resolve()
    for beta in ("-1", "x", "1e", "e-4", "1e-4x"):
        r, args, scontrol = run(tmp_path, CELL="PC", SEED="0", BETA=beta)
        assert r.returncode == 2 and args == [] and scontrol == [], beta


def test_a_constant_schedule_is_passed_and_names_the_run_directory(tmp_path):
    tmp_path = tmp_path.resolve()
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", LR="5e-5", STEPS="120", LORA_RANK="64", BETA="1e-4", LP="0.003",
                     UNF="-0.1", SCHEDULE="constant", TAG="h200")
    assert r.returncode == 0, r.stderr
    repo, out = tmp_path / "repo", f"{tmp_path}/scratch/runs/pilot_PC_lr5e-5_seed0_steps120_lora64_beta1e-4_lp0.003_constlr_h200"
    plain = trainer_args(repo, "PC", 0, "5e-5", out, "bf16", steps=120)
    assert args == [plain.replace(
        f" --out {out}", f" --lora-rank 64 --beta 1e-4 --lr-schedule constant --length-penalty 0.003 --unfinished-reward -0.1 --out {out}")]
    assert " lr_schedule=constant" in [line for line in r.stdout.splitlines() if line.startswith("=== start")][0]
    for linear in ("", "linear"):         # the trainer's default: nothing passed, today's directory
        r, args, _ = run(tmp_path, CELL="V1", SEED="0", SCHEDULE=linear)
        assert "--lr-schedule" not in args[-1] and args[-1].endswith("scratch/runs/pilot_V1_lr1e-6_seed0_fp32"), linear


def test_another_schedule_is_refused_without_running_python(tmp_path):
    tmp_path = tmp_path.resolve()
    for schedule in ("cosine", "const", "constant "):
        r, args, scontrol = run(tmp_path, CELL="PC", SEED="0", SCHEDULE=schedule)
        assert r.returncode == 2 and args == [] and scontrol == [], schedule


def test_a_warmup_is_passed_and_names_the_run_directory(tmp_path):
    """#246: WARMUP=200 gives the trainer --warmup-steps 200 and the directory `_wu200`, after the schedule and before the tag."""
    tmp_path = tmp_path.resolve()
    r, args, _ = run(tmp_path, CELL="PC", SEED="10", LR="3e-6", STEPS="400", LP="0.003", WARMUP="200", TAG="h200")
    assert r.returncode == 0, r.stderr
    repo, out = tmp_path / "repo", f"{tmp_path}/scratch/runs/pilot_PC_lr3e-6_seed10_fp32_lp0.003_wu200_h200"
    plain = trainer_args(repo, "PC", 10, "3e-6", out, "fp32", steps=400)
    assert args == [plain.replace(f" --out {out}", f" --warmup-steps 200 --length-penalty 0.003 --out {out}")]
    assert " warmup_steps=200" in [line for line in r.stdout.splitlines() if line.startswith("=== start")][0]
    for none in ("", "0"):                 # no warmup: nothing passed, today's directory
        r, args, _ = run(tmp_path, CELL="V1", SEED="0", WARMUP=none)
        assert "--warmup-steps" not in args[-1] and args[-1].endswith("scratch/runs/pilot_V1_lr1e-6_seed0_fp32"), none


def test_a_bad_warmup_is_refused_without_running_python(tmp_path):
    tmp_path = tmp_path.resolve()
    for warmup in ("-1", "x", "1.5", "200 ", "00"):
        r, args, scontrol = run(tmp_path, CELL="PC", SEED="0", WARMUP=warmup)
        assert r.returncode == 2 and args == [] and scontrol == [], warmup
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", STEPS="200", WARMUP="200")          # no decay left
    assert r.returncode == 2 and args == []
    r, args, _ = run(tmp_path, CELL="PC", SEED="0", WARMUP="200", SCHEDULE="constant")   # a constant rate has no warmup here
    assert r.returncode == 2 and args == []
