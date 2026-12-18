"""slurm/confirm_ef_names.sh, confirm_ef_chain.sh and confirm_ef_reads.sh (#248, CONFIRM arms E and F): the names agree with the trainer's run
directory and with the stems scripts/confirm_tests.py reads, and the chain script (with stand-ins for squeue and sbatch on PATH, nothing
reaches a cluster) refuses what it should and submits the right lines."""
import os
import re
import subprocess

from tests.test_pilot_train_sh import run as run_train
from scripts import confirm_tests

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ROOT / "slurm" / "confirm_ef_chain.sh"
NAMES = ROOT / "slurm" / "confirm_ef_names.sh"
READS = ROOT / "slurm" / "confirm_ef_reads.sh"
SEEDS = range(10, 16)


def names(arm, seed):
    """The variables ef_names sets, as a dict."""
    r = subprocess.run(["bash", "-c", f'source "{NAMES}"; ef_names {arm} {seed} && set | grep -E "^(RUN|EVALDIR|N|K|TRAINJOB|ID|LR|LP|UNF|STEPS|WINDOWS|TRAIN_EXPORTS)="'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return dict(line.split("=", 1) for line in r.stdout.splitlines())


def test_the_scripts_parse():
    for f in (CHAIN, NAMES, READS):
        assert subprocess.run(["bash", "-n", str(f)]).returncode == 0, f


def test_the_stems_are_the_ones_the_analysis_reads():
    for seed in SEEDS:
        assert names("E", seed)["N"] == confirm_tests.stem_e(seed)
        assert names("F", seed)["N"] == confirm_tests.stem_f(seed)
    groups = {g: runs for g, runs in confirm_tests.arm_runs().items()}
    e = next(g for g in groups if g.startswith("E "))
    f = next(g for g in groups if g.startswith("F "))
    assert groups[e] == [names("E", s)["N"] for s in SEEDS] and groups[f] == [names("F", s)["N"] for s in SEEDS]
    assert names("E", 10)["STEPS"] == str(confirm_tests.steps_of(e)) and names("F", 10)["STEPS"] == str(confirm_tests.steps_of(f))


def test_the_run_directory_is_the_one_the_job_file_builds(tmp_path):
    tmp_path = tmp_path.resolve()
    for arm, extra in (("E", {"SCHEDULE": "constant", "STEPS": "800"}), ("F", {"WARMUP": "200"})):
        n = names(arm, 10)
        r, args, _ = run_train(tmp_path / arm, CELL="PC", SEED="10", LR=n["LR"], LP=n["LP"], UNF=n["UNF"], TAG="h200", **extra)
        assert r.returncode == 0, r.stderr
        exports = dict(kv.split("=") for kv in n["TRAIN_EXPORTS"].split(","))
        assert exports == extra
        out = re.search(r"--out (\S+)", args[-1]).group(1)
        assert out == f"{tmp_path / arm}/scratch/runs/{n['RUN']}"


def test_other_seeds_and_arms_are_refused():
    for arm, seed in (("E", 9), ("F", 16), ("A", 10), ("", 10)):
        r = subprocess.run(["bash", "-c", f'source "{NAMES}"; ef_names "{arm}" {seed}'], capture_output=True, text=True)
        assert r.returncode == 2, (arm, seed)


# ---- the chain script
C2 = [(3783327 + i, name) for i, name in enumerate(
    [f"sa-cf-PC-lr{lr}-lp0.003-s{s}" for s in (12, 13, 14, 15) for lr in ("1e-6", "2e-6")] + [f"sa-cf-PC-lr1e-5-lp0-s{s}" for s in SEEDS])]
TAILS = [(3783108, "sa-cf-score-PC-lr1e-6-lp0-s14", "PD"), (3783109, "sa-cf-score-PC-lr1e-6-lp0-s15", "PD"),
         (3783133, "sa-cf-rescore-PC-lr1e-6-lp0-s12", "PD"), (3783405, "sa-cf-reads-PC-lr1e-5-lp0-s15", "PD")]


def chain_env(tmp_path, queue=None):
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    for name in ("env.sh", "forward_signals.sh", "pilot_train.sh", "audit_generate.sbatch", "audit_score.sbatch", "confirm_ef_reads.sh",
                 "confirm_ef_names.sh"):
        (repo / "slurm" / name).symlink_to(ROOT / "slurm" / name)
    for d in ("scripts", "src", "frozen", "third_party"):
        (repo / d).symlink_to(ROOT / d)
    (repo / ".sync_commit").write_text("abcdef1234567\n")
    runs = tmp_path / "scratch" / "runs"
    for d in ("audit_rechecked2_V1", "base_h200_seed1000_v1_rechecked2", "audit"):
        (runs / d).mkdir(parents=True)
        (runs / d / "score_V1_00.jsonl.gz").write_text("")
    (runs / "failure_kinds_1.5b.jsonl").write_text("")
    rows = list(queue if queue is not None else [(i, n, "PD") for i, n in C2] + TAILS)
    (tmp_path / "squeue.txt").write_text("".join(f"{i} {n} {s}\n" for i, n, s in rows))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "squeue").write_text(f'''#!/bin/bash
state=""; fmt=""
while [ $# -gt 0 ]; do case "$1" in -t) state=$2; shift ;; -o) fmt=$2; shift ;; esac; shift; done
while read -r id name st; do
  [ -z "$state" ] || [ "$state" = "$st" ] || continue
  if [ "$fmt" = "%i %j" ]; then echo "$id $name"; else echo "$name"; fi
done < "{tmp_path}/squeue.txt"
''')
    (bin_dir / "sbatch").write_text(f'''#!/bin/bash
n=$(cat "{tmp_path}/sbatch.n" 2>/dev/null || echo 5000); echo $((n + 1)) > "{tmp_path}/sbatch.n"
echo "AUDIT_DIR=${{AUDIT_DIR:-}} N_SHARDS=${{N_SHARDS:-}} :: $*" >> "{tmp_path}/sbatch.log"
echo $((n + 1))
''')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return repo


def chain(tmp_path, arm, mode, expect="abcdef1", ids=None, extra_env=None, **kw):
    repo = chain_env(tmp_path, **kw)
    ids = [str(i) for i, _ in C2] if ids is None else ids
    env = {"HOME": str(tmp_path), "USER": "tester", "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
           **(extra_env or {})}
    r = subprocess.run(["bash", str(CHAIN), arm, mode, expect, *ids], cwd=repo, capture_output=True, text=True, env=env,
                       stdin=subprocess.DEVNULL, timeout=120)
    log = tmp_path / "sbatch.log"
    return r, (log.read_text().splitlines() if log.exists() else []), repo


def test_a_dry_run_submits_nothing_and_prints_every_line(tmp_path):
    for arm in ("E", "F"):
        check_dry(tmp_path / arm, arm)


def check_dry(tmp_path, arm):
    tmp_path.mkdir()
    r, sbatch, repo = chain(tmp_path, arm, "dry")
    assert r.returncode == 0, r.stderr
    assert sbatch == [] and not (repo / "logs" / f"cf-ef-{arm}-submit.log").exists()
    assert "PRE_OK" in r.stdout and "CHAIN_DONE mode=dry" in r.stdout
    lines = [l for l in r.stderr.splitlines() if l.startswith("DRY ")]
    assert len(lines) == 36                                       # six runs x (training, gen, score, rows, rescore) + six reads
    assert len([l for l in lines if l.startswith("DRY train-")]) == 6
    first = next(l for l in lines if l.startswith("DRY train-"))
    assert "--dependency=afterany:3783327,afterany:3783328" in first and "--deadline=2026-12-14T12:00:00" in first
    assert "--kill-on-invalid-dep=yes" in first and "--gres=gpu:h200_3g.71gb:1" in first
    if arm == "E":
        assert "SCHEDULE=constant,STEPS=800" in first and "--time=02:30:00" in first and "LR=1e-6" in first
        assert "-J sa-cf-PC-lr1e-6-lp0.003-const800-s10" in first
    else:
        assert "WARMUP=200" in first and "--time=01:30:00" in first and "LR=3e-6" in first
        assert "-J sa-cf-PC-lr3e-6-lp0.003-wu200-s10" in first
    for l in lines:
        if not l.startswith("DRY train-"):
            assert "--deadline=2026-12-15T12:00:00" in l
        if l.startswith(("DRY score-", "DRY rows-", "DRY rescore-", "DRY reads-")):
            assert "--exclude=damnii11,landonia11,opencast,saxa" in l


def test_go_submits_36_jobs_chained_and_writes_the_ledger(tmp_path):
    for arm in ("E", "F"):
        check_go(tmp_path / arm, arm)


def check_go(tmp_path, arm):
    tmp_path.mkdir()
    r, sbatch, repo = chain(tmp_path, arm, "go")
    assert r.returncode == 0, r.stderr
    assert len(sbatch) == 36
    ledger = (repo / "logs" / f"cf-ef-{arm}-submit.log").read_text().splitlines()
    assert len(ledger) == 12
    rows = [l for l in r.stdout.splitlines() if l.startswith("ROW ")]
    assert len(rows) == 6
    ids = re.findall(r"=(\d+)", rows[0])
    gen = re.search(r"gen=(\d+)", rows[0]).group(1)
    score_line = next(l for l in sbatch if "sa-cf-score-" in l)
    assert f"--dependency=afterok:{gen},afterany:3783108" in score_line          # lane 0 behind C2's second-last scoring array
    assert "--array=16-31%4" in score_line
    rescore = [l for l in sbatch if "sa-cf-rescore-" in l]
    assert "N_SHARDS=4" in rescore[0] and "--array=4-7%2" in rescore[0]
    rows_line = next(l for l in sbatch if "sa-cf-rows-" in l)
    assert "afterany:3783133" in rows_line                                          # the rows/rescore lane behind C2's last rescore
    reads = [l for l in sbatch if "sa-cf-reads-" in l]
    assert "afterany:3783405" in reads[0] and "slurm/confirm_ef_reads.sh" in reads[0]
    assert "ARM=" + arm in reads[0] and "TRAINID=" in reads[0]
    first_reads = re.search(r"reads=(\d+)", next(l for l in ledger if "reads=" in l)).group(1)
    assert f"afterany:{first_reads}" in reads[1]
    assert ids


def test_go_refuses_to_submit_twice(tmp_path):
    r, sbatch, repo = chain(tmp_path, "E", "go")
    assert r.returncode == 0
    n = len(sbatch)
    again = subprocess.run(["bash", str(CHAIN), "E", "go", "abcdef1", *[str(i) for i, _ in C2]], cwd=repo, capture_output=True, text=True,
                           env={"HOME": str(tmp_path), "USER": "tester", "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch")})
    assert again.returncode == 2 and "refusing to submit arm E twice" in again.stderr
    assert len((tmp_path / "sbatch.log").read_text().splitlines()) == n


def test_it_refuses_a_cluster_copy_at_another_commit(tmp_path):
    r, sbatch, _ = chain(tmp_path, "E", "go", expect="1111111")
    assert r.returncode == 2 and "not 1111111" in r.stderr and sbatch == []


def test_it_refuses_a_dependency_that_is_not_a_c2_training(tmp_path):
    r, sbatch, _ = chain(tmp_path, "E", "go", ids=["3783327", "3783108"])
    assert r.returncode == 2 and "not one of C2's trainings" in r.stderr and sbatch == []


def test_a_c2_training_that_has_left_the_queue_is_dropped_from_the_dependency(tmp_path):
    r, _, _ = chain(tmp_path, "E", "dry", ids=["3783327", "3783999"])
    assert r.returncode == 0, r.stderr
    assert "already_finished_or_gone=3783999" in r.stdout
    first = next(l for l in r.stderr.splitlines() if l.startswith("DRY train-"))
    assert "--dependency=afterany:3783327 " in first


def test_it_refuses_when_a_run_of_the_arm_already_exists_or_is_queued(tmp_path):
    q = [(i, n, "PD") for i, n in C2] + TAILS + [(4000000, "sa-cf-PC-lr1e-6-lp0.003-const800-s12", "R")]
    r, sbatch, _ = chain(tmp_path, "E", "go", queue=q)
    assert r.returncode == 2 and "queued or running" in r.stderr and sbatch == []


# ---- #264: the deadlines from the environment, and RESUBMIT=1
LATE = {"TRAIN_DEADLINE": "2026-12-14T18:00:00", "FOLLOW_DEADLINE": "2026-12-15T20:00:00"}


def test_the_defaults_are_the_original_deadlines(tmp_path):
    r, _, _ = chain(tmp_path, "E", "dry")
    assert r.returncode == 0, r.stderr
    assert "DEADLINES train=2026-12-14T12:00:00 follow=2026-12-15T12:00:00 ledger=logs/cf-ef-E-submit.log" in r.stdout


def test_the_overrides_reach_every_sbatch_line(tmp_path):
    for arm in ("E", "F"):
        (tmp_path / arm).mkdir()
        r, sbatch, repo = chain(tmp_path / arm, arm, "go", extra_env=LATE)
        assert r.returncode == 0, r.stderr
        assert len(sbatch) == 36
        trains = [l for l in sbatch if "pilot_train.sh" in l]
        assert len(trains) == 6 and all("--deadline=2026-12-14T18:00:00" in l for l in trains)
        rest = [l for l in sbatch if "pilot_train.sh" not in l]
        assert len(rest) == 30 and all("--deadline=2026-12-15T20:00:00" in l for l in rest)
        assert not any("2026-12-14T12:00:00" in l or "2026-12-15T12:00:00" in l for l in sbatch)
        assert (repo / "logs" / f"cf-ef-{arm}-submit.log").exists()


def test_a_malformed_deadline_is_refused(tmp_path):
    for var, bad in (("TRAIN_DEADLINE", "14 Dec 18:00"), ("FOLLOW_DEADLINE", "2026-12-15"), ("TRAIN_DEADLINE", "now+1hour")):
        (tmp_path / var / bad.replace(" ", "_").replace("+", "_")).mkdir(parents=True)
        r, sbatch, _ = chain(tmp_path / var / bad.replace(" ", "_").replace("+", "_"), "E", "go", extra_env={var: bad})
        assert r.returncode == 2 and "bad deadline" in r.stderr and sbatch == []


def test_resubmit_writes_its_own_ledger_and_leaves_the_first_one_alone(tmp_path):
    r, sbatch, repo = chain(tmp_path, "E", "go")                      # the first submission, whose trainings Slurm then dropped
    assert r.returncode == 0 and (repo / "logs" / "cf-ef-E-submit.log").exists()
    first = (repo / "logs" / "cf-ef-E-submit.log").read_text()
    env = {"HOME": str(tmp_path), "USER": "tester", "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"),
           "RESUBMIT": "1", **LATE}
    ids = [str(i) for i, _ in C2]
    (tmp_path / "sbatch.log").unlink()
    run = lambda mode: subprocess.run(["bash", str(CHAIN), "E", mode, "abcdef1", *ids], cwd=repo, capture_output=True, text=True, env=env,
                                      stdin=subprocess.DEVNULL, timeout=120)
    without = subprocess.run(["bash", str(CHAIN), "E", "go", "abcdef1", *ids], cwd=repo, capture_output=True, text=True,
                             env={**env, "RESUBMIT": ""}, stdin=subprocess.DEVNULL, timeout=120)
    assert without.returncode == 2 and "refusing to submit arm E twice" in without.stderr      # without RESUBMIT the first ledger still stops it
    dry = run("dry")
    assert dry.returncode == 0 and "ledger=logs/cf-ef-E-resubmit.log" in dry.stdout and not (repo / "logs" / "cf-ef-E-resubmit.log").exists()
    go = run("go")
    assert go.returncode == 0, go.stderr
    assert len((tmp_path / "sbatch.log").read_text().splitlines()) == 36
    assert len((repo / "logs" / "cf-ef-E-resubmit.log").read_text().splitlines()) == 12
    assert (repo / "logs" / "cf-ef-E-submit.log").read_text() == first
    again = run("go")
    assert again.returncode == 2 and "logs/cf-ef-E-resubmit.log exists: refusing to submit arm E twice" in again.stderr


def test_resubmit_still_refuses_while_a_job_of_the_arm_is_queued(tmp_path):
    q = [(i, n, "PD") for i, n in C2] + TAILS + [(4000000, "sa-cf-PC-lr1e-6-lp0.003-const800-s12", "PD")]
    r, sbatch, _ = chain(tmp_path, "E", "go", queue=q, extra_env={"RESUBMIT": "1", **LATE})
    assert r.returncode == 2 and "queued or running" in r.stderr and sbatch == []


def test_resubmit_must_be_one(tmp_path):
    r, sbatch, _ = chain(tmp_path, "E", "go", extra_env={"RESUBMIT": "yes"})
    assert r.returncode == 2 and "RESUBMIT must be unset or 1" in r.stderr and sbatch == []
