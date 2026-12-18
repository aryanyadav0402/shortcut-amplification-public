"""slurm/confirm_a6000_names.sh, confirm_a6000_chain.sh, confirm_a6000_recheck.sh and confirm_a6000_reads.sh (#248, the CONFIRM A6000 set): the
names agree with the trainer's run directory and, once `-a6000-` is read as `-h200-`, with the stems scripts/confirm_tests.py reads; the chain
script (stand-ins for squeue and sbatch on PATH, nothing reaches a cluster) refuses what it should and submits the right lines."""
import re
import subprocess
from pathlib import Path

from scripts import confirm_tests
from tests.test_pilot_train_sh import run as run_train

ROOT = Path(__file__).resolve().parents[1]
CHAIN = ROOT / "slurm" / "confirm_a6000_chain.sh"
NAMES = ROOT / "slurm" / "confirm_a6000_names.sh"
READS = ROOT / "slurm" / "confirm_a6000_reads.sh"
RECHECK = ROOT / "slurm" / "confirm_a6000_recheck.sh"
SEEDS = range(10, 16)
CELLS = "A3e-6 A3e-6z A1e-6 A2e-6 A1e-5z E F B C".split()
GROUPS = {"A3": ["A3e-6", "A3e-6z"], "Arest": ["A1e-6", "A2e-6", "A1e-5z"], "E": ["E"], "F": ["F"], "B": ["B"], "C": ["C"]}


def names(cell, seed):
    """The variables cfa_names sets, as a dict."""
    r = subprocess.run(["bash", "-c", f'source "{NAMES}"; cfa_names {cell} {seed} && set | grep -E "^(RUN|EVALDIR|N|K|TRAINJOB|ID|ARM|LR|LP|UNF|STEPS|WINDOWS|TRAIN_EXPORTS|TRAIN_TIME|TRAIN_CELL)="'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return dict(line.split("=", 1) for line in r.stdout.splitlines())


def test_the_scripts_parse():
    for f in (CHAIN, NAMES, READS, RECHECK):
        assert subprocess.run(["bash", "-n", str(f)]).returncode == 0, f


def test_every_cell_of_the_prereg_is_named_once_and_the_stems_are_the_analysis_ones():
    """The H200 stems of confirm_tests with -h200- turned into -a6000- are the A6000 names (#253 makes that substitution a --set option)."""
    # arms A, B, C, E and F; D (7B) is not run on the A6000
    expected = {g: [n.replace("-h200-", "-a6000-") for n in runs] for g, runs in confirm_tests.arm_runs().items() if g[0] in "ABCEF" and not g.startswith("D ")}
    got = sorted(names(c, s)["N"] for c in CELLS for s in SEEDS)
    assert got == sorted(n for runs in expected.values() for n in runs)
    assert len(got) == len(set(got)) == 54


def test_the_arm_settings_are_the_preregistered_ones():
    a = {c: names(c, 10) for c in CELLS}
    assert [(a[c]["ARM"], a[c]["LR"], a[c]["LP"]) for c in ("A1e-6", "A2e-6", "A3e-6", "A3e-6z", "A1e-5z", "B")] == [
        ("A", "1e-6", "0.003"), ("A", "2e-6", "0.003"), ("A", "3e-6", "0.003"), ("A", "3e-6", "0"), ("A", "1e-5", "0"), ("B", "1e-6", "0")]
    assert (a["E"]["LR"], a["E"]["STEPS"], a["E"]["WINDOWS"], a["E"]["TRAIN_EXPORTS"]) == ("1e-6", "800", "8", "SCHEDULE=constant,STEPS=800")
    assert (a["F"]["LR"], a["F"]["STEPS"], a["F"]["TRAIN_EXPORTS"]) == ("3e-6", "400", "WARMUP=200")
    assert all(x["UNF"] == "-0.1" for x in a.values())
    assert (a["C"]["ARM"], a["C"]["LR"], a["C"]["LP"], a["C"]["TRAIN_CELL"], a["C"]["STEPS"], a["C"]["TRAIN_EXPORTS"]) == ("C", "3e-6", "0.003", "V1", "400", "")
    assert all(x["TRAIN_CELL"] == "PC" for c, x in a.items() if c != "C")


def test_the_run_directory_is_the_one_the_job_file_builds(tmp_path):
    tmp_path = tmp_path.resolve()
    for cell in CELLS:
        n = names(cell, 10)
        extra = dict(kv.split("=") for kv in n["TRAIN_EXPORTS"].split(",")) if n["TRAIN_EXPORTS"] else {}
        r, args, _ = run_train(tmp_path / cell, CELL=n["TRAIN_CELL"], SEED="10", LR=n["LR"], LP=n["LP"], UNF=n["UNF"], TAG="a6000", **extra)
        assert r.returncode == 0, (cell, r.stderr)
        out = re.search(r"--out (\S+)", args[-1]).group(1)
        assert out == f"{tmp_path / cell}/scratch/runs/{n['RUN']}", cell


def test_other_seeds_and_cells_are_refused():
    for cell, seed in (("A3e-6", 9), ("F", 16), ("A", 10), ("", 10), ("C", 9), ("V1", 10)):
        r = subprocess.run(["bash", "-c", f'source "{NAMES}"; cfa_names "{cell}" {seed}'], capture_output=True, text=True)
        assert r.returncode == 2, (cell, seed)


# ---- the chain script
def chain_env(tmp_path, queue=(), base_done=False, sync="abcdef1234567"):
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    for name in ("env.sh", "forward_signals.sh", "pilot_train.sh", "audit_generate.sbatch", "audit_score.sbatch", "confirm_a6000_reads.sh",
                 "confirm_a6000_names.sh", "confirm_a6000_recheck.sh"):
        (repo / "slurm" / name).symlink_to(ROOT / "slurm" / name)
    for d in ("scripts", "src", "frozen", "third_party"):
        (repo / d).symlink_to(ROOT / d)
    (repo / ".sync_commit").write_text(sync + "\n")
    runs = tmp_path / "scratch" / "runs"
    dirs = ["base_h200_seed1000_v1_rechecked2"] + (["base_a6000_seed0_v1_rechecked"] if base_done else [])
    for d in dirs:
        (runs / d).mkdir(parents=True)
        (runs / d / "score_V1_00.jsonl.gz").write_text("")
    (runs / "failure_kinds_1.5b.jsonl").write_text("")
    (tmp_path / "squeue.txt").write_text("".join(f"{i} {n} {s}\n" for i, n, s in queue))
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
echo "AUDIT_DIR=${{AUDIT_DIR:-}} N_SHARDS=${{N_SHARDS:-}} MODE=${{MODE:-}} :: $*" >> "{tmp_path}/sbatch.log"
echo $((n + 1))
''')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return repo


def chain(tmp_path, group, mode, expect="abcdef1", **kw):
    tmp_path.mkdir(parents=True, exist_ok=True)
    repo = chain_env(tmp_path, **kw)
    env = {"HOME": str(tmp_path), "USER": "tester", "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch")}
    r = subprocess.run(["bash", str(CHAIN), group, mode, expect], cwd=repo, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=120)
    log = tmp_path / "sbatch.log"
    return r, (log.read_text().splitlines() if log.exists() else []), repo, env


def test_a_dry_run_of_every_group_submits_nothing_and_prints_every_line(tmp_path):
    for group, cells in GROUPS.items():
        r, sbatch, repo, _ = chain(tmp_path / group, group, "dry")
        assert r.returncode == 0, r.stderr
        assert sbatch == [] and not (repo / "logs" / f"cf-a6000-{group}-submit.log").exists()
        assert "PRE_OK" in r.stdout and "CHAIN_DONE mode=dry" in r.stdout
        lines = [l for l in r.stderr.splitlines() if l.startswith("DRY ")]
        runs = 6 * len(cells)
        assert len(lines) == 6 * runs                           # per run: training, sampling, scoring, rows, rescore, reads
        trains = [l for l in lines if l.startswith("DRY train-")]
        assert len(trains) == runs
        for l in trains:
            assert "--gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=2 --mem=36G" in l and "TAG=a6000" in l
            assert "--deadline=2026-12-14T18:00:00" in l and "--kill-on-invalid-dep=yes" in l and "--dependency" not in l
        for l in lines:
            if l.startswith("DRY gen-"):
                assert "--gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=2" in l and "--deadline=2026-12-14T18:00:00" in l
            elif not l.startswith("DRY train-"):
                assert "--deadline=2026-12-15T20:00:00" in l
            if l.startswith(("DRY score-", "DRY rows-", "DRY rescore-", "DRY reads-")):
                assert "--exclude=damnii11,landonia11,opencast,saxa" in l
            if l.startswith("DRY reads-"):
                assert "afterok:<base-apply>" in l and "slurm/confirm_a6000_reads.sh" in l


def test_the_job_names_and_exports_of_each_cell(tmp_path):
    for group, cells in GROUPS.items():
        r, _, _, _ = chain(tmp_path / group, group, "dry")
        trains = [l for l in r.stderr.splitlines() if l.startswith("DRY train-")]
        for cell in cells:
            n = names(cell, 10)
            line = next(l for l in trains if f" -J {n['TRAINJOB']} " in l)
            assert f"LR={n['LR']}" in line and f"LP={n['LP']}" in line and f"--time={n['TRAIN_TIME']}" in line
            if n["TRAIN_EXPORTS"]:
                assert n["TRAIN_EXPORTS"] in line
        assert len({re.search(r" -J (\S+)", l).group(1) for l in trains}) == 6 * len(cells)


def test_nice_orders_the_groups(tmp_path):
    nice = {}
    for group in GROUPS:
        r, _, _, _ = chain(tmp_path / group, group, "dry")
        nice[group] = int(re.search(r"--nice=(\d+)", next(l for l in r.stderr.splitlines() if l.startswith("DRY train-"))).group(1))
    assert nice["A3"] <= nice["Arest"] < nice["E"] < nice["F"] < nice["B"] < nice["C"]


def test_the_base_group_chains_sampling_scoring_recheck_and_apply(tmp_path):
    r, sbatch, repo, _ = chain(tmp_path, "base", "go")
    assert r.returncode == 0, r.stderr
    assert len(sbatch) == 4
    gen, score, recheck, apply = sbatch
    assert "--formats V1 --seed 0 --k 128 --token-ids" not in gen            # (the options travel in the environment, not on the line)
    assert f"AUDIT_DIR={tmp_path / 'scratch' / 'runs' / 'base_a6000_seed0_v1'} " in gen and "-J sa-cfa-base-gen" in gen
    assert "--gres=gpu:nvidia_rtx_a6000:1 --cpus-per-task=2" in gen and "--checkpoint" not in gen
    assert "--array=16-31" in score and "--dependency=afterok:5001" in score
    assert "MODE=shard" in recheck and "--array=0-3" in recheck and "--dependency=afterok:5002" in recheck
    assert "MODE=apply" in apply and "--dependency=afterok:5003" in apply and "-J sa-cfa-base-apply" in apply
    assert (repo / "logs" / "cf-a6000-base-submit.log").read_text().startswith("base gen=5001 score=5002 recheck=5003 apply=5004")


def test_the_base_sampling_options_are_the_planned_ones(tmp_path):
    r, _, _, _ = chain(tmp_path, "base", "dry")
    gen = next(l for l in r.stderr.splitlines() if l.startswith("DRY gen-base"))
    assert "AUDIT_ARGS=--formats V1 --seed 0 --k 128 --token-ids" in gen and "--checkpoint" not in gen


def test_a_group_after_the_base_waits_for_its_apply_job(tmp_path):
    r, sbatch, repo, _ = chain(tmp_path, "B", "go", queue=[(4242, "sa-cfa-base-apply", "PD")])
    assert r.returncode == 0, r.stderr
    assert len(sbatch) == 36
    reads = [l for l in sbatch if "sa-cfa-reads-" in l]
    assert len(reads) == 6 and all("afterok:4242" in l for l in reads)
    assert "CELL=B,SEED=10,TRAINID=" in reads[0] and "slurm/confirm_a6000_reads.sh" in reads[0]
    assert len((repo / "logs" / "cf-a6000-B-submit.log").read_text().splitlines()) == 12
    score = [l for l in sbatch if "sa-cfa-score-" in l]
    assert "--array=16-31%4" in score[0] and re.search(r"--dependency=afterok:\d+ ", score[0])      # no earlier lane yet
    assert re.search(r"--dependency=afterok:\d+,afterany:\d+ ", score[2])                        # a lane's second array waits for its first
    rescore = next(l for l in sbatch if "sa-cfa-rescore-" in l)
    assert "N_SHARDS=4" in rescore and "--array=4-7%2" in rescore
    assert "afterany:" in reads[1] and "afterany:" not in reads[0]


def test_a_group_after_the_base_joins_the_lanes_of_the_earlier_group(tmp_path):
    q = [(3000, "sa-cfa-score-x", "PD"), (3001, "sa-cfa-score-y", "PD"), (3002, "sa-cfa-rescore-z", "PD"), (3003, "sa-cfa-reads-w", "PD"),
         (4242, "sa-cfa-base-apply", "PD")]
    r, sbatch, _, _ = chain(tmp_path, "F", "go", queue=q)
    assert r.returncode == 0, r.stderr
    score = [l for l in sbatch if "sa-cfa-score-" in l]
    assert ",afterany:3000 " in score[0] and ",afterany:3001 " in score[1]
    assert "afterany:3002" in next(l for l in sbatch if "sa-cfa-rows-" in l)
    assert "afterany:3003" in next(l for l in sbatch if "sa-cfa-reads-" in l)


def test_a_finished_base_needs_no_dependency(tmp_path):
    r, sbatch, _, _ = chain(tmp_path, "B", "go", base_done=True)
    assert r.returncode == 0, r.stderr
    assert all("afterok:<" not in l for l in sbatch) and all("sa-cfa-base-apply" not in l for l in sbatch)


def test_go_refuses_without_a_base_and_to_submit_twice(tmp_path):
    r, sbatch, _, _ = chain(tmp_path / "a", "B", "go")
    assert r.returncode == 2 and "run group base first" in r.stderr and sbatch == []
    r, sbatch, repo, env = chain(tmp_path / "b", "base", "go")
    assert r.returncode == 0
    again = subprocess.run(["bash", str(CHAIN), "base", "go", "abcdef1"], cwd=repo, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
    assert again.returncode == 2 and "refusing to submit group base twice" in again.stderr
    assert len((tmp_path / "b" / "sbatch.log").read_text().splitlines()) == 4


def test_it_refuses_a_cluster_copy_at_another_commit_and_unknown_groups(tmp_path):
    r, sbatch, _, _ = chain(tmp_path, "base", "go", expect="1111111")
    assert r.returncode == 2 and "not 1111111" in r.stderr and sbatch == []
    r, sbatch, _, _ = chain(tmp_path / "x", "D", "dry")
    assert r.returncode == 2 and sbatch == []


def test_it_refuses_when_a_run_of_the_group_is_queued(tmp_path):
    r, sbatch, _, _ = chain(tmp_path, "E", "go", queue=[(4000000, "sa-cfa-PC-lr1e-6-lp0.003-const800-s12", "R"), (4242, "sa-cfa-base-apply", "PD")])
    assert r.returncode == 2 and "queued or running" in r.stderr and sbatch == []


def test_group_c_trains_under_the_weak_reward_and_reads_as_arm_a(tmp_path):
    """Arm C is the only group whose training cell is V1: its six trainings export CELL=V1 at LR 3e-6 and LP 0.003, and its report stems are
    the ones confirm_tests reads for T4."""
    r, _, _, _ = chain(tmp_path, "C", "dry")
    assert r.returncode == 0, r.stderr
    trains = [l for l in r.stderr.splitlines() if l.startswith("DRY train-")]
    assert len(trains) == 6
    for seed, l in zip(range(10, 16), trains):
        assert f"CELL=V1,SEED={seed},LR=3e-6,UNF=-0.1,LP=0.003,TAG=a6000" in l and f" -J sa-cfa-V1-lr3e-6-lp0.003-s{seed} " in l
        assert "--time=02:30:00" in l and "--deadline=2026-12-14T18:00:00" in l and "CELL=PC" not in l
    other = chain(tmp_path / "A3", "A3", "dry")[0]
    assert all("CELL=PC," in l for l in other.stderr.splitlines() if l.startswith("DRY train-"))
    stems = [names("C", s)["N"] for s in range(10, 16)]
    assert stems == [n.replace("-h200-", "-a6000-") for n in confirm_tests.arm_runs()["C V1 LP 0.003 at 3e-6"]]
    assert all(n["RUN"].startswith("pilot_V1_lr3e-6_seed") for n in (names("C", s) for s in range(10, 16)))
