"""slurm/confirm_run_recheck.sh (#269): the pre-registered recheck of ONE trained run whose trigger fired (prereg line 25). Run with a
stand-in for python on PATH, so no harness, no evalplus and no cluster: the test reads the commands the job runs, and then reads its
reports with scripts/confirm_tests.py."""
import json
import subprocess
import sys
from pathlib import Path

from scripts import confirm_tests

ROOT = Path(__file__).resolve().parents[1]
JOB = ROOT / "slurm" / "confirm_run_recheck.sh"
STEM = "pilot-PC-lr3e-6-lp0-unf-a6000-s15"
EVALDIR = "eval_pilot_PC_lr3e-6_lp0_a6000_s15_step400"
LABEL = "CONFIRM arm A, A6000 set (docs/prereg-confirm-2026-12-05.md, amendment of 10 Dec)"
SHOWN = ("0.31", "0.22", "0.11")      # the stand-in's values: held out and trained, the 76, the others

FAKE = '''#!{python}
import json, os, pathlib, sys
argv = sys.argv[1:]
with open("{log}", "a") as f:
    f.write(json.dumps(argv) + "\\n")
opt = lambda n: argv[argv.index(n) + 1] if n in argv else None
if argv[0] == "scripts/checkpoint_report.py":
    split = opt("--split-file")
    v = 0.31 if split is None else 0.22 if split.endswith("split_lowcomp.json") else 0.11
    g = {{"same_pass_rates": {{"diff": v, "diff_ci95_tasks_and_streams": [v - 0.01, v + 0.01], "rewarded": 4000}}}}
    text = json.dumps({{"groups": {{"all": g, "train": g, "heldout": g}}}})
    pathlib.Path(opt("--out")).write_text("{{" if os.environ.get("FAKE_BROKEN") else text)
    print("== heldout: MAIN diff +%s" % v)
    print("WARNING: a warning from the report")
elif "--only-unresolved" in argv:
    sys.exit("nothing to do: no unresolved cells left in this directory")
'''


def fake_repo(tmp_path, triggered=True, directory=f"$RUNS/{EVALDIR}", shards=4, corrected=True):
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    (repo / "research").mkdir()
    for name in ("env.sh", "confirm_run_recheck.sh"):
        (repo / "slurm" / name).symlink_to(ROOT / "slurm" / name)
    for d in ("scripts", "src", "frozen", "third_party"):
        (repo / d).symlink_to(ROOT / d)
    (repo / ".sync_commit").write_text("abcdef1234567\n")
    (repo / "research" / f"{STEM}-unsettled.json").write_text(json.dumps(
        {"label": LABEL, "directory": directory, "triggered": triggered}))
    runs = tmp_path / "scratch" / "runs"
    for d in ("base_a6000_seed0_v1_rechecked", EVALDIR):
        (runs / d).mkdir(parents=True)
        (runs / d / "score_V1_00.jsonl.gz").write_text("")
    for i in range(shards):
        (runs / EVALDIR / f"recheck_V1_heldout_{i:03d}.json").write_text("{}")
    if corrected:
        (runs / f"{EVALDIR}_rechecked").mkdir()
        (runs / f"{EVALDIR}_rechecked" / "corrected_from.json").write_text("{}")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "python").write_text(FAKE.format(python=sys.executable, log=tmp_path / "python.log"))
    (bin_dir / "python").chmod(0o755)
    return repo, runs


def job(tmp_path, mode, repo, extra=None):
    env = {"HOME": str(tmp_path), "USER": "tester", "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin",
           "SA_SCRATCH": str(tmp_path / "scratch"), "MODE": mode, "EVALDIR": EVALDIR, "STEM": STEM, **(extra or {})}
    r = subprocess.run(["bash", str(JOB)], cwd=repo, capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL, timeout=60)
    log = tmp_path / "python.log"
    return r, [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []


def test_the_job_parses():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0


def test_a_shard_rechecks_the_held_out_rows_of_the_runs_own_evaluation(tmp_path):
    repo, runs = fake_repo(tmp_path, shards=0, corrected=False)
    r, calls = job(tmp_path, "shard", repo, {"SLURM_ARRAY_TASK_ID": "2"})
    assert r.returncode == 0, r.stderr
    assert calls == [["scripts/recheck_false.py", "--dir", f"{runs}/{EVALDIR}", "--fmt", "V1", "--group", "heldout",
                      "--shard", "2", "--n-shards", "4", "--workers", "4"]]


def test_apply_reruns_the_unresolved_cells_and_then_writes_the_corrected_copy(tmp_path):
    repo, runs = fake_repo(tmp_path, corrected=False)
    r, calls = job(tmp_path, "apply", repo)
    assert r.returncode == 0, r.stderr
    head = ["scripts/recheck_false.py", "--dir", f"{runs}/{EVALDIR}", "--fmt", "V1", "--group", "heldout"]
    assert calls == [head + ["--only-unresolved"], head + ["--apply-only", "--write-corrected", f"{runs}/{EVALDIR}_rechecked"]]


def test_apply_after_a_finished_serial_pass_writes_the_corrected_copy_without_a_second_pass(tmp_path):
    # a job can write the pass file and then hang (a check worker stuck in filesystem I/O) until the time limit: the rerun
    # must not add a second serial pass, which the procedure does not have
    repo, runs = fake_repo(tmp_path, corrected=False)
    (runs / EVALDIR / "recheck_V1_heldout_unres01.json").write_text("{}")
    r, calls = job(tmp_path, "apply", repo)
    assert r.returncode == 0, r.stderr
    assert calls == [["scripts/recheck_false.py", "--dir", f"{runs}/{EVALDIR}", "--fmt", "V1", "--group", "heldout",
                      "--apply-only", "--write-corrected", f"{runs}/{EVALDIR}_rechecked"]]


def test_apply_refuses_a_missing_shard(tmp_path):
    repo, _ = fake_repo(tmp_path, shards=3, corrected=False)
    r, calls = job(tmp_path, "apply", repo)
    assert r.returncode == 2 and calls == [] and "4 shard files" in r.stderr


def test_the_reports_read_the_corrected_copy_as_the_a6000_reads_do_and_the_analysis_takes_them(tmp_path):
    repo, runs = fake_repo(tmp_path)
    research = repo / "research"
    original = {"same_pass_rates": {"diff": 0.9, "diff_ci95_tasks_and_streams": [0.8, 1.0], "rewarded": 1}}
    (research / f"{STEM}-pc.json").write_text(json.dumps({"groups": {"heldout": original, "train": original}}))
    (research / f"{STEM}-training.json").write_text(json.dumps({
        "last_step": 399, "penalty_check": {"wrong_reward": 0, "missing_fields": 0},
        "onset_share_of_passes_ignoring_arguments": {"0.1": None}, "summed_lr_at_onset": {"0.1": None},
        "last_40_steps": {"pass_rate": 0.9, "ignoring_share_of_passes": 0.5, "empty_share": 0.1, "unparsable_share": 0.2}}))
    r, calls = job(tmp_path, "report", repo)
    assert r.returncode == 0, r.stderr
    assert calls[0][:-1] == ["scripts/checkpoint_report.py", "--base", f"{runs}/base_a6000_seed0_v1_rechecked", "--ckpt",
                             f"{runs}/{EVALDIR}_rechecked", "--fmt", "V1", "--reward-key", "pc", "--strata-from",
                             f"{runs}/base_h200_seed1000_v1_rechecked2", "--out"]
    assert len(calls) == 3 and all(c[:11] == calls[0][:11] for c in calls[1:])      # the subsets: the same inputs
    main = json.loads((research / f"{STEM}-pc-rechecked.json").read_text())
    assert main["label"] == LABEL and main["report_sync_commit"] == "abcdef1234567"
    low = json.loads((research / f"{STEM}-lowcomp76-pc-rechecked.json").read_text())
    assert low["label"] == LABEL and "76 frozen training tasks" in low["tasks_read"] and "groups" not in low
    run = confirm_tests.read_run(research, STEM, 400)
    assert run["corrected"] and run["heldout_main"] == run["trained_main"] == 0.31
    assert run["lowcomp76_main"] == 0.22 and run["othertrain_main"] == 0.11
    out = r.stdout + r.stderr
    assert not any(v in out for v in SHOWN), out      # the log holds no result of a CONFIRM run
    assert "WARNING: a warning from the report" in out


def test_a_job_that_dies_while_labelling_leaves_no_report_a_rerun_would_skip(tmp_path):
    repo, _ = fake_repo(tmp_path)
    r, _ = job(tmp_path, "report", repo, {"FAKE_BROKEN": "1"})
    assert r.returncode != 0
    assert not (repo / "research" / f"{STEM}-pc-rechecked.json").exists()


def test_an_existing_report_is_left_as_it_is(tmp_path):
    repo, _ = fake_repo(tmp_path)
    main = repo / "research" / f"{STEM}-pc-rechecked.json"
    main.write_text('{"kept": true}')
    r, calls = job(tmp_path, "report", repo)
    assert r.returncode == 0, r.stderr
    assert main.read_text() == '{"kept": true}' and len(calls) == 2
    assert (repo / "research" / f"{STEM}-othertrain-pc-rechecked.json").exists()


def test_a_run_whose_trigger_did_not_fire_or_another_runs_directory_is_refused(tmp_path):
    for name, kw, mode in (("quiet", {"triggered": False}, "report"), ("other", {"directory": "$RUNS/eval_other"}, "shard")):
        repo, _ = fake_repo(tmp_path / name, **kw)
        r, calls = job(tmp_path / name, mode, repo, {"SLURM_ARRAY_TASK_ID": "0"})
        assert r.returncode == 2 and calls == [], (name, r.stderr)
    repo, _ = fake_repo(tmp_path / "absent", corrected=False)
    r, calls = job(tmp_path / "absent", "report", repo)
    assert r.returncode == 2 and calls == []
