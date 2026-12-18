"""scripts/cluster/*.sh, run as plain scripts with stand-ins for ssh and rsync on PATH (nothing reaches a cluster)."""
import shlex
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts" / "cluster"
PREFIX = "-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 stanger"
RSYNC_SSH = '-e ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4'
EXCLUDES = ("--exclude .git --exclude third_party --exclude __pycache__ --exclude .pytest_cache --exclude /logs "
            "--exclude /runs --exclude /.claude --exclude /.superpowers")


def stand_ins(tmp_path, ssh_out="", ssh_rc=0, rsync_rc=0):
    """ssh: records its arguments and its input; a copy (`cat > ...`) always works, anything else prints ssh_out and
    exits ssh_rc. rsync: records its arguments, prints one itemized line, exits rsync_rc."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "ssh").write_text(f'''#!/bin/bash
n=$(ls "{tmp_path}"/ssh.in.* 2>/dev/null | wc -l | tr -d ' ')
echo "$@" >> "{tmp_path}/ssh.args"
cat > "{tmp_path}/ssh.in.$n"
case "$*" in *"cat > "*) exit 0 ;; esac
printf '%s' {shlex.quote(ssh_out)}
exit {ssh_rc}
''')
    (bin_dir / "rsync").write_text(f'''#!/bin/bash
echo "$@" >> "{tmp_path}/rsync.args"
echo ">f.st...... README.md"
exit {rsync_rc}
''')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    return bin_dir


def make_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    (repo / ".gitignore").write_text(".sync_commit\n")
    (repo / "a.txt").write_text("one\n")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "first"], check=True)
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    return repo, head


def run(tmp_path, script, *args, ssh_out="", ssh_rc=0, rsync_rc=0, **env_extra):
    bin_dir = stand_ins(tmp_path, ssh_out, ssh_rc, rsync_rc)
    env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin", **env_extra}
    r = subprocess.run(["bash", str(SCRIPTS / script), *map(str, args)], capture_output=True, text=True, env=env,
                       stdin=subprocess.DEVNULL, timeout=60)
    read = lambda name: (tmp_path / name).read_text().splitlines() if (tmp_path / name).exists() else []
    return r, read("ssh.args"), read("rsync.args")


def job(tmp_path, name="job.sh", body="#!/bin/bash\necho hi\n"):
    f = tmp_path / name
    f.write_text(body)
    return f


# ---------------------------------------------------------------- sync.sh

def test_sync_dry_run_lists_changes_and_stops_there(tmp_path):
    repo, head = make_repo(tmp_path)
    r, _, rsync = run(tmp_path, "sync.sh", "--dry-run", CLUSTER_LOCAL_ROOT=repo)
    assert r.returncode == 0, r.stderr
    assert rsync == [f"-azn --itemize-changes {RSYNC_SSH} {EXCLUDES} {repo}/ stanger:shortcut-amplification/"]
    assert ">f.st...... README.md" in r.stdout
    assert (repo / ".sync_commit").read_text() == head + "\n"          # the hash, and no `dirty` line


def test_sync_copies_with_the_excludes_and_passes_extra_options_after_the_dry_run(tmp_path):
    repo, _ = make_repo(tmp_path)
    r, _, rsync = run(tmp_path, "sync.sh", "--exclude", "/research", CLUSTER_LOCAL_ROOT=repo, CLUSTER_HOST="otherhost",
                      CLUSTER_REPO="elsewhere")
    assert r.returncode == 0, r.stderr
    assert rsync == [f"-az {RSYNC_SSH} {EXCLUDES} --exclude /research {repo}/ otherhost:elsewhere/"]
    assert "sync done" in r.stdout


def test_sync_never_deletes_and_refuses_a_delete_option(tmp_path):
    repo, _ = make_repo(tmp_path)
    for opt in ("--delete", "--delete-after", "--delete-excluded", "--del", "--remove-source-files"):
        r, _, rsync = run(tmp_path, "sync.sh", opt, CLUSTER_LOCAL_ROOT=repo)
        assert r.returncode == 2 and rsync == [] and "never deletes" in r.stderr, opt
    r, _, rsync = run(tmp_path, "sync.sh", CLUSTER_LOCAL_ROOT=repo)
    assert "--delete" not in rsync[0] and "--del" not in rsync[0]


def test_sync_refuses_a_dirty_tree_and_stamps_it_dirty(tmp_path):
    repo, head = make_repo(tmp_path)
    (repo / "a.txt").write_text("changed\n")
    for args in ((), ("--dry-run",)):
        r, _, rsync = run(tmp_path, "sync.sh", *args, CLUSTER_LOCAL_ROOT=repo)
        assert r.returncode == 3 and rsync == [] and "uncommitted changes" in r.stderr
    assert (repo / ".sync_commit").read_text() == head + "\ndirty\n"
    (repo / "untracked.txt").write_text("x\n")                          # an untracked file alone is not dirty
    (repo / "a.txt").write_text("one\n")
    r, _, rsync = run(tmp_path, "sync.sh", "--dry-run", CLUSTER_LOCAL_ROOT=repo)
    assert r.returncode == 0 and len(rsync) == 1


def test_sync_passes_on_a_failing_rsync(tmp_path):
    repo, _ = make_repo(tmp_path)
    r, _, _ = run(tmp_path, "sync.sh", CLUSTER_LOCAL_ROOT=repo, rsync_rc=23)
    assert r.returncode == 23 and "rsync exited 23" in r.stderr


# ---------------------------------------------------------------- remote.sh

def test_remote_copies_the_script_and_runs_it_from_the_repo_root_after_env_sh(tmp_path):
    script = job(tmp_path, "sa-thing.sh", "#!/bin/bash\necho from-the-cluster\n")
    r, ssh, _ = run(tmp_path, "remote.sh", script, "one", "two words", ssh_out="line1\nline2\n")
    assert r.returncode == 0, r.stderr
    assert ssh == [f"{PREFIX} cat > shortcut-amplification/logs/sa-thing.sh",
                   f"{PREFIX} cd shortcut-amplification && set +u && source slurm/env.sh && "
                   "bash logs/sa-thing.sh one two\\ words"]
    assert (tmp_path / "ssh.in.0").read_text() == "#!/bin/bash\necho from-the-cluster\n"      # what was copied
    assert r.stdout == "line1\nline2\n"


def test_remote_prints_only_the_tail_on_success_and_everything_on_failure(tmp_path):
    script = job(tmp_path)
    many = "".join(f"line{i}\n" for i in range(100))
    r, _, _ = run(tmp_path, "remote.sh", script, ssh_out=many, REMOTE_TAIL="5")
    assert r.stdout.splitlines() == [f"line{i}" for i in range(95, 100)]
    r, _, _ = run(tmp_path, "remote.sh", script, ssh_out=many, ssh_rc=7)
    assert r.returncode == 7 and r.stdout.splitlines() == [f"line{i}" for i in range(100)]      # nothing cut, code kept
    assert "exited 7" in r.stderr


def test_remote_refuses_an_unsafe_file_name_and_a_missing_file(tmp_path):
    r, ssh, _ = run(tmp_path, "remote.sh", job(tmp_path, "bad name;x.sh"))
    assert r.returncode == 2 and ssh == [] and "unsafe file name" in r.stderr
    r, ssh, _ = run(tmp_path, "remote.sh", tmp_path / "nope.sh")
    assert r.returncode == 2 and ssh == [] and "no such file" in r.stderr


# ---------------------------------------------------------------- submit.sh

GOOD = ("-p", "Teaching", "-J", "sa-fp32-smoke", "--gres=gpu:nvidia_rtx_a6000:1", "--export=ALL,MW=fp32",
        "--time=00:30:00", "-o", "logs/%x-%j.out")


def test_submit_copies_the_job_file_and_runs_sbatch_in_the_repo_directory(tmp_path):
    f = job(tmp_path, "sa-smoke.sh")
    r, ssh, _ = run(tmp_path, "submit.sh", f, *GOOD, ssh_out="3765028")
    assert r.returncode == 0, r.stderr
    assert ssh[0] == f"{PREFIX} cat > shortcut-amplification/logs/sa-smoke.sh"
    assert ssh[1] == (f"{PREFIX} cd shortcut-amplification && sbatch --parsable --chdir=\"$PWD\" -p Teaching -J sa-fp32-smoke "
                      "--gres=gpu:nvidia_rtx_a6000:1 --export=ALL\\,MW=fp32 --time=00:30:00 -o logs/%x-%j.out "
                      "logs/sa-smoke.sh")      # printf %q escapes the comma in --export
    assert "job id 3765028" in r.stdout


def test_submit_accepts_the_other_spellings_of_the_name_and_the_partition(tmp_path):
    f = job(tmp_path)
    for opts in (("--job-name=sa-x", "--partition=Teaching"), ("--job-name", "sa-x", "--partition", "Teaching"),
                 ("-Jsa-x", "-pTeaching")):
        r, ssh, _ = run(tmp_path, "submit.sh", f, *opts, ssh_out="1")
        assert r.returncode == 0, (opts, r.stderr)
        (tmp_path / "ssh.args").unlink()


def test_submit_refuses_a_job_name_that_is_missing_or_does_not_start_with_sa(tmp_path):
    f = job(tmp_path)
    for opts in (("-p", "Teaching"), ("-p", "Teaching", "-J", "mismatch-run"), ("-p", "Teaching", "-J", "sa"),
                 ("-p", "Teaching", "--job-name=other"), ("-p", "Teaching", "-Jother"), ("-p", "Teaching", "-J")):
        r, ssh, _ = run(tmp_path, "submit.sh", f, *opts)
        assert r.returncode == 2 and ssh == [], opts
        assert "sa-" in r.stderr


def test_submit_refuses_a_partition_other_than_teaching(tmp_path):
    f = job(tmp_path)
    for opts in (("-J", "sa-x"), ("-J", "sa-x", "-p", "ICF-Free"), ("-J", "sa-x", "--partition=teaching"),
                 ("-J", "sa-x", "-pICF-Free"), ("-J", "sa-x", "-p")):
        r, ssh, _ = run(tmp_path, "submit.sh", f, *opts)
        assert r.returncode == 2 and ssh == [], opts
        assert "Teaching" in r.stderr


def test_submit_refuses_a_gpu_request_without_a_gpu_type(tmp_path):
    f = job(tmp_path)
    for opts in (("--gres=gpu:1",), ("--gres", "gpu:2"), ("--gres=gpu",), ("--gres=gpu:1,tmp:5"), ("--gpus=1",),
                 ("-G", "1")):
        opts = (opts,) if isinstance(opts, str) else opts
        r, ssh, _ = run(tmp_path, "submit.sh", f, "-p", "Teaching", "-J", "sa-x", *opts)
        assert r.returncode == 2 and ssh == [], opts
    for ok in ("--gres=gpu:nvidia_rtx_a6000:1", "--gres=gpu:h200_3g.71gb:1"):
        r, ssh, _ = run(tmp_path, "submit.sh", f, "-p", "Teaching", "-J", "sa-x", ok, ssh_out="5")
        assert r.returncode == 0, (ok, r.stderr)
        (tmp_path / "ssh.args").unlink()


def test_submit_passes_on_a_failing_sbatch_with_its_message(tmp_path):
    r, _, _ = run(tmp_path, "submit.sh", job(tmp_path), *GOOD, ssh_out="sbatch: error: no", ssh_rc=1)
    assert r.returncode == 1 and "sbatch: error: no" in r.stdout and "sbatch failed" in r.stderr


# ---------------------------------------------------------------- status.sh

def test_status_runs_the_read_only_check_through_one_ssh_with_the_script_on_stdin(tmp_path):
    r, ssh, _ = run(tmp_path, "status.sh", ssh_out="--- Teaching, not sa-:\n")
    assert r.returncode == 0, r.stderr
    assert ssh == [f"{PREFIX} SUMMARY=0 bash -s -- "]
    sent = (tmp_path / "ssh.in.0").read_text()
    assert "squeue -h -p Teaching" in sent and 'squeue -h -u "$USER"' in sent and "scontrol show node landonia11" in sent
    assert "--- sa-:" in sent and "--- the calling account's own, not sa-:" in sent
    assert sent.index("sacct") > sent.index('if [ -n "$ids" ]')            # sacct runs only when job ids were given


def test_status_prints_no_user_field_anywhere(tmp_path):
    run(tmp_path, "status.sh", "3765028", "3765029_2")
    sent = (tmp_path / "ssh.in.0").read_text()
    assert "%u" not in sent and "%U" not in sent and "%a" not in sent
    assert "sacct -j \"$ids\" -X -n -o JobID,JobName,State,Elapsed" in sent      # no User, Account or Group column
    assert 'squeue -h -j "$ids" -o "%i %j %t %M %R"' in sent
    assert (tmp_path / "ssh.args").read_text().strip() == f"{PREFIX} SUMMARY=0 bash -s -- 3765028,3765029_2"


def test_status_summary_shows_the_other_users_jobs_as_counts_only(tmp_path):
    r, ssh, _ = run(tmp_path, "status.sh", "--summary", "3765028")
    assert ssh == [f"{PREFIX} SUMMARY=1 bash -s -- 3765028"]
    sent = (tmp_path / "ssh.in.0").read_text()
    assert "grep -vc '^sa-'" in sent                                    # counts of other jobs, not their lines


def test_status_refuses_anything_that_is_not_a_job_id(tmp_path):
    for bad in ("12;rm", "$(x)", "abc", "12 13", ""):
        r, ssh, _ = run(tmp_path, "status.sh", bad)
        assert r.returncode == 2 and ssh == [], bad


# ---------------------------------------------------------------- all of them

def test_no_script_deletes_files_or_cancels_jobs_and_all_parse():
    for f in sorted(SCRIPTS.glob("*.sh")):
        text = f.read_text()
        assert subprocess.run(["bash", "-n", str(f)]).returncode == 0, f.name
        for banned in ("scancel", "--delete", "rm -", " rm ", "scontrol update", "scontrol requeue", "shred"):
            assert banned not in text, (f.name, banned)
        for private in ("/home/", "/Users/", "@inf.ed", "ed.ac.uk"):          # no home path or real host in the repo
            assert private not in text, (f.name, private)
    assert {f.name for f in SCRIPTS.glob("*.sh")} == {"common.sh", "pull_confirm.sh", "remote.sh", "status.sh", "submit.sh", "sync.sh"}
