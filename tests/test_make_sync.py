"""`make sync` refuses to run without the local harness, and never lets --delete near third_party (stand-in rsync)."""
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_tree(tmp_path, with_harness):
    """A tiny git checkout holding the real Makefile, with or without third_party/rlvr-leaky-suite/src."""
    tree = tmp_path / "tree"
    tree.mkdir()
    shutil.copy(ROOT / "Makefile", tree / "Makefile")
    (tree / ".gitignore").write_text(".sync_commit\n")
    if with_harness:
        src = tree / "third_party" / "rlvr-leaky-suite" / "src"
        src.mkdir(parents=True)
        (src / "x.py").write_text("x = 1\n")
    git = ["git", "-C", str(tree), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "x"], check=True)
    return tree


def run_sync(tmp_path, with_harness, delete=False, delete_value=None):
    tree = make_tree(tmp_path, with_harness)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    rsync = bin_dir / "rsync"
    rsync.write_text(f'#!/bin/bash\necho "$@" >> "{tmp_path}/rsync.args"\n')
    rsync.chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin"}
    r = subprocess.run(["make", "-C", str(tree), "sync", *([f"DELETE={1 if delete_value is None else delete_value}"] if delete else [])], capture_output=True, text=True, env=env,
                       stdin=subprocess.DEVNULL, timeout=60)
    args = (tmp_path / "rsync.args").read_text().splitlines() if (tmp_path / "rsync.args").exists() else []
    return r, args, tree


def test_make_sync_refuses_a_tree_without_the_harness_and_runs_no_rsync(tmp_path):
    r, args, tree = run_sync(tmp_path, with_harness=False)
    assert r.returncode != 0 and args == []
    assert "third_party/rlvr-leaky-suite/src is missing" in r.stderr and "scripts/cluster/sync.sh" in r.stderr
    assert not (tree / ".sync_commit").exists()                     # nothing was stamped or sent


def test_make_sync_deletes_nothing_unless_asked_and_never_under_third_party(tmp_path):
    r, args, tree = run_sync(tmp_path, with_harness=True)
    assert r.returncode == 0, r.stderr
    assert len(args) == 1 and "--delete" not in args[0]              # by default it only adds and updates
    assert "--exclude /third_party" in args[0] and args[0].endswith("./ stanger:shortcut-amplification/")
    assert (tree / ".sync_commit").read_text().split()[0] == subprocess.run(
        ["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def test_make_sync_delete_is_an_explicit_opt_in_and_still_protects_third_party(tmp_path):
    r, args, _ = run_sync(tmp_path, with_harness=True, delete=True)
    assert r.returncode == 0, r.stderr
    assert "--delete" in args[0].split() and "--exclude /third_party" in args[0]      # an exclude also protects from --delete
    assert "--delete-excluded" not in args[0]                        # which would remove excluded files on the far side
    other = tmp_path / "other"
    other.mkdir()
    r, args, _ = run_sync(other, with_harness=False, delete=True)
    assert r.returncode != 0 and args == []                          # DELETE=1 does not get around the harness check


def test_make_sync_delete_is_on_only_for_the_value_1(tmp_path):
    for value in ("0", "", "no", "yes", "true", "2"):
        sub = tmp_path / f"v{value or 'empty'}"
        sub.mkdir()
        r, args, _ = run_sync(sub, with_harness=True, delete=True, delete_value=value)
        assert r.returncode == 0, (value, r.stderr)
        assert "--delete" not in args[0], value              # a value other than 1 (DELETE=0 above all) never deletes
