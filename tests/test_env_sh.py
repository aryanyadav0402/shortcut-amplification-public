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


def test_env_sh_bypasses_proxy_for_localhost(tmp_path):
    # compute nodes export http_proxy without no_proxy; localhost then goes to the cache (503)
    r = subprocess.run(
        ["bash", "-c", f"export SA_SCRATCH={tmp_path}/s http_proxy=http://proxy:3128; source {ENV_SH}; "
                       "echo no_proxy=$no_proxy; echo NO_PROXY=$NO_PROXY"],
        capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
    )
    assert r.returncode == 0, r.stderr
    for line in r.stdout.splitlines():
        hosts = line.split("=", 1)[1].split(",")
        assert {"localhost", "127.0.0.1", "0.0.0.0"} <= set(hosts), line


def test_env_sh_derives_master_port_from_job_id(tmp_path):
    # concurrent colocate jobs on one node all bound torch.distributed's default 29500 (EADDRINUSE)
    def port(job_id):
        r = subprocess.run(
            ["bash", "-c", f"export SA_SCRATCH={tmp_path}/s SLURM_JOB_ID={job_id}; source {ENV_SH}; echo $MASTER_PORT"],
            capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
        )
        assert r.returncode == 0, r.stderr
        return int(r.stdout.strip())
    a, b = port(3664689), port(3664690)
    assert a != b and 20000 <= a < 65536 and 20000 <= b < 65536


def _cvd_after_source(tmp_path, cvd, n_mig):
    # fake `nvidia-smi -L`: one parent GPU line plus n_mig MIG device lines
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    lines = ["GPU 0: NVIDIA H200 (UUID: GPU-x)"] + [
        f"  MIG 3g.71gb     Device  {i}: (UUID: MIG-{i})" for i in range(n_mig)]
    fake = bindir / "nvidia-smi"
    fake.write_text("#!/bin/bash\n" + "".join(f"echo '{line}'\n" for line in lines))
    fake.chmod(0o755)
    r = subprocess.run(
        ["bash", "-c", f"export SA_SCRATCH={tmp_path}/s CUDA_VISIBLE_DEVICES={cvd}; source {ENV_SH}; "
                       "echo CVD=[${CUDA_VISIBLE_DEVICES-UNSET}]"],
        capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": f"{bindir}:/usr/bin:/bin"},
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.strip().splitlines()[-1], r.stderr


def test_env_sh_drops_mig_uuid_when_only_one_slice_is_visible(tmp_path):
    # vLLM 0.23.0 does int() on CUDA_VISIBLE_DEVICES and crashes on Slurm's MIG-<uuid> value
    out, _ = _cvd_after_source(tmp_path, "MIG-abc", 1)
    assert out == "CVD=[UNSET]"


def test_env_sh_keeps_mig_uuid_when_several_slices_are_visible(tmp_path):
    # without cgroup isolation, unsetting could land the job on someone else's slice
    out, err = _cvd_after_source(tmp_path, "MIG-abc", 2)
    assert out == "CVD=[MIG-abc]"
    assert "not unsetting" in err


def test_env_sh_leaves_integer_device_ids_alone(tmp_path):
    out, _ = _cvd_after_source(tmp_path, "0,1", 1)
    assert out == "CVD=[0,1]"


def _tmp_after_source(tmp_path, free_kb, extra_env="", min_kb=None, mine_kb=None):
    """Source env.sh with a stand-in `df` that reports `free_kb` free in /tmp (or garbage if it is a string), and
    `mine_kb` for any path containing "mine" (a TMPDIR the caller set)."""
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    fake = bindir / "df"
    mine = free_kb if mine_kb is None else mine_kb
    fake.write_text("#!/bin/bash\necho 'Filesystem 1024-blocks Used Available Capacity Mounted'\n"
                    f'case "$*" in *mine*) echo "tmpfs 100 1 {mine} 1% /m" ;; *) echo "tmpfs 100 1 {free_kb} 1% /tmp" ;; esac\n')
    fake.chmod(0o755)
    exports = f"export SA_SCRATCH={tmp_path}/s {extra_env} " + (f"SA_TMP_MIN_KB={min_kb}" if min_kb else "")
    r = subprocess.run(
        ["bash", "-c", f"{exports}; source {ENV_SH}; echo TMPDIR=[${{TMPDIR-UNSET}}] TEMP=[${{TEMP-UNSET}}] TMP=[${{TMP-UNSET}}] "
                       "TORCH=[$TORCHINDUCTOR_CACHE_DIR]"],
        capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": f"{bindir}:/usr/bin:/bin"},
    )
    assert r.returncode == 0, r.stderr
    return r.stdout.strip().splitlines()[-1]


def test_env_sh_moves_temporary_files_to_the_scratch_when_tmp_is_nearly_full(tmp_path):
    out = _tmp_after_source(tmp_path, free_kb=50000)                      # 50 MB free: Triton could not compile in that
    s = tmp_path / "s"
    assert out == f"TMPDIR=[{s}/tmp] TEMP=[{s}/tmp] TMP=[{s}/tmp] TORCH=[{s}/cache/torchinductor]"
    assert (s / "tmp").is_dir() and (s / "cache" / "torchinductor").is_dir()            # both directories exist


def test_env_sh_leaves_tmp_alone_while_it_has_room_but_always_caches_on_the_scratch(tmp_path):
    out = _tmp_after_source(tmp_path, free_kb=200 * 1024 * 1024)          # 200 GB free
    s = tmp_path / "s"
    assert out == f"TMPDIR=[UNSET] TEMP=[UNSET] TMP=[UNSET] TORCH=[{s}/cache/torchinductor]"
    assert (s / "cache" / "torchinductor").is_dir() and not (s / "tmp").exists()


def test_env_sh_keeps_a_tmpdir_the_caller_set_while_it_has_room_even_when_tmp_is_full(tmp_path):
    out = _tmp_after_source(tmp_path, free_kb=1, extra_env=f"TMPDIR={tmp_path}/mine", mine_kb=200 * 1024 * 1024)
    s = tmp_path / "s"
    assert out == f"TMPDIR=[{tmp_path}/mine] TEMP=[UNSET] TMP=[UNSET] TORCH=[{s}/cache/torchinductor]"
    assert not (s / "tmp").exists()


def test_env_sh_moves_off_a_tmpdir_the_caller_set_when_that_one_is_nearly_full(tmp_path):
    # a scheduler may set TMPDIR for every job; the guard must work exactly there
    out = _tmp_after_source(tmp_path, free_kb=200 * 1024 * 1024, extra_env=f"TMPDIR={tmp_path}/mine", mine_kb=50000)
    s = tmp_path / "s"
    assert out == f"TMPDIR=[{s}/tmp] TEMP=[{s}/tmp] TMP=[{s}/tmp] TORCH=[{s}/cache/torchinductor]"
    assert (s / "tmp").is_dir()
    sub = tmp_path / "y"
    sub.mkdir()
    out = _tmp_after_source(sub, free_kb=200 * 1024 * 1024, extra_env=f"TMPDIR={sub}/mine", mine_kb="n/a")   # unreadable
    assert f"TMPDIR=[{sub}/s/tmp]" in out


def test_env_sh_keeps_a_torchinductor_cache_dir_the_caller_set(tmp_path):
    out = _tmp_after_source(tmp_path, free_kb=200 * 1024 * 1024, extra_env=f"TORCHINDUCTOR_CACHE_DIR={tmp_path}/ind")
    assert f"TORCH=[{tmp_path}/ind]" in out and (tmp_path / "ind").is_dir()


def test_env_sh_threshold_can_force_the_scratch_and_unreadable_free_space_counts_as_full(tmp_path):
    s = tmp_path / "s"
    out = _tmp_after_source(tmp_path, free_kb=200 * 1024 * 1024, min_kb=10 ** 12)    # a huge minimum: always the scratch
    assert f"TMPDIR=[{s}/tmp]" in out
    sub = tmp_path / "x"
    sub.mkdir()
    out = _tmp_after_source(sub, free_kb="n/a")                                       # df gives no number
    assert f"TMPDIR=[{sub}/s/tmp]" in out


def test_env_sh_survives_a_failing_df_under_set_e_and_pipefail(tmp_path):
    # many job scripts source env.sh after `set -eo pipefail`; df failing (a TMPDIR that does not exist) must not end them
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "df"
    fake.write_text("#!/bin/bash\necho 'df: no such directory' >&2\nexit 1\n")
    fake.chmod(0o755)
    r = subprocess.run(
        ["bash", "-c", f"set -eo pipefail; export SA_SCRATCH={tmp_path}/s TMPDIR={tmp_path}/does-not-exist; source {ENV_SH}; "
                       "echo SURVIVED TMPDIR=$TMPDIR"],
        capture_output=True, text=True, env={"HOME": str(tmp_path), "PATH": f"{bindir}:/usr/bin:/bin"},
    )
    assert r.returncode == 0, r.stderr
    assert f"SURVIVED TMPDIR={tmp_path}/s/tmp" in r.stdout            # unreadable counts as full: the scratch is used
