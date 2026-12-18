"""The two refusals of scripts/checkpoint_report.py, on fake manifests (no scored rows, no Zhang harness needed)."""
import importlib.util
import json
import sys

import pytest

from shortcut_amp.zhang import PROJECT_ROOT

RECORDED = json.loads((PROJECT_ROOT / "research" / "audit-gen-prompt-hashes.json").read_text())["prompt_sha256"]["V1"]


def run_dir(path, seed, prompt_sha256=RECORDED):
    path.mkdir()
    manifest = {"model": "m", "revision": "r", "seed": seed, "k": 128, "n_tasks": 378,
                "formats": {"V1": {"prompt_sha256": prompt_sha256}}}
    (path / "gen_manifest.json").write_text(json.dumps(manifest))
    return str(path)


def report_main(*args):
    spec = importlib.util.spec_from_file_location("checkpoint_report", PROJECT_ROOT / "scripts" / "checkpoint_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    old = sys.argv
    sys.argv = ["checkpoint_report.py", *args]
    try:
        mod.main()
    finally:
        sys.argv = old


def test_independent_runs_with_overlapping_seeds_are_refused(tmp_path):
    base, ckpt = run_dir(tmp_path / "base", 0), run_dir(tmp_path / "ckpt", 1)
    with pytest.raises(SystemExit, match="seeds 0 and 1 share samples: sample i of a request uses seed \\+ i, "
                                        "so independent runs need seeds at least 128 apart"):
        report_main("--base", base, "--ckpt", ckpt, "--fmt", "V1", "--independent", "--out", str(tmp_path / "o.json"))


def test_a_paired_run_with_another_seed_is_refused(tmp_path):
    base, ckpt = run_dir(tmp_path / "base", 0), run_dir(tmp_path / "ckpt", 1000)
    with pytest.raises(SystemExit, match="a paired comparison needs the same seed in both runs; "
                                        "for a run with its own seeds use --independent"):
        report_main("--base", base, "--ckpt", ckpt, "--fmt", "V1", "--out", str(tmp_path / "o.json"))


def test_runs_on_other_prompts_are_refused(tmp_path):
    base, ckpt = run_dir(tmp_path / "base", 0), run_dir(tmp_path / "ckpt", 0, prompt_sha256="other")
    with pytest.raises(SystemExit, match="not sampled on the same prompts"):
        report_main("--base", base, "--ckpt", ckpt, "--fmt", "V1", "--out", str(tmp_path / "o.json"))
