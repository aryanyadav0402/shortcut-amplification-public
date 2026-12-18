import subprocess

import pytest

from shortcut_amp import zhang


def test_add_to_path_exposes_zhang_modules():
    zhang.add_to_path()
    from leaky.data import build_prompt

    prompt = build_prompt({"prompt": '"""\nWrite f.\nassert f(1) == 2\n"""'})
    assert prompt.startswith("Write a complete Python function")
    assert "assert f(1) == 2" in prompt


def test_pinned_commit_matches_checkout():
    try:
        head = subprocess.run(
            ["git", "-C", str(zhang.ZHANG_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        pytest.skip("not a git checkout (rsynced copy)")
    assert head == zhang.ZHANG_COMMIT


def test_missing_submodule_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(zhang, "ZHANG_SRC", tmp_path / "src")
    with pytest.raises(FileNotFoundError, match="git submodule update --init"):
        zhang.add_to_path()
