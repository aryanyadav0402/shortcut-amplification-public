from shortcut_amp.checkpoints import latest_checkpoint


def _mk(root, step, complete=True):
    d = root / f"checkpoint-{step}"
    d.mkdir()
    if complete:
        (d / "trainer_state.json").write_text("{}")
        (d / "optimizer.pt").write_bytes(b"")
    return d


def test_missing_dir_is_none(tmp_path):
    assert latest_checkpoint(tmp_path / "nope") is None


def test_empty_dir_is_none(tmp_path):
    assert latest_checkpoint(tmp_path) is None


def test_highest_complete_wins_over_partial(tmp_path):
    _mk(tmp_path, 25)
    _mk(tmp_path, 50)
    _mk(tmp_path, 75, complete=False)  # preempted mid-save
    assert latest_checkpoint(tmp_path).endswith("checkpoint-50")


def test_numeric_not_lexicographic(tmp_path):
    _mk(tmp_path, 100)
    _mk(tmp_path, 25)
    assert latest_checkpoint(tmp_path).endswith("checkpoint-100")


def test_ignores_non_checkpoint_dirs(tmp_path):
    (tmp_path / "final").mkdir()
    (tmp_path / "checkpoint-x").mkdir()
    assert latest_checkpoint(tmp_path) is None
