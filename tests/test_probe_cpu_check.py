import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from probe_cpu_check import check  # noqa: E402


def make(tmp_path, rolls, scores):
    (tmp_path / "rollout_scores.jsonl").write_text("".join(json.dumps(dict(kind="roll", gstep=0, uid=f"u{i}", **r)) + "\n" for i, r in enumerate(rolls)))
    d = tmp_path / "rescored"
    d.mkdir()
    with gzip.open(d / "score_V1_000.jsonl.gz", "wt") as f:
        for i, s in enumerate(scores):
            f.write(json.dumps({"k_idx": i, "errors": 0, "timed_out": [], "unresolved": [], **s}) + "\n")
    return tmp_path


def test_clean_run_passes(tmp_path):
    rolls = [{"task_id": "a", "pc": True, "base": True, "status": "pass"}, {"task_id": "b", "pc": False, "base": None, "status": "fail"}]
    scores = [{"pc": True, "weak": True}, {"pc": False, "weak": False}]
    out = check(make(tmp_path, rolls, scores))
    assert out["passes"] and out["rolls"] == 2 and out["pc_flips"] == 0 and out["base_compared"] == 1


def test_timeout_and_flips_fail(tmp_path):
    rolls = [{"task_id": "a", "pc": False, "base": False, "status": "timeout", "scoring_error": True},
             {"task_id": "b", "pc": True, "base": True, "status": "pass"}]
    scores = [{"pc": True, "weak": True}, {"pc": False, "weak": True}]
    out = check(make(tmp_path, rolls, scores))
    assert not out["passes"]
    assert out["scoring_errors"] == 1 and out["unreliable_status"] == {"timeout": 1}
    assert out["pc_flips"] == 2 and out["base_flips"] == 1


def test_missing_rescore_fails(tmp_path):
    rolls = [{"task_id": "a", "pc": True, "base": True, "status": "pass"}, {"task_id": "b", "pc": True, "base": True, "status": "pass"}]
    out = check(make(tmp_path, rolls, [{"pc": True, "weak": True}]))
    assert out["missing_rescore"] == 1 and not out["passes"]
