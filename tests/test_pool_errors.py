import importlib.util
import json
from pathlib import Path


def _script():
    spec = importlib.util.spec_from_file_location("pool_errors", Path(__file__).resolve().parents[1] / "scripts" / "pool_errors.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _run(runs, name, rolls):
    d = runs / name
    d.mkdir()
    (d / "rollout_scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rolls))


def _roll(step, **kw):
    return {"kind": "roll", "gstep": step, "task_id": "t", "uid": f"{step}-{kw.get('i', 0)}", **kw}


def test_it_counts_lost_rollouts_per_run_of_the_set_and_leaves_probes_and_other_seeds_out(tmp_path):
    s = _script()
    runs = tmp_path / "runs"
    runs.mkdir()
    _run(runs, "pilot_PC_lr3e-6_seed10_fp32_lp0.003_a6000",
         [_roll(0, status="fail"), _roll(0, status="lost", scoring_error=True, i=1), _roll(1, status="timeout", i=2)])
    _run(runs, "pilot_PC_lr3e-6_seed11_fp32_lp0.003_a6000", [_roll(0, status="pass"), _roll(1, status="fail")])
    _run(runs, "pilot_PC_lr3e-6_seed10_fp32_lp0.003_h200", [_roll(0, status="lost", scoring_error=True)])      # the other set
    _run(runs, "pilot_PC_lr3e-6_seed99_fp32_steps30_lp0.003_probe2cpu_a6000", [_roll(0, scoring_error=True)])     # a probe
    _run(runs, "pilot_PC_lr3e-6_seed3_fp32_lp0.003_a6000", [_roll(0, scoring_error=True)])                       # a pilot seed
    out = tmp_path / "pool.json"
    s.main(["--set", "a6000", "--runs-dir", str(runs), "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["set"] == "a6000" and r["total"] == {"runs": 2, "rolls": 5, "scoring_error": 1, "runs_with_scoring_error": 1}
    assert r["runs"]["pilot_PC_lr3e-6_seed10_fp32_lp0.003_a6000"] == {"rolls": 3, "scoring_error": 1,
                                                                      "unreliable_status": {"timeout": 1, "lost": 1}}
    assert r["runs"]["pilot_PC_lr3e-6_seed11_fp32_lp0.003_a6000"]["unreliable_status"] == {}
    assert r["command"].startswith("python scripts/pool_errors.py --set a6000")


def test_it_writes_once_and_needs_a_run(tmp_path):
    s = _script()
    runs = tmp_path / "runs"
    runs.mkdir()
    out = tmp_path / "pool.json"
    for argv in (["--set", "a6000", "--runs-dir", str(runs), "--out", str(out)],):
        try:
            s.main(argv)
            assert False
        except SystemExit as e:
            assert "no CONFIRM run directory" in str(e)
    _run(runs, "pilot_PC_lr3e-6_seed10_fp32_lp0.003_h200", [_roll(0, status="fail")])
    s.main(["--set", "h200", "--runs-dir", str(runs), "--out", str(out)])
    try:
        s.main(["--set", "h200", "--runs-dir", str(runs), "--out", str(out)])
        assert False
    except SystemExit as e:
        assert "refusing to overwrite" in str(e)
