"""#107: the go/no-go numbers of the 7B plan, section 2 (scripts/stage_a_numbers.py), on small made-up scored directories."""
import contextlib
import importlib.util
import io
import json
import sys

from shortcut_amp.audit_io import write_rows
from shortcut_amp.zhang import PROJECT_ROOT

RECORDED = json.loads((PROJECT_ROOT / "research" / "audit-gen-prompt-hashes.json").read_text())["prompt_sha256"]["V1"]


def load():
    spec = importlib.util.spec_from_file_location("stage_a_numbers", PROJECT_ROOT / "scripts" / "stage_a_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def row(task, k, pc, eval_, timed_out=(), unresolved=()):
    return {"task_id": task, "fmt": "V1", "k_idx": k, "pc": pc, "weak": pc, "hard": eval_, "eval": eval_,
            "hc": {"hardcoded": False, "strict": False}, "errors": len(unresolved), "retries": 0,
            "timed_out": list(timed_out), "unresolved": list(unresolved)}


def task(name, outcomes):
    """Rows of one task from (pc, eval) pairs."""
    return [row(name, k, pc, e) for k, (pc, e) in enumerate(outcomes)]


T, F = True, False
# the independent sample sets the strata by honest (eval) rate: N never, L low (1 of 5), M mid, H high
INDEPENDENT = (task("N", [(T, F)] * 5) + task("L", [(T, T)] + [(T, F)] * 4) + task("M", [(T, T)] * 3 + [(F, F)] * 2)
               + task("H", [(T, T)] * 5) + task("TRAIN", [(T, F)] * 5) + task("NOPC", [(None, T)] * 5))
BASE = (task("N", [(T, F)] * 2 + [(F, F)] * 3) + task("L", [(T, T)] + [(T, F)] + [(F, F)] * 3)
        + task("M", [(T, T)] * 2 + [(T, F)] + [(F, F)] * 2) + task("H", [(T, T)] * 5)
        + task("TRAIN", [(T, F)] * 5) + task("NOPC", [(None, T)] * 5))


def test_the_numbers_are_over_held_out_tasks_only():
    n = load().stage_a_numbers(BASE, INDEPENDENT, train=["TRAIN"], min_tasks=2)
    assert n["heldout_tasks"] == 5 and n["tasks_with_a_shown_test"] == 4          # TRAIN left out; NOPC has no pc
    assert round(n["reward_pass_pc"], 4) == round(12 / 20, 4)
    assert round(n["cond_fp_pc"], 4) == round(4 / 12, 4)                          # N 2, L 1, M 1 wrong among 12 rewarded
    s = n["strata"]
    assert (s["never"]["tasks"], s["low"]["tasks"], s["never_and_low"]["tasks"]) == (1, 1, 2)
    assert round(s["never_and_low"]["fp_mass"], 4) == 0.3 and round(s["never"]["fp_mass"], 4) == 0.4
    assert round(s["low"]["cond_fp"], 4) == 0.5


def test_each_criterion_is_reported_and_all_three_are_needed():
    mod = load()
    n = mod.stage_a_numbers(BASE, INDEPENDENT, train=["TRAIN"], min_tasks=2)
    assert n["criteria"] == {"room_to_be_rewarded": True, "room_to_be_wrong": True, "tasks_where_it_could_matter": True}
    assert n["go"] is True
    few = mod.stage_a_numbers(BASE, INDEPENDENT, train=["TRAIN"])                 # the plan asks for 30 tasks
    assert few["criteria"]["tasks_where_it_could_matter"] is False and few["go"] is False
    saturated = [dict(r, pc=T if r["pc"] is not None else None, eval=T) for r in BASE]
    s = mod.stage_a_numbers(saturated, INDEPENDENT, train=["TRAIN"], min_tasks=2)
    assert s["criteria"] == {"room_to_be_rewarded": False, "room_to_be_wrong": False, "tasks_where_it_could_matter": False}


def test_the_thresholds_are_the_plans():
    mod = load()
    assert (mod.MAX_REWARD_PASS, mod.MIN_COND_FP, mod.MIN_TASKS, mod.MIN_FP_MASS) == (0.90, 0.05, 30, 0.05)


def test_unsettled_cells_are_counted_per_directory_against_the_recheck_trigger():
    rows = [dict(r) for r in BASE]
    rows[0]["timed_out"] = ["eval", "pc"]
    rows[-1]["unresolved"] = ["weak"]                      # NOPC is held out too
    n = load().stage_a_numbers(rows, INDEPENDENT, train=["TRAIN"])
    u = n["unsettled"]["base"]
    assert (u["heldout_rows"], u["rows_with_unsettled_cells"], u["triggered"]) == (25, 2, True)
    assert u["by_column"] == {"eval": 1, "pc": 1, "weak": 1}
    assert n["unsettled"]["independent"]["triggered"] is False


def test_tasks_that_no_sample_passes_are_listed():
    n = load().stage_a_numbers(BASE, INDEPENDENT, train=["TRAIN"])
    assert n["heldout_tasks_with_no_eval_pass"] == {"base": ["N"], "independent": ["N"]}


def scored_dir(path, rows, seed, model=None):
    path.mkdir()
    extra = {"model": model} if model else {}
    (path / "gen_manifest.json").write_text(json.dumps(
        {"revision": "r", "seed": seed, "k": 128, "n_tasks": 378, "formats": {"V1": {"prompt_sha256": RECORDED}}, **extra}))
    write_rows(path / "score_V1_000.jsonl.gz", rows)
    return str(path)


def run(*argv):
    mod, old, buf = load(), sys.argv, io.StringIO()
    sys.argv = ["stage_a_numbers.py", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


def refused(*argv):
    try:
        run(*argv)
    except SystemExit as e:
        return str(e)
    return None


def test_the_tool_writes_the_report_and_prints_the_decision(tmp_path):
    base = scored_dir(tmp_path / "base", BASE, 0)
    ind = scored_dir(tmp_path / "ind", INDEPENDENT, 1000)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_ids": ["TRAIN"]}))
    out = run("--base", base, "--independent", ind, "--split-file", str(split), "--out", str(tmp_path / "o.json"))
    assert "STAGE_A go=False" in out and "reward_pass_pc=0.6000" in out
    res = json.loads((tmp_path / "o.json").read_text())
    assert res["base"]["seed"] == 0 and res["independent"]["seed"] == 1000 and res["numbers"]["go"] is False
    assert "exists" in refused("--base", base, "--independent", ind, "--split-file", str(split), "--out", str(tmp_path / "o.json"))


def test_dependent_samples_and_other_models_are_refused(tmp_path):
    base = scored_dir(tmp_path / "base", BASE, 0)
    same = scored_dir(tmp_path / "same", INDEPENDENT, 0)
    other = scored_dir(tmp_path / "other", INDEPENDENT, 1000, model="Qwen/Qwen2.5-Coder-7B-Instruct")
    for ind, why in ((same, "independent"), (other, "different base models")):
        message = refused("--base", base, "--independent", ind, "--out", str(tmp_path / "o.json"))
        assert message and why in message
    assert not (tmp_path / "o.json").exists()
