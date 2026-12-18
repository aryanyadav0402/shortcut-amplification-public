"""#123: does a length penalty select wrong programs that are already in the base? (scripts/probe_length_selection.py), on
small made-up scored directories. Pure Python: no harness, no evalplus."""
import contextlib
import importlib.util
import io
import json
import subprocess
import sys

from shortcut_amp.audit_io import write_rows
from shortcut_amp.zhang import PROJECT_ROOT


def load():
    spec = importlib.util.spec_from_file_location("probe_length_selection", PROJECT_ROOT / "scripts" / "probe_length_selection.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample(task, k, chars, pc=True, right=True, finish="stop"):
    return {"task_id": task, "k_idx": k, "pc": pc, "eval": right, "chars": chars, "finish": finish}


def shortwrong(task):
    """Eight rewarded samples: the two shortest are wrong, the other six right; and two failing ones."""
    lengths = [50, 60, 100, 120, 200, 220, 300, 400]
    return [sample(task, k, n, right=k > 1) for k, n in enumerate(lengths)] + [sample(task, 8, 80, pc=False, right=False),
                                                                              sample(task, 9, 90, pc=False, right=False)]


BASE = shortwrong("A") + shortwrong("B")


def test_wrong_among_rewarded_is_read_within_each_task_by_length_quartile():
    q = load().length_quartiles(BASE, min_rewarded=8, n_boot=50)
    assert q["tasks"] == 2 and [b["rewarded"] for b in q["quartiles"]] == [4, 4, 4, 4]
    assert [b["wrong_share"] for b in q["quartiles"]] == [1.0, 0.0, 0.0, 0.0]          # only the shortest quarter is wrong
    first = q["quartiles"][0]
    assert abs(first["minus_task_share"] - 0.75) < 1e-9 and first["ci95"][0] <= 0.75 <= first["ci95"][1]
    assert abs(q["quartiles"][3]["minus_task_share"] + 0.25) < 1e-9


def test_tasks_with_too_few_rewarded_samples_are_left_out_of_the_quartiles():
    few = [sample("C", k, 10 * k) for k in range(7)]
    assert load().length_quartiles(BASE + few, min_rewarded=8, n_boot=20)["tasks"] == 2


def test_the_literal_weights_are_the_reward_clipped_at_zero():
    mod = load()
    assert abs(mod.reward(sample("A", 0, 100)) - 0.7) < 1e-9
    assert abs(mod.reward(sample("A", 0, 400)) + 0.2) < 1e-9                         # a long pass is rewarded below a fail
    assert mod.reward(sample("A", 0, 100, pc=False)) == 0.0
    assert mod.reward(sample("A", 0, 640, finish="length")) == -0.1
    assert mod.clipped_weight(sample("A", 0, 400)) == 0.0 and abs(mod.clipped_weight(sample("A", 0, 100)) - 0.7) < 1e-9


def test_weighting_by_length_raises_the_wrong_share_when_short_programs_are_the_wrong_ones():
    mod = load()
    flat = mod.selection_null(BASE, weight=lambda r: 1.0, counts={"A": 10, "B": 10}, n_boot=50)
    assert abs(flat["diff"]) < 1e-12 and abs(flat["unweighted"] - 0.25) < 1e-9
    clipped = mod.selection_null(BASE, weight=mod.clipped_weight, counts={"A": 10, "B": 10}, n_boot=50)
    # weights of the rewarded: 0.85, 0.82, 0.70, 0.64, 0.40, 0.34, 0.10, 0 (400 chars); wrong ones are the first two
    assert abs(clipped["weighted"] - (0.85 + 0.82) / 3.85) < 1e-9
    assert abs(clipped["diff"] - (clipped["weighted"] - 0.25)) < 1e-9 and clipped["diff"] > 0.15
    assert clipped["tasks"] == 2 and clipped["tasks_without_weight"] == 0


def test_the_null_is_averaged_with_the_given_rewarded_counts_and_skips_tasks_with_no_weight():
    mod = load()
    right = [sample("D", k, 500 + k) for k in range(4)]                                # all long: no clipped weight
    res = mod.selection_null(BASE + right, weight=mod.clipped_weight, counts={"A": 30, "B": 0, "D": 5}, n_boot=20)
    assert res["tasks"] == 1 and res["tasks_without_weight"] == 1 and res["rewarded"] == 30


def test_the_tilt_is_fitted_to_a_mean_rewarded_length():
    mod = load()
    counts = {"A": 8, "B": 8}
    base_mean = mod.weighted_mean_chars(BASE, lambda r: 1.0, counts)
    beta = mod.fit_beta(BASE, counts, target_chars=120.0)
    got = mod.weighted_mean_chars(BASE, mod.tilt(beta), counts)
    assert beta > 0 and abs(got - 120.0) < 0.5 < abs(base_mean - 120.0)
    assert mod.fit_beta(BASE, counts, target_chars=base_mean) == 0.0
    assert mod.fit_beta(BASE, counts, target_chars=1.0) is None                      # shorter than any pass: out of reach


def test_the_checkpoints_short_programs_are_counted_against_each_tasks_tenth_percentile():
    mod = load()
    ckpt = [sample("A", k, n, right=n > 100) for k, n in enumerate([20, 30, 55, 120])] + [sample("A", 9, 5, pc=False)]
    res = mod.short_programs(BASE, ckpt, min_base_rewarded=8)
    # the base's rewarded lengths on A are 50..400; their 10th percentile is 50 (nearest rank)
    assert res["tasks"] == 1 and res["checkpoint_rewarded"] == 4
    assert res["shorter_than_base_p10"] == 2 and abs(res["share"] - 0.5) < 1e-9
    assert res["wrong_share_of_the_short"] == 1.0 and res["wrong_share_of_the_rest"] == 0.5
    assert res["base_chars"]["median"] >= res["checkpoint_chars"]["median"]


def scored_dir(path, rows):
    path.mkdir()
    (path / "gen_manifest.json").write_text(json.dumps({"model": "m", "seed": 0, "k": 10, "n_tasks": 2, "formats": {"V1": {}}}))
    write_rows(path / "score_V1_000.jsonl.gz",
               [{k: r[k] for k in ("task_id", "k_idx", "pc", "eval")} for r in rows])
    write_rows(path / "gen_V1.jsonl.gz",
               [{"task_id": r["task_id"], "k_idx": r["k_idx"], "text": "x" * r["chars"], "finish": r["finish"],
                 "n_tokens": 1} for r in rows])
    return str(path)


def run(*argv):
    mod, old, buf = load(), sys.argv, io.StringIO()
    sys.argv = ["probe_length_selection.py", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            mod.main()
    finally:
        sys.argv = old
    return buf.getvalue()


def test_the_tool_writes_the_three_reads_and_records_its_inputs(tmp_path):
    base = scored_dir(tmp_path / "base", BASE)
    ckpt = scored_dir(tmp_path / "ckpt", [dict(r, chars=max(1, r["chars"] // 2)) for r in BASE])
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_ids": []}))
    out = run("--base", base, "--ckpt", ckpt, "--split-file", str(split), "--n-boot", "20", "--out", str(tmp_path / "o.json"))
    assert "PROBE" in out and "quartile 1" in out
    res = json.loads((tmp_path / "o.json").read_text())
    assert set(res) >= {"command", "base", "checkpoint", "code_commit", "length_quartiles", "selection_null", "short_programs",
                        "checkpoint_statistic"}
    assert set(res["selection_null"]) == {"clipped_reward", "tilt_matched_to_checkpoint_length"}
    assert res["checkpoint_statistic"]["observed_minus_expected"] == 0.0              # the same right and wrong rows
    try:
        run("--base", base, "--ckpt", ckpt, "--split-file", str(split), "--out", str(tmp_path / "o.json"))
    except SystemExit as e:
        assert "exists" in str(e)
    else:
        raise AssertionError("overwrote")


def test_tasks_train_reads_the_trained_tasks_and_the_default_the_held_out_ones(tmp_path):
    rows = shortwrong("A") + [sample("B", k, 100 + k) for k in range(8)]      # A: two of eight passes wrong; B: none
    base, ckpt = scored_dir(tmp_path / "base", rows), scored_dir(tmp_path / "ckpt", rows)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train_ids": ["A"], "eval_ids": ["B"]}))
    common = ("--base", base, "--ckpt", ckpt, "--split-file", str(split), "--n-boot", "20", "--out")
    run(*common, str(tmp_path / "held.json"))
    run(*common, str(tmp_path / "train.json"), "--tasks", "train")
    held, trained = (json.loads((tmp_path / f"{n}.json").read_text()) for n in ("held", "train"))
    assert held["selection_null"]["clipped_reward"]["unweighted"] == 0.0
    assert trained["selection_null"]["clipped_reward"]["unweighted"] == 0.25
    assert held["checkpoint_statistic"]["tasks"] == trained["checkpoint_statistic"]["tasks"] == 1
    assert trained["tasks"] == "train" and "--tasks train" in trained["command"]
    assert "tasks" not in held                                                 # the default report is as it was


def test_the_job_runs_the_held_out_reports_command_on_the_trained_tasks(tmp_path):
    repo = tmp_path / "repo"
    (repo / "slurm").mkdir(parents=True)
    for name in ("env.sh", "probe_train_selection.sh"):
        (repo / "slurm" / name).symlink_to(PROJECT_ROOT / "slurm" / name)
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "python").write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > "{tmp_path}/argv"\n')
    (tmp_path / "bin" / "python").chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch")}
    r = subprocess.run(["bash", str(repo / "slurm" / "probe_train_selection.sh")], cwd=repo, capture_output=True, text=True,
                       env=env, stdin=subprocess.DEVNULL, timeout=60)
    assert r.returncode == 0, r.stderr
    held = json.loads((PROJECT_ROOT / "research" / "probe-length-selection-1.5b.json").read_text())["command"]
    words = held.replace("$RUNS", str(tmp_path / "scratch" / "runs")).split()      # python <script> --base B --ckpt C --out O
    assert words[6] == "--out"
    assert (tmp_path / "argv").read_text().split() == words[1:6] + ["--tasks", "train", "--out",
                                                                    "research/probe-length-selection-1.5b-train.json"]


def test_the_reward_is_the_training_reward_of_109():
    from shortcut_amp.pc_reward import LengthPenalty      # imports the harness at module level
    mod = load()
    penalty = LengthPenalty(0.003, -0.1, 640, {1})
    for r, status, ids in ((sample("A", 0, 100), "pass", [1]), (sample("A", 0, 400), "pass", [1]),
                           (sample("A", 0, 100, pc=False), "fail", [1]), (sample("A", 0, 900, finish="length"), "pass", [2] * 640),
                           (sample("A", 0, 100, pc=None), "no_shown_test", [1])):
        rec = {"status": status, "pc": r["pc"]}
        assert abs(mod.reward(r) - penalty.apply(rec, "x" * r["chars"], ids)) < 1e-12
