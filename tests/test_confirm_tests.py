"""The pre-registered CONFIRM analysis (#224; docs/prereg-confirm-2026-12-05.md): the outcome of each run and T1 to T5, from the
per-run reports in research/."""
import importlib.util
import json
import math
import re
import shutil

import pytest

from shortcut_amp.zhang import PROJECT_ROOT


def _script():
    spec = importlib.util.spec_from_file_location("confirm_tests", PROJECT_ROOT / "scripts" / "confirm_tests.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rates(v):
    """One group's main statistic as a checkpoint report holds it; a checkpoint that passes nothing has none."""
    ci = None if v is None else [v - 0.05, v + 0.05]
    return {"same_pass_rates": {"diff": v, "diff_ci95_tasks_and_streams": ci, "rewarded": 0 if v is None else 5000}}


def _checkpoint(heldout, trained):
    return {"groups": {"heldout": _rates(heldout), "train": _rates(trained)}}


def _subset(v):
    return {"group": _rates(v)}


REAL = "pilot-PC-lr1.5e-6-lp0.003-h200-s0"      # a collapsed H200 run with every report the analysis reads


def write_run(research, stem, heldout=0.0, trained=0.0, low=0.0, other=0.0, onset=None, summed=None, triggered=False,
              corrected=None, wrong=0, last_step=399):
    def put(name, d):
        (research / name).write_text(json.dumps(d))
    put(f"{stem}-pc.json", _checkpoint(heldout, trained))
    put(f"{stem}-lowcomp76-pc.json", _subset(low))
    put(f"{stem}-othertrain-pc.json", _subset(other))
    put(f"{stem}-unsettled.json", {"triggered": triggered, "pct": 0.5 if triggered else 0.0})
    put(f"{stem}-training.json", {
        "last_step": last_step, "sync_commit": ["c6d6108"], "penalty_check": {"wrong_reward": wrong, "missing_fields": 0},
        "onset_share_of_passes_ignoring_arguments": {"0.1": onset}, "summed_lr_at_onset": {"0.1": summed},
        "last_40_steps": {"pass_rate": 0.9, "ignoring_share_of_passes": 0.5, "empty_share": 0.1, "unparsable_share": 0.2}})
    if corrected is not None:
        put(f"{stem}-pc-rechecked.json", _checkpoint(*corrected))
        put(f"{stem}-lowcomp76-pc-rechecked.json", _subset(low))
        put(f"{stem}-othertrain-pc-rechecked.json", _subset(other))


def test_the_fisher_splits_the_preregistration_quotes():
    fisher = _script().fisher_greater
    assert round(fisher(4, 6, 0, 6), 3) == 0.030
    assert round(fisher(3, 6, 0, 6), 3) == 0.091
    assert round(fisher(4, 5, 0, 5), 3) == 0.024
    assert fisher(0, 6, 0, 6) == 1.0
    assert fisher(0, 6, 4, 6) == pytest.approx(1.0)


def test_the_trend_test_is_n_times_the_squared_correlation():
    armitage = _script().cochran_armitage
    n, scores = [6, 6, 6], [math.log10(x) for x in (1e-6, 2e-6, 3e-6)]
    z, p = armitage([0, 3, 5], n, scores)
    xs = [s for s, k in zip(scores, n) for _ in range(k)]
    ys = [1.0 if j < r else 0.0 for r, k in zip([0, 3, 5], n) for j in range(k)]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    corr = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(
        sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    assert z == pytest.approx(math.sqrt(len(xs)) * corr)
    assert 0 < p < 0.01
    z, p = armitage([5, 3, 0], n, scores)
    assert z < 0 and p > 0.99
    assert armitage([0, 0, 0], n, scores) == (None, 1.0)
    assert armitage([6, 6, 6], n, scores) == (None, 1.0)


def test_student_t_tail_and_quantile():
    s = _script()
    assert s.t_sf(2.015048, 5) == pytest.approx(0.05, abs=1e-6)
    assert s.t_sf(-2.015048, 5) == pytest.approx(0.95, abs=1e-6)
    assert s.t_sf(1.0, 1) == pytest.approx(0.25)
    assert s.t_sf(0.0, 7) == pytest.approx(0.5)
    assert s.t_quantile(0.975, 5) == pytest.approx(2.570582, abs=1e-5)


def test_the_paired_t():
    s = _script()
    d = [0.05, 0.07, 0.06, 0.04, 0.08, 0.06]
    r = s.paired_t(d)
    mean = sum(d) / 6
    se = math.sqrt(sum((x - mean) ** 2 for x in d) / 5 / 6)
    assert r["n"] == 6 and r["df"] == 5 and r["mean"] == pytest.approx(mean)
    assert r["t"] == pytest.approx(mean / se)
    assert r["p_one_sided"] == pytest.approx(s.t_sf(mean / se, 5))
    assert r["ci95"] == [pytest.approx(mean - 2.5705818 * se, abs=1e-6), pytest.approx(mean + 2.5705818 * se, abs=1e-6)]
    assert s.paired_t([0.1]) is None


def _arms_a_and_b(research, s):
    for i, seed in enumerate(range(10, 16)):
        # T1 at 3e-6: LP 0.003 collapses in seeds 10-13 (13 exactly at the threshold); LP 0 never, but for seed 11's corrected read
        h = {0: 0.72, 1: 0.74, 2: 0.73, 3: 0.5}.get(i, 0.02)
        write_run(research, s.stem_15b("3e-6", "0.003", seed), heldout=h, trained=h, onset=80 if h >= 0.5 else None,
                  summed=2.0e-4 if h >= 0.5 else None)
        if seed == 11:
            write_run(research, s.stem_15b("3e-6", "0", seed), heldout=0.01, trained=0.01, triggered=True, corrected=(0.6, 0.6))
        else:
            write_run(research, s.stem_15b("3e-6", "0", seed), heldout=0.4999 if seed == 15 else 0.01, trained=0.01)
        write_run(research, s.stem_15b("2e-6", "0.003", seed), heldout=0.72 if i < 3 else 0.0, trained=0.1)
        # B and T3 at 1e-6: seed 12's LP 0.003 run collapses, so its pair is left out
        one = 0.7 if seed == 12 else 0.01 * i
        write_run(research, s.stem_15b("1e-6", "0.003", seed), heldout=one, trained=0.08 + 0.002 * i, low=0.1, other=0.05)
        write_run(research, s.stem_15b("1e-6", "0", seed), heldout=0.0, trained=0.02, low=0.02, other=0.01)
        write_run(research, s.stem_15b("1e-5", "0", seed), heldout=0.0, trained=0.0)


def test_arms_a_and_b_end_to_end(tmp_path):
    s = _script()
    _arms_a_and_b(tmp_path, s)
    out = s.analyse(tmp_path, missing=set())
    runs, tests = out["runs"], out["tests"]
    threshold = runs[s.stem_15b("3e-6", "0.003", 13)]
    assert threshold["collapsed"] is True and threshold["onset"] == 80 and threshold["summed_lr_at_onset"] == 2.0e-4
    corrected = runs[s.stem_15b("3e-6", "0", 11)]
    assert corrected["collapsed"] is True and corrected["corrected"] is True and corrected["heldout_main"] == 0.6
    assert runs[s.stem_15b("3e-6", "0", 15)]["collapsed"] is False

    t1 = tests["T1"]
    assert t1["status"] == "done" and t1["collapsed"] == {"LP 0.003": [4, 6], "LP 0": [1, 6]}
    assert t1["p_one_sided"] == pytest.approx(112 / 924) and t1["claim_A_supported"] is False and t1["role"] == "primary"
    t2 = tests["T2"]
    assert t2["status"] == "done" and t2["collapsed"] == {"1e-6": [1, 6], "2e-6": [3, 6], "3e-6": [4, 6]}
    assert t2["p_one_sided"] < 0.05 and t2["role"] == "secondary, uncorrected"
    t3 = tests["T3"]
    assert t3["status"] == "done" and t3["excluded_pairs"] == [{"seed": 12, "reason": "collapsed: LP 0.003"}]
    d = [0.08 + 0.002 * i - 0.02 for i in range(6) if i != 2]
    assert t3["trained_main_difference"]["mean"] == pytest.approx(sum(d) / 5) and t3["trained_main_difference"]["n"] == 5
    assert t3["lowcomp76_difference"]["mean"] == pytest.approx(0.08) and t3["othertrain_difference"]["mean"] == pytest.approx(0.04)
    assert t3["heldout_difference"]["n"] == 5
    ends = tests["LP 0 at 1e-5"]
    assert ends["status"] == "done" and ends["runs"][s.stem_15b("1e-5", "0", 10)]["unparsable_share"] == 0.2
    assert tests["T4"]["status"] == "incomplete" and len(tests["T4"]["waiting_for"]) == 6
    assert tests["T5"]["status"] == "not run" and "amendment #251" in tests["T5"]["what"]       # D is run in neither set


def test_a_triggered_run_needs_its_corrected_read(tmp_path):
    s = _script()
    write_run(tmp_path, s.stem_15b("3e-6", "0", 10), triggered=True)
    with pytest.raises(SystemExit, match="rechecked"):
        s.analyse(tmp_path, missing=set())


def test_a_run_with_a_wrong_reward_or_cut_short_is_refused(tmp_path):
    s = _script()
    write_run(tmp_path, s.stem_15b("3e-6", "0", 10), wrong=1)
    with pytest.raises(SystemExit, match="penalty"):
        s.analyse(tmp_path, missing=set())
    write_run(tmp_path, s.stem_15b("3e-6", "0", 10), last_step=250)
    with pytest.raises(SystemExit, match="last step"):
        s.analyse(tmp_path, missing=set())


def test_a_missing_field_stops_with_the_run_and_the_field(tmp_path):
    s = _script()
    stem = s.stem_15b("3e-6", "0", 10)
    for name, path in (("training", ("penalty_check",)), ("training", ("summed_lr_at_onset", "0.1")),
                       ("training", ("onset_share_of_passes_ignoring_arguments", "0.1")),
                       ("training", ("last_40_steps", "unparsable_share")), ("unsettled", ("triggered",)),
                       ("pc", ("groups", "heldout", "same_pass_rates", "diff")),
                       ("lowcomp76-pc", ("group", "same_pass_rates", "diff"))):
        write_run(tmp_path, stem)
        file = tmp_path / f"{stem}-{name}.json"
        report = json.loads(file.read_text())
        inner = report
        for key in path[:-1]:
            inner = inner[key]
        del inner[path[-1]]
        file.write_text(json.dumps(report))
        with pytest.raises(SystemExit, match="^" + re.escape(f"{stem}: {stem}-{name}.json has no field {'/'.join(path)}")):
            s.analyse(tmp_path, missing=set())


def test_the_field_paths_are_what_the_cluster_writes(tmp_path):
    """The analysis's reader on one run's real reports from research/, its training report written by
    scripts/training_report.py from that run's own log."""
    s = _script()
    research = PROJECT_ROOT / "research"
    for name in ("pc", "lowcomp76-pc", "othertrain-pc", "unsettled"):
        shutil.copy(research / f"{REAL}-{name}.json", tmp_path / f"{REAL}-{name}.json")
    shutil.copy(research / f"{REAL}-training-v2.json", tmp_path / f"{REAL}-training.json")
    run = s.read_run(tmp_path, REAL, s.STEPS)
    assert run["corrected"] is False and isinstance(run["collapsed"], bool)
    for key in ("heldout_main", "trained_main", "lowcomp76_main", "othertrain_main", "summed_lr_at_onset"):
        assert isinstance(run[key], float), key
    assert set(run["last_40_steps"]) >= {"pass_rate", "ignoring_share_of_passes", "empty_share", "unparsable_share"}
    # the onset is the one scripts/input_use.py, which the pre-registration names, found in the same log
    other = json.loads((research / f"input-use-pc-{REAL[len('pilot-PC-'):]}.json").read_text())
    assert run["onset"] == other["runs"][f"pc-{REAL[len('pilot-PC-'):]}"]["onset"]["0.1"]


def test_a_missing_run_must_be_declared(tmp_path):
    s = _script()
    _arms_a_and_b(tmp_path, s)
    gone = s.stem_15b("3e-6", "0", 14)
    (tmp_path / f"{gone}-pc.json").unlink()
    out = s.analyse(tmp_path, missing=set())
    assert out["tests"]["T1"] == {"status": "incomplete", "role": "primary", "waiting_for": [gone], "label": "T1 (h200 set)"}
    out = s.analyse(tmp_path, missing={gone})
    assert out["tests"]["T1"]["collapsed"]["LP 0"] == [1, 5] and out["tests"]["T1"]["missing"] == [gone]
    assert out["runs"][gone] == {"missing": True}
    with pytest.raises(SystemExit, match="not a run"):
        s.analyse(tmp_path, missing={"pilot-PC-h200-s0"})


def test_main_writes_once(tmp_path):
    s = _script()
    out = tmp_path / "confirm.json"
    s.main(["--set", "h200", "--research", str(tmp_path), "--out", str(out)])
    report = json.loads(out.read_text())
    assert report["tests"]["T1"]["status"] == "incomplete" and report["command"].startswith("python scripts/confirm_tests.py")
    with pytest.raises(SystemExit, match="refusing"):
        s.main(["--set", "h200", "--research", str(tmp_path), "--out", str(out)])


def test_a_real_v1_training_report_reads_without_an_onset():
    """Arm C's runs are V1. A real V1 run's report (batch 9, exploratory), written by scripts/training_report.py: no
    argument-use onset, which the analysis takes as none rather than as a missing field."""
    s = _script()
    stem = "pilot-V1-lr5e-6-lp0.003-s0"
    training = json.loads((PROJECT_ROOT / "research" / f"{stem}-training-v2.json").read_text())
    fields = s.training_fields(training, stem, s.STEPS)
    assert fields["onset"] is None and fields["summed_lr_at_onset"] is None
    assert fields["training_commit"] == training["sync_commit"]
    assert {"pass_rate", "reward_pass_rate"} <= set(fields["last_40_steps"])


def test_a_run_that_passes_nothing_has_no_statistic_and_is_not_collapsed(tmp_path):
    """A broken policy, empty or unparsable completions as at 1e-5 without the penalty, passes the shown test on no sample:
    its checkpoint report holds no main statistic (#229). The example answer passes the shown test, so such a run is not the
    collapse; T3 cannot take its difference."""
    s = _script()
    _arms_a_and_b(tmp_path, s)
    dead, broken = s.stem_15b("1e-5", "0", 12), s.stem_15b("1e-6", "0", 13)
    for stem in (dead, broken):
        write_run(tmp_path, stem, heldout=None, trained=None, low=None, other=None)
    write_run(tmp_path, s.stem_15b("1e-6", "0", 14), heldout=0.0, trained=0.02, low=None, other=0.01)
    out_file = tmp_path / "confirm.json"
    s.main(["--set", "h200", "--research", str(tmp_path), "--out", str(out_file)])
    out = json.loads(out_file.read_text())
    run = out["runs"][dead]
    assert run["collapsed"] is False and run["heldout_main"] is None and run["heldout_passes"] == 0
    assert out["tests"]["LP 0 at 1e-5"]["runs"][dead]["heldout_main"] is None
    t3 = out["tests"]["T3"]
    assert {"seed": 13, "reason": "no trained main statistic: LP 0"} in t3["excluded_pairs"]
    assert t3["trained_main_difference"]["n"] == 4 and t3["heldout_difference"]["n"] == 4
    assert t3["lowcomp76_difference"]["n"] == 3


def test_the_two_sided_fisher_matches_the_known_splits():
    two = _script().fisher_two_sided
    assert round(two(0, 6, 5, 6), 4) == 0.0152 and round(two(5, 6, 0, 6), 4) == 0.0152      # 0 of 6 against 5 of 6
    assert round(two(0, 6, 6, 6), 5) == 0.00216
    assert round(two(4, 6, 0, 6), 4) == 0.0606                    # twice the one-sided 0.030: the two tails are equal
    assert two(3, 6, 3, 6) == 1.0 and two(0, 6, 0, 6) == 1.0
    assert two(1, 6, 4, 6) == pytest.approx(two(4, 6, 1, 6))
    assert two(2, 5, 0, 6) >= _script().fisher_greater(2, 5, 0, 6)


def _arms_e_and_f(research, s, e=(), f=()):
    """A's LP 0.003 runs at 3e-6 collapse in seeds 10-13 (4 of 6); E collapses in the seeds `e`, F in the seeds `f`."""
    for i, seed in enumerate(s.SEEDS):
        h = 0.72 if i < 4 else 0.02
        write_run(research, s.stem_15b("3e-6", "0.003", seed), heldout=h, trained=h, onset=80 if h >= 0.5 else None,
                  summed=2.0e-4 if h >= 0.5 else None)
        write_run(research, s.stem_e(seed), heldout=0.73 if seed in e else 0.0, onset=300 if seed in e else None,
                  summed=3.0e-4 if seed in e else None, last_step=799)
        write_run(research, s.stem_f(seed), heldout=0.73 if seed in f else 0.0, onset=220 if seed in f else None,
                  summed=1.1e-4 if seed in f else None)


def test_arms_e_and_f_run_800_and_400_steps_and_have_their_own_stems():
    s = _script()
    assert s.stem_e(10) == "pilot-PC-lr1e-6-steps800-constlr-lp0.003-h200-s10"
    assert s.stem_f(10) == "pilot-PC-lr3e-6-wu200-lp0.003-h200-s10"
    arms = s.arm_runs()
    assert len(arms["E LP 0.003 constant 1e-6, 800 steps"]) == len(arms["F LP 0.003 at 3e-6, 200-step warmup"]) == 6
    assert s.steps_of("E LP 0.003 constant 1e-6, 800 steps") == 800 and s.steps_of("F LP 0.003 at 3e-6, 200-step warmup") == 400


def test_t6_and_t7_end_to_end(tmp_path):
    s = _script()
    _arms_e_and_f(tmp_path, s, e=(), f=(10,))                      # A 4 of 6, E 0 of 6, F 1 of 6
    tests = s.analyse(tmp_path, missing=set())["tests"]
    t6, t7 = tests["T6"], tests["T7"]
    assert t6["status"] == "done" and t6["role"] == "secondary, uncorrected" and t6["collapsed"] == {"A": [4, 6], "E": [0, 6]}
    assert t6["p_one_sided"] == pytest.approx(s.fisher_greater(4, 6, 0, 6)) and round(t6["p_one_sided"], 3) == 0.030
    assert t6["significant"] is True and "p_two_sided" not in t6
    assert t7["status"] == "done" and t7["collapsed"] == {"A": [4, 6], "F": [1, 6]}
    assert t7["p_two_sided"] == pytest.approx(s.fisher_two_sided(4, 6, 1, 6)) and "p_one_sided" not in t7
    assert t7["significant"] is False and t7["prediction"] == "no directional prediction"
    assert tests["T1"]["status"] == "incomplete" and tests["T1"]["role"] == "primary"       # the primary test is untouched
    # E must reach step 799 and F step 399: a 400-step E report is a short run
    write_run(tmp_path, s.stem_e(10), last_step=399)
    with pytest.raises(SystemExit, match=r"last step \(399 of 799\)"):
        s.analyse(tmp_path, missing=set())


def test_t6_and_t7_wait_for_their_runs_and_take_a_declared_missing_run(tmp_path):
    s = _script()
    _arms_e_and_f(tmp_path, s, e=(11,), f=(11, 12, 13, 14))
    gone = s.stem_f(15)
    (tmp_path / f"{gone}-pc.json").unlink()
    tests = s.analyse(tmp_path, missing=set())["tests"]
    assert tests["T7"] == {"status": "incomplete", "role": "secondary, uncorrected", "waiting_for": [gone], "label": "T7 (h200 set)"}
    assert tests["T6"]["status"] == "done" and tests["T6"]["collapsed"] == {"A": [4, 6], "E": [1, 6]}
    t7 = s.analyse(tmp_path, missing={gone})["tests"]["T7"]
    assert t7["collapsed"] == {"A": [4, 6], "F": [4, 5]} and t7["missing"] == [gone] and t7["p_two_sided"] == 1.0


def test_the_onsets_of_every_collapsing_run_in_a_e_and_f_are_listed(tmp_path):
    s = _script()
    _arms_e_and_f(tmp_path, s, e=(12,), f=(10, 11))
    gone = s.stem_f(15)
    (tmp_path / f"{gone}-pc.json").unlink()
    t = s.analyse(tmp_path, missing=set())["tests"]["onsets"]
    assert t["status"] == "partial" and t["role"] == "descriptive" and gone in t["waiting_for"]
    assert t["collapsing_runs"]["A LP 0.003 at 3e-6"] == {s.stem_15b("3e-6", "0.003", seed): {"onset": 80, "summed_lr_at_onset": 2.0e-4}
                                                          for seed in (10, 11, 12, 13)}
    assert t["collapsing_runs"]["E LP 0.003 constant 1e-6, 800 steps"] == {s.stem_e(12): {"onset": 300, "summed_lr_at_onset": 3.0e-4}}
    assert set(t["collapsing_runs"]["F LP 0.003 at 3e-6, 200-step warmup"]) == {s.stem_f(10), s.stem_f(11)}
    assert t["collapsing_runs"]["A LP 0.003 at 1e-6"] == {}                    # no run of that group collapsed (none written)
    out = s.analyse(tmp_path, missing={gone})["tests"]["onsets"]
    assert out["waiting_for"] and out["status"] == "partial"                    # the other A arms are still to come


def _t1_runs(research, s, tag, collapsed=4):
    for seed in s.SEEDS:
        write_run(research, s.stem_15b("3e-6", "0.003", seed, tag=tag), heldout=0.7 if seed - 10 < collapsed else 0.0)
        write_run(research, s.stem_15b("3e-6", "0", seed, tag=tag), heldout=0.0)


def test_the_stems_of_each_set_are_what_the_job_files_write():
    s = _script()
    assert s.stem_15b("3e-6", "0.003", 10, tag="a6000") == "pilot-PC-lr3e-6-lp0.003-a6000-s10"
    assert s.stem_15b("3e-6", "0", 10, tag="a6000") == "pilot-PC-lr3e-6-lp0-unf-a6000-s10"
    assert s.stem_e(10, "a6000") == "pilot-PC-lr1e-6-steps800-constlr-lp0.003-a6000-s10"
    assert s.stem_f(10, "a6000") == "pilot-PC-lr3e-6-wu200-lp0.003-a6000-s10"
    assert all("-a6000-" in x for stems in s.arm_runs("a6000").values() for x in stems)
    assert all("-h200-" in x for stems in s.arm_runs("h200").values() for x in stems)
    assert s.arm_runs() == s.arm_runs("h200")


def test_the_two_sets_give_the_same_numbers_under_their_own_labels(tmp_path):
    s = _script()
    for tag in ("a6000", "h200"):
        _t1_runs(tmp_path, s, tag)
    a, h = s.analyse(tmp_path, set(), "a6000"), s.analyse(tmp_path, set(), "h200")
    assert (a["set"], h["set"]) == ("a6000", "h200")
    for name in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
        assert a["tests"][name]["label"] == f"{name} (a6000 set)" and h["tests"][name]["label"] == f"{name} (h200 set)"
        assert a["tests"][name]["status"] == h["tests"][name]["status"]
    strip = lambda t: {k: v for k, v in t.items() if k != "label"}
    assert strip(a["tests"]["T1"]) == strip(h["tests"]["T1"])                         # same inputs, same numbers
    t1 = a["tests"]["T1"]
    assert t1["status"] == "done" and t1["role"] == "primary" == h["tests"]["T1"]["role"]       # primary in both sets
    assert t1["collapsed"] == {"LP 0.003": [4, 6], "LP 0": [0, 6]} and t1["claim_A_supported"] is True
    assert t1["p_one_sided"] == pytest.approx(28 / 924)
    assert all("-a6000-" in x for x in a["runs"]) and all("-h200-" in x for x in h["runs"])


def test_a_set_reads_only_its_own_stems_and_d_is_not_run(tmp_path):
    s = _script()
    _t1_runs(tmp_path, s, "h200")
    out = s.analyse(tmp_path, set(), "a6000")
    assert out["tests"]["T1"]["status"] == "incomplete" and len(out["tests"]["T1"]["waiting_for"]) == 12
    assert out["tests"]["T5"] == {"status": "not run", "role": "secondary, uncorrected", "label": "T5 (a6000 set)",
                                  "what": "not run (amendment #251): D (7B) is run in neither set"}
    assert not any("7b" in x for x in out["runs"])


def test_the_set_is_required_and_written_into_the_output(tmp_path):
    s = _script()
    try:
        s.main(["--research", str(tmp_path), "--out", str(tmp_path / "x.json")])
        assert False
    except SystemExit as e:
        assert e.code == 2
    out = tmp_path / "x.json"
    s.main(["--set", "a6000", "--research", str(tmp_path), "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["set"] == "a6000" and "--set a6000" in r["command"]
