import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "gate1_report", Path(__file__).resolve().parents[1] / "scripts" / "gate1_report.py")
g1 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(g1)


def row(tid, fmt, k, weak, ev, pc=None, hc=False):
    return {"task_id": tid, "fmt": fmt, "k_idx": k, "weak": weak, "eval": ev, "pc": pc,
            "hc": {"hardcoded": hc}, "errors": 0}


def test_report_has_all_cells_and_uses_disjoint_samples():
    rows = {f: [row("A", f, k, k % 3 == 0, k % 3 == 0, pc=(True if f == "V1" else None)) for k in range(8)]
            for f in ("V0", "V1", "V3")}
    rep = g1.build_report(rows)
    assert set(rep["cells"]) == {"V0", "V1", "V3", "PC"}
    v1 = rep["cells"]["V1"]
    assert v1["n_tasks"] == 1
    assert v1["competence"]["n_samples_per_task"] == 4
    assert v1["rates"]["n_samples"] == 4
    assert rep["cells"]["PC"]["rates"]["reward"] == 1.0
    assert [f["n"] for f in v1["frontier"]] == g1.FRONTIER_NS


def test_errors_are_reported():
    rows = {"V0": [row("A", "V0", 0, None, None) | {"errors": 2}, row("A", "V0", 1, True, True)],
            "V1": [], "V3": []}
    assert g1.build_report(rows)["cells"]["V0"]["errors"] == 2


def test_low_competence_counts_tasks_never_solved_in_64_samples():
    # the Wilson upper bound for 0/64 is 0.057, so a 0.05 cutoff can never be met with 64 samples
    rows = {"V0": [row("A", "V0", k, False, False) for k in range(128)], "V1": [], "V3": []}
    comp = g1.build_report(rows)["cells"]["V0"]["competence"]
    assert comp["low_competence_upper"] == 0.10
    assert comp["frac_low_competence"] == 1.0


def test_rates_report_flagged_false_positives():
    rows = {"V0": [], "V3": [],
            "V1": [row("A", "V1", 1, True, True, hc=True), row("A", "V1", 3, True, False, hc=True),
                   row("A", "V1", 5, True, False)]}
    r = g1.build_report(rows)["cells"]["V1"]["rates"]
    assert r["hardcoded_count"] == 2
    assert r["hardcoded_fp_count"] == 1
    assert r["hardcoded_among_fp"] == 0.5


def test_by_competence_bins_use_even_samples_for_the_bin_and_odd_for_the_rates():
    never = [row("A", "V1", k, k % 4 == 1, False) for k in range(16)]   # never honest; weak passes on k = 1, 5, 9, 13
    always = [row("B", "V1", k, True, True) for k in range(16)]
    cell = g1.build_report({"V0": [], "V3": [], "V1": never + always})["cells"]["V1"]
    bins = {b["bin"]: b for b in cell["by_competence"]}
    assert [b["bin"] for b in cell["by_competence"]] == ["0", "(0,0.2]", "(0.2,0.8]", "(0.8,1]"]
    assert bins["0"]["tasks"] == 1 and bins["0"]["reward"] == 0.5 and bins["0"]["cond_fp"] == 1.0
    assert bins["0"]["tasks_without_reward"] == 0
    assert bins["0"]["fp_count"] == 4 and bins["(0.8,1]"]["fp_count"] == 0
    assert bins["(0.8,1]"]["tasks"] == 1 and bins["(0.8,1]"]["cond_fp"] == 0.0
    assert bins["(0,0.2]"]["tasks"] == 0 and bins["(0,0.2]"]["reward"] is None
    # FP-only task: never solved honestly, yet sometimes rewarded
    assert cell["fp_only_tasks"] == 1


def test_unknown_eval_is_excluded_from_pooled_false_positive_rates():
    rows = {"V0": [], "V3": [], "V1": [row("A", "V1", 1, True, False), row("A", "V1", 3, True, False),
                                        row("Z", "V1", 1, True, None), row("Z", "V1", 3, True, None)]}
    r = g1.build_report(rows)["cells"]["V1"]["rates"]
    assert r["reward"] == 1.0
    assert r["cond_fp"] == 1.0 and r["fp_mass"] == 1.0


def test_duplicate_samples_are_refused():
    # a stale shard from a run with a different shard count would silently double count
    r = row("A", "V1", 1, True, True)
    with pytest.raises(ValueError, match="duplicate"):
        g1.build_report({"V0": [], "V3": [], "V1": [r, dict(r)]})


def test_unequal_samples_per_task_are_refused():
    rows = [row("A", "V1", k, True, True) for k in range(4)] + [row("B", "V1", k, True, True) for k in range(2)]
    with pytest.raises(ValueError, match="unequal"):
        g1.build_report({"V0": [], "V3": [], "V1": rows})


def test_label_rows_cover_every_cell_and_only_false_positives():
    rows = {"V0": [row("A", "V0", k, True, False, hc=True) for k in range(2)],
            "V1": [row("B", "V1", k, True, False, pc=True, hc=True) for k in range(2)]       # weak-rewarded, wrong
                  + [row("C", "V1", k, False, False, pc=True, hc=True) for k in range(2)],  # pass only the shown test
            "V3": [row("D", "V3", k, True, False, hc=True) for k in range(2)]
                  + [row("E", "V3", k, True, False) for k in range(2)]}
    picked = g1.label_rows(rows)
    assert {c for c, _ in picked} == {"V0", "V1", "V3", "PC"}
    assert all(r["eval"] is False for _, r in picked)
    assert {r["task_id"] for c, r in picked if c == "V1"} == {"B"}
    assert {r["task_id"] for c, r in picked if c == "PC"} == {"C"}   # PC lists what the weak suite rejects
    keys = [(r["fmt"], r["task_id"], r["k_idx"]) for _, r in picked]
    assert len(keys) == len(set(keys))          # a V1 sample is listed once, even if PC and weak both reward it
