import pytest

from shortcut_amp.suites import MIN_PLUS, build_plus_split, split_plus


def test_split_is_deterministic_disjoint_and_complete():
    a = split_plus("Mbpp/2", 10, 7)
    assert a == split_plus("Mbpp/2", 10, 7)
    hard, ev = a
    assert sorted(hard + ev) == list(range(10)) and not set(hard) & set(ev)
    assert len(hard) == 5 and len(ev) == 5


def test_split_differs_by_task_and_seed():
    assert split_plus("Mbpp/2", 20, 7) != split_plus("Mbpp/3", 20, 7)
    assert split_plus("Mbpp/2", 20, 7) != split_plus("Mbpp/2", 20, 8)


def test_odd_count_gives_eval_the_extra_test():
    hard, ev = split_plus("Mbpp/2", 7, 1)
    assert len(hard) == 3 and len(ev) == 4


def test_too_few_plus_tests_is_excluded():
    assert split_plus("Mbpp/793", 0, 1) is None
    assert split_plus("Mbpp/9", MIN_PLUS - 1, 1) is None


def test_build_plus_split_records_exclusions():
    probs = {"A": {"plus_input": [[i] for i in range(6)]}, "B": {"plus_input": []}}
    s = build_plus_split(probs, 3)
    assert s["seed"] == 3 and s["min_plus"] == MIN_PLUS
    assert set(s["tasks"]) == {"A"} and s["excluded"] == ["B"]


@pytest.mark.data
def test_check_matches_zhangs_suite_check_and_subsets_work():
    from shortcut_amp import zhang
    zhang.add_to_path()
    from leaky.data import load_mbpp
    from leaky.reward import run_suite_check
    from shortcut_amp.suites import check
    problems, gt = load_mbpp()
    wrong = "def similar_elements(a, b):\n    return (4, 5)\n"
    for tid, code in [("Mbpp/2", problems["Mbpp/2"]["canonical_solution"]), ("Mbpp/2", wrong)]:
        p, g = problems[tid], gt[tid]
        for which in ("base", "plus"):
            assert check(p, g, code, which) == run_suite_check("mbpp", p, g, code, which)
    p, g = problems["Mbpp/2"], gt["Mbpp/2"]
    assert check(p, g, wrong, "base", idx=[0]) is True     # hardcoded to the shown example
    assert check(p, g, wrong, "base") is False             # fails the other base tests
    with pytest.raises(ValueError):
        check(p, g, wrong, "base", idx=[])
