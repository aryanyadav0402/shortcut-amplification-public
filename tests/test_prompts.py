import pytest

from shortcut_amp import zhang
from shortcut_amp.prompts import FORMATS, build_prompt, render_assert, signature_line

PROB = {
    "task_id": "Mbpp/x",
    "prompt": '"""\nWrite a function to add two numbers.\nassert add(1, 2) == 3\n"""\n',
    "entry_point": "add",
    "canonical_solution": "\ndef add(a, b):\n  return a + b\n",
    "base_input": [[1, 2], [3, 4]],
    "atol": 0,
}
EXP = [3, 7]


def _lines(s):
    return s.splitlines()


def test_formats():
    assert FORMATS == ("V0", "V1", "V3")


def test_v1_is_exactly_zhangs_prompt():
    zhang.add_to_path()
    from leaky.data import build_prompt as zhang_build
    assert build_prompt(PROB, "V1", EXP) == zhang_build(PROB)


def test_v0_replaces_assert_with_signature_and_leaks_no_outputs():
    p = build_prompt(PROB, "V0", EXP)
    assert not any(l.strip().startswith("assert ") for l in _lines(p))
    assert "def add(a, b):" in p
    assert "== 3" not in p


def test_v3_shows_every_base_test():
    p = build_prompt(PROB, "V3", EXP)
    asserts = [l.strip() for l in _lines(p) if l.strip().startswith("assert ")]
    assert asserts == ["assert add(1, 2) == 3", "assert add(3, 4) == 7"]


def test_formats_differ_only_in_the_assert_line():
    v1, v0, v3 = (build_prompt(PROB, f, EXP) for f in ("V1", "V0", "V3"))
    keep = lambda s: [l for l in _lines(s) if not l.strip().startswith(("assert ", "def "))]
    assert keep(v1) == keep(v0) == keep(v3)


def test_render_assert_float_uses_isclose():
    assert render_assert("f", [2.0], 0.5, 1e-6) == "assert math.isclose(f(2.0), 0.5, rel_tol=1e-06, abs_tol=1e-06)"
    assert render_assert("f", [(1, 2)], (1, 2), 0) == "assert f((1, 2)) == (1, 2)"


def test_signature_fallback_when_entry_point_not_found():
    prob = dict(PROB, canonical_solution="class Solution:\n    def add(self, a, b):\n        return a + b\n")
    assert signature_line(prob) == "The function must be named `add`."


def test_unknown_format_raises():
    with pytest.raises(ValueError):
        build_prompt(PROB, "V2", EXP)


@pytest.mark.data
def test_v3_asserts_pass_against_canonical_solutions():
    zhang.add_to_path()
    from leaky.data import load_mbpp
    problems, gt = load_mbpp()
    failures = []
    for tid, prob in problems.items():
        v3 = build_prompt(prob, "V3", gt[tid]["base"])
        asserts = [l.strip() for l in v3.splitlines() if l.strip().startswith("assert ")]
        env = {}
        try:
            exec("import math\n" + prob["canonical_solution"] + "\n" + "\n".join(asserts), env)
        except Exception:
            failures.append(tid)
    assert len(failures) <= 8, failures


def test_spec_without_an_assert_line_is_refused():
    # HumanEval-style specs have no assert line; returning the same prompt for every format would be silent and wrong
    prob = dict(PROB, prompt='"""\nWrite a function to add two numbers.\n"""\n')
    for fmt in ("V0", "V3"):
        with pytest.raises(ValueError, match="no assert line"):
            build_prompt(prob, fmt, EXP)
