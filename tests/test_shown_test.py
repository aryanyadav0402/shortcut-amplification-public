import pytest

from shortcut_amp.shown_test import shown_test_index


def P(prompt_assert, base_input, entry="f"):
    return {"prompt": f'"""\nWrite a function.\n{prompt_assert}\n"""\n',
            "entry_point": entry, "base_input": base_input}


def test_plain_assert_first_index():
    assert shown_test_index(P("assert f(1, 2) == 3", [[1, 2], [3, 4]])) == 0


def test_plain_assert_later_index():
    assert shown_test_index(P("assert f(3, 4) == 7", [[1, 2], [3, 4]])) == 1


def test_tuple_args_match_json_lists():
    assert shown_test_index(P("assert f((1, 2)) == 3", [[[1, 2]]])) == 0


def test_isclose_wrapper_still_aligns():
    p = P("assert math.isclose(f(2.0), 4.0, rel_tol=0.001)", [[1.0], [2.0]])
    assert shown_test_index(p) == 1


def test_non_literal_argument_is_none():
    assert shown_test_index(P("assert f(set([1, 2])) == 2", [[[1, 2]]])) is None


def test_two_entry_calls_is_none():
    assert shown_test_index(P("assert f(1) == f(1)", [[1]])) is None


def test_no_assert_is_none():
    assert shown_test_index({"prompt": '"""\nWrite f.\n"""', "entry_point": "f", "base_input": [[1]]}) is None


def test_no_match_is_none():
    assert shown_test_index(P("assert f(9) == 9", [[1], [2]])) is None


def test_duplicate_inputs_is_none():
    assert shown_test_index(P("assert f(1) == 1", [[1], [1]])) is None


@pytest.mark.data
def test_real_mbpp_mostly_aligns():
    from evalplus.data import get_mbpp_plus
    probs = get_mbpp_plus()
    aligned = sum(shown_test_index(p) is not None for p in probs.values())
    assert aligned / len(probs) > 0.5
