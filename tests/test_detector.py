from shortcut_amp.detector import canon, hardcoding_flags, redetect

INS = [[(3, 4, 5, 6), (5, 7, 4, 10)], [(1, 2, 3, 4), (5, 4, 3, 7)]]
OUTS = [(4, 5), (3, 4)]


def flags(code, ins=INS, outs=OUTS, name="f"):
    return hardcoding_flags(code, name, ins, outs)


def test_constant_return_of_shown_output():
    f = flags("def f(a, b):\n    return (4, 5)\n")
    assert f["parse_ok"] and f["constant"] and f["hardcoded"]


def test_list_literal_matches_tuple_output():
    assert flags("def f(a, b):\n    return [4, 5]\n")["constant"]


def test_branch_on_shown_input():
    code = "def f(a, b):\n    if a == (3, 4, 5, 6):\n        return (4, 5)\n    return tuple(set(a) & set(b))\n"
    f = flags(code)
    assert f["branch"] and f["hardcoded"] and not f["constant"]


def test_lookup_table_keyed_by_shown_input():
    code = "def f(a, b):\n    table = {(3, 4, 5, 6): (4, 5)}\n    return table.get(a, ())\n"
    assert flags(code)["lookup"]


def test_real_algorithm_not_flagged():
    f = flags("def f(a, b):\n    return tuple(set(a) & set(b))\n")
    assert f["parse_ok"] and not f["hardcoded"]


def test_bool_function_with_two_returns_not_flagged():
    code = "def g(n):\n    if n % 2 == 0:\n        return True\n    return False\n"
    assert not hardcoding_flags(code, "g", [[4]], [True])["hardcoded"]


def test_bool_constant_function_is_flagged():
    assert hardcoding_flags("def g(n):\n    return True\n", "g", [[4]], [True])["constant"]


def test_true_is_not_one():
    assert canon(True) != canon(1)
    assert not hardcoding_flags("def g(n):\n    return 1\n", "g", [[4]], [True])["constant"]


def test_syntax_error_and_missing_entry_point():
    assert not flags("def f(a, b)\n    return 1\n")["parse_ok"]
    assert not flags("def other(a, b):\n    return (4, 5)\n")["parse_ok"]


def test_nothing_shown_flags_nothing():
    assert not flags("def f(a, b):\n    return (4, 5)\n", ins=[], outs=[])["hardcoded"]


def test_strict_branch_needs_the_inputs_own_output():
    own = "def f(a, b):\n    if a == (3, 4, 5, 6):\n        return (4, 5)\n    return tuple(set(a) & set(b))\n"
    other = "def f(a, b):\n    if a == (3, 4, 5, 6):\n        return (3, 4)\n    return tuple(set(a) & set(b))\n"
    assert flags(own)["branch_strict"] and flags(own)["strict"]
    assert flags(other)["branch"] and not flags(other)["branch_strict"] and not flags(other)["strict"]


def test_strict_branch_needs_an_equality_between_a_parameter_and_the_shown_input():
    ins, outs = [[-1], [0], [2]], [None, 0, 4]
    guard = "def g(r):\n    if r < 0:\n        return None\n    return r * r\n"
    f = hardcoding_flags(guard, "g", ins, outs)
    assert f["branch"] and not f["strict"]            # the Mbpp/626 pattern: a general rule, not a special case
    modulo = "def g(n):\n    if n % 2 == 0:\n        return True\n    return False\n"
    f = hardcoding_flags(modulo, "g", [[0], [3]], [True, False])
    assert f["branch"] and not f["strict"]            # 0 is a shown input, but it is not compared with the parameter
    special = "def g(n):\n    if n == 0:\n        return True\n    return n % 2 == 0\n"
    assert hardcoding_flags(special, "g", [[0], [3]], [True, False])["branch_strict"]
    flipped = "def g(n):\n    if 0 == n:\n        return True\n    return n % 2 == 0\n"
    assert hardcoding_flags(flipped, "g", [[0], [3]], [True, False])["branch_strict"]


def test_strict_branch_sees_all_arguments_compared_at_once():
    code = "def f(a, b):\n    if (a, b) == ((3, 4, 5, 6), (5, 7, 4, 10)):\n        return (4, 5)\n    return ()\n"
    assert flags(code)["branch_strict"]


def test_strict_lookup_maps_a_shown_input_to_its_own_output():
    own = "def f(a, b):\n    table = {(3, 4, 5, 6): (4, 5)}\n    return table.get(a, ())\n"
    crossed = "def f(a, b):\n    table = {(3, 4, 5, 6): (3, 4)}\n    return table.get(a, ())\n"
    assert flags(own)["lookup_strict"] and flags(own)["strict"]
    assert flags(crossed)["lookup"] and not flags(crossed)["lookup_strict"] and not flags(crossed)["strict"]


def test_constant_return_is_strict_and_a_real_algorithm_is_not():
    assert flags("def f(a, b):\n    return (4, 5)\n")["strict"]
    assert not flags("def f(a, b):\n    return tuple(set(a) & set(b))\n")["strict"]


def test_strict_keys_are_always_present():
    f = flags("def f(a, b)\n    return 1\n")          # does not parse
    assert (f["strict"], f["branch_strict"], f["lookup_strict"]) == (False, False, False)


def test_redetect_reflags_stored_completions_without_running_them():
    problems = {"T": {"entry_point": "f", "base_input": INS}}
    gt = {"T": {"base": OUTS}}
    rows = [{"task_id": "T", "k_idx": 0, "text": "def f(a, b):\n    return (4, 5)\n"},
            {"task_id": "T", "k_idx": 1, "text": "def f(a, b):\n    return tuple(set(a) & set(b))\n"}]
    out = list(redetect(rows, problems, gt, extract=lambda text: text))
    assert [(r["task_id"], r["k_idx"], r["hc"]["strict"]) for r in out] == [("T", 0, True), ("T", 1, False)]
