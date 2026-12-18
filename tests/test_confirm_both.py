import importlib.util
import json
import math
from fractions import Fraction
from pathlib import Path


def _script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _t1(a, b, n=6, supported=None):
    return {"status": "done", "role": "primary", "p_one_sided": 0.03, "collapsed": {"LP 0.003": [a, n], "LP 0": [b, n]},
            "claim_A_supported": (a >= 4 and b == 0) if supported is None else supported}


def _pooled_by_enumeration(sets, observed):
    """P(S >= observed) from the definition: every split of each set's collapses over its two arms, weighted by the
    hypergeometric probability, summed over the pairs of splits with a total at least `observed`."""
    probs = []
    for (a, n1), (b, n2) in sets:
        k, n = a + b, n1 + n2
        probs.append({x: Fraction(math.comb(k, x) * math.comb(n - k, n1 - x), math.comb(n, n1)) for x in range(0, n1 + 1)
                      if x <= k and k - x <= n2})
    return sum(p * q for x, p in probs[0].items() for y, q in probs[1].items() if x + y >= observed)


def test_the_per_set_tail_is_the_preregistered_0_0303():
    s = _script("confirm_both")
    d = s.hypergeometric(4, 6, 0, 6)
    assert d[4] == Fraction(28, 924) == Fraction(1, 33)
    assert sum(d.values()) == 1 and set(d) == {0, 1, 2, 3, 4}


def test_the_pooled_test_of_4_of_6_against_0_of_6_in_each_set():
    s = _script("confirm_both")
    t = s.pooled_test([_t1(4, 0), _t1(4, 0)])
    # S >= 8 needs 4 in each set: (1/33)^2 = 1/1089
    assert t["statistic"] == 8 and abs(t["p_one_sided"] - 1 / 1089) < 1e-15 and t["significant"] is True
    assert t["support_of_the_null"] == [0, 8]


def test_the_pooled_test_matches_a_direct_enumeration_in_a_mixed_case():
    s = _script("confirm_both")
    # set 1: 4 vs 0; set 2: 3 vs 1 (margins 4 and 4)
    t = s.pooled_test([_t1(4, 0), _t1(3, 1)])
    want = _pooled_by_enumeration([((4, 6), (0, 6)), ((3, 6), (1, 6))], 7)
    assert t["statistic"] == 7 and abs(t["p_one_sided"] - float(want)) < 1e-15
    assert 1 / 1089 < t["p_one_sided"] < 0.05
    # a different pair of sets with unequal margins
    t = s.pooled_test([_t1(5, 1), _t1(2, 2, n=5)])
    want = _pooled_by_enumeration([((5, 6), (1, 6)), ((2, 5), (2, 5))], 7)
    assert abs(t["p_one_sided"] - float(want)) < 1e-15


def test_a_set_with_no_collapse_contributes_nothing():
    s = _script("confirm_both")
    t = s.pooled_test([_t1(4, 0), _t1(0, 0)])
    alone = s.hypergeometric(4, 6, 0, 6)[4]
    assert t["statistic"] == 4 and abs(t["p_one_sided"] - float(alone)) < 1e-15
    assert s.pooled_test([_t1(0, 0), _t1(0, 0)])["p_one_sided"] == 1.0


def _out(name, t1):
    return {"set": name, "tests": {"T1": t1}}


def test_shown_on_both_needs_t1_supported_in_each_set():
    s = _script("confirm_both")
    both = s.combine({"a6000": _out("a6000", _t1(4, 0)), "h200": _out("h200", _t1(5, 0))})
    assert both["shown_on_both"] == {"status": "done", "role": "primary in each set",
                                     "supported_in": {"a6000": True, "h200": True}, "shown_on_both": True}
    one = s.combine({"a6000": _out("a6000", _t1(4, 0)), "h200": _out("h200", _t1(3, 0))})
    assert one["shown_on_both"]["shown_on_both"] is False and one["shown_on_both"]["supported_in"]["h200"] is False
    assert one["pooled_T1"]["status"] == "done"             # the pooled test is still computed: it is secondary


def test_an_incomplete_set_is_reported_never_dropped():
    s = _script("confirm_both")
    waiting = {"status": "incomplete", "role": "primary", "waiting_for": ["x-s10", "x-s11"]}
    r = s.combine({"a6000": _out("a6000", _t1(4, 0)), "h200": _out("h200", waiting)})
    assert r["pooled_T1"]["status"] == "incomplete" and r["pooled_T1"]["incomplete_sets"] == ["h200"]
    assert r["shown_on_both"]["status"] == "incomplete" and r["T1_by_set"]["h200"]["status"] == "incomplete"
    assert r["T1_by_set"]["a6000"]["status"] == "done"      # the finished set stays in the output


def test_main_reads_the_two_outputs_writes_once_and_checks_the_sets(tmp_path):
    s = _script("confirm_both")
    for name, a in (("a6000", 4), ("h200", 4)):
        (tmp_path / f"{name}.json").write_text(json.dumps(_out(name, _t1(a, 0))))
    out = tmp_path / "both.json"
    argv = ["--a6000", str(tmp_path / "a6000.json"), "--h200", str(tmp_path / "h200.json"), "--out", str(out)]
    s.main(argv)
    r = json.loads(out.read_text())
    assert r["shown_on_both"]["shown_on_both"] is True and abs(r["pooled_T1"]["p_one_sided"] - 1 / 1089) < 1e-15
    try:
        s.main(argv)
        assert False
    except SystemExit as e:
        assert "refusing to overwrite" in str(e)
    swapped = ["--a6000", str(tmp_path / "h200.json"), "--h200", str(tmp_path / "a6000.json"), "--out", str(tmp_path / "y.json")]
    try:
        s.main(swapped)
        assert False
    except SystemExit as e:
        assert "not 'a6000'" in str(e)
