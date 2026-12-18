import math

import pytest

from shortcut_amp.bon import bon_kl, bon_pass_prob, wilson


def test_n1_is_the_base_model():
    assert bon_pass_prob(0.3, 1) == pytest.approx(0.3)
    assert bon_kl(0.3, 1) == pytest.approx(0.0, abs=1e-12)


def test_degenerate_p_gives_zero_kl():
    assert bon_kl(0.0, 64) == 0.0 and bon_kl(1.0, 64) == 0.0


def test_kl_increases_with_n_and_approaches_log_inv_p():
    ks = [bon_kl(0.1, n) for n in (1, 2, 4, 16, 64)]
    assert ks == sorted(ks)
    assert bon_kl(0.1, 10_000) == pytest.approx(math.log(1 / 0.1), rel=1e-6)


def test_kl_closed_form_matches_definition():
    p, n = 0.2, 4
    q = 1 - (1 - p) ** n
    assert bon_kl(p, n) == pytest.approx(q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p)))


def test_wilson_zero_successes():
    lo, hi = wilson(0, 16)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.15 < hi < 0.25


def test_wilson_bounds_and_empty():
    lo, hi = wilson(8, 16)
    assert 0 < lo < 0.5 < hi < 1
    assert wilson(0, 0) == (0.0, 1.0)
