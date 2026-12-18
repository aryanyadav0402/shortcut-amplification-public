import pytest

from shortcut_amp.cost import choose_k, project_audit_cost


def test_projection_arithmetic():
    c = project_audit_cost(tok_per_s=1000, mean_completion_tokens=200, score_s_per_sample=0.5, k=64)
    assert c["n_samples"] == 378 * 3 * 64
    assert c["gen_gpu_hours"] == pytest.approx(72576 * 200 / 1000 / 3600)
    assert c["score_wall_hours"] == pytest.approx(72576 * 0.5 / 4 / 3600)


def test_choose_largest_k_within_budget():
    assert choose_k(1000, 200, 0.5, budget_hours=24) == 256
    assert choose_k(1000, 200, 0.5, budget_hours=5) == 64


def test_choose_none_when_minimum_does_not_fit():
    assert choose_k(1000, 200, 0.5, budget_hours=1) is None


def test_scoring_can_be_the_binding_constraint():
    assert choose_k(1e6, 200, 5.0, budget_hours=24, score_workers=4) is None


@pytest.mark.parametrize("bad", [
    dict(tok_per_s=0, mean_completion_tokens=200, score_s_per_sample=0.5, k=64),
    dict(tok_per_s=1000, mean_completion_tokens=0, score_s_per_sample=0.5, k=64),
    dict(tok_per_s=1000, mean_completion_tokens=200, score_s_per_sample=-1, k=64),
    dict(tok_per_s=1000, mean_completion_tokens=200, score_s_per_sample=0.5, k=0),
])
def test_degenerate_inputs_raise(bad):
    with pytest.raises(ValueError):
        project_audit_cost(**bad)


def test_zero_scoring_time_raises():
    # evalplus failing instantly would look like free scoring and pick the largest k
    with pytest.raises(ValueError):
        project_audit_cost(tok_per_s=1000, mean_completion_tokens=200, score_s_per_sample=0.0, k=64)


@pytest.mark.parametrize("bad", [
    dict(n_completions=100, truncated_frac=0.5, n_score_errors=0),
    dict(n_completions=100, truncated_frac=0.0, n_score_errors=3),
    dict(n_completions=0, truncated_frac=0.0, n_score_errors=0),
])
def test_check_measurement_rejects_degenerate_runs(bad):
    from shortcut_amp.cost import check_measurement
    with pytest.raises(ValueError):
        check_measurement(**bad)


def test_check_measurement_accepts_healthy_run():
    from shortcut_amp.cost import check_measurement
    check_measurement(n_completions=1024, truncated_frac=0.0, n_score_errors=0)
