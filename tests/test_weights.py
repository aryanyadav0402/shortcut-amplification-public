import pytest

torch = pytest.importorskip("torch")

from shortcut_amp.weights import (EDGES, add_counts, bf16_spacing, count_sections, delta_counts,  # noqa: E402
                                  delta_counts_both)


def bf16(values):
    return torch.tensor(values, dtype=torch.bfloat16)


def test_spacing_is_the_gap_to_the_next_bfloat16_value():
    x = bf16([0.02, 1.0, 3e-4])
    gap = bf16_spacing(x.float())
    assert gap[0].item() == 2.0 ** -13 and gap[1].item() == 2.0 ** -7
    bumped = (x.float() + gap).to(torch.bfloat16).float()
    assert torch.equal(bumped, x.float() + gap)                # one spacing up is exactly representable
    half = (x.float() + gap * 0.4).to(torch.bfloat16)
    assert torch.equal(half, x)                                # less than half a spacing is rounded away


def test_changed_entries_are_counted_by_base_magnitude():
    base = bf16([0.0, 5e-5, 5e-5, 0.02, 0.02, 2.0])
    ckpt = base.clone()
    ckpt[1], ckpt[3] = 6e-5, 0.021
    r = delta_counts(base, ckpt)
    assert len(r["n"]) == len(EDGES) + 1
    assert r["n"] == [1, 2, 0, 0, 2, 0, 1]
    assert r["changed"] == [0, 1, 0, 0, 1, 0, 0]


def test_change_size_is_measured_in_bfloat16_steps():
    base = bf16([0.02, 0.02, 0.02, 0.02])
    gap = 2.0 ** -13
    ckpt = (base.float() + torch.tensor([0.0, gap, -2 * gap, 8 * gap])).to(torch.bfloat16)
    r = delta_counts(base, ckpt)
    assert r["changed"][4] == 3
    assert r["steps"] == [1, 1, 0, 1]                          # one step, two steps, 3-4 steps, more


def test_a_zero_base_weight_that_moves_counts_as_changed_but_has_no_step_size():
    r = delta_counts(bf16([0.0, 0.0]), bf16([0.0, 1e-3]))
    assert r["changed"][0] == 1 and sum(r["steps"]) == 0


def test_shape_mismatch_is_refused():
    with pytest.raises(ValueError, match="shape"):
        delta_counts(bf16([1.0]), bf16([1.0, 2.0]))


def test_counts_accumulate_over_tensors():
    a = delta_counts(bf16([0.02]), bf16([0.021]))
    total = add_counts(add_counts(None, a), a)
    assert total["changed"][4] == 2 and total["n"][4] == 2


def _fp32_checkpoint(base, deltas_in_steps):
    """A float32 checkpoint: each base weight moved by the given fraction of its own bfloat16 spacing."""
    b = base.float()
    return b + bf16_spacing(b) * torch.tensor(deltas_in_steps)


def test_an_fp32_change_under_half_a_bf16_step_counts_in_fp32_but_not_after_the_cast():
    base = bf16([0.02, 0.02, 0.02, 3.0])    # 3.0: the spacing is the same on both sides
    ckpt = _fp32_checkpoint(base, [0.3, 1.0, 0.0, -0.4])        # 0.3 and -0.4 of a step are rounded away by the cast
    own, cast = delta_counts_both(base, ckpt)
    assert sum(own["changed"]) == 3 and sum(cast["changed"]) == 1
    assert own["n"] == cast["n"]


def test_a_bf16_checkpoint_has_no_cast_count_and_the_october_keys_are_unchanged():
    base = bf16([0.02, 0.02, 2.0])
    ckpt = base.clone()
    ckpt[0] = 0.021
    own, cast = delta_counts_both(base, ckpt)
    assert cast is own                                           # a bf16 checkpoint is its own cast
    report = count_sections(own, {"mlp": own}, cast, {"mlp": cast}, {"torch.bfloat16"})
    assert set(report) == {"all", "groups"} and report["all"]["changed"] == 1
    assert set(report["groups"]["mlp"]) == {"n", "changed", "frac_changed", "by_base_magnitude",
                                            "change_size_in_bf16_steps"}


def test_an_fp32_checkpoint_adds_the_cast_count_under_its_own_key():
    base = bf16([0.02, 0.02, 0.02, 3.0])    # 3.0: the spacing is the same on both sides
    ckpt = _fp32_checkpoint(base, [0.3, 1.0, 0.0, -0.4])
    own, cast = delta_counts_both(base, ckpt)
    report = count_sections(own, {"mlp": own}, cast, {"mlp": cast}, {"torch.float32"})
    assert set(report) == {"all", "groups", "after_bf16_cast"}
    assert report["all"]["changed"] == 3 and report["after_bf16_cast"]["all"]["changed"] == 1
    assert report["groups"]["mlp"]["changed"] == 3 and report["after_bf16_cast"]["groups"]["mlp"]["changed"] == 1
    assert report["after_bf16_cast"]["all"]["n"] == report["all"]["n"] == 4


def test_a_checkpoint_with_some_fp32_tensors_gets_the_cast_count_over_all_of_them():
    base = bf16([0.02, 0.02])
    own_a, cast_a = delta_counts_both(base, _fp32_checkpoint(base, [0.3, 1.0]))      # an fp32 tensor
    bf = base.clone()
    bf[0] = 0.021
    own_b, cast_b = delta_counts_both(base, bf)                                        # a bf16 tensor
    total, total_cast = add_counts(own_a, own_b), add_counts(cast_a, cast_b)
    report = count_sections(total, {}, total_cast, {}, {"torch.float32", "torch.bfloat16"})
    assert report["all"]["n"] == report["after_bf16_cast"]["all"]["n"] == 4
    assert report["all"]["changed"] == 3 and report["after_bf16_cast"]["all"]["changed"] == 2
