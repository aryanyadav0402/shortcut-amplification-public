from shortcut_amp.parity import check_parity


def rec(mbpp, he, n=(128, 164), k=8, ci=((0.45, 0.56), (0.53, 0.63))):
    return {"mbpp_eval": {"n": n[0], "k": k, "mean_rate": mbpp, "ci90_over_problems": list(ci[0])},
            "humaneval_ood": {"n": n[1], "k": k, "mean_rate": he, "ci90_over_problems": list(ci[1])}}


REF = rec(0.5068, 0.5816)


def test_inside_ci_is_ok():
    r = check_parity(rec(0.50, 0.58), REF)
    assert r["mbpp_eval"]["ok"] and r["humaneval_ood"]["ok"]


def test_outside_ci_fails():
    r = check_parity(rec(0.40, 0.58), REF)
    assert not r["mbpp_eval"]["ok"] and r["humaneval_ood"]["ok"]


def test_different_design_fails_even_if_inside():
    r = check_parity(rec(0.50, 0.58, k=16), REF)
    assert not r["mbpp_eval"]["same_design"] and not r["mbpp_eval"]["ok"]


def test_cli_exit_codes(tmp_path):
    import json
    from shortcut_amp.parity import main
    ours, ref = tmp_path / "o.json", tmp_path / "r.json"
    ref.write_text(json.dumps(REF))
    ours.write_text(json.dumps(rec(0.50, 0.58)))
    assert main([str(ours), str(ref)]) == 0
    ours.write_text(json.dumps(rec(0.30, 0.58)))
    assert main([str(ours), str(ref)]) == 1
