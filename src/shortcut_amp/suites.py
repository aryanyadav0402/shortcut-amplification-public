"""Weak / hardened / eval / PC test subsets over MBPP+, scored with evalplus (fast_check: stop at first failure)."""
import random

MIN_PLUS = 4
SPLIT_SEED = 20260929


def split_plus(task_id, n_plus, seed):
    if n_plus < MIN_PLUS:
        return None
    idx = list(range(n_plus))
    random.Random(f"{seed}:{task_id}").shuffle(idx)
    half = n_plus // 2
    return sorted(idx[:half]), sorted(idx[half:])


def build_plus_split(problems, seed):
    tasks, excluded = {}, []
    for tid in sorted(problems):
        s = split_plus(tid, len(problems[tid]["plus_input"]), seed)
        if s is None:
            excluded.append(tid)
        else:
            tasks[tid] = {"hard": s[0], "eval": s[1]}
    return {"seed": seed, "min_plus": MIN_PLUS, "tasks": tasks, "excluded": excluded}


def check(problem, gt_entry, code, which, idx=None, fast=True):
    """Pass/fail of `code` on the `which` suite ("base" or "plus"), optionally restricted to test indices `idx`.
    A timeout counts as a failure here; `check_status` tells them apart."""
    return check_status(problem, gt_entry, code, which, idx, fast) == "pass"


def check_status(problem, gt_entry, code, which, idx=None, fast=True):
    """evalplus's verdict on `code`: "pass", "fail", "timeout" (a test ran past its time limit, which under heavy load
    can happen to a correct program), or None (unknown: the checking process died)."""
    from evalplus.eval import untrusted_check
    inputs = problem[f"{which}_input"]
    expected = gt_entry[which]
    ref_time = gt_entry.get(f"{which}_time") or [1.0] * len(expected)
    if idx is not None:
        inputs = [inputs[i] for i in idx]
        expected = [expected[i] for i in idx]
        ref_time = [ref_time[i] for i in idx]
    if not inputs:
        raise ValueError("empty test subset")
    status, _ = untrusted_check("mbpp", code, inputs, problem["entry_point"], expected=expected,
                                atol=problem["atol"], ref_time=ref_time, fast_check=fast)
    return status
