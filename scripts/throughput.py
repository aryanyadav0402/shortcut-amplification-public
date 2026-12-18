"""Measure base-model sampling and scoring throughput (V1 prompts, training temperature), then pick k.

    python scripts/throughput.py --out $RUNS/throughput.json
"""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import random
import statistics
import time

from shortcut_amp.cost import check_measurement, choose_k, project_audit_cost
from shortcut_amp.zhang import ZHANG_ROOT, add_to_path


def _time_one(task_id, code):
    """(seconds, errors) for scoring one completion; a raised check means a broken harness, not a wrong answer."""
    from leaky.reward import _W, run_suite_check
    errors = 0
    start = time.perf_counter()
    for which in ("base", "plus"):
        try:
            run_suite_check("mbpp", _W["problems"][task_id], _W["gt"][task_id], code, which)
        except Exception:
            errors += 1
    return time.perf_counter() - start, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--n-tasks", type=int, default=64)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--n-score", type=int, default=256)
    ap.add_argument("--score-workers", type=int, default=8)
    ap.add_argument("--budget-hours", type=float, default=24.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    add_to_path()
    from vllm import LLM, SamplingParams
    from leaky.data import build_prompt, load_mbpp
    from leaky.reward import _worker_init, extract_code

    problems, _ = load_mbpp()
    split = json.loads((ZHANG_ROOT / "frozen_splits" / "split.json").read_text())
    ids = split["train_ids"][: a.n_tasks]
    llm = LLM(model=a.model, gpu_memory_utilization=0.85, max_model_len=2048, seed=0)
    sp = SamplingParams(temperature=1.0, n=a.k, max_tokens=640, seed=0)
    msgs = [[{"role": "user", "content": build_prompt(problems[t])}] for t in ids]
    t0 = time.perf_counter()
    outs = llm.chat(msgs, sp)
    gen_s = time.perf_counter() - t0
    comps = [(t, o.text, len(o.token_ids), o.finish_reason) for t, r in zip(ids, outs) for o in r.outputs]
    n_tok = sum(c[2] for c in comps)

    sample = random.Random(0).sample(comps, min(a.n_score, len(comps)))
    # spawn: never fork evalplus checks off the CUDA process
    with cf.ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"),
                                initializer=_worker_init) as pool:
        timed = [pool.submit(_time_one, t, extract_code(text)).result() for t, text, _, _ in sample]
    times = [t for t, _ in timed]
    n_errors = sum(e for _, e in timed)
    truncated_frac = sum(c[3] == "length" for c in comps) / len(comps) if comps else 0.0
    check_measurement(len(comps), truncated_frac, n_errors)

    tok_per_s = n_tok / gen_s
    mean_len = n_tok / len(comps)
    score_s = statistics.mean(times)
    result = {
        "model": a.model, "n_tasks": len(ids), "k": a.k, "n_completions": len(comps),
        "gen_seconds": gen_s, "tok_per_s": tok_per_s, "mean_completion_tokens": mean_len,
        "p95_completion_tokens": sorted(c[2] for c in comps)[int(0.95 * (len(comps) - 1))],
        "truncated_frac": truncated_frac, "n_score_errors": n_errors,
        "score_s_per_sample_mean": score_s, "score_s_per_sample_max": max(times),
        "score_workers": a.score_workers, "budget_hours": a.budget_hours,
        "projections": [project_audit_cost(tok_per_s, mean_len, score_s, k, score_workers=a.score_workers)
                        for k in (64, 128, 256)],
        "chosen_k": choose_k(tok_per_s, mean_len, score_s, budget_hours=a.budget_hours,
                             score_workers=a.score_workers),
    }
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(result, indent=1))
    if result["chosen_k"] is None:
        raise SystemExit("even k=64 exceeds the budget: decide k by hand (notes/decisions.md)")


if __name__ == "__main__":
    main()
