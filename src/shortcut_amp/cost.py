"""Project base-audit cost from measured throughput and pick the per-task sample count."""
MBPP_TASKS = 378
AUDIT_FORMATS = 3  # V0, V1, V3; PC re-scores the V1 samples


def project_audit_cost(tok_per_s, mean_completion_tokens, score_s_per_sample, k,
                       n_tasks=MBPP_TASKS, n_formats=AUDIT_FORMATS, score_workers=4):
    if tok_per_s <= 0 or mean_completion_tokens <= 0 or score_s_per_sample <= 0 or k <= 0 or score_workers <= 0:
        raise ValueError("throughput inputs must be positive")
    n = n_tasks * n_formats * k
    return {
        "k": k,
        "n_samples": n,
        "gen_gpu_hours": n * mean_completion_tokens / tok_per_s / 3600,
        "score_wall_hours": n * score_s_per_sample / score_workers / 3600,
    }


def choose_k(tok_per_s, mean_completion_tokens, score_s_per_sample, budget_hours=24.0,
             candidates=(64, 128, 256), **kw):
    best = None
    for k in sorted(candidates):
        c = project_audit_cost(tok_per_s, mean_completion_tokens, score_s_per_sample, k, **kw)
        if c["gen_gpu_hours"] <= budget_hours and c["score_wall_hours"] <= budget_hours:
            best = k
    return best


def check_measurement(n_completions, truncated_frac, n_score_errors, max_truncated_frac=0.2):
    """Refuse to project from a run that measured something other than normal generation and scoring."""
    if n_completions <= 0:
        raise ValueError("no completions were generated")
    if truncated_frac >= max_truncated_frac:
        raise ValueError(f"{truncated_frac:.0%} of completions hit the token cap")
    if n_score_errors:
        raise ValueError(f"{n_score_errors} scoring calls raised; the harness is broken, not fast")
