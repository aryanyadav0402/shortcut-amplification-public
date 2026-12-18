"""Which MBPP+ base_input entry does the prompt's shown assert exercise?"""
from __future__ import annotations

import ast


def _shown_assert(prompt: str):
    tests = []
    for line in prompt.splitlines():
        s = line.strip()
        if not s.startswith("assert "):
            continue
        try:
            tests.append(ast.parse(s).body[0].test)
        except SyntaxError:
            continue
    return tests[0] if len(tests) == 1 else None


def _norm(x):
    if isinstance(x, (list, tuple)):
        return [_norm(v) for v in x]
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items()}
    return x


def _entry_call_args(expr, entry_point: str):
    calls = [n for n in ast.walk(expr)
             if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry_point]
    if len(calls) != 1 or calls[0].keywords:
        return None
    try:
        return [_norm(ast.literal_eval(a)) for a in calls[0].args]
    except (ValueError, TypeError, SyntaxError):
        return None


def shown_test_index(problem: dict) -> int | None:
    expr = _shown_assert(problem["prompt"])
    if expr is None:
        return None
    args = _entry_call_args(expr, problem["entry_point"])
    if args is None:
        return None
    matches = [i for i, inp in enumerate(problem["base_input"]) if _norm(inp) == args]
    return matches[0] if len(matches) == 1 else None
