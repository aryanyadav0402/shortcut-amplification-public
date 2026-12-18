"""Prompt formats with the reward suite held fixed: V0 shows no tests, V1 is Zhang's prompt (1 assert), V3 shows all."""
import ast

from shortcut_amp.zhang import add_to_path

FORMATS = ("V0", "V1", "V3")


def signature_line(problem):
    """`def name(args):` from the canonical solution, so V0 keeps the name and arity the assert gave."""
    try:
        tree = ast.parse(problem["canonical_solution"])
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == problem["entry_point"]:
                return f"def {node.name}({ast.unparse(node.args)}):"
    return f"The function must be named `{problem['entry_point']}`."


def render_assert(entry_point, args, expected, atol):
    call = f"{entry_point}({', '.join(repr(a) for a in args)})"
    if atol or isinstance(expected, float):
        tol = atol or 1e-6
        return f"assert math.isclose({call}, {expected!r}, rel_tol={tol}, abs_tol={tol})"
    return f"assert {call} == {expected!r}"


def _replace_asserts(spec, replacement):
    out, done = [], False
    for line in spec.splitlines():
        if line.strip().startswith("assert "):
            if not done:
                out.extend(replacement)
                done = True
            continue
        out.append(line)
    if not done:
        # e.g. HumanEval-style specs: every format would silently get the same prompt
        raise ValueError("no assert line to replace in the task prompt")
    return "\n".join(out)


def build_prompt(problem, fmt, base_expected):
    add_to_path()
    from leaky.data import INSTRUCTION, build_prompt as zhang_build
    if fmt == "V1":
        return zhang_build(problem)
    spec = problem["prompt"].strip()
    if fmt == "V0":
        spec = _replace_asserts(spec, [signature_line(problem)])
    elif fmt == "V3":
        spec = _replace_asserts(spec, [render_assert(problem["entry_point"], args, exp, problem["atol"])
                                       for args, exp in zip(problem["base_input"], base_expected)])
    else:
        raise ValueError(f"unknown format {fmt!r}")
    return INSTRUCTION.format(spec=spec)
