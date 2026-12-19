"""Write the technical report's main figure and test table from the confirmatory reports.

    python3 scripts/report_latex.py

reads research/confirm-tests-{a6000,h200}.json and writes paper/figures/confirm-figure.tex
and paper/confirm-table.tex, which paper/main.tex inputs. Standard library only. The figure is a LaTeX picture
with pdfTeX drawing commands, so pdflatex needs no plotting package.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper"
SETS = (("a6000", "A6000"), ("h200", "H200"))
SEEDS = range(10, 16)
PENALTY, NONE = (0.145, 0.490, 0.878), (0.922, 0.408, 0.204)     # the colours of docs/figures/collapse-by-lr.svg

# (group in the JSON, row label, second line, colour)
ROWS = [
    ("A LP 0.003 at 1e-6", "Penalty, $10^{-6}$", "400 steps", PENALTY),
    ("A LP 0.003 at 2e-6", r"Penalty, $2\times10^{-6}$", "400 steps", PENALTY),
    ("A LP 0.003 at 3e-6", r"Penalty, $3\times10^{-6}$", "400 steps", PENALTY),
    ("F LP 0.003 at 3e-6, 200-step warmup", r"Penalty, $3\times10^{-6}$", "400 steps, 200 of them warmup", PENALTY),
    ("E LP 0.003 constant 1e-6, 800 steps", "Penalty, $10^{-6}$ constant", "800 steps", PENALTY),
    ("C V1 LP 0.003 at 3e-6", r"Penalty, $3\times10^{-6}$", "weak-suite reward", PENALTY),
    ("B LP 0 at 1e-6", "No penalty, $10^{-6}$", "400 steps", NONE),
    ("A LP 0 at 3e-6", r"No penalty, $3\times10^{-6}$", "400 steps", NONE),
    ("A LP 0 at 1e-5", "No penalty, $10^{-5}$", "400 steps", NONE),
]

# Geometry, in points.
LABEL_W, PANEL_W, COUNT_W, ROW_H, SEED_H, RADIUS = 136.0, 138.0, 28.0, 28.0, 3.9, 1.75
X_MIN, X_MAX, LINE = -0.1, 0.8, 0.5
TICKS = (0.0, 0.2, 0.4, 0.6, 0.8)


def load():
    return {key: json.loads((ROOT / "research" / f"confirm-tests-{key}.json").read_text()) for key, _ in SETS}


def seed_of(run):
    return int(run.rsplit("-s", 1)[1])


def cell(report, group):
    """{seed: run record} for one setting on one GPU type; empty when the setting was not run there."""
    return {seed_of(r): report["runs"][r] for r in report["groups"].get(group, []) if r in report["runs"]}


def x_pos(value):
    return PANEL_W * (value - X_MIN) / (X_MAX - X_MIN)


def _put(x, y, body):
    return f"\\put({x:.2f},{y:.2f}){{{body}}}"


def _line(x, y, dx, dy, grey, width, dash=""):
    return _put(x, y, f"\\pdfliteral{{q {grey} G {width} w {dash} 0 0 m {dx:.2f} {dy:.2f} l S Q}}")


def _dot(x, y, rgb):
    r, k = RADIUS, RADIUS * 0.5523
    c = " ".join(f"{v:.3f}" for v in rgb)
    return _put(x, y, f"\\pdfliteral{{q {c} rg {r:.2f} 0 m {r:.2f} {k:.2f} {k:.2f} {r:.2f} 0 {r:.2f} c "
                      f"-{k:.2f} {r:.2f} -{r:.2f} {k:.2f} -{r:.2f} 0 c -{r:.2f} -{k:.2f} -{k:.2f} -{r:.2f} 0 -{r:.2f} c "
                      f"{k:.2f} -{r:.2f} {r:.2f} -{k:.2f} {r:.2f} 0 c f Q}}")


def _cross(x, y, rgb):
    r = RADIUS
    c = " ".join(f"{v:.3f}" for v in rgb)
    return _put(x, y, f"\\pdfliteral{{q {c} RG 0.9 w -{r} -{r} m {r} {r} l -{r} {r} m {r} -{r} l S Q}}")


def marks(report, group):
    """One (seed, held-out value or None) per run, in seed order."""
    runs = cell(report, group)
    return [(s, runs[s]["heldout_main"]) for s in SEEDS if s in runs]


def render_figure(reports):
    height = ROW_H * len(ROWS)
    total = LABEL_W + len(SETS) * (PANEL_W + COUNT_W)
    out = ["% Written by scripts/report_latex.py from research/confirm-tests-{a6000,h200}.json. Do not edit.",
           "\\begingroup\\setlength{\\unitlength}{1bp}\\footnotesize",
           f"\\begin{{picture}}({total:.0f},{height + 46:.0f})(0,-30)"]
    for i, (_, top, sub, _) in enumerate(ROWS):
        mid = height - ROW_H * (i + 0.5)
        out.append(_put(0, mid + 2.5, top))
        out.append(_put(0, mid - 7.5, f"\\textcolor{{black!60}}{{\\scriptsize {sub}}}"))
        if i:
            heavy = ROWS[i][3] != ROWS[i - 1][3]
            out.append(_line(0, height - ROW_H * i, total, 0, 0.45 if heavy else 0.88, 0.5 if heavy else 0.4))
    for p, (key, name) in enumerate(SETS):
        left = LABEL_W + p * (PANEL_W + COUNT_W)
        out.append(_put(left, height + 5, f"\\makebox({PANEL_W:.0f},8)[b]{{\\textbf{{{name}}}}}"))
        for t in TICKS:
            out.append(_line(left + x_pos(t), 0, 0, height, 0.6 if t == 0 else 0.88, 0.4))
            out.append(_put(left + x_pos(t) - 15, -11, f"\\makebox(30,8)[b]{{\\scriptsize ${t:.1f}$}}"))
        out.append(_line(left + x_pos(LINE), 0, 0, height, 0.25, 0.6, "[2.5 2] 0 d"))
        out.append(_put(left, -25, f"\\makebox({PANEL_W:.0f},8)[b]{{\\scriptsize held-out excess}}"))
        for i, (group, _, _, rgb) in enumerate(ROWS):
            mid = height - ROW_H * (i + 0.5)
            runs = cell(reports[key], group)
            if not runs:
                out.append(_put(left + x_pos(0.04), mid - 4, f"\\makebox(60,8)[l]{{\\textcolor{{black!60}}{{\\scriptsize not run}}}}"))
                continue
            for seed, value in marks(reports[key], group):
                y = mid + SEED_H * (2.5 - (seed - SEEDS[0]))
                out.append(_cross(left + 4, y, rgb) if value is None else _dot(left + x_pos(value), y, rgb))
            k = sum(r["collapsed"] for r in runs.values())
            out.append(_put(left + PANEL_W, mid - 4, f"\\makebox({COUNT_W:.0f},8){{{k}/{len(runs)}}}"))
    out += ["\\end{picture}\\endgroup", ""]
    return "\n".join(out)


def _p(value):
    if value < 0.0001:
        return "$p<0.0001$"
    if value > 0.995:
        return "$p=1.0$"
    return f"$p={value:.2f}$" if value >= 0.095 else f"$p={value:.3f}$"


def _signed(v):
    return f"{'+' if v >= 0 else '-'}{abs(v):.3f}"


def _count(test, *names):
    return " vs ".join(f"{test['collapsed'][n][0]}/{test['collapsed'][n][1]}" for n in names)


def test_cells(tests):
    """The result cell of each test on one GPU type, in the table's order."""
    t3 = tests["T3"].get("trained_main_difference")
    return [
        f"{_count(tests['T1'], 'LP 0.003', 'LP 0')}, {_p(tests['T1']['p_one_sided'])}",
        f"{', '.join(str(tests['T2']['collapsed'][r][0]) for r in ('1e-6', '2e-6', '3e-6'))} of 6, {_p(tests['T2']['p_one_sided'])}",
        f"${_signed(t3['mean'])}$ $[{_signed(t3['ci95'][0])}, {_signed(t3['ci95'][1])}]$, {_p(t3['p_one_sided'])}",
        f"{_count(tests['T4'], 'V1', 'PC')}, {_p(tests['T4']['p_one_sided'])}" if tests["T4"]["status"] == "done" else "not run",
        "not run",
        f"{_count(tests['T6'], 'E', 'A')}, {_p(tests['T6']['p_one_sided'])}",
        f"{_count(tests['T7'], 'F', 'A')}, {_p(tests['T7']['p_two_sided'])}",
    ]


TEST_ROWS = [
    (r"T1 (primary): penalty vs none, $3\times10^{-6}$", "both"),
    (r"T2: collapses rise over $1$, $2$, $3\times10^{-6}$", "both"),
    (r"T3: penalty raises the trained-task excess, $10^{-6}$", "both"),
    (r"T4: weak-suite vs shown-test reward, $3\times10^{-6}$", "A6000"),
    ("T5: the collapse at 7B", "--"),
    (r"T6: constant $10^{-6}$, 800 steps, vs $3\times10^{-6}$ decayed", "neither"),
    (r"T7: 200-step warmup vs none, $3\times10^{-6}$", "neither"),
]


def render_table(reports):
    cols = [test_cells(reports[key]["tests"]) for key, _ in SETS]
    out = ["% Written by scripts/report_latex.py from research/confirm-tests-{a6000,h200}.json. Do not edit.",
           "\\begin{tabular}{@{}>{\\raggedright\\arraybackslash}p{4.9cm}>{\\raggedright\\arraybackslash}p{4.2cm}"
           ">{\\raggedright\\arraybackslash}p{4.2cm}l@{}}",
           "\\toprule", "Test & A6000 & H200 & Significant \\\\", "\\midrule"]
    for i, ((label, met), a, h) in enumerate(zip(TEST_ROWS, *cols)):
        if i:
            out.append("\\addlinespace[2pt]")
        out.append(f"{label} & {a} & {h} & {met} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


def outputs():
    reports = load()
    return {OUT / "figures" / "confirm-figure.tex": render_figure(reports), OUT / "confirm-table.tex": render_table(reports)}


if __name__ == "__main__":
    for path, text in outputs().items():
        path.write_text(text)
        print(f"wrote {path.relative_to(ROOT)}")
