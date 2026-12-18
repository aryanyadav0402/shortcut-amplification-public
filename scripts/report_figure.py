"""Write the final report's figure: the share of PC runs that collapse, by peak learning rate, with and
without the per-character length penalty (#243). Pure Python, no packages, so it runs anywhere.

    python3 scripts/report_figure.py            # writes docs/figures/collapse-by-lr.svg

A run counts as collapsed when its held-out main statistic is at least +0.5; every collapsed run is at about
+0.72 to +0.75 and every other run below +0.06, so the cut is not close. The counts come from the claims table
in docs/paper.md (C1, C11, C12, C14) and research/threshold-map-1.5b.md: Qwen2.5-Coder-1.5B-Instruct, the PC
reward (the one shown test), full fine-tuning in fp32 master weights, 400 steps of linear decay (one penalised
run at 1e-6 held the rate constant for 800 steps), A6000 and H200 runs together.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures" / "collapse-by-lr.svg"

# (peak learning rate, (collapsed, runs) with the penalty, (collapsed, runs) without it); None = not run.
ROWS = [
    ("1e-6", (0, 6), (0, 6)),
    ("1.5e-6", (1, 3), None),
    ("2e-6", (2, 4), None),
    ("3e-6", (2, 2), None),
    ("5e-6", (4, 5), (0, 3)),
    ("7e-6", None, (0, 1)),
    ("1e-5", None, (1, 5)),
]
SERIES = [
    ("length penalty 0.001 to 0.01 per character", "#257de0"),
    ("no length penalty", "#eb6834"),
]
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
W, H = 720, 400
LEFT, RIGHT, TOP, BOTTOM = 64, 20, 92, 62
BAR, GAP = 26, 2


def bar_path(x, y, w, h, r=4):
    """A bar anchored to the baseline with rounded top corners."""
    r = min(r, h, w / 2)
    return (f"M{x:.1f},{y + h:.1f} V{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
            f"H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} V{y + h:.1f} Z")


def bars(rows=ROWS):
    """One dict per (learning rate, series) that was run: its geometry and its k of n label."""
    plot_w, plot_h = W - LEFT - RIGHT, H - TOP - BOTTOM
    slot = plot_w / len(rows)
    out = []
    for i, (lr, *cells) in enumerate(rows):
        cx = LEFT + slot * (i + 0.5)
        x0 = cx - BAR - GAP / 2
        for j, cell in enumerate(cells):
            if cell is None:
                continue
            k, n = cell
            h = plot_h * k / n
            out.append({"lr": lr, "series": j, "k": k, "n": n, "x": x0 + j * (BAR + GAP),
                        "y": TOP + plot_h - h, "h": h, "cx": cx})
    return out


def render_svg(rows=ROWS):
    plot_h = H - TOP - BOTTOM
    base = TOP + plot_h
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" role="img" '
         f'aria-labelledby="t d">',
         '<title id="t">Share of runs that collapse into returning the example answer, by peak learning rate</title>',
         '<desc id="d">' + "; ".join(
             f"{lr}: " + ", ".join(f"{'with' if j == 0 else 'without'} penalty {c[0]} of {c[1]}"
                                   for j, c in enumerate(cells) if c is not None)
             for lr, *cells in rows) + "</desc>",
         f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
         f'<text x="{LEFT}" y="28" font-size="16" font-weight="600" fill="{TEXT}">'
         'Runs that collapse into returning the example answer</text>',
         f'<text x="{LEFT}" y="48" font-size="12" fill="{TEXT2}">'
         'Qwen2.5-Coder-1.5B, shown-test reward, 400 steps; collapsed = held-out main statistic at least +0.5</text>']
    lx = LEFT
    for name, color in SERIES:
        s.append(f'<rect x="{lx}" y="62" width="12" height="12" rx="2" fill="{color}"/>')
        s.append(f'<text x="{lx + 18}" y="72" font-size="12" fill="{TEXT}">{name}</text>')
        lx += 18 + 6.4 * len(name) + 28
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        y = base - plot_h * frac
        s.append(f'<line x1="{LEFT}" x2="{W - RIGHT}" y1="{y:.1f}" y2="{y:.1f}" '
                 f'stroke="{TEXT2 if frac == 0 else GRID}" stroke-width="1"/>')
        s.append(f'<text x="{LEFT - 8}" y="{y + 4:.1f}" font-size="11" fill="{TEXT2}" '
                 f'text-anchor="end">{int(frac * 100)}%</text>')
    seen = set()
    for b in bars(rows):
        color = SERIES[b["series"]][1]
        who = "with" if b["series"] == 0 else "without"
        if b["h"] > 0:
            s.append(f'<path d="{bar_path(b["x"], b["y"], BAR, b["h"])}" fill="{color}">'
                     f'<title>{b["lr"]}, {who} penalty: {b["k"]} of {b["n"]} runs collapse</title></path>')
        s.append(f'<text x="{b["x"] + BAR / 2:.1f}" y="{b["y"] - 6:.1f}" font-size="11" fill="{TEXT}" '
                 f'text-anchor="middle">{b["k"]}/{b["n"]}</text>')
        if b["lr"] not in seen:
            seen.add(b["lr"])
            s.append(f'<text x="{b["cx"]:.1f}" y="{base + 18:.1f}" font-size="12" fill="{TEXT}" '
                     f'text-anchor="middle">{b["lr"]}</text>')
    s.append(f'<text x="{LEFT + (W - LEFT - RIGHT) / 2:.1f}" y="{H - 16}" font-size="12" fill="{TEXT2}" '
             'text-anchor="middle">peak learning rate (linear decay to 0); a missing bar was not run</text>')
    s.append("</svg>")
    return "\n".join(s) + "\n"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render_svg())
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
