"""The final report's figure (#243): counts, geometry, and that the committed SVG is the script's output."""
import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("report_figure", ROOT / "scripts" / "report_figure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_counts_match_the_claims_table():
    rows = _script().ROWS
    with_pen = [c for _, c, _ in rows if c is not None]
    without = [c for _, _, c in rows if c is not None]
    assert (sum(k for k, _ in with_pen), sum(n for _, n in with_pen)) == (9, 20)
    assert (sum(k for k, _ in without), sum(n for _, n in without)) == (1, 15)
    assert all(0 <= k <= n for k, n in with_pen + without)


def test_one_bar_label_per_run_cell_and_heights_follow_the_share():
    mod = _script()
    bs = mod.bars()
    assert len(bs) == 9
    full = mod.H - mod.TOP - mod.BOTTOM
    for b in bs:
        assert abs(b["h"] - full * b["k"] / b["n"]) < 1e-9
        assert abs(b["y"] + b["h"] - (mod.TOP + full)) < 1e-9          # anchored to the baseline
    three = [b for b in bs if b["lr"] == "3e-6"]
    assert len(three) == 1 and three[0]["h"] == full


def test_svg_parses_and_labels_every_cell():
    svg = _script().render_svg()
    root = ET.fromstring(svg)
    texts = [t.text for t in root.iter("{http://www.w3.org/2000/svg}text")]
    for label in ("0/6", "1/3", "2/4", "2/2", "4/5", "0/3", "0/1", "1/5"):
        assert label in texts
    assert texts.count("0/6") == 2
    paths = list(root.iter("{http://www.w3.org/2000/svg}path"))
    assert len(paths) == 5                                              # zero-height bars draw no path


def test_committed_figure_is_the_scripts_output():
    mod = _script()
    assert mod.OUT.read_text() == mod.render_svg()
