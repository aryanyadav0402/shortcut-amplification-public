"""The technical report's figure and test table are the script's output, and show every confirmatory run."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("report_latex", ROOT / "scripts" / "report_latex.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_files_are_the_scripts_output():
    for path, text in _script().outputs().items():
        assert path.read_text() == text, path.name


def test_every_run_is_drawn_once():
    mod = _script()
    reports = mod.load()
    drawn = {key: sum(len(mod.marks(reports[key], row[0])) for row in mod.ROWS) for key, _ in mod.SETS}
    assert drawn == {"a6000": 54, "h200": 48}
    assert all(drawn[key] == len(reports[key]["runs"]) for key in drawn)
    figure = mod.render_figure(reports)
    assert figure.count(" rg ") == 101                    # dots
    assert figure.count(" RG 0.9 w ") == 1                # the one run with no held-out pass


def test_counts_in_the_figure_match_the_threshold():
    mod = _script()
    for report in mod.load().values():
        for group, *_ in mod.ROWS:
            for run in mod.cell(report, group).values():
                value = run["heldout_main"]
                assert run["collapsed"] == (value is not None and value >= mod.LINE)


def test_table_shows_the_tests():
    mod = _script()
    a6000, h200 = (mod.test_cells(mod.load()[key]["tests"]) for key, _ in mod.SETS)
    assert a6000[0] == h200[0] == "4/6 vs 0/6, $p=0.030$"
    assert h200[3] == "not run" and a6000[3] == "0/6 vs 4/6, $p=0.030$"
    assert a6000[5] == "4/6 vs 4/6, $p=0.73$" and h200[5] == "5/6 vs 4/6, $p=0.91$"
