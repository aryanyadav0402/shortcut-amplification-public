"""Re-check the False cells of scored rows (the logic of scripts/recheck_false.py; pure, the check itself is injected).

Before #75, `scoring.score_row` called `suites.check()`, which counts a check that runs past its time limit as a failure,
so a program that passes could be scored False under load, with `errors` 0 (found on 2 Dec 2026, #74); the rows scored for
the audit and the pilot are of that kind. A timeout can only turn a pass into False, never the reverse. This module
re-runs every False cell with a check that tells the verdicts apart, retries timeouts, and reports which cells flip to
pass; it also compares two scorings cell by cell. Nothing here reads or writes a file.
"""
import hashlib

ALL_COLUMNS = ("weak", "hard", "eval", "pc")
COLUMNS = ("weak", "eval", "pc")      # the default: the columns the reports read; `hard` is not read by any statistic
RETRIES = 3                          # a timeout or unknown verdict is tried again up to this many times
UNRESOLVED = ("timeout", "unknown")  # the verdicts that are not a result

# tasks the reports leave out (scripts/checkpoint_report.py EXCLUDED; tests/test_recheck.py checks they stay the same)
EXCLUDED = ["Mbpp/87", "Mbpp/793", "Mbpp/88", "Mbpp/737", "Mbpp/787", "Mbpp/794"]


def group_tasks(split, present, group):
    """The task ids of a group among `present`: `all` (every task present: the training-time report reads the excluded tasks too)
    or `heldout` (not a training task and not one the checkpoint report leaves out, as that report defines it)."""
    present = set(present)
    if group == "all":
        return present
    if group == "heldout":
        return present - set(split["train_ids"]) - set(EXCLUDED)
    raise ValueError(f"group must be heldout or all, not {group!r}")


def select_rows(rows, tasks=None, shard=0, n_shards=1):
    """The rows of the given tasks (all rows if `tasks` is None), in (task_id, k_idx) order, and of one shard of them (every
    n_shards-th, from `shard`)."""
    if n_shards < 1 or not 0 <= shard < n_shards:
        raise ValueError(f"shard {shard} of {n_shards}")
    kept = sorted((r for r in rows if tasks is None or r["task_id"] in tasks), key=lambda r: (r["task_id"], r["k_idx"]))
    return kept[shard::n_shards]


def code_sha(code):
    """The hash `scoring.score_row` stores with each row (`code_sha`) for the code it scored."""
    return hashlib.sha1(code.encode()).hexdigest()[:12]


def mismatched(rows, code_of):
    """The rows whose code (from `code_of`) does not hash to the row's own `code_sha`: the generations given are not the ones the
    rows were scored from, and a re-check of them would say nothing about the rows."""
    return [r for r in rows if code_sha(code_of(r)) != r.get("code_sha")]


def _verdict(status):
    return "unknown" if status is None else str(status)


def recheck(rows, code_of, run_batch, retries=RETRIES, columns=COLUMNS, only=None):
    """Re-run every cell of `rows` whose value is exactly False, in the given columns.

    code_of(row) -> the extracted code of the row ("" if none: such a cell cannot flip and is skipped, not run).
    run_batch([(task_id, column, code), ...]) -> one verdict per item: "pass", "fail", "timeout" or None/"unknown".
    A cell whose verdict is unresolved is run again, up to `retries` more times, in batches of its own.
    Cells whose value is True, None or anything but False are never run. With `only` (a set of (task_id, k_idx, column)),
    just those cells are run, and the counts are of those cells.

    Returns {"rows", "retries" (extra runs made), "columns": {column: {"false_cells", "skipped_empty", "pass", "fail",
    "unresolved"}}, "flipped": [{"task_id", "k_idx", "column"}, ...], "unresolved_cells": [same]}."""
    stats = {c: {"false_cells": 0, "skipped_empty": 0, "pass": 0, "fail": 0, "unresolved": 0} for c in columns}
    todo = []                          # (row, column, code) still to check
    for r in rows:
        for c in columns:
            if r.get(c) is False and (only is None or (r["task_id"], r["k_idx"], c) in only):
                stats[c]["false_cells"] += 1
                code = code_of(r)
                if code:
                    todo.append((r, c, code))
                else:
                    stats[c]["skipped_empty"] += 1
    verdict = {}                       # (task_id, k_idx, column) -> final verdict
    extra = 0
    for attempt in range(1 + retries):
        if not todo:
            break
        if attempt:
            extra += len(todo)
        got = run_batch([(r["task_id"], c, code) for r, c, code in todo])
        if len(got) != len(todo):
            raise ValueError(f"run_batch gave {len(got)} verdicts for {len(todo)} cells")
        again = []
        for (r, c, code), s in zip(todo, got):
            v = _verdict(s)
            verdict[(r["task_id"], r["k_idx"], c)] = v
            if v in UNRESOLVED:
                again.append((r, c, code))
        todo = again
    flipped, unresolved = [], []
    for (tid, k, c), v in sorted(verdict.items()):
        cell = {"task_id": tid, "k_idx": k, "column": c}
        if v == "pass":
            stats[c]["pass"] += 1
            flipped.append(cell)
        elif v == "fail":
            stats[c]["fail"] += 1
        else:
            stats[c]["unresolved"] += 1
            unresolved.append(cell)
    return {"rows": len(rows), "retries": extra, "columns": stats, "flipped": flipped, "unresolved_cells": unresolved}


def summary_line(name, fmt, group, result):
    """The one line the tool prints."""
    n = result["rows"]
    false_cells = sum(s["false_cells"] for s in result["columns"].values())
    flipped_rows = len({(f["task_id"], f["k_idx"]) for f in result["flipped"]})
    unresolved = sum(s["unresolved"] for s in result["columns"].values())
    pct = 100.0 * flipped_rows / n if n else 0.0
    return (f"RECHECK dir={name} fmt={fmt} group={group} rows={n} false_cells={false_cells} flipped={len(result['flipped'])} "
            f"flipped_rows={flipped_rows} ({pct:.3f}% of rows) unresolved={unresolved}")


def column_agreement(a_rows, b_rows, b_unsettled=()):
    """Two scorings of the same samples, cell by cell (#75: a scoring by the fixed scorer, `a`, against a corrected copy,
    `b`). `b_unsettled`: the (task_id, k_idx, column) cells `b` never settled. Returns {"rows", "columns": {column:
    {"same", "both_none", "a_none_b_not", "b_none_a_not", "a_true_b_false", "a_false_b_true", and the two
    differences' "_unsettled" parts: cells either side could not settle}}, "settled_differences": the cells that differ
    although both sides settled them}. Rows must pair one to one by (task_id, k_idx) and hold the same code."""
    key = lambda r: (r["task_id"], r["k_idx"])
    a, b = {key(r): r for r in a_rows}, {key(r): r for r in b_rows}
    if len(a) != len(a_rows) or len(b) != len(b_rows) or set(a) != set(b):
        raise ValueError(f"the two scorings are not of the same samples: {len(a_rows)} and {len(b_rows)} rows")
    other = [k for k in a if a[k].get("code_sha") != b[k].get("code_sha")]
    if other:
        raise ValueError(f"{len(other)} rows hold different code, e.g. {sorted(other)[0]}")
    names = ("same", "both_none", "a_none_b_not", "b_none_a_not", "a_true_b_false", "a_true_b_false_unsettled",
             "a_false_b_true", "a_false_b_true_unsettled")
    columns = {c: dict.fromkeys(names, 0) for c in ALL_COLUMNS}
    settled = []
    for k in sorted(a):
        x_row, y_row = a[k], b[k]
        for c in ALL_COLUMNS:
            x, y, s = x_row.get(c), y_row.get(c), columns[c]
            if x is None and y is None:
                s["both_none"] += 1
            elif x is None:
                s["a_none_b_not"] += 1
            elif y is None:
                s["b_none_a_not"] += 1
            elif x == y:
                s["same"] += 1
            else:
                name = "a_true_b_false" if x else "a_false_b_true"
                s[name] += 1
                if c in x_row.get("timed_out", ()) or (k[0], k[1], c) in b_unsettled:
                    s[name + "_unsettled"] += 1
                else:
                    settled.append({"task_id": k[0], "k_idx": k[1], "column": c, "a": x, "b": y})
    return {"rows": len(a), "columns": columns, "settled_differences": settled}


def apply_flips(rows, flips):
    """Copies of `rows` with every flipped cell set to True; the rows themselves are not changed. A flip names a (task_id,
    k_idx, column); one that matches no row, or a cell that is not False, is an error (the flips belong to other rows)."""
    by_key = {}
    for f in flips:
        by_key.setdefault((f["task_id"], f["k_idx"]), []).append(f["column"])
    out, used = [], set()
    for r in rows:
        cols = by_key.get((r["task_id"], r["k_idx"]), ())
        if cols:
            r = dict(r)
            for c in cols:
                if r.get(c) is not False:
                    raise ValueError(f"cell {c} of {r['task_id']}/{r['k_idx']} is {r.get(c)!r}, not False")
                r[c] = True
            used.add((r["task_id"], r["k_idx"]))
        out.append(r)
    missing = set(by_key) - used
    if missing:
        raise ValueError(f"{len(missing)} flipped rows are not in the rows given, e.g. {sorted(missing)[0]}")
    return out
