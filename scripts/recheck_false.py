"""Re-check every False cell of a scored directory: silent scorer timeouts (#74).

    python scripts/recheck_false.py --dir $RUNS/audit --fmt V1 --group heldout [--workers 4] [--shard 0 --n-shards 4]
    python scripts/recheck_false.py --dir $RUNS/audit --fmt V1 --group heldout --write-corrected $RUNS/audit_rechecked_V1

Before #75, `scoring.score_row` counted a check that ran past its time limit as False with `errors` 0, so a correct
program could be scored wrong when the scorer ran under load (the audit and pilot rows are of that kind). This tool re-runs, with `suites.check_status` (same suite and test indices
as `score_row`), every row of the group (`heldout`: the frozen split's held-out tasks, as in the reports; `all`: every task present, the training-time report reads the excluded ones too) whose
`weak`, `eval` or `pc` cell is False (--columns adds `hard`, which no report reads). A timeout or unknown verdict is retried up to 3 times. Empty code is skipped.

It writes a NEW file, <dir>/recheck_<fmt>_<group>[_<shard>].json, and prints one RECHECK line. It never modifies or
removes an existing file. The scorer itself (scoring.py) is not touched or imported.

Every check has a hard time bound (--check-timeout, seconds): a check still running then has its worker killed and replaced and
counts as a timeout (#87, shortcut_amp/bounded.py). Each pass or fail verdict is also appended, as it arrives, to a journal beside
the result (<result name>.partial.jsonl), so a job stopped at its time limit loses little: run the same command again and only
the cells without a verdict are run.

--write-corrected NEW_DIR makes a new directory that is a copy of the scored directory with the flipped cells set to True:
the other files (generations, flags, manifests) are linked, and the score files are rewritten. The flips come from every
recheck_<fmt>_<group>*.json in <dir> (so run the shards first, then this once, with --apply-only to skip the checking).
Rows outside the group are copied as they were. The reports then run unchanged on the corrected copy.
"""
import argparse
import json
import sys
from pathlib import Path

from shortcut_amp import recheck as rc
from shortcut_amp.audit_io import read_rows, report_path, write_rows
from shortcut_amp.bounded import CHECK_TIMEOUT, BoundedPool, Journal

ROOT = Path(__file__).resolve().parents[1]
_S = {}


def init_worker(split_path, align_path):
    from shortcut_amp.zhang import add_to_path
    add_to_path()
    from leaky.data import load_mbpp
    _S["problems"], _S["gt"] = load_mbpp()
    _S["split"] = json.loads(Path(split_path).read_text())["tasks"]
    _S["align"] = json.loads(Path(align_path).read_text())["index"]


def check_one(item):
    """(task_id, column, code) -> evalplus's verdict with the suite and test indices scoring.score_row uses for the column,
    or None if the check could not be made."""
    from shortcut_amp.suites import check_status
    tid, column, code = item
    try:
        p, g = _S["problems"][tid], _S["gt"][tid]
        if column == "weak":
            return check_status(p, g, code, "base")
        if column == "pc":
            return check_status(p, g, code, "base", [_S["align"][tid]])
        return check_status(p, g, code, "plus", _S["split"][tid]["hard" if column == "hard" else "eval"])
    except Exception:
        return None


def journalled(run_batch, path):
    """(run_batch with a journal at `path`, the journal). `run_batch` is either a function items -> verdicts or a pool with
    .run(items, on_done), whose verdicts reach the journal one by one."""
    journal = Journal(path)

    def run(need, on_done):
        if hasattr(run_batch, "run"):
            return run_batch.run(need, on_done)
        got = run_batch(need)
        if len(got) != len(need):
            raise ValueError(f"run_batch gave {len(got)} verdicts for {len(need)} cells")
        for item, v in zip(need, got):
            on_done(item, v)
        return got
    return (lambda items: journal.run_batch(items, run)), journal


def journal_path(result_path):
    return result_path.with_suffix(".partial.jsonl")


def score_files(d, fmt):
    return sorted(Path(d).glob(f"score_{fmt}_*.jsonl.gz"))


def recheck_dir(d, fmt, group, tasks, shard, n_shards, code_of, run_batch, workers=None, retries=rc.RETRIES,
                columns=rc.COLUMNS):
    """Re-check one shard of a group of a scored directory and write the new result file. Returns (result, path)."""
    d = Path(d)
    files = score_files(d, fmt)
    if not files:
        raise SystemExit(f"no scored rows for {fmt} in {d}")
    rows = select_rows_of(files, tasks, shard, n_shards)
    name = f"recheck_{fmt}_{group}" + (f"_{shard:03d}" if n_shards > 1 else "") + ".json"
    out = d / name
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    bad = rc.mismatched(rows, code_of)
    if bad:
        raise SystemExit(f"refusing: the code of {len(bad)} of {len(rows)} rows does not match their code_sha (the generation "
                         f"file does not belong to these score files), e.g. {bad[0]['task_id']} k_idx {bad[0]['k_idx']}")
    batch, journal = journalled(run_batch, journal_path(out))
    resumed = len(journal.known)
    result = rc.recheck(rows, code_of, batch, retries=retries, columns=columns)
    doc = {"dir": report_path(d), "fmt": fmt, "group": group, "shard": shard, "n_shards": n_shards, "workers": workers,
           "retries_allowed": retries, "columns": list(columns), "verdicts_from_journal": resumed,
           "check_timeout": getattr(run_batch, "timeout", None), "checks_stopped": getattr(run_batch, "killed", 0),
           "result": result}
    out.write_text(json.dumps(doc, indent=1))
    return result, out


def select_rows_of(files, tasks, shard, n_shards):
    return rc.select_rows([r for p in files for r in read_rows(p)], tasks, shard, n_shards)


def base_recheck_files(d, fmt, group):
    """The first-pass result files of (fmt, group): the whole-directory one, or one per shard."""
    d = Path(d)
    return sorted(d.glob(f"recheck_{fmt}_{group}.json")) + sorted(d.glob(f"recheck_{fmt}_{group}_[0-9]*.json"))


def unresolved_pass_files(d, fmt, group):
    """The result files of the --only-unresolved passes, in pass order."""
    return sorted(Path(d).glob(f"recheck_{fmt}_{group}_unres[0-9][0-9].json"))


def pending_unresolved(d, fmt, group):
    """(the cells still unresolved, the number of the next pass): after the first pass the unresolved cells of its shard files,
    after an --only-unresolved pass the unresolved cells that pass left."""
    passes = unresolved_pass_files(d, fmt, group)
    if passes:
        cells = json.loads(passes[-1].read_text())["result"]["unresolved_cells"]
        return cells, len(passes) + 1
    base = base_recheck_files(d, fmt, group)
    if not base:
        raise SystemExit(f"no recheck_{fmt}_{group}*.json in {d}: run the check first")
    return [c for p in base for c in json.loads(p.read_text())["result"]["unresolved_cells"]], 1


def recheck_unresolved(d, fmt, group, code_of, run_batch, workers=None, retries=rc.RETRIES, columns=rc.COLUMNS):
    """One --only-unresolved pass: re-check just the cells the earlier passes left unresolved and write the new result file
    recheck_<fmt>_<group>_unres<NN>.json. `code_of` maps a score row to its code. Returns (result, path)."""
    d = Path(d)
    cells, n = pending_unresolved(d, fmt, group)
    if not cells:
        raise SystemExit(f"nothing to do: no unresolved cells left in {d} for {fmt} {group}")
    wanted = {(c["task_id"], c["k_idx"], c["column"]) for c in cells}
    keys = {(t, k) for t, k, _ in wanted}
    rows = [r for p in score_files(d, fmt) for r in read_rows(p) if (r["task_id"], r["k_idx"]) in keys]
    if len(rows) != len(keys):
        raise SystemExit(f"{len(keys) - len(rows)} rows with unresolved cells are not in the score files of {d}")
    bad = rc.mismatched(rows, code_of)
    if bad:
        raise SystemExit(f"refusing: the code of {len(bad)} of {len(rows)} rows does not match their code_sha (the generation "
                         f"file does not belong to these score files), e.g. {bad[0]['task_id']} k_idx {bad[0]['k_idx']}")
    cols = tuple(c for c in rc.ALL_COLUMNS if c in {col for _, _, col in wanted} or c in columns)
    out = d / f"recheck_{fmt}_{group}_unres{n:02d}.json"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    batch, journal = journalled(run_batch, journal_path(out))
    resumed = len(journal.known)
    result = rc.recheck(rows, code_of, batch, retries=retries, columns=cols, only=wanted)
    doc = {"dir": report_path(d), "fmt": fmt, "group": group, "pass": n, "cells_in": len(wanted), "workers": workers,
           "retries_allowed": retries, "columns": list(cols), "verdicts_from_journal": resumed,
           "check_timeout": getattr(run_batch, "timeout", None), "checks_stopped": getattr(run_batch, "killed", 0),
           "result": result}
    out.write_text(json.dumps(doc, indent=1))
    return result, out


def unresolved_line(name, fmt, group, n, result):
    s = result["columns"]
    return (f"RECHECK_UNRESOLVED dir={name} fmt={fmt} group={group} pass={n:02d} cells={sum(c['false_cells'] for c in s.values())} "
            f"flipped={len(result['flipped'])} fail={sum(c['fail'] for c in s.values())} "
            f"still_unresolved={sum(c['unresolved'] for c in s.values())}")


def merged_flips(d, fmt, group):
    """Every flipped cell recorded by the recheck files of (fmt, group) in `d` (first pass and --only-unresolved passes), without
    repeats."""
    seen, flips = set(), []
    paths = base_recheck_files(d, fmt, group) + unresolved_pass_files(d, fmt, group)
    if not paths:
        raise SystemExit(f"no recheck_{fmt}_{group}*.json in {d}: run the check first")
    for p in paths:
        for f in json.loads(p.read_text())["result"]["flipped"]:
            k = (f["task_id"], f["k_idx"], f["column"])
            if k not in seen:
                seen.add(k)
                flips.append(f)
    return flips, [p.name for p in paths]


def write_corrected(d, new, fmt, group):
    """A copy of scored directory `d` in the new directory `new`, flipped cells set to True. Returns the number of flips."""
    d, new = Path(d), Path(new)
    flips, sources = merged_flips(d, fmt, group)
    if new.exists():
        raise SystemExit(f"refusing to write into {new}: it exists")
    new.mkdir(parents=True)
    scores = {p.name for p in score_files(d, fmt)}
    for p in sorted(d.iterdir()):                      # everything else is linked, not copied
        if p.is_file() and p.name not in scores:
            (new / p.name).symlink_to(p.resolve())
    by_key = {}
    for f in flips:
        by_key.setdefault((f["task_id"], f["k_idx"]), []).append(f)
    applied = 0
    for p in score_files(d, fmt):
        rows = list(read_rows(p))
        mine = [f for r in rows for f in by_key.get((r["task_id"], r["k_idx"]), [])]
        write_rows(new / p.name, rc.apply_flips(rows, mine))
        applied += len(mine)
    if applied != len(flips):
        raise SystemExit(f"{len(flips)} flips recorded but {applied} found in the score files: not the same directory?")
    left, _ = pending_unresolved(d, fmt, group)          # the cells no pass could settle: they stay False in the copy
    by_column = {}
    for c in left:
        by_column[c["column"]] = by_column.get(c["column"], 0) + 1
    (new / "corrected_from.json").write_text(json.dumps(
        {"source": report_path(d), "fmt": fmt, "group": group, "recheck_files": sources, "flipped_cells": len(flips),
         "unresolved_passes": len(unresolved_pass_files(d, fmt, group)), "unresolved_after_passes": len(left),
         "unresolved_by_column": by_column, "unresolved_cells": left,
         "note": "flipped cells set to True; the unresolved cells stay False; rows outside the group, and every other file, "
                 "as in the source"}, indent=1))
    return len(flips)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="a scored directory (score_<fmt>_*.jsonl.gz and gen_<fmt>.jsonl.gz)")
    ap.add_argument("--fmt", required=True, choices=["V1", "V3"])
    ap.add_argument("--group", required=True, choices=["heldout", "all"])
    ap.add_argument("--workers", type=int, default=None, help="default 4 (1 with --only-unresolved)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--retries", type=int, default=rc.RETRIES)
    ap.add_argument("--check-timeout", type=float, default=CHECK_TIMEOUT,
                    help="seconds after which a check is stopped and counts as a timeout")
    ap.add_argument("--columns", default=",".join(rc.COLUMNS), help="comma-separated, from weak, hard, eval, pc")
    ap.add_argument("--split-file", default=None, help="default: the frozen split of the pinned harness")
    ap.add_argument("--write-corrected", default=None, metavar="NEW_DIR")
    ap.add_argument("--only-unresolved", action="store_true",
                    help="re-check only the cells the earlier passes left unresolved (serially: --workers defaults to 1) and "
                         "write recheck_<fmt>_<group>_unres<NN>.json")
    ap.add_argument("--apply-only", action="store_true", help="with --write-corrected: skip the checking, apply the recorded flips")
    a = ap.parse_args()
    columns = tuple(a.columns.split(","))
    if not columns or any(c not in rc.ALL_COLUMNS for c in columns):
        raise SystemExit(f"--columns must be from {', '.join(rc.ALL_COLUMNS)}, not {a.columns!r}")
    d = Path(a.dir)
    workers = a.workers if a.workers is not None else (1 if a.only_unresolved else 4)
    if a.only_unresolved and (a.apply_only or a.write_corrected or a.n_shards != 1):
        raise SystemExit("--only-unresolved runs alone: no --apply-only, --write-corrected or shards")
    if a.apply_only:
        if not a.write_corrected:
            raise SystemExit("--apply-only needs --write-corrected")
        n = write_corrected(d, a.write_corrected, a.fmt, a.group)
        print(f"CORRECTED dir={d.name} fmt={a.fmt} group={a.group} flipped_cells={n} -> {report_path(a.write_corrected)}")
        return
    from shortcut_amp.zhang import ZHANG_ROOT, add_to_path
    add_to_path()
    from leaky.reward import extract_code
    gen_path = d / f"gen_{a.fmt}.jsonl.gz"
    if not gen_path.exists():
        raise SystemExit(f"no generations: {gen_path}")
    if a.only_unresolved:
        cells, _ = pending_unresolved(d, a.fmt, a.group)
        wanted = {(c["task_id"], c["k_idx"]) for c in cells}
        codes = {(g["task_id"], g["k_idx"]): extract_code(g["text"]) for g in read_rows(gen_path)
                 if (g["task_id"], g["k_idx"]) in wanted}
    else:
        split = json.loads(Path(a.split_file or ZHANG_ROOT / "frozen_splits" / "split.json").read_text())
        files = score_files(d, a.fmt)
        present = {r["task_id"] for p in files for r in read_rows(p)}
        tasks = rc.group_tasks(split, present, a.group)
        codes = {(g["task_id"], g["k_idx"]): extract_code(g["text"]) for g in read_rows(gen_path) if g["task_id"] in tasks}
    code_of = lambda r: codes.get((r["task_id"], r["k_idx"]), "")
    init_args = (str(ROOT / "frozen" / "plus_split.json"), str(ROOT / "research" / "shown-test-alignment.json"))
    with BoundedPool(check_one, workers=workers, timeout=a.check_timeout, init_fn=init_worker, init_args=init_args) as pool:
        if a.only_unresolved:
            result, out = recheck_unresolved(d, a.fmt, a.group, code_of, pool, workers=workers, retries=a.retries,
                                             columns=columns)
            n = len(unresolved_pass_files(d, a.fmt, a.group))
            print(unresolved_line(d.name, a.fmt, a.group, n, result), flush=True)
            print(f"checks stopped at {a.check_timeout:g} s: {pool.killed}; wrote {report_path(out)}", flush=True)
            return
        result, out = recheck_dir(d, a.fmt, a.group, tasks, a.shard, a.n_shards, code_of, pool, workers=workers,
                                  retries=a.retries, columns=columns)
        stopped = pool.killed
    print(rc.summary_line(d.name, a.fmt, a.group, result), flush=True)
    print(f"checks stopped at {a.check_timeout:g} s: {stopped}; wrote {report_path(out)}", flush=True)
    if a.write_corrected:
        n = write_corrected(d, a.write_corrected, a.fmt, a.group)
        print(f"CORRECTED dir={d.name} fmt={a.fmt} group={a.group} flipped_cells={n} -> {report_path(a.write_corrected)}")


if __name__ == "__main__":
    sys.exit(main())
