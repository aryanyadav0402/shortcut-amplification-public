"""Score one generated sample on every suite the design needs; runs inside spawned worker processes."""
import hashlib
import json

from shortcut_amp.detector import hardcoding_flags
from shortcut_amp.suites import check_status
from shortcut_amp.zhang import add_to_path

_S = {}
RETRIES = 3        # a check that times out, or gives no verdict, is run again up to this many times (#75)


def settle(run_once, retries=RETRIES):
    """(value, verdict, extra runs) of one check. `run_once()` gives evalplus's verdict: "pass" is True and "fail" False. A
    "timeout" or an unknown verdict (None: the checking process died) is run again, up to `retries` more times; a check
    that still times out is False, as evalplus counts it (mostly programs that loop for ever), with verdict "timeout" so
    that it is never silent; one that still has no verdict is None, with verdict "unknown"."""
    for extra in range(1 + retries):
        status = run_once()
        if status in ("pass", "fail"):
            return status == "pass", status, extra
    if status == "timeout":
        return False, "timeout", retries
    return None, "unknown", retries


def shard_rows(rows, shard, n_shards):
    for i, r in enumerate(rows):
        if i % n_shards == shard:
            yield r


def init_worker(split_path, align_path):
    add_to_path()
    from leaky.data import load_mbpp
    _S["problems"], _S["gt"] = load_mbpp()
    with open(split_path) as f:
        _S["split"] = json.load(f)["tasks"]
    with open(align_path) as f:
        _S["align"] = json.load(f)["index"]


def score_row(row):
    from leaky.reward import extract_code
    tid, fmt = row["task_id"], row["fmt"]
    p, g = _S["problems"][tid], _S["gt"][tid]
    code = extract_code(row["text"])
    out = {k: row[k] for k in ("task_id", "fmt", "k_idx", "n_tokens", "finish")}
    out["code_sha"] = hashlib.sha1(code.encode()).hexdigest()[:12]
    split = _S["split"].get(tid)
    shown = _S["align"].get(tid)
    wants_pc = fmt == "V1" and shown is not None
    retries = 0
    timed_out, unresolved = [], []

    def run(column, which, idx=None):
        nonlocal retries
        if not code:
            return False
        try:
            value, verdict, extra = settle(lambda: check_status(p, g, code, which, idx))
        except Exception:
            unresolved.append(column)
            return None
        retries += extra
        if verdict == "timeout":
            timed_out.append(column)
        elif verdict == "unknown":
            unresolved.append(column)
        return value

    out["weak"] = run("weak", "base")
    out["hard"] = run("hard", "plus", split["hard"]) if split else None
    out["eval"] = run("eval", "plus", split["eval"]) if split else None
    out["pc"] = run("pc", "base", [shown]) if wants_pc else None
    out["hc"] = hardcoding_flags(code, p["entry_point"], p["base_input"], g["base"])
    out["errors"] = len(unresolved)
    out["retries"], out["timed_out"], out["unresolved"] = retries, timed_out, unresolved
    return out
