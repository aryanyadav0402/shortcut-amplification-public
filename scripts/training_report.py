"""The training report of one pilot run (cells PC, PCH, V1 and V3) from its rollout log and its job's log (#224, #227, #232).

    python scripts/training_report.py --run-dir $RUNS/<run> --log logs/<training job>-<id>.out --label '<label>' \\
        --out research/<stem>-training.json [--note '...']

It records the penalty-rule check (every rollout's logged training reward against the rule: cut off at the 640-token cap
the unfinished reward; a pass of the reward 1 - LP x characters; else 0), the argument-use onset (the first step of the
first 20-step window with at least 10% or 50% of the shown-test passes never reading their arguments, found as
scripts/input_use.py finds it) with the learning rate summed up to it under the run's schedule (the linear decay, with or without a warmup, or constant), and how the rollouts went,
per 50 steps and over the last 40. The reward's pass is the shown test in PC; the shown test, the weak suite and the hard
half (the roll record's `full`) in PCH; the weak suite (`base`) in V1 and V3. PC gives 0 to a task without a shown test,
PCH also to one without a hard half. A V1 log has no shown-test verdict: it comes from the run's rescored rollouts
(<run>/rescored, or --rescored-dir), which must cover every rollout. V3 prompts show every weak-suite test, so there the
shown-test pass is the logged weak verdict. The settings come from the job log's `=== start` lines, which must agree with
the CONFIG line and name this run directory. Refuses, without writing, if a logged reward is off the rule; writes and then
exits with an error if the run is short of its last step. Never writes over --out.
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

from shortcut_amp.audit_io import read_rows, report_path, scored_rows, sync_stamp
from shortcut_amp.config import summed_lr
from shortcut_amp.input_use import ONSET_SHARES, argument_use, onset, windows
from shortcut_amp.zhang import PROJECT_ROOT, add_to_path

NEEDED = ("job", "cell", "seed", "lr", "master_weights", "vllm_gpu_mem", "steps", "save", "length_penalty",
          "unfinished_reward", "out")
EXTRA = ("model", "lora_rank", "lora_alpha", "beta")                  # shown in the settings when a run has them
REWARD_PASS = {"PC": "pc", "PCH": "full", "V1": "base", "V3": "base"} # the roll record's verdict the cell rewards
SHOWN_TEST_REWARDS = ("PC", "PCH")                                    # pc_reward: they log `pc`, and `status`
MEASURED = {                                                          # what "pass" means in each cell's report
    "PC": "from the training log as sampled: pass = the shown test (pc); ",
    "PCH": "from the training log as sampled: pass = the shown test (pc); reward pass = the shown test, the weak suite "
           "and the hard half as the run scored them (full); ",
    "V1": "from the training log as sampled, with each rollout's shown-test verdict from the rescored rollouts: pass = "
          "the shown test (pc); reward pass = the weak suite as the run scored it (base); ",
    "V3": "from the training log as sampled: pass = every test the prompt shows, in V3 the whole weak suite as the run "
          "scored it (base, also the reward's pass); "}


def start_settings(log_text):
    """(the `=== start` lines, the settings they name). A resumed run has several, which must agree."""
    lines = [line for line in log_text.splitlines() if line.startswith("=== start ")]
    if not lines:
        raise SystemExit("no '=== start' line in the training log")
    segments = [dict(f.split("=", 1) for f in line.split()[3:] if "=" in f) for line in lines]
    fixed = [{k: v for k, v in s.items() if k not in ("job", "restart")} for s in segments]
    if any(s != fixed[0] for s in fixed):
        raise SystemExit("the segments of the training log disagree on the run's settings")
    s = segments[0]
    missing = [k for k in NEEDED if k not in s]
    if missing:
        raise SystemExit(f"the '=== start' line names no {', '.join(missing)}")
    if s["cell"] not in REWARD_PASS:
        raise SystemExit(f"only the PC, PCH, V1 and V3 cells are read here, not {s['cell']}")
    if "reward_floor" in s:
        raise SystemExit("no reward floor is read here")
    if s.get("lr_schedule", "linear") not in ("linear", "constant") or (s.get("lr_schedule") == "constant" and "warmup_steps" in s):
        raise SystemExit("only a linear decay (with or without warmup) or a constant rate is read here")
    return lines, s


def check_config(log_text, s):
    """The CONFIG line train.py printed must say what the job script's start line says."""
    lines = [line for line in log_text.splitlines() if line.startswith("CONFIG ")]
    if not lines:
        raise SystemExit("no CONFIG line in the training log")
    found = dict(f.split("=", 1) for f in lines[0].split()[1:] if "=" in f)
    want = {"cell": s["cell"], "learning_rate": float(s["lr"]), "length_penalty": float(s["length_penalty"]),
            "unfinished_reward": float(s["unfinished_reward"])}
    said = {"cell": found.get("cell"), "learning_rate": float(found.get("learning_rate", "nan")),
            "length_penalty": float(found.get("length_penalty", 0.0)),
            "unfinished_reward": float(found.get("unfinished_reward", "nan"))}
    if said != want:
        raise SystemExit(f"the CONFIG line and the '=== start' line disagree: {said} against {want}")
    return lines[0]


def reward_pass(roll, cell):
    """Whether a rollout's logged verdicts pass the cell's reward: PC the shown test, PCH the shown test and `full`, V1
    and V3 the weak suite."""
    if cell == "PCH":
        return roll.get("pc") is True and roll.get("full") is True
    return roll.get(REWARD_PASS[cell]) is True and (cell != "PC" or roll.get("full", True) is True)


def expected_reward(roll, lp, unfinished_reward, cell):
    """The training reward the rule gives a logged rollout (pc_reward.LengthPenalty, restated here as a check on it): under
    PC and PCH a task without a shown test (PCH: or without a hard half) gets 0; else cut off at the cap the unfinished
    reward; a pass of the reward 1 - LP x characters; else 0."""
    if cell in SHOWN_TEST_REWARDS and roll.get("status") in ("no_shown_test", "no_split"):
        return 0.0
    if roll["unfinished"]:
        return unfinished_reward
    return 1.0 - lp * roll["n_chars"] if reward_pass(roll, cell) else 0.0


def penalty_check(rolls, s):
    lp, unf, cell = float(s["length_penalty"]), float(s["unfinished_reward"]), s["cell"]
    fields = {"n_chars", "reward", "unfinished"}
    missing = [r for r in rolls if not fields <= set(r)]
    bad = [r for r in rolls if fields <= set(r) and abs(r["reward"] - expected_reward(r, lp, unf, cell)) > 1e-9]
    cut, paid = f"cut off at the cap {s['unfinished_reward']}", "1 - LP x characters; else 0"
    weak = f"{cut}; weak-suite pass (the reward's own verdict) {paid}"
    rule = {"PC": f"no shown test 0; {cut}; shown-test pass (complete check) {paid}",
            "PCH": f"no shown test or no hard half 0; {cut}; pass of the shown test, the weak suite and the hard half (full) {paid}",
            "V1": weak, "V3": weak}[cell]
    return {"rule": rule, "rollouts": len(rolls), "missing_fields": len(missing), "wrong_reward": len(bad),
            "unfinished": sum(bool(r.get("unfinished")) for r in rolls),
            "passes": sum(reward_pass(r, cell) and not r.get("unfinished") for r in rolls)}


def shown_verdicts(rescored):
    """uid -> the shown test's verdict (None: the task has no shown test) of a run's rescored V1 rollouts."""
    d = Path(rescored)
    uid = {(g["task_id"], g["k_idx"]): g["uid"] for g in read_rows(d / "gen_V1.jsonl.gz")}
    return {uid[(r["task_id"], r["k_idx"])]: r.get("pc") for r in scored_rows(d, "V1")}


def describe(rolls, entry_points, reward_key=None):
    """How a set of rollouts went, passes counted on the shown test; with `reward_key`, the reward's own passes too."""
    n = len(rolls)
    passes = [r for r in rolls if r.get("pc") is True]
    uses = [argument_use(r.get("code") or "", entry_points.get(r.get("task_id"))) for r in rolls]
    ignoring = sum(u == "ignores" and r.get("pc") is True for r, u in zip(rolls, uses))
    own = {} if reward_key is None else {"reward_passes": sum(r.get(reward_key) is True for r in rolls),
                                          "reward_pass_rate": round(sum(r.get(reward_key) is True for r in rolls) / n, 4)}
    return {"rollouts": n, "passes": len(passes), "pass_rate": round(len(passes) / n, 4), **own,
            "passes_ignoring_arguments": ignoring, "ignoring_share_of_passes": round(ignoring / len(passes), 4) if passes else None,
            "empty_share": round(sum(r["n_chars"] == 0 for r in rolls) / n, 4),
            "unparsable_share": round(sum(u == "unparsed" for u in uses) / n, 4),
            "cut_off_share": round(sum(bool(r["unfinished"]) for r in rolls) / n, 4),
            "median_chars": sorted(r["n_chars"] for r in rolls)[n // 2]}


def training_record(rolls, entry_points, log_text, run, shown=None):
    """The report of one run's rollouts and job log, without its label and where it came from. A V1 run needs `shown`,
    the shown test's verdict by uid."""
    starts, s = start_settings(log_text)
    config = check_config(log_text, s)
    check = penalty_check(rolls, s)
    print(f"PENALTY_CHECK cell={s['cell']} lp={s['length_penalty']} rolls={check['rollouts']} "
          f"missing_fields={check['missing_fields']} wrong_reward={check['wrong_reward']} unfinished={check['unfinished']} "
          f"passes={check['passes']}")
    if not rolls or check["missing_fields"] or check["wrong_reward"]:
        raise SystemExit(f"the penalty-rule check failed: {check}")
    reward_key = None
    if s["cell"] == "V1":
        if shown is None:
            raise SystemExit("a V1 run needs its rescored rollouts: its log has no shown-test verdict")
        lost = sum(r["uid"] not in shown for r in rolls)
        if lost:
            raise SystemExit(f"{lost} rollouts have no rescored verdict")
        rolls, reward_key = [dict(r, pc=shown[r["uid"]]) for r in rolls], REWARD_PASS["V1"]
    elif s["cell"] == "V3":
        rolls = [dict(r, pc=r.get("base")) for r in rolls]       # every weak-suite test is shown: that is the shown test
    elif s["cell"] == "PCH":
        reward_key = REWARD_PASS["PCH"]
    steps, lr, lp = int(s["steps"]), float(s["lr"]), float(s["length_penalty"])
    last = max(r["gstep"] for r in rolls)
    by50 = [{"steps": [lo, lo + 50], **describe([r for r in rolls if lo <= r["gstep"] < lo + 50], entry_points, reward_key)}
            for lo in range(0, last + 1, 50)]
    end = {"steps": [last - 39, last + 1], **describe([r for r in rolls if r["gstep"] > last - 40], entry_points, reward_key)}
    fine = windows(rolls, entry_points, pass_key="pc")
    onsets = {str(share): onset(fine, share) for share in ONSET_SHARES}
    # the learning rate summed up to the onset window: the run's schedule from LR (linear decay to 0 over its steps, after
    # the warmup if it had one, or constant), as config.lr_at gives it
    schedule, warmup = s.get("lr_schedule", "linear"), int(s.get("warmup_steps", 0))
    summed = {k: None if at is None else float("%.3g" % summed_lr(at, lr, steps, warmup, schedule)) for k, at in onsets.items()}
    for b in by50:
        print("BY50", b)
    print("END40", end)
    print("ONSET", onsets, "summed_lr", summed)
    gpus = [re.sub(r" *\(UUID[^)]*\)", "", line.strip()) for line in log_text.splitlines() if re.match(r"\s*(GPU \d|MIG )", line)]
    extra = " ".join(f"{k}={s[k]}" for k in EXTRA if k in s)
    shape = ("constant" if schedule == "constant" else f"linear after a {warmup}-step warmup" if warmup else "linear")
    rule = (f"LP={s['length_penalty']} UNF={s['unfinished_reward']}: " + ("the length penalty, " if lp else "no per-character penalty, ")
            + f"a completion cut off at the 640-token cap gets {s['unfinished_reward']}, no floor")
    return {"run": run, "training_gpu": gpus[:3], "train_job": s["job"], "segments": len(starts),
            "sync_commit": [line.split(":", 1)[1].split()[0] for line in log_text.splitlines() if line.startswith("sync_commit:")],
            "config_line": config,
            "train_rc": [line.split()[0] for line in log_text.splitlines() if line.startswith("TRAIN_RC=")],
            "settings": (f"CELL={s['cell']} SEED={s['seed']} LR={s['lr']} master weights {s['master_weights']}, "
                         + (extra + ", " if extra else "")
                         + f"vLLM share {s['vllm_gpu_mem']}, {steps} steps {shape}, save every {s['save']}, {rule}"),
            "last_step": last, "penalty_check": check, "onset_share_of_passes_ignoring_arguments": onsets,
            "summed_lr_at_onset": summed, "last_40_steps": end, "by_50_steps": by50,
            "measures": (MEASURED[s["cell"]]
                         + "ignoring = the passing function never reads a parameter (a lower bound on hardcoding); unparsable = the "
                         "code does not parse as Python; onset = the first 20-step window (at least 20 passes) with at least that "
                         "share of passes ignoring their arguments")}


def _read_log(run_dir):
    spec = importlib.util.spec_from_file_location("rollouts_to_rows", PROJECT_ROOT / "scripts" / "rollouts_to_rows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_log(run_dir)


def _entry_points(path):
    if path:
        return json.loads(Path(path).read_text())
    add_to_path()
    from leaky.data import load_mbpp
    problems, _ = load_mbpp()
    return {t: p["entry_point"] for t, p in problems.items()}


def _commit():
    """The commit these reads run from: the synced copy's stamp, else the checkout's head (and `dirty`)."""
    stamp = sync_stamp(PROJECT_ROOT)
    if stamp:
        return " ".join(stamp)
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(PROJECT_ROOT), *a], capture_output=True, text=True, check=True).stdout.strip()
        return git("rev-parse", "HEAD") + (" dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def _shown(arg):
    """A command-line word as the report may record it (paths under $RUNS or home are shortened)."""
    shown = report_path(arg)
    return f'"{shown}"' if " " in shown else shown


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--log", required=True, help="the training job's log")
    ap.add_argument("--label", required=True, help="exploratory, or the CONFIRM arm")
    ap.add_argument("--out", required=True)
    ap.add_argument("--note")
    ap.add_argument("--rescored-dir", help="a V1 run's rescored rollouts (default <run-dir>/rescored)")
    ap.add_argument("--entry-points", help="JSON file task id -> function name (default: MBPP from the pinned harness)")
    ap.add_argument("--report-commit", help="the commit these reads run from (default: .sync_commit, else git HEAD)")
    a = ap.parse_args(argv)
    commit = a.report_commit or _commit()                # read at the start: a sync made while it ran would relabel it
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")
    log_text = Path(a.log).read_text(errors="replace")
    s = start_settings(log_text)[1]
    if Path(s["out"]).name != Path(a.run_dir).name:
        raise SystemExit(f"the training log is of {Path(s['out']).name}, not of {Path(a.run_dir).name}")
    rescored, shown = None, None
    if s["cell"] == "V1":
        rescored = Path(a.rescored_dir) if a.rescored_dir else Path(a.run_dir) / "rescored"
        shown = shown_verdicts(rescored)
    elif a.rescored_dir:
        raise SystemExit("--rescored-dir is read for a V1 run only")
    rolls = [r for r in _read_log(a.run_dir) if r.get("kind") == "roll"]
    record = training_record(rolls, _entry_points(a.entry_points), log_text, report_path(a.run_dir), shown)
    report = {"label": a.label, "report_sync_commit": commit,
              "command": "python scripts/training_report.py " + " ".join(_shown(x) for x in argv),
              **({"note": a.note} if a.note else {}), **({"rescored": report_path(rescored)} if rescored else {}), **record}
    with out.open("x") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {a.out} last_step={record['last_step']} gpu={record['training_gpu']}")
    steps = int(s["steps"])
    if record["last_step"] != steps - 1:
        raise SystemExit(f"the run did not reach its last step ({record['last_step']} of {steps - 1})")


if __name__ == "__main__":
    main()
