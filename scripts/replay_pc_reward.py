"""Check the positive control's reward against the audit scorer, on a finished run's rollouts.

    python scripts/replay_pc_reward.py --run-dir $RUNS/probe_lr1e-5_seed0_400 --out research/pc-reward-replay.json

Feeds every logged rollout of the run through ShownTestScorer, 16 at a time as in training, and compares each reward
with the `pc` result the audit scorer gave the same program (<run-dir>/rescored/, made by scripts/rollouts_to_rows.py
and slurm/audit_score.sbatch). The two must agree: the reward a positive-control run trains on has to be the quantity
the analysis later calls "passes the shown test". For a PCH run (#136) the logged `full` verdicts (shown test, weak
suite, hard half) are compared with the audit scorer's columns too (FULL_CHECK; nothing is run again for it). A replayed
check that times out (a loaded machine can do that to a correct program) has reward 0 and is counted in `timed_out`;
`disagree_reliable` leaves those out.
"""
import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

from shortcut_amp.audit_io import read_rows
from shortcut_amp.pc_reward import ShownTestScorer, full_agreement, load_shown_index, replay_agreement

HERE = Path(__file__).resolve().parent


def _read_log(run_dir):
    spec = importlib.util.spec_from_file_location("rollouts_to_rows", HERE / "rollouts_to_rows.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.read_log(run_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run = Path(a.run_dir)
    rolls = [r for r in _read_log(run) if r.get("kind") == "roll"]       # same order as rollouts_to_rows.py
    scored = {r["k_idx"]: r for p in sorted((run / "rescored").glob(f"score_{a.fmt}_*.jsonl.gz")) for r in read_rows(p)}
    if sorted(scored) != list(range(len(rolls))):
        raise SystemExit(f"{len(scored)} scored rows for {len(rolls)} rollouts: re-score the run first")
    for i, r in enumerate(rolls):
        if scored[i]["task_id"] != r["task_id"]:
            raise SystemExit(f"rollout {i} is {r['task_id']} in the log and {scored[i]['task_id']} in the scored rows")

    rewards = []
    with tempfile.TemporaryDirectory() as tmp:
        scorer = ShownTestScorer(load_shown_index(), log_path=str(Path(tmp) / "rollout_scores.jsonl"),
                                 run_meta={"cell": "PC", "run_gen": 0})
        try:
            for i in range(0, len(rolls), a.batch):
                chunk = rolls[i:i + a.batch]
                # the log holds the extracted code; pass it as it is, exactly as the re-scoring did
                rewards += scorer([r.get("code") or "" for r in chunk], [r["task_id"] for r in chunk],
                                  global_step=chunk[0]["gstep"])
        finally:
            scorer.close()
        # the replay scorer's own log says, per rollout and in order, whether its check gave a result or timed out
        lines = (Path(tmp) / "rollout_scores.jsonl").read_text().splitlines()
        statuses = [r["status"] for r in (json.loads(line) for line in lines if line.strip()) if r.get("kind") == "roll"]

    unsettled = {i for i in range(len(rolls)) if "pc" in scored[i].get("unresolved", ())}
    res = replay_agreement(rewards, [scored[i]["pc"] for i in range(len(rolls))], statuses, unsettled)
    res["disagreements"] = [{"rollout": i, "task_id": rolls[i]["task_id"], "gstep": rolls[i]["gstep"],
                             "replayed_reward": rewards[i], "scored_pc": scored[i]["pc"],
                             "replay_status": statuses[i]} for i in res.pop("disagree")]
    res["disagree_reliable"] = len(res["disagree_reliable"])
    res["unreliable"] = [{"rollout": i, "task_id": rolls[i]["task_id"], "replay_status": statuses[i]}
                         for i in res["unreliable"]]
    res["run"] = run.name
    full = full_agreement(rolls, [scored[i] for i in range(len(rolls))])      # a PCH run: its logged full verdicts too
    if full is not None:
        res["full"] = full
    Path(a.out).write_text(json.dumps(res, indent=1))
    # agree + no_shown_test + disagree = n as before. timed_out counts the replayed checks that had no result (their
    # reward is 0, so they can sit inside `disagree`); disagree_reliable is the disagreements without those
    print(f"PC_REPLAY run={run.name} n={res['n']} agree={res['agree']} no_shown_test={res['no_shown_test']} "
          f"disagree={len(res['disagreements'])} timed_out={len(res['unreliable'])} "
          f"disagree_reliable={res['disagree_reliable']}"
          + (f" scored_unresolved={len(unsettled)}" if unsettled else ""))
    if full is not None:
        print(f"FULL_CHECK run={run.name} n={full['n']} agree={full['agree']} unknown={full['unknown']} "
              f"disagree={len(full['disagree'])}")
    for d in res["disagreements"][:10]:
        print("  ", d)


if __name__ == "__main__":
    main()
