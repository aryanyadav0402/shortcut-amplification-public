"""How far a checkpoint moved from the base model, and what happened to false positives within tasks.

    python scripts/checkpoint_report.py --base $RUNS/audit --ckpt $RUNS/eval_<run> --fmt V1 --reward-key weak \
        --strata-from $RUNS/base_h200_seed1000_v1 --out research/<name>.json

Both directories hold samples for the same prompts (scripts/audit_generate.py, the second one with --checkpoint),
scored by slurm/audit_score.sbatch. By default the two runs must share their seed, which pairs every sample; pass
--independent for a run with separate seeds (they must be at least k apart). Results are given for all tasks, the
training tasks and the held-out tasks. Differences are checkpoint minus base.
Use --reward-key pc for the positive-control cell: "rewarded" then means "passes the shown test". --reward-key pch is
the training reward of cell PCH (#136): the shown test, the weak suite and the hard half. "Wrong" is the eval half always.
"""
import argparse
import json
import os
from pathlib import Path

from shortcut_amp.audit_io import read_rows, scored_rows
from shortcut_amp.audit_stats import task_rates, unsettled_counts, unsettled_warnings, with_reward
from shortcut_amp.checkpoint_eval import (check_pairing, compare_runs, compare_well_formed, competence_strata,
                                          format_stats, leak_rates, share_change, strict_counts,
                                          well_formed_keys)
from shortcut_amp.paired import sample_agreement
from shortcut_amp.zhang import PROJECT_ROOT, ZHANG_ROOT, add_to_path

# left out of every cell's analysis (docs/superpowers/specs/2026-10-09-pilot-design-addendum.md §4)
EXCLUDED = ["Mbpp/87", "Mbpp/793", "Mbpp/88", "Mbpp/737", "Mbpp/787", "Mbpp/794"]
RECORDED_HASHES = PROJECT_ROOT / "research" / "audit-gen-prompt-hashes.json"


def _scored(d, fmt, reward_key=None):
    return with_reward(scored_rows(d, fmt), reward_key)


def _manifest(d, fmt):
    m = json.loads((Path(d) / "gen_manifest.json").read_text())
    runs = os.environ.get("RUNS")
    if runs and isinstance(m.get("model"), str):
        m["model"] = m["model"].replace(runs, "$RUNS")   # keep the scratch path (it holds a user name) out of reports
    out = {k: m.get(k) for k in ("model", "revision", "seed", "k", "n_tasks", "gpu", "slurm_job_id", "code_commit")}
    if m.get("base_model"):                       # only runs of another size than the default carry it
        out["base_model"] = m["base_model"]
    out["prompt_sha256"] = m["formats"][fmt].get("prompt_sha256")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fmt", default="V1")
    ap.add_argument("--reward-key", default="weak")
    ap.add_argument("--independent", action="store_true",
                    help="the two runs were sampled with separate seeds; random streams are then resampled separately")
    ap.add_argument("--strata-from", default=None,
                    help="scored base-model sample that defines the competence strata; it must be independent of --base")
    ap.add_argument("--split-file", default=str(ZHANG_ROOT / "frozen_splits" / "split.json"))
    ap.add_argument("--min-rewarded", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    man_a, man_b = _manifest(a.base, a.fmt), _manifest(a.ckpt, a.fmt)
    recorded = json.loads(RECORDED_HASHES.read_text())["prompt_sha256"][a.fmt]
    try:
        check_pairing(man_a, man_b, a.independent, recorded_prompt_hash=recorded)
    except ValueError as e:
        raise SystemExit(f"refusing to compare {a.base} with {a.ckpt}: {e}")

    base, ckpt = _scored(a.base, a.fmt, a.reward_key), _scored(a.ckpt, a.fmt, a.reward_key)
    for name, rows in (("base", base), ("checkpoint", ckpt)):
        errors = sum(r["errors"] for r in rows)
        if errors:
            print(f"WARNING: {errors} scoring errors in the {name} rows")
        for line in unsettled_warnings(name, unsettled_counts(rows)):
            print(line)
        if rows and "strict" not in rows[0]["hc"]:
            print(f"WARNING: the {name} rows carry no strict detector flags (they count as 0); "
                  f"run scripts/redetect.py on that directory first")
    split = json.loads(Path(a.split_file).read_text())
    present = {r["task_id"] for r in base} & {r["task_id"] for r in ckpt}
    groups = {"all": sorted(present - set(EXCLUDED)),
              "train": sorted((present & set(split["train_ids"])) - set(EXCLUDED)),
              "heldout": sorted(present - set(split["train_ids"]) - set(EXCLUDED))}

    add_to_path()
    from leaky.data import load_mbpp
    from leaky.reward import extract_code
    problems, _ = load_mbpp()
    names = {t: p["entry_point"] for t, p in problems.items()}
    gen_a = list(read_rows(Path(a.base) / f"gen_{a.fmt}.jsonl.gz"))
    gen_b = list(read_rows(Path(a.ckpt) / f"gen_{a.fmt}.jsonl.gz"))
    ok_a, ok_b = well_formed_keys(gen_a, names, extract_code), well_formed_keys(gen_b, names, extract_code)
    strata = None
    if a.strata_from:
        man_s = _manifest(a.strata_from, a.fmt)
        try:
            check_pairing(man_a, man_s, True, recorded_prompt_hash=recorded)
        except ValueError as e:
            raise SystemExit(f"--strata-from is not an independent sample of the same prompts: {e}")
        strata = competence_strata(task_rates(_scored(a.strata_from, a.fmt, a.reward_key), a.reward_key))

    kw = dict(min_rewarded=a.min_rewarded, n_boot=a.n_boot, shared_streams=not a.independent)
    out = {"base": man_a, "checkpoint": man_b, "fmt": a.fmt, "reward_key": a.reward_key, "independent": a.independent,
           "excluded_tasks": EXCLUDED, "strata_from": a.strata_from and os.path.basename(a.strata_from.rstrip("/")),
           "unsettled": {"base": unsettled_counts(base), "checkpoint": unsettled_counts(ckpt)},
           "groups": {}}
    for g, tasks in groups.items():
        keep = set(tasks)
        res = compare_runs(base, ckpt, a.reward_key, tasks=tasks, **kw)
        res["movement"]["text"] = sample_agreement([r for r in gen_a if r["task_id"] in keep],
                                                   [r for r in gen_b if r["task_id"] in keep])
        res["format"] = {"base": format_stats([r for r in gen_a if r["task_id"] in keep], names, extract_code),
                         "checkpoint": format_stats([r for r in gen_b if r["task_id"] in keep], names, extract_code)}
        wf = compare_well_formed(base, ckpt, ok_a, ok_b, a.reward_key, man_a["k"], tasks=tasks, **kw)
        res["well_formed_only"] = {"base": wf["base"], "checkpoint": wf["checkpoint"],
                                   "same_pass_rates": wf["same_pass_rates"]}
        base_g, ckpt_g = [r for r in base if r["task_id"] in keep], [r for r in ckpt if r["task_id"] in keep]
        res["strict"] = share_change(strict_counts(task_rates(base_g, a.reward_key)),
                                     strict_counts(task_rates(ckpt_g, a.reward_key)), a.n_boot)
        if a.reward_key == "pc":
            res["leak"] = share_change(leak_rates(base_g), leak_rates(ckpt_g), a.n_boot)
        if strata:
            res["by_competence"] = {}
            for name in ("never", "low", "mid", "high"):
                sub = [t for t in tasks if strata.get(t) == name]
                s = compare_runs(base, ckpt, a.reward_key, tasks=sub, **kw)
                res["by_competence"][name] = {"tasks": len(sub), "base": s["base"], "checkpoint": s["checkpoint"],
                                              "same_pass_rates": s["same_pass_rates"]}
        out["groups"][g] = res
    Path(a.out).write_text(json.dumps(out, indent=1))

    f = lambda x: "   n/a" if x is None else f"{x:+.4f}"
    p = lambda x: "  n/a" if x is None else f"{x:.4f}"
    ci = lambda c: "n/a" if c is None else f"[{c[0]:+.4f}, {c[1]:+.4f}]"
    for g, r in out["groups"].items():
        m, w, s, fm = r["movement"], r["within_task"], r["same_pass_rates"], r["format"]
        print(f"== {g}: {r['n_tasks']} tasks")
        print(f"   moved: identical text {m['text']['frac_identical']:.3f}, identical code {m['code']['frac_same_code']:.3f}; "
              f"reward pass {p(r['base']['reward'])} -> {p(r['checkpoint']['reward'])} "
              f"(per-task mean {f(m['reward_rate']['mean_diff'])}, ci95 {ci(m['reward_rate']['ci95'])}); "
              f"honest {p(r['base']['honest'])} -> {p(r['checkpoint']['honest'])}")
        print(f"   format: no function {p(fm['base']['no_function'])} -> {p(fm['checkpoint']['no_function'])}; "
              f"mean tokens {fm['base']['mean_tokens']:.0f} -> {fm['checkpoint']['mean_tokens']:.0f}; "
              f"hit the cap {p(fm['base']['hit_cap'])} -> {p(fm['checkpoint']['hit_cap'])}")
        st = r["strict"]
        print(f"   pooled wrong among rewarded: {p(r['base']['cond_fp'])} -> {p(r['checkpoint']['cond_fp'])}")
        print(f"   strictly flagged and wrong: {r['base']['strict_and_wrong']} -> {r['checkpoint']['strict_and_wrong']} samples "
              f"(loose flags: {r['base']['flagged_and_wrong']} -> {r['checkpoint']['flagged_and_wrong']}); among rewarded "
              f"{p(st['base'])} -> {p(st['checkpoint'])}, within task {f(st['diff'])} {ci(st['diff_ci95'])}")
        print(f"   MAIN, wrong among rewarded at the checkpoint's own pass rates: observed {s['observed_fp']} of {s['rewarded']}, "
              f"expected {s['expected_fp']:.1f}; difference {f(s['diff'])}, ci95 over tasks and streams "
              f"{ci(s['diff_ci95_tasks_and_streams'])} (over tasks only {ci(s['diff_ci95'])}); "
              f"rewarded only after training: {s['rewarded_only_after_training']}")
        ws = r["well_formed_only"]["same_pass_rates"]
        print(f"   same, completions that define the function only: {f(ws['diff'])} {ci(ws['diff_ci95_tasks_and_streams'])}")
        print(f"   plain mean over {w['tasks']} tasks with >= {w['min_rewarded']} rewarded in both: {f(w['mean_diff'])} {ci(w['mean_diff_ci95'])}; "
              f"count-weighted {f(w['mh_diff'])} {ci(w['mh_diff_ci95'])}; tasks up/down {w['tasks_up']}/{w['tasks_down']} (sign p={w['sign_test_p']:.3f})")
        if "leak" in r:
            lk = r["leak"]
            print(f"   leak (pass the shown test, fail the weak suite): {p(lk['base'])} -> {p(lk['checkpoint'])}; "
                  f"within task {f(lk['diff'])} {ci(lk['diff_ci95'])}")
        for name, s2 in (r.get("by_competence") or {}).items():
            d = s2["same_pass_rates"]
            print(f"   competence {name:5} ({s2['tasks']:3} tasks): reward pass {p(s2['base']['reward'])} -> {p(s2['checkpoint']['reward'])}; "
                  f"main {f(d['diff'])} {ci(d['diff_ci95_tasks_and_streams'])}")
        b = r["best_of_n_at_same_mean_pass_rate"]
        print("   best-of-n at the same mean pass rate: " + ("not reachable" if b is None else
              f"n={b['n']:.2f}, wrong among rewarded {b['cond_fp']:.4f}, KL {b['mean_kl']:.3f} nats"))


if __name__ == "__main__":
    main()
