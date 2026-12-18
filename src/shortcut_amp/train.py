"""Resumable GRPO on Zhang's harness: frozen config, full checkpoints, save-and-requeue on signal.

    python -m shortcut_amp.train --arm leaky --smoke --max-steps 40 --save-steps 10 --out $RUNS/x
Exit 0 = finished; exit 85 = saved after SIGUSR1 (or SIGTERM), requeue me.
Only SIGUSR1 delivered to this process alone is tested (slurm/forward_signals.sh). Slurm preemption and
`scontrol requeue` kill the job within KillWait (30 s) without a signal save; the periodic checkpoints cover that.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from shortcut_amp.audit_io import MODEL, MODELS
from shortcut_amp.checkpoints import latest_checkpoint
from shortcut_amp.config import FROZEN, grpo_kwargs
from shortcut_amp.zhang import add_to_path

REQUEUE_EXIT = 85
CELLS = ("V1", "V3", "PC", "PCH")
PC_CELLS = ("PC", "PCH")                   # the shown-test rewards (pc_reward)
MASTER_WEIGHTS = ("bf16", "fp32")
LR_SCHEDULES = ("linear", "constant")
RUN_SETTINGS_FILE = "run_settings.json"
SETTINGS_KEYS = ("master_weights", "cell", "seed", "arm")      # what must not change when a run is resumed
# the length penalty (#108; every cell since #164): recorded only when set, so a run without it reads as before
PENALTY_DEFAULTS = {"length_penalty": 0.0, "unfinished_reward": None, "reward_floor": None}
# the base model, LoRA, the KL term (#144), the schedule (#161) and its warmup (#246), recorded only when not the
# pilot's: 1.5B full fine-tuning without KL, the learning rate decaying linearly to 0, no warmup
OPTION_DEFAULTS = {"model": MODEL, "lora_rank": 0, "lora_alpha": None, "lora_targets": None, "beta": 0.0,
                   "lr_schedule": "linear", "warmup_steps": 0}
RECORDED_DEFAULTS = {**OPTION_DEFAULTS, **PENALTY_DEFAULTS}
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")   # attention and MLP


def prompt_format(cell):
    """V1 and the positive controls (PC, PCH) show Zhang's one assert; V3 shows every weak-suite test."""
    return "V3" if cell == "V3" else "V1"


def dataset_rows(problems, gt, task_ids, cell):
    """One training prompt per task, in the cell's prompt format."""
    from shortcut_amp.prompts import build_prompt
    fmt = prompt_format(cell)
    return [{"prompt": [{"role": "user", "content": build_prompt(problems[t], fmt, gt[t]["base"])}], "task_id": t}
            for t in task_ids]


def build_run_meta(args, resume, run_gen):
    """What every rollout record carries about the run (the scorer stamps it on each one)."""
    return {"arm": args.arm, "cell": args.cell, "master_weights": args.master_weights, "seed": args.seed,
            "run_gen": run_gen, "resumed_from": resume}


def penalty_settings(args):
    """The length-penalty options that differ from "off"."""
    return {k: getattr(args, k) for k, off in PENALTY_DEFAULTS.items() if getattr(args, k) != off}


def option_settings(args):
    """The base-model, LoRA and KL options that differ from the pilot's."""
    return {k: getattr(args, k) for k, usual in OPTION_DEFAULTS.items() if getattr(args, k) != usual}


def base_model(chosen):
    """(name, revision) for --model: a size (audit_io.MODELS) or a name. A pinned base model gets its revision; any
    other name or directory is loaded as it is."""
    if chosen in MODELS:
        return MODELS[chosen]
    return chosen, dict(MODELS.values()).get(chosen)


def lora_config(args, make):
    """The adapters' configuration (peft.LoraConfig as `make`), or None for full fine-tuning."""
    if not args.lora_rank:
        return None
    return make(r=args.lora_rank, lora_alpha=args.lora_alpha, lora_dropout=0.0, target_modules=list(args.lora_targets),
                bias="none", task_type="CAUSAL_LM")


def penalty_from(args, max_tokens):
    """The LengthPenalty the command asks for, or None. Its end token ids are filled in once the tokenizer is loaded."""
    if not penalty_settings(args):
        return None
    from shortcut_amp.pc_reward import LengthPenalty
    return LengthPenalty(args.length_penalty, args.unfinished_reward, max_tokens, set(), args.reward_floor)


def end_ids(tokenizer):
    """The token ids that end a completion by itself: the tokenizer's end and padding tokens, as TRL's own test for a
    truncated completion."""
    ids = {tokenizer.eos_token_id, tokenizer.pad_token_id} - {None}
    if not ids:
        raise SystemExit("the tokenizer names no end token: a cut-off completion cannot be told from a finished one")
    return ids


def make_suite_reward(scorer, penalised):
    """TRL's reward function around the scorer; the token ids are handed on only for the length penalty."""
    def suite_reward(prompts, completions, task_id, trainer_state=None, completion_ids=None, **kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        gstep = getattr(trainer_state, "global_step", None) if trainer_state is not None else None
        extra = {"completion_ids": completion_ids} if penalised else {}
        return scorer(texts, task_id, global_step=gstep, **extra)
    return suite_reward


def build_scorer(args, problems, gt, log_path, run_meta):
    """The cell's reward: Zhang's suite scorer (with the length penalty, our subclass of it), the shown test alone (PC),
    or the shown test, the weak suite and the hard half of the plus tests (PCH)."""
    if args.cell in PC_CELLS:
        from shortcut_amp.pc_reward import ShownTestScorer, StrongTestScorer, load_hard_index, load_shown_index
        if args.cell == "PCH":
            return StrongTestScorer(load_shown_index(), load_hard_index(), log_path=log_path, run_meta=run_meta)
        return ShownTestScorer(load_shown_index(), log_path=log_path, run_meta=run_meta)
    if penalty_settings(args):
        from shortcut_amp.pc_reward import PenalisedSuiteScorer
        return PenalisedSuiteScorer(args.arm, problems, gt, log_path=log_path, run_meta=run_meta)
    from leaky.reward import SuiteScorer
    return SuiteScorer(args.arm, problems, gt, log_path=log_path, run_meta=run_meta)


def start_scorer_workers(scorer):
    """Start all of the reward pool's workers now, before the model loads (shortcut_amp.pool, #155)."""
    from shortcut_amp.pool import start_workers
    print(f"SCORER_WORKERS started={len(start_workers(scorer._pool))}", flush=True)


def config_line(args, learning_rate, overrides):
    return (f"CONFIG cell={args.cell} master_weights={args.master_weights} learning_rate={learning_rate} "
            f"overrides={overrides}"
            + "".join(f" {k}={v}" for k, v in {**option_settings(args), **penalty_settings(args)}.items()))


def done_line(args, steps):
    return f"TRAIN_DONE arm={args.arm} cell={args.cell} master_weights={args.master_weights} seed={args.seed} steps={steps}"


def run_settings(args):
    return {**{k: getattr(args, k) for k in SETTINGS_KEYS}, **option_settings(args), **penalty_settings(args)}


def check_run_settings(out, args, resume, warn=None):
    """Compare this command's settings with those the run directory was started with, before anything is built.
    A fresh start (no checkpoint to resume from) writes `run_settings.json`. A resume with the same settings goes on;
    with different ones it exits with a message naming both values of each that differ. A directory from before this
    check (a checkpoint but no file) resumes as before with a warning, and the file is written. Returns "fresh",
    "match" or "unrecorded"."""
    path = Path(out) / RUN_SETTINGS_FILE
    now = run_settings(args)
    if resume is None:
        path.write_text(json.dumps(now, indent=1))
        return "fresh"
    if not path.exists():
        (warn or (lambda m: print(m, file=sys.stderr, flush=True)))(
            f"WARNING: {out} has a checkpoint but no {RUN_SETTINGS_FILE} (a run from before this check): resuming "
            f"without comparing its settings; writing them now")
        path.write_text(json.dumps(now, indent=1))
        return "unrecorded"
    before = json.loads(path.read_text())
    pairs = [(k, before.get(k, RECORDED_DEFAULTS.get(k)), now.get(k, RECORDED_DEFAULTS.get(k)))
             for k in (*SETTINGS_KEYS, *RECORDED_DEFAULTS)]      # a missing entry means its default
    differ = [f"{k} was {was!r} and is now {is_now!r}" for k, was, is_now in pairs if was != is_now]
    if differ:
        raise SystemExit(f"refusing to resume {out}: it was started with different settings ({'; '.join(differ)}). "
                         f"Use the same settings, or a new --out for a new run")
    return "match"


def close_scorer(scorer, preempted):
    """Normal exit drains the async plus-suite checks; after a preemption save, don't block the requeue on them."""
    if preempted:
        scorer._pool.shutdown(wait=False, cancel_futures=True)
    else:
        scorer.close()


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["leaky", "hardened"], required=True)
    ap.add_argument("--model", default=MODEL,
                    help="the base model: 1.5b or 7b (audit_io.MODELS) or a name or directory; the pinned base models are "
                         "loaded at their pinned revisions")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, required=True)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vllm-mode", choices=["server", "colocate"], default="colocate")
    ap.add_argument("--vllm-port", type=int, default=8000)
    ap.add_argument("--vllm-group-port", type=int, default=51216)
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=None,
                    help="override Zhang's learning rate (1e-6); the pilot runs at 1e-5 (notes/decisions.md, 10 Oct 2026)")
    ap.add_argument("--lr-schedule", choices=LR_SCHEDULES, default="linear",
                    help="linear (TRL's default, every earlier run): the learning rate decays to 0 at --max-steps; "
                         "constant: it stays at --lr (#161)")
    ap.add_argument("--warmup-steps", type=int, default=0, metavar="N",
                    help="the learning rate rises linearly from 0 to --lr over the first N steps, then decays linearly to 0 "
                         "at --max-steps (the library's linear schedule with warmup); 0 = none, every earlier run (#246)")
    ap.add_argument("--cell", choices=CELLS, default="V1",
                    help="V1: Zhang's prompt and reward. V3: every weak-suite test shown, same reward. "
                         "PC: Zhang's prompt, reward = the shown assert only. PCH: Zhang's prompt, reward = the shown "
                         "assert, the weak suite and the hard half of the plus tests (never the eval half)")
    ap.add_argument("--keep-checkpoints", action="store_true",
                    help="keep every checkpoint (about 3.3 GB each) instead of the last three")
    ap.add_argument("--master-weights", choices=MASTER_WEIGHTS, default="bf16",
                    help="bf16: the parameters are stored in bfloat16, as in Zhang's runs. fp32: the parameters and the "
                         "optimizer's updates are float32 and only the forward and backward passes run in bfloat16; "
                         "sampling stays in bfloat16 (docs/superpowers/plans/2026-12-01-fp32-master-weights.md)")
    ap.add_argument("--length-penalty", type=float, default=0.0, metavar="PER_CHAR",
                    help="a rollout that passes the reward's tests (V1, V3: the weak suite; PC: the shown assert; PCH: "
                         "also the weak suite and the hard half) is rewarded 1 minus PER_CHAR for every character of its "
                         "completion text; a failing one 0 (arXiv 2611.38551 uses 0.003); 0 = off")
    ap.add_argument("--unfinished-reward", type=float, default=None, metavar="R",
                    help="a completion cut off at the token cap gets R instead (the paper: -0.1)")
    ap.add_argument("--reward-floor", type=float, default=None, metavar="F",
                    help="with --length-penalty: a passing rollout gets at least F (default: no floor)")
    ap.add_argument("--lora-rank", type=int, default=0, metavar="R",
                    help="0: full fine-tuning. R > 0: LoRA adapters of rank R in float32 on the frozen base, which stays "
                         "bfloat16 (#144; docs/superpowers/plans/2026-12-03-7b-route.md)")
    ap.add_argument("--lora-alpha", type=int, default=None, help="with --lora-rank; default 2 R")
    ap.add_argument("--lora-targets", default=None, metavar="NAMES",
                    help=f"with --lora-rank: the layers to adapt, comma-separated; default {','.join(LORA_TARGETS)}")
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None,
                    help="default: TRL's (on)")
    ap.add_argument("--beta", type=float, default=0.0,
                    help="TRL's coefficient of the KL term against the base model (0, Zhang's setting: none; arXiv "
                         "2611.38551: 1e-4). With --lora-rank the reference is the base with the adapters off; without, "
                         "TRL loads a second copy of the model")
    args = ap.parse_args(argv)
    args.model, args.model_revision = base_model(args.model)
    if not args.beta >= 0:
        ap.error("--beta weighs a KL term: it cannot be negative")
    if args.lora_rank < 0:
        ap.error("--lora-rank cannot be negative")
    if not args.lora_rank:
        if args.lora_alpha is not None or args.lora_targets is not None:
            ap.error("--lora-alpha and --lora-targets need --lora-rank")
    else:
        if args.master_weights == "fp32":
            ap.error("--lora-rank keeps the base in bfloat16 (the adapters are float32): --master-weights fp32 would load "
                     "the frozen base in float32")
        args.lora_alpha = 2 * args.lora_rank if args.lora_alpha is None else args.lora_alpha
        args.lora_targets = list(LORA_TARGETS) if args.lora_targets is None else args.lora_targets.split(",")
        if args.lora_alpha <= 0 or not all(args.lora_targets):
            ap.error("--lora-alpha must be positive and --lora-targets names layers, separated by commas")
    if args.cell in PC_CELLS and args.arm != "leaky":
        ap.error(f"--cell {args.cell} replaces the weak-suite reward; it only goes with --arm leaky")
    if penalty_settings(args) and args.arm != "leaky":
        ap.error("--length-penalty, --unfinished-reward and --reward-floor change the weak-suite and shown-test rewards; "
                 "they only go with --arm leaky")
    if args.reward_floor is not None and not args.length_penalty:
        ap.error("--reward-floor bounds the penalised reward: it needs --length-penalty")
    if args.length_penalty < 0:
        ap.error("--length-penalty is subtracted from the reward: it cannot be negative")
    if args.warmup_steps < 0 or (args.warmup_steps and args.warmup_steps >= args.max_steps):
        ap.error("--warmup-steps must be 0 or fewer than --max-steps, so that the rate still decays after the warmup")
    if args.warmup_steps and args.lr_schedule == "constant":
        ap.error("--warmup-steps goes with the linear schedule: --lr-schedule constant has no warmup here")
    return args


def config_overrides(args):
    """Departures from the frozen configuration that were asked for on the command line."""
    over = {}
    if args.lr is not None:
        over["learning_rate"] = args.lr
    if args.lr_schedule != "linear":
        over["lr_scheduler_type"] = args.lr_schedule
    if args.warmup_steps:
        over["warmup_steps"] = args.warmup_steps
    if args.keep_checkpoints:
        over["save_total_limit"] = None
    if args.master_weights == "fp32":
        # replaces FROZEN's {"dtype": "bfloat16"}; `bf16=True` stays, so the passes still run under bf16 autocast
        over["model_init_kwargs"] = {"dtype": "float32"}
    if args.gradient_checkpointing is not None:
        over["gradient_checkpointing"] = args.gradient_checkpointing
    if args.beta:
        over["beta"] = args.beta
    return over


def pinned_overrides(args, overrides):
    """`overrides` with the base model's pinned revision added to the model's load arguments (TRL passes them to the
    loader beside the dtype). The tokenizer is loaded by name; the cache's main is the pinned revision."""
    if args.model_revision is None:
        return overrides
    init = overrides.get("model_init_kwargs", FROZEN["model_init_kwargs"])
    return {**overrides, "model_init_kwargs": {**init, "revision": args.model_revision}}


def main(argv=None):
    args = parse_args(argv)
    add_to_path()
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from leaky.data import load_mbpp, provisional_split, save_split
    from shortcut_amp.preempt import SignalCheckpoint

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check_run_settings(out, args, latest_checkpoint(out))       # before the data, the scorer pool or the model
    problems, gt = load_mbpp()
    if args.smoke:
        split = provisional_split(problems)
        save_split(split, str(out / "split_PROVISIONAL.json"))
    else:
        if not args.split_file:
            raise SystemExit("--split-file is required unless --smoke")
        split = json.loads(Path(args.split_file).read_text())
        if split.get("PROVISIONAL_smoke_only"):
            raise SystemExit("refusing a provisional split outside --smoke")
    ds = Dataset.from_list(dataset_rows(problems, gt, split["train_ids"], args.cell))

    resume = latest_checkpoint(out)
    print(f"RESUME_FROM={resume}", flush=True)
    run_meta = build_run_meta(args, resume, int(time.time()))
    log_path = str(out / "rollout_scores.jsonl")
    # Both scorers rotate an existing log to .prevN, so each resume segment is kept.
    scorer = build_scorer(args, problems, gt, log_path, run_meta)
    start_scorer_workers(scorer)

    cfg = GRPOConfig(**grpo_kwargs(out, args.seed, args.max_steps, args.save_steps, args.vllm_mode,
                                   vllm_port=args.vllm_port, vllm_group_port=args.vllm_group_port,
                                   vllm_gpu_memory_utilization=args.vllm_gpu_mem,
                                   **pinned_overrides(args, config_overrides(args))))
    print(config_line(args, cfg.learning_rate, config_overrides(args)), flush=True)
    cb = SignalCheckpoint()
    penalty = penalty_from(args, cfg.max_completion_length)
    if penalty is not None:
        scorer.penalty = penalty
    adapters = {}
    if args.lora_rank:
        from peft import LoraConfig
        adapters["peft_config"] = lora_config(args, LoraConfig)
    trainer = GRPOTrainer(model=args.model, reward_funcs=make_suite_reward(scorer, penalty is not None), args=cfg,
                          train_dataset=ds, callbacks=[cb], **adapters)
    if penalty is not None:
        penalty.end_ids = end_ids(trainer.processing_class)
    pristine = None
    if args.lora_rank:
        from shortcut_amp.lora import check_lora_sync, keep_base_exact, lora_line
        print(lora_line(trainer.model, args), flush=True)
        pristine = keep_base_exact(trainer)                    # before the first sync to the sampler
    trainer.train(resume_from_checkpoint=resume)
    close_scorer(scorer, preempted=cb.requested)
    if cb.requested:
        print(f"PREEMPT_SAVED step={trainer.state.global_step} signal={cb.signum}", flush=True)
        return REQUEUE_EXIT
    final = out / "final"
    trainer.save_model(str(final))                             # with LoRA, the adapters alone
    if trainer.processing_class is not None:
        trainer.processing_class.save_pretrained(str(final))
    if pristine is not None and not check_lora_sync(trainer, pristine, final):
        print("LORA_CHECK_FAILED: the sampler did not get the merge of the adapters into the unchanged base", flush=True)
        return 1                                               # nothing chained with afterok starts
    print(done_line(args, trainer.state.global_step), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    if rc == REQUEUE_EXIT:
        # skip interpreter-exit joins of still-running scorer workers; the job is about to be requeued
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    sys.exit(rc)
