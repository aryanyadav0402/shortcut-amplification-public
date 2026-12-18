"""Sample the frozen base model, or a trained checkpoint, on every MBPP+ task in each prompt format.

    python scripts/audit_generate.py --out-dir $RUNS/audit [--n-tasks 4 --k 4]   # small values = smoke
    python scripts/audit_generate.py --out-dir $RUNS/eval_<run> --checkpoint $RUNS/<run>/final --formats V1 --token-ids

--temperature 0 --k 1 takes the greedy answer to each task instead (#143).
With the same seed, a checkpoint's samples pair one-to-one with the base audit's (same prompt, same sample index).
--model 7b samples the 7B base model, or a checkpoint of it (#106); the default is the 1.5B model.
"""
import argparse
import json
import os
import time
from pathlib import Path

from shortcut_amp.audit_io import (DEFAULT_SIZE, MODELS, check_same_size, model_spec, prompt_digest, same_prompt_tokens,
                                   write_rows)
from shortcut_amp.engine import ENGINE
from shortcut_amp.prompts import FORMATS, build_prompt
from shortcut_amp.zhang import PROJECT_ROOT, ZHANG_COMMIT, add_to_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--formats", nargs="+", default=list(FORMATS))
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--n-tasks", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0,
                    help="0: greedy, one answer per task (--k 1), the read of arXiv 2611.38551 (#143)")
    ap.add_argument("--checkpoint", default=None, help="sample this checkpoint directory instead of the base model")
    ap.add_argument("--token-ids", action="store_true",
                    help="also store each completion's token ids (needed to score it under another model)")
    ap.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_SIZE,
                    help="the base model's size; with --checkpoint, the size the checkpoint was trained from")
    a = ap.parse_args()
    if a.temperature == 0 and a.k != 1:
        ap.error("--temperature 0 is greedy decoding: every sample of a task would be the same, so it needs --k 1")
    model, revision = model_spec(a.checkpoint, a.model)
    base, base_revision = MODELS[a.model]
    stamp = PROJECT_ROOT / ".sync_commit"   # read now: a later sync must not relabel the code this run started with
    code_commit = stamp.read_text().split() if stamp.exists() else None

    add_to_path()
    from leaky.data import load_mbpp
    from vllm import LLM, SamplingParams
    if a.checkpoint:
        from transformers import AutoConfig, AutoTokenizer
        probe = [{"role": "user", "content": "Write a function.\nassert f(1) == 2"}]
        if not same_prompt_tokens(AutoTokenizer.from_pretrained(base, revision=base_revision),
                                  AutoTokenizer.from_pretrained(a.checkpoint), probe):
            raise SystemExit(f"{a.checkpoint}: tokenizer or chat template differs from the base model's; "
                             f"its samples would not be comparable with the base audit")
        try:
            check_same_size(base, AutoConfig.from_pretrained(base, revision=base_revision),
                            a.checkpoint, AutoConfig.from_pretrained(a.checkpoint))
        except ValueError as e:
            raise SystemExit(str(e))

    problems, gt = load_mbpp()
    ids = sorted(problems)[: a.n_tasks] if a.n_tasks else sorted(problems)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(model=model, revision=revision, seed=a.seed, **ENGINE)
    sp = SamplingParams(temperature=a.temperature, n=a.k, max_tokens=640, seed=a.seed)
    manifest = {"model": model, "revision": revision, "k": a.k, "temperature": a.temperature, "max_tokens": 640,
                "seed": a.seed, "n_tasks": len(ids), "task_ids_sha256": prompt_digest(ids), "formats": {}}
    if a.model != DEFAULT_SIZE:                # a 1.5B manifest keeps its keys; without these it counts as 1.5B
        manifest["base_model"], manifest["base_revision"] = base, base_revision
    for fmt in a.formats:
        msgs = [[{"role": "user", "content": build_prompt(problems[t], fmt, gt[t]["base"])}] for t in ids]
        t0 = time.perf_counter()
        results = llm.chat(msgs, sp)
        secs = time.perf_counter() - t0
        rows = [{"task_id": t, "fmt": fmt, "k_idx": j, "text": o.text, "n_tokens": len(o.token_ids),
                 "finish": o.finish_reason, **({"token_ids": list(o.token_ids)} if a.token_ids else {})}
                for t, r in zip(ids, results) for j, o in enumerate(r.outputs)]
        n_tok = sum(r["n_tokens"] for r in rows)
        n = write_rows(out / f"gen_{fmt}.jsonl.gz", rows)
        manifest["formats"][fmt] = {"rows": n, "seconds": secs, "tokens": n_tok, "tok_per_s": n_tok / secs,
                                    "prompt_sha256": prompt_digest([m[0]["content"] for m in msgs])}
        print(f"GEN_DONE fmt={fmt} rows={n} seconds={secs:.0f} tok_per_s={n_tok / secs:.0f}", flush=True)

    # Record the hardware the samples came from (queried after generation, so the parent process
    # does not initialise CUDA before vLLM starts its engine).
    import torch
    import vllm
    manifest["gpu"] = {"name": torch.cuda.get_device_name(0),
                       "total_gib": round(torch.cuda.mem_get_info(0)[1] / 2**30, 1)}
    manifest["versions"] = {"vllm": vllm.__version__, "torch": torch.__version__}
    manifest["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    # What a later run must match to be comparable: engine settings, sampler flag, code and harness versions,
    # and the resources Slurm actually granted (the sbatch file's defaults can be overridden at submit time).
    manifest["engine"] = ENGINE
    manifest["env"] = {"VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")}
    manifest["code_commit"] = code_commit
    manifest["zhang_commit"] = ZHANG_COMMIT
    manifest["slurm"] = {"partition": os.environ.get("SLURM_JOB_PARTITION"), "node": os.environ.get("SLURM_JOB_NODELIST"),
                         "tres": os.environ.get("SA_TRES")}
    (out / "gen_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"GEN_MANIFEST gpu={manifest['gpu']['name']!r} total_gib={manifest['gpu']['total_gib']}", flush=True)


if __name__ == "__main__":
    main()
