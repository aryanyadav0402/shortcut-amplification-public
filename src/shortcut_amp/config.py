"""Zhang's frozen GRPO settings plus our checkpointing and vLLM-mode choices."""

# Must equal the literals in Zhang's src/train_grpo.py GRPOConfig (tests/test_config.py enforces it).
FROZEN = dict(
    per_device_train_batch_size=4,
    gradient_accumulation_steps=4,
    num_generations=8,
    max_completion_length=640,
    temperature=1.0,
    learning_rate=1e-6,
    beta=0.0,
    optim="adafactor",
    bf16=True,
    model_init_kwargs={"dtype": "bfloat16"},
    logging_steps=1,
)


def grpo_kwargs(out_dir, seed, max_steps, save_steps, vllm_mode, vllm_port=8000,
                vllm_group_port=51216, vllm_gpu_memory_utilization=0.3, **overrides):
    kw = dict(FROZEN)
    kw.update(output_dir=str(out_dir), seed=seed, max_steps=max_steps,
              save_strategy="steps", save_steps=save_steps, save_only_model=False,
              save_total_limit=3, report_to=[])
    if vllm_mode == "none":
        kw.update(use_vllm=False)
    elif vllm_mode == "server":
        kw.update(use_vllm=True, vllm_mode="server", vllm_server_port=vllm_port,
                  vllm_group_port=vllm_group_port)
    elif vllm_mode == "colocate":
        kw.update(use_vllm=True, vllm_mode="colocate",
                  vllm_gpu_memory_utilization=vllm_gpu_memory_utilization)
    else:
        raise ValueError(f"unknown vllm_mode {vllm_mode!r}")
    kw.update(overrides)
    return kw


def lr_at(step, peak, total, warmup=0, schedule="linear"):
    """The learning rate the optimizer uses at (0-based) `step` of a `total`-step run (#246). Equals the library's
    schedules: linear (TRL's default) rises from 0 over `warmup` steps to `peak`, then falls linearly to 0 at `total`
    (warmup 0: just the fall); constant keeps `peak` (it has no warmup here)."""
    if schedule == "constant":
        return peak
    if schedule != "linear":
        raise ValueError(f"unknown schedule {schedule!r}")
    if step < warmup:
        return peak * step / max(1, warmup)
    return peak * max(0.0, (total - step) / max(1, total - warmup))


def summed_lr(upto, peak, total, warmup=0, schedule="linear"):
    """The learning rate summed over the first `upto` optimizer steps."""
    return sum(lr_at(i, peak, total, warmup, schedule) for i in range(upto))
