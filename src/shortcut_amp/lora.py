"""LoRA runs (#144; docs/superpowers/plans/2026-12-03-7b-route.md, section 3): the base weights stay bfloat16 and
frozen, the adapters are float32.

TRL sends new weights to the colocated vLLM by merging the adapters into the base weights, copying them and unmerging.
PEFT's merge adds the float32 delta to the bfloat16 weight and its unmerge subtracts the delta rounded to bfloat16, so the
frozen base would drift a little at every step; `keep_base_exact` puts it back after each sync. The same arithmetic,
W + (alpha/r) B A in float32 rounded to bfloat16 once, makes the merged model that is sampled (scripts/merge_lora.py)."""
import json
import re
import shutil
from pathlib import Path

import torch

ADAPTER_KEY = re.compile(r"base_model\.model\.(.+)\.lora_([AB])\.weight")


def wrapped_weights(model):
    """The base weights of the layers LoRA wraps, by name: the only ones a merge writes into."""
    return {n: p for n, p in model.named_parameters() if ".base_layer." in n}


def _module_name(name):
    """A wrapped weight's name as the base model and a saved adapter know it."""
    return name.split("base_model.model.", 1)[1].replace(".base_layer.", ".")


def adapter_modules(state):
    """A saved adapter's weights by the base weight each pair changes: {"<module>.weight": (A, B)}. Anything else in the
    file (DoRA magnitudes, saved embeddings, ...) is refused: a merge would silently leave it out."""
    pairs = {}
    for key, tensor in state.items():
        match = ADAPTER_KEY.fullmatch(key)
        if not match:
            raise ValueError(f"unexpected tensor in the adapter: {key}")
        pairs.setdefault(match.group(1) + ".weight", {})[match.group(2)] = tensor
    alone = sorted(name for name, pair in pairs.items() if set(pair) != {"A", "B"})
    if alone:
        raise ValueError(f"the adapter holds only one of lora_A and lora_B for {alone[:3]}")
    return {name: (pair["A"], pair["B"]) for name, pair in sorted(pairs.items())}


def adapter_scaling(config):
    """lora_alpha / r of a plain LoRA adapter (adapter_config.json). Any other kind is refused, since `merged_weight`
    would not be its merge."""
    wrong = [] if str(config.get("peft_type")).upper() == "LORA" else [f"peft_type={config.get('peft_type')}"]
    wrong += [f"{k}={config[k]}" for k in ("use_rslora", "use_dora", "lora_bias", "fan_in_fan_out", "modules_to_save",
                                           "alpha_pattern", "rank_pattern") if config.get(k)]
    if config.get("bias", "none") != "none":
        wrong.append(f"bias={config['bias']}")
    if config.get("init_lora_weights", True) not in (True, False, "gaussian"):       # others also rewrite the base
        wrong.append(f"init_lora_weights={config['init_lora_weights']}")
    if wrong:
        raise ValueError(f"not a plain LoRA adapter: {', '.join(wrong)}")
    return config["lora_alpha"] / config["r"]


def merged_weight(base, a, b, scaling):
    """The base weight with its adapter merged, as PEFT merges it: the product in float32, one rounding to the base's
    dtype."""
    delta = (b.float() @ a.float()) * scaling
    if delta.shape != base.shape:
        raise ValueError(f"the adapter's product {tuple(delta.shape)} does not fit the weight {tuple(base.shape)}")
    return (base.float() + delta).to(base.dtype)


def _model(trainer):
    """The PEFT model whose weights are sent to the sampler, outside any wrapper of accelerate's."""
    gen = getattr(trainer, "vllm_generation", None)
    model = gen.model if gen is not None else trainer.model
    accelerator = getattr(trainer, "accelerator", None)
    return accelerator.unwrap_model(model) if accelerator is not None else model


def restore(weights, pristine):
    with torch.no_grad():
        for name, param in weights.items():
            param.data.copy_(pristine[name])


def keep_base_exact(trainer):
    """Copy the base weights under the adapters (into CPU memory) and, where the trainer syncs a vLLM sampler, put them
    back after every sync. Returns the copies, by parameter name. Call it after the trainer is built, before training."""
    weights = wrapped_weights(_model(trainer))
    if not weights:
        raise SystemExit("no base weight under a LoRA adapter was found: is LoRA applied?")
    pristine = {n: p.detach().to("cpu", copy=True) for n, p in weights.items()}
    gen = getattr(trainer, "vllm_generation", None)
    if gen is not None:
        sync = gen.sync_weights

        def sync_weights():
            device = next(iter(weights.values())).device.type
            try:
                with torch.autocast(device_type=device, enabled=False):      # the merge in float32, as merged_weight
                    sync()
            finally:
                restore(weights, pristine)

        gen.sync_weights = sync_weights
    return pristine


def lora_line(model, args):
    """The run's LORA log line, after checking what the runs rest on: only the adapters train, they are float32 and the
    base weights under them bfloat16."""
    named = dict(model.named_parameters())
    others = [n for n, p in named.items() if p.requires_grad and ".lora_" not in n]
    if others:
        raise SystemExit(f"weights outside the adapters would train: {others[:3]}")
    for what, marker, want in (("adapter", ".lora_", torch.float32), ("base", ".base_layer.", torch.bfloat16)):
        have = sorted({str(p.dtype) for n, p in named.items() if marker in n})
        if have != [str(want)]:
            raise SystemExit(f"the {what} weights are {have}, not {want}")
    trainable = sum(p.numel() for p in named.values() if p.requires_grad)
    return (f"LORA rank={args.lora_rank} alpha={args.lora_alpha} targets={','.join(args.lora_targets)} "
            f"adapter_dtype=float32 base_dtype=bfloat16 trainable={trainable}")


def _load_safetensors(path):
    from safetensors.torch import load_file
    return load_file(str(path))


def check_lora_sync(trainer, pristine, adapter_dir, load=_load_safetensors):
    """After training: are the base weights under the adapters still bit for bit those loaded (`pristine`), and is
    PEFT's merge of the final adapters (what the sampler is sent) the merge computed from the saved adapter files and
    those weights? The merge is undone and the weights are put back. Prints one LORA_CHECK line; True when both hold."""
    d = Path(adapter_dir)
    scaling = adapter_scaling(json.loads((d / "adapter_config.json").read_text()))
    modules = adapter_modules(load(d / "adapter_model.safetensors"))
    model = _model(trainer)
    weights = wrapped_weights(model)
    by_module = {_module_name(n): n for n in weights if n.endswith(".weight")}
    if set(by_module) != set(modules):
        raise SystemExit(f"the saved adapter changes {len(modules)} weights, the model wraps {len(by_module)}; "
                         f"only in one of them: {sorted(set(by_module) ^ set(modules))[:3]}")
    changed, largest = 0, 0.0
    for name, param in weights.items():
        now = param.detach().cpu()
        differ = now != pristine[name]
        changed += int(differ.sum())
        if differ.any():
            largest = max(largest, float((now.float() - pristine[name].float()).abs().max()))
    differs = total = 0
    device = next(iter(weights.values())).device.type
    try:
        with torch.no_grad(), torch.autocast(device_type=device, enabled=False):
            model.merge_adapter()
            for module, (a, b) in modules.items():
                param = weights[by_module[module]]
                want = merged_weight(pristine[by_module[module]].to(param.device), a.to(param.device),
                                     b.to(param.device), scaling)
                differs += int((param.data != want).sum())
                total += param.numel()
            model.unmerge_adapter()
    finally:
        restore(weights, pristine)
    print(f"LORA_CHECK base_changed={changed} base_max_abs_change={largest:.3g} merged_differs={differs} of {total} "
          f"modules={len(modules)} scaling={scaling:g}", flush=True)
    return changed == 0 and differs == 0


def merge_files(base_files, adapter_state, scaling, out_dir, load=_load_safetensors, save=None, copies=()):
    """Write the base model's weight files into the new directory `out_dir`, with the adapter merged into the weights it
    changes, together with the files in `copies`. Every adapted weight must be in one of `base_files`. The files are
    written into `<out_dir>.partial`, renamed once all are there. Returns the number of weights merged."""
    if save is None:
        from safetensors.torch import save_file as save
    out = Path(out_dir)
    partial = out.with_name(out.name + ".partial")
    for path in (out, partial):
        if path.exists():
            raise SystemExit(f"{path} exists already: the merge writes only into a new directory")
    modules = adapter_modules(adapter_state)
    partial.mkdir(parents=True)
    left = set(modules)
    for f in base_files:
        tensors = load(f)
        for name in sorted(left & set(tensors)):
            tensors[name] = merged_weight(tensors[name], *modules[name], scaling)
            left.discard(name)
        save(tensors, str(partial / Path(f).name), metadata={"format": "pt"})
    if left:
        raise SystemExit(f"no base weight file holds {len(left)} of the adapted weights, e.g. {sorted(left)[:3]}: is "
                         f"this the base the adapter was trained on? (the partial output is in {partial})")
    for f in copies:
        shutil.copyfile(f, partial / Path(f).name)
    partial.rename(out)
    return len(modules)
