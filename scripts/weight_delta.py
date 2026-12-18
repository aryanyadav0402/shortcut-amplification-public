"""How many weights a checkpoint changed relative to the base model, by the size of the base weight.

    python scripts/weight_delta.py --ckpt $RUNS/<run>/final --out research/<name>.json [--model 1.5b|7b] [--base DIR_OR_FILE]

Reads one tensor at a time from the safetensors files, so it needs little memory. Without --base it uses the pinned
base model of --model's size from the local Hugging Face cache. A LoRA run's merged/ directory (scripts/merge_lora.py)
is a checkpoint like any other.
"""
import argparse
import json
from pathlib import Path

from safetensors import safe_open

from shortcut_amp.audit_io import DEFAULT_SIZE, MODELS, report_path
from shortcut_amp.weights import EDGES, add_counts, count_sections, delta_counts_both


def _files(path):
    p = Path(path)
    files = sorted(p.glob("*.safetensors")) if p.is_dir() else [p]
    if not files:
        raise SystemExit(f"no safetensors file in {path}")
    return files


def _index(path):
    """tensor name -> file that holds it"""
    out = {}
    for f in _files(path):
        with safe_open(str(f), framework="pt") as sf:
            for k in sf.keys():
                out[k] = f
    return out


def _group(name):
    if "embed" in name or name.startswith("lm_head"):
        return "embedding"
    if "norm" in name:
        return "norm"
    if name.endswith(".bias"):
        return "bias"
    if "attn" in name:
        return "attention"
    if "mlp" in name:
        return "mlp"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_SIZE, help="the pinned base's size, without --base")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base_path = a.base
    name, revision = MODELS[a.model]
    if base_path is None:
        from huggingface_hub import snapshot_download
        base_path = snapshot_download(name, revision=revision, local_files_only=True)

    base, ckpt = _index(base_path), _index(a.ckpt)
    common = sorted(set(base) & set(ckpt))
    total, groups, dtypes = None, {}, {"base": set(), "ckpt": set()}
    total_cast, groups_cast = None, {}      # the same counts after casting the checkpoint to bfloat16
    for key in common:                      # not `name`: that is the pinned model's, written into the report below
        with safe_open(str(base[key]), framework="pt") as fb, safe_open(str(ckpt[key]), framework="pt") as fc:
            x, y = fb.get_tensor(key), fc.get_tensor(key)
        dtypes["base"].add(str(x.dtype))
        dtypes["ckpt"].add(str(y.dtype))
        c, c_cast = delta_counts_both(x, y)
        total = add_counts(total, c)
        groups[_group(key)] = add_counts(groups.get(_group(key)), c)
        total_cast = add_counts(total_cast, c_cast)
        groups_cast[_group(key)] = add_counts(groups_cast.get(_group(key)), c_cast)

    # no home directory or user name in a report: the pinned base model by name, other paths relative to $RUNS or ~
    out = {"base": f"{name}@{revision}" if a.base is None else report_path(base_path),
           "ckpt": report_path(a.ckpt), "tensors_compared": len(common),
           "only_in_base": sorted(set(base) - set(ckpt)), "only_in_ckpt": sorted(set(ckpt) - set(base)),
           "dtypes": {k: sorted(v) for k, v in dtypes.items()},
           **count_sections(total, groups, total_cast, groups_cast, dtypes["ckpt"])}
    Path(a.out).write_text(json.dumps(out, indent=1))

    s = out["all"]
    print(f"WEIGHTS tensors={len(common)} dtypes={out['dtypes']} only_in_base={len(out['only_in_base'])} only_in_ckpt={len(out['only_in_ckpt'])}")
    print(f"changed {s['changed']:,} of {s['n']:,} weights ({s['frac_changed']:.4%})")
    labels = [f"<{EDGES[0]:g}"] + [f"{lo:g}-{hi:g}" for lo, hi in zip(EDGES, EDGES[1:])] + [f">={EDGES[-1]:g}"]
    for lab, n, fr in zip(labels, s["by_base_magnitude"]["n"], s["by_base_magnitude"]["frac_changed"]):
        print(f"  |w| {lab:>12}: {n:>13,} weights, changed {'n/a' if fr is None else format(fr, '.4%')}")
    print("  change size (bf16 steps) 1 / 2 / 3-4 / 5+:", s["change_size_in_bf16_steps"]["count"])
    for g, c in out["groups"].items():
        print(f"  {g:>10}: changed {c['frac_changed']:.4%} of {c['n']:,}")
    if "after_bf16_cast" in out:       # the checkpoint is not bfloat16: what the sampler sees after the cast
        c = out["after_bf16_cast"]["all"]
        print(f"after the cast to bf16: changed {c['changed']:,} of {c['n']:,} weights ({c['frac_changed']:.4%})")


if __name__ == "__main__":
    main()
