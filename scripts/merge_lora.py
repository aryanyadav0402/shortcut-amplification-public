"""Merge a LoRA run's final adapter into the pinned base weights, so that the sampling scripts load it as a model (#144).

    python scripts/merge_lora.py --adapter $RUNS/<run>/final --out $RUNS/<run>/merged [--model 1.5b|7b]

Writes into --out, a new directory: the base model's weight files with the adapted weights merged (bfloat16, as PEFT
merges: W + (alpha/r) B A in float32, rounded once; shortcut_amp.lora), the base's config.json and generation_config.json,
the tokenizer files saved beside the adapter, and merge_manifest.json. Needs the base model in the local Hugging Face
cache; --model must be the size the adapter was trained on.
"""
import argparse
import json
from pathlib import Path

from shortcut_amp.audit_io import DEFAULT_SIZE, MODELS, report_path, sync_stamp
from shortcut_amp.lora import adapter_scaling, merge_files
from shortcut_amp.zhang import PROJECT_ROOT

BASE_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
                   "added_tokens.json", "chat_template.jinja")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="a LoRA run's final/ directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", choices=sorted(MODELS), default=DEFAULT_SIZE, help="the base model's size")
    a = ap.parse_args(argv)
    stamp = sync_stamp(PROJECT_ROOT)                      # read at the start (see sync_stamp)
    name, revision = MODELS[a.model]
    adapter = Path(a.adapter)
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != name:
        raise SystemExit(f"the adapter was trained on {config.get('base_model_name_or_path')}, not on the "
                         f"--model {a.model} base {name}")
    scaling = adapter_scaling(config)
    if not (adapter / "tokenizer_config.json").exists():
        raise SystemExit(f"no tokenizer_config.json in {report_path(adapter)}: the trainer saves the tokenizer there")

    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    base = Path(snapshot_download(name, revision=revision, local_files_only=True))
    base_config = json.loads((base / "config.json").read_text())
    dtype = base_config.get("torch_dtype") or base_config.get("dtype")
    if dtype != "bfloat16":
        raise SystemExit(f"the base files of {name} are {dtype}, not bfloat16: merging into them would not give the "
                         f"weights the sampler saw during training")
    weights = sorted(base.glob("*.safetensors"))
    if not weights:
        raise SystemExit(f"no safetensors file in the base snapshot of {name}")
    copies = [d / f for d, files in ((base, BASE_FILES), (adapter, TOKENIZER_FILES)) for f in files if (d / f).exists()]
    modules = merge_files(weights, load_file(str(adapter / "adapter_model.safetensors")), scaling, a.out, copies=copies)

    manifest = {"base_model": name, "base_revision": revision, "adapter": report_path(adapter), "r": config["r"],
                "lora_alpha": config["lora_alpha"], "scaling": scaling, "modules": modules, "sync_commit": stamp}
    (Path(a.out) / "merge_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"MERGED modules={modules} scaling={scaling:g} base={name}@{revision} out={report_path(a.out)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
