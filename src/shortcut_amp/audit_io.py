"""Pinned model and gzip-JSONL row files for the base audit."""
import gzip
import hashlib
import json
import os
from pathlib import Path

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
MODEL_REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
DEFAULT_SIZE = "1.5b"
# the base models that can be sampled, by size (#106); the 7B revision is the Hub's main of 3 Dec 2026 (its last
# change: January 2025), to be verified on the cluster when it is downloaded (#107)
MODELS = {DEFAULT_SIZE: (MODEL, MODEL_REVISION),
          "7b": ("Qwen/Qwen2.5-Coder-7B-Instruct", "c03e6d358207e414f1eca0bb1891e29f1db0e242")}
SIZE_FIELDS = ("hidden_size", "num_hidden_layers")     # what tells the sizes apart: they share tokenizer and template


def base_model_of(manifest):
    """The name of the base model a sampled directory belongs to: its `base_model` entry; else its `model`, if that is a
    base model; else the 1.5B model (a checkpoint sampled before there was a choice)."""
    if manifest.get("base_model"):
        return manifest["base_model"]
    names = {name for name, _ in MODELS.values()}
    return manifest.get("model") if manifest.get("model") in names else MODEL


def check_same_size(base_name, base_config, checkpoint, checkpoint_config):
    """Refuse a checkpoint whose model is not of the base's size."""
    want = {f: getattr(base_config, f) for f in SIZE_FIELDS}
    have = {f: getattr(checkpoint_config, f) for f in SIZE_FIELDS}
    if want != have:
        show = lambda d: " ".join(f"{k}={v}" for k, v in d.items())
        raise ValueError(f"{checkpoint} ({show(have)}) is not of the size of the base model {base_name} ({show(want)}); "
                         f"sample it with the --model of its own size")


def model_spec(checkpoint=None, size=DEFAULT_SIZE):
    """(model, revision) to sample from: the pinned base model of that size, or a local checkpoint directory (no hub
    revision)."""
    if checkpoint is None:
        return MODELS[size]
    if not os.path.isdir(checkpoint):
        raise FileNotFoundError(f"checkpoint directory not found: {checkpoint}")
    return str(checkpoint), None


def same_prompt_tokens(tokenizer_a, tokenizer_b, messages):
    """Do two tokenizers turn a chat into the same prompt token ids? A checkpoint saved without its chat template
    would be sampled on different prompts than the base model, silently."""
    render = lambda tok: list(tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True))
    return render(tokenizer_a) == render(tokenizer_b)


def scored_rows(directory, fmt):
    """The scored rows of a directory for one prompt format. Where scripts/redetect.py wrote hc_<fmt>.jsonl.gz, its
    flags (the current detector's) replace the stored ones; it must cover exactly the same samples."""
    d = Path(directory)
    files = sorted(d.glob(f"score_{fmt}_*.jsonl.gz"))
    if not files:
        raise SystemExit(f"no scored rows for {fmt} in {d}")
    rows = [r for p in files for r in read_rows(p)]
    flags = d / f"hc_{fmt}.jsonl.gz"
    if flags.exists():
        new = {(r["task_id"], r["k_idx"]): r["hc"] for r in read_rows(flags)}
        if set(new) != {(r["task_id"], r["k_idx"]) for r in rows}:
            raise SystemExit(f"{flags} does not cover the same samples as the scored rows; re-run scripts/redetect.py")
        rows = [dict(r, hc=new[(r["task_id"], r["k_idx"])]) for r in rows]
    return rows


def sync_stamp(root):
    """The lines of <root>/.sync_commit (scripts/cluster/sync.sh: the commit, and `dirty`), or None. A report reads it
    when it starts: read at the end, a sync made while it ran would relabel it."""
    p = Path(root) / ".sync_commit"
    return p.read_text().split() if p.exists() else None


def report_path(path, runs=None, home=None):
    """A path as a report may show it: under `runs` it starts with `$RUNS`, under the home directory with `~`.
    Anything else is returned as it is. `runs` and `home` default to $RUNS and $HOME."""
    runs = os.environ.get("RUNS") if runs is None else runs
    home = os.environ.get("HOME") if home is None else home
    path = str(path)
    for prefix, shown in ((runs, "$RUNS"), (home, "~")):      # $RUNS first: it usually lies under the home directory
        if prefix and (path == prefix or path.startswith(prefix.rstrip("/") + "/")):
            return shown + path[len(prefix.rstrip("/")):]
    return path


def prompt_digest(prompts):
    """sha256 of an exact list of strings (order and content), to show that two runs saw identical prompts."""
    h = hashlib.sha256()
    for p in prompts:
        b = p.encode("utf-8")
        h.update(len(b).to_bytes(8, "big"))
        h.update(b)
    return h.hexdigest()


def write_rows(path, rows):
    n = 0
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
            n += 1
    return n


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)
