"""#195: scripts/weight_delta.py writes the pinned base's name in its report, not the name of a tensor it read.
Pure Python: safetensors, the Hub and the counting (tests/test_weights.py) are stand-ins."""
import contextlib
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

from shortcut_amp.audit_io import MODELS
from shortcut_amp.zhang import PROJECT_ROOT

COUNT = {"changed": 0, "n": 0, "frac_changed": 0.0, "by_base_magnitude": {"n": [], "frac_changed": []},
         "change_size_in_bf16_steps": {"count": []}}


@contextlib.contextmanager
def safe_open(path, framework):
    """One tensor in every file."""
    yield types.SimpleNamespace(keys=lambda: ["model.norm.weight"],
                                get_tensor=lambda key: types.SimpleNamespace(dtype="torch.bfloat16"))


def stand_in(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def count_report(base_dir, ckpt_dir, out):
    """Run the script's main() as the job does: no --base, so the pinned base comes from the Hub cache."""
    modules = {
        "safetensors": stand_in("safetensors", safe_open=safe_open),
        "huggingface_hub": stand_in("huggingface_hub", snapshot_download=lambda *a, **k: str(base_dir)),
        "shortcut_amp.weights": stand_in("shortcut_amp.weights", EDGES=[1.0], add_counts=lambda total, c: c,
                                         delta_counts_both=lambda x, y: (None, None),
                                         count_sections=lambda *a: {"all": COUNT, "groups": {}}),
    }
    old, argv = {n: sys.modules.get(n) for n in modules}, sys.argv
    sys.modules.update(modules)
    try:
        spec = importlib.util.spec_from_file_location("weight_delta_here", PROJECT_ROOT / "scripts" / "weight_delta.py")
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        sys.argv = ["weight_delta.py", "--ckpt", str(ckpt_dir), "--out", str(out)]
        script.main()
    finally:
        sys.argv = argv
        for n, m in old.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m
    return json.loads(out.read_text())


def test_the_report_names_the_pinned_base_not_a_tensor_it_read():
    with tempfile.TemporaryDirectory() as tmp:
        base, ckpt = Path(tmp) / "base", Path(tmp) / "ckpt"
        for d in (base, ckpt):
            d.mkdir()
            (d / "model.safetensors").write_bytes(b"")
        report = count_report(base, ckpt, Path(tmp) / "report.json")
    name, revision = MODELS["1.5b"]
    assert report["tensors_compared"] == 1
    assert report["base"] == f"{name}@{revision}"
