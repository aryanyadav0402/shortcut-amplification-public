"""#144: the LoRA weight arithmetic, the adapter merge and the sync that keeps the frozen base exact. Needs torch (CI has
it); PEFT, safetensors and the Hub are stand-ins here (tests/test_lora_slow.py runs the real stack on a GPU machine)."""
import contextlib
import importlib.util
import json
import sys
import types

import pytest

torch = pytest.importorskip("torch")

from shortcut_amp.audit_io import MODELS  # noqa: E402
from shortcut_amp.lora import (adapter_modules, adapter_scaling, check_lora_sync, keep_base_exact,  # noqa: E402
                               lora_line, merge_files, merged_weight)
from shortcut_amp.zhang import PROJECT_ROOT  # noqa: E402

Q = "base_model.model.model.layers.0.self_attn.q_proj"
CONFIG = {"peft_type": "LORA", "r": 1, "lora_alpha": 2, "use_rslora": False, "use_dora": False, "bias": "none",
          "fan_in_fan_out": False, "modules_to_save": None, "alpha_pattern": {}, "rank_pattern": {}}


def bf16(values):
    return torch.tensor(values, dtype=torch.bfloat16)


def test_merging_a_zero_adapter_gives_the_base_bit_for_bit():
    torch.manual_seed(0)
    w = torch.randn(4, 6).to(torch.bfloat16)
    got = merged_weight(w, torch.randn(2, 6), torch.zeros(4, 2), 2.0)
    assert got.dtype == torch.bfloat16 and torch.equal(got, w)


def test_a_known_adapter_gives_the_base_plus_the_scaled_product_rounded_once():
    w = bf16([[1.0, 1.0], [0.02, -3.0]])
    a, b = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.003], [0.001]])
    got = merged_weight(w, a, b, 2.0)
    assert torch.equal(got, (w.float() + 2.0 * (b @ a)).to(torch.bfloat16))
    assert got[0, 0].item() == 1.0078125 and got[0, 1].item() == 1.0 and got[1, 0] != w[1, 0]
    with pytest.raises(ValueError, match="fit"):              # never broadcast onto a weight of another shape
        merged_weight(w, a, torch.ones(1, 1), 1.0)


def test_saved_adapter_keys_name_the_base_weights_they_change():
    a, b = torch.ones(1, 2), torch.ones(2, 1)
    mods = adapter_modules({f"{Q}.lora_A.weight": a, f"{Q}.lora_B.weight": b})
    assert list(mods) == ["model.layers.0.self_attn.q_proj.weight"]
    got_a, got_b = mods["model.layers.0.self_attn.q_proj.weight"]
    assert got_a is a and got_b is b
    for bad in ({f"{Q}.lora_A.weight": a}, {f"{Q}.lora_magnitude_vector": a}, {"lm_head.weight": a}):
        with pytest.raises(ValueError):
            adapter_modules(bad)


def test_only_a_plain_lora_adapter_is_merged():
    assert adapter_scaling(CONFIG) == 2.0
    assert adapter_scaling({**CONFIG, "r": 16, "lora_alpha": 32}) == 2.0
    for change in ({"use_rslora": True}, {"use_dora": True}, {"bias": "all"}, {"modules_to_save": ["lm_head"]},
                   {"fan_in_fan_out": True}, {"alpha_pattern": {"q_proj": 4}}, {"rank_pattern": {"q_proj": 4}},
                   {"peft_type": "LOHA"}, {"init_lora_weights": "pissa"}, {"lora_bias": True}):
        with pytest.raises(ValueError):
            adapter_scaling({**CONFIG, **change})


def test_merging_writes_every_base_file_with_only_the_adapted_weights_changed(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    q, other, head = bf16([[1.0, 0.5], [0.25, 2.0]]), bf16([[3.0]]), bf16([[0.125]])
    torch.save({"model.layers.0.self_attn.q_proj.weight": q, "model.norm.weight": other}, base / "a.safetensors")
    torch.save({"lm_head.weight": head}, base / "b.safetensors")
    a, b = torch.tensor([[1.0, 1.0]]), torch.tensor([[0.1], [0.2]])
    state = {f"{Q}.lora_A.weight": a, f"{Q}.lora_B.weight": b}
    save = lambda tensors, path, metadata=None: torch.save(tensors, path)
    n = merge_files([base / "a.safetensors", base / "b.safetensors"], state, 2.0, tmp_path / "out",
                    load=torch.load, save=save)
    assert n == 1
    first, second = torch.load(tmp_path / "out" / "a.safetensors"), torch.load(tmp_path / "out" / "b.safetensors")
    assert torch.equal(first["model.layers.0.self_attn.q_proj.weight"], merged_weight(q, a, b, 2.0))
    assert not torch.equal(first["model.layers.0.self_attn.q_proj.weight"], q)
    assert torch.equal(first["model.norm.weight"], other) and torch.equal(second["lm_head.weight"], head)
    with pytest.raises(SystemExit):                                       # never writes into a directory that exists
        merge_files([base / "a.safetensors"], state, 2.0, tmp_path / "out", load=torch.load, save=save)
    with pytest.raises(SystemExit):                                       # an adapted weight that no base file holds
        merge_files([base / "b.safetensors"], state, 2.0, tmp_path / "out2", load=torch.load, save=save)


class PeftLike:
    """The parts of a PEFT model the sync uses, with PEFT 0.19.1's arithmetic: merging adds the float32 delta to the
    bfloat16 weight in place, unmerging subtracts the delta rounded to bfloat16."""

    def __init__(self):
        self.w = torch.nn.Parameter(bf16([[1.0, 1.0]]), requires_grad=False)
        self.norm = torch.nn.Parameter(bf16([1.0]), requires_grad=False)
        self.a = torch.nn.Parameter(torch.tensor([[1.0, 0.5]]))
        self.b = torch.nn.Parameter(torch.tensor([[0.00535]]))     # moves both weights; the first does not come back

    def named_parameters(self):
        yield f"{Q}.base_layer.weight", self.w
        yield "base_model.model.model.norm.weight", self.norm
        yield f"{Q}.lora_A.default.weight", self.a
        yield f"{Q}.lora_B.default.weight", self.b

    def delta(self):
        return 2.0 * (self.b.detach() @ self.a.detach())

    def merge_adapter(self):
        self.w.data += self.delta()

    def unmerge_adapter(self):
        self.w.data -= self.delta().to(torch.bfloat16)


def trainer_with_sync(model):
    pushed = []

    def sync():
        model.merge_adapter()
        pushed.append(model.w.detach().clone())
        model.unmerge_adapter()

    return types.SimpleNamespace(vllm_generation=types.SimpleNamespace(model=model, sync_weights=sync)), pushed


def test_pefts_merge_and_unmerge_alone_move_a_frozen_base_weight():
    model = PeftLike()
    trainer, _ = trainer_with_sync(model)
    trainer.vllm_generation.sync_weights()
    assert model.w[0, 0].item() != 1.0          # the reason for keep_base_exact


def test_the_base_is_put_back_after_every_sync_and_the_sampler_gets_the_merge_of_the_original():
    model = PeftLike()
    original = model.w.detach().clone()
    trainer, pushed = trainer_with_sync(model)
    pristine = keep_base_exact(trainer)
    assert list(pristine) == [f"{Q}.base_layer.weight"]          # only the wrapped layers' weights are ever merged
    for _ in range(3):
        trainer.vllm_generation.sync_weights()
        assert torch.equal(model.w, original)
    want = merged_weight(original, model.a.detach(), model.b.detach(), 2.0)
    assert not torch.equal(want, original) and len(pushed) == 3 and all(torch.equal(p, want) for p in pushed)


def test_the_merge_for_the_sampler_is_never_computed_under_autocast():
    model, seen = PeftLike(), []
    trainer = types.SimpleNamespace(vllm_generation=types.SimpleNamespace(
        model=model, sync_weights=lambda: seen.append(torch.is_autocast_enabled("cpu"))))
    keep_base_exact(trainer)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        trainer.vllm_generation.sync_weights()
    assert seen == [False]


def test_a_model_without_wrapped_weights_is_refused():
    bare = types.SimpleNamespace(named_parameters=lambda: iter([("model.norm.weight", torch.nn.Parameter(bf16([1.0])))]))
    with pytest.raises(SystemExit, match="LoRA"):
        keep_base_exact(types.SimpleNamespace(vllm_generation=types.SimpleNamespace(model=bare, sync_weights=None)))


def test_a_run_without_colocated_vllm_still_keeps_the_original_weights():
    model = PeftLike()
    trainer = types.SimpleNamespace(model=model, accelerator=types.SimpleNamespace(unwrap_model=lambda m: m))
    assert torch.equal(keep_base_exact(trainer)[f"{Q}.base_layer.weight"], model.w)


def adapter_directory(tmp_path, model):
    d = tmp_path / "final"
    d.mkdir()
    (d / "adapter_config.json").write_text(json.dumps(CONFIG))
    torch.save({f"{Q}.lora_A.weight": model.a.detach(), f"{Q}.lora_B.weight": model.b.detach()},
               d / "adapter_model.safetensors")
    return d


def test_the_end_of_run_check_compares_the_base_and_the_saved_adapters_merge(tmp_path, capsys):
    model = PeftLike()
    trainer, _ = trainer_with_sync(model)
    pristine = keep_base_exact(trainer)
    trainer.vllm_generation.sync_weights()
    d = adapter_directory(tmp_path, model)
    assert check_lora_sync(trainer, pristine, d, load=torch.load) is True
    line = [x for x in capsys.readouterr().out.splitlines() if x.startswith("LORA_CHECK")][-1]
    assert "base_changed=0" in line and "merged_differs=0 of 2" in line
    assert torch.equal(model.w, pristine[f"{Q}.base_layer.weight"])          # the check leaves the base as it found it
    model.w.data[0, 0] += 0.5
    assert check_lora_sync(trainer, pristine, d, load=torch.load) is False
    assert "base_changed=1" in capsys.readouterr().out


def test_the_lora_line_gives_the_dtypes_and_refuses_an_adapter_that_is_not_float32():
    args = types.SimpleNamespace(lora_rank=1, lora_alpha=2, lora_targets=["q_proj"])
    model = PeftLike()
    assert lora_line(model, args) == ("LORA rank=1 alpha=2 targets=q_proj adapter_dtype=float32 base_dtype=bfloat16 "
                                      "trainable=3")
    model.a.data = model.a.data.to(torch.bfloat16)
    with pytest.raises(SystemExit, match="adapter"):
        lora_line(model, args)
    model = PeftLike()
    model.norm.requires_grad_(True)
    with pytest.raises(SystemExit, match="outside"):
        lora_line(model, args)


@contextlib.contextmanager
def stand_ins(**modules):
    """Put stand-in modules into sys.modules (names with `__` for dots), and take them out again."""
    names = {k.replace("__", "."): v for k, v in modules.items()}
    old = {n: sys.modules.get(n) for n in names}
    sys.modules.update(names)
    try:
        yield
    finally:
        for n, m in old.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_here", PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hub_and_safetensors(snapshot, asked):
    def snapshot_download(name, revision=None, local_files_only=False):
        asked.append((name, revision, local_files_only))
        return str(snapshot)

    save = lambda tensors, path, metadata=None: torch.save(tensors, path)
    st_torch = module("safetensors.torch", load_file=torch.load, save_file=save)
    return dict(huggingface_hub=module("huggingface_hub", snapshot_download=snapshot_download),
                safetensors=module("safetensors", torch=st_torch), safetensors__torch=st_torch)


def merge_inputs(tmp_path, trained_on):
    base = tmp_path / "hub"
    base.mkdir()
    q = bf16([[1.0, 0.5], [0.25, 2.0]])
    torch.save({"model.layers.0.self_attn.q_proj.weight": q}, base / "model.safetensors")
    (base / "config.json").write_text(json.dumps({"torch_dtype": "bfloat16"}))
    (base / "generation_config.json").write_text("{}")
    (base / "tokenizer.json").write_text("the hub's tokenizer")
    model = PeftLike()
    model.b = torch.nn.Parameter(torch.tensor([[0.1], [0.2]]))              # a weight of 2 by 2
    adapter = adapter_directory(tmp_path, model)
    (adapter / "adapter_config.json").write_text(json.dumps({**CONFIG, "base_model_name_or_path": trained_on}))
    (adapter / "tokenizer.json").write_text("the run's tokenizer")
    (adapter / "tokenizer_config.json").write_text("{}")
    (adapter / "chat_template.jinja").write_text("template")
    return base, adapter, q, model


def test_the_merge_script_writes_a_model_directory_from_the_pinned_base_and_the_runs_adapter(tmp_path, capsys):
    name, revision = MODELS["1.5b"]
    base, adapter, q, model = merge_inputs(tmp_path, name)
    out, asked = tmp_path / "merged", []
    with stand_ins(**hub_and_safetensors(base, asked)):
        assert script("merge_lora").main(["--adapter", str(adapter), "--out", str(out)]) == 0
    assert asked == [(name, revision, True)]
    got = torch.load(out / "model.safetensors")["model.layers.0.self_attn.q_proj.weight"]
    assert torch.equal(got, merged_weight(q, model.a.detach(), model.b.detach(), 2.0)) and not torch.equal(got, q)
    assert (out / "config.json").exists() and (out / "generation_config.json").exists()
    assert (out / "tokenizer.json").read_text() == "the run's tokenizer" and (out / "chat_template.jinja").exists()
    manifest = json.loads((out / "merge_manifest.json").read_text())
    assert (manifest["base_model"], manifest["base_revision"], manifest["modules"], manifest["scaling"]) == (
        name, revision, 1, 2.0)
    assert capsys.readouterr().out.startswith("MERGED modules=1 scaling=2 ")


def test_the_merge_script_refuses_another_base_or_a_directory_without_the_tokenizer(tmp_path):
    base, adapter, _, _ = merge_inputs(tmp_path, MODELS["7b"][0])
    with stand_ins(**hub_and_safetensors(base, [])):
        merge = script("merge_lora")
        with pytest.raises(SystemExit, match="trained on"):
            merge.main(["--adapter", str(adapter), "--out", str(tmp_path / "m1")])
        (adapter / "tokenizer_config.json").unlink()
        with pytest.raises(SystemExit, match="tokenizer"):
            merge.main(["--adapter", str(adapter), "--model", "7b", "--out", str(tmp_path / "m2")])
    assert not (tmp_path / "m1").exists() and not (tmp_path / "m2").exists()


def test_the_weight_count_reads_the_base_of_the_asked_size(tmp_path):
    asked = []

    def snapshot_download(name, revision=None, local_files_only=False):
        asked.append((name, revision, local_files_only))
        raise SystemExit("stop here")

    argv = sys.argv
    with stand_ins(huggingface_hub=module("huggingface_hub", snapshot_download=snapshot_download),
                   safetensors=module("safetensors", safe_open=None)):
        try:
            count = script("weight_delta")
            for extra in ([], ["--model", "7b"]):
                sys.argv = ["weight_delta.py", "--ckpt", "x", "--out", str(tmp_path / "o.json"), *extra]
                with pytest.raises(SystemExit):
                    count.main()
        finally:
            sys.argv = argv
    assert asked == [(*MODELS["1.5b"], True), (*MODELS["7b"], True)]
