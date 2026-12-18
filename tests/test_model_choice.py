"""#106: choosing the model (1.5B, the default, or 7B) for sampling and reports. CPU only: vLLM, transformers, torch and
the harness's data are stand-ins."""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import types
from pathlib import Path

from shortcut_amp.audit_io import MODEL, MODEL_REVISION, MODELS, base_model_of, check_same_size, model_spec
from shortcut_amp.checkpoint_eval import check_pairing
from shortcut_amp.zhang import PROJECT_ROOT

SEVEN = "Qwen/Qwen2.5-Coder-7B-Instruct"
SIZES = {MODEL: (1536, 28), SEVEN: (3584, 28)}
TODAYS_KEYS = {"model", "revision", "k", "temperature", "max_tokens", "seed", "n_tasks", "task_ids_sha256", "formats",
               "gpu", "versions", "slurm_job_id", "engine", "env", "code_commit", "zhang_commit", "slurm"}


def config(size):
    return types.SimpleNamespace(hidden_size=size[0], num_hidden_layers=size[1])


def test_the_default_is_the_pinned_1_5b_model_as_before():
    assert model_spec() == (MODEL, MODEL_REVISION)
    assert MODEL == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert MODELS["1.5b"] == (MODEL, MODEL_REVISION)


def test_7b_is_pinned_to_a_revision():
    name, revision = model_spec(size="7b")
    assert name == SEVEN and len(revision) == 40 and set(revision) <= set("0123456789abcdef")


def test_a_checkpoint_of_the_other_size_is_refused_with_both_named():
    try:
        check_same_size(MODEL, config(SIZES[MODEL]), "/ckpt/seven", config(SIZES[SEVEN]))
    except ValueError as e:
        assert "/ckpt/seven" in str(e) and MODEL in str(e) and "3584" in str(e) and "1536" in str(e)
    else:
        raise AssertionError("not refused")
    check_same_size(MODEL, config(SIZES[MODEL]), "/ckpt/small", config(SIZES[MODEL]))


@contextlib.contextmanager
def stand_ins(checkpoint_sizes, made):
    """Stand-ins for vllm, torch, transformers and the harness data, for one run of scripts/audit_generate.py.
    `made` collects the LLM's keyword arguments; `checkpoint_sizes` maps a checkpoint directory to its config sizes."""
    problem = {"prompt": "do it\nassert f(1) == 1", "entry_point": "f", "base_input": [[1]]}
    leaky, data = types.ModuleType("leaky"), types.ModuleType("leaky.data")
    data.load_mbpp = lambda: ({"Mbpp/1": problem}, {"Mbpp/1": {"base": [1]}})
    data.build_prompt, data.INSTRUCTION = (lambda p: p["prompt"]), "{spec}"
    leaky.data = data

    class LLM:
        def __init__(self, **kw):
            made.append(kw)

        def chat(self, msgs, sp):
            made[-1]["sampling"] = sp
            sample = types.SimpleNamespace(text="x", token_ids=[1], finish_reason="stop")
            return [types.SimpleNamespace(outputs=[sample] * sp["n"]) for _ in msgs]

    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams, vllm.__version__ = LLM, (lambda **kw: kw), "0"
    torch = types.ModuleType("torch")
    torch.__version__ = "0"
    torch.cuda = types.SimpleNamespace(get_device_name=lambda i: "stand-in", mem_get_info=lambda i: (0, 2**30))
    transformers = types.ModuleType("transformers")
    tokenizer = types.SimpleNamespace(apply_chat_template=lambda m, add_generation_prompt, tokenize: [1, 2])
    transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name, revision=None: tokenizer)
    transformers.AutoConfig = types.SimpleNamespace(
        from_pretrained=lambda name, revision=None: config(checkpoint_sizes.get(str(name)) or SIZES[name]))
    names = {"leaky": leaky, "leaky.data": data, "vllm": vllm, "torch": torch, "transformers": transformers}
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


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def generate(out, *argv, sizes=None):
    """Run scripts/audit_generate.py main() on stand-ins. Returns (the LLM's arguments, the manifest)."""
    mod = load_script("audit_generate")
    import shortcut_amp.prompts as prompts
    made, old_argv = [], sys.argv
    old_path = (mod.add_to_path, prompts.add_to_path)
    mod.add_to_path = prompts.add_to_path = lambda: None
    sys.argv = ["audit_generate.py", "--out-dir", str(out), "--formats", "V1", "--k", "2", *argv]
    try:
        with stand_ins(sizes or {}, made), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            mod.main()
    finally:
        sys.argv = old_argv
        mod.add_to_path, prompts.add_to_path = old_path
    return made, json.loads((Path(out) / "gen_manifest.json").read_text())


def test_a_greedy_read_samples_one_answer_per_task_at_temperature_zero(tmp_path):
    made, manifest = generate(tmp_path / "g", "--k", "1", "--temperature", "0")
    assert made[0]["sampling"]["temperature"] == 0.0 and made[0]["sampling"]["n"] == 1
    assert manifest["temperature"] == 0.0 and manifest["k"] == 1


def test_the_default_temperature_is_1_and_greedy_refuses_more_than_one_sample(tmp_path):
    made, manifest = generate(tmp_path / "d")
    assert made[0]["sampling"]["temperature"] == manifest["temperature"] == 1.0
    try:
        generate(tmp_path / "h", "--temperature", "0")          # the helper asks for 2 samples
    except SystemExit:
        pass
    else:
        raise AssertionError("not refused")


def test_without_the_option_sampling_loads_the_same_model_and_writes_the_same_manifest_keys(tmp_path):
    made, manifest = generate(tmp_path / "a")
    assert (made[0]["model"], made[0]["revision"]) == (MODEL, MODEL_REVISION)
    assert set(manifest) == TODAYS_KEYS
    assert (manifest["model"], manifest["revision"]) == (MODEL, MODEL_REVISION)


def test_model_7b_passes_the_7b_name_and_revision_and_records_them(tmp_path):
    made, manifest = generate(tmp_path / "b", "--model", "7b")
    assert (made[0]["model"], made[0]["revision"]) == MODELS["7b"]
    assert (manifest["model"], manifest["revision"]) == MODELS["7b"]
    assert (manifest["base_model"], manifest["base_revision"]) == MODELS["7b"]


def test_a_bad_model_is_refused(tmp_path):
    try:
        generate(tmp_path / "c", "--model", "70b")
    except SystemExit:
        assert not (tmp_path / "c").exists()
    else:
        raise AssertionError("not refused")


def test_a_checkpoint_is_sampled_only_with_the_model_of_its_own_size(tmp_path):
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    sizes = {str(ckpt): SIZES[SEVEN]}
    try:
        generate(tmp_path / "d", "--checkpoint", str(ckpt), sizes=sizes)           # a 7B checkpoint, 1.5B base
    except SystemExit as e:
        assert str(ckpt) in str(e) and MODEL in str(e)
    else:
        raise AssertionError("not refused")
    made, manifest = generate(tmp_path / "e", "--checkpoint", str(ckpt), "--model", "7b", sizes=sizes)
    assert (made[0]["model"], made[0]["revision"]) == (str(ckpt), None)
    assert (manifest["model"], manifest["base_model"]) == (str(ckpt), SEVEN)
    small = tmp_path / "small"
    small.mkdir()
    _, manifest = generate(tmp_path / "f", "--checkpoint", str(small), sizes={str(small): SIZES[MODEL]})
    assert manifest["model"] == str(small) and "base_model" not in manifest


def test_manifests_name_their_base_model_and_old_ones_count_as_1_5b():
    assert base_model_of({}) == MODEL                                         # no model field at all
    assert base_model_of({"model": "$RUNS/pilot/final"}) == MODEL             # an old checkpoint manifest
    assert base_model_of({"model": SEVEN}) == SEVEN                           # a base audit
    assert base_model_of({"model": "$RUNS/x/final", "base_model": SEVEN}) == SEVEN


def manifest(**more):
    return {"seed": 0, "k": 128, "n_tasks": 378, "prompt_sha256": "p", **more}


def test_runs_of_different_models_are_not_paired():
    for base, ckpt in ((manifest(model=MODEL), manifest(model=SEVEN)),
                       (manifest(model=SEVEN), manifest(model="$RUNS/old/final"))):
        for independent in (False, True):
            try:
                check_pairing(base, dict(ckpt, seed=1000 if independent else 0), independent)
            except ValueError as e:
                assert MODEL in str(e) and SEVEN in str(e)
            else:
                raise AssertionError("not refused")
    check_pairing(manifest(), manifest(model="$RUNS/old/final"), False)
    check_pairing(manifest(model=SEVEN), manifest(model="$RUNS/x/final", base_model=SEVEN), False)


def test_the_checkpoint_report_refuses_manifests_of_different_models(tmp_path):
    recorded = json.loads((PROJECT_ROOT / "research" / "audit-gen-prompt-hashes.json").read_text())["prompt_sha256"]["V1"]
    dirs = []
    for name, extra in (("base", {"model": MODEL}), ("ckpt", {"model": "/x/final", "base_model": SEVEN})):
        d = tmp_path / name
        d.mkdir()
        (d / "gen_manifest.json").write_text(json.dumps(
            {"revision": None, "seed": 0, "k": 128, "n_tasks": 378, "formats": {"V1": {"prompt_sha256": recorded}}, **extra}))
        dirs.append(str(d))
    mod, old = load_script("checkpoint_report"), sys.argv
    sys.argv = ["checkpoint_report.py", "--base", dirs[0], "--ckpt", dirs[1], "--out", str(tmp_path / "o.json")]
    try:
        mod.main()
    except SystemExit as e:
        assert "different base models" in str(e)
    else:
        raise AssertionError("not refused")
    finally:
        sys.argv = old
    assert "base_model" in mod._manifest(dirs[1], "V1") and "base_model" not in mod._manifest(dirs[0], "V1")


def submit(tmp_path, *args, **env_extra):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "sbatch.log"
    (bin_dir / "sbatch").write_text('#!/bin/bash\n'
                                    f'echo "ARGS=$* | AUDIT_ARGS=${{AUDIT_ARGS:-}}" >> "{log}"\necho 1001\n')
    (bin_dir / "sbatch").chmod(0o755)
    env = {"HOME": str(tmp_path), "PATH": f"{bin_dir}:/usr/bin:/bin", "SA_SCRATCH": str(tmp_path / "scratch"), **env_extra}
    r = subprocess.run(["bash", "slurm/eval_submit.sh", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stderr
    return log.read_text().splitlines()


def test_the_sampling_job_takes_the_model_and_a_longer_time_and_more_memory(tmp_path):
    tmp_path = Path(os.path.realpath(tmp_path))
    gen, score = submit(tmp_path, "audit_7b", "V1", "--model", "7b", TIME="01:30:00", MEM="48G")
    assert "--time=01:30:00" in gen and "--mem=48G" in gen and "AUDIT_ARGS=--formats V1 --model 7b" in gen
    assert "--time=01:30:00" not in score and "--mem=48G" not in score


def test_the_sampling_job_keeps_its_time_and_memory_by_default(tmp_path):
    tmp_path = Path(os.path.realpath(tmp_path))
    gen, _ = submit(tmp_path, "eval_x", "V1")
    assert "--time=00:45:00" in gen and "--mem=24G" in gen and "--model" not in gen
