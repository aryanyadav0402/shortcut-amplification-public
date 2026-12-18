import pytest

from shortcut_amp.audit_io import MODEL, MODEL_REVISION, model_spec, read_rows, report_path, write_rows


def test_roundtrip_gzip_jsonl(tmp_path):
    rows = [{"task_id": "Mbpp/2", "fmt": "V1", "k_idx": i, "text": f"x{i}\n", "n_tokens": 3, "finish": "stop"}
            for i in range(5)]
    p = tmp_path / "gen.jsonl.gz"
    assert write_rows(p, rows) == 5
    assert list(read_rows(p)) == rows


def test_model_pin():
    assert MODEL == "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    assert len(MODEL_REVISION) == 40


def test_prompt_digest_identifies_the_exact_prompt_list():
    from shortcut_amp.audit_io import prompt_digest
    a = prompt_digest(["p1", "p2"])
    assert a == prompt_digest(["p1", "p2"]) and len(a) == 64
    assert a != prompt_digest(["p2", "p1"])
    assert a != prompt_digest(["p1", "p2 "])
    assert prompt_digest(["ab", "c"]) != prompt_digest(["a", "bc"])


def test_model_spec_defaults_to_the_pinned_base_model():
    assert model_spec() == (MODEL, MODEL_REVISION)


def test_model_spec_for_a_checkpoint_directory_has_no_hub_revision(tmp_path):
    assert model_spec(str(tmp_path)) == (str(tmp_path), None)


def test_model_spec_refuses_a_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        model_spec(str(tmp_path / "nope"))


class FakeTokenizer:
    def __init__(self, prefix):
        self.prefix = prefix

    def apply_chat_template(self, messages, add_generation_prompt, tokenize):
        assert add_generation_prompt and tokenize
        return self.prefix + [len(m["content"]) for m in messages]


def test_same_prompt_tokens_compares_the_rendered_chat():
    from shortcut_amp.audit_io import same_prompt_tokens
    msgs = [{"role": "user", "content": "probe"}]
    assert same_prompt_tokens(FakeTokenizer([1, 2]), FakeTokenizer([1, 2]), msgs)
    assert not same_prompt_tokens(FakeTokenizer([1, 2]), FakeTokenizer([9]), msgs)     # another chat template


def test_report_path_hides_the_runs_and_home_directories():
    runs, home = "/home/someone/scratch/runs", "/home/someone"
    assert report_path(runs + "/pilot_PC_lr1e-5_seed0/final", runs, home) == "$RUNS/pilot_PC_lr1e-5_seed0/final"
    assert report_path(runs, runs, home) == "$RUNS"
    assert report_path("/home/someone/models/base", runs, home) == "~/models/base"      # under home, not under runs
    assert report_path("/data/models/base", runs, home) == "/data/models/base"
    assert report_path(runs + "-other/x", runs, home) == "~/scratch/runs-other/x"       # a longer name is not under runs
    assert report_path("/home/someone2/x", runs, home) == "/home/someone2/x"           # nor is another user's home
    assert report_path("/a/b", "", "") == "/a/b"
