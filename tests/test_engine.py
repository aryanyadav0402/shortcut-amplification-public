"""The sampling engine is pinned to bfloat16, so that checkpoints saved in float32 are sampled like the base model."""
import ast

from shortcut_amp.engine import ENGINE
from shortcut_amp.zhang import PROJECT_ROOT


def test_the_sampling_engine_dtype_is_bfloat16():
    assert ENGINE["dtype"] == "bfloat16"
    assert {"gpu_memory_utilization", "max_model_len"} <= set(ENGINE)


def test_audit_generate_builds_its_engine_from_that_setting_and_records_it():
    src = (PROJECT_ROOT / "scripts" / "audit_generate.py").read_text()
    tree = ast.parse(src)
    imported = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "shortcut_amp.engine"]
    assert imported and "ENGINE" in [a.name for a in imported[0].names]
    llm = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "LLM"]
    assert len(llm) == 1 and any(k.arg is None and getattr(k.value, "id", None) == "ENGINE" for k in llm[0].keywords)
    assert 'manifest["engine"] = ENGINE' in src                      # the dtype goes into every manifest
    assert "ENGINE = " not in src                                    # no second, unpinned copy in the script
