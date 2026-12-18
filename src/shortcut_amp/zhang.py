"""Locate Zhang's pinned harness (third_party/rlvr-leaky-suite) and expose its src/ for import."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ZHANG_ROOT = PROJECT_ROOT / "third_party" / "rlvr-leaky-suite"
ZHANG_SRC = ZHANG_ROOT / "src"
ZHANG_COMMIT = "9b6c86abeb4b837418b009d5354f81b43a28f84b"


def add_to_path():
    if not (ZHANG_SRC / "leaky" / "reward.py").exists():
        raise FileNotFoundError(
            f"Zhang harness missing at {ZHANG_ROOT}; run `git submodule update --init`"
        )
    src = str(ZHANG_SRC)
    if src not in sys.path:
        sys.path.insert(0, src)
