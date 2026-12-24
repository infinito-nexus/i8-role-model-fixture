import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[7]
ROLE = PROJECT_ROOT / "roles/svc-ai-model-fixture"
sys.path[:0] = [str(ROLE / "files/python"), str(ROLE / "tests/unit/python/support")]

__all__ = ["PROJECT_ROOT", "ROLE"]
