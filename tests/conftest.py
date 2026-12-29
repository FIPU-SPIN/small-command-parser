"""Without the training packages, only the tests that need none of them are collected."""
import re
import sys
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if not (find_spec("torch") and find_spec("transformers") and find_spec("gguf")):
    needs = re.compile(r"^\s*(import|from) (torch|transformers|gguf|safetensors|train|teacher|kd)\b", re.MULTILINE)
    collect_ignore = [p.name for p in Path(__file__).parent.glob("test_*.py") if needs.search(p.read_text(encoding="utf-8"))]
