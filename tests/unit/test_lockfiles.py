"""The container installs requirements.lock; it must match uv.lock exactly."""
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_requirements_lock_matches_uv_lock():
    locked = {p["name"]: p["version"]
              for p in tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))["package"]}
    text = (ROOT / "requirements.lock").read_text(encoding="utf-8")
    exported = dict(re.findall(r"^([A-Za-z0-9_.-]+)==([^\s;]+)", text, re.M))
    assert exported and all(locked[name] == version for name, version in exported.items())
    assert set(locked) - set(exported) == {"bondengine"}
    assert "--hash=sha256:" in text
