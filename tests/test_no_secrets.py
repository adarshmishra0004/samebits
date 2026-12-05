"""Nothing secret-shaped may sit in a file git tracks.

Public secret scanners (GitHub's included) flag any string shaped like a known
key, real or fake, so tests build fake keys at runtime ("AIza" + "...") instead
of writing them out. When the real Gemini key is available locally, this also
checks that no tracked file holds it or a 16-character piece of it.
"""
import os
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PATTERNS = {
    "Google API key": r"AIza[0-9A-Za-z_\-]{35}",
    "GitHub token": r"(ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{36}|github_pat_[0-9A-Za-z_]{40,}",
    "Hugging Face token": r"hf_[0-9A-Za-z]{30,}",
    "OpenAI/Anthropic key": r"sk-(ant-)?[0-9A-Za-z_\-]{32,}",
    "AWS key id": r"AKIA[0-9A-Z]{16}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}


def _tracked_files():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    for name in out.decode().split("\0"):
        p = ROOT / name
        if name and p.is_file() and not p.is_symlink():
            yield name, p.read_bytes().decode("utf-8", "ignore")


def _real_key():
    """The local Gemini key, read the same way the runner reads it; None if absent."""
    env_local = ROOT / ".env.local"
    if not env_local.is_file():
        return None
    conf = dict(re.findall(r"^(\w+)=(.*)$", env_local.read_text(), re.M))
    path, var = conf.get("SAMEBITS_GEMINI_ENV_FILE"), conf.get("SAMEBITS_GEMINI_KEY_VAR")
    if not path or not var or not Path(os.path.expanduser(path)).is_file():
        return None
    m = re.search(rf"^(?:export )?{re.escape(var)}=(.*)$", Path(os.path.expanduser(path)).read_text(), re.M)
    return m.group(1).strip().strip("\"'") if m else None


def test_no_secret_shaped_strings_in_tracked_files():
    found = [f"{name}: {kind}" for name, text in _tracked_files()
             for kind, pat in PATTERNS.items() if re.search(pat, text)]
    assert not found, "secret-shaped strings in tracked files (values not shown):\n" + "\n".join(found)


def test_real_gemini_key_not_in_tracked_files():
    key = _real_key()
    if not key or len(key) < 16:
        pytest.skip("no local Gemini key to check against")
    pieces = {key[i:i + 16] for i in range(0, len(key) - 15, 4)}
    found = [name for name, text in _tracked_files() if any(p in text for p in pieces)]
    assert not found, "the real Gemini key (or a piece of it) is in: " + ", ".join(found)
