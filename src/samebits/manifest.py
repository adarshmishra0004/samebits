"""Run manifests (docs/CONTRACTS.md §5) and artifact-manifest checks (§4).

``run.json`` records the conditions of one run: which model files, item list and sampler, which
code, which machine, whether the canaries held. Machine facts come from ``sysctl``,
``sw_vers`` and ``pmset``. Code identity is the git commit (plus a hash of any uncommitted
diff) when the repository has one, otherwise a sha256 of the ``src/`` and ``configs/`` trees (also the case
for a repository that has no commit yet: nothing is committed until the study is frozen).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

from .ledger import Layout, sha256_file, sha256_hex, split_config_id

RUN_SCHEMA = "run/1"
ARTIFACT_SCHEMA = "artifact/1"

Runner = Callable[[list[str]], str | None]


def _run(args: list[str], cwd: Path | None = None, timeout: float = 15.0) -> str | None:
    """stdout of a command, or None if it is missing, fails or times out."""
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_run_id(config_id: str, bench: str, seed: int, now: dt.datetime | None = None) -> str:
    """``<UTC yyyymmddThhmmss>-<config_id with / -> _>-s<seed>-<bench>`` (CONTRACTS §1)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    return f"{now.strftime('%Y%m%dT%H%M%S')}-{config_id.replace('/', '_')}-s{seed}-{bench}"


# ------------------------------------------------------------------ machine
def parse_ac_power(pmset_batt: str | None) -> bool | None:
    """``pmset -g batt``: "Now drawing from 'AC Power'" or "'Battery Power'"."""
    if not pmset_batt:
        return None
    first = pmset_batt.splitlines()[0]
    if "AC Power" in first:
        return True
    if "Battery Power" in first:
        return False
    return None


def parse_low_power(pmset_all: str | None) -> bool | None:
    """``pmset -g``: ``lowpowermode 1`` on laptops that expose it, else ``powermode 1`` (0 auto, 1 low, 2 high)."""
    if not pmset_all:
        return None
    m = re.search(r"^\s*lowpowermode\s+(\d)", pmset_all, re.M)
    if m:
        return m.group(1) == "1"
    m = re.search(r"^\s*powermode\s+(\d)", pmset_all, re.M)
    return (m.group(1) == "1") if m else None


def machine_facts(run: Callable[..., str | None] = _run) -> dict[str, Any]:
    chip = (run(["sysctl", "-n", "machdep.cpu.brand_string"]) or "").strip() or None
    mem = (run(["sysctl", "-n", "hw.memsize"]) or "").strip()
    ram_gb: float | int | None = None
    if mem.isdigit():
        gb = int(mem) / 2**30
        ram_gb = int(gb) if gb == int(gb) else round(gb, 2)
    macos = (run(["sw_vers", "-productVersion"]) or "").strip() or None
    build = (run(["sw_vers", "-buildVersion"]) or "").strip() or None
    return {
        "chip": chip,
        "ram_gb": ram_gb,
        "macos": macos,
        "macos_build": build,
        "on_ac_power": parse_ac_power(run(["pmset", "-g", "batt"])),
        "low_power_mode": parse_low_power(run(["pmset", "-g"])),
    }


# ------------------------------------------------------------------ code and environment
CODE_TREES = ("src", "configs")   # what the code identity covers when there is no commit: code and study configuration


def tree_sha256(root: Path, subdirs: tuple[str, ...] = CODE_TREES) -> str:
    """sha256 over (path relative to ``root``, file sha256) of every file under ``root/<subdir>``, sorted.
    Bytecode caches and egg-info folders do not count; a missing subfolder contributes nothing."""
    h = hashlib.sha256()
    for sub in subdirs:
        base = root / sub
        for p in sorted(base.rglob("*")) if base.is_dir() else []:
            if not p.is_file() or "__pycache__" in p.parts or p.suffix == ".pyc" or any(x.endswith(".egg-info") for x in p.parts):
                continue
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + sha256_file(p).encode() + b"\n")
    return h.hexdigest()


def code_identity(root: Path, run: Callable[..., str | None] = _run) -> dict[str, Any]:
    """``{samebits_commit_or_tree_sha256, dirty_diff_sha256, kind}`` (kind ``git`` or ``tree``).

    A git repository counts only if ``root`` itself is its top level (a stray repository in a
    parent folder says nothing about this code). With a commit, ``dirty_diff_sha256`` hashes the
    tracked diff plus the contents of untracked files, and is null when the tree is clean.
    """
    top = (run(["git", "-C", str(root), "rev-parse", "--show-toplevel"]) or "").strip()
    commit = (run(["git", "-C", str(root), "rev-parse", "HEAD"]) or "").strip() if top else ""
    if top and Path(top).resolve() == root.resolve() and commit:
        diff = run(["git", "-C", str(root), "diff", "HEAD"]) or ""
        untracked = (run(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"]) or "").split("\n")
        h = hashlib.sha256(diff.encode())
        n_untracked = 0
        for rel in sorted(u for u in untracked if u):
            p = root / rel
            if p.is_file():
                h.update(rel.encode() + b"\0" + sha256_file(p).encode() + b"\n")
                n_untracked += 1
        dirty = h.hexdigest() if (diff or n_untracked) else None
        return {"samebits_commit_or_tree_sha256": commit, "dirty_diff_sha256": dirty, "kind": "git"}
    # No usable commit (no repository, a repository with no commits yet, or a stray one above us): hash the tree.
    return {"samebits_commit_or_tree_sha256": tree_sha256(root), "dirty_diff_sha256": None, "kind": "tree",
            "tree_paths": list(CODE_TREES)}


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def env_facts(layout: Layout, artifact: dict[str, Any] | None = None, run: Callable[..., str | None] = _run) -> dict[str, Any]:
    lock = next((p for p in (layout.root / "uv.lock", layout.root / "requirements" / "main.lock.txt") if p.exists()), None)
    tools = (artifact or {}).get("tools") or {}
    llama = tools.get("llama_cpp_commit")
    llama_dir = layout.root / "third_party" / "llama.cpp"
    if not llama and llama_dir.exists():
        llama = (run(["git", "-C", str(llama_dir), "rev-parse", "--short", "HEAD"]) or "").strip() or None
    return {
        "uv_lock_sha256": sha256_file(lock) if lock else None,
        "lockfile": lock.relative_to(layout.root).as_posix() if lock else None,
        "python": ".".join(map(str, sys.version_info[:3])),
        "llama_cpp_commit": llama,
        "mlx": tools.get("mlx") or _version("mlx"),
        "mlx_lm": tools.get("mlx_lm") or _version("mlx-lm"),
    }


# ------------------------------------------------------------------ artifact manifests
def load_artifact_manifest(layout: Layout, config_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """(manifest, sha256 of the manifest file) or (None, None) if the file does not exist."""
    path = layout.artifact_manifest_path(config_id)
    if not path.exists():
        return None, None
    return json.loads(path.read_text(encoding="utf-8")), sha256_file(path)


def models_dir() -> Path:
    return Path(os.environ.get("MODELS_DIR", Path.home() / "llm-models" / "samebits"))


def resolve_model_file(layout: Layout, rel: str) -> Path:
    """Manifest ``files[].path``: absolute, or relative to the repo or to $MODELS_DIR."""
    p = Path(rel).expanduser()
    if p.is_absolute():
        return p
    for base in (layout.root, models_dir()):
        if (base / p).exists():
            return base / p
    return models_dir() / p


def check_artifact_manifest(layout: Layout, config_id: str, deep: bool = False) -> list[str]:
    """Problems with a config's artifact manifest. ``deep`` also re-hashes every model file."""
    path = layout.artifact_manifest_path(config_id)
    if not path.exists():
        return [f"{config_id}: artifact manifest {path.relative_to(layout.root)} is missing"]
    try:
        m = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"{config_id}: artifact manifest is not valid JSON ({e.msg})"]
    errs: list[str] = []
    if m.get("schema") != ARTIFACT_SCHEMA:
        errs.append(f"{config_id}: artifact manifest schema is {m.get('schema')!r}")
    if m.get("config_id") != config_id:
        errs.append(f"{config_id}: manifest says config_id={m.get('config_id')!r}")
    files = m.get("files")
    if not isinstance(files, list) or not files:
        return errs + [f"{config_id}: artifact manifest lists no files"]
    for f in files:
        if not all(k in f for k in ("path", "bytes", "sha256")):
            errs.append(f"{config_id}: file entry lacks path/bytes/sha256: {f}")
            continue
        if deep:
            p = resolve_model_file(layout, f["path"])
            if not p.exists():
                errs.append(f"{config_id}: model file missing: {f['path']}")
            elif p.stat().st_size != f["bytes"]:
                errs.append(f"{config_id}: {f['path']} is {p.stat().st_size} bytes, manifest says {f['bytes']}")
            elif sha256_file(p) != f["sha256"]:
                errs.append(f"{config_id}: {f['path']} sha256 differs from the manifest")
    return errs


# ------------------------------------------------------------------ run manifest
REQUIRED_RUN_FIELDS = (
    "schema", "run_id", "config_id", "bench", "seed", "artifact_manifest_sha256", "item_list", "sampling", "code",
    "env", "machine", "simulator", "canary_start", "canary_end", "started_utc", "ended_utc", "trace_last_hash",
    "retries",
)


def new_run_manifest(*, run_id: str, config_id: str, bench: str, seed: int, artifact_sha256: str | None,
                     item_list: dict[str, Any], sampling: dict[str, Any], code: dict[str, Any], env: dict[str, Any],
                     machine: dict[str, Any], retries: list[dict[str, Any]] | None = None,
                     started_utc: str | None = None) -> dict[str, Any]:
    """A manifest for a run that has just started (``status: running``)."""
    return {
        "schema": RUN_SCHEMA,
        "status": "running",
        "run_id": run_id,
        "config_id": config_id,
        "bench": bench,
        "seed": seed,
        "artifact_manifest_sha256": artifact_sha256,
        "item_list": item_list,
        "sampling": sampling,
        "code": code,
        "env": env,
        "machine": machine,
        "simulator": None,
        "canary_start": None,
        "canary_end": None,
        "started_utc": started_utc or utc_now(),
        "ended_utc": None,
        "trace_last_hash": None,
        "retries": list(retries or []),
    }


def validate_run_manifest(m: dict[str, Any]) -> list[str]:
    """Contract problems in a *closed* run.json (missing fields, wrong types)."""
    errs = [f"run.json lacks '{k}'" for k in REQUIRED_RUN_FIELDS if k not in m]
    if errs:
        return errs
    if m["schema"] != RUN_SCHEMA:
        errs.append(f"run.json schema is {m['schema']!r}")
    for k, keys in (("item_list", ("path", "sha256", "n")),
                    ("code", ("samebits_commit_or_tree_sha256", "dirty_diff_sha256")),
                    ("env", ("uv_lock_sha256", "python", "llama_cpp_commit", "mlx", "mlx_lm")),
                    ("machine", ("chip", "ram_gb", "macos", "on_ac_power", "low_power_mode"))):
        if not isinstance(m[k], dict) or not all(x in m[k] for x in keys):
            errs.append(f"run.json '{k}' must contain {list(keys)}")
    for k in ("canary_start", "canary_end"):
        if not isinstance(m[k], dict) or not {"passed", "hash"} <= set(m[k]):
            errs.append(f"run.json '{k}' must contain passed and hash")
    if not isinstance(m["retries"], list):
        errs.append("run.json 'retries' must be a list")
    if m.get("status") != "closed":
        errs.append(f"run.json status is {m.get('status')!r}, expected 'closed'")
    for k in ("started_utc", "ended_utc", "trace_last_hash"):
        if not m.get(k):
            errs.append(f"run.json '{k}' is empty")
    try:
        split_config_id(m["config_id"])
    except ValueError as e:
        errs.append(str(e))
    return errs


def write_json(path: str | Path, obj: Any) -> str:
    """Atomic, deterministic (sorted keys, 2-space indent, trailing newline). Returns the file sha256."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    text = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return sha256_hex(text)


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
