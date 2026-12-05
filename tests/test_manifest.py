"""Run manifest: machine facts, code identity, contract validation, artifact-manifest checks."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from samebits import manifest as mf
from samebits.ledger import Layout, sha256_file

AC = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; 0:00 remaining present: true\n"
BATT = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t62%; discharging; 8:54 remaining present: true\n"


def test_power_source_is_parsed_from_pmset():
    assert mf.parse_ac_power(AC) is True
    assert mf.parse_ac_power(BATT) is False
    assert mf.parse_ac_power("something else") is None and mf.parse_ac_power(None) is None


def test_low_power_mode_is_parsed_from_pmset():
    assert mf.parse_low_power("Battery Power:\n lowpowermode         1\n sleep 1\n") is True
    assert mf.parse_low_power(" lowpowermode  0\n") is False
    assert mf.parse_low_power("System-wide power settings:\n powermode            0\n") is False
    assert mf.parse_low_power(" powermode 1\n") is True
    assert mf.parse_low_power(" powermode 2\n") is False        # high power mode is not low power
    assert mf.parse_low_power("nothing here") is None and mf.parse_low_power(None) is None


def test_machine_facts_use_sysctl_sw_vers_and_pmset():
    answers = {("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M5 Pro\n", ("sysctl", "-n", "hw.memsize"): "25769803776\n",
               ("sw_vers", "-productVersion"): "27.0.1\n", ("sw_vers", "-buildVersion"): "26A434\n",
               ("pmset", "-g", "batt"): AC, ("pmset", "-g"): " powermode 0\n"}
    facts = mf.machine_facts(lambda args, **_: answers.get(tuple(args)))
    assert facts == {"chip": "Apple M5 Pro", "ram_gb": 24, "macos": "27.0.1", "macos_build": "26A434",
                     "on_ac_power": True, "low_power_mode": False}


def test_machine_facts_say_none_when_a_command_is_missing():
    facts = mf.machine_facts(lambda args, **_: None)
    assert facts["chip"] is None and facts["ram_gb"] is None and facts["on_ac_power"] is None


def test_machine_facts_on_this_machine_have_the_contract_keys():
    facts = mf.machine_facts()
    assert {"chip", "ram_gb", "macos", "on_ac_power", "low_power_mode"} <= set(facts)


# ------------------------------------------------------------------ code identity
def test_without_git_the_code_identity_is_the_src_tree_hash(tmp_path):
    (tmp_path / "src" / "pkg").mkdir(parents=True)
    f = tmp_path / "src" / "pkg" / "a.py"
    f.write_text("x = 1\n")
    one = mf.code_identity(tmp_path)
    assert one["kind"] == "tree" and one["dirty_diff_sha256"] is None and len(one["samebits_commit_or_tree_sha256"]) == 64
    assert mf.code_identity(tmp_path) == one                                   # stable
    (tmp_path / "src" / "pkg" / "__pycache__").mkdir()
    (tmp_path / "src" / "pkg" / "__pycache__" / "a.pyc").write_bytes(b"junk")
    assert mf.code_identity(tmp_path) == one                                   # bytecode does not count
    f.write_text("x = 2\n")
    assert mf.code_identity(tmp_path)["samebits_commit_or_tree_sha256"] != one["samebits_commit_or_tree_sha256"]
    (tmp_path / "src" / "pkg" / "b.py").write_text("")
    (tmp_path / "src" / "pkg" / "b.py").unlink()
    assert mf.code_identity(tmp_path)["samebits_commit_or_tree_sha256"] != one["samebits_commit_or_tree_sha256"]


def git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false", *args],
                   cwd=cwd, check=True, capture_output=True)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_in_a_git_repository_the_identity_is_the_commit_plus_a_dirty_diff_hash(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "init")
    clean = mf.code_identity(tmp_path)
    assert clean["kind"] == "git" and len(clean["samebits_commit_or_tree_sha256"]) == 40 and clean["dirty_diff_sha256"] is None
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    dirty = mf.code_identity(tmp_path)
    assert dirty["samebits_commit_or_tree_sha256"] == clean["samebits_commit_or_tree_sha256"] and dirty["dirty_diff_sha256"]
    (tmp_path / "src" / "new.py").write_text("y = 1\n")                        # untracked files count too
    assert mf.code_identity(tmp_path)["dirty_diff_sha256"] != dirty["dirty_diff_sha256"]


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_a_repository_with_no_commit_falls_back_to_the_tree_hash_of_src_and_configs(tmp_path):
    """The study repository has no commit until the freeze: the identity must still exist, must not crash, and must
    change when study configuration (configs/) changes, not only code."""
    git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "study.yaml").write_text("seeds: [0]\n")
    git(tmp_path, "add", ".")                                     # staged, but there is no HEAD
    one = mf.code_identity(tmp_path)
    assert one["kind"] == "tree" and len(one["samebits_commit_or_tree_sha256"]) == 64 and one["dirty_diff_sha256"] is None
    assert one["tree_paths"] == ["src", "configs"]
    assert mf.code_identity(tmp_path) == one
    (tmp_path / "configs" / "study.yaml").write_text("seeds: [0, 1]\n")
    assert mf.code_identity(tmp_path)["samebits_commit_or_tree_sha256"] != one["samebits_commit_or_tree_sha256"]
    git(tmp_path, "commit", "-q", "-m", "init")                   # after the first commit it is a git identity again
    assert mf.code_identity(tmp_path)["kind"] == "git"


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_a_repository_in_a_parent_folder_does_not_count(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "x").write_text("1")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "init")
    project = tmp_path / "project"
    (project / "src").mkdir(parents=True)
    (project / "src" / "a.py").write_text("x = 1\n")
    assert mf.code_identity(project)["kind"] == "tree"


# ------------------------------------------------------------------ run manifest
def sample_manifest() -> dict:
    return mf.new_run_manifest(
        run_id="20261202T101500-qwen35-4b_gguf_Q4_K_M-s0-bfcl", config_id="qwen35-4b/gguf/Q4_K_M", bench="bfcl", seed=0,
        artifact_sha256="a" * 64, item_list={"path": "data/items/bfcl.json", "sha256": "b" * 64, "n": 10},
        sampling={"temperature": 0.7}, code={"samebits_commit_or_tree_sha256": "c" * 40, "dirty_diff_sha256": None},
        env={"uv_lock_sha256": None, "python": "3.12.0", "llama_cpp_commit": "1715275", "mlx": "0.32.5", "mlx_lm": "0.32.2"},
        machine={"chip": "Apple M5 Pro", "ram_gb": 24, "macos": "27.0.1", "on_ac_power": True, "low_power_mode": False})


def close(m: dict) -> dict:
    m.update(status="closed", ended_utc="2026-12-02T11:00:00Z", trace_last_hash="d" * 64,
             canary_start={"passed": True, "hash": "e" * 64}, canary_end={"passed": True, "hash": "e" * 64})
    return m


def test_run_ids_follow_the_contract():
    import datetime as dt

    now = dt.datetime(2026, 12, 2, 10, 15, 0, tzinfo=dt.timezone.utc)
    assert mf.make_run_id("qwen35-9b/mlx/4bit-gs64", "tau2", 2, now) == "20261202T101500-qwen35-9b_mlx_4bit-gs64-s2-tau2"


def test_a_new_manifest_is_running_and_a_closed_one_is_valid():
    m = sample_manifest()
    assert m["status"] == "running" and m["ended_utc"] is None and m["retries"] == [] and m["simulator"] is None
    assert any("closed" in p for p in mf.validate_run_manifest(m))
    assert mf.validate_run_manifest(close(m)) == []


def test_every_contract_field_is_required():
    for field in mf.REQUIRED_RUN_FIELDS:
        m = close(sample_manifest())
        del m[field]
        assert any(field in p for p in mf.validate_run_manifest(m)), field


def test_nested_contract_fields_are_checked():
    m = close(sample_manifest())
    del m["machine"]["on_ac_power"]
    m["canary_end"] = {"passed": True}
    m["config_id"] = "not-a-config"
    problems = " | ".join(mf.validate_run_manifest(m))
    assert "machine" in problems and "canary_end" in problems and "config_id" in problems


def test_write_json_is_deterministic_and_returns_the_file_hash(tmp_path):
    p = tmp_path / "run.json"
    sha = mf.write_json(p, {"b": 1, "a": {"z": 1, "y": [1, 2]}})
    assert sha == sha256_file(p) and p.read_text().endswith("\n")
    assert mf.write_json(tmp_path / "again.json", {"a": {"y": [1, 2], "z": 1}, "b": 1}) == sha
    assert not list(tmp_path.glob("*.tmp"))
    assert mf.read_json(p) == {"a": {"y": [1, 2], "z": 1}, "b": 1}


# ------------------------------------------------------------------ artifact manifests
def make_artifact(tmp_path: Path, config_id: str = "qwen35-4b/gguf/Q4_K_M") -> tuple[Layout, Path]:
    lay = Layout.at(tmp_path)
    model = tmp_path / "models" / "w.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"weights" * 50)
    p = lay.artifact_manifest_path(config_id)
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({"schema": "artifact/1", "config_id": config_id, "tier": "core", "bpw_all": 4.9,
                             "tools": {"llama_cpp_commit": "1715275", "mlx": "0.32.5", "mlx_lm": "0.32.2"},
                             "files": [{"path": "models/w.gguf", "bytes": model.stat().st_size,
                                        "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}]}))
    return lay, model


def test_artifact_manifest_checks(tmp_path):
    lay, model = make_artifact(tmp_path)
    cid = "qwen35-4b/gguf/Q4_K_M"
    assert mf.check_artifact_manifest(lay, cid) == [] and mf.check_artifact_manifest(lay, cid, deep=True) == []
    model.write_bytes(b"weights" * 50 + b"!")
    assert mf.check_artifact_manifest(lay, cid) == []                       # shallow does not read model files
    assert "bytes" in mf.check_artifact_manifest(lay, cid, deep=True)[0]
    model.write_bytes(b"WEIGHTS" * 50)                                      # same size, different content
    assert "sha256 differs" in mf.check_artifact_manifest(lay, cid, deep=True)[0]
    model.unlink()
    assert "missing" in mf.check_artifact_manifest(lay, cid, deep=True)[0]
    assert "missing" in mf.check_artifact_manifest(lay, "qwen35-9b/mlx/8bit")[0]


def test_artifact_manifest_structure_is_checked(tmp_path):
    lay, _ = make_artifact(tmp_path)
    p = lay.artifact_manifest_path("qwen35-4b/gguf/Q4_K_M")
    m = json.loads(p.read_text())
    p.write_text(json.dumps({**m, "schema": "artifact/9", "config_id": "other/x/y", "files": [{"path": "a"}]}))
    problems = " | ".join(mf.check_artifact_manifest(lay, "qwen35-4b/gguf/Q4_K_M"))
    assert "schema" in problems and "config_id" in problems and "lacks path/bytes/sha256" in problems
    p.write_text("{not json")
    assert "not valid JSON" in mf.check_artifact_manifest(lay, "qwen35-4b/gguf/Q4_K_M")[0]
    p.write_text(json.dumps({**m, "files": []}))
    assert "lists no files" in mf.check_artifact_manifest(lay, "qwen35-4b/gguf/Q4_K_M")[-1]


def test_load_artifact_manifest_returns_the_file_hash(tmp_path):
    lay, _ = make_artifact(tmp_path)
    m, sha = mf.load_artifact_manifest(lay, "qwen35-4b/gguf/Q4_K_M")
    assert m["tier"] == "core" and sha == sha256_file(lay.artifact_manifest_path("qwen35-4b/gguf/Q4_K_M"))
    assert mf.load_artifact_manifest(lay, "qwen35-2b/mlx/bf16") == (None, None)


def test_env_facts_take_tool_versions_from_the_artifact_manifest(tmp_path):
    lay, _ = make_artifact(tmp_path)
    (tmp_path / "requirements").mkdir()
    (tmp_path / "requirements" / "main.lock.txt").write_text("numpy==2.0\n")
    m, _ = mf.load_artifact_manifest(lay, "qwen35-4b/gguf/Q4_K_M")
    env = mf.env_facts(lay, m)
    assert env["llama_cpp_commit"] == "1715275" and env["mlx"] == "0.32.5" and env["mlx_lm"] == "0.32.2"
    assert env["uv_lock_sha256"] == sha256_file(tmp_path / "requirements" / "main.lock.txt")
    assert env["lockfile"] == "requirements/main.lock.txt" and env["python"].count(".") == 2
