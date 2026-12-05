"""configs/benchmarks.yaml stays consistent with the files it points at."""
from __future__ import annotations

import hashlib
import subprocess

import pytest
import yaml

from samebits.gemini import repo_root

ROOT = repo_root()
CFG = yaml.safe_load((ROOT / "configs" / "benchmarks.yaml").read_text())


def test_statecarry_dataset_matches_config():
    ds = ROOT / CFG["statecarry"]["dataset"]
    if not ds.exists():
        pytest.skip("dataset not generated")
    want = (ROOT / CFG["statecarry"]["sha256_file"]).read_text().split()[0]
    assert hashlib.sha256(ds.read_bytes()).hexdigest() == want


def test_tau2_subset_file_matches_recorded_sha256():
    sub = CFG["tau2"]["subset"]
    blob = (ROOT / sub["path"]).read_bytes()
    assert hashlib.sha256(blob).hexdigest() == sub["sha256"]
    import json
    assert len(json.loads(blob)["items"]) == sub["n"]


@pytest.mark.parametrize("name,path", [("bfcl", "third_party/gorilla"), ("tau2", "third_party/tau2-bench")])
def test_third_party_repos_are_at_the_pinned_commit(name, path):
    repo = ROOT / path
    if not (repo / ".git").exists():
        pytest.skip(f"{path} not cloned")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == CFG[name]["commit"]


def test_bfcl_categories_cover_the_preregistered_ones():
    cats = set(CFG["bfcl"]["categories"])
    assert {"multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context",
            "irrelevance", "live_irrelevance", "live_relevance"} <= cats


def test_no_benchmark_other_than_tau2_uses_gemini():
    assert CFG["bfcl"]["uses_gemini"] is False and CFG["statecarry"]["uses_gemini"] is False
