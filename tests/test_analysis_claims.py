"""claims.json: its shape, byte-identical rebuilds, independence of the claim streams, and the entry point."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from samebits.ledger import sha256_file

from samebits.analysis.__main__ import main
from samebits.analysis.claims import build, build_records, dumps
from samebits.analysis.context import Analysis
from samebits.analysis.load import Items
from samebits.analysis.records import KEYS, jsonable
from samebits.analysis.synth import (REPO, generate_positions, synth_results, to_table, write, write_ledger,
                                     write_positions, write_results)

FAST = ["--n-boot", "100", "--n-perm", "100"]


def _write(rows, root: Path) -> Path:
    path = root / "data" / "items.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_table(rows), path)
    write_ledger(root / "api_ledger.jsonl")                       # never the study's live ledger: it grows
    write_results(root, synth_results(rows))
    return root


def _cli(root: Path, hash_seed: str) -> bytes:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONDONTWRITEBYTECODE": "1",
           "PYTHONPATH": str(REPO / "src")}             # as the command runs: nothing else on the path
    subprocess.run([sys.executable, "-m", "samebits.analysis", "--root", str(root),
                    "--ledger", str(root / "api_ledger.jsonl"), *FAST], check=True, env=env, capture_output=True,
                   timeout=120)
    return (root / "data" / "claims.json").read_bytes()


def test_records_and_numbers_have_the_agreed_form(planted_claims):
    _, claims = planted_claims
    assert all(tuple(r) == KEYS for r in claims.values())
    assert jsonable({"a": -0.0, "b": 1 / 3, "c": float("nan"), "d": np.float64(2.0), "e": np.int64(3)}) == {
        "a": 0.0, "b": 0.333333, "c": None, "d": 2.0, "e": 3}
    assert str(jsonable(-1e-9)) == "0.0"


def test_a_rebuild_is_byte_identical_in_a_fresh_process(planted, tmp_path):
    root = _write(planted[0], tmp_path)
    write_positions(root, generate_positions(seed=0))
    first = _cli(root, "1")
    second = _cli(root, "2")                                      # another string-hash seed: no set order leaks in
    assert first == second
    doc = json.loads(first)
    paths = [i["path"] for i in doc["inputs"]]
    assert paths == sorted(paths)
    assert {"data/claims_api_ledger.jsonl", "data/items.parquet", "data/mechanism/positions.parquet"} <= set(paths)
    read = {r["run_id"] for r in planted[0] if r["bench"] in ("tau2", "statecarry") and r["seed"] == 0}
    assert {p for p in paths if p.startswith("runs/")} == {f"runs/{run}/results.jsonl" for run in read}
    assert sum(p.startswith("artifacts/") for p in paths) == len({r["config_id"] for r in planted[0]})
    for entry in doc["inputs"]:
        base = REPO if entry["path"].startswith("artifacts/") else root
        assert entry["sha256"] == sha256_file(base / entry["path"]), entry["path"]
    assert [r["id"] for r in doc["claims"]] == sorted(r["id"] for r in doc["claims"])
    assert first.endswith(b"\n") and b"NaN" not in first and str(tmp_path).encode() not in first
    assert first.decode() == dumps(doc)                           # sorted keys, stable float text


def test_row_order_does_not_matter(planted, tmp_path):
    rows = list(planted[0])
    np.random.default_rng(0).shuffle(rows)
    a, b = (json.loads(build(root, ledger_blob=(root / "api_ledger.jsonl").read_bytes(), n_boot=60, n_perm=60))
            for root in (_write(planted[0], tmp_path / "a"), _write(rows, tmp_path / "b")))
    assert a["claims"] == b["claims"]


def test_adding_claims_never_moves_another_claim(planted, planted_items):
    later = {"Q8_0", "Q6_K", "Q5_K_M", "Q3_K_M-imat", "8bit", "6bit", "5bit", "3bit-gs64", "mxfp4", "4bit-gs64-fp32head",
             "IQ4_XS-imat", "mixed_4_6"}
    fewer = [r for r in planted[0] if r["model"] == "qwen35-9b" or r["quant"] not in later]
    small = build_records(Analysis(Items.from_table(to_table(fewer)), n_boot=60, n_perm=60))
    full = {r["id"]: r for r in build_records(Analysis(planted_items, n_boot=60, n_perm=60))}
    assert len(full) > len(small) + 300
    computed = [r for r in small if r["n_items"] != 0]            # a contrast without its configs has no number yet
    assert len(computed) > 1000
    for r in computed:
        assert full[r["id"]] == r, r["id"]


def test_the_entry_point_writes_claims_and_prints_no_result(planted, tmp_path, capsys):
    root = _write(planted[0], tmp_path)
    assert main(["--root", str(root), "--ledger", str(root / "api_ledger.jsonl"), *FAST]) == 0
    out = capsys.readouterr().out
    assert "claims" in out and "supported" not in out and "estimate" not in out
    assert (root / "data" / "claims.json").is_file()
    assert main(["--root", str(tmp_path / "nowhere")]) == 1


def test_partial_data_like_a_pilot_does_not_crash(planted):
    """Seed 0 only, no 9B, three items per stratum: nothing can be tested, and nothing falls over."""
    seen: dict[tuple, int] = {}
    rows = []
    for r in planted[0]:
        key = (r["config_id"], r["bench"], r["category"])
        if r["seed"] == 0 and r["model"] != "qwen35-9b" and seen.get(key, 0) < 3:
            seen[key] = seen.get(key, 0) + 1
            rows.append(r)
    claims = {r["id"]: r for r in build_records(Analysis(Items.from_table(to_table(rows)), n_boot=50, n_perm=50))}
    assert claims["H1"]["verdict"] == "not computable"                  # there is data, but no noise floor
    assert claims["H1/9B"]["verdict"] == claims["H1/9B/bfcl"]["verdict"] == claims["H5"]["verdict"] == "not run"
    assert claims["H1/4B/statecarry"]["verdict"] in ("not computable", "not run: every category excluded")
    assert claims["glmm/bfcl/sigma_item"]["estimate"] is None


def test_an_empty_table_does_not_crash():
    claims = build_records(Analysis(Items([]), n_boot=10, n_perm=10))
    assert claims and all(r["estimate"] in (None, 0) for r in claims)


@pytest.mark.parametrize("target", [".", "pilot", "pilot-recheck", "pilot-recheck2", "dev-statecarry2"])
def test_synthetic_data_never_lands_in_the_study(target):
    with pytest.raises(ValueError, match="refusing"):
        write(REPO / target)
