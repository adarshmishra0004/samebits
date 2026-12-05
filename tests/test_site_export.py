"""The dashboard exporter (site/scripts/export.py): folders starting with ``_`` are not runs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def load_export():
    spec = importlib.util.spec_from_file_location("site_export", REPO / "site" / "scripts" / "export.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_underscore_folders_are_not_runs(tmp_path):
    export = load_export()
    root = tmp_path / "repo"
    (root / "runs" / "_p1-bench-evidence" / "20261202T000000-x_y_z-s0-bfcl").mkdir(parents=True)
    (root / "runs" / "_scratch").mkdir()
    (root / "runs" / "_scratch" / "run.json").write_text("{not json")          # would crash a reader that tried it
    real = root / "runs" / "20261202T101500-qwen35-4b_gguf_Q4_K_M-s0-bfcl"
    real.mkdir()
    (real / "run.json").write_text(json.dumps({"schema": "run/1", "run_id": real.name, "config_id": "qwen35-4b/gguf/Q4_K_M",
                                               "bench": "bfcl", "seed": 0, "status": "running", "item_list": {"n": 1}}))
    out = tmp_path / "out"
    export.export_once(root, out, True)
    runs = json.loads((out / "runs.json").read_text())
    ids = [r["run"]["run_id"] if "run" in r else r.get("run_id") for r in (runs["runs"] if isinstance(runs, dict) else runs)]
    assert ids == [real.name]
    assert not (out / "episodes" / "_scratch").exists()


def repo_without_dwq(tmp_path: Path, dwq_status: str | None = None) -> Path:
    """The real spec, items and manifests in a throwaway root, so the test does not depend on which model files are built
    today. The two DWQ manifests are absent, or have the given status."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in ("configs", "src"):
        (tmp_path / name).symlink_to(REPO / name)
    for p in (REPO / "artifacts").glob("*/*.manifest.json"):
        if "dwq-4bit-gs32" in p.name:
            continue
        (tmp_path / "artifacts" / p.parent.name).mkdir(parents=True, exist_ok=True)
        (tmp_path / "artifacts" / p.parent.name / p.name).write_bytes(p.read_bytes())
    for model in ("qwen35-2b", "qwen35-4b"):
        if dwq_status:
            d = tmp_path / "artifacts" / model
            d.mkdir(parents=True, exist_ok=True)
            (d / "mlx-dwq-4bit-gs32.manifest.json").write_text(json.dumps(
                {"schema": "artifact/1", "config_id": f"{model}/mlx/dwq-4bit-gs32", "status": dwq_status, "files": []}))
    return tmp_path


def test_the_plan_comes_from_the_study_spec_not_from_a_guess(tmp_path):
    """The dashboard's planned cells are the runner's own plan: per cell, with per-model item counts and unbuilt configs."""
    export = load_export()
    plan = export.build_plan(repo_without_dwq(tmp_path))
    assert plan and plan["source"] == "configs/study.yaml" and [t["name"] for t in plan["tiers"]] == ["T1", "NF", "T2", "T3", "T4"]
    cells = plan["cells"]
    assert len(cells) == 88 and {c["seed"] for c in cells} == {0, 1}
    assert not [c for c in cells if c["bench"] == "tau2" and "9b" in c["config_id"]]                 # no tau2 for the 9B
    sc9 = {c["n_items"] for c in cells if c["bench"] == "statecarry" and "9b" in c["config_id"]}
    assert sc9 == {120}                                                                                # 4k-32k only
    assert {c["n_items"] for c in cells if c["tier"] == "NF"} == {112, 30, 75}                       # the halves
    unbuilt = {c["config_id"] for c in cells if not c["built"]}
    assert unbuilt == {"qwen35-2b/mlx/dwq-4bit-gs32", "qwen35-4b/mlx/dwq-4bit-gs32"}
    cfgs = export.build_configs([], [], plan)                                                         # unbuilt configs still get a row
    assert {c["config_id"] for c in cfgs} >= unbuilt and {c["status"] for c in cfgs if c["config_id"] in unbuilt} == {"not_built"}


def test_a_built_dwq_file_is_planned_as_built_and_a_superseded_one_is_not(tmp_path):
    export = load_export()
    built = export.build_plan(repo_without_dwq(tmp_path / "built", "built"))
    assert all(c["built"] for c in built["cells"])
    rebuilding = export.build_plan(repo_without_dwq(tmp_path / "rebuilding", "superseded"))
    assert {c["config_id"] for c in rebuilding["cells"] if not c["built"]} == {"qwen35-2b/mlx/dwq-4bit-gs32", "qwen35-4b/mlx/dwq-4bit-gs32"}
    assert {c["reason"] for c in rebuilding["cells"] if not c["built"]} == {"artifact status 'superseded'"}


def test_the_real_repository_plans_the_same_88_cells():
    plan = load_export().build_plan(REPO)
    assert len(plan["cells"]) == 88 and {c["config_id"] for c in plan["cells"] if not c["built"]} <= {
        "qwen35-2b/mlx/dwq-4bit-gs32", "qwen35-4b/mlx/dwq-4bit-gs32"}


def test_without_a_study_spec_there_is_no_plan(tmp_path):
    assert load_export().build_plan(tmp_path) is None
