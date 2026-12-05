"""samebits.bench.agreement: our scoring against the official scorers, derived again from the saved outputs.

One mock run of the three real adapters (as in the end-to-end gate: mock backend, mock simulator, no GPU, no Gemini), written to
an output root `pilot`; then the agreement check on it, and the same check on deliberately damaged copies."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from samebits import cli
from samebits.bench import agreement
from samebits.ledger import Layout

from .test_e2e_real_adapters import C_4B, REPO, PY, PY_BENCH, TOKENIZER, build_repo, write_spec

pytestmark = pytest.mark.skipif(
    not (PY_BENCH.exists() and (TOKENIZER / "tokenizer.json").exists() and (REPO / "third_party" / "tau2-bench").exists()),
    reason="needs .venv-bench, third_party/tau2-bench and the Qwen3.5-4B tokenizer")


def run_cli(root: Path, *argv: str) -> int:
    import io
    from contextlib import redirect_stdout

    with redirect_stdout(io.StringIO()):
        return cli.main(["--root", str(root), *argv])


@pytest.fixture(scope="module")
def mock_pilot(tmp_path_factory):
    root = tmp_path_factory.mktemp("agree") / "repo"
    root.mkdir()
    build_repo(root)
    spec_file = write_spec(root)
    spec = yaml.safe_load(spec_file.read_text())
    spec["output_root"] = "pilot"
    spec["tiers"] = [spec["tiers"][0]]
    spec["tiers"][0]["configs"] = [C_4B]
    spec_file.write_text(yaml.safe_dump(spec))
    saved = {k: os.environ.get(k) for k in ("SAMEBITS_ROOT", "SAMEBITS_SIM")}
    os.environ.update(SAMEBITS_ROOT=str(root), SAMEBITS_SIM="mock")
    try:
        assert run_cli(root, "run", str(spec_file), "--mock") == 0
        assert run_cli(root, "score", "--output-root", "pilot") == 0
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})
    return Layout.at(root, "pilot")


def agree(layout: Layout, *extra: str, out: Path | None = None) -> subprocess.CompletedProcess:
    cmd = [str(PY), "-m", "samebits.bench.agreement", "--root", str(layout.root), "--output-root", "pilot", *extra]
    if out is not None:
        cmd += ["--out", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True, check=False, cwd=layout.root, env={**os.environ, "SAMEBITS_ROOT": str(layout.root)})


@pytest.fixture(scope="module")
def checked(mock_pilot):
    p = agree(mock_pilot)
    return p, json.loads((mock_pilot.out_root / "agreement" / "AGREEMENT.json").read_text())


def test_the_mock_run_left_what_the_check_needs(mock_pilot):
    kinds = {d.name.rsplit("-", 1)[-1] for d in mock_pilot.run_dirs()}
    assert kinds == {"bfcl", "tau2", "statecarry"}
    bfcl = next(d for d in mock_pilot.run_dirs() if d.name.endswith("-bfcl"))
    tau = next(d for d in mock_pilot.run_dirs() if d.name.endswith("-tau2"))
    assert any((bfcl / "bfcl" / "result").rglob("*_result.json")) and list((tau / "tau2_sims").glob("*.json")), "the trajectories are saved"
    doc = json.loads(next((tau / "tau2_sims").glob("*.json")).read_text())
    assert doc["schema"] == "tau2-sim/1" and doc["simulation"]["messages"] and doc["episode_id"].startswith("tau2:")


def test_our_scoring_agrees_with_the_official_scorers_on_every_episode(checked):
    p, rep = checked
    assert p.returncode == 0, p.stdout + p.stderr
    assert rep["ok"] and rep["notes"] == [] and rep["disagreements"] == []
    assert set(rep["by_bench"]) == {"bfcl", "tau2", "statecarry"}
    for bench, v in rep["by_bench"].items():
        assert v["episodes"] > 0 and v["agree"] == v["episodes"] and v["disagree"] == v["no_official_verdict"] == v["parquet_differs"] == 0, (bench, v)
    assert all(c["agree"] for c in rep["bfcl_category_accuracy"].values()) and rep["bfcl_category_accuracy"]
    assert "AGREES" in checked[0].stdout


def test_the_check_sees_both_outcomes_so_agreement_means_something(checked, mock_pilot):
    rows = pq.read_table(mock_pilot.items_parquet).to_pylist()
    by = {b: {r["success"] for r in rows if r["bench"] == b} for b in ("bfcl", "statecarry")}
    assert by["bfcl"] == {True, False}                      # the scripted model passes irrelevance and fails the rest
    assert by["statecarry"] == {True}
    assert checked[1]["statecarry_prompt_checks"] == {"prompt_is_the_datasets": True, "reparse_equals_trace": True}


def test_statecarry_is_listed_for_a_check_by_hand_with_the_generators_expected_call(checked):
    hand = checked[1]["statecarry_hand_check"]
    assert 1 <= len(hand) <= 5
    for h in hand:
        d = h["detail"]
        assert d["expected"]["name"] and d["calls"] == [{"name": d["expected"]["name"], "arguments": d["expected"]["arguments"]}]
        assert h["ours"] is True and h["official"] is True
    assert "listed for a check by hand" in checked[0].stdout


def test_the_check_reports_every_kind_of_disagreement(mock_pilot, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(mock_pilot.root, root, symlinks=True)
    layout = Layout.at(root, "pilot")
    reeval = layout.out_root / "agreement" / "reeval.json"
    assert reeval.exists()

    def flip(run_suffix: str) -> str:
        d = next(d for d in layout.run_dirs() if d.name.endswith(run_suffix))
        lines = [json.loads(x) for x in (d / "results.jsonl").read_text().splitlines() if x.strip()]
        lines[0]["success"] = not lines[0]["success"]
        (d / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        return lines[0]["episode_id"]

    flipped = [flip("-bfcl"), flip("-tau2"), flip("-statecarry")]
    p = agree(layout, "--reuse")
    rep = json.loads((layout.out_root / "agreement" / "AGREEMENT.json").read_text())
    assert p.returncode == 1 and not rep["ok"] and "DOES NOT AGREE" in p.stdout
    assert {r["episode_id"] for r in rep["disagreements"]} >= set(flipped)
    assert all(v["disagree"] >= 1 for v in rep["by_bench"].values())
    assert all(v["parquet_differs"] >= 1 for v in rep["by_bench"].values())      # items.parquet still has the original verdicts


def test_a_run_without_its_official_outputs_is_not_a_pass(mock_pilot, tmp_path):
    root = tmp_path / "copy2"
    shutil.copytree(mock_pilot.root, root, symlinks=True)
    layout = Layout.at(root, "pilot")
    bfcl = next(d for d in layout.run_dirs() if d.name.endswith("-bfcl"))
    shutil.rmtree(bfcl / "bfcl")
    sims = next(d for d in layout.run_dirs() if d.name.endswith("-tau2")) / "tau2_sims"
    shutil.rmtree(sims)
    p = agree(layout)
    rep = json.loads((layout.out_root / "agreement" / "AGREEMENT.json").read_text())
    assert p.returncode == 1 and not rep["ok"]
    assert rep["by_bench"]["bfcl"]["no_official_verdict"] > 0 and rep["by_bench"]["tau2"]["no_official_verdict"] > 0
    assert any("BFCL re-evaluation failed" in n for n in rep["notes"])


def test_same_args_is_exact_and_typed():
    same = agreement._same_args
    assert same({"a": "x", "n": 1}, {"a": "x", "n": 1.0}) and not same({"a": "x"}, {"a": "x", "b": 1}) and not same({"a": "x"}, {"a": "X"})
    assert not same({"n": 1}, {"n": True}) and not same({"b": True}, {"b": 1}) and same({"b": True}, {"b": True}) and not same({"n": 1}, {"n": "1"})


# ------------------------------------------------------------------ the pilot report (samebits.pilotreport)
from samebits import pilotreport as pr  # noqa: E402


def stat(config, bench, eps, overhead=100.0, items="x/pilot_bfcl.json"):
    """A synthetic run: ``eps`` = {episode id: (stratum, seconds)}."""
    return {"config_id": config, "bench": bench, "model": config.split("/")[0], "runtime": config.split("/")[1], "items_path": items,
            "episode_s": {k: v[1] for k, v in eps.items()}, "stratum": {k: v[0] for k, v in eps.items()}, "overhead_s": overhead}


def cell(config, bench, tier, counts):
    return {"config_id": config, "bench": bench, "seed": 0, "tier": tier, "counts": counts, "n": sum(counts.values())}


def test_a_cell_is_projected_as_overhead_plus_stratum_counts_times_pilot_rates():
    s = stat("qwen35-4b/gguf/Q4_K_M", "bfcl", {"a": ("simple", 10.0), "b": ("simple", 20.0), "c": ("multi", 100.0)}, overhead=60.0)
    out = pr.project([cell("qwen35-4b/gguf/Q4_K_M", "bfcl", "T1", {"simple": 25, "multi": 15})], [s])
    c = out["cells"][0]
    assert c["hours"] == pytest.approx((60 + 25 * 15 + 15 * 100) / 3600) and c["how"] == "own pilot rates"
    assert out["tiers"]["T1"]["hours"] == pytest.approx(c["hours"]) and out["total_hours"] == pytest.approx(c["hours"])


def test_a_stratum_without_a_pilot_episode_is_projected_at_the_mean_rate_and_listed():
    s = stat("qwen35-4b/gguf/Q4_K_M", "bfcl", {"a": ("simple", 10.0), "b": ("multi", 30.0)}, overhead=0.0)
    c = pr.project([cell("qwen35-4b/gguf/Q4_K_M", "bfcl", "T1", {"simple": 2, "rare": 3})], [s])["cells"][0]
    assert c["missing"] == ["rare"] and c["hours"] == pytest.approx((2 * 10 + 3 * 20) / 3600)


def test_a_smoke_only_config_borrows_the_rates_of_its_peers_scaled_by_its_own_smoke_time():
    peers = [stat(f"qwen35-4b/gguf/{q}", "bfcl", {"i1": ("simple", t), "i2": ("simple", t), "i3": ("multi", 10 * t)}, overhead=50.0)
             for q, t in (("Q4_K_M", 10.0), ("Q8_0", 20.0))]
    slow = stat("qwen35-4b/gguf/Q6_K", "bfcl", {"i1": ("simple", 30.0), "i2": ("simple", 30.0)}, overhead=70.0, items="x/pilot_smoke_bfcl.json")
    mlx = stat("qwen35-4b/mlx/8bit", "bfcl", {"i1": ("simple", 1.0)}, items="x/pilot_smoke_bfcl.json")
    cells = [cell("qwen35-4b/gguf/Q6_K", "bfcl", "T3", {"simple": 10, "multi": 1}), cell("qwen35-4b/mlx/8bit", "bfcl", "T3", {"simple": 10})]
    out = pr.project(cells, [*peers, slow, mlx])
    q6, m8 = out["cells"]
    # peers' mean rates: simple 15 s, multi 150 s, overhead 50 s; unscaled = 50 + 10*15 + 150 = 350 s; ratio = 60 s / mean(20, 40) = 2
    assert q6["unscaled_hours"] == pytest.approx(350 / 3600) and q6["hours"] == pytest.approx(700 / 3600) and "x 2.00" in q6["how"]
    assert m8["hours"] is None and "no pilot data" in m8["how"]                       # no MLX peer of the same model: not guessed
    assert out["tiers"]["T3"]["cells_without_data"] == 1


@pytest.fixture(scope="module")
def report_root(mock_pilot):
    """The mock repository can read the study's item lists (the real ones, linked) to count the main cells."""
    items = mock_pilot.root / "src" / "samebits" / "bench"
    items.mkdir(parents=True, exist_ok=True)
    if not (items / "items").exists():
        os.symlink(REPO / "src" / "samebits" / "bench" / "items", items / "items")
    return mock_pilot


def test_the_pilot_report_is_built_from_a_real_closed_run(report_root):
    mock_pilot = report_root
    rep = pr.build(mock_pilot)
    assert {r["bench"] for r in rep["runs"]} == {"bfcl", "tau2", "statecarry"}
    for r in rep["runs"]:
        assert r["wall_s"] >= 0 and r["episodes"] > 0 and r["episodes_per_hour"] > 0 and r["max_prompt_tokens"] > 0
        assert r["overhead_s"] >= 0 and r["calls"] >= r["episodes"]
    assert rep["gemini"]["usd"] == 0 and rep["gemini"]["episodes"] == 5 and rep["gemini"]["pilot_ledger"] == {}   # the mock simulator costs nothing
    assert {c["bench"] for c in rep["context"]} == {"bfcl", "tau2", "statecarry"}
    assert rep["projection"]["cells"] and all(c["tier"] for c in rep["projection"]["cells"])
    md = pr.render(rep)
    assert "Projection for the main study" in md and "Largest prompt" in md and "Gemini" in md


def test_the_pilot_report_command_writes_its_files(report_root):
    mock_pilot = report_root
    assert pr.main(["--root", str(mock_pilot.root), "--output-root", "pilot"]) == 0
    assert (mock_pilot.out_root / "report_data.json").exists() and "Time and speed" in (mock_pilot.out_root / "REPORT_TABLES.md").read_text()


def write_run(root: Path, events: list[tuple[float, float, str, str]], started: str, ended: str, ac: bool | None = True, *,
              name: str = "20261202T100000-qwen35-4b_gguf_Q4_K_M-s0-bfcl", ctx: int = 65536, prompt_tokens: int = 100) -> Path:
    """A closed run folder with a real sealed trace. ``events``: (end timestamp, wall_ms, bench, episode id)."""
    from samebits.proxy import TraceWriter

    d = root / "runs" / name
    d.mkdir(parents=True)
    w = TraceWriter(d / "trace.jsonl")
    for i, (ts, wall_ms, bench, eid) in enumerate(events):
        w.write({"ts": ts, "bench": bench, "item_id": eid, "episode_id": eid, "turn": i, "request": {"messages": []}, "prompt_tokens": prompt_tokens,
                 "prompt_ms": wall_ms / 2, "decode_ms": wall_ms / 2, "wall_ms": wall_ms, "output_ids": [1, 2, 3], "extra": {"decode_steps": 2}})
    w.close()
    (d / "run.json").write_text(json.dumps({"run_id": d.name, "config_id": "qwen35-4b/gguf/Q4_K_M", "bench": "bfcl", "seed": 0,
                                            "item_list": {"path": "x/pilot_bfcl.json", "n": 2}, "started_utc": started, "ended_utc": ended,
                                            "machine": {"on_ac_power": ac}, "server": {"ctx": ctx}, "status": "closed",
                                            "sampling": {"max_tokens": 2048}}))
    (d / "results.jsonl").write_text("".join(json.dumps({"episode_id": e, "category": "simple", "success": True}) + "\n" for e in ("a", "b")))
    return d


def test_a_suspended_machine_is_not_a_slow_episode(tmp_path):
    t0 = 1_796_000_000.0
    start = "2026-12-02T10:00:00Z"
    base = pr.iso(start)
    calm = write_run(tmp_path / "calm", [(base + 20, 1000, "canary", "c"), (base + 30, 2000, "bfcl", "a"), (base + 40, 2000, "bfcl", "a"),
                                         (base + 50, 2000, "bfcl", "b"), (base + 60, 1000, "canary", "c")], start, "2026-12-02T10:01:10Z")
    s = pr.run_stats(calm)
    assert s["pauses"] == 0 and s["episode_s"] == {"a": pytest.approx(12.0), "b": pytest.approx(2.0)} and s["on_ac_power"] is True
    assert s["overhead_s"] == pytest.approx(70 - 14)
    # the lid is closed for an hour in the middle of episode a (between its two calls), and 20 minutes between episodes
    slept = write_run(tmp_path / "slept", [(base + 20, 1000, "canary", "c"), (base + 30, 2000, "bfcl", "a"), (base + 3640, 2000, "bfcl", "a"),
                                           (base + 3650, 2000, "bfcl", "b"), (base + 4900, 2000, "bfcl", "b"), (base + 4910, 1000, "canary", "c")],
                      start, "2026-12-02T11:21:55Z", ac=False)
    z = pr.run_stats(slept)
    assert z["pauses"] == 2 and z["paused_s"] == pytest.approx(3608 + 1248)          # one inside episode a, one between its calls and b's
    assert z["episode_s"]["a"] == pytest.approx(4.0), "the hour inside episode a is not part of it (two 2 s calls)"
    assert z["episode_s"]["b"] == pytest.approx(4.0)
    assert z["on_ac_power"] is False
    assert z["wall_s"] == pytest.approx(4915 - 4856), "the suspended time is out of the run's wall time too"
    assert "NO" in pr.render({"runs": [{**z, "episodes_per_hour": 1.0, "mem": None}], "projection": {"tiers": {}, "total_hours": 0, "total_days": 0, "cells": []},
                              "gemini": {"episodes": 0, "sim_calls": 0, "real_calls": 0, "cache_hits": 0, "cache_hit_rate": None, "usd": 0.0,
                                         "usd_per_episode": None, "cumulative_usd": 0.0, "caps_usd": {}, "usd_per_episode_by_domain": {},
                                         "main_episodes_by_domain": {}, "projected_main_usd": 0.0, "projected_main_usd_no_cache": 0.0},
                              "context": [], "references": []})


def test_ctx_report_headroom_is_per_run_not_the_longest_prompt_against_the_smallest_window(tmp_path):
    """A 64k prompt ran in a 69,632 window; the 9B's 32k prompts ran in 65,536. Mixing them would say 601 tokens of headroom."""
    from samebits import ctxreport

    base = pr.iso("2026-12-02T10:00:00Z")
    evs = lambda: [(base + 5, 1000, "bfcl", "a")]                                   # noqa: E731
    write_run(tmp_path, evs(), "2026-12-02T10:00:00Z", "2026-12-02T10:00:10Z", name="20261202T100000-qwen35-4b_gguf_Q4_K_M-s0-bfcl",
              ctx=69632, prompt_tokens=62887)
    write_run(tmp_path, evs(), "2026-12-02T10:00:00Z", "2026-12-02T10:00:10Z", name="20261202T100001-qwen35-9b_gguf_Q4_K_M-s0-bfcl",
              ctx=65536, prompt_tokens=30000)
    stats = ctxreport.collect(Layout.at(tmp_path))["bfcl"]
    assert stats.max_prompt == 62887 and stats.min_ctx == 65536
    assert stats.min_headroom == 69632 - (62887 + 2048) == 4697 and stats.min_headroom_at == "qwen35-4b/gguf/Q4_K_M"
    assert "4697" in ctxreport.render({"bfcl": stats})
