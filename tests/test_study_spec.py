"""configs/study.yaml is the runner spec of the whole study (PLAN.md §6, PREREGISTRATION Decisions 7-10).
These tests pin its shape, so a change to the design cannot slip in unnoticed; they run the real spec, no model."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import httpx
import pytest
import yaml

from samebits import manifest as mf
from samebits.backends.base import ContextTooLong, SamplingParams
from samebits.backends.llamacpp import LlamaCppBackend
from samebits.ledger import Layout
from samebits.runner import (InProcessLauncher, RunSpec, ctx_needed, load_items, plan_runs, round_up, run_batch,
                             unbuilt_reason)

REPO = Path(__file__).resolve().parents[1]
LAYOUT = Layout.at(REPO)
SPEC = RunSpec.from_yaml(REPO / "configs" / "study.yaml")
PLAN = plan_runs(SPEC, LAYOUT)
DWQ = {"qwen35-2b/mlx/dwq-4bit-gs32", "qwen35-4b/mlx/dwq-4bit-gs32"}     # the only configs that may be unbuilt (PLAN.md §6, T2)


def repo_with_dwq(tmp_path: Path, dwq: str) -> Layout:
    """A repository the test controls, so it does not depend on which model files happen to be built today: the real
    spec, grid and item lists, and the real artifact manifests of every config except the two DWQ files, which are
    ``dwq`` = "absent" (never built), "superseded" (being rebuilt) or "built"."""
    (tmp_path / "artifacts").mkdir(parents=True)
    for name in ("configs", "src"):
        (tmp_path / name).symlink_to(REPO / name)
    for config_id in {c.config_id for c in PLAN} - DWQ:
        path = LAYOUT.artifact_manifest_path(config_id)
        dest = tmp_path / "artifacts" / path.parent.name
        dest.mkdir(exist_ok=True)
        (dest / path.name).write_bytes(path.read_bytes())
    layout = Layout.at(tmp_path)
    for config_id in sorted(DWQ) if dwq != "absent" else []:
        path = layout.artifact_manifest_path(config_id)
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"schema": "artifact/1", "config_id": config_id, "status": dwq, "files": []}))
    return layout


def cells(tier: str):
    return [c for c in PLAN if c.tier == tier]


def test_tiers_and_cell_counts_follow_plan_section_6():
    assert [t.name for t in SPEC.all_tiers()] == ["T1", "NF", "T2", "T3", "T4"]
    assert {t: len(cells(t)) for t in ("T1", "NF", "T2", "T3", "T4")} == {"T1": 40, "NF": 12, "T2": 16, "T3": 18, "T4": 2}
    assert len(PLAN) == 88


def test_one_run_per_config_and_the_noise_floor_is_seed_1_on_the_four_references():
    assert {c.seed for t in ("T1", "T2", "T3", "T4") for c in cells(t)} == {0}
    nf = cells("NF")
    assert {c.seed for c in nf} == {1}
    assert {c.config_id for c in nf} == {"qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16", "qwen35-2b/gguf/BF16", "qwen35-2b/mlx/bf16"}
    assert {c.bench for c in nf} == {"bfcl", "tau2", "statecarry"}
    assert all(c.items.startswith("src/samebits/bench/items/nf_half_") for c in nf)
    assert all(c.sampling["run_seed"] == 1 for c in nf) and all(c.sampling["run_seed"] == 0 for c in cells("T1"))


def test_the_study_runs_statecarry_version_2():
    spec = yaml.safe_load((REPO / "configs" / "study.yaml").read_text())
    assert spec["adapters"]["statecarry"]["cmd"][-2:] == ["samebits.bench.statecarry2", "run"]
    assert {Path(c.items).name for c in PLAN if c.bench == "statecarry"} == {"statecarry2_150.json", "nf_half_statecarry2.json"}


def test_tau2_runs_only_in_t1_for_the_2b_and_4b_and_in_the_noise_floor():
    tau = [c for c in PLAN if c.bench == "tau2"]
    assert {c.tier for c in tau} == {"T1", "NF"}
    assert not any("qwen35-9b" in c.config_id for c in tau)
    assert Counter(c.tier for c in tau) == {"T1": 10, "NF": 4}
    # about 720 simulated conversations: 10 configs x 60 tasks + 4 references x 30 tasks
    n = sum(load_items(REPO / c.items)[1]["n"] for c in tau)
    assert n == 720


def test_the_9b_gets_no_64k_statecarry_and_every_item_list_is_hash_checked():
    sc9 = [c for c in PLAN if c.bench == "statecarry" and "qwen35-9b" in c.config_id]
    assert len(sc9) == 5
    items9, meta9 = load_items(REPO / sc9[0].items, "qwen35-9b")
    items4, meta4 = load_items(REPO / sc9[0].items, "qwen35-4b")
    assert (meta9["n"], meta4["n"]) == (120, 150) and {i["bucket"] for i in items9} == {"4k", "8k", "16k", "32k"}
    assert meta9["sha256"] == meta4["sha256"]
    bench_cfg = yaml.safe_load((REPO / "configs" / "benchmarks.yaml").read_text())
    for name, rec in (("bfcl", bench_cfg["bfcl"]["subset"]), ("statecarry", bench_cfg["statecarry"]["items"]),
                      *((f"nf_{b}", v) for b, v in bench_cfg["nf_half"].items())):
        blob = (REPO / rec["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == rec["sha256"], f"{name}: benchmarks.yaml is out of date"
        assert len(json.loads(blob)["items"]) == rec["n"]
    tau = bench_cfg["tau2"]["subset"]
    assert hashlib.sha256((REPO / tau["path"]).read_bytes()).hexdigest() == tau["sha256"] and tau["n"] == 60


def test_the_noise_floor_lists_are_a_stratified_half_of_their_parents():
    from samebits.bench import halves

    items = REPO / "src" / "samebits" / "bench" / "items"
    for bench, key, stem, parent_of in (("bfcl", "category", "bfcl", None), ("tau2", "domain", "tau2", None),
                                        ("statecarry", "bucket", "statecarry2", None),
                                        ("statecarry", "bucket", "statecarry", halves.V1_STATECARRY)):      # version 1: kept
        assert halves.make_half(bench, parent=parent_of)[1] == (items / f"nf_half_{stem}.json").read_bytes(), stem
        half = json.loads((items / f"nf_half_{stem}.json").read_text())
        parent = json.loads((REPO / half["parent"]["path"]).read_text())["items"]
        by_parent, by_half = Counter(i[key] for i in parent), Counter(i[key] for i in half["items"])
        assert all(by_half[s] == -(-n // 2) for s, n in by_parent.items()), bench          # ceil(n/2) of every stratum
        assert all(i in parent for i in half["items"]) and half["seed"] == 1


def test_every_config_has_a_manifest_except_the_two_dwq_builds_still_to_come():
    """Whatever has been built today: only the two DWQ configs may be unbuilt, and every manifest is its own config's."""
    configs = {c.config_id for c in PLAN}
    unbuilt = {c for c in configs if unbuilt_reason(LAYOUT, c)}
    assert unbuilt <= DWQ, f"configs other than the DWQ builds are unbuilt: {sorted(unbuilt - DWQ)}"
    for c in configs - DWQ:
        m = mf.read_json(LAYOUT.artifact_manifest_path(c))
        assert m["config_id"] == c and m.get("status", "built") == "built", c
    for c in DWQ:                                   # once a DWQ manifest exists it belongs to its config; built, or being rebuilt
        if LAYOUT.artifact_manifest_path(c).exists():
            m = mf.read_json(LAYOUT.artifact_manifest_path(c))
            assert m["config_id"] == c and m.get("status", "built") in ("built", "superseded"), c


def test_references_are_bf16_for_2b_4b_and_8bit_for_9b():
    refs = {c.config_id for c in cells("T1")}
    for m in ("qwen35-2b", "qwen35-4b"):
        assert {f"{m}/gguf/BF16", f"{m}/mlx/bf16"} <= refs
    assert {"qwen35-9b/gguf/Q8_0", "qwen35-9b/mlx/8bit"} <= refs and not any("9b" in c and "BF16" in c for c in refs)
    for m in ("qwen35-2b", "qwen35-4b", "qwen35-9b"):
        assert {f"{m}/gguf/Q4_K_M", f"{m}/mlx/4bit-gs32", f"{m}/mlx/4bit-gs64"} <= refs


def test_the_ctx_of_each_config_fits_its_longest_prompt_plus_max_tokens():
    """Brief item 4: 69,632 for the 64k StateCarry bucket, 36,864 for 32k; the 9B has no 64k item."""
    cache: dict = {}

    def items_for(path, config_id):
        model = config_id.split("/")[0]
        if (path, model) not in cache:
            cache[(path, model)] = load_items(REPO / path, model)
        return cache[(path, model)]

    max_tokens = SPEC.sampling["max_tokens"]
    assert round_up(64000 * 1.02 + max_tokens) == 69632 and round_up(32000 * 1.02 + max_tokens) == 36864
    assert ctx_needed(SPEC, "qwen35-4b/gguf/Q4_K_M", items_for) == 69632
    assert ctx_needed(SPEC, "qwen35-2b/mlx/bf16", items_for) == 69632
    assert ctx_needed(SPEC, "qwen35-4b/mlx/4bit-gs64-fp32head", items_for) == 69632
    # the 9B: StateCarry alone would need 36,864, but BFCL and tau2 grow while they run and use the spec's 65,536
    assert ctx_needed(SPEC, "qwen35-9b/gguf/Q4_K_M", items_for) == 65536
    only_sc = RunSpec(**{**SPEC.__dict__, "server": {}, "tiers": [
        {"name": "x", "configs": ["qwen35-9b/gguf/Q4_K_M"], "benches": ["statecarry"], "seeds": [0]}]})
    assert ctx_needed(only_sc, "qwen35-9b/gguf/Q4_K_M", items_for) == 36864
    only_sc4 = RunSpec(**{**SPEC.__dict__, "server": {}, "tiers": [
        {"name": "x", "configs": ["qwen35-4b/gguf/Q4_K_M"], "benches": ["statecarry"], "seeds": [0]}]})
    assert ctx_needed(only_sc4, "qwen35-4b/gguf/Q4_K_M", items_for) == 69632


def dry_run(layout: Layout):
    lines: list[str] = []
    launcher = InProcessLauncher(lambda *a: None)
    res = run_batch(SPEC, layout, launcher, log=lines.append, dry_run=True)
    assert launcher.servers == [] and res.ran == []
    return res, "\n".join(lines), lines


def test_the_spec_dry_run_starts_nothing_and_skips_the_unbuilt_dwq(tmp_path):
    res, text, lines = dry_run(repo_with_dwq(tmp_path, "absent"))
    assert len(res.unbuilt) == 4 and {c.config_id for c in res.unbuilt} == DWQ
    assert "84 runs to do" in text and "720 tau2 episodes" in text and "NOT BUILT" in text
    for tier in ("T1", "NF", "T2", "T3", "T4"):
        assert any(line.strip().startswith(tier) for line in lines)


def test_a_dwq_file_that_is_being_rebuilt_is_skipped_and_a_built_one_runs(tmp_path):
    res, text, _ = dry_run(repo_with_dwq(tmp_path / "rebuilding", "superseded"))
    assert {c.config_id for c in res.unbuilt} == DWQ and "84 runs to do" in text and "superseded" in text
    res, text, _ = dry_run(repo_with_dwq(tmp_path / "built", "built"))
    assert res.unbuilt == [] and "88 runs to do" in text and "NOT BUILT" not in text


def test_the_dry_run_on_the_real_repository_starts_nothing():
    res, text, _ = dry_run(LAYOUT)
    assert {c.config_id for c in res.unbuilt} <= DWQ and f"{88 - len(res.unbuilt)} runs to do" in text and "720 tau2 episodes" in text


# ------------------------------------------------------------------ llama.cpp: a window that is too small is refused, never truncated
def llama(n_ctx: int | None) -> LlamaCppBackend:
    b = LlamaCppBackend("http://llama.invalid")
    props = {"default_generation_settings": {"n_ctx": n_ctx}} if n_ctx else {}
    b.client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=props if r.url.path == "/props" else {
        "tokens": [1], "stop_type": "limit", "timings": {"predicted_n": 1}})))
    return b


def test_a_prompt_that_does_not_fit_the_server_window_is_refused():
    with pytest.raises(ContextTooLong, match="do not fit"):
        llama(1000).generate(list(range(900)), SamplingParams(max_tokens=200), frozenset({0}))
    assert llama(1000).generate(list(range(800)), SamplingParams(max_tokens=200), frozenset({0})).token_ids == [1]    # exactly fits
    with pytest.raises(ContextTooLong, match="no n_ctx"):                                     # unknown window: refuse
        llama(None).generate([1, 2, 3], SamplingParams(max_tokens=200), frozenset({0}))


def test_the_proxy_answers_400_for_a_context_that_does_not_fit(fake_tokenizer):
    from fastapi.testclient import TestClient

    from samebits.backends.mock import MockBackend
    from samebits.chat import ChatRenderer
    from samebits.proxy import ProxyConfig, create_app

    class TooSmall(MockBackend):
        def generate(self, prompt_ids, params, stop_ids):
            raise ContextTooLong("prompt 9 + max_tokens 2048 do not fit llama-server's context of 8")

    app = create_app(TooSmall(fake_tokenizer, lambda p: "x"), ChatRenderer(fake_tokenizer), ProxyConfig(config_id="c/gguf/q"))
    r = TestClient(app).post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 400 and r.json()["error"]["type"] == "context_length_exceeded"
