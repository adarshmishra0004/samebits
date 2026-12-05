"""Runner tests, and the shared end-to-end harness (mock backend + fake benchmark adapter) that the
score / verify / canary tests import. Nothing here needs a model or the network."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from samebits import manifest as mf
from samebits.backends.mock import MockBackend
from samebits.chat import ChatRenderer
from samebits.fixtures import TOOLS
from samebits.ledger import Layout, check_trace, find_trace, parse_ledger
from samebits.proxy import ProxyConfig, create_app
from samebits.runner import (BatchAborted, InfrastructureError, InProcessLauncher, LocalLauncher, RunSpec, SubprocessAdapter,
                             plan_runs, priority_of, proxy_args, run_batch)
from samebits.score import write_items

from .conftest import FakeTokenizer

REPO = Path(__file__).resolve().parents[1]
CONFIG_GGUF = "qwen35-4b/gguf/Q4_K_M"
CONFIG_MLX = "qwen35-4b/mlx/4bit-gs64"

# ------------------------------------------------------------------ the fake model
DRIFT = {"on": False}          # flip to make the mock model answer differently (simulates a drifting machine)

CALL_WEATHER = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPune\n</parameter>\n</function>\n</tool_call>"
CALL_FLIGHTS = ("<tool_call>\n<function=search_flights>\n<parameter=origin>\nBOM\n</parameter>\n"
                "<parameter=destination>\nDXB\n</parameter>\n<parameter=date>\n2026-12-05\n</parameter>\n</function>\n</tool_call>")
CALL_UNKNOWN = "<tool_call>\n<function=book_taxi>\n<parameter=where>\nairport\n</parameter>\n</function>\n</tool_call>"
CALL_BADJSON = '<tool_call>\n{"name": "get_weather", "arguments": {city: Pune}\n</tool_call>'


def responder(prompt: str) -> str:
    """A scripted model. The user message says what to do: ``KIND=<kind>``."""
    m = re.search(r"KIND=(\w+)", prompt)
    n_tool = len(re.findall(r"^tool: ", prompt, re.M))
    if m is None:  # canary prompts: a deterministic function of the prompt text
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:10]
        return f"canary-{digest}" + ("-DRIFT" if DRIFT["on"] else "")
    kind = m.group(1)
    if kind == "call":
        return CALL_WEATHER if n_tool == 0 else "It is sunny in Pune."
    if kind == "nocall":
        return "Hello there, friend."
    if kind == "wrong":
        return CALL_FLIGHTS if n_tool == 0 else "Booked."
    if kind == "hallucinate":
        return CALL_UNKNOWN if n_tool == 0 else "Done."
    if kind == "badjson":
        return CALL_BADJSON
    if kind == "loop":
        return CALL_WEATHER if n_tool < 3 else "Still sunny."
    raise AssertionError(kind)


ITEMS = [
    {"id": "call-1", "kind": "call", "category": "simple", "calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]},
    {"id": "nocall-1", "kind": "nocall", "category": "irrelevance", "calls": []},
    {"id": "wrong-1", "kind": "wrong", "category": "simple", "calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]},
    {"id": "hallu-1", "kind": "hallucinate", "category": "simple", "calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]},
    {"id": "badjson-1", "kind": "badjson", "category": "simple", "calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]},
    {"id": "loop-1", "kind": "loop", "category": "multi", "calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}],
     "injected_error": True},
]
SUCCESS = {"call": True, "nocall": True, "wrong": False, "hallucinate": False, "badjson": False, "loop": True}

FAIL_ONCE: set[str] = set()    # run_ids for which the adapter raises an infrastructure error on its first attempt
EXPLODE: set[str] = set()      # run_ids for which the adapter raises a (non-infrastructure) bug


class FakeAdapter:
    """A benchmark adapter that follows the contracts: X-Samebits-* headers on every request,
    results.jsonl (§6) in out_dir. Multi-turn: tool calls get a tool message back."""

    calls: list[tuple[str, int]] = []
    omit_header: str | None = None        # simulate an adapter that forgets a header
    extra_claimed_calls = 0               # simulate an adapter that claims more model calls than it made

    bench = "fake"          # what it calls itself in the request headers

    def run(self, endpoint: str, items: list[Any], seed: int, run_id: str, out_dir: Path) -> dict[str, Any] | None:
        FakeAdapter.calls.append((run_id, seed))
        if run_id in FAIL_ONCE:
            FAIL_ONCE.discard(run_id)
            raise InfrastructureError("simulated timeout")
        if run_id in EXPLODE:
            raise ValueError("a bug in the adapter")
        lines = []
        with httpx.Client(timeout=30) as client:
            for item in items:
                ep, turn = f"fake:{item['id']}:s{seed}", 0
                messages: list[dict[str, Any]] = [{"role": "user", "content": f"KIND={item['kind']}"}]
                answer = None
                for _ in range(6):
                    headers = {"X-Samebits-Run": run_id, "X-Samebits-Bench": self.bench, "X-Samebits-Item": item["id"],
                               "X-Samebits-Episode": ep, "X-Samebits-Turn": str(turn)}
                    headers.pop(self.omit_header or "", None)
                    r = client.post(f"{endpoint}/chat/completions", headers=headers,
                                    json={"model": "x", "messages": messages, "tools": TOOLS})
                    r.raise_for_status()
                    turn += 1
                    msg = r.json()["choices"][0]["message"]
                    if msg.get("tool_calls"):
                        messages.append(msg)
                        for tc in msg["tool_calls"]:
                            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "ok"})
                        continue
                    answer = msg["content"]
                    break
                expected: dict[str, Any] = {"calls": item["calls"]}
                if item.get("injected_error"):
                    expected["injected_error"] = True
                lines.append({"episode_id": ep, "item_id": item["id"], "category": item["category"], "seed": seed,
                              "official": {"valid": SUCCESS[item["kind"]], "answer": answer},
                              "success": SUCCESS[item["kind"]], "n_model_calls": turn + self.extra_claimed_calls,
                              "expected": expected})
        (out_dir / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        return {"simulator": None}


def app_factory(config_id: str, sampling: dict[str, Any], trace_path: Path):
    tok = FakeTokenizer()
    cfg = ProxyConfig(config_id=config_id, sampling=sampling["sampling"], temperature=sampling["temperature"],
                      top_p=sampling["top_p"], top_k=sampling["top_k"], min_p=sampling["min_p"],
                      max_tokens=sampling["max_tokens"], run_seed=sampling["run_seed"], trace_path=str(trace_path))
    return create_app(MockBackend(tok, responder), ChatRenderer(tok, enable_thinking=sampling["enable_thinking"]), cfg)


# ------------------------------------------------------------------ a throwaway repository
def make_repo(root: Path, items: list[dict[str, Any]] | None = None) -> Layout:
    """A minimal repository: configs, an item list, artifact manifests with a real (tiny) model file."""
    (root / "configs").mkdir(parents=True)
    shutil.copy(REPO / "configs" / "canaries.yaml", root / "configs" / "canaries.yaml")
    shutil.copy(REPO / "configs" / "grid.yaml", root / "configs" / "grid.yaml")
    (root / "src" / "samebits").mkdir(parents=True)
    (root / "src" / "samebits" / "mod.py").write_text("X = 1\n")
    (root / "data" / "items").mkdir(parents=True)
    (root / "data" / "items" / "fake.json").write_text(json.dumps(items or ITEMS))
    model = root / "models" / "weights.bin"
    model.parent.mkdir()
    model.write_bytes(b"pretend these are quantized weights" * 100)
    for config_id, fname in ((CONFIG_GGUF, "weights.bin"), (CONFIG_MLX, "weights.bin")):
        model_name, runtime, quant = config_id.split("/")
        d = root / "artifacts" / model_name
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{runtime}-{quant}.manifest.json").write_text(json.dumps({
            "schema": "artifact/1", "config_id": config_id, "tier": "core", "bpw_all": 4.9,
            "files": [{"path": f"models/{fname}", "bytes": model.stat().st_size,
                       "sha256": hashlib.sha256(model.read_bytes()).hexdigest()}]}))
    return Layout.at(root)


def make_spec(configs=(CONFIG_GGUF, CONFIG_MLX), seeds=(0, 1), **kw: Any) -> RunSpec:
    base = dict(configs=list(configs), benches=["fake"], seeds=list(seeds), items={"fake": "data/items/fake.json"},
                adapters={"fake": FakeAdapter()}, require_ac_power=False, caffeinate=False,
                sampling={"mode": "override", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 256})
    base.update(kw)
    return RunSpec(**base)


def run(layout: Layout, spec: RunSpec, **kw: Any):
    return run_batch(spec, layout, InProcessLauncher(app_factory), log=lambda *_: None, **kw)


@dataclass
class E2E:
    layout: Layout
    spec: RunSpec
    run_ids: list[str]


@pytest.fixture(scope="module")
def e2e(tmp_path_factory) -> E2E:
    """2 configs x 2 seeds, run end to end with the mock backend, then scored. Treat as read-only."""
    DRIFT["on"] = False
    layout = make_repo(tmp_path_factory.mktemp("repo") / "r")
    spec = make_spec()
    res = run(layout, spec)
    write_items(layout)
    return E2E(layout, spec, res.ran)


@pytest.fixture
def small(tmp_path) -> E2E:
    """One run with three items: cheap enough to tamper with line by line."""
    DRIFT["on"] = False
    layout = make_repo(tmp_path / "r", items=ITEMS[:3])
    spec = make_spec(configs=[CONFIG_GGUF], seeds=[0])
    res = run(layout, spec)
    write_items(layout)
    return E2E(layout, spec, res.ran)


def copy_repo(src: Layout, dst: Path) -> Layout:
    shutil.copytree(src.root, dst)
    return Layout.at(dst)


# ------------------------------------------------------------------ tests
def test_end_to_end_leaves_evidence(e2e):
    layout = e2e.layout
    assert len(e2e.run_ids) == 4
    for rid in e2e.run_ids:
        d = layout.run_dir(rid)
        assert (d / "run.json").exists() and (d / "results.jsonl").exists()
        assert (d / "trace.jsonl.zst").exists() and not (d / "trace.jsonl").exists()
        meta = mf.read_json(d / "run.json")
        assert mf.validate_run_manifest(meta) == []
        assert meta["status"] == "closed" and meta["bench"] == "fake"
        assert meta["canary_start"]["passed"] and meta["canary_end"]["passed"]
        assert meta["canary_start"]["hash"] == meta["canary_end"]["hash"]
        assert meta["item_list"]["n"] == len(ITEMS) and meta["artifact_manifest_sha256"]
        assert meta["code"]["dirty_diff_sha256"] is None and meta["code"]["samebits_commit_or_tree_sha256"]
        rep = check_trace(d / "trace.jsonl.zst")
        assert rep.ok and rep.last_hash == meta["trace_last_hash"]
    ledger = parse_ledger(layout.ledger)
    assert {e.run_id for e in ledger} == set(e2e.run_ids)
    assert layout.items_parquet.exists()


def test_run_ids_follow_the_contract(e2e):
    for rid in e2e.run_ids:
        assert re.fullmatch(r"\d{8}T\d{6}-qwen35-4b_(gguf_Q4_K_M|mlx_4bit-gs64)-s[01]-fake", rid)


def test_runs_are_resumable(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "again")
    res = run(layout, e2e.spec)
    assert res.ran == [] and len(res.skipped) == 4
    assert len(parse_ledger(layout.ledger)) == 4


def test_resume_does_only_the_missing_cell(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "more")
    res = run(layout, make_spec(seeds=(0, 1, 2)))
    assert len(res.ran) == 2 and len(res.skipped) == 4  # seed 2 of both configs
    assert {mf.read_json(layout.run_dir(r) / "run.json")["seed"] for r in res.ran} == {2}


def test_changed_sampler_is_a_new_cell(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "greedy")
    spec = make_spec(sampling={"mode": "override", "temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "max_tokens": 256})
    res = run(layout, spec)
    assert len(res.ran) == 4 and not res.skipped


def test_infrastructure_failure_is_retried_and_logged(tmp_path, monkeypatch):
    layout = make_repo(tmp_path / "r")
    spec = make_spec(configs=[CONFIG_GGUF], seeds=[0])
    FakeAdapter.calls.clear()
    FAIL_ONCE.clear()
    monkeypatch.setattr(mf, "make_run_id", lambda *_a, **_k: "20261202T000000-qwen35-4b_gguf_Q4_K_M-s0-fake")
    FAIL_ONCE.add("20261202T000000-qwen35-4b_gguf_Q4_K_M-s0-fake")
    res = run(layout, spec)
    [rid] = res.ran
    meta = mf.read_json(layout.run_dir(rid) / "run.json")
    assert len(meta["retries"]) == 1 and "simulated timeout" in meta["retries"][0]["reason"] and meta["retries"][0]["at"]
    assert len(FakeAdapter.calls) == 2
    # the failed attempt is kept, not deleted
    assert (layout.run_dir(rid) / "attempts" / "1" / "run.json").exists()
    assert len(parse_ledger(layout.ledger)) == 1


def test_a_crashed_server_counts_as_infrastructure(tmp_path):
    layout = make_repo(tmp_path / "r")
    launcher = InProcessLauncher(app_factory)
    state = {"n": 0}

    class Crasher(FakeAdapter):
        def run(self, endpoint, items, seed, run_id, out_dir):
            state["n"] += 1
            if state["n"] == 1:
                launcher.servers[-1].crash()
                raise RuntimeError("connection reset")      # not an infra type; the dead server makes it one
            return super().run(endpoint, items, seed, run_id, out_dir)

    res = run_batch(make_spec(configs=[CONFIG_GGUF], seeds=[0], adapters={"fake": Crasher()}), layout, launcher,
                    log=lambda *_: None)
    [rid] = res.ran
    assert len(mf.read_json(layout.run_dir(rid) / "run.json")["retries"]) == 1


def test_a_bug_is_not_retried(tmp_path, monkeypatch):
    layout = make_repo(tmp_path / "r")
    spec = make_spec(configs=[CONFIG_GGUF], seeds=[0])
    FakeAdapter.calls.clear()
    monkeypatch.setattr(mf, "make_run_id", lambda *_a, **_k: "20261202T000001-qwen35-4b_gguf_Q4_K_M-s0-fake")
    EXPLODE.add("20261202T000001-qwen35-4b_gguf_Q4_K_M-s0-fake")
    try:
        with pytest.raises(ValueError, match="bug in the adapter"):
            run(layout, spec)
    finally:
        EXPLODE.clear()
    assert len(FakeAdapter.calls) == 1
    meta = mf.read_json(layout.run_dir("20261202T000001-qwen35-4b_gguf_Q4_K_M-s0-fake") / "run.json")
    assert meta["status"] == "failed" and "bug in the adapter" in meta["error"] and meta["retries"] == []
    assert not layout.ledger.exists()


def test_retries_give_up_after_the_limit(tmp_path):
    layout = make_repo(tmp_path / "r")

    class AlwaysTimesOut(FakeAdapter):
        def run(self, *a, **k):
            raise InfrastructureError("out of memory")

    with pytest.raises(BatchAborted, match="infrastructure failed 3 times"):
        run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], adapters={"fake": AlwaysTimesOut()}))
    assert not layout.ledger.exists()


def test_canary_drift_aborts_the_batch(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "drift")
    (layout.root / "data" / "items" / "fake2.json").write_text(json.dumps(ITEMS[:3]))   # a new cell, same configs and samplers
    DRIFT["on"] = True
    try:
        with pytest.raises(BatchAborted, match="canary mismatch"):
            run(layout, make_spec(items={"fake": "data/items/fake2.json"}))
    finally:
        DRIFT["on"] = False
    assert len(parse_ledger(layout.ledger)) == 4            # the aborted run is not ledgered
    aborted = [d for d in layout.runs.iterdir() if d.is_dir() and mf.read_json(d / "run.json")["status"] == "aborted"]
    assert len(aborted) == 1


def test_drift_inside_a_run_aborts_and_stores_no_expectation(tmp_path):
    layout = make_repo(tmp_path / "r")

    class DriftsMidRun(FakeAdapter):
        def run(self, *a, **k):
            DRIFT["on"] = True      # the machine "changes" while the benchmark runs
            return super().run(*a, **k)

    try:
        with pytest.raises(BatchAborted, match="between start and end"):
            run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], adapters={"fake": DriftsMidRun()}))
    finally:
        DRIFT["on"] = False
    assert not layout.canary_expected.exists()


def test_battery_power_stops_a_long_run(tmp_path, monkeypatch):
    layout = make_repo(tmp_path / "r")
    real = mf.machine_facts
    monkeypatch.setattr(mf, "machine_facts", lambda *a, **k: {**real(), "on_ac_power": False})
    with pytest.raises(BatchAborted, match="mains power"):
        run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], require_ac_power=True))


def test_plan_orders_by_priority_then_seed():
    grid = {("gguf", "Q4_K_M"): "core", ("gguf", "BF16"): "ref", ("gguf", "Q6_K"): "ext", ("gguf", "Q4_K_M-imat"): "core",
            ("mlx", "mxfp4"): "ext", ("mlx", "4bit-gs64"): "core"}
    assert priority_of("qwen35-4b/gguf/BF16", "tau2", grid) == 1
    assert priority_of("qwen35-9b/mlx/4bit-gs64", "bfcl", grid) == 1
    assert priority_of("qwen35-4b/gguf/Q4_K_M-imat", "bfcl", grid) == 2
    assert priority_of("qwen35-4b/gguf/Q4_K_M-imat", "statecarry", grid) == 3
    assert priority_of("qwen35-4b/gguf/Q6_K", "bfcl", grid) == 4
    assert priority_of("qwen35-4b/mlx/mxfp4", "bfcl", grid) == 5


def test_plan_runs_is_seed_major_within_a_priority(tmp_path):
    layout = make_repo(tmp_path / "r")
    spec = make_spec(configs=["qwen35-4b/gguf/Q6_K", CONFIG_MLX, CONFIG_GGUF], seeds=(0, 1))
    plan = plan_runs(spec, layout)
    assert [(c.priority, c.seed) for c in plan] == [(1, 0), (1, 0), (1, 1), (1, 1), (4, 0), (4, 1)]
    assert [c.config_id for c in plan[:2]] == [CONFIG_MLX, CONFIG_GGUF]       # the spec's own order


def test_dry_run_starts_nothing(tmp_path):
    layout = make_repo(tmp_path / "r")
    lines: list[str] = []
    launcher = InProcessLauncher(app_factory)
    res = run_batch(make_spec(), layout, launcher, log=lines.append, dry_run=True)
    assert res.ran == [] and launcher.servers == [] and not layout.runs.exists()
    assert sum("seed" in line for line in lines) == 4


def test_proxy_args_keep_the_fairness_invariants(tmp_path):
    s = make_spec().sampling_for(2)
    a = proxy_args(CONFIG_GGUF, s, tmp_path / "trace.jsonl", 8100, tmp_path / "hf", llama_url="http://127.0.0.1:8081")
    assert "--cache-prompt" not in a and "--logprobs" not in a
    assert a[a.index("--run-seed") + 1] == "2" and a[a.index("--sampling") + 1] == "override"
    assert a[a.index("--backend") + 1] == "llamacpp" and a[a.index("--llama-url") + 1] == "http://127.0.0.1:8081"
    m = proxy_args(CONFIG_MLX, s, tmp_path / "trace.jsonl", 8100, tmp_path / "hf", mlx_model=tmp_path / "m", ctx=69632)
    assert m[m.index("--backend") + 1] == "mlx" and m[m.index("--mlx-model") + 1] == str(tmp_path / "m")
    assert "--enable-thinking" not in m
    assert m[m.index("--ctx") + 1] == "69632" and "--ctx" not in a                # llama-server gets its window as -c
    with pytest.raises(ValueError, match="token ceiling"):
        proxy_args(CONFIG_MLX, s, tmp_path / "trace.jsonl", 8100, tmp_path / "hf", mlx_model=tmp_path / "m")
    think = proxy_args(CONFIG_MLX, {**s, "enable_thinking": True}, tmp_path / "t", 1, tmp_path, mlx_model=tmp_path, ctx=4096)
    assert "--enable-thinking" in think


def test_local_launcher_finds_model_files_in_manifests(tmp_path):
    layout = make_repo(tmp_path / "r")
    for config_id, files in ((CONFIG_GGUF, ["g/model-Q4_K_M.gguf"]),
                             (CONFIG_MLX, ["m/4bit/model.safetensors", "m/4bit/config.json"])):
        p = layout.artifact_manifest_path(config_id)
        m = json.loads(p.read_text())
        m["files"] = [{"path": f, "bytes": 1, "sha256": "0" * 64} for f in files]
        p.write_text(json.dumps(m))
    (layout.configs / "models.yaml").write_text(yaml.safe_dump({"models": {"qwen35-4b": {"hf_repo": "Qwen/Qwen3.5-4B"}}}))
    launcher = LocalLauncher(layout)
    assert launcher.model_path(CONFIG_GGUF).name == "model-Q4_K_M.gguf"
    assert launcher.model_path(CONFIG_MLX).name == "4bit"
    assert launcher.tokenizer_dir(CONFIG_GGUF).name == "Qwen3.5-4B"


def test_run_spec_loads_from_yaml(tmp_path):
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump({"configs": [CONFIG_GGUF], "benches": ["fake"], "seeds": [0],
                                 "items": {"fake": "data/items/fake.json"}, "adapters": {"fake": "tests.test_runner:FakeAdapter"}}))
    spec = RunSpec.from_yaml(p)
    assert spec.max_retries == 2 and spec.require_ac_power is True and spec.enable_thinking is False
    assert spec.sampling_for(1)["run_seed"] == 1 and spec.sampling_for(1)["temperature"] == 0.7
    with pytest.raises(ValueError, match="unknown keys"):
        p.write_text(yaml.safe_dump({"configs": [CONFIG_GGUF], "benches": ["fake"], "seeds": [0], "items": {"fake": "x"}, "oops": 1}))
        RunSpec.from_yaml(p)


def test_adapter_given_as_a_dotted_path_runs(tmp_path):
    layout = make_repo(tmp_path / "r")
    spec = make_spec(configs=[CONFIG_GGUF], seeds=[0], adapters={"fake": "tests.test_runner:FakeAdapter"})
    assert len(run(layout, spec).ran) == 1


def test_subprocess_adapter_exit_codes(tmp_path):
    script = tmp_path / "adapter.py"
    script.write_text(textwrap.dedent("""
        import sys, json
        code = int(sys.argv[sys.argv.index("--seed") + 1])
        if code == 0:
            print("progress...")
            print(json.dumps({"simulator": {"provider": "mock", "model": "m", "temperature": 0}}))
        sys.exit(code)
    """))
    out = tmp_path / "out"
    out.mkdir()
    ad = SubprocessAdapter([sys.executable, str(script)], tmp_path / "items.json", tmp_path)
    assert ad.run("http://x/v1", [], 0, "rid", out)["simulator"]["provider"] == "mock"
    with pytest.raises(InfrastructureError):
        ad.run("http://x/v1", [], 75, "rid", out)
    with pytest.raises(RuntimeError, match="exited 1"):
        ad.run("http://x/v1", [], 1, "rid", out)


def test_adapter_output_keeps_no_private_path(tmp_path):
    script = tmp_path / "adapter.py"
    script.write_text(textwrap.dedent("""
        import json, pathlib, sys
        out = sys.argv[sys.argv.index("--out-dir") + 1]
        print("Traceback in", pathlib.Path.home() / "elsewhere" / "x.py", file=sys.stderr)
        print(json.dumps({"results": out + "/results.jsonl"}))
    """))
    out = tmp_path / "runs" / "r1"
    outcome = SubprocessAdapter([sys.executable, str(script)], tmp_path / "items.json", tmp_path).run("http://x/v1", [], 0, "r1", out)
    assert outcome == {"results": "runs/r1/results.jsonl"}
    assert (out / "adapter.stdout").read_text().strip() == '{"results": "runs/r1/results.jsonl"}'
    assert (out / "adapter.log").read_text().strip() == "Traceback in ~/elsewhere/x.py"


def test_missing_ledger_line_is_repaired_on_the_next_batch(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "crash")
    lines = layout.ledger.read_text().splitlines(keepends=True)
    layout.ledger.write_text("".join(lines[:-1]))              # the last run closed but its ledger line was lost
    assert len(parse_ledger(layout.ledger)) == 3
    run(layout, e2e.spec)
    assert len(parse_ledger(layout.ledger)) == 4
    assert find_trace(layout.run_dir(e2e.run_ids[0])) is not None


def test_a_missing_artifact_manifest_is_a_setup_error_not_a_retry(tmp_path):
    layout = make_repo(tmp_path / "r")
    with pytest.raises(FileNotFoundError, match="no artifact manifest"):
        LocalLauncher(layout).model_path("qwen35-2b/gguf/Q8_0")


def test_the_real_proxy_subprocess_starts_serves_and_seals_its_trace(qwen_tokenizer_dir, tmp_path):
    """The command line the runner builds is accepted by ``python -m samebits.proxy``; the trace is sealed over HTTP.
    No model is loaded: the llama-server URL is never contacted before the first chat request."""
    import subprocess

    from samebits.runner import ProcessServer, free_port, wait_http

    layout = make_repo(tmp_path / "r")
    run_dir = layout.run_dir("r1")
    run_dir.mkdir(parents=True)
    port = free_port()
    args = proxy_args(CONFIG_GGUF, make_spec().sampling_for(1), run_dir / "trace.jsonl", port, qwen_tokenizer_dir,
                      llama_url="http://127.0.0.1:9")
    proc = subprocess.Popen([sys.executable, "-m", "samebits.proxy", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    server = ProcessServer(proc, port)
    try:
        wait_http(f"{server.origin}/health", 120, server.alive)
        info = httpx.get(f"{server.origin}/samebits/info").json()["config"]
        assert (info["temperature"], info["run_seed"], info["sampling"]) == (0.7, 1, "override")
        closed = server.close_trace()
        assert closed["closed"] and closed["n_events"] == 0 and closed["path"].endswith("trace.jsonl.zst")
    finally:
        server.stop()
    assert not server.alive() and check_trace(run_dir / "trace.jsonl.zst").ok


def test_a_run_id_that_already_exists_is_never_reused(tmp_path, monkeypatch):
    layout = make_repo(tmp_path / "r")
    taken = layout.run_dir("20261202T000002-qwen35-4b_gguf_Q4_K_M-s0-fake")
    taken.mkdir(parents=True)
    (taken / "run.json").write_text('{"status": "closed"}')
    (taken / "precious.txt").write_text("evidence")
    ids = iter(["20261202T000002-qwen35-4b_gguf_Q4_K_M-s0-fake", "20261202T000003-qwen35-4b_gguf_Q4_K_M-s0-fake"])
    monkeypatch.setattr(mf, "make_run_id", lambda *_a, **_k: next(ids))
    res = run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0]))
    assert res.ran == ["20261202T000003-qwen35-4b_gguf_Q4_K_M-s0-fake"]
    assert (taken / "precious.txt").read_text() == "evidence" and not (taken / "attempts").exists()


def test_drift_is_caught_on_a_new_seed_of_a_known_config(e2e, tmp_path):
    """Canaries are greedy, so the expectation stored by seed 0 also guards seeds 1, 2, ..."""
    layout = copy_repo(e2e.layout, tmp_path / "newseed")
    DRIFT["on"] = True
    try:
        with pytest.raises(BatchAborted, match="canary mismatch"):
            run(layout, make_spec(seeds=(0, 1, 2)))                 # seed 2 is new, its config is not
    finally:
        DRIFT["on"] = False
    assert len(parse_ledger(layout.ledger)) == 4
