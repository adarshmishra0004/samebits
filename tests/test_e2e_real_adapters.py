"""THE GATE (docs/briefs/p2-integrate.md, items 1-5): `samebits run` over all three REAL benchmark adapters
(BFCL, tau2-bench, StateCarry; the adapters of .venv-bench as subprocesses, exactly as configs/study.yaml calls them)
with the mock backend and the mock simulator, then `samebits score`, then `samebits verify`.

    .venv/bin/python -m pytest -q tests/test_e2e_real_adapters.py

What it proves, in one run (~1 min, no GPU, no network, no Gemini call):
  * every adapter accepts the runner's command line and ends with a single-line JSON summary;
  * the traces, run.json files and ledger are valid and `samebits verify` passes;
  * the decision metrics are non-null wherever the benchmark defines them (docs/METRICS.md);
  * per-model item filtering (the 9B skips the 64k-style bucket) and per-config server context work;
  * a tier can replace the item list (the noise-floor tier) and uses another run seed;
  * the Gemini ledger was not touched and every tau2 run says its simulator is the mock.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from samebits import cli
from samebits import manifest as mf
from samebits.ledger import Layout, parse_ledger
from samebits.verify import verify

REPO = Path(__file__).resolve().parents[1]
PY, PY_BENCH = REPO / ".venv" / "bin" / "python", REPO / ".venv-bench" / "bin" / "python"
TOKENIZER = mf.models_dir() / "hf" / "Qwen3.5-4B"
ITEMS = REPO / "src" / "samebits" / "bench" / "items"

pytestmark = pytest.mark.skipif(
    not (PY_BENCH.exists() and (TOKENIZER / "tokenizer.json").exists() and (REPO / "third_party" / "tau2-bench").exists()),
    reason="needs .venv-bench, third_party/tau2-bench and the Qwen3.5-4B tokenizer (the real adapters and the real template)")

C_4B, C_4B_MLX, C_9B = "qwen35-4b/gguf/Q4_K_M", "qwen35-4b/mlx/4bit-gs32", "qwen35-9b/gguf/Q4_K_M"
MAX_TOKENS = 512


def build_repo(root: Path) -> None:
    """A throwaway repository: the real configs, three real artifact manifests, the real StateCarry dataset (linked),
    and five-item lists for the three benchmarks."""
    shutil.copytree(REPO / "configs", root / "configs")
    for c in (C_4B, C_4B_MLX, C_9B):
        model, runtime, quant = c.split("/")
        d = root / "artifacts" / model
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy(REPO / "artifacts" / model / f"{runtime}-{quant}.manifest.json", d)
    (root / "data").mkdir()
    os.symlink(REPO / "data" / "statecarry", root / "data" / "statecarry")
    (root / "src").mkdir()
    (root / "src" / "mod.py").write_text("X = 1\n")
    items = root / "items"
    items.mkdir()
    shutil.copy(ITEMS / "evidence_bfcl_5.json", items / "bfcl.json")
    shutil.copy(ITEMS / "evidence_tau2_5.json", items / "tau2.json")
    big = json.loads((ITEMS / "statecarry_150.json").read_text())["items"]
    pick = {t["id"]: t for t in big}
    sc_items = [dict(pick[f"sc-4k-0{i}"]) for i in range(4)]                 # the four scenarios: booking, order, ticket, account
    sc_items.append({**pick["sc-16k-00"], "models": ["qwen35-4b"]})          # a bucket the 9B must skip (per-model filtering)
    (items / "statecarry.json").write_text(json.dumps({"items": sc_items}))
    (items / "statecarry_nf.json").write_text(json.dumps({"items": sc_items[:2]}))   # the noise-floor tier's own list


def write_spec(root: Path) -> Path:
    adapters = {"bfcl": {"cmd": [str(PY_BENCH), "-m", "samebits.bench.bfcl_adapter"]},
                "tau2": {"cmd": [str(PY_BENCH), "-m", "samebits.bench.tau2_adapter", "--max-steps", "10"]},
                "statecarry": {"cmd": [str(PY), "-m", "samebits.bench.statecarry", "run"]}}
    spec = {
        "name": "e2e", "require_ac_power": False, "caffeinate": False, "adapters": adapters,
        "sampling": {"mode": "override", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": MAX_TOKENS},
        "items": {"bfcl": "items/bfcl.json", "tau2": "items/tau2.json", "statecarry": "items/statecarry.json"},
        "server": {"ctx": {"bfcl": 16384, "tau2": 16384}},
        "tiers": [
            {"name": "T1", "priority": 1, "seeds": [0], "benches": ["bfcl", "tau2", "statecarry"],
             "benches_by_model": {"qwen35-9b": ["bfcl", "statecarry"]}, "configs": [C_4B, C_9B]},
            {"name": "NF", "priority": 2, "seeds": [1], "benches": ["statecarry"], "configs": [C_4B],
             "items": {"statecarry": "items/statecarry_nf.json"}},
        ],
    }
    p = root / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    return p


@pytest.fixture(scope="module")
def gate(tmp_path_factory):
    """Run the three commands once; the tests below only read what they left."""
    root = tmp_path_factory.mktemp("e2e") / "repo"
    root.mkdir()
    build_repo(root)
    spec = write_spec(root)
    real_ledger = REPO / "runs" / "api_ledger.jsonl"
    before = real_ledger.read_bytes() if real_ledger.exists() else None
    saved = {k: v for k, v in os.environ.items() if k in ("SAMEBITS_ROOT", "SAMEBITS_SIM", "SAMEBITS_API_PHASE")}
    os.environ.update(SAMEBITS_ROOT=str(root), SAMEBITS_SIM="gemini", SAMEBITS_API_PHASE="pilot")   # --mock must override this
    for k in [k for k in os.environ if "API_KEY" in k.upper() or k.upper().startswith("GOOGLE")]:
        os.environ.pop(k)
    try:
        import io
        from contextlib import redirect_stdout

        out = {}
        for name, argv in (("dry", ["run", str(spec), "--mock", "--dry-run"]), ("run", ["run", str(spec), "--mock"]),
                           ("score", ["score"]), ("verify", ["verify"])):
            buf = io.StringIO()
            with redirect_stdout(buf):
                out[name] = (cli.main(["--root", str(root), *argv]), buf.getvalue())
    finally:
        for k in ("SAMEBITS_ROOT", "SAMEBITS_SIM", "SAMEBITS_API_PHASE"):
            os.environ.pop(k, None)
        os.environ.update(saved)
    layout = Layout.at(root)
    after = real_ledger.read_bytes() if real_ledger.exists() else None
    return {"root": root, "layout": layout, "out": out, "ledger_before": before, "ledger_after": after,
            "rows": pq.read_table(layout.items_parquet).to_pylist() if layout.items_parquet.exists() else []}


def rows_of(gate, bench: str, config: str | None = None, category: str | None = None):
    return [r for r in gate["rows"] if r["bench"] == bench and (config is None or r["config_id"] == config)
            and (category is None or r["category"] == category)]


def test_run_score_verify_all_exit_zero_and_verify_passes(gate):
    for name in ("run", "score", "verify"):
        code, text = gate["out"][name]
        assert code == 0, f"samebits {name} failed:\n{text}"
    assert "FAIL" not in gate["out"]["verify"][1] and "error" not in gate["out"]["verify"][1].lower().replace("0 errors", "")
    report = verify(gate["layout"])
    assert report.ok, report.render()


def test_every_cell_ran_and_was_ledgered(gate):
    layout = gate["layout"]
    runs = {(m["config_id"], m["bench"], m["seed"]): m for m in (mf.read_json(d / "run.json") for d in layout.run_dirs())}
    assert set(runs) == {(C_4B, "bfcl", 0), (C_4B, "tau2", 0), (C_4B, "statecarry", 0), (C_9B, "bfcl", 0), (C_9B, "statecarry", 0),
                         (C_4B, "statecarry", 1)}                                                # tau2 not for the 9B; NF: seed 1
    assert all(m["status"] == "closed" and not m["retries"] for m in runs.values())
    assert {e.run_id for e in parse_ledger(layout.ledger)} == {m["run_id"] for m in runs.values()}
    for m in runs.values():
        assert m["canary_start"]["passed"] and m["canary_end"]["passed"] and m["canary_start"]["hash"] == m["canary_end"]["hash"]


def test_every_adapter_summary_and_item_list_is_recorded(gate):
    layout = gate["layout"]
    for d in layout.run_dirs():
        m = mf.read_json(d / "run.json")
        last = (d / "adapter.stdout").read_text().strip().splitlines()[-1]
        summary = json.loads(last)                                 # ONE line of JSON, the last line of stdout
        assert summary["run_id"] == m["run_id"] and summary["episodes"] == m["item_list"]["n"]
        assert json.loads((d / "items.json").read_text())["items"]  # exactly what the adapter was given
        if m["bench"] == "tau2":
            assert m["simulator"] == {"provider": "mock", "model": "scripted_user_reply", "temperature": 0.0,
                                      "thinking_level": None, "max_output_tokens": None}
        else:
            assert m["simulator"] is None


def test_per_model_filtering_and_the_noise_floor_tier(gate):
    layout = gate["layout"]
    by = {(m["config_id"], m["bench"], m["seed"]): m for m in (mf.read_json(d / "run.json") for d in layout.run_dirs())}
    assert by[(C_4B, "statecarry", 0)]["item_list"]["n"] == 5
    nine = by[(C_9B, "statecarry", 0)]["item_list"]
    assert nine["n"] == 4 and nine["filtered_for_model"] == "qwen35-9b"          # the 16k-bucket item is for the 4B only
    assert nine["sha256"] == by[(C_4B, "statecarry", 0)]["item_list"]["sha256"]  # same file, cut per model
    nf = by[(C_4B, "statecarry", 1)]
    assert nf["item_list"]["path"] == "items/statecarry_nf.json" and nf["item_list"]["n"] == 2 and nf["sampling"]["run_seed"] == 1
    assert {r["item_id"] for r in rows_of(gate, "statecarry", C_9B)} == {f"sc-4k-0{i}" for i in range(4)}
    assert all(r["seed"] == 1 for r in rows_of(gate, "statecarry", C_4B) if r["item_id"] in ("sc-4k-00", "sc-4k-01")
               and r["run_id"].endswith("-s1-statecarry"))


def test_the_server_context_is_sized_per_config_from_the_items(gate):
    """`samebits run --dry-run` shows the llama-server -c each config would get: the longest prompt of ITS items
    (+ max_tokens, rounded up to 4096), never below the bfcl/tau2 floor of the spec (16384 here)."""
    text = gate["out"]["dry"][1]
    assert gate["out"]["dry"][0] == 0
    ctx = {(c, b): int(x) for c, b, x in __import__("re").findall(r"(qwen35-\S+) (\w+) seed \d+  n=\d+ ctx=(\d+)", text)}
    # sc-16k-00's bound is 16000 * 1.02 = 16320 tokens + 512 -> 16832 -> 20480 for the 4B; the 9B has only 4k items: the floor
    assert ctx[(C_4B, "statecarry")] == 20480 and ctx[(C_9B, "statecarry")] == 16384 and ctx[(C_9B, "bfcl")] == 16384
    assert {v for (c, _), v in ctx.items() if c == C_4B} == {20480}              # one server per config, at its maximum
    assert "T1" in text and "NF" in text and "estimate" not in text              # tiers listed; no estimate configured here


def test_statecarry_scores_the_oracle_and_decision_metrics_are_defined(gate):
    rows = rows_of(gate, "statecarry")
    assert len(rows) == 5 + 4 + 2
    for r in rows:
        assert r["success"] is True and r["strict_success"] is True        # the scripted model answers the buried value correctly
        assert r["needs_tool"] is True and r["called_tool"] is True and r["wrong_tool"] is False and r["arg_exact"] is True
        assert r["malformed"] is False and r["n_turns"] == 1 and r["ctx_tokens_max"] > 4000


def test_bfcl_decision_metrics_follow_docs_metrics_md(gate):
    by_cat: dict[str, list[dict]] = {}
    for r in rows_of(gate, "bfcl"):
        by_cat.setdefault(r["category"], []).append(r)
    assert set(by_cat) == {"live_simple", "irrelevance", "live_relevance", "multi_turn_base"}
    for r in by_cat["live_simple"]:                    # ground truth: all four decision columns are defined
        assert r["needs_tool"] is True and r["called_tool"] is False and r["wrong_tool"] is False
        assert r["arg_exact"] is False and r["success"] is False             # arg_exact is the official AST verdict
    for r in by_cat["irrelevance"]:                    # no tool needed: abstention is the metric
        assert r["needs_tool"] is False and r["called_tool"] is False and r["arg_exact"] is None and r["success"] is True
    for r in by_cat["live_relevance"]:                 # a call is needed, BFCL has no ground truth for it
        assert r["needs_tool"] is True and r["called_tool"] is False and r["wrong_tool"] is None and r["arg_exact"] is None
    for r in by_cat["multi_turn_base"]:                # state-checked: needs_tool and called_tool only
        assert r["needs_tool"] is True and r["called_tool"] is False and r["wrong_tool"] is None and r["arg_exact"] is None


def test_tau2_decision_metrics_count_only_assistant_actions_and_arg_exact_only_state_changing_ones(gate):
    rows = rows_of(gate, "tau2")
    assert len(rows) == 5
    assert all(r["needs_tool"] is not None and r["called_tool"] is not None and r["wrong_tool"] is not None for r in rows)
    needs = {r["item_id"]: r["needs_tool"] for r in rows}
    for r in rows:
        exp = next(json.loads(line) for d in gate["layout"].run_dirs() if d.name == r["run_id"]
                   for line in (d / "results.jsonl").read_text().splitlines() if json.loads(line)["item_id"] == r["item_id"])["expected"]
        assert r["needs_tool"] is bool(exp["calls"])
        assert (r["arg_exact"] is None) == (not exp["arg_calls"])             # defined exactly when a state-changing assistant action exists
        assert {c["name"] for c in exp["arg_calls"]} <= {c["name"] for c in exp["calls"]}
        assert all(c["name"] for c in exp["calls"])
    assert any(needs.values()) and not all(needs.values())                   # both kinds of task are in the sample
    assert all(r["sim_calls"] and r["sim_calls"] > 0 and r["sim_cost_usd"] == 0.0 for r in rows)


def test_every_result_line_carries_the_contract_expected_record(gate):
    for d in gate["layout"].run_dirs():
        for line in (d / "results.jsonl").read_text().splitlines():
            exp = json.loads(line)["expected"]
            assert {"calls", "needs_tool", "allowed_tools", "raw"} <= set(exp), f"{d.name}: {sorted(exp)}"
            assert exp["calls"] is None or isinstance(exp["calls"], list)
            assert isinstance(exp["needs_tool"], bool)


def test_every_trace_event_records_its_prompt_tokens_and_ctx_report_uses_them(gate):
    from samebits.ctxreport import collect, render
    from samebits.ledger import TRACE_SCHEMAS, read_trace

    for d in gate["layout"].run_dirs():
        events = [e for e in read_trace(d / "trace.jsonl.zst") if e.get("schema") in TRACE_SCHEMAS]
        assert events and all(isinstance(e["prompt_tokens"], int) and e["prompt_tokens"] > 0 for e in events)
        assert all(e["prompt_tokens"] == e["backend_prompt_tokens"] for e in events)       # what we sent = what the backend saw
        assert mf.read_json(d / "run.json")["server"]["ctx"] in (16384, 20480)              # the window asked for, recorded
    stats = collect(gate["layout"])
    assert set(stats) == {"bfcl", "tau2", "statecarry"}
    assert 15000 < stats["statecarry"].max_prompt <= 16320                                  # the 16k item
    assert stats["statecarry"].max_prompt_at["episode_id"] == "statecarry:sc-16k-00:s0"
    assert stats["tau2"].max_prompt > 1000 and stats["bfcl"].max_prompt > 1000
    assert all(s.min_ctx is not None and s.min_ctx - (s.max_prompt + MAX_TOKENS) > 0 for s in stats.values())    # positive headroom
    text = render(stats)
    assert "statecarry" in text and "headroom" in text
    out = cli.main(["--root", str(gate["root"]), "ctx-report"])
    assert out == 0


def test_no_gemini_call_was_made(gate):
    assert gate["ledger_before"] == gate["ledger_after"]                    # the real ledger is untouched
    assert not (gate["root"] / "runs" / "api_ledger.jsonl").exists()        # and the mock run wrote none of its own
    assert "MOCK RUN" in gate["out"]["run"][1]


def test_rescoring_is_byte_identical(gate, tmp_path):
    first = gate["layout"].items_parquet.read_bytes()
    assert cli.main(["--root", str(gate["root"]), "score", "--out", str(tmp_path / "again.parquet")]) == 0
    assert (tmp_path / "again.parquet").read_bytes() == first


def test_a_resumed_batch_does_nothing(gate):
    import io
    from contextlib import redirect_stdout

    buf = io.StringIO()
    os.environ["SAMEBITS_ROOT"] = str(gate["root"])
    try:
        with redirect_stdout(buf):
            assert cli.main(["--root", str(gate["root"]), "run", str(gate["root"] / "spec.yaml"), "--mock"]) == 0
    finally:
        os.environ.pop("SAMEBITS_ROOT", None)
    assert "0 runs closed, 6 skipped" in buf.getvalue()
    assert sys.platform  # (keeps the import used on every platform)
