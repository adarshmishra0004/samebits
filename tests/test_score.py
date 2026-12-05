"""Scoring: pure helpers, the metric definitions, and the pure-function / byte-identical guarantee."""
from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from samebits import score
from samebits.ledger import Layout, sha256_file
from samebits.score import (EpisodeTrace, ScoreError, all_expected_calls_made, episode_row, error_kind, score_run, score_runs,
                            size_from_model, typed_equal, write_items)

from .test_runner import CONFIG_GGUF, ITEMS, SUCCESS, copy_repo, e2e  # noqa: F401

# docs/CONTRACTS.md §7, in order
CONTRACT_COLUMNS = [
    "run_id", "config_id", "model", "size_b", "runtime", "quant", "tier", "bpw_all",
    "bench", "category", "item_id", "seed",
    "success", "strict_success",
    "needs_tool", "called_tool", "wrong_tool", "hallucinated_tool", "arg_exact",
    "malformed", "malformed_kinds",
    "n_turns", "loop", "recovered",
    "ctx_tokens_max",
    "prefill_tps", "decode_tps", "peak_mem_gb", "proxy_peak_mem_gb", "sim_calls", "sim_cost_usd",
    "trace_first_seq", "trace_last_seq",
]


def call(name="get_weather", args=None, errors=None):
    return {"name": name, "arguments": args if args is not None else {"city": "Pune"}, "raw": "", "format": "xml", "errors": errors or []}


def event(seq, calls=(), strict_ok=True, errors=(), out=5, prompt=100, prompt_ms=10.0, decode_ms=20.0, mem=None):
    return {"seq": seq, "output_ids": list(range(out)), "prompt_tokens": prompt, "prompt_ms": prompt_ms, "decode_ms": decode_ms,
            "peak_memory_gb": mem,
            "diagnostics": {"strict_ok": strict_ok, "errors": list(errors),
                            "calls": [{"name": c["name"], "errors": c["errors"]} for c in calls]},
            "parsed": {"calls": list(calls)}}


def episode(*events) -> EpisodeTrace:
    tr = EpisodeTrace()
    for e in events:
        tr.add(e)
    return tr


def row(res, *events):
    return episode_row({"episode_id": "x", "item_id": "i", "success": True, **res}, episode(*events) if events else None)


# ------------------------------------------------------------------ pure helpers
def test_typed_equal_is_exact_json_equality():
    assert typed_equal(1, 1.0) and typed_equal({"a": [1, "x"]}, {"a": [1.0, "x"]})
    assert not typed_equal(True, 1) and not typed_equal(1, True) and not typed_equal(0, False)
    assert not typed_equal("1", 1) and not typed_equal(None, 0) and typed_equal(None, None)
    assert not typed_equal({"a": 1}, {"a": 1, "b": 2}) and not typed_equal([1, 2], [2, 1])
    assert not typed_equal("Pune", "pune") and not typed_equal([], {})


def test_expected_calls_match_as_a_multiset():
    a, b = {"name": "f", "arguments": {"x": 1}}, {"name": "g", "arguments": {}}
    assert all_expected_calls_made([a, b], [b, a])                                   # order does not matter
    assert not all_expected_calls_made([a, a], [a])                                  # but every expected call needs its own
    assert all_expected_calls_made([a], [b, a, a])                                   # extra calls are not this metric's business
    assert not all_expected_calls_made([a], [{"name": "f", "arguments": {"x": 2}}])
    assert all_expected_calls_made([], [a]) and all_expected_calls_made([{"name": "f", "args": {"x": 1}}], [a])


def test_helpers():
    assert error_kind("type_error:city") == "type_error" and error_kind("bad_json") == "bad_json"
    assert size_from_model("qwen35-4b") == 4.0 and size_from_model("qwen35-1.5b") == 1.5 and size_from_model("mock") is None


# ------------------------------------------------------------------ metric definitions
def test_a_clean_correct_episode():
    r = row({"expected": {"calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]}}, event(0, [call()]), event(1))
    assert r["success"] and r["strict_success"] and r["needs_tool"] and r["called_tool"] and r["arg_exact"]
    assert not r["wrong_tool"] and not r["hallucinated_tool"] and not r["malformed"] and r["malformed_kinds"] == []
    assert (r["n_turns"], r["trace_first_seq"], r["trace_last_seq"], r["ctx_tokens_max"]) == (2, 0, 1, 105)
    assert r["prefill_tps"] == 10000.0 and r["decode_tps"] == 250.0 and r["peak_mem_gb"] is None


def test_without_expected_the_decision_columns_are_null():
    r = row({}, event(0, [call()]))
    assert r["called_tool"] is True
    assert (r["needs_tool"], r["wrong_tool"], r["arg_exact"]) == (None, None, None)
    r2 = row({"expected": {"answer": "42"}}, event(0))
    assert (r2["needs_tool"], r2["wrong_tool"], r2["arg_exact"]) == (None, None, None)


def test_needs_tool_defaults_to_whether_a_call_is_expected_and_can_be_stated():
    assert row({"expected": {"calls": []}}, event(0))["needs_tool"] is False
    assert row({"expected": {"calls": [{"name": "f"}]}}, event(0))["needs_tool"] is True
    assert row({"expected": {"calls": [], "needs_tool": True}}, event(0))["needs_tool"] is True


def test_wrong_tool_hallucinated_tool_and_allowed_extras():
    exp = {"calls": [{"name": "get_weather", "arguments": {"city": "Pune"}}]}
    wrong = row({"expected": exp}, event(0, [call("search_flights", {})]))
    assert wrong["wrong_tool"] and not wrong["hallucinated_tool"] and wrong["arg_exact"] is False
    hallu = row({"expected": exp}, event(0, [call("book_taxi", {}, ["unknown_tool"])], strict_ok=False))
    assert hallu["hallucinated_tool"] and not hallu["wrong_tool"] and hallu["malformed_kinds"] == ["unknown_tool"]
    extra = row({"expected": {**exp, "allowed_tools": ["search_flights"]}}, event(0, [call("search_flights", {}), call()]))
    assert not extra["wrong_tool"] and extra["arg_exact"]
    no_tools = row({}, event(0, [call()], strict_ok=False, errors=["tool_call_without_tools"]))
    assert no_tools["hallucinated_tool"]


def test_calling_a_tool_when_none_is_needed_is_wrong():
    r = row({"expected": {"calls": []}}, event(0, [call()]))
    assert r["needs_tool"] is False and r["called_tool"] and r["wrong_tool"] and r["arg_exact"] is None


def test_malformed_kinds_drop_the_parameter_name_and_ignore_harness_codes():
    c = call("get_weather", {"city": 3}, ["type_error:city", "missing_required:unit"])
    r = row({"success": True}, event(0, [c], strict_ok=False, errors=["unclosed_tool_call", "tool_choice_unenforced"]))
    assert r["malformed"] and r["malformed_kinds"] == ["missing_required", "type_error", "unclosed_tool_call"]
    assert r["strict_success"] is False and r["success"] is True
    only_harness = row({}, event(0, errors=["tool_choice_unenforced"]))
    assert not only_harness["malformed"]
    assert row({"success": False}, event(0))["strict_success"] is False


def test_an_unparseable_call_counts_as_malformed_but_not_as_a_call():
    unparsed = {"name": "", "arguments": {}, "raw": "{bad", "format": "json", "errors": ["bad_json"]}
    r = row({"expected": {"calls": [{"name": "get_weather", "arguments": {}}]}}, event(0, [unparsed], strict_ok=False))
    assert r["malformed_kinds"] == ["bad_json"] and r["called_tool"] is False and r["arg_exact"] is False


def test_loops_need_the_same_call_three_times():
    two = row({}, event(0, [call()]), event(1, [call()]), event(2))
    three = row({}, event(0, [call()]), event(1, [call()]), event(2, [call()]))
    different = row({}, event(0, [call(args={"city": "A"})]), event(1, [call(args={"city": "B"})]), event(2, [call(args={"city": "C"})]))
    assert (two["loop"], three["loop"], different["loop"]) == (False, True, False)


def test_recovery_is_only_defined_when_an_error_was_injected():
    assert row({"expected": {"calls": [], "injected_error": True}, "success": True}, event(0))["recovered"] is True
    assert row({"expected": {"calls": [], "injected_error": True}, "success": False}, event(0))["recovered"] is False
    assert row({"expected": {"calls": []}}, event(0))["recovered"] is None


def test_cost_columns_sum_over_the_episode():
    r = row({"sim_calls": 4, "sim_cost_usd": 0.002},
            event(0, prompt=100, out=10, prompt_ms=10, decode_ms=100, mem=3.5), event(1, prompt=300, out=30, prompt_ms=30, decode_ms=300, mem=4.25))
    assert r["prefill_tps"] == 10000.0 and r["decode_tps"] == 100.0 and r["peak_mem_gb"] == 4.25
    assert r["ctx_tokens_max"] == 330 and (r["sim_calls"], r["sim_cost_usd"]) == (4, 0.002)


def test_an_episode_without_trace_events_is_scored_not_dropped():
    r = row({"success": False})
    assert r["n_turns"] == 0 and r["called_tool"] is False and r["ctx_tokens_max"] is None
    assert r["trace_first_seq"] is None and r["decode_tps"] is None and r["strict_success"] is False


# ------------------------------------------------------------------ the table
def test_the_columns_are_exactly_contract_7(e2e):
    table, _ = score_runs(e2e.layout)
    assert table.schema.names == CONTRACT_COLUMNS
    assert pq.read_schema(e2e.layout.items_parquet).names == CONTRACT_COLUMNS


def test_one_row_per_episode_with_the_expected_values(e2e):
    table, scores = score_runs(e2e.layout)
    rows = table.to_pylist()
    assert len(rows) == 4 * len(ITEMS) and sum(len(s.rows) for s in scores) == len(rows)
    by = {(r["run_id"], r["item_id"]): r for r in rows}
    for rid in e2e.run_ids:
        meta = json.loads((e2e.layout.run_dir(rid) / "run.json").read_text())
        for item in ITEMS:
            r = by[(rid, item["id"])]
            assert (r["config_id"], r["model"], r["size_b"], r["tier"], r["bpw_all"], r["bench"], r["seed"]) == \
                   (meta["config_id"], "qwen35-4b", 4.0, "core", 4.9, "fake", meta["seed"])
            assert r["runtime"] in ("gguf", "mlx") and r["category"] == item["category"] and r["success"] == SUCCESS[item["kind"]]
    one = {r["item_id"]: r for r in rows if r["run_id"] == e2e.run_ids[0]}
    assert one["call-1"]["arg_exact"] is True and one["call-1"]["strict_success"] is True and one["call-1"]["n_turns"] == 2
    assert one["nocall-1"]["needs_tool"] is False and one["nocall-1"]["called_tool"] is False and one["nocall-1"]["arg_exact"] is None
    assert one["wrong-1"]["wrong_tool"] is True and one["hallu-1"]["hallucinated_tool"] is True
    assert one["badjson-1"]["malformed_kinds"] == ["bad_json"] and one["badjson-1"]["called_tool"] is False
    assert one["loop-1"]["loop"] is True and one["loop-1"]["recovered"] is True and one["loop-1"]["n_turns"] == 4
    # canary events are never part of an episode, and seq ranges point into the trace after them
    assert min(r["trace_first_seq"] for r in one.values()) == 6        # the 5 greedy canaries and the sampled one come first


def test_scoring_ignores_unclosed_runs(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "r")
    run_json = layout.run_dir(e2e.run_ids[0]) / "run.json"
    meta = json.loads(run_json.read_text())
    meta["status"] = "running"
    run_json.write_text(json.dumps(meta))
    table, scores = score_runs(layout)
    assert len(scores) == 3 and e2e.run_ids[0] not in {r["run_id"] for r in table.to_pylist()}


def test_an_empty_runs_folder_gives_an_empty_table_with_the_schema(tmp_path):
    out, table = write_items(Layout.at(tmp_path), tmp_path / "data" / "items.parquet")
    assert table.num_rows == 0 and pq.read_schema(out).names == CONTRACT_COLUMNS


# ------------------------------------------------------------------ pure function
def test_rescoring_gives_identical_bytes(e2e, tmp_path):
    a, _ = write_items(e2e.layout, tmp_path / "a.parquet")
    b, _ = write_items(e2e.layout, tmp_path / "b.parquet")
    assert sha256_file(a) == sha256_file(b) == sha256_file(e2e.layout.items_parquet)


def test_deleting_data_and_rescoring_reproduces_the_file(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "r")
    before = sha256_file(layout.items_parquet)
    layout.items_parquet.unlink()
    write_items(layout)
    assert sha256_file(layout.items_parquet) == before


def test_the_result_does_not_depend_on_where_the_repository_lives(e2e, tmp_path):
    elsewhere = copy_repo(e2e.layout, tmp_path / "somewhere" / "else")
    out, _ = write_items(elsewhere, tmp_path / "x.parquet")
    assert sha256_file(out) == sha256_file(e2e.layout.items_parquet)


def test_the_file_records_what_it_was_computed_from(e2e):
    meta = pq.read_metadata(e2e.layout.items_parquet).metadata
    assert meta[b"samebits_score_version"] == b"3" and len(meta[b"samebits_inputs_sha256"]) == 64
    # a different input set gives a different fingerprint
    _, scores = score_runs(e2e.layout)
    assert len({s.trace_last_hash for s in scores}) == 4


# ------------------------------------------------------------------ refusing inconsistent inputs
def test_scoring_refuses_a_changed_artifact_manifest(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "r")
    p = layout.artifact_manifest_path(CONFIG_GGUF)
    p.write_text(p.read_text().replace('"bpw_all": 4.9', '"bpw_all": 3.0'))
    with pytest.raises(ScoreError, match="artifact manifest hash differs"):
        score_runs(layout)


def test_scoring_refuses_a_damaged_trace(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "r")
    (layout.run_dir(e2e.run_ids[0]) / "trace.jsonl.zst").write_bytes(b"garbage")
    with pytest.raises(ScoreError, match="trace chain is invalid"):
        score_runs(layout)


def test_scoring_refuses_missing_or_duplicated_results(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "r")
    d = layout.run_dir(e2e.run_ids[0])
    results = d / "results.jsonl"
    text = results.read_text()
    results.write_text(text + text.splitlines()[0] + "\n")
    with pytest.raises(ScoreError, match="duplicate episode_id"):
        score_run(layout, d)
    results.write_text('{"episode_id": "a"}\n')
    with pytest.raises(ScoreError, match="lacks"):
        score_run(layout, d)
    results.unlink()
    with pytest.raises(ScoreError, match="results.jsonl is missing"):
        score_run(layout, d)


def test_events_without_an_episode_are_counted_not_scored(e2e):
    rs = score_run(e2e.layout, e2e.layout.run_dir(e2e.run_ids[0]))
    assert rs.orphan_events == 0 and rs.episodes_without_results == [] and len(rs.rows) == len(ITEMS)
    assert rs.results_sha256 == sha256_file(e2e.layout.run_dir(e2e.run_ids[0]) / "results.jsonl")


def test_format_families_cover_every_code_the_parser_emits_exactly_once():
    parser_codes = {  # every diagnostic code in toolparse.py (the part before any ':')
        "unclosed_function", "unclosed_parameter", "duplicate_parameter", "empty_tool_call", "bad_json", "json_format",
        "unknown_tool", "unknown_parameter", "type_error", "enum_violation", "missing_required", "unexpected_think",
        "unclosed_think", "missing_tool_call_wrapper", "text_after_tool_call", "text_between_tool_calls",
        "unclosed_tool_call", "tool_call_without_tools"}
    families = score.FORMAT_FAMILIES
    all_codes = [c for codes in families.values() for c in codes]
    assert len(all_codes) == len(set(all_codes)), "a code is in two families"
    assert parser_codes <= set(all_codes), f"no family for {parser_codes - set(all_codes)}"
    src = Path(score.__file__).with_name("toolparse.py").read_text()
    for code in parser_codes:
        assert code in src, f"{code} is not in toolparse.py any more; update this list"


def test_arg_calls_restricts_the_argument_comparison_to_a_subset_of_the_calls():
    lookup = {"name": "get_user", "arguments": {"id": "u1"}}
    write = {"name": "cancel", "arguments": {"id": "r1"}}
    exp = {"calls": [lookup, write], "arg_calls": [write]}
    done = [call("cancel", {"id": "r1"})]                      # the lookup was skipped
    assert row({"expected": exp}, event(0, done))["arg_exact"] is True
    assert row({"expected": {"calls": [lookup, write]}}, event(0, done))["arg_exact"] is False      # default: every call
    assert row({"expected": {**exp, "arg_calls": []}}, event(0, done))["arg_exact"] is None         # nothing to compare: not defined
    assert row({"expected": exp}, event(0, [call("get_user", {"id": "u1"})]))["arg_exact"] is False
    assert row({"expected": exp}, event(0, done))["needs_tool"] is True


def test_a_lookup_the_agent_skips_does_not_break_arg_exact_but_a_skipped_write_does():
    """tau2 (docs/METRICS.md): arg_exact is over the state-changing actions; lookups count for needs_tool / called_tool only."""
    lookup = {"name": "get_reservation_details", "arguments": {"reservation_id": "R1"}}
    cancel = {"name": "cancel_reservation", "arguments": {"reservation_id": "R1"}}
    exp = {"calls": [lookup, cancel], "arg_calls": [cancel], "needs_tool": True, "allowed_tools": ["get_reservation_details"]}
    r = row({"expected": exp}, event(0, [call("cancel_reservation", {"reservation_id": "R1"})]))
    assert (r["needs_tool"], r["called_tool"], r["wrong_tool"], r["arg_exact"]) == (True, True, False, True)
    r = row({"expected": exp}, event(0, [call("cancel_reservation", {"reservation_id": "R2"})]))
    assert r["arg_exact"] is False
    r = row({"expected": exp}, event(0, [call("get_reservation_details", {"reservation_id": "R1"})]))
    assert (r["called_tool"], r["arg_exact"]) == (True, False)                    # looked it up, never cancelled
    only_lookups = {"calls": [lookup], "arg_calls": [], "needs_tool": True, "allowed_tools": []}
    r = row({"expected": only_lookups}, event(0, [call("get_reservation_details", {"reservation_id": "R9"})]))
    assert (r["needs_tool"], r["called_tool"], r["arg_exact"]) == (True, True, None)
