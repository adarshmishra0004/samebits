"""Hash chain, trace files, LEDGER.md, and the proxy's trace writing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import pytest
import zstandard
from fastapi.testclient import TestClient

from samebits import ledger
from samebits.backends.mock import MockBackend
from samebits.chat import ChatRenderer
from samebits.fixtures import TOOLS
from samebits.ledger import (CLOSE_SCHEMA, TRACE_SCHEMA, ZERO_HASH, LedgerEntry, TraceError, append_ledger, canonical,
                             check_trace, event_hash, parse_ledger, read_trace, seal_event)
from samebits.proxy import ProxyConfig, TraceWriter, create_app, trace_context

CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPune\n</parameter>\n</function>\n</tool_call>"


# ------------------------------------------------------------------ helpers
def make_trace(path: Path, n: int = 4) -> Path:
    """A closed trace of ``n`` events; returns the .zst path."""
    w = TraceWriter(path)
    for i in range(n):
        w.write({"bench": "fake", "item_id": f"i{i}", "episode_id": f"fake:i{i}:s0", "turn": 0, "text": f"hello {i} é",
                 "output_ids": [i, i + 1]})
    w.close()
    return ledger.zst_path(path)


def lines_of(zst: Path) -> list[str]:
    return zstandard.ZstdDecompressor().stream_reader(open(zst, "rb")).read().decode().splitlines(keepends=True)


def write_lines(zst: Path, lines: list[str]) -> None:
    zst.write_bytes(zstandard.ZstdCompressor().compress("".join(lines).encode()))


# ------------------------------------------------------------------ hashing
def test_canonical_json_is_sorted_compact_and_utf8():
    assert canonical({"b": 1, "a": [1, {"d": 2, "c": 3}]}) == '{"a":[1,{"c":3,"d":2}],"b":1}'
    assert canonical({"t": "é→"}) == '{"t":"é→"}'
    with pytest.raises(ValueError):
        canonical({"x": float("nan")})


def test_event_hash_matches_an_independent_computation():
    ev = {"b": 2, "a": "x", "hash": "ignored"}
    assert event_hash(ev) == hashlib.sha256(b'{"a":"x","b":2}').hexdigest()


def test_seal_event_fills_the_chain_fields():
    first = seal_event({"x": 1}, 0, ZERO_HASH)
    second = seal_event({"x": 2}, 1, first["hash"])
    assert first["schema"] == TRACE_SCHEMA and first["seq"] == 0 and first["prev_hash"] == "0" * 64
    assert second["prev_hash"] == first["hash"] and second["hash"] == event_hash(second) != first["hash"]


def test_non_finite_numbers_are_stored_as_strings():
    ev = seal_event({"logprob": float("-inf"), "nested": [float("nan"), {"p": float("inf")}]}, 0, ZERO_HASH)
    assert ev["logprob"] == "-inf" and ev["nested"][0] == "nan" and ev["nested"][1]["p"] == "inf"
    json.loads(canonical(ev), parse_constant=lambda c: pytest.fail(f"non-standard JSON constant {c}"))


# ------------------------------------------------------------------ writing and reading
def test_closed_trace_is_compressed_and_valid(tmp_path):
    zst = make_trace(tmp_path / "trace.jsonl")
    assert zst.name == "trace.jsonl.zst" and not (tmp_path / "trace.jsonl").exists()
    rep = check_trace(zst)
    assert rep.ok and rep.closed and rep.n_events == 4 and rep.close_last_hash == rep.last_hash
    events = read_trace(zst)
    assert [e["seq"] for e in events] == [0, 1, 2, 3]
    assert events[0]["prev_hash"] == ZERO_HASH and events[1]["prev_hash"] == events[0]["hash"]
    close = json.loads(lines_of(zst)[-1])
    assert close == {"schema": CLOSE_SCHEMA, "n_events": 4, "last_hash": events[-1]["hash"]}


def test_every_line_is_canonical_json(tmp_path):
    for line in lines_of(make_trace(tmp_path / "t.jsonl")):
        assert line.endswith("\n") and canonical(json.loads(line)) + "\n" == line


def test_close_is_idempotent_and_blocks_writes(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    w.write({"a": 1})
    first = w.close()
    assert w.close() == first and first["closed"] and first["n_events"] == 1
    with pytest.raises(TraceError, match="closed"):
        w.write({"a": 2})


def test_empty_trace_closes_cleanly(tmp_path):
    w = TraceWriter(tmp_path / "t.jsonl")
    info = w.close()
    assert info["n_events"] == 0 and info["last_hash"] == ZERO_HASH
    assert check_trace(ledger.zst_path(tmp_path / "t.jsonl")).ok


def test_a_closed_trace_cannot_be_reopened(tmp_path):
    make_trace(tmp_path / "t.jsonl")
    with pytest.raises(TraceError, match="already closed"):
        TraceWriter(tmp_path / "t.jsonl")


def test_a_restarted_writer_continues_the_chain(tmp_path):
    path = tmp_path / "t.jsonl"
    w = TraceWriter(path)
    w.write({"a": 1})
    w.write({"a": 2})
    w._fh.close()                                   # the process died here: no close record
    w2 = TraceWriter(path)
    assert (w2.n_events, w2.last_hash) == (2, w.last_hash)
    w2.write({"a": 3})
    w2.close()
    rep = check_trace(ledger.zst_path(path))
    assert rep.ok and rep.n_events == 3


def test_a_damaged_open_trace_is_not_resumed(tmp_path):
    path = tmp_path / "t.jsonl"
    w = TraceWriter(path)
    w.write({"a": 1})
    w.write({"a": 2})
    w._fh.close()
    path.write_text(path.read_text().replace('"a":1', '"a":9'))
    with pytest.raises(TraceError, match="damaged"):
        TraceWriter(path)


def test_events_written_from_many_threads_keep_one_chain(tmp_path):
    import concurrent.futures as cf

    w = TraceWriter(tmp_path / "t.jsonl")
    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: w.write({"i": i}), range(200)))
    w.close()
    rep = check_trace(ledger.zst_path(tmp_path / "t.jsonl"))
    assert rep.ok and rep.n_events == 200


# ------------------------------------------------------------------ tamper matrix (file level)
@pytest.fixture
def trace(tmp_path) -> Path:
    return make_trace(tmp_path / "t.jsonl", n=4)


def n_lines(zst: Path) -> int:
    return len(lines_of(zst))


@pytest.mark.parametrize("i", range(5))   # 4 events + the close record
def test_editing_any_line_is_detected(trace, i):
    lines = lines_of(trace)
    lines[i] = lines[i].replace("0", "1", 1) if "0" in lines[i] else lines[i].replace("a", "b", 1)
    assert lines[i] != lines_of(trace)[i]
    write_lines(trace, lines)
    assert not check_trace(trace).ok


@pytest.mark.parametrize("i", range(5))
def test_deleting_any_line_is_detected(trace, i):
    lines = lines_of(trace)
    del lines[i]
    write_lines(trace, lines)
    assert not check_trace(trace).ok


@pytest.mark.parametrize("i", range(4))
def test_editing_an_event_and_fixing_its_own_hash_is_detected(trace, i):
    lines = lines_of(trace)
    ev = json.loads(lines[i])
    ev["text"] = "forged"
    ev["hash"] = event_hash(ev)
    lines[i] = canonical(ev) + "\n"
    write_lines(trace, lines)
    rep = check_trace(trace)
    assert not rep.ok                                  # the next line (or the close record) points at the old hash


def test_inserting_a_line_is_detected(trace):
    lines = lines_of(trace)
    forged = seal_event({"text": "extra"}, 2, json.loads(lines[1])["hash"])
    write_lines(trace, lines[:2] + [canonical(forged) + "\n"] + lines[2:])
    assert not check_trace(trace).ok


def test_reordering_lines_is_detected(trace):
    lines = lines_of(trace)
    lines[1], lines[2] = lines[2], lines[1]
    write_lines(trace, lines)
    assert not check_trace(trace).ok


def test_dropping_the_close_record_is_detected(trace):
    write_lines(trace, lines_of(trace)[:-1])
    rep = check_trace(trace)
    assert not rep.ok and any("no close record" in e for e in rep.errors)


def test_appending_after_the_close_record_is_detected(trace):
    lines = lines_of(trace)
    extra = seal_event({"text": "late"}, 4, json.loads(lines[-2])["hash"])
    write_lines(trace, lines + [canonical(extra) + "\n"])
    rep = check_trace(trace)
    assert not rep.ok and any("after the close record" in e for e in rep.errors)


def test_reformatting_a_line_without_changing_its_content_is_detected(trace):
    lines = lines_of(trace)
    lines[1] = json.dumps(json.loads(lines[1]), indent=1) .replace("\n", " ") + "\n"
    write_lines(trace, lines)
    rep = check_trace(trace)
    assert not rep.ok and any("not canonical" in e for e in rep.errors)


def test_a_torn_last_line_a_corrupt_file_and_a_missing_file_are_reported(trace, tmp_path):
    raw = zstandard.ZstdDecompressor().stream_reader(open(trace, "rb")).read()
    trace.write_bytes(zstandard.ZstdCompressor().compress(raw[:-20]))
    assert not check_trace(trace).ok
    trace.write_bytes(b"this is not zstd")
    assert not check_trace(trace).ok
    assert not check_trace(tmp_path / "nope.jsonl.zst").ok
    with pytest.raises(TraceError):
        read_trace(trace)


def test_rechaining_a_forged_trace_still_changes_the_head(tmp_path):
    """An attacker who recomputes every hash gets a valid file, but not the published chain head."""
    original = make_trace(tmp_path / "a.jsonl")
    head = check_trace(original).last_hash
    forged_path = tmp_path / "b.jsonl"
    w = TraceWriter(forged_path)
    for i in range(4):
        w.write({"bench": "fake", "item_id": f"i{i}", "episode_id": f"fake:i{i}:s0", "turn": 0,
                 "text": "FORGED" if i == 1 else f"hello {i} é", "output_ids": [i, i + 1]})
    w.close()
    rep = check_trace(ledger.zst_path(forged_path))
    assert rep.ok and rep.last_hash != head


# ------------------------------------------------------------------ layout and LEDGER.md
def test_ledger_roundtrip_and_header(tmp_path):
    p = tmp_path / "LEDGER.md"
    a = LedgerEntry("r1", "a" * 64, "2026-12-02", 22, "b" * 64, "c" * 64)
    b = LedgerEntry("r2", "d" * 64, "2026-12-03")
    append_ledger(p, a)
    append_ledger(p, b)
    assert p.read_text().count("| run_id |") == 1
    assert parse_ledger(p) == [a, b]
    with pytest.raises(ValueError, match="already in"):
        append_ledger(p, a)


def test_ledger_ignores_prose_and_rejects_malformed_rows(tmp_path):
    p = tmp_path / "LEDGER.md"
    p.write_text("# notes\n\ntext | with a pipe\n| run_id | trace_last_hash | date |\n|---|---|---|\n| r1 | h | 2026-12-02 |\n")
    assert parse_ledger(p) == [LedgerEntry("r1", "h", "2026-12-02")]
    p.write_text("| r1 | only two |\n")
    with pytest.raises(ValueError, match="expected at least"):
        parse_ledger(p)
    assert parse_ledger(tmp_path / "missing.md") == []


def test_layout_lists_only_real_runs(tmp_path):
    lay = ledger.Layout.at(tmp_path)
    for name in ("runs/r1", "runs/r2", "runs/_old", "runs/.hidden", "runs/not-a-run"):
        (tmp_path / name).mkdir(parents=True)
    for name in ("r1", "r2", "_old", ".hidden"):
        (tmp_path / "runs" / name / "run.json").write_text("{}")
    (tmp_path / "runs" / "r1" / "attempts" / "1").mkdir(parents=True)
    assert [d.name for d in lay.run_dirs()] == ["r1", "r2"]
    assert lay.artifact_manifest_path("qwen35-4b/gguf/Q4_K_M") == tmp_path / "artifacts/qwen35-4b/gguf-Q4_K_M.manifest.json"
    with pytest.raises(ValueError):
        ledger.split_config_id("qwen35-4b/gguf")


# ------------------------------------------------------------------ the proxy writes the chain
def make_client(fake_tokenizer, tmp_path, responder: Callable[[str], str] = lambda p: CALL, **cfg):
    config = ProxyConfig(config_id="test/mock", trace_path=str(tmp_path / "trace.jsonl"), **cfg)
    app = create_app(MockBackend(fake_tokenizer, responder), ChatRenderer(fake_tokenizer), config)
    return TestClient(app), app


HEADERS = {"X-Samebits-Run": "run-1", "X-Samebits-Bench": "bfcl", "X-Samebits-Item": "simple_3",
           "X-Samebits-Episode": "bfcl:simple_3:s1", "X-Samebits-Turn": "2"}


def ask(client, headers=None):
    return client.post("/v1/chat/completions", headers=headers or {}, json={
        "model": "x", "messages": [{"role": "user", "content": "weather in Pune?"}], "tools": TOOLS})


def test_proxy_copies_the_headers_into_a_chained_trace(fake_tokenizer, tmp_path):
    client, _ = make_client(fake_tokenizer, tmp_path)
    assert ask(client, HEADERS).status_code == 200
    assert ask(client, {**HEADERS, "X-Samebits-Turn": "3"}).status_code == 200
    info = client.post("/samebits/trace/close").json()
    assert info["closed"] and info["n_events"] == 2 and info["path"].endswith("trace.jsonl.zst")
    events = read_trace(ledger.zst_path(tmp_path / "trace.jsonl"))
    e = events[0]
    assert (e["schema"], e["run_id"], e["bench"], e["item_id"], e["episode_id"], e["turn"], e["seq"]) == \
           ("trace/2", "run-1", "bfcl", "simple_3", "bfcl:simple_3:s1", 2, 0)
    assert events[1]["turn"] == 3 and events[1]["prev_hash"] == e["hash"] and e["prev_hash"] == ZERO_HASH
    for key in ("config", "prompt_sha256", "output_ids", "text", "parsed", "diagnostics", "sampling", "decode_ms"):
        assert key in e  # everything the proxy wrote before is still there


def test_missing_or_unusable_headers_are_null_not_guessed(fake_tokenizer, tmp_path):
    client, _ = make_client(fake_tokenizer, tmp_path)
    ask(client)
    ask(client, {"X-Samebits-Turn": "two", "X-Samebits-Run": "r"})
    client.post("/samebits/trace/close")
    a, b = read_trace(ledger.zst_path(tmp_path / "trace.jsonl"))
    assert all(a[k] is None for k in ("run_id", "bench", "item_id", "episode_id", "turn"))
    assert b["turn"] is None and b["run_id"] == "r" and b["bench"] is None
    assert trace_context({}) == {"run_id": None, "bench": None, "item_id": None, "episode_id": None, "turn": None}


def test_requests_after_the_close_are_refused_untraced(fake_tokenizer, tmp_path):
    client, app = make_client(fake_tokenizer, tmp_path)
    ask(client, HEADERS)
    assert client.get("/samebits/trace").json()["closed"] is False
    client.post("/samebits/trace/close")
    r = ask(client, HEADERS)
    assert r.status_code == 409 and "closed" in r.json()["error"]["message"]
    assert read_trace(ledger.zst_path(tmp_path / "trace.jsonl")).__len__() == 1


def test_shutting_the_proxy_down_seals_the_trace(fake_tokenizer, tmp_path):
    config = ProxyConfig(config_id="test/mock", trace_path=str(tmp_path / "trace.jsonl"))
    app = create_app(MockBackend(fake_tokenizer, lambda p: "ok"), ChatRenderer(fake_tokenizer), config)
    with TestClient(app) as client:          # entering the context runs startup, leaving it runs shutdown
        ask(client, HEADERS)
    rep = check_trace(ledger.zst_path(tmp_path / "trace.jsonl"))
    assert rep.ok and rep.n_events == 1


def test_a_proxy_without_a_trace_still_works(fake_tokenizer):
    app = create_app(MockBackend(fake_tokenizer, lambda p: "ok"), ChatRenderer(fake_tokenizer), ProxyConfig(config_id="x"))
    client = TestClient(app)
    assert ask(client, HEADERS).status_code == 200
    assert client.post("/samebits/trace/close").status_code == 409
    assert client.get("/samebits/trace").json()["closed"] is None
