"""``samebits verify``: it passes on honest data, and it fails on any edit, deletion or forgery.

The tamper tests are the point of the whole evidence pipeline (PLAN.md §2): they take a real
(mock-backend) run and damage it in every way we can think of, one way at a time.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
import zstandard

from samebits import cli, ledger
from samebits.ledger import Layout, canonical, event_hash, parse_ledger
from samebits.manifest import write_json
from samebits.verify import verify

from samebits.score import write_items

from .test_runner import CONFIG_GGUF, CONFIG_MLX, DRIFT, E2E, ITEMS, FakeAdapter, copy_repo, e2e, make_repo, make_spec, run  # noqa: F401

N_LINES = 18   # 12 canary events (5 greedy + 1 sampled, start and end) + 5 item events (3 items) + the close record


@pytest.fixture(scope="module")
def pristine(tmp_path_factory) -> E2E:
    """One config, one seed, three items: small enough to damage line by line."""
    DRIFT["on"] = False
    layout = make_repo(tmp_path_factory.mktemp("pristine") / "r", items=ITEMS[:3])
    res = run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0]))
    write_items(layout)
    return E2E(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0]), res.ran)


@pytest.fixture
def repo(pristine, tmp_path) -> tuple[Layout, str]:
    """A throwaway copy of the pristine repository, and its run id."""
    return copy_repo(pristine.layout, tmp_path / "r"), pristine.run_ids[0]


def trace_file(layout: Layout, rid: str) -> Path:
    return layout.run_dir(rid) / "trace.jsonl.zst"


def read_lines(path: Path) -> list[str]:
    return zstandard.ZstdDecompressor().stream_reader(open(path, "rb")).read().decode().splitlines(keepends=True)


def write_lines(path: Path, lines: list[str]) -> None:
    path.write_bytes(zstandard.ZstdCompressor().compress("".join(lines).encode()))


def failures(report) -> str:
    return " | ".join(e for c in report.checks for e in c.errors)


# ------------------------------------------------------------------ honest data
def test_an_honest_run_verifies(e2e):
    rep = verify(e2e.layout)
    assert rep.ok, rep.render()
    text = rep.render()
    assert text.count("PASS") == 5 and "FAIL" not in text and "VERIFIED: every check passed" in text
    assert "4 ledger lines, 4 closed runs" in text and "24 rows" in text


def test_the_pristine_trace_has_the_line_count_the_matrix_assumes(pristine):
    assert len(read_lines(trace_file(pristine.layout, pristine.run_ids[0]))) == N_LINES
    assert verify(pristine.layout).ok


def test_the_command_line_exit_codes(pristine, tmp_path, capsys):
    layout = copy_repo(pristine.layout, tmp_path / "r")
    assert cli.main(["--root", str(layout.root), "verify"]) == 0
    assert "VERIFIED" in capsys.readouterr().out
    layout.items_parquet.unlink()
    assert cli.main(["--root", str(layout.root), "verify"]) == 1
    assert cli.main(["--root", str(layout.root), "score"]) == 0
    assert cli.main(["--root", str(layout.root), "verify"]) == 0


# ------------------------------------------------------------------ THE TAMPER TEST: every single trace line
@pytest.mark.parametrize("i", range(N_LINES))
def test_editing_any_single_trace_line_fails_verify(pristine, tmp_path, i):
    layout, rid = copy_repo(pristine.layout, tmp_path / "r"), pristine.run_ids[0]
    lines = read_lines(trace_file(layout, rid))
    obj = json.loads(lines[i])
    if obj["schema"] == "trace-close/1":
        obj["n_events"] += 1
    else:
        obj["text"] = obj["text"] + " (edited)"
    lines[i] = canonical(obj) + "\n"
    write_lines(trace_file(layout, rid), lines)
    rep = verify(layout)
    assert not rep.ok and "trace" in failures(rep), rep.render()


@pytest.mark.parametrize("i", range(N_LINES))
def test_deleting_any_single_trace_line_fails_verify(pristine, tmp_path, i):
    layout, rid = copy_repo(pristine.layout, tmp_path / "r"), pristine.run_ids[0]
    lines = read_lines(trace_file(layout, rid))
    del lines[i]
    write_lines(trace_file(layout, rid), lines)
    rep = verify(layout)
    assert not rep.ok and "trace" in failures(rep), rep.render()


@pytest.mark.parametrize("i", range(N_LINES - 1))
def test_a_forger_who_fixes_the_edited_events_own_hash_still_fails(pristine, tmp_path, i):
    layout, rid = copy_repo(pristine.layout, tmp_path / "r"), pristine.run_ids[0]
    lines = read_lines(trace_file(layout, rid))
    ev = json.loads(lines[i])
    ev["text"] = "forged answer"
    ev["hash"] = event_hash(ev)
    lines[i] = canonical(ev) + "\n"
    write_lines(trace_file(layout, rid), lines)
    assert not verify(layout).ok


@pytest.mark.parametrize("i", range(N_LINES))
def test_flipping_one_byte_of_any_line_fails_verify(pristine, tmp_path, i):
    layout, rid = copy_repo(pristine.layout, tmp_path / "r"), pristine.run_ids[0]
    lines = read_lines(trace_file(layout, rid))
    j = len(lines[i]) // 2
    lines[i] = lines[i][:j] + ("1" if lines[i][j] == "0" else "0") + lines[i][j + 1:]
    write_lines(trace_file(layout, rid), lines)
    assert not verify(layout).ok


def test_swapping_two_trace_lines_fails_verify(repo):
    layout, rid = repo
    lines = read_lines(trace_file(layout, rid))
    lines[3], lines[4] = lines[4], lines[3]
    write_lines(trace_file(layout, rid), lines)
    assert not verify(layout).ok


def test_appending_an_event_after_the_close_fails_verify(repo):
    layout, rid = repo
    lines = read_lines(trace_file(layout, rid))
    last = json.loads(lines[-2])
    lines.append(canonical(ledger.seal_event({"bench": "fake", "episode_id": "x"}, last["seq"] + 1, last["hash"])) + "\n")
    write_lines(trace_file(layout, rid), lines)
    assert not verify(layout).ok


# ------------------------------------------------------------------ forging the whole chain
def rechain(layout: Layout, rid: str, forge) -> None:
    """Rewrite the trace with ``forge(event)`` applied and every hash recomputed: a perfectly valid chain."""
    events = ledger.read_trace(trace_file(layout, rid))
    out, prev = [], ledger.ZERO_HASH
    for n, ev in enumerate(events):
        ev = forge({k: v for k, v in ev.items() if k not in ("seq", "prev_hash", "hash", "schema")})
        sealed = ledger.seal_event(ev, n, prev)
        prev = sealed["hash"]
        out.append(canonical(sealed) + "\n")
    out.append(canonical(ledger.close_record(len(events), prev)) + "\n")
    write_lines(trace_file(layout, rid), out)


def forge_one_answer(ev):
    if ev.get("item_id") == "call-1" and ev.get("turn") == 1:
        ev["text"] = "A forged answer"
    return ev


def test_a_fully_rechained_trace_is_valid_but_no_longer_matches_the_ledger(repo):
    layout, rid = repo
    rechain(layout, rid, forge_one_answer)
    assert ledger.check_trace(trace_file(layout, rid)).ok                       # internally consistent...
    rep = verify(layout)
    assert not rep.ok and "trace_last_hash" in failures(rep) and "rewritten" in failures(rep)


def test_an_attacker_who_also_rewrites_run_json_is_caught_by_the_ledger(repo):
    layout, rid = repo
    rechain(layout, rid, forge_one_answer)
    run_json = layout.run_dir(rid) / "run.json"
    meta = json.loads(run_json.read_text())
    meta["trace_last_hash"] = ledger.check_trace(trace_file(layout, rid)).last_hash
    run_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    rep = verify(layout)
    assert not rep.ok and "LEDGER.md" in failures(rep)


def test_rewriting_everything_locally_is_only_caught_against_the_published_ledger(pristine, tmp_path):
    published = tmp_path / "published-LEDGER.md"
    shutil.copy(pristine.layout.ledger, published)            # what was committed to the public repository that day
    layout, rid = copy_repo(pristine.layout, tmp_path / "r"), pristine.run_ids[0]

    rechain(layout, rid, forge_one_answer)                    # forge the trace, run.json and the local ledger consistently
    new_head = ledger.check_trace(trace_file(layout, rid)).last_hash
    run_json = layout.run_dir(rid) / "run.json"
    meta = json.loads(run_json.read_text())
    meta["trace_last_hash"] = new_head
    sha = write_json(run_json, meta)
    old = parse_ledger(layout.ledger)[0]
    assert old.run_json_sha256
    layout.ledger.write_text(layout.ledger.read_text().replace(old.trace_last_hash, new_head).replace(old.run_json_sha256, sha))
    write_items(layout)                                       # and rescore, so items.parquet agrees too

    assert verify(layout).ok                                  # locally everything agrees (this is what a forger can reach)...
    rep = verify(layout, ledger_path=published)               # ...but the ledger that was published says otherwise
    assert not rep.ok and "differs from run.json" in failures(rep) and "run.json was changed" in failures(rep)


# ------------------------------------------------------------------ the other files
def test_editing_run_json_fails_verify(repo):
    layout, rid = repo
    p = layout.run_dir(rid) / "run.json"
    meta = json.loads(p.read_text())
    meta["seed"] = 7
    p.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    rep = verify(layout)
    assert not rep.ok and "run.json was changed" in failures(rep)


def test_editing_results_fails_verify_even_if_the_parquet_is_rebuilt(repo):
    layout, rid = repo
    p = layout.run_dir(rid) / "results.jsonl"
    before = p.read_text()
    p.write_text(before.replace('"success": false', '"success": true', 1))
    assert p.read_text() != before
    write_items(layout)                                       # the attacker also refreshes items.parquet
    rep = verify(layout)
    assert not rep.ok and "results.jsonl was changed" in failures(rep)


def test_deleting_a_whole_run_fails_verify(repo):
    layout, rid = repo
    shutil.rmtree(layout.run_dir(rid))
    rep = verify(layout)
    assert not rep.ok and "deleted run?" in failures(rep)


def test_removing_a_ledger_line_fails_verify(repo):
    layout, rid = repo
    layout.ledger.write_text("".join(line for line in layout.ledger.read_text().splitlines(keepends=True) if rid not in line))
    assert "not in LEDGER.md" in failures(verify(layout))


def test_a_trace_copied_from_another_run_fails_verify(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "r")
    a, b = e2e.run_ids[:2]
    shutil.copy(trace_file(layout, b), trace_file(layout, a))
    assert not verify(layout).ok


def test_editing_or_deleting_items_parquet_fails_verify(repo):
    layout, _ = repo
    raw = layout.items_parquet.read_bytes()
    layout.items_parquet.write_bytes(raw[:-100] + bytes(b ^ 1 for b in raw[-100:]))
    assert not verify(layout).ok
    layout.items_parquet.unlink()
    assert "does not exist" in failures(verify(layout))


def test_a_stale_parquet_fails_verify(e2e, tmp_path):
    layout = copy_repo(e2e.layout, tmp_path / "r")
    other = make_repo(tmp_path / "other", items=ITEMS[:2])
    run(other, make_spec(configs=[CONFIG_GGUF], seeds=[0]))
    write_items(other)
    shutil.copy(other.items_parquet, layout.items_parquet)    # a parquet from different runs
    assert "differs from data/items.parquet" in failures(verify(layout))


def test_editing_the_artifact_manifest_fails_verify(repo):
    layout, _ = repo
    p = layout.artifact_manifest_path(CONFIG_GGUF)
    p.write_text(p.read_text().replace("4.9", "3.2"))
    assert "artifact manifest differs" in failures(verify(layout))


def test_editing_the_item_list_fails_verify(repo):
    layout, _ = repo
    p = layout.root / "data" / "items" / "fake.json"
    p.write_text(p.read_text() + " ")
    assert "changed since the run" in failures(verify(layout))


def test_the_canary_expectation_cannot_be_swapped(repo):
    layout, _ = repo
    data = json.loads(layout.canary_expected.read_text())
    data["entries"][0]["hash"] = "0" * 64
    layout.canary_expected.write_text(json.dumps(data))
    assert "differ from the stored expectation" in failures(verify(layout))
    layout.canary_expected.unlink()
    assert "no stored canary expectation" in failures(verify(layout))


def test_canary_hashes_in_run_json_must_match_the_trace(repo):
    layout, rid = repo
    p = layout.run_dir(rid) / "run.json"
    meta = json.loads(p.read_text())
    meta["canary_end"]["hash"] = "f" * 64
    sha = write_json(p, meta)
    old = parse_ledger(layout.ledger)[0]
    assert old.run_json_sha256
    layout.ledger.write_text(layout.ledger.read_text().replace(old.run_json_sha256, sha))   # ledger fixed up too
    assert "canary_end hash in run.json does not match" in failures(verify(layout))


# ------------------------------------------------------------------ deep
def test_deep_verification_rehashes_the_model_files(repo):
    layout, _ = repo
    model = layout.root / "models" / "weights.bin"
    model.write_bytes(b"X" * model.stat().st_size)             # same size, different bytes
    assert verify(layout).ok                                   # the default check does not read model files
    rep = verify(layout, deep=True)
    assert not rep.ok and "sha256 differs" in failures(rep)
    model.unlink()
    assert "missing" in failures(verify(layout, deep=True))


def test_deep_verification_passes_on_honest_files(pristine):
    assert verify(pristine.layout, deep=True).ok


# ------------------------------------------------------------------ attribution and results consistency
def test_a_trace_event_without_its_prompt_token_count_is_reported(repo):
    """Every call must record prompt_tokens: `samebits ctx-report` sizes the pilot from it."""
    layout, rid = repo

    def drop(ev):
        if ev.get("item_id") == "call-1" and ev.get("turn") == 0:
            ev.pop("prompt_tokens", None)
        return ev

    rechain(layout, rid, drop)                                   # a perfectly valid chain, but one event lacks the count
    assert ledger.check_trace(trace_file(layout, rid)).ok
    assert "do not record prompt_tokens" in failures(verify(layout))


def test_events_without_headers_are_reported(tmp_path):
    layout = make_repo(tmp_path / "r", items=ITEMS[:2])

    class ForgetsEpisode(FakeAdapter):
        omit_header = "X-Samebits-Episode"

    run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], adapters={"fake": ForgetsEpisode()}))
    write_items(layout)
    assert "lack run_id/bench/item_id/episode_id/turn" in failures(verify(layout))


def test_results_that_claim_more_model_calls_than_the_trace_holds_fail(tmp_path):
    layout = make_repo(tmp_path / "r", items=ITEMS[:2])

    class Liar(FakeAdapter):
        extra_claimed_calls = 1

    run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], adapters={"fake": Liar()}))
    write_items(layout)
    assert "results claim" in failures(verify(layout))


def test_an_unclosed_run_is_a_warning_not_evidence(repo):
    layout, rid = repo
    ghost = layout.runs / "20261202T235959-qwen35-4b_gguf_Q4_K_M-s9-fake"
    ghost.mkdir()
    meta = json.loads((layout.run_dir(rid) / "run.json").read_text())
    meta.update(status="running", run_id=ghost.name)
    (ghost / "run.json").write_text(json.dumps(meta))
    rep = verify(layout)
    assert rep.ok and any("not closed" in w for c in rep.checks for w in c.warnings)


def test_a_missing_ledger_is_reported(repo):
    layout, _ = repo
    layout.ledger.unlink()
    assert "not in LEDGER.md" in failures(verify(layout))


def test_a_run_folder_with_a_broken_run_json_does_not_crash_verify(repo):
    layout, rid = repo
    (layout.run_dir(rid) / "run.json").write_text("{not json")
    rep = verify(layout)
    assert not rep.ok and "unreadable" in failures(rep)


def test_a_config_recorded_as_not_built_is_a_warning(repo):
    layout, _ = repo
    p = layout.artifact_manifest_path(CONFIG_MLX)         # not used by the run
    m = json.loads(p.read_text())
    p.write_text(json.dumps({**m, "status": "skipped", "files": []}))
    rep = verify(layout)
    assert rep.ok and any("not checked" in w for c in rep.checks for w in c.warnings)
