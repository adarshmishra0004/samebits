"""Infrastructure failures are never scored as model failures (CLAUDE.md rule 5, brief item 3).

Every failure path of the shared plumbing: how an exception is classified, how an adapter maps it to exit code 75,
how the proxy client reports it, and that the runner retries (and logs) a subprocess adapter's exit 75 without ever
closing or ledgering the failed attempt. The BFCL and tau2 failure paths are in tests/test_bench_bfcl.py and
tests/test_bench_tau2_integration.py (they need .venv-bench).
"""
from __future__ import annotations

import json
import sys
import textwrap

import httpx
import pytest

from samebits import gemini
from samebits.bench import statecarry as sc
from samebits.bench.common import ProxyBadRequest, ProxyClient, ProxyError, ProxyUnavailable
from samebits.errors import (EX_FATAL, EX_TEMPFAIL, BatchStop, HarnessAbort, InfrastructureAbort, InfrastructureError,
                             exit_code_for, is_fatal_exception, is_infrastructure_exception, run_adapter_main)
from samebits.ledger import parse_ledger
from samebits.runner import BatchAborted, InProcessLauncher, RunSpec, SubprocessAdapter, run_batch

from .test_runner import CONFIG_GGUF, app_factory, make_repo

INFRA = [
    InfrastructureError("x"), InfrastructureAbort("x"), TimeoutError("t"), ConnectionError("c"), MemoryError(),
    httpx.ConnectError("refused"), httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("dropped"),
    gemini.GeminiError("g"), gemini.GeminiHTTPError(503, "unavailable"),
    gemini.KeyNotFound("no key"), ProxyUnavailable("down"),
]
FATAL = [gemini.BudgetExceeded("refused: phase 'pilot' cap $2.0000"), BatchStop("stop")]
NOT_INFRA = [ValueError("bug"), KeyError("k"), RuntimeError("template"), ProxyBadRequest("400"), ProxyError("?"), HarnessAbort("h"),
             AssertionError("a")]


@pytest.mark.parametrize("exc", INFRA, ids=lambda e: type(e).__name__)
def test_infrastructure_exceptions_are_recognised(exc):
    assert is_infrastructure_exception(exc) and exit_code_for(exc) == EX_TEMPFAIL == 75


@pytest.mark.parametrize("exc", FATAL, ids=lambda e: type(e).__name__)
def test_a_refused_budget_is_fatal_not_infrastructure(exc):
    """BudgetExceeded must NOT be retried: its own exit code (76), never 75."""
    assert is_fatal_exception(exc) and not is_infrastructure_exception(exc) and exit_code_for(exc) == EX_FATAL == 76
    assert not is_fatal_exception(gemini.GeminiError("a network error")) and not is_fatal_exception(ValueError("x"))


def test_a_budget_refusal_wrapped_by_a_library_is_still_fatal():
    try:
        try:
            raise gemini.BudgetExceeded("cap")
        except gemini.BudgetExceeded as e:
            raise RuntimeError("tau2: the user simulator failed") from e
    except RuntimeError as wrapped:
        assert is_fatal_exception(wrapped) and not is_infrastructure_exception(wrapped)


@pytest.mark.parametrize("exc", NOT_INFRA, ids=lambda e: type(e).__name__)
def test_bugs_and_model_side_errors_are_not_infrastructure(exc):
    assert not is_infrastructure_exception(exc) and exit_code_for(exc) == 1


def test_a_library_that_wraps_a_lost_connection_is_still_infrastructure():
    try:
        try:
            raise httpx.ConnectError("refused")
        except httpx.ConnectError as e:
            raise RuntimeError("tau2: the agent failed") from e
    except RuntimeError as wrapped:
        assert is_infrastructure_exception(wrapped)


@pytest.mark.parametrize("exc, code, label", [
    (InfrastructureError("x"), 75, "INFRASTRUCTURE FAILURE"), (InfrastructureAbort("x"), 75, "INFRASTRUCTURE FAILURE"),
    (httpx.ConnectError("c"), 75, "INFRASTRUCTURE FAILURE"), (gemini.GeminiHTTPError(503, "down"), 75, "INFRASTRUCTURE FAILURE"),
    (gemini.BudgetExceeded("refused: phase 'pilot' cap $2.0000"), 76, "FATAL, STOP THE BATCH"),
    (BatchStop("cap"), 76, "FATAL, STOP THE BATCH"), (HarnessAbort("template"), 1, "HARNESS ERROR")])
def test_run_adapter_main_maps_failures_to_exit_codes(exc, code, label, capsys):
    def main():
        raise exc

    with pytest.raises(SystemExit) as e:
        run_adapter_main(main)
    assert e.value.code == code
    assert label in capsys.readouterr().err


def test_a_bug_is_not_swallowed_into_an_exit_code():
    with pytest.raises(ValueError, match="bug"):
        run_adapter_main(lambda: (_ for _ in ()).throw(ValueError("bug")))


# ------------------------------------------------------------------ the proxy client
def ok():
    return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})


@pytest.mark.parametrize("status, klass, calls", [(503, ProxyUnavailable, 3), (502, ProxyUnavailable, 3), (504, ProxyUnavailable, 3),
                                                   (500, ProxyUnavailable, 1), (400, ProxyBadRequest, 1), (404, ProxyBadRequest, 1)])
def test_proxy_status_codes(status, klass, calls):
    n = []
    proxy = ProxyClient("http://x", retry_sleep=0, transport=httpx.MockTransport(lambda r: n.append(1) or httpx.Response(status, text="x")))
    with pytest.raises(klass) as e:
        proxy.chat({"messages": []})
    assert len(n) == calls                              # 5xx gateway errors are retried twice, a 500 and a 4xx never
    assert isinstance(e.value, InfrastructureError) == (klass is ProxyUnavailable)


def test_a_dead_connection_is_unavailable_after_the_retries():
    def boom(request):
        raise httpx.ConnectError("refused")

    proxy = ProxyClient("http://x", retry_sleep=0, transport=httpx.MockTransport(boom))
    with pytest.raises(ProxyUnavailable):
        proxy.chat({"messages": []})


# ------------------------------------------------------------------ the StateCarry adapter, as the runner calls it
def tiny_items(tmp_path):
    ds = sc.load_dataset()
    p = tmp_path / "items.json"
    p.write_text(json.dumps({"items": [{"id": t["id"]} for t in ds["tasks"][:2]]}))
    return p


def test_statecarry_cli_exits_75_when_the_proxy_is_gone(tmp_path, monkeypatch):
    monkeypatch.setattr("samebits.bench.common.time.sleep", lambda s: None)
    out = tmp_path / "run"
    argv = ["run", "--endpoint", "http://127.0.0.1:9/v1", "--items", str(tiny_items(tmp_path)), "--seed", "0",
            "--run-id", "R", "--out-dir", str(out)]
    with pytest.raises(SystemExit) as e:
        run_adapter_main(lambda: sc.main(argv))
    assert e.value.code == 75
    assert not (out / "results.jsonl").exists()          # nothing was scored


def test_statecarry_cli_refused_request_is_a_bug_not_a_failure(tmp_path, monkeypatch):
    class Refusing(ProxyClient):
        def __init__(self, base_url, **kw):
            super().__init__(base_url, transport=httpx.MockTransport(lambda r: httpx.Response(400, text="context_length_exceeded")))

    monkeypatch.setattr(sc, "ProxyClient", Refusing)
    argv = ["run", "--endpoint", "http://x/v1", "--items", str(tiny_items(tmp_path)), "--seed", "0", "--run-id", "R",
            "--out-dir", str(tmp_path / "run")]
    with pytest.raises(ProxyBadRequest):
        run_adapter_main(lambda: sc.main(argv))
    assert not (tmp_path / "run" / "results.jsonl").exists()


def test_a_last_stdout_line_that_is_not_json_is_an_error(tmp_path):
    script = tmp_path / "a.py"
    script.write_text("print('progress...')\nprint('done')\n")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(RuntimeError, match="one JSON object"):
        SubprocessAdapter([sys.executable, str(script)], tmp_path / "i.json", tmp_path).run("http://x/v1", [], 0, "rid", out)


def test_the_runner_gets_exactly_the_items_of_the_run_in_items_json(tmp_path):
    script = tmp_path / "a.py"
    script.write_text(textwrap.dedent("""
        import argparse, json
        ap = argparse.ArgumentParser()
        for f in ("--endpoint", "--items", "--seed", "--run-id", "--out-dir"):
            ap.add_argument(f)
        a = ap.parse_args()
        items = json.load(open(a.items))["items"]
        print(json.dumps({"n_items": len(items), "ids": [i["id"] for i in items]}))
    """))
    out = tmp_path / "out"
    out.mkdir()
    res = SubprocessAdapter([sys.executable, str(script)], tmp_path / "unused.json", tmp_path).run(
        "http://x/v1", [{"id": "a"}, {"id": "b"}], 0, "rid", out)
    assert res == {"n_items": 2, "ids": ["a", "b"]}


# ------------------------------------------------------------------ the runner retries exit 75 and ledgers only the good run
ADAPTER_SCRIPT = textwrap.dedent("""
    import argparse, json, pathlib, sys
    ap = argparse.ArgumentParser()
    for f in ("--endpoint", "--items", "--seed", "--run-id", "--out-dir"):
        ap.add_argument(f)
    a = ap.parse_args()
    marker = pathlib.Path(a.out_dir).parent / "attempts_seen.txt"
    n = len(marker.read_text().split()) if marker.exists() else 0
    marker.write_text(marker.read_text() + "x " if marker.exists() else "x ")
    mode = pathlib.Path(__file__).with_name("mode.txt").read_text().strip()
    if mode == "fail_once" and n == 0 or mode == "always_fail":
        print("INFRASTRUCTURE FAILURE: the model server crashed", file=sys.stderr)
        sys.exit(75)
    (pathlib.Path(a.out_dir) / "results.jsonl").write_text("")
    print(json.dumps({"simulator": None}))
""")


def subprocess_spec(tmp_path, mode):
    layout = make_repo(tmp_path / "r")
    script = layout.root / "adapter.py"
    script.write_text(ADAPTER_SCRIPT)
    (layout.root / "mode.txt").write_text(mode)
    spec = RunSpec(configs=[CONFIG_GGUF], benches=["fake"], seeds=[0], items={"fake": "data/items/fake.json"},
                   adapters={"fake": {"cmd": [sys.executable, str(script)]}}, require_ac_power=False, caffeinate=False,
                   max_retries=1, sampling={"mode": "override", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                                            "max_tokens": 256})
    return layout, spec


def test_exit_75_from_a_subprocess_adapter_is_retried_logged_and_the_failed_attempt_is_never_ledgered(tmp_path):
    layout, spec = subprocess_spec(tmp_path, "fail_once")
    res = run_batch(spec, layout, InProcessLauncher(app_factory), log=lambda *_: None)
    assert len(res.ran) == 1 and res.retries == 1
    run_dir = layout.run_dir(res.ran[0])
    meta = json.loads((run_dir / "run.json").read_text())
    assert meta["status"] == "closed" and len(meta["retries"]) == 1 and "75" in meta["retries"][0]["reason"]
    assert (run_dir / "attempts" / "1").is_dir()                     # the failed attempt is kept, as evidence, not deleted
    assert [e.run_id for e in parse_ledger(layout.ledger)] == [res.ran[0]]    # one ledger line: the good run only


def test_an_adapter_that_keeps_failing_aborts_the_batch_and_nothing_is_closed_or_ledgered(tmp_path):
    layout, spec = subprocess_spec(tmp_path, "always_fail")
    with pytest.raises(BatchAborted, match="infrastructure failed 2 times"):
        run_batch(spec, layout, InProcessLauncher(app_factory), log=lambda *_: None)
    assert not layout.ledger.exists() or parse_ledger(layout.ledger) == []
    for d in layout.run_dirs():
        assert json.loads((d / "run.json").read_text())["status"] != "closed"


# ------------------------------------------------------------------ a refused budget stops the whole batch at once
FATAL_SCRIPT = textwrap.dedent("""
    import argparse, pathlib, sys
    ap = argparse.ArgumentParser()
    for f in ("--endpoint", "--items", "--seed", "--run-id", "--out-dir"):
        ap.add_argument(f)
    a = ap.parse_args()
    marker = pathlib.Path(a.out_dir).parent / "starts.txt"
    marker.write_text((marker.read_text() if marker.exists() else "") + a.run_id + chr(10))
    print("FATAL, STOP THE BATCH: BudgetExceeded: refused: phase 'pilot' cap $2.0000; spent $1.9990 + worst case $0.0120 would cross it",
          file=sys.stderr)
    sys.exit(76)
""")


def fatal_batch(tmp_path):
    layout = make_repo(tmp_path / "r")
    script = layout.root / "adapter.py"
    script.write_text(FATAL_SCRIPT)
    spec = RunSpec(configs=[CONFIG_GGUF, "qwen35-4b/mlx/4bit-gs64"], benches=["fake"], seeds=[0, 1], items={"fake": "data/items/fake.json"},
                   adapters={"fake": {"cmd": [sys.executable, str(script)]}}, require_ac_power=False, caffeinate=False, max_retries=5,
                   sampling={"mode": "override", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 256})
    return layout, spec


def test_exit_76_stops_the_whole_batch_without_a_retry_a_ledger_line_or_a_next_cell(tmp_path):
    layout, spec = fatal_batch(tmp_path)
    with pytest.raises(BatchAborted, match=r"stopped the batch \(exit 76\).*cap \$2\.0000"):
        run_batch(spec, layout, InProcessLauncher(app_factory), log=lambda *_: None)
    starts = (layout.runs / "starts.txt").read_text().split()
    assert len(starts) == 1                                      # one attempt: not retried (max_retries was 5), no second cell
    assert not layout.ledger.exists() or parse_ledger(layout.ledger) == []
    [d] = layout.run_dirs()
    meta = json.loads((d / "run.json").read_text())
    assert meta["status"] == "aborted" and "cap $2.0000" in meta["error"] and not (d / "attempts").exists()


def test_the_cli_reports_the_cap_and_exits_3(tmp_path, capsys):
    from samebits import cli

    layout, spec = fatal_batch(tmp_path)
    spec_path = layout.root / "spec.yaml"
    import yaml as _yaml

    spec_path.write_text(_yaml.safe_dump({**{k: v for k, v in spec.__dict__.items() if k in ("configs", "benches", "seeds", "items", "adapters", "sampling")},
                                          "require_ac_power": False, "caffeinate": False}))
    import os as _os

    _os.environ["SAMEBITS_ROOT"] = str(layout.root)
    try:
        code = cli.main(["--root", str(layout.root), "run", str(spec_path), "--mock"])
    finally:
        _os.environ.pop("SAMEBITS_ROOT", None)
    assert code == 3
    err = capsys.readouterr().err
    assert "BATCH ABORTED" in err and "cap $2.0000" in err
