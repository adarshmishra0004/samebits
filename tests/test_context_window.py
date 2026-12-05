"""Deviation 2026-12-05 (PREREGISTRATION §8, Decision 15): one registered window per growing benchmark, held by the
proxy for every config; crossing it ends the conversation as the model's failure, never the batch."""
import httpx
import pytest

from samebits.bench.common import ProxyBadRequest, ProxyClient
from samebits.errors import CONTEXT_WINDOW_EXCEEDED, ContextWindowExceeded, HarnessAbort, is_infrastructure_exception
from samebits.proxy import parse_windows
from samebits.runner import growing_windows, proxy_args

from .test_proxy_mock import CALL, chat, make


def headers(bench):
    return {"x-samebits-run": "R", "x-samebits-bench": bench, "x-samebits-item": "i", "x-samebits-episode": f"{bench}:i:s0",
            "x-samebits-turn": "1"}


def test_the_proxy_refuses_a_request_that_crosses_the_window_without_generating(fake_tokenizer, tmp_path):
    client, backend, _ = make(fake_tokenizer, lambda p: CALL, tmp_path, windows={"bfcl": 100})   # max_tokens 2048 > 100
    r = client.post("/v1/chat/completions", headers=headers("bfcl"),
                    json={"model": "x", "messages": [{"role": "user", "content": "weather in Pune?"}]})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == CONTEXT_WINDOW_EXCEEDED and err["message"].startswith(CONTEXT_WINDOW_EXCEEDED)
    assert "registered bfcl window of 100" in err["message"]
    assert backend.calls == []                                   # nothing was generated or traced


def test_the_window_applies_only_to_its_benchmark(fake_tokenizer, tmp_path):
    client, backend, _ = make(fake_tokenizer, lambda p: CALL, tmp_path, windows={"bfcl": 100})
    r = client.post("/v1/chat/completions", headers=headers("statecarry"),
                    json={"model": "x", "messages": [{"role": "user", "content": "weather in Pune?"}]})
    assert r.status_code == 200 and len(backend.calls) == 1


def test_a_prompt_inside_the_window_runs(fake_tokenizer, tmp_path):
    client, backend, _ = make(fake_tokenizer, lambda p: CALL, tmp_path, windows={"bfcl": 65536})
    r = client.post("/v1/chat/completions", headers=headers("bfcl"),
                    json={"model": "x", "messages": [{"role": "user", "content": "weather in Pune?"}]})
    assert r.status_code == 200


def test_every_config_gets_the_same_windows_whatever_its_server_ctx():
    cfg = {"ctx": {"bfcl": 65536, "tau2": 65536}, "health_timeout_s": 900}
    assert growing_windows(cfg) == {"bfcl": 65536, "tau2": 65536}
    assert growing_windows({"ctx": 32768}) == {}
    s = {"sampling": "override", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 2048,
         "run_seed": 0}
    from pathlib import Path
    gguf = proxy_args("qwen35-4b/gguf/BF16", s, Path("t"), 1, Path("hf"), llama_url="http://x", windows=growing_windows(cfg))
    mlx = proxy_args("qwen35-4b/mlx/bf16", s, Path("t"), 1, Path("hf"), mlx_model=Path("m"), ctx=69632,
                     windows=growing_windows(cfg))
    for a in (gguf, mlx):
        i = [k for k, x in enumerate(a) if x == "--window"]
        assert [a[k + 1] for k in i] == ["bfcl=65536", "tau2=65536"]
    assert parse_windows(["bfcl=65536", "tau2=65536"]) == {"bfcl": 65536, "tau2": 65536}
    with pytest.raises(SystemExit):
        parse_windows(["bfcl:65536"])


def test_the_proxy_client_raises_the_window_error_and_keeps_other_refusals_as_bugs():
    body = {"error": {"message": "context_window_exceeded: ...", "type": CONTEXT_WINDOW_EXCEEDED}}
    proxy = ProxyClient("http://x", retry_sleep=0, transport=httpx.MockTransport(lambda r: httpx.Response(400, json=body)))
    with pytest.raises(ContextWindowExceeded):
        proxy.chat({"messages": []})
    other = ProxyClient("http://x", retry_sleep=0, transport=httpx.MockTransport(
        lambda r: httpx.Response(400, json={"error": {"message": "x", "type": "context_length_exceeded"}})))
    with pytest.raises(ProxyBadRequest):
        other.chat({"messages": []})
    e = ContextWindowExceeded("x")
    assert isinstance(e, Exception) and not isinstance(e, HarnessAbort) and not is_infrastructure_exception(e)
