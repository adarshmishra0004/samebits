import json

import pytest
from fastapi.testclient import TestClient

from samebits.backends.mock import MockBackend
from samebits.chat import ChatRenderer
from samebits.fixtures import TOOLS
from samebits.proxy import ProxyConfig, create_app, derive_seed

CALL = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPune\n</parameter>\n</function>\n</tool_call>"


def make(fake_tokenizer, responder, tmp_path, **cfg):
    backend = MockBackend(fake_tokenizer, responder)
    renderer = ChatRenderer(fake_tokenizer)
    config = ProxyConfig(config_id="test/mock", trace_path=str(tmp_path / "trace.jsonl"), **cfg)
    return TestClient(create_app(backend, renderer, config)), backend, config


def chat(client, **body):
    body.setdefault("model", "x")
    body.setdefault("messages", [{"role": "user", "content": "weather in Pune?"}])
    return client.post("/v1/chat/completions", json=body)


def test_tool_call_response_shape(fake_tokenizer, tmp_path):
    client, backend, cfg = make(fake_tokenizer, lambda p: CALL, tmp_path)
    r = chat(client, tools=TOOLS)
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    [tc] = choice["message"]["tool_calls"]
    assert tc["type"] == "function" and tc["function"]["name"] == "get_weather"
    assert json.loads(tc["function"]["arguments"]) == {"city": "Pune"}
    assert r.json()["samebits"]["diagnostics"]["strict_ok"] is True
    assert "TOOLS:" in backend.calls[0]["prompt_text"]


def test_plain_text_response(fake_tokenizer, tmp_path):
    client, _, _ = make(fake_tokenizer, lambda p: "It is sunny.", tmp_path)
    choice = chat(client, tools=TOOLS).json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == {"role": "assistant", "content": "It is sunny."}


def test_unparseable_call_returns_raw_text(fake_tokenizer, tmp_path):
    bad = '<tool_call>\n{"name": "get_weather", "arguments": {city: Pune}\n</tool_call>'
    client, _, _ = make(fake_tokenizer, lambda p: bad, tmp_path)
    body = chat(client, tools=TOOLS).json()
    msg = body["choices"][0]["message"]
    assert "tool_calls" not in msg and msg["content"] == bad
    assert body["samebits"]["diagnostics"]["calls"][0]["errors"] == ["bad_json"]


def test_tool_choice_none_hides_tools(fake_tokenizer, tmp_path):
    client, backend, _ = make(fake_tokenizer, lambda p: "ok", tmp_path)
    chat(client, tools=TOOLS, tool_choice="none")
    assert "TOOLS:" not in backend.calls[0]["prompt_text"]


def test_stream_is_rejected(fake_tokenizer, tmp_path):
    client, _, _ = make(fake_tokenizer, lambda p: "ok", tmp_path)
    assert chat(client, stream=True).status_code == 400


def test_template_error_is_a_400(fake_tokenizer, tmp_path):
    client, _, _ = make(fake_tokenizer, lambda p: "ok", tmp_path)
    assert chat(client, messages=[]).status_code == 400


def test_sampling_is_pinned_by_proxy(fake_tokenizer, tmp_path):
    client, backend, _ = make(fake_tokenizer, lambda p: "ok", tmp_path, temperature=0.6, top_p=0.95, run_seed=7)
    chat(client, temperature=1.5, top_p=0.1, seed=123)
    chat(client, temperature=1.5, top_p=0.1, seed=123)
    p1, p2 = backend.calls[0]["params"], backend.calls[1]["params"]
    assert (p1.temperature, p1.top_p) == (0.6, 0.95)
    assert p1.seed == p2.seed != 123  # derived from the prompt, identical for identical prompts
    trace = [json.loads(line) for line in open(tmp_path / "trace.jsonl")]
    assert trace[0]["request"]["client_sampling"]["temperature"] == 1.5
    assert trace[0]["sampling"]["temperature"] == 0.6


def test_client_sampling_mode(fake_tokenizer, tmp_path):
    client, backend, _ = make(fake_tokenizer, lambda p: "ok", tmp_path, sampling="client")
    chat(client, temperature=0.3, seed=5, max_tokens=64)
    p = backend.calls[0]["params"]
    assert (p.temperature, p.seed, p.max_tokens) == (0.3, 5, 64)


def test_length_finish(fake_tokenizer, tmp_path):
    client, _, _ = make(fake_tokenizer, lambda p: "x" * 50, tmp_path, max_tokens=10)
    choice = chat(client).json()["choices"][0]
    assert choice["finish_reason"] == "length" and choice["message"]["content"] == "x" * 10


def test_trace_record(fake_tokenizer, tmp_path):
    client, _, _ = make(fake_tokenizer, lambda p: CALL, tmp_path)
    chat(client, tools=TOOLS)
    [rec] = [json.loads(line) for line in open(tmp_path / "trace.jsonl")]
    for key in ("config", "prompt_sha256", "output_ids", "text", "parsed", "diagnostics", "sampling", "decode_ms"):
        assert key in rec
    assert rec["parsed"]["calls"][0]["arguments"] == {"city": "Pune"}


@pytest.mark.parametrize("run_seed", [0, 1])
def test_derive_seed_is_stable(run_seed):
    assert derive_seed(run_seed, [1, 2, 3]) == derive_seed(run_seed, [1, 2, 3])
    assert derive_seed(run_seed, [1, 2, 3]) != derive_seed(run_seed, [1, 2, 4])
