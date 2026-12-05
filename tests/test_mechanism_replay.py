"""The replay path end to end on the mock backend, and the backends' scoring methods. llama-server is faked at the HTTP
layer; MLX runs a random 4-layer toy model on the CPU. No weights are loaded and the GPU is not used."""
import importlib
import json
import shlex
from pathlib import Path

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from samebits.backends import llamacpp, mlx_backend
from samebits.backends.base import ContextTooLong
from samebits.backends.mock import MockBackend
from samebits.chat import ChatRenderer
from samebits.ledger import TRACE_SCHEMA, canonical, read_trace
from samebits.mechanism import aggregate as ag
from samebits.mechanism import scoring, servers
from samebits.mechanism import trajectories as tr
from samebits.proxy import ProxyConfig, create_app

REPO = Path(__file__).resolve().parents[1]
STOP = 0x110001
# keys deliberately not in sorted order: the template below prints them as they come, like Qwen's tojson
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city.",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


class CharTokenizer:
    eos_token_id = STOP
    unk_token_id = None

    def convert_tokens_to_ids(self, tok):
        return STOP if tok == "<|im_end|>" else None

    def apply_chat_template(self, messages, tools=None, **kw):
        head = json.dumps(tools) if tools else ""
        return head + "".join(f"\n{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if i < 0x110000)


REPLY = ("Let me look that up for you right now, one moment please, I am on it.\n<tool_call>\n<function=get_weather>\n"
         "<parameter=city>\nPune\n</parameter>\n</function>\n</tool_call>")


def write_run(root: Path, config: str, bench: str, item_ids: list[str]) -> Path:
    """A closed reference run produced by the proxy."""
    run = root / "runs" / f"t-{config.replace('/', '_')}-s0-{bench}"
    renderer = ChatRenderer(CharTokenizer())
    app = create_app(MockBackend(CharTokenizer(), lambda _: REPLY), renderer,
                     ProxyConfig(config_id=config, trace_path=str(run / "trace.jsonl")))
    with TestClient(app) as client:
        for item in item_ids:
            for turn in range(2):
                r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": f"weather {item} {turn}?"}],
                                                              "tools": TOOLS},
                                headers={"X-Samebits-Bench": bench, "X-Samebits-Item": item,
                                         "X-Samebits-Episode": f"{bench}:{item}:s0", "X-Samebits-Turn": str(turn)})
                assert r.status_code == 200, r.text
        client.post("/samebits/trace/close")
    (run / "run.json").write_text(json.dumps({"config_id": config, "bench": bench, "seed": 0, "status": "closed"}))
    return run


def assigned(bench, runtime):
    return [tr.item_key(bench, it)[1] for it in tr.subset_document(bench)[0]["items"] if it["trajectory"] == runtime]


# ---------------------------------------------------------------------------- the item subset
def test_the_item_subset_is_stratified_balanced_and_matches_the_written_files():
    for bench, n in (("bfcl", 58), ("tau2", 15)):
        doc, blob = tr.subset_document(bench)
        assert doc["n"] == n == len(doc["items"]) and blob == tr.subset_document(bench)[1]
        assert (tr.ITEMS_DIR / f"mechanism_{bench}.json").read_bytes() == blob
        parent = json.loads((REPO / "src/samebits/bench/items" / tr.PARENTS[bench]).read_bytes())["items"]
        strata = {}
        for it in parent:
            strata.setdefault(tr.item_key(bench, it)[0], [0, []])[0] += 1
        for it in doc["items"]:
            strata[tr.item_key(bench, it)[0]][1].append(it["trajectory"])
        for size, picked in strata.values():
            assert len(picked) == -(-size // 4) and abs(picked.count("gguf") - picked.count("mlx")) <= 1
        total = [it["trajectory"] for it in doc["items"]]
        assert abs(total.count("gguf") - total.count("mlx")) <= 1


# ---------------------------------------------------------------------------- traces -> calls -> replay -> claim
def trace1(event):
    """The event as the pilot's ``trace/1`` logged it: without the request as sent."""
    req = {k: v for k, v in event["request"].items() if k not in ("messages_json", "tools_json")}
    return {**{k: v for k, v in event.items() if k != "prompt_ids"}, "schema": "trace/1", "request": req}


def test_a_prompt_is_rebuilt_from_the_request_as_sent(tmp_path):
    run = write_run(tmp_path, "qwen35-4b/gguf/BF16", "bfcl", assigned("bfcl", "gguf")[:1])
    event = next(iter(tr.run_events(run, "bfcl")))
    renderer = ChatRenderer(CharTokenizer())
    assert event["schema"] == TRACE_SCHEMA and json.dumps(event["request"]["tools"]) != json.dumps(TOOLS)   # key-sorted
    ids = tr.rebuild_prompt(renderer, event)
    assert ChatRenderer(CharTokenizer()).render(json.loads(event["request"]["messages_json"]), TOOLS).ids == ids
    wrong = {**event, "request": {**event["request"], "messages": [{"role": "user", "content": "another"}]}}
    assert tr.rebuild_prompt(renderer, wrong) == ids                      # messages_json, not the sorted copy
    old = trace1(event)                                                   # trace/1: only with the tools' original order
    with pytest.raises(tr.PromptMismatch):
        tr.rebuild_prompt(renderer, old)
    assert tr.rebuild_prompt(renderer, old, {canonical(t): t for t in TOOLS}) == ids


def test_both_trace_schemas_are_read_and_no_other(monkeypatch):
    events = [{"schema": s, "bench": "bfcl", "n": n} for n, s in enumerate(("trace/1", "trace/2", "trace/3", "trace-close/1"))]
    monkeypatch.setattr(tr, "read_trace", lambda path: events)
    assert [e["n"] for e in tr.run_events(Path("x"), "bfcl")] == [0, 1]


def test_replay_of_the_shared_set_on_the_mock_backend(tmp_path):
    gg, ml = assigned("bfcl", "gguf")[:4], assigned("bfcl", "mlx")[:4]
    write_run(tmp_path, "qwen35-4b/gguf/BF16", "bfcl", gg + ml[:1])       # ml[0] is not assigned to gguf: ignored
    write_run(tmp_path, "qwen35-4b/mlx/bf16", "bfcl", ml)
    calls, dropped = tr.load_trajectories(tmp_path, "qwen35-4b", ChatRenderer(CharTokenizer()))
    assert len(calls) == 2 * 8 and {c.source for c in calls} == {"qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16"}
    assert len(dropped) == 58 + 15 - 8                          # everything the fake runs lack is listed
    assert all(c.classes[-1] == "stop" and "opener" in c.classes and "value" in c.classes for c in calls)

    ref, quant, other = scoring.MockScorer(), scoring.MockScorer(noise=1.5), scoring.MockScorer()
    first = scoring.replay(ref, calls, tmp_path / "ref", config_id="ref", top_m=32)
    scoring.replay(quant, calls, tmp_path / "q", config_id="q", top_m=32)
    scoring.replay(other, calls, tmp_path / "same", config_id="same", top_m=32)
    assert first["episodes"] == 8 and first["positions"] == sum(len(c.targets) for c in calls)
    assert scoring.replay(ref, calls, tmp_path / "ref", config_id="ref", top_m=32)["skipped"] == 8
    # teacher forcing: position i sees the prompt and the reference's first i tokens, whatever was predicted
    c = min(calls, key=lambda c: c.call_id)
    assert c.prompt_ids + c.targets[:3] in ref.prefixes

    same = scoring.compare_replays(tmp_path / "ref", tmp_path / "same")
    assert sum(e.values.sum() for e in same["flip"]) == 0 and max(e.values.max() for e in same["kl"]) < 1e-6
    got = scoring.compare_replays(tmp_path / "ref", tmp_path / "q")
    assert got["fractions"]["positions"] == first["positions"] and not got["dropped"]
    assert sum(e.values.sum() for e in got["flip"]) > 0 and np.mean(np.concatenate([e.values for e in got["kl"]])) > 0
    claim = ag.excess(got["flip"], np.random.default_rng(0), n_boot=200, n_perm=199)
    assert claim["n_episodes"] == 8 and claim["estimate"] is not None

    changed = [tr.Call(**{**c.__dict__, "targets": (c.targets[0] + 1, *c.targets[1:])}) for c in calls]
    scoring.replay(ref, changed, tmp_path / "other-seq", config_id="x", top_m=32)
    with pytest.raises(scoring.SequenceMismatch):
        scoring.compare_replays(tmp_path / "ref", tmp_path / "other-seq")


# ---------------------------------------------------------------------------- the backends' scoring methods
def fake_llama(seen, *, n_ctx=64, lie=0, reuse_wrongly=None):
    """llama-server's ``/completion`` with its one slot's prompt cache, on a hybrid recurrent model: the cached state is
    reused only if the new prompt extends it, and only when the request asks for the cache. ``reuse_wrongly`` fixes the
    reported count instead."""
    slot: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": n_ctx}})
        body = json.loads(request.content)
        seen.append(body)
        prompt = body["prompt"]
        n = len(prompt)
        reused = len(slot) if body["cache_prompt"] and slot and prompt[: len(slot)] == slot and len(slot) < n else 0
        slot[:] = prompt
        top = [{"id": n % 7 + k, "logprob": -0.5 - k} for k in range(body["n_probs"])]
        return httpx.Response(200, json={"tokens_evaluated": n + lie, "truncated": False,
                                         "timings": {"cache_n": reused if reuse_wrongly is None else reuse_wrongly,
                                                     "prompt_n": n - reused},
                                         "completion_probabilities": [{"id": 0, "logprob": -9.0, "top_logprobs": top}]})
    return httpx.MockTransport(handler)


def llama(transport):
    backend = llamacpp.LlamaCppBackend("http://fake")
    backend.client = httpx.Client(transport=transport)
    return backend


def test_llamacpp_scores_every_prefix():
    seen: list[dict] = []
    backend = llama(fake_llama(seen))
    got = backend.score_positions([1, 2, 3], [4, 5, 6], 3)
    assert [b["prompt"] for b in seen] == [[1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5]]      # the last target is never sent
    assert all(b["n_predict"] == 1 and b["n_probs"] == 3 and b["temperature"] == -1.0
               and b["logit_bias"] == [[0, 1000.0]] and b["post_sampling_probs"] is False for b in seen)
    assert [b["cache_prompt"] for b in seen] == [False, True, True]
    assert got[1] == [(4, -0.5), (5, -1.5), (6, -2.5)]
    assert backend.cache_prompt is False                                  # generation keeps the cache off
    del seen[:]
    backend.score_positions([1, 2, 3], [4, 5], 3, cache=False)            # the full-prefill route
    assert [b["cache_prompt"] for b in seen] == [False, False]
    with pytest.raises(ContextTooLong):
        backend.score_positions(list(range(60)), list(range(10)), 3)
    with pytest.raises(RuntimeError, match="as sent"):
        llama(fake_llama([], lie=1)).score_positions([1, 2], [3], 3)


@pytest.mark.parametrize("count", [0, 2])
def test_llamacpp_refuses_a_server_that_reuses_anything_else(count):
    """0: a following request re-read its prompt; 2: the first request of a call started from a cached state."""
    with pytest.raises(RuntimeError, match="not the registered one"):
        llama(fake_llama([], reuse_wrongly=count)).score_positions([1, 2, 3], [4, 5], 3)


def test_the_first_request_of_every_replayed_call_reads_its_whole_prompt_with_the_cache_off(tmp_path):
    """Decision 17, amendment of 2026-12-04. The second call's prompt extends exactly what the first call left in the
    server's cache, the third repeats the second: neither may start from it."""
    def call(episode, seq, prompt, targets):
        return tr.Call(episode, episode, seq, "bfcl", "x", "qwen35-4b/gguf/BF16", tuple(prompt), "sha", tuple(targets),
                       ("prose",) * len(targets), "")

    calls = [call("a", 0, [1, 2, 3], [4, 5, 6]), call("a", 1, [1, 2, 3, 4, 5, 8], [9, 10]),
             call("b", 0, [1, 2, 3, 4, 5, 8], [9, 11, 12])]
    seen: list[dict] = []
    scoring.replay(scoring.BackendScorer(llama(fake_llama(seen)), cache=True), calls, tmp_path, config_id="x", top_m=4)
    want = [(list(c.prompt_ids) + list(c.targets[:i]), i > 0) for c in calls for i in range(len(c.targets))]
    assert [(b["prompt"], b["cache_prompt"]) for b in seen] == want


def test_the_replay_server_is_the_studys_with_two_flags_more():
    command = servers.server_command(Path("/m/x.gguf"), 4321, 8192)
    script = servers.SERVE_SCRIPT.read_text(encoding="utf-8").replace("\\\n", " ")
    study = shlex.split(next(x for x in script.splitlines() if x.startswith("exec ")))[2:]
    assert command[0] == str(REPO / "third_party/llama.cpp/build/bin/llama-server")
    assert len(command) == 1 + len(study) + 4 and command[-4:] == ["--cache-ram", "0", "--ctx-checkpoints", "0"]
    assert [w for w in study if w.startswith("-")] == [w for w in command[1:-4] if w.startswith("-")]
    pairs = dict(zip(command, command[1:]))
    assert (pairs["-m"], pairs["--port"], pairs["-c"], pairs["--load-mode"]) == ("/m/x.gguf", "4321", "8192", "none")
    assert not any("$" in w for w in command)


def test_a_replayed_mlx_model_gets_the_context_ceiling(monkeypatch):
    made = []
    monkeypatch.setattr(mlx_backend, "MLXBackend", lambda path, **kw: made.append((path, kw)) or "backend")
    monkeypatch.setattr(servers, "model_path", lambda config: Path("/m") / config)
    with servers.open_backend("qwen35-4b/mlx/bf16", 12288, Path("log")) as backend:
        assert backend == "backend"
    with servers.open_backend("qwen35-4b/mlx/4bit-gs64-fp32head", 8192, Path("log")):
        pass
    assert [(kw["n_ctx"], kw["fp32_head"]) for _, kw in made] == [(12288, False), (8192, True)]


def test_mlx_scoring_refuses_more_than_the_context():
    backend = object.__new__(mlx_backend.MLXBackend)
    backend.n_ctx, backend.mx = 8, None
    with pytest.raises(ContextTooLong):
        backend.score_positions([1] * 6, [2] * 3, 4)
    with pytest.raises(ContextTooLong):
        backend.generate_positions([1] * 6, 3, 4)


@pytest.fixture()
def cpu_mlx():
    mx = pytest.importorskip("mlx.core")
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield mx
    mx.set_default_device(before)


def toy_backend(mx, fp32):
    """An MLXBackend around a random 4-layer quantized Qwen3.5: no checkpoint, CPU."""
    nn = pytest.importorskip("mlx.nn")
    qwen3_5 = pytest.importorskip("mlx_lm.models.qwen3_5")
    cfg = {"model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 256,
        "linear_num_value_heads": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 16,
        "linear_value_head_dim": 16, "tie_word_embeddings": True, "full_attention_interval": 4}}
    mx.random.seed(0)
    model = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(cfg))
    model.set_dtype(mx.bfloat16)
    nn.quantize(model, group_size=64, bits=4)
    if fp32:
        mlx_backend.apply_fp32_head(model)
    mx.eval(model.parameters())
    backend = object.__new__(mlx_backend.MLXBackend)
    backend.mx, backend.model, backend.prefill_step_size = mx, model, 3
    return backend


@pytest.mark.parametrize("fp32", [False, True])
def test_mlx_one_pass_equals_separate_forward_passes(cpu_mlx, fp32):
    mx = cpu_mlx
    assert mx.default_device() == mx.cpu
    backend = toy_backend(mx, fp32)
    model = backend.model
    prompt, targets = [1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11, 12, 13]
    got = backend.score_positions(prompt, targets, 12, chunk=2)
    assert len(got) == len(targets)
    tolerance = 0.002 if fp32 else 0.05                       # bfloat16 activations round differently by batch shape
    for i, entries in enumerate(got):
        logits = model(mx.array(prompt + targets[:i])[None])[0, -1].astype(mx.float32)
        want = np.array(logits - mx.logsumexp(logits))
        assert len(entries) == 12 and entries == sorted(entries, key=lambda x: (-x[1], x[0]))
        assert max(abs(want[t] - lp) for t, lp in entries) < tolerance
        assert want[entries[0][0]] > want.max() - 2 * tolerance


def fake_generation(seen, tokens, reported, stop_type="limit"):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 64}})
        body = json.loads(request.content)
        seen.append(body)
        probs = [{"id": t, "logprob": -0.1, "top_logprobs": [{"id": t, "logprob": -0.1}, {"id": 999, "logprob": -3.0}]}
                 for t in reported]
        return httpx.Response(200, json={"tokens_evaluated": len(body["prompt"]), "truncated": False, "tokens": tokens,
                                         "stop_type": stop_type, "completion_probabilities": probs})
    return httpx.MockTransport(handler)


def test_llamacpp_generation_places_every_distribution():
    backend = llamacpp.LlamaCppBackend("http://fake")
    seen: list[dict] = []

    def generated(tokens, reported, stop_type="limit"):
        backend.client = httpx.Client(transport=fake_generation(seen, tokens, reported, stop_type))
        got, tops = backend.generate_positions([1, 2, 3], 8, 2)
        return got, [None if top is None else top[0][0] for top in tops]

    assert generated([5, 8, 7], [5, 7]) == ([5, 8, 7], [5, None, 7])             # half a character: no distribution
    assert generated([5, 7, 7, 9], [5, 7, 9]) == ([5, 7, 7, 9], [5, None, None, 9])    # either 7 could be the one
    assert generated([5, 6], [5, 6, 2], "eos") == ([5, 6, 2], [5, 6, 2])         # the end token, left out of the list
    with pytest.raises(RuntimeError):
        generated([5, 6], [4])
    body = seen[0]
    assert (body["cache_prompt"], body["temperature"], body["n_predict"], body["n_probs"]) == (False, -1.0, 8, 2)
    assert "logit_bias" not in body and body["prompt"] == [1, 2, 3]


@pytest.mark.parametrize("fp32", [False, True])
def test_mlx_one_token_steps_are_the_generation(cpu_mlx, fp32):
    mx = cpu_mlx
    backend = toy_backend(mx, fp32)
    backend._gen = importlib.reload(importlib.import_module("mlx_lm.generate"))     # its stream: the default device
    backend._samp = importlib.import_module("mlx_lm.sample_utils")
    prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    tokens, tops = backend.generate_positions(prompt, 6, 12)
    assert len(tokens) == 6 == len(tops) and mx.default_device() == mx.cpu
    forced = backend.score_positions(prompt, tokens, 12, chunk=1)
    for i, (a, b) in enumerate(zip(tops, forced)):
        assert [t for t, _ in a] == [t for t, _ in b] and max(abs(x - y) for (_, x), (_, y) in zip(a, b)) < 1e-5
        assert dict(a)[tokens[i]] >= a[0][1] - 0.2                                  # it was the greedy choice
    if tokens[1] != tokens[0]:
        assert backend.generate_positions(prompt, 6, 12, frozenset({tokens[1]}))[0] == tokens[:2]
