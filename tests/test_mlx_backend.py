"""MLX backend: the float32-head arm (decision 5) and the timing definition shared with llama.cpp.

Nothing here loads a real model: a tiny quantized Qwen3.5 built in memory, and a scripted ``generate_step``.
"""
from __future__ import annotations

import time
import types

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
qwen3_5 = pytest.importorskip("mlx_lm.models.qwen3_5")

from samebits.backends.base import SamplingParams  # noqa: E402
from samebits.backends.llamacpp import LlamaCppBackend  # noqa: E402
from samebits.backends.mlx_backend import MLXBackend, apply_fp32_head  # noqa: E402
from samebits.runner import proxy_args  # noqa: E402

from .test_runner import make_spec  # noqa: E402


def tiny_model(tie: bool = True, bits: int = 4):
    cfg = {"model_type": "qwen3_5", "text_config": {
        "model_type": "qwen3_5_text", "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 256,
        "linear_num_value_heads": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 16,
        "linear_value_head_dim": 16, "tie_word_embeddings": tie, "full_attention_interval": 4}}
    mx.random.seed(0)
    m = qwen3_5.Model(qwen3_5.ModelArgs.from_dict(cfg))
    m.set_dtype(mx.bfloat16)
    nn.quantize(m, group_size=64, bits=bits)
    mx.eval(m.parameters())
    return m


TOKENS = mx.array([[1, 2, 3, 4, 5, 6, 7, 8]])


@pytest.mark.parametrize("tie", [True, False])
def test_fp32_head_gives_float32_logits_from_the_same_weights(tie):
    m = tiny_model(tie)
    base = m(TOKENS)
    assert base.dtype == mx.bfloat16                      # as shipped: the logits are rounded to bfloat16
    weights_before = {k: mx.array(v) for k, v in nn.utils.tree_flatten(m.parameters())}
    patched = apply_fp32_head(m)
    assert set(patched) == {"norm", "head"}
    out = m(TOKENS)
    assert out.dtype == mx.float32
    # the same model: logits agree to bfloat16 resolution, and the argmax is the same almost everywhere
    diff = mx.abs(out - base.astype(mx.float32))
    assert float(mx.max(diff)) < 0.25 * max(1.0, float(mx.max(mx.abs(out))))
    assert float(mx.mean(mx.argmax(out, -1) == mx.argmax(base, -1))) >= 0.75
    # but it is not a no-op: bfloat16 rounding is gone (a float32 logit is not representable in bfloat16)
    assert float(mx.max(mx.abs(out - out.astype(mx.bfloat16).astype(mx.float32)))) > 0.0
    # the weights are untouched
    for k, v in nn.utils.tree_flatten(m.parameters()):
        if k in weights_before and v.dtype == weights_before[k].dtype:
            assert bool(mx.all(v == weights_before[k]))


def test_fp32_head_breaks_the_exact_ties_bfloat16_creates():
    """The reason for the arm (results/parity/NOTES.md): bfloat16 logits tie often; float32 logits almost never."""
    m = tiny_model()
    toks = mx.array([[i % 250 for i in range(1, 200)]])
    base = m(toks)[0].astype(mx.float32)
    out32 = (apply_fp32_head(m), m(toks))[1][0]
    def n_ties(logits):
        top2 = mx.topk(logits, 2, axis=-1)
        return int(mx.sum(top2[:, 0] == top2[:, 1]))
    assert n_ties(base) >= n_ties(out32)


def test_proxy_args_pass_the_flag_only_for_the_arm(tmp_path):
    s = make_spec().sampling_for(0)
    plain = proxy_args("qwen35-4b/mlx/4bit-gs64", s, tmp_path / "t", 1, tmp_path, mlx_model=tmp_path, ctx=4096)
    arm = proxy_args("qwen35-4b/mlx/4bit-gs64-fp32head", s, tmp_path / "t", 1, tmp_path, mlx_model=tmp_path, ctx=4096)
    assert "--fp32-head" not in plain and "--fp32-head" in arm
    with pytest.raises(ValueError, match="MLX only"):
        proxy_args("qwen35-4b/gguf/Q4_K_M-fp32head", s, tmp_path / "t", 1, tmp_path, llama_url="http://x")


# ------------------------------------------------------------------ timing: the same definition in both backends
def scripted_backend(dt_prefill: float, dt_step: float, tokens: list[int], stop: int | None):
    """An MLXBackend whose ``generate_step`` yields ``tokens`` (then ``stop``) with scripted delays: the first token
    arrives after ``dt_prefill``, every later one ``dt_step`` after the previous."""
    seq = tokens + ([stop] if stop is not None else [])

    def generate_step(prompt, model, max_tokens, sampler, prefill_step_size):
        for i, t in enumerate(seq[:max_tokens]):
            time.sleep(dt_prefill if i == 0 else dt_step)
            yield mx.array(t), mx.zeros((8,))

    b = object.__new__(MLXBackend)
    b.mx = mx
    b._gen = types.SimpleNamespace(generate_step=generate_step)
    b._samp = types.SimpleNamespace(make_sampler=lambda **kw: None)
    b.model = b.tokenizer = None
    b.prefill_step_size = 2048
    b.fp32_head = False
    b._peak = lambda: None
    return b


def llama_response(dt_prefill: float, dt_step: float, tokens: list[int], stop: int | None) -> dict:
    """What llama-server reports for the same timeline: the first token is inside prompt_ms, predicted_n counts the
    stop token, predicted_ms covers predicted_n - 1 steps (server-common.h, server_slot_stats)."""
    n_gen = len(tokens) + (1 if stop is not None else 0)
    return {"tokens": tokens + ([stop] if stop is not None else []), "stop_type": "eos" if stop is not None else "limit",
            "tokens_evaluated": 10,
            "timings": {"prompt_ms": dt_prefill * 1000, "predicted_n": n_gen, "predicted_ms": (n_gen - 1) * dt_step * 1000}}


@pytest.mark.parametrize("stopped", [True, False])
def test_prompt_ms_and_decode_ms_mean_the_same_in_both_backends(stopped):
    # steps long against the sleep overshoot of macOS timers (about 5 ms), so the tolerance below measures the backend
    dt_prefill, dt_step, toks, stop = 0.06, 0.05, [11, 12, 13, 14, 15, 16], (99 if stopped else None)
    params = SamplingParams(temperature=0.0, max_tokens=len(toks) + 1)    # room for the stop token
    mlx_res = scripted_backend(dt_prefill, dt_step, toks, stop).generate(list(range(10)), params, frozenset({99}))
    llama_res = LlamaCppBackend.parse_response(llama_response(dt_prefill, dt_step, toks, stop), params, frozenset({99}))

    assert mlx_res.token_ids == llama_res.token_ids == toks and mlx_res.finish_reason == llama_res.finish_reason
    # the first token belongs to prompt_ms in both: time to first token ~ dt_prefill, never prefill + a decode step
    assert mlx_res.prompt_ms == pytest.approx(dt_prefill * 1000, abs=15)
    assert llama_res.prompt_ms == pytest.approx(dt_prefill * 1000)
    # decode_ms covers the same number of steps in both (stop token included), so the per-step time agrees
    n_steps = len(toks) - 1 + (1 if stopped else 0)
    assert mlx_res.extra["decode_steps"] == llama_res.extra["decode_steps"] == n_steps
    assert mlx_res.decode_ms == pytest.approx(n_steps * dt_step * 1000, rel=0.35, abs=15)
    assert llama_res.decode_ms == pytest.approx(n_steps * dt_step * 1000)
    mlx_tps = 1000 * mlx_res.extra["decode_steps"] / mlx_res.decode_ms
    llama_tps = 1000 * llama_res.extra["decode_steps"] / llama_res.decode_ms
    assert mlx_tps == pytest.approx(llama_tps, rel=0.35)


def test_a_single_token_answer_has_no_decode_steps():
    params = SamplingParams(temperature=0.0, max_tokens=1)
    res = scripted_backend(0.01, 0.01, [7], None).generate([1, 2, 3], params, frozenset({99}))
    assert res.extra["decode_steps"] == 0 and res.decode_ms < 15
    ll = LlamaCppBackend.parse_response(llama_response(0.01, 0.01, [7], None), params, frozenset({99}))
    assert ll.extra["decode_steps"] == 0 and ll.decode_ms == 0.0


def test_the_dangling_step_is_synchronized_outside_the_timers(monkeypatch):
    """generate_step has already dispatched the next token when we stop: it must be waited for after t1, so that it
    cannot land in the next call's prompt_ms."""
    calls: list[str] = []
    b = scripted_backend(0.0, 0.0, [1, 2], 99)
    monkeypatch.setattr(mx, "synchronize", lambda *a, **k: calls.append("sync"))
    res = b.generate([1, 2, 3], SamplingParams(temperature=0.0, max_tokens=8), frozenset({99}))
    assert calls == ["sync"] and res.finish_reason == "stop"
