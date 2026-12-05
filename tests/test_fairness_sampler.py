"""PREREGISTRATION decision 18: both runtimes apply temperature -> top-k -> top-p -> min-p, and stop on the same tokens.

The reference here is a numpy model of llama.cpp's chain written from its source (third_party/llama.cpp at 1715275,
src/llama-sampler.cpp), compared with the study's MLX sampler on synthetic logits. The real servers are compared on the
GPU in the re-validation (pilot-recheck/).
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from samebits.backends.base import SamplingParams
from samebits.backends.llamacpp import LlamaCppBackend
from samebits.chat import DEFAULT_STOP_TOKENS, ChatRenderer

from .conftest import STOP, FakeTokenizer

mx = pytest.importorskip("mlx.core")

from samebits.backends.mlx_backend import MLXBackend, study_logits, study_sampler  # noqa: E402


def llama_chain(logits: np.ndarray, temp: float, top_k: int, top_p: float, min_p: float = 0.0):
    """(ids, probabilities) of the candidates llama.cpp draws from, in float32 like the C++."""
    x = logits.astype(np.float32) / np.float32(temp)                       # temp_impl l.266
    order = np.argsort(-x, kind="stable")
    if top_k > 0:                                                          # top_k_impl l.322: sort, truncate
        order = order[:top_k]
    vals = x[order]
    if top_p < 1.0:                                                        # top_p_apply l.1556
        e = np.exp(vals - vals.max())
        total = np.float32(0)
        for v in e:
            total += v
        probs, cum, last = e / total, np.float32(0), len(vals)             # softmax_impl over the survivors
        for i, p in enumerate(probs):                                      # sorted descending
            cum += p
            if cum >= np.float32(top_p):
                last = i + 1
                break
        order, vals = order[:last], vals[:last]
    if min_p > 0.0:                                                        # min_p_apply l.1756
        keep = vals >= vals.max() + np.log(np.float32(min_p))
        order, vals = order[keep], vals[keep]
    e = np.exp(vals - vals.max())                                          # dist_apply l.1157
    return order, e / e.sum()


def ours(logits: np.ndarray, temp: float, top_k: int, top_p: float, min_p: float = 0.0):
    lp = mx.array(logits.astype(np.float32))[None]
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)                     # what generate_step hands a sampler
    ids, kept = study_logits(mx, lp, temperature=temp, top_k=top_k, top_p=top_p, min_p=min_p)
    probs = np.array(mx.softmax(kept, axis=-1, precise=True))[0]
    ids, kept = np.array(ids)[0], np.array(kept)[0]
    alive = np.isfinite(kept)
    return ids[alive], probs[alive]


STUDY = (0.7, 20, 0.8, 0.0)


@pytest.mark.parametrize("params", [STUDY, (1.0, 20, 0.95, 0.0), (0.7, 0, 0.8, 0.0), (1.3, 5, 1.0, 0.0), (0.7, 20, 0.8, 0.1)])
@pytest.mark.parametrize("seed", range(6))
def test_mlx_sampler_keeps_the_same_candidates_with_the_same_probabilities_as_llama_cpp(params, seed):
    rng = np.random.default_rng(seed)
    logits = (rng.standard_normal(512) * rng.uniform(1.0, 6.0)).astype(np.float32)
    ref_ids, ref_p = llama_chain(logits, *params)
    ids, p = ours(logits, *params)
    assert ids.tolist() == ref_ids.tolist()
    assert np.abs(p - ref_p).max() < 2e-5 and p.sum() == pytest.approx(1.0, abs=1e-5)
    if params[1]:
        assert len(ids) <= params[1]                                        # the nucleus is taken INSIDE the top-k


def test_exact_ties_give_the_same_values_and_probabilities():
    """bfloat16 logits tie often. Which of two tied tokens survives is arbitrary in both runtimes; how many survive,
    their logits and their probabilities are not."""
    logits = np.zeros(64, np.float32)
    logits[[3, 9, 11]] = 4.0
    logits[[20, 21, 22, 23, 24, 25]] = 3.0
    logits[40:60] = 2.0
    for params in (STUDY, (1.0, 7, 0.9, 0.0), (0.7, 12, 0.8, 0.0)):
        ref_ids, ref_p = llama_chain(logits, *params)
        ids, p = ours(logits, *params)
        assert len(ids) == len(ref_ids) and sorted(logits[ids].tolist()) == sorted(logits[ref_ids].tolist())
        assert np.abs(np.sort(p) - np.sort(ref_p)).max() < 2e-5


def test_the_order_matters_and_is_temperature_first():
    """The old mlx-lm order (top-p on the whole vocabulary, then top-k, then temperature) keeps another set here."""
    logits = np.concatenate([[6.0], np.full(400, 1.0)]).astype(np.float32)   # a long flat tail outside the top 20
    ids, p = ours(logits, *STUDY)
    ref_ids, ref_p = llama_chain(logits, *STUDY)
    assert ids.tolist() == ref_ids.tolist() == [0] and p.tolist() == [1.0] == ref_p.tolist()
    from mlx_lm.sample_utils import apply_top_p

    lp = mx.array(logits)[None] - mx.logsumexp(mx.array(logits)[None], axis=-1, keepdims=True)
    assert int(mx.sum(mx.isfinite(apply_top_p(lp, 0.8)))) > 20


def test_at_least_one_candidate_survives():
    logits = np.array([9.0, 0.0, 0.0, 0.0], np.float32)
    for params in ((0.7, 20, 0.0, 0.0), (0.7, 1, 0.8, 0.0), (0.7, 20, 0.8, 1.0)):
        ids, p = ours(logits, *params)
        assert ids.tolist() == [0] and p.tolist() == [1.0]


def test_the_draw_follows_those_probabilities_and_is_seeded():
    rng = np.random.default_rng(7)
    logits = (rng.standard_normal(256) * 2).astype(np.float32)
    ref_ids, ref_p = llama_chain(logits, *STUDY)
    sample = study_sampler(mx, temperature=0.7, top_k=20, top_p=0.8, min_p=0.0)
    batch = mx.broadcast_to(mx.array(logits)[None], (40000, 256))
    mx.random.seed(11)
    drawn = np.array(sample(batch))
    mx.random.seed(11)
    assert np.array_equal(drawn, np.array(sample(batch)))
    assert set(drawn.tolist()) <= set(ref_ids.tolist())
    freq = np.array([(drawn == i).mean() for i in ref_ids])
    assert np.abs(freq - ref_p).max() < 0.012
    mx.random.seed(11)
    one = sample(mx.array(logits)[None])
    assert one.shape == (1,) and int(one.item()) in set(ref_ids.tolist())     # the shape generate_step expects


# ------------------------------------------------------------------ the backend uses it
def capturing_backend(tokens: list[int]):
    """An MLXBackend whose ``generate_step`` yields ``tokens`` and records the sampler it was given."""
    seen: dict = {}

    def generate_step(prompt, model, max_tokens, sampler, prefill_step_size):
        seen["sampler"] = sampler
        for t in tokens[:max_tokens]:
            yield mx.array(t), mx.zeros((8,))

    b = object.__new__(MLXBackend)
    b.mx = mx
    b._gen = types.SimpleNamespace(generate_step=generate_step)
    b._samp = types.SimpleNamespace(make_sampler=lambda **kw: ("greedy", kw))
    b.model = b.tokenizer = None
    b.prefill_step_size = 2048
    b.fp32_head = False
    b._peak = lambda: None
    return b, seen


def test_a_sampled_request_uses_the_study_sampler_and_a_greedy_one_stays_greedy():
    b, seen = capturing_backend([1])
    b.generate([5, 6], SamplingParams(temperature=0.7, top_p=0.8, top_k=20, max_tokens=1, seed=3), frozenset())
    logits = (np.random.default_rng(1).standard_normal(128) * 3).astype(np.float32)
    batch = mx.broadcast_to(mx.array(logits)[None], (4000, 128))
    assert set(np.array(seen["sampler"](batch)).tolist()) <= set(llama_chain(logits, *STUDY)[0].tolist())
    b.generate([5, 6], SamplingParams(temperature=0.0, max_tokens=1), frozenset())
    assert seen["sampler"] == ("greedy", {"temp": 0.0})


# ------------------------------------------------------------------ the stop set
NEW_STOPS = ("<|fim_pad|>", "<|repo_name|>", "<|file_sep|>")


class SpecialTokenizer(FakeTokenizer):
    IDS = {"<|im_end|>": STOP, "<|endoftext|>": STOP + 1, **{t: STOP + 2 + i for i, t in enumerate(NEW_STOPS)}}

    def convert_tokens_to_ids(self, tok):
        return self.IDS.get(tok)


def test_the_stop_set_is_the_same_five_tokens():
    assert DEFAULT_STOP_TOKENS == ("<|im_end|>", "<|endoftext|>", *NEW_STOPS)
    assert ChatRenderer(SpecialTokenizer()).stop_ids == frozenset(SpecialTokenizer.IDS.values())


@pytest.mark.parametrize("token", NEW_STOPS)
def test_both_backends_stop_on_the_added_tokens_and_strip_them_identically(token):
    r = ChatRenderer(SpecialTokenizer())
    stop = SpecialTokenizer.IDS[token]
    said = [ord("o"), ord("k")]
    b, _ = capturing_backend(said + [stop, ord("x")])
    a = b.generate([1], SamplingParams(max_tokens=10), r.stop_ids)
    # llama-server ends on it itself: the token is the last of ``tokens`` and stop_type is "eos"
    g = LlamaCppBackend.parse_response({"tokens": said + [stop], "stop_type": "eos", "tokens_evaluated": 1},
                                       SamplingParams(max_tokens=10), r.stop_ids)
    assert a.token_ids == g.token_ids == said and a.stop_token == g.stop_token == stop
    assert a.finish_reason == g.finish_reason == "stop"
    assert r.decode(a.token_ids) == r.decode(g.token_ids + [stop]) == "ok"
