from samebits.backends.base import SamplingParams
from samebits.backends.llamacpp import LlamaCppBackend

STOP = frozenset({248044, 248046})


def entry(tid, lp, top):
    return {"id": tid, "logprob": lp, "token": "", "bytes": [], "top_logprobs": [{"id": i, "logprob": v} for i, v in top]}


def test_eos_stop_with_logprobs():
    d = {
        "tokens": [11, 12],
        "completion_probabilities": [entry(11, -0.1, [(11, -0.1), (9, -2.0)]), entry(12, -0.2, [(12, -0.2)]),
                                     entry(248046, -0.01, [(248046, -0.01)])],
        "stop_type": "eos", "tokens_evaluated": 40,
        "timings": {"prompt_ms": 50.0, "predicted_ms": 70.0},
    }
    g = LlamaCppBackend.parse_response(d, SamplingParams(n_logprobs=2), STOP)
    assert g.token_ids == [11, 12] and g.finish_reason == "stop" and g.stop_token == 248046
    assert g.prompt_tokens == 40 and g.prompt_ms == 50.0 and g.decode_ms == 70.0
    assert [x.id for x in g.logprobs] == [11, 12, 248046]
    assert g.logprobs[0].top == [(11, -0.1), (9, -2.0)]


def test_stop_token_inside_tokens_is_cut():
    d = {"tokens": [5, 248046, 7], "stop_type": "eos", "tokens_evaluated": 3}
    g = LlamaCppBackend.parse_response(d, SamplingParams(), STOP)
    assert g.token_ids == [5] and g.stop_token == 248046 and g.logprobs is None


def test_length_limit():
    d = {"tokens": [1, 2, 3], "stop_type": "limit", "tokens_evaluated": 9}
    g = LlamaCppBackend.parse_response(d, SamplingParams(max_tokens=3), STOP)
    assert g.finish_reason == "length" and g.stop_token is None and g.token_ids == [1, 2, 3]


def test_payload_pins_samplers():
    b = LlamaCppBackend("http://x")
    p = b._payload([1, 2], SamplingParams(temperature=0.0, max_tokens=8, seed=3, n_logprobs=5))
    assert p["prompt"] == [1, 2] and p["temperature"] == -1.0  # greedy with raw-softmax logprobs
    assert p["samplers"] == ["temperature", "top_k", "top_p", "min_p"]                  # decision 18, both runtimes
    assert p["repeat_penalty"] == 1.0 and p["cache_prompt"] is False and p["post_sampling_probs"] is False
