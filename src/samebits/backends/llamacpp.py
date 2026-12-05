"""llama.cpp backend: talks to a running `llama-server` through its native
/completion endpoint, sending raw token IDs (no server-side chat template).
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from .base import ContextTooLong, GenResult, SamplingParams, TokenLogprob

# Only the samplers we control; DRY, typical-p and XTC stay off. The order is the study's (PREREGISTRATION decision 18:
# temperature -> top-k -> top-p -> min-p), the same as backends/mlx_backend.py::study_logits. llama.cpp's own default
# applies temperature last.
_SAMPLER_CHAIN = ["temperature", "top_k", "top_p", "min_p"]


class LlamaCppBackend:
    name = "llamacpp"

    def __init__(self, url: str = "http://127.0.0.1:8081", *, cache_prompt: bool = False, timeout: float = 1800.0):
        self.url = url.rstrip("/")
        self.cache_prompt = cache_prompt
        self.client = httpx.Client(timeout=timeout)
        self._n_ctx: int | None = None       # the server's context window, read once from /props

    # -- helpers -----------------------------------------------------------------
    def tokenize(self, text: str) -> list[int]:
        r = self.client.post(f"{self.url}/tokenize", json={"content": text, "add_special": False, "parse_special": True})
        r.raise_for_status()
        return [t if isinstance(t, int) else t["id"] for t in r.json()["tokens"]]

    def info(self) -> dict[str, Any]:
        try:
            props = self.client.get(f"{self.url}/props").json()
        except httpx.HTTPError as e:  # server not up yet
            return {"backend": self.name, "url": self.url, "error": str(e)}
        gs = props.get("default_generation_settings", {})
        return {
            "backend": self.name,
            "url": self.url,
            "model_path": props.get("model_path"),
            "build_info": props.get("build_info"),
            "n_ctx": gs.get("n_ctx", props.get("n_ctx")),
            "cache_prompt": self.cache_prompt,
        }

    def n_ctx(self) -> int | None:
        """The context window of the server's one slot (None if the server does not say)."""
        if self._n_ctx is None:
            props = self.client.get(f"{self.url}/props").json()
            gs = props.get("default_generation_settings", {})
            self._n_ctx = gs.get("n_ctx", props.get("n_ctx"))
        return self._n_ctx

    def _payload(self, prompt_ids: list[int], p: SamplingParams) -> dict[str, Any]:
        return {
            "prompt": list(prompt_ids),
            "n_predict": p.max_tokens,
            # llama.cpp: temperature < 0 => greedy, with logprobs from a plain softmax of the logits
            "temperature": -1.0 if p.greedy else p.temperature,
            "top_k": p.top_k,
            "top_p": p.top_p,
            "min_p": p.min_p,
            "samplers": _SAMPLER_CHAIN,
            "repeat_penalty": 1.0,
            "presence_penalty": 0.0,
            "frequency_penalty": 0.0,
            "dry_multiplier": 0.0,
            "xtc_probability": 0.0,
            "typical_p": 1.0,
            "seed": p.seed if p.seed is not None else -1,
            "n_probs": p.n_logprobs,
            "post_sampling_probs": False,
            "return_tokens": True,
            "cache_prompt": self.cache_prompt,
            "stream": False,
        }

    # -- generation --------------------------------------------------------------
    def generate(self, prompt_ids: list[int], params: SamplingParams, stop_ids: frozenset[int]) -> GenResult:
        n_ctx = self.n_ctx()
        if not n_ctx:       # without a known ceiling an over-long prompt could be cut silently: refuse (a setup error)
            raise ContextTooLong(f"llama-server at {self.url} does not say how large its context window is "
                                 "(/props has no n_ctx): refusing to generate without a ceiling")
        if len(prompt_ids) + params.max_tokens > n_ctx:
            raise ContextTooLong(f"prompt {len(prompt_ids)} + max_tokens {params.max_tokens} = "
                                 f"{len(prompt_ids) + params.max_tokens} tokens do not fit llama-server's context of {n_ctx}")
        t0 = time.perf_counter()
        r = self.client.post(f"{self.url}/completion", json=self._payload(prompt_ids, params))
        r.raise_for_status()
        wall_ms = (time.perf_counter() - t0) * 1000
        return self.parse_response(r.json(), params, stop_ids, wall_ms)

    @staticmethod
    def parse_response(d: dict[str, Any], params: SamplingParams, stop_ids: frozenset[int], wall_ms: float = 0.0) -> GenResult:
        tokens: list[int] = list(d.get("tokens") or [])
        probs = d.get("completion_probabilities") or d.get("probs") or []
        stop_type = d.get("stop_type")

        stop_token = None
        # cut at the first stop id, wherever the server put it
        for i, t in enumerate(tokens):
            if t in stop_ids:
                stop_token = t
                tokens = tokens[:i]
                break
        if stop_token is None and stop_type == "eos" and probs:
            last = probs[len(tokens)] if len(probs) > len(tokens) else None
            if last is not None and last.get("id") in stop_ids:
                stop_token = last["id"]

        logprobs = None
        if params.n_logprobs > 0:
            logprobs = []
            for e in probs[: len(tokens) + (1 if stop_token is not None else 0)]:
                top = [(int(x["id"]), float(x["logprob"])) for x in e.get("top_logprobs", [])]
                logprobs.append(TokenLogprob(int(e["id"]), float(e["logprob"]), top))

        if stop_type in ("eos", "word"):
            finish = "stop"
        elif stop_type == "limit":
            finish = "length"
        else:
            finish = str(stop_type)
        timings = d.get("timings", {}) or {}
        counts = {k: None if timings.get(k) is None else int(timings[k]) for k in ("prompt_n", "cache_n")}
        return GenResult(
            **counts,
            token_ids=tokens,
            finish_reason=finish,
            stop_token=stop_token,
            prompt_tokens=int(d.get("tokens_evaluated", timings.get("prompt_n", -1))),
            prompt_ms=float(timings.get("prompt_ms", 0.0)),
            decode_ms=float(timings.get("predicted_ms", 0.0)),
            logprobs=logprobs,
            extra={
                "stop_type": stop_type,
                "tokens_cached": d.get("tokens_cached"),
                "truncated": d.get("truncated"),
                "wall_ms": wall_ms,
                # llama.cpp counts the stop token in predicted_n and the first token in prompt_ms: the steps that
                # predicted_ms covers are predicted_n - 1 (backends/base.py, GenResult)
                "decode_steps": max(int(timings.get("predicted_n", len(tokens) + (1 if stop_token is not None else 0))) - 1, 0),
                "predicted_per_second": timings.get("predicted_per_second"),
                "prompt_per_second": timings.get("prompt_per_second"),
            },
        )

    # -- teacher forcing (mechanism test, PREREGISTRATION Decision 17) -------------
    def score_positions(self, prompt_ids: list[int], targets: list[int], top_m: int, *, cache: bool = True,
                        safe_token: int = 0) -> list[list[tuple[int, float]]]:
        """For every i, the ``top_m`` (token id, logprob) of the NEXT token given ``prompt_ids + targets[:i]``.

        One ``/completion`` request per position with ``n_predict=1``. The logprobs are llama-server's pre-sampling
        softmax over the whole vocabulary, in float32. The first request of a call reads its whole prompt with the
        cache off, as generation does (Decision 17, amendment of 2026-12-04). With ``cache`` it is ON for the requests
        after it only: each prefix extends the one before by exactly one token, so only that token is evaluated. With
        ``cache=False`` every position re-reads its whole prefix: the route Decision 17 requires if the cache check
        fails (``samebits.mechanism.cachecheck``). What llama-server says it reused must be exactly that, else the
        call fails. The sampled token is discarded.

        ``safe_token`` (id 0 is "!" in Qwen3.5) is forced to be the sampled token: llama-server returns no
        probabilities at all when the one predicted token is half a UTF-8 character. The bias acts on the sampler's
        copy of the logits, so the reported logprobs are those of the unbiased logits.
        """
        n_ctx = self.n_ctx()
        if not n_ctx or len(prompt_ids) + len(targets) > n_ctx:
            raise ContextTooLong(f"prompt {len(prompt_ids)} + {len(targets)} targets do not fit llama-server's context of {n_ctx}")
        params = SamplingParams(temperature=0.0, max_tokens=1, seed=0, n_logprobs=top_m)
        prefix = list(prompt_ids)
        out: list[list[tuple[int, float]]] = []
        for i, target in enumerate(targets):
            reuse = cache and i > 0
            body = {**self._payload(prefix, params), "cache_prompt": reuse, "logit_bias": [[safe_token, 1000.0]]}
            r = self.client.post(f"{self.url}/completion", json=body)
            r.raise_for_status()
            d = r.json()
            probs = d.get("completion_probabilities") or []
            if d.get("tokens_evaluated") != len(prefix) or d.get("truncated") or len(probs) != 1:
                raise RuntimeError(f"llama-server did not score the {len(prefix)}-token prefix as sent: tokens_evaluated="
                                   f"{d.get('tokens_evaluated')}, truncated={d.get('truncated')}, distributions={len(probs)}")
            reused, expected = (d.get("timings") or {}).get("cache_n"), len(prefix) - 1 if reuse else 0
            if reused != expected:
                raise RuntimeError(f"llama-server reused {reused} cached tokens of the {len(prefix)}-token prefix, "
                                   f"expected {expected}: the scoring route is not the registered one")
            out.append([(int(x["id"]), float(x["logprob"])) for x in probs[0]["top_logprobs"]])
            prefix.append(int(target))
        return out

    def generate_positions(self, prompt_ids: list[int], max_tokens: int, top_m: int,
                           stop_ids: frozenset[int] = frozenset()) -> tuple[list[int], list[list[tuple[int, float]] | None]]:
        """One uninterrupted greedy generation, as the benchmark generates (prompt cache off: prefill, then one-token
        steps), with the ``top_m`` logprobs of every generated token: what the cached route is checked against.

        llama-server reports no distribution for a token that leaves a UTF-8 character unfinished
        (``server-context.cpp:2136-2161``). Such positions, and any that the reported ids do not place uniquely, are
        ``None``. ``stop_ids`` is part of the common signature: llama-server stops on the model's own end tokens.
        """
        n_ctx = self.n_ctx()
        if not n_ctx or len(prompt_ids) + max_tokens > n_ctx:
            raise ContextTooLong(f"prompt {len(prompt_ids)} + max_tokens {max_tokens} do not fit llama-server's context of {n_ctx}")
        params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0, n_logprobs=top_m)
        r = self.client.post(f"{self.url}/completion", json={**self._payload(list(prompt_ids), params), "cache_prompt": False})
        r.raise_for_status()
        d = r.json()
        if d.get("tokens_evaluated") != len(prompt_ids) or d.get("truncated"):
            raise RuntimeError(f"llama-server did not generate from the {len(prompt_ids)}-token prompt as sent: "
                               f"tokens_evaluated={d.get('tokens_evaluated')}, truncated={d.get('truncated')}")
        tokens = [int(t) for t in d.get("tokens") or []]
        entries = d.get("completion_probabilities") or []
        if d.get("stop_type") == "eos" and entries and (not tokens or tokens[-1] != int(entries[-1]["id"])):
            tokens.append(int(entries[-1]["id"]))                # the end token, if the token list leaves it out
        return tokens, self._place(tokens, entries)

    @staticmethod
    def _place(tokens: list[int], entries: list[dict[str, Any]]) -> list[list[tuple[int, float]] | None]:
        """Each reported distribution at the position of its token. The reports are a subsequence of the tokens: a
        position is filled only where the earliest and the latest possible placement agree."""
        ids = [int(e["id"]) for e in entries]
        earliest, i = [], 0
        for t in ids:
            while i < len(tokens) and tokens[i] != t:
                i += 1
            if i == len(tokens):
                raise RuntimeError("llama-server's probabilities do not belong to the tokens it returned")
            earliest.append(i)
            i += 1
        latest, i = [], len(tokens) - 1
        for t in reversed(ids):
            while tokens[i] != t:
                i -= 1
            latest.append(i)
            i -= 1
        out: list[list[tuple[int, float]] | None] = [None] * len(tokens)
        for entry, a, b in zip(entries, earliest, reversed(latest)):
            if a == b:
                out[a] = [(int(x["id"]), float(x["logprob"])) for x in entry["top_logprobs"]]
        return out
