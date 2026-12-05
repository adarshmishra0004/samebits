"""MLX backend: runs mlx-lm in-process, driving generate_step directly so stopping,
sampling and logprobs are under our control.

MLX streams are thread-local: construct AND call this backend from the same thread
(the proxy runs every backend call on one dedicated worker thread).

Timing means exactly what it means for llama.cpp (``backends/base.py``, ``GenResult``): ``prompt_ms`` runs
until the first generated token exists (prefill + that token), ``decode_ms`` from there to the last token
(the stop token included), and ``extra["decode_steps"]`` says how many forward steps ``decode_ms`` covers.

Sensitivity arm (PREREGISTRATION decision 5, ``fp32_head=True``): the final RMSNorm and the LM head run in
float32, from the SAME quantized weights, so the logits are not rounded to bfloat16.
"""
from __future__ import annotations

import importlib
import time
from typing import Any

from .base import ContextTooLong, GenResult, SamplingParams, TokenLogprob


def apply_fp32_head(model: Any) -> dict[str, Any]:
    """Run the final RMSNorm and the LM head of a (quantized) mlx-lm model in float32, in place.

    The hidden state coming out of the last layer is cast to float32, normalized with the weight cast to float32
    (lossless: bfloat16 values are exactly representable), and multiplied with the head's own quantized weights
    using float32 scales and biases, so the logits are float32 instead of bfloat16. The weights are not changed.
    Handles a tied head (``embed_tokens.as_linear``) and a separate ``lm_head``. Returns what was patched.
    """
    import mlx.core as mx
    import mlx.nn as nn

    lm = getattr(model, "language_model", model)
    inner = lm.model
    f32 = mx.float32

    class Fp32RMSNorm(nn.Module):
        def __init__(self, norm: Any):
            super().__init__()
            self.weight = norm.weight.astype(f32)
            self.eps = norm.eps

        def __call__(self, x: Any) -> Any:
            return mx.fast.rms_norm(x.astype(f32), self.weight, self.eps)

    def head_fn(layer: Any):
        """x -> x @ W.T in float32, for a (Quantized)Embedding's as_linear or a (Quantized)Linear."""
        if hasattr(layer, "scales"):           # quantized: keep the packed weights, widen scales and biases
            w = layer["weight"]
            scales = layer["scales"].astype(f32)
            biases = layer["biases"].astype(f32) if layer.get("biases") is not None else None
            kw = dict(transpose=True, group_size=layer.group_size, bits=layer.bits)
            if hasattr(layer, "mode"):
                kw["mode"] = layer.mode
            return lambda x: mx.quantized_matmul(x.astype(f32), w, scales=scales, biases=biases, **kw)
        w32 = layer.weight.astype(f32)
        return lambda x: x.astype(f32) @ w32.T

    inner.norm = Fp32RMSNorm(inner.norm)
    patched = {"norm": "float32"}
    if getattr(lm.args, "tie_word_embeddings", False):
        inner.embed_tokens.as_linear = head_fn(inner.embed_tokens)
        patched["head"] = "tied embedding, float32 matmul"
    else:
        fn = head_fn(lm.lm_head)

        class Fp32Head(nn.Module):
            def __call__(self, x: Any) -> Any:
                return fn(x)

        lm.lm_head = Fp32Head()
        patched["head"] = "lm_head, float32 matmul"
    return patched


# ------------------------------------------------------------------ the study sampler (PREREGISTRATION decision 18)
def study_logits(mx: Any, logprobs: Any, *, temperature: float, top_k: int, top_p: float, min_p: float) -> tuple[Any, Any]:
    """The sampler chain on one position, in llama.cpp's order and with its semantics
    (``samplers = ["temperature", "top_k", "top_p", "min_p"]``; third_party/llama.cpp at 1715275, src/llama-sampler.cpp):

    * temperature (``llama_sampler_temp_impl``, l.266): logit / T;
    * top-k (``llama_sampler_top_k_impl``, l.322): the k largest;
    * top-p (``llama_sampler_top_p_apply``, l.1556): softmax over the survivors, sorted descending, keep up to and
      including the first token at which the cumulative mass reaches p, at least one;
    * min-p (``llama_sampler_min_p_apply``, l.1756): keep logit >= largest + log(min_p);
    * the draw (``llama_sampler_dist_apply``, l.1157) is from the softmax of what is left, i.e. renormalised.

    ``logprobs`` is what mlx-lm hands a sampler: the logits shifted by a constant (the same softmax after / T).
    Everything is computed in float32. Returns ``(ids, logits)`` of the top-k survivors, best first, shape
    ``(..., k)``; a position removed by top-p or min-p has logit -inf. ``temperature`` must be > 0."""
    x = logprobs.astype(mx.float32) / temperature
    vocab = x.shape[-1]
    if 0 < top_k < vocab:
        ids = mx.argpartition(-x, kth=top_k - 1, axis=-1)[..., :top_k]
    else:
        ids = mx.broadcast_to(mx.arange(vocab), x.shape)
    vals = mx.take_along_axis(x, ids, axis=-1)
    order = mx.argsort(-vals, axis=-1)
    ids, vals = mx.take_along_axis(ids, order, axis=-1), mx.take_along_axis(vals, order, axis=-1)
    first = mx.arange(vals.shape[-1]) == 0                     # at least one token always survives
    keep = mx.ones(vals.shape, dtype=mx.bool_)
    if top_p < 1.0:
        probs = mx.softmax(vals, axis=-1, precise=True)
        before = mx.concatenate([mx.zeros_like(probs[..., :1]), mx.cumsum(probs, axis=-1)[..., :-1]], axis=-1)
        keep = (before < top_p) | first                        # "the cumulative mass before it has not reached p yet"
    if min_p > 0.0:
        keep = keep & ((vals >= vals[..., :1] + mx.log(mx.array(min_p, dtype=mx.float32))) | first)
    return ids, mx.where(keep, vals, mx.array(-mx.inf, dtype=mx.float32))


def study_sampler(mx: Any, *, temperature: float, top_k: int, top_p: float, min_p: float) -> Any:
    """A ``generate_step`` sampler over :func:`study_logits`. Replaces mlx-lm's ``make_sampler``, whose order (top-p on
    the whole vocabulary, then top-k, then temperature) is another distribution. The pinned library is not changed.
    The draw uses MLX's global random state, which :meth:`MLXBackend.generate` seeds per request."""
    def sample(logprobs: Any) -> Any:
        ids, logits = study_logits(mx, logprobs, temperature=temperature, top_k=top_k, top_p=top_p, min_p=min_p)
        choice = mx.random.categorical(logits, axis=-1)
        return mx.take_along_axis(ids, choice[..., None], axis=-1).squeeze(-1)

    return sample


class MLXBackend:
    name = "mlx"

    n_ctx: int | None = None      # the token ceiling: the same number as llama-server's -c for this config

    def __init__(self, model_path: str, *, prefill_step_size: int = 2048, fp32_head: bool = False, n_ctx: int | None = None):
        import mlx.core as mx
        from mlx_lm import load

        self.mx = mx
        self._gen = importlib.import_module("mlx_lm.generate")
        self._samp = importlib.import_module("mlx_lm.sample_utils")
        self.model_path = model_path
        self.model, self.tokenizer = load(model_path)
        self.prefill_step_size = prefill_step_size
        self.fp32_head = fp32_head
        self.n_ctx = n_ctx
        self.fp32_head_patch = apply_fp32_head(self.model) if fp32_head else None

    def tokenize(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def info(self) -> dict[str, Any]:
        import mlx
        import mlx_lm

        return {
            "backend": self.name,
            "model_path": self.model_path,
            "mlx": getattr(mlx.core, "__version__", None) or getattr(mlx, "__version__", None),
            "mlx_lm": mlx_lm.__version__,
            "fp32_head": self.fp32_head,
            "n_ctx": self.n_ctx,
        }

    def check_context(self, n_prompt: int, max_tokens: int) -> None:
        """MLX would grow its cache without limit; llama-server stops at ``-c``. The study holds both to one ceiling
        and refuses the same way (backends/llamacpp.py). The proxy always sets it; None only for direct library use."""
        if self.n_ctx is not None and n_prompt + max_tokens > self.n_ctx:
            raise ContextTooLong(f"prompt {n_prompt} + max_tokens {max_tokens} = {n_prompt + max_tokens} tokens do not "
                                 f"fit the context of {self.n_ctx}")

    def _peak(self) -> float | None:
        fn = getattr(self.mx, "get_peak_memory", None)
        return fn() / 1e9 if fn else None

    def generate(self, prompt_ids: list[int], params: SamplingParams, stop_ids: frozenset[int]) -> GenResult:
        self.check_context(len(prompt_ids), params.max_tokens)
        mx = self.mx
        if params.seed is not None:
            mx.random.seed(params.seed)
        reset = getattr(mx, "reset_peak_memory", None)
        if reset:
            reset()
        if params.greedy:
            sampler = self._samp.make_sampler(temp=0.0)       # mlx-lm's argmax, as before
        else:
            sampler = study_sampler(mx, temperature=params.temperature, top_k=params.top_k, top_p=params.top_p, min_p=params.min_p)
        out: list[int] = []
        lps: list[TokenLogprob] | None = [] if params.n_logprobs > 0 else None
        finish, stop_token = "length", None
        t0 = time.perf_counter()
        t_first = None
        n_steps = 0                      # tokens produced after the first one, the stop token included
        steps = self._gen.generate_step(
            mx.array(prompt_ids),
            self.model,
            max_tokens=params.max_tokens,
            sampler=sampler,
            prefill_step_size=self.prefill_step_size,
        )
        for tok, logprobs in steps:
            tok = int(tok.item()) if hasattr(tok, "item") else int(tok)
            if t_first is None:
                t_first = time.perf_counter()     # the first token exists: prefill is over (llama.cpp's t_prompt_last)
            else:
                n_steps += 1
            if lps is not None:
                k = params.n_logprobs
                lp = logprobs.reshape(-1).astype(mx.float32)
                idx = mx.argpartition(-lp, kth=k - 1)[:k]
                vals = lp[idx]
                pairs = sorted(zip(idx.tolist(), vals.tolist()), key=lambda x: -x[1])
                lps.append(TokenLogprob(tok, float(lp[tok].item()), [(int(i), float(v)) for i, v in pairs]))
            if tok in stop_ids:
                finish, stop_token = "stop", tok
                break
            out.append(tok)
        t1 = time.perf_counter()
        # generate_step dispatches the NEXT token before it yields the current one, so a step is still running on
        # the GPU when we stop. Let it finish outside the timers: otherwise it lands in the next call's prompt_ms.
        close = getattr(steps, "close", None)
        if close:
            close()
        sync = getattr(mx, "synchronize", None)
        if sync:
            sync()
        t_first = t_first or t1
        return GenResult(
            token_ids=out,
            finish_reason=finish,
            stop_token=stop_token,
            prompt_tokens=len(prompt_ids),  # generate_step consumes exactly the array we pass
            prompt_ms=(t_first - t0) * 1000,  # prefill + the first token (= llama.cpp's prompt_ms)
            decode_ms=(t1 - t_first) * 1000,  # the first token -> the last one, stop token included (= predicted_ms)
            logprobs=lps,
            peak_memory_gb=self._peak(),
            extra={"wall_ms": (t1 - t0) * 1000, "decode_steps": n_steps, "fp32_head": self.fp32_head},
        )

    # -- teacher forcing (mechanism test, PREREGISTRATION Decision 17) -------------
    def score_positions(self, prompt_ids: list[int], targets: list[int], top_m: int, *,
                        chunk: int = 256) -> list[list[tuple[int, float]]]:
        """For every i, the ``top_m`` (token id, logprob) of the NEXT token given ``prompt_ids + targets[:i]``.

        One pass over the sequence: the prompt without its last token is prefilled in ``prefill_step_size`` chunks,
        as ``generate_step`` does; then the last prompt token and ``targets[:-1]`` go through in chunks of ``chunk``,
        each row giving one distribution. ``chunk=1`` is the computation of generation itself, step by step. The logits
        (bfloat16 as shipped, float32 with ``fp32_head``) are cast to float32 BEFORE they are normalised
        (``generate_step`` normalises in the logits' own dtype).
        """
        mx = self.mx
        if not prompt_ids:
            raise ValueError("an empty prompt")
        self.check_context(len(prompt_ids), len(targets))
        cache = importlib.import_module("mlx_lm.models.cache").make_prompt_cache(self.model)
        head = list(prompt_ids[:-1])
        for a in range(0, len(head), self.prefill_step_size):
            self.model(mx.array(head[a:a + self.prefill_step_size])[None], cache=cache)
            mx.eval([c.state for c in cache])
            mx.clear_cache()
        tail = [prompt_ids[-1], *targets[:-1]] if targets else []
        out: list[list[tuple[int, float]]] = []
        for a in range(0, len(tail), chunk):
            logits = self.model(mx.array(tail[a:a + chunk])[None], cache=cache)[0].astype(mx.float32)
            lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            m = min(top_m, lp.shape[-1])
            idx = mx.argpartition(-lp, kth=m - 1, axis=-1)[:, :m]
            vals = mx.take_along_axis(lp, idx, axis=-1)
            mx.eval(idx, vals, [c.state for c in cache])
            for ids, values in zip(idx.tolist(), vals.tolist()):
                out.append(sorted(zip(ids, values), key=lambda x: (-x[1], x[0])))
            if a % 256 < chunk:                                  # every 256 positions, as generate_step does
                mx.clear_cache()
        return out

    def generate_positions(self, prompt_ids: list[int], max_tokens: int, top_m: int,
                           stop_ids: frozenset[int] = frozenset()) -> tuple[list[int], list[list[tuple[int, float]]]]:
        """One uninterrupted greedy generation through mlx-lm's ``generate_step``, as ``generate`` drives it, with the
        ``top_m`` logprobs of every generated token: what forced one-token scoring is checked against. They are
        normalised in float32 from each step's raw logits, read by a logits processor that changes nothing
        (``generate_step`` itself normalises in the logits' own dtype)."""
        self.check_context(len(prompt_ids), max_tokens)
        mx = self.mx
        kept: list[tuple[Any, Any]] = []

        def keep(tokens: Any, logits: Any) -> Any:
            row = logits.reshape(-1).astype(mx.float32)
            lp = row - mx.logsumexp(row)
            m = min(top_m, lp.shape[-1])
            idx = mx.argpartition(-lp, kth=m - 1)[:m]
            kept.append((idx, lp[idx]))
            return logits

        steps = self._gen.generate_step(mx.array(prompt_ids), self.model, max_tokens=max_tokens,
                                        sampler=self._samp.make_sampler(temp=0.0), logits_processors=[keep],
                                        prefill_step_size=self.prefill_step_size)
        tokens: list[int] = []
        for tok, _ in steps:
            tokens.append(int(tok.item()) if hasattr(tok, "item") else int(tok))
            if tokens[-1] in stop_ids:
                break
        close = getattr(steps, "close", None)
        if close:
            close()
        out = []
        for idx, values in kept[: len(tokens)]:                  # generate_step works one step ahead
            mx.eval(idx, values)
            out.append(sorted(zip(idx.tolist(), values.tolist()), key=lambda x: (-x[1], x[0])))
        sync = getattr(mx, "synchronize", None)
        if sync:
            sync()
        return tokens, out
