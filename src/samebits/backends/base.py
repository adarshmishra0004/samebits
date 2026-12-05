"""Backend interface: token IDs in, token IDs (+ logprobs, timings) out.

Backends never see chat messages and never parse anything. That keeps templating,
decoding and tool parsing identical across runtimes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


class ContextTooLong(RuntimeError):
    """prompt + max_tokens does not fit the server's context window. A setup error (the runner sizes the window
    from the item list): it must stop the run loudly, never silently truncate what the model could say."""


@dataclass
class SamplingParams:
    temperature: float = 0.0  # 0 => greedy
    top_p: float = 1.0        # 1 => off
    top_k: int = 0            # 0 => off
    min_p: float = 0.0        # 0 => off
    max_tokens: int = 2048
    seed: int | None = None
    n_logprobs: int = 0       # top-N raw (pre-sampling) logprobs per generated token

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0


@dataclass
class TokenLogprob:
    id: int
    logprob: float
    top: list[tuple[int, float]]  # (token id, logprob), best first


@dataclass
class GenResult:
    """What a backend returns. ``prompt_ms`` and ``decode_ms`` mean the same in every backend (llama.cpp's own
    definition, which MLX is made to follow):

    * ``prompt_ms``: from the start of the call until the FIRST generated token exists (prefill + that token).
    * ``decode_ms``: from the first token until the last token, the stop token included.
    * ``extra["decode_steps"]``: the number of forward steps ``decode_ms`` covers, i.e. tokens generated after the
      first one, the stop token included. Decode tok/s = ``decode_steps / decode_ms`` in every backend.
    """

    token_ids: list[int]              # generated tokens, stop token excluded
    finish_reason: str                # "stop" | "length"
    stop_token: int | None
    prompt_tokens: int                # as reported by the backend (parity check)
    prompt_ms: float
    decode_ms: float
    logprobs: list[TokenLogprob] | None = None
    peak_memory_gb: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    # llama.cpp's own counts (``timings.prompt_n`` / ``cache_n``): prompt tokens evaluated, and taken from the prompt
    # cache. ``cache_n == 0`` is the proof that the cache is off. None where the runtime has no such count (MLX).
    prompt_n: int | None = None
    cache_n: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Backend(Protocol):
    name: str

    def generate(self, prompt_ids: list[int], params: SamplingParams, stop_ids: frozenset[int]) -> GenResult: ...

    def info(self) -> dict[str, Any]: ...
