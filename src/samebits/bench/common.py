"""Pieces every benchmark adapter shares: proxy client with the X-Samebits-* headers, ids,
results.jsonl writing, item-list hashing. Needs only httpx + pyyaml (imports in every venv)."""
from __future__ import annotations

import argparse
import contextvars
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ..errors import CONTEXT_WINDOW_EXCEEDED, ContextWindowExceeded, InfrastructureError
from ..gemini import repo_root

# ---------------------------------------------------------------- ids (CONTRACTS §1)


def episode_id(bench: str, item_id: str, seed: int) -> str:
    return f"{bench}:{item_id}:s{seed}"


def make_run_id(config_id: str, seed: int, bench: str, now: float | None = None) -> str:
    ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime(now))
    return f"{ts}-{config_id.replace('/', '_')}-s{seed}-{bench}"


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- episode context + proxy client


@dataclass
class Episode:
    """The identity of the episode currently running; becomes the request headers (CONTRACTS §2)."""

    run_id: str
    bench: str
    item_id: str
    seed: int
    turn: int = 0                       # 0-based index of the next model call within this episode
    infra_retries: list[dict[str, Any]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def episode_id(self) -> str:
        return episode_id(self.bench, self.item_id, self.seed)

    def next_headers(self) -> dict[str, str]:
        with self._lock:
            t = self.turn
            self.turn += 1
        return {"X-Samebits-Run": self.run_id, "X-Samebits-Bench": self.bench, "X-Samebits-Item": self.item_id,
                "X-Samebits-Episode": self.episode_id, "X-Samebits-Turn": str(t)}

    @property
    def n_model_calls(self) -> int:
        return self.turn


_current: contextvars.ContextVar[Episode | None] = contextvars.ContextVar("samebits_episode", default=None)
# Fallback for worker threads that do not inherit the context (tau2 may run a task in a pool thread).
_global_current: Episode | None = None


def set_episode(ep: Episode | None) -> None:
    global _global_current
    _current.set(ep)
    _global_current = ep


def current_episode() -> Episode | None:
    return _current.get() or _global_current


class ProxyError(RuntimeError):
    """The proxy answered, or failed to answer, in a way the adapter cannot use."""


class ProxyUnavailable(ProxyError, InfrastructureError):
    """The proxy is unreachable, timed out, or failed on its side (502/503/504 after retries, or 500): the
    machinery, not the model. The adapter must abort with exit 75; it must never score this as a model failure."""


class ProxyBadRequest(ProxyError):
    """The proxy refused the request (4xx): a harness bug (template cannot render the prompt, context does not
    fit...). Not retryable, not a model failure: the adapter must stop with a plain error (exit 1)."""


def _error_of(r: Any) -> dict[str, Any]:
    """The ``error`` object of a proxy error response, or ``{}``."""
    try:
        err = r.json().get("error")
    except Exception:
        return {}
    return err if isinstance(err, dict) else {}


INFRA_STATUSES = (500, 502, 503, 504)
RETRY_STATUSES = (502, 503, 504)       # worth one more try on the same turn; a 500 is not (it repeats)


class ProxyClient:
    """OpenAI-compatible client for samebits.proxy. Retries only infrastructure failures
    (connection errors, timeouts, 502/503/504), logs each one, never depends on the model's answer.
    A failure that outlives the retries raises :class:`ProxyUnavailable`; a 4xx raises :class:`ProxyBadRequest`."""

    def __init__(self, base_url: str, *, timeout: float = 900.0, max_infra_retries: int = 2,
                 retry_sleep: float = 3.0, transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        if self.base_url.endswith("/v1"):
            self.base_url = self.base_url[:-3]
        self.max_infra_retries = max_infra_retries
        self.retry_sleep = retry_sleep
        self._http = httpx.Client(timeout=timeout, transport=transport)

    def close(self) -> None:
        self._http.close()

    def health(self) -> dict[str, Any]:
        r = self._http.get(f"{self.base_url}/health")
        r.raise_for_status()
        return r.json()

    def info(self) -> dict[str, Any]:
        r = self._http.get(f"{self.base_url}/samebits/info")
        r.raise_for_status()
        return r.json()

    def chat(self, body: dict[str, Any], episode: Episode | None = None) -> dict[str, Any]:
        """POST /v1/chat/completions with the episode's X-Samebits-* headers."""
        ep = episode or current_episode()
        headers = ep.next_headers() if ep else {}
        attempt = 0
        while True:
            try:
                r = self._http.post(f"{self.base_url}/v1/chat/completions", json=body, headers=headers)
            except httpx.HTTPError as e:
                reason = f"{type(e).__name__}"
            else:
                if r.status_code == 200:
                    return r.json()
                if r.status_code not in INFRA_STATUSES:
                    err = _error_of(r)
                    if r.status_code == 400 and err.get("type") == CONTEXT_WINDOW_EXCEEDED:
                        raise ContextWindowExceeded(str(err.get("message") or CONTEXT_WINDOW_EXCEEDED)[:400])
                    raise ProxyBadRequest(f"proxy HTTP {r.status_code}: {r.text[:500]}")
                reason = f"http_{r.status_code}"
                if r.status_code not in RETRY_STATUSES:
                    raise ProxyUnavailable(f"proxy failed on its side ({reason}): {r.text[:300]}")
            if attempt >= self.max_infra_retries:
                raise ProxyUnavailable(f"proxy unreachable or failing after {attempt} infra retries ({reason})")
            attempt += 1
            if ep:
                ep.infra_retries.append({"reason": reason, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            time.sleep(self.retry_sleep)


# ---------------------------------------------------------------- results.jsonl (CONTRACTS §6)

RESULT_REQUIRED = ("episode_id", "item_id", "category", "seed", "official", "success", "n_model_calls", "expected")


def validate_result(rec: dict[str, Any], bench: str) -> None:
    missing = [k for k in RESULT_REQUIRED if k not in rec]
    if missing:
        raise ValueError(f"results.jsonl record missing {missing}")
    if bench == "tau2":
        for k in ("sim_calls", "sim_cache_hits", "sim_cost_usd"):
            if k not in rec:
                raise ValueError(f"tau2 record missing {k}")
    if not isinstance(rec["success"], bool):
        raise ValueError("success must be a bool")


class ResultsWriter:
    """Append-only results.jsonl; resumable (skips episodes already present)."""

    def __init__(self, path: str | Path, bench: str):
        self.path = Path(path)
        self.bench = bench
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[str] = set()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    self.done.add(json.loads(line)["episode_id"])

    def write(self, rec: dict[str, Any]) -> None:
        validate_result(rec, self.bench)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self.done.add(rec["episode_id"])


# ---------------------------------------------------------------- the runner's adapter contract
def add_runner_args(ap: argparse.ArgumentParser) -> None:
    """The flags ``samebits.runner.SubprocessAdapter`` passes: ``--endpoint --items --seed --run-id --out-dir``.
    (``--config-id`` is optional and only used to run an adapter by hand.)"""
    ap.add_argument("--endpoint", help="the proxy's OpenAI base URL (ending in /v1)")
    ap.add_argument("--out-dir", help="run folder: results.jsonl goes here (default runs/<run_id>)")
    ap.add_argument("--config-id", help="config id; only for running an adapter by hand")


def endpoint_to_proxy_url(endpoint: str) -> str:
    """``http://127.0.0.1:8100/v1`` -> ``http://127.0.0.1:8100``."""
    e = endpoint.rstrip("/")
    return e[:-3] if e.endswith("/v1") else e


def emit_summary(summary: dict[str, Any]) -> None:
    """The adapter's last stdout line: one JSON object on ONE line (the runner reads only the last line).
    May carry ``{"simulator": {provider, model, temperature}}`` for run.json."""
    import sys

    sys.stdout.flush()
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")), flush=True)


def load_items_file(path: str | Path) -> list[Any]:
    """An item list file as the runner reads it: a list, or ``{"items": [...]}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["items"] if isinstance(data, dict) else data


def item_allowed_for_model(item: Any, model: str | None) -> bool:
    """Per-model filtering: an item may carry ``"models": [...]`` (only these models run it)."""
    if not isinstance(item, dict) or model is None or not item.get("models"):
        return True
    return model in item["models"]


def load_benchmarks_config() -> dict[str, Any]:
    import yaml

    return yaml.safe_load((repo_root() / "configs" / "benchmarks.yaml").read_text(encoding="utf-8"))
