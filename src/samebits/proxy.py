"""OpenAI-compatible parity proxy.

    benchmark --(OpenAI chat API)--> proxy --(token IDs)--> llama-server | mlx-lm
                                       |
                 HF chat template, HF tokenizer, shared tool parser, JSONL trace

One proxy process serves one config (model x runtime x quant). Benchmarks point
their OpenAI base URL at it. Sampling is pinned by the proxy (``--sampling
override``) so every benchmark runs with the same, pre-registered settings; what
the client asked for is still logged.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import json
import logging
import os
import threading
import time
import uuid
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import ledger, toolparse
from .backends.base import Backend, ContextTooLong, SamplingParams
from .canary import BENCH as CANARY_BENCH, SAMPLED, SAMPLED_HEADER, SAMPLED_KEYS
from .chat import ChatRenderer, UnsupportedContent
from .errors import CONTEXT_WINDOW_EXCEEDED

log = logging.getLogger("samebits.proxy")
HARNESS_STATUS = 422     # decoding or parsing failed: a 4xx, so no client treats it as infrastructure (bench/common.py)


@dataclass
class ProxyConfig:
    config_id: str
    sampling: str = "override"          # "override" | "client"
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    max_tokens: int = 2048
    run_seed: int = 0
    n_logprobs: int = 0
    trace_path: str | None = None
    log_prompt_ids: bool = False
    # Registered context window per benchmark whose prompts grow while it runs (Decision 15: BFCL and tau2, 65,536).
    # Checked here, the same for every config, whatever the server's own -c (69,632 where StateCarry's 64k bucket
    # also runs). A request that would cross it ends the conversation as the model's failure (errors.py).
    windows: dict[str, int] = field(default_factory=dict)


def as_sent(obj: Any) -> str:
    """JSON text of a request part that keeps its key order (the canonical trace line sorts keys)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def derive_seed(run_seed: int, prompt_ids: list[int]) -> int:
    """Same prompt -> same seed in every config (common random numbers within a runtime)."""
    return (zlib.crc32(json.dumps(prompt_ids).encode()) ^ (run_seed * 2654435761)) & 0x7FFFFFFF


TRACE_HEADERS = {  # docs/CONTRACTS.md §2: benchmark adapter -> proxy
    "run_id": "x-samebits-run",
    "bench": "x-samebits-bench",
    "item_id": "x-samebits-item",
    "episode_id": "x-samebits-episode",
    "turn": "x-samebits-turn",
}


def trace_context(headers: Any) -> dict[str, Any]:
    """The ``X-Samebits-*`` headers of one request. A missing (or unusable) header is ``None``:
    it is logged as null and never guessed."""
    ctx: dict[str, Any] = {k: (headers.get(h) or None) for k, h in TRACE_HEADERS.items()}
    turn = ctx["turn"]
    ctx["turn"] = int(turn) if isinstance(turn, str) and turn.strip().isdigit() else None
    return ctx


class TraceWriter:
    """Append-only, hash-chained trace (``trace/2``, docs/CONTRACTS.md §3).

    Each event gets ``schema``, ``seq``, ``prev_hash`` and ``hash``. :meth:`close` writes the
    close record and compresses the file to ``<path>.zst``. If ``path`` already holds an
    open (unclosed) trace the chain is continued, so a restarted proxy cannot fork it.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.closed = False
        self.final_path: Path | None = None
        self.n_events = 0
        self.last_hash = ledger.ZERO_HASH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if ledger.zst_path(self.path).exists():
            raise ledger.TraceError(f"{ledger.zst_path(self.path)} exists: that trace is already closed")
        if self.path.exists() and self.path.stat().st_size > 0:
            self.n_events, self.last_hash = ledger.resume_state(self.path)
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")

    def write(self, event: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            if self.closed:
                raise ledger.TraceError("trace is closed")
            sealed = ledger.seal_event(event, self.n_events, self.last_hash)
            self._fh.write(ledger.canonical(sealed) + "\n")
            self._fh.flush()
            self.n_events += 1
            self.last_hash = sealed["hash"]
            return sealed

    def close(self) -> dict[str, Any]:
        """Write the close record, compress, and return ``{n_events, last_hash, path}``. Idempotent."""
        with self.lock:
            if not self.closed:
                self._fh.write(ledger.canonical(ledger.close_record(self.n_events, self.last_hash)) + "\n")
                self._fh.flush()
                os.fsync(self._fh.fileno())
                self._fh.close()
                self.final_path = ledger.compress_trace(self.path)
                self.closed = True
            return self.status()

    def status(self) -> dict[str, Any]:
        return {"path": str(self.final_path or self.path), "n_events": self.n_events,
                "last_hash": self.last_hash, "closed": self.closed}


class Worker:
    """Runs every backend call on ONE thread (MLX streams are thread-local; also
    guarantees requests never overlap, so timings are clean)."""

    def __init__(self) -> None:
        self.pool = cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="samebits-backend")

    def run(self, fn: Callable[..., Any], *a: Any, **kw: Any) -> Any:
        return self.pool.submit(fn, *a, **kw).result()


def create_app(backend: Backend, renderer: ChatRenderer, cfg: ProxyConfig, worker: Worker | None = None) -> FastAPI:
    worker = worker or Worker()
    trace_lock = threading.Lock()
    counter = {"n": 0}
    writer = TraceWriter(cfg.trace_path) if cfg.trace_path else None

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if writer is not None:  # server shutting down: seal the trace so it can be verified
            writer.close()

    app = FastAPI(title="samebits parity proxy", lifespan=lifespan)

    def sampling_for(body: dict[str, Any], prompt_ids: list[int], canary: str | None = None) -> SamplingParams:
        if canary == SAMPLED:       # the sampled canary: the study sampler and seed it names (canary.py)
            return SamplingParams(float(body["temperature"]), float(body["top_p"]), int(body["top_k"]), float(body["min_p"]),
                                  int(body["max_tokens"]), int(body["seed"]), cfg.n_logprobs)
        if canary:  # canary prompts are greedy, whatever sampler the study pins (see canary.py)
            max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or cfg.max_tokens
            return SamplingParams(0.0, 1.0, 0, 0.0, int(max_tokens), derive_seed(0, prompt_ids), cfg.n_logprobs)
        if cfg.sampling == "client":
            temp = body.get("temperature", cfg.temperature)
            top_p = body.get("top_p", cfg.top_p)
            top_k = body.get("top_k", cfg.top_k)
            min_p = body.get("min_p", cfg.min_p)
            max_tokens = body.get("max_completion_tokens") or body.get("max_tokens") or cfg.max_tokens
            seed = body.get("seed")
        else:
            temp, top_p, top_k, min_p, max_tokens, seed = cfg.temperature, cfg.top_p, cfg.top_k, cfg.min_p, cfg.max_tokens, None
        if seed is None:
            seed = derive_seed(cfg.run_seed, prompt_ids)
        n_lp = cfg.n_logprobs
        if body.get("logprobs") and body.get("top_logprobs"):
            n_lp = max(n_lp, int(body["top_logprobs"]))
        return SamplingParams(float(temp), float(top_p), int(top_k), float(min_p), int(max_tokens), int(seed), n_lp)

    def write_trace(rec: dict[str, Any]) -> None:
        if writer is not None:
            writer.write(rec)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/samebits/trace")
    def trace_status() -> dict[str, Any]:
        return writer.status() if writer is not None else {"path": None, "closed": None}

    @app.post("/samebits/trace/close")
    def trace_close() -> JSONResponse:
        """Seal the trace (close record + zstd). The runner calls this when a run ends."""
        if writer is None:
            return JSONResponse({"error": {"message": "no trace configured", "type": "invalid_request_error"}}, 409)
        return JSONResponse(writer.close())

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": cfg.config_id, "object": "model", "owned_by": "samebits"}]}

    @app.get("/samebits/info")
    def info() -> dict[str, Any]:
        return {"config": asdict(cfg), "backend": worker.run(backend.info), "stop_ids": sorted(renderer.stop_ids),
                "enable_thinking": renderer.enable_thinking}

    @app.post("/v1/chat/completions")
    async def chat(request: Request) -> JSONResponse:
        if writer is not None and writer.closed:  # nothing may happen untraced after the run closed
            return JSONResponse({"error": {"message": "trace is closed", "type": "invalid_request_error"}}, 409)
        body = await request.json()
        ctx = trace_context(request.headers)
        if body.get("stream"):
            return JSONResponse({"error": {"message": "stream=true is not supported", "type": "invalid_request_error"}}, 400)
        if (body.get("n") or 1) != 1:
            return JSONResponse({"error": {"message": "n>1 is not supported", "type": "invalid_request_error"}}, 400)
        messages = body.get("messages") or []
        tools = body.get("tools") or None
        tool_choice = body.get("tool_choice", "auto")
        render_tools = None if tool_choice == "none" else tools
        try:
            rendered = renderer.render(messages, render_tools)
        except UnsupportedContent as e:
            return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error"}}, 400)
        except Exception as e:  # template raised (e.g. no user message)
            return JSONResponse({"error": {"message": f"chat template error: {e}", "type": "invalid_request_error"}}, 400)

        canary = None
        if ctx["bench"] == CANARY_BENCH:
            canary = SAMPLED if request.headers.get(SAMPLED_HEADER) == SAMPLED else "greedy"
            if canary == SAMPLED and any(body.get(k) is None for k in SAMPLED_KEYS):
                return JSONResponse({"error": {"message": f"the sampled canary must name {list(SAMPLED_KEYS)}",
                                               "type": "invalid_request_error"}}, 400)
        params = sampling_for(body, rendered.ids, canary=canary)
        window = cfg.windows.get(ctx["bench"]) if ctx["bench"] else None
        if window is not None and len(rendered.ids) + params.max_tokens > window:
            msg = (f"{CONTEXT_WINDOW_EXCEEDED}: prompt {len(rendered.ids)} + max_tokens {params.max_tokens} = "
                   f"{len(rendered.ids) + params.max_tokens} tokens cross the registered {ctx['bench']} window of "
                   f"{window} (episode {ctx['episode_id']}, turn {ctx['turn']}): the conversation ends, scored as failed")
            log.warning(msg)
            return JSONResponse({"error": {"message": msg, "type": CONTEXT_WINDOW_EXCEEDED}}, 400)
        t0 = time.perf_counter()
        try:
            gen = worker.run(backend.generate, rendered.ids, params, renderer.stop_ids)
        except ContextTooLong as e:   # a setup error, never a model failure: answer 400 so the adapter stops
            return JSONResponse({"error": {"message": str(e), "type": "context_length_exceeded"}}, 400)
        wall_ms = (time.perf_counter() - t0) * 1000

        # From here on nothing depends on the machine: a crash is a bug of ours (the decoder or the shared parser on
        # some model output). It must stop the batch (4xx -> exit 1), never be retried as infrastructure and never be
        # scored. Running out of memory stays infrastructure.
        try:
            record, resp = answer(body, ctx, messages, tools, tool_choice, render_tools, rendered, params, gen, wall_ms)
            write_trace(record)
        except (MemoryError, OSError):      # the machine (RAM, disk): infrastructure
            raise
        except Exception as e:
            where = f"run {ctx['run_id']}, episode {ctx['episode_id']}, turn {ctx['turn']}"
            log.exception("harness error after generation (%s)", where)
            return JSONResponse({"error": {"message": f"harness error: decoding, parsing or tracing the reply failed ({where}): "
                                                      f"{type(e).__name__}: {e}", "type": "harness_error"}}, HARNESS_STATUS)
        return JSONResponse(resp)

    def answer(body: dict[str, Any], ctx: dict[str, Any], messages: list[Any], tools: Any, tool_choice: Any, render_tools: Any,
               rendered: Any, params: SamplingParams, gen: Any, wall_ms: float) -> tuple[dict[str, Any], dict[str, Any]]:
        """Decode and parse one generation: (the trace record, the HTTP reply)."""
        text = renderer.decode(gen.token_ids)
        parsed = toolparse.parse(text, render_tools, thinking=renderer.enable_thinking)
        diag = parsed.to_diag()
        if tool_choice not in ("auto", "none", None):
            diag["errors"].append("tool_choice_unenforced")

        tool_calls = [
            {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
             "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
            for c in parsed.valid_calls
        ]
        if tool_calls:
            content = parsed.content or None
            finish = "tool_calls"
        else:
            # nothing usable was parsed: hand back the visible text (malformed markup included)
            content = parsed.content if not parsed.calls else text.split("</think>", 1)[-1].strip()
            finish = "length" if gen.finish_reason == "length" else "stop"
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls:
            message["tool_calls"] = tool_calls
        if parsed.reasoning:
            message["reasoning_content"] = parsed.reasoning

        with trace_lock:
            counter["n"] += 1
            idx = counter["n"]
        completion_tokens = len(gen.token_ids) + (1 if gen.stop_token is not None else 0)
        resp = {
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": cfg.config_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish, "logprobs": None}],
            "usage": {"prompt_tokens": len(rendered.ids), "completion_tokens": completion_tokens,
                      "total_tokens": len(rendered.ids) + completion_tokens},
            "samebits": {"config": cfg.config_id, "request_index": idx, "diagnostics": diag,
                         "backend_finish": gen.finish_reason, "prompt_ms": gen.prompt_ms, "decode_ms": gen.decode_ms},
        }
        record = {
            **ctx,  # run_id, bench, item_id, episode_id, turn (None when the header is missing)
            "ts": time.time(),
            "config": cfg.config_id,
            "request_index": idx,
            "request": {"messages": messages, "tools": tools, "tool_choice": tool_choice,
                        # exactly as sent: the trace is canonical JSON (sorted keys), the chat template prints schemas
                        # and arguments in their key order, so only these strings rebuild the prompt (verify does)
                        "messages_json": as_sent(messages), "tools_json": as_sent(tools) if tools else None,
                        "client_sampling": {k: body.get(k) for k in ("temperature", "top_p", "top_k", "min_p", "max_tokens", "max_completion_tokens", "seed")}},
            "sampling": asdict(params),
            "prompt_sha256": rendered.sha256,
            "prompt_tokens": len(rendered.ids),
            "prompt_ids": rendered.ids if cfg.log_prompt_ids else None,
            "backend_prompt_tokens": gen.prompt_tokens,
            "prompt_n": gen.prompt_n,
            "cache_n": gen.cache_n,
            "output_ids": gen.token_ids,
            "stop_token": gen.stop_token,
            "finish_reason": gen.finish_reason,
            "text": text,
            "parsed": parsed.to_dict(),
            "diagnostics": diag,
            "logprobs": [asdict(x) for x in gen.logprobs] if gen.logprobs else None,
            "prompt_ms": gen.prompt_ms,
            "decode_ms": gen.decode_ms,
            "wall_ms": wall_ms,
            "peak_memory_gb": gen.peak_memory_gb,
            "extra": gen.extra,
        }
        return record, resp

    return app


def parse_windows(items: list[str]) -> dict[str, int]:
    """``["bfcl=65536", "tau2=65536"]`` -> ``{"bfcl": 65536, "tau2": 65536}``."""
    out: dict[str, int] = {}
    for it in items:
        bench, sep, n = it.partition("=")
        if not sep or not bench or not n.isdigit() or int(n) <= 0:
            raise SystemExit(f"--window wants BENCH=TOKENS, got {it!r}")
        out[bench] = int(n)
    return out


def build_backend(args: argparse.Namespace, worker: Worker) -> Backend:
    if args.backend == "llamacpp":
        from .backends.llamacpp import LlamaCppBackend

        return LlamaCppBackend(args.llama_url, cache_prompt=args.cache_prompt)
    if args.backend == "mlx":
        from .backends.mlx_backend import MLXBackend

        if not args.ctx:
            raise SystemExit("--backend mlx needs --ctx: the same token ceiling as that config's llama-server -c")
        return worker.run(lambda: MLXBackend(args.mlx_model, fp32_head=args.fp32_head, n_ctx=args.ctx))  # load on the worker thread
    raise SystemExit(f"unknown backend {args.backend}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["llamacpp", "mlx"], required=True)
    ap.add_argument("--tokenizer", required=True, help="original HF checkpoint dir (template + tokenizer)")
    ap.add_argument("--config-id", required=True, help="e.g. qwen35-4b/gguf/Q4_K_M")
    ap.add_argument("--llama-url", default="http://127.0.0.1:8081")
    ap.add_argument("--cache-prompt", action="store_true", help="llama.cpp prompt cache (faster, less deterministic)")
    ap.add_argument("--mlx-model")
    ap.add_argument("--ctx", type=int, help="MLX only (required): refuse prompt + max_tokens above this, as llama-server's -c does")
    ap.add_argument("--fp32-head", action="store_true",
                    help="MLX only: final norm and LM head in float32 (decision 5, config *-fp32head)")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--sampling", choices=["override", "client"], default="override")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--min-p", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--window", action="append", default=[], metavar="BENCH=TOKENS",
                    help="registered context window of a benchmark (Decision 15); repeatable")
    ap.add_argument("--run-seed", type=int, default=0)
    ap.add_argument("--logprobs", type=int, default=0, help="record top-N logprobs per token in the trace")
    ap.add_argument("--trace", help="JSONL trace path")
    ap.add_argument("--log-prompt-ids", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args(argv)

    import uvicorn

    worker = Worker()
    backend = build_backend(args, worker)
    renderer = ChatRenderer.from_pretrained(args.tokenizer, enable_thinking=args.enable_thinking)
    cfg = ProxyConfig(
        config_id=args.config_id, sampling=args.sampling, temperature=args.temperature, top_p=args.top_p,
        top_k=args.top_k, min_p=args.min_p, max_tokens=args.max_tokens, run_seed=args.run_seed,
        n_logprobs=args.logprobs, trace_path=args.trace, log_prompt_ids=args.log_prompt_ids,
        windows=parse_windows(args.window),
    )
    app = create_app(backend, renderer, cfg, worker)
    print(json.dumps({"config": asdict(cfg), "stop_ids": sorted(renderer.stop_ids), "pid": os.getpid()}))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
