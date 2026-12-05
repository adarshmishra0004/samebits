"""Guarded Gemini client: the ONLY code in this repo allowed to call the Gemini API.

Why it exists: the Gemini API costs the user money (CLAUDE.md rule 9). It is used by
exactly one thing, the tau2-bench *user simulator*. Every call goes through
:class:`GuardedGemini`, which enforces ``configs/api_budget.yaml``:

    1. cache lookup   sha256(model, params, system, tools, messages) -> cache/gemini/
    2. cap check      cumulative spend in runs/api_ledger.jsonl + this call's worst case
                      must stay under the active cap (dev_smoke / pilot / main)
    3. the call       HTTPS POST, key in the ``x-goog-api-key`` header (never in a URL)
    4. cache write
    5. ledger line    time, phase, tokens in/out, est. cost, cache hit (never the key)

Modes (env ``SAMEBITS_SIM``):
    ``mock``    (default) scripted replies, no network, no cache, no ledger, $0.
    ``gemini``  real calls. Also needs ``SAMEBITS_API_PHASE`` = dev_smoke | pilot | main.

Design choices that protect the user's money:
    * Caps are on TOTAL cumulative spend over every phase and session (the ledger is
      one file). A phase cap therefore also counts spend from earlier phases.
    * Real calls are refused when the pricing in api_budget.yaml is null (the cap
      cannot be enforced without a price) or when the active cap is null.
    * The cap check and the call run under one inter-process file lock, so two
      processes can never both pass the check and jointly cross the cap.
    * Worst case of a call = estimated input tokens (deliberately pessimistic) +
      2 x max_output_tokens (room for thinking tokens, which are billed as output). The thinking level is pinned
      in the config and sent explicitly (generationConfig.thinkingConfig.thinkingLevel).
    * The key is read lazily, kept in one private attribute, and scrubbed from every
      exception message. Nothing here prints or logs it.

Only ``httpx`` and ``pyyaml`` are needed, so this module imports in every venv.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Generator

import httpx
import yaml

try:  # POSIX only; the study runs on macOS
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger("samebits.gemini")

API_BASE = "https://generativelanguage.googleapis.com/v1beta"
PHASES = ("dev_smoke", "pilot", "main")
ENV_SIM = "SAMEBITS_SIM"
ENV_PHASE = "SAMEBITS_API_PHASE"
ENV_KEY = "GEMINI_API_KEY"
DUMMY_SIGNATURE = "skip_thought_signature_validator"  # documented escape hatch for Gemini 3 replay


# --------------------------------------------------------------------------- errors
class GeminiError(RuntimeError):
    """Base class. Messages are scrubbed of the API key before they are raised."""


class BudgetExceeded(GeminiError):
    """The call would cross the active cap (or no usable cap/price is configured)."""


class KeyNotFound(GeminiError):
    pass


class GeminiHTTPError(GeminiError):
    def __init__(self, status: int, message: str):
        super().__init__(f"Gemini API HTTP {status}: {message}")
        self.status = status


# --------------------------------------------------------------------------- paths / config
def repo_root() -> Path:
    env = os.environ.get("SAMEBITS_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Budget:
    model: str
    temperature: float
    max_output_tokens: int
    thinking_level: str | None    # sent as generationConfig.thinkingConfig.thinkingLevel; None = not sent
    caps_usd: dict[str, float | None]
    price_in: float | None          # USD per 1M input tokens
    price_out: float | None         # USD per 1M output tokens (thinking tokens included)
    cache_dir: Path
    ledger: Path
    reuse_cache: bool = True

    @classmethod
    def load(cls, path: str | Path | None = None, root: Path | None = None) -> "Budget":
        root = root or repo_root()
        path = Path(path) if path else root / "configs" / "api_budget.yaml"
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw, root)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], root: Path | None = None) -> "Budget":
        root = root or repo_root()
        if raw.get("provider", "gemini") != "gemini":
            raise GeminiError(f"api_budget.yaml provider must be gemini, got {raw.get('provider')!r}")
        model = str(raw["model"])
        if "latest" in model:
            raise GeminiError(f"model {model!r} is a floating alias; pin a version")
        pricing = raw.get("pricing_usd_per_million_tokens") or {}
        cache = raw.get("cache") or {}

        def _p(v: Any) -> Path:
            p = Path(v)
            return p if p.is_absolute() else root / p

        return cls(
            model=model,
            temperature=float(raw.get("temperature", 0)),
            max_output_tokens=int(raw.get("max_output_tokens", 512)),
            thinking_level=None if raw.get("thinking_level") is None else str(raw["thinking_level"]),
            caps_usd=dict(raw.get("caps_usd") or {}),
            price_in=None if pricing.get("input") is None else float(pricing["input"]),
            price_out=None if pricing.get("output") is None else float(pricing["output"]),
            cache_dir=_p(cache.get("dir", "cache/gemini")),
            ledger=_p(raw.get("ledger", "runs/api_ledger.jsonl")),
            reuse_cache=bool(cache.get("reuse_across_configs", True)),
        )


# --------------------------------------------------------------------------- key handling
def _parse_env_assignment(text: str, var: str) -> str | None:
    """Pull ``var`` out of a dotenv/shell-style file. Reads only the one variable."""
    pat = re.compile(rf"^\s*(?:export\s+)?{re.escape(var)}\s*=\s*(.*?)\s*$")
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = pat.match(line)
        if m:
            val = m.group(1)
            if len(val) >= 2 and val[0] == val[-1] and val[0] in "'\"":
                val = val[1:-1]
            else:
                val = val.split(" #", 1)[0].strip()
            return val or None
    return None


def resolve_key(root: Path | None = None) -> str:
    """GEMINI_API_KEY in the environment wins; else the file+variable named in .env.local.

    The returned string must never be printed, logged or written anywhere.
    """
    env = os.environ.get(ENV_KEY)
    if env:
        return env
    root = root or repo_root()
    local = root / ".env.local"
    if not local.is_file():
        raise KeyNotFound(f"no {ENV_KEY} in the environment and no {local.name}")
    text = local.read_text(encoding="utf-8")
    env_file = _parse_env_assignment(text, "SAMEBITS_GEMINI_ENV_FILE")
    key_var = _parse_env_assignment(text, "SAMEBITS_GEMINI_KEY_VAR")
    if not env_file or not key_var:
        raise KeyNotFound(".env.local must define SAMEBITS_GEMINI_ENV_FILE and SAMEBITS_GEMINI_KEY_VAR")
    path = Path(env_file).expanduser()
    if not path.is_file():
        raise KeyNotFound("the key file named in .env.local does not exist")
    key = _parse_env_assignment(path.read_text(encoding="utf-8"), key_var)
    if not key:
        raise KeyNotFound(f"variable {key_var} not found in the key file named in .env.local")
    return key


def redact(text: str, key: str | None) -> str:
    if key:
        text = text.replace(key, "***")
    return re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "***", text)  # belt and braces: Google key shape


_KEY_NAME = re.compile(r"(GEMINI|GOOGLE|GENAI).*(KEY|TOKEN|CREDENTIAL)|^GOOGLE_APPLICATION_CREDENTIALS$|^OPENAI_API_KEY$|"
                       r"^ANTHROPIC_API_KEY$", re.I)


def scrub_environment(key: str | None = None) -> list[str]:
    """Remove API keys from os.environ (by name pattern, and any variable whose value equals ``key``).
    Returns the variable NAMES removed, never values."""
    removed = []
    for name, value in list(os.environ.items()):
        if _KEY_NAME.search(name) or (key and value == key):
            del os.environ[name]
            removed.append(name)
    return removed


def environment_is_clean(key: str | None = None) -> list[str]:
    """Names of variables that still look like API keys (empty list = clean)."""
    return [n for n, v in os.environ.items() if _KEY_NAME.search(n) or (key and v == key)]


# --------------------------------------------------------------------------- request building
def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _text_of(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


_SCHEMA_KEEP = {"type", "description", "properties", "required", "items", "enum", "format", "nullable",
                "minimum", "maximum", "minItems", "maxItems", "anyOf", "title"}


def sanitize_schema(schema: Any) -> Any:
    """Reduce a JSON schema to the OpenAPI subset Gemini accepts."""
    if isinstance(schema, list):
        return [sanitize_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: sanitize_schema(pv) for pk, pv in v.items()}
        elif k in _SCHEMA_KEEP:
            out[k] = sanitize_schema(v)
    if out.get("type") == "object" and "properties" not in out:
        out["properties"] = {}
    return out


def tools_to_declarations(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return None
    decls = []
    for t in tools:
        fn = t.get("function", t)
        d: dict[str, Any] = {"name": fn["name"], "description": fn.get("description", "")}
        params = fn.get("parameters")
        if params and params.get("properties"):
            d["parameters"] = sanitize_schema(params)
        decls.append(d)
    return [{"functionDeclarations": decls}]


def _args_dict(arguments: Any) -> dict:
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str) and arguments.strip():
        try:
            v = json.loads(arguments)
            return v if isinstance(v, dict) else {"value": v}
        except json.JSONDecodeError:
            return {}
    return {}


def messages_to_contents(messages: list[dict], *, dummy_signature: bool = False) -> tuple[str | None, list[dict]]:
    """OpenAI-style messages -> (system text, Gemini ``contents``). Same-role runs are merged."""
    system: list[str] = []
    contents: list[dict] = []
    call_names: dict[str, str] = {}

    def add(role: str, parts: list[dict]) -> None:
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    for m in messages:
        role = m.get("role")
        if role in ("system", "developer"):
            system.append(_text_of(m.get("content")))
        elif role == "user":
            add("user", [{"text": _text_of(m.get("content"))}])
        elif role == "assistant":
            parts: list[dict] = []
            text = _text_of(m.get("content"))
            if text:
                parts.append({"text": text})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", tc)
                name = fn.get("name", "")
                if tc.get("id"):
                    call_names[tc["id"]] = name
                part: dict[str, Any] = {"functionCall": {"name": name, "args": _args_dict(fn.get("arguments"))}}
                if dummy_signature:
                    part["thoughtSignature"] = DUMMY_SIGNATURE
                parts.append(part)
            if parts:
                add("model", parts)
        elif role == "tool":
            name = m.get("name") or call_names.get(m.get("tool_call_id") or "", "tool")
            raw = _text_of(m.get("content"))
            try:
                val = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                val = raw
            resp = val if isinstance(val, dict) else {"result": val}
            add("user", [{"functionResponse": {"name": name, "response": resp}}])
        else:
            raise GeminiError(f"unsupported message role: {role!r}")
    if contents and contents[0]["role"] != "user":
        contents.insert(0, {"role": "user", "parts": [{"text": "(conversation start)"}]})
    return ("\n\n".join(s for s in system if s) or None), contents


@dataclass
class GeminiReply:
    text: str
    tool_calls: list[dict] = field(default_factory=list)   # [{"id", "name", "arguments": dict}]
    finish_reason: str = "STOP"
    tokens_in: int = 0
    tokens_out: int = 0            # candidates + thinking tokens (what is billed as output)
    cost_usd: float = 0.0          # 0.0 for cache hits and mock replies
    cache_hit: bool = False
    mock: bool = False

    def to_cache(self) -> dict[str, Any]:
        return {"text": self.text, "tool_calls": self.tool_calls, "finish_reason": self.finish_reason,
                "tokens_in": self.tokens_in, "tokens_out": self.tokens_out, "cost_usd": self.cost_usd}

    @classmethod
    def from_cache(cls, d: dict[str, Any]) -> "GeminiReply":
        return cls(text=d["text"], tool_calls=d.get("tool_calls") or [], finish_reason=d.get("finish_reason", "STOP"),
                   tokens_in=d.get("tokens_in", 0), tokens_out=d.get("tokens_out", 0), cost_usd=0.0, cache_hit=True)


def parse_response(body: dict[str, Any]) -> GeminiReply:
    cands = body.get("candidates") or []
    text, calls, finish = "", [], "NO_CANDIDATE"
    if cands:
        cand = cands[0]
        finish = cand.get("finishReason", "STOP")
        for i, part in enumerate((cand.get("content") or {}).get("parts") or []):
            if part.get("thought"):
                continue
            if "text" in part:
                text += part["text"]
            elif "functionCall" in part:
                fc = part["functionCall"]
                args = fc.get("args") or {}
                cid = "call_" + hashlib.sha256(_canonical([fc.get("name"), args, i]).encode()).hexdigest()[:16]
                calls.append({"id": cid, "name": fc.get("name", ""), "arguments": args})
    elif body.get("promptFeedback", {}).get("blockReason"):
        finish = "BLOCKED:" + str(body["promptFeedback"]["blockReason"])
    u = body.get("usageMetadata") or {}
    return GeminiReply(text=text, tool_calls=calls, finish_reason=finish, tokens_in=int(u.get("promptTokenCount", 0)),
                       tokens_out=int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0)))


# --------------------------------------------------------------------------- mock mode
def scripted_user_reply(messages: list[dict], tools: list[dict] | None = None) -> dict[str, Any]:
    """Default mock for the tau2 user simulator: deterministic, no network, no cost.

    Turn 1 states the scenario instructions found in the system prompt; later turns confirm;
    after MOCK_MAX_TURNS replies it ends the conversation with the tau2 stop token.
    """
    n_prev = sum(1 for m in messages if m.get("role") == "assistant")
    system = " ".join(_text_of(m.get("content")) for m in messages if m.get("role") in ("system", "developer"))
    if n_prev == 0:
        m = re.search(r"<scenario>(.*?)</scenario>", system, flags=re.S) or re.search(
            r"<instructions>(.*?)</instructions>", system, flags=re.S)
        scenario = m.group(1).strip() if m else ""
        r = re.search(r"Reason for call:\s*(.+?)(?:\n\s*\n|\n[A-Z][A-Za-z ]+:|$)", scenario, flags=re.S)
        text = (r.group(1).strip() if r else scenario or "Hi, I need some help with my account.")[:600]
    elif n_prev < MOCK_MAX_TURNS:
        text = "Yes, please go ahead."
    else:
        text = "###STOP###"
    return {"text": text, "tool_calls": []}


MOCK_MAX_TURNS = 4


# --------------------------------------------------------------------------- the client
@dataclass
class SimStats:
    calls: int = 0
    cache_hits: int = 0
    real_calls: int = 0
    cost_usd: float = 0.0


class GuardedGemini:
    """Cache -> cap check -> call -> cache write -> ledger line. See the module docstring."""

    def __init__(
        self,
        budget: Budget | None = None,
        *,
        mode: str | None = None,
        phase: str | None = None,
        root: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        mock_responder: Callable[[list[dict], list[dict] | None], dict[str, Any]] | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
        retry_sleep: float = 2.0,
    ):
        self.root = root or repo_root()
        self.budget = budget or Budget.load(root=self.root)
        self.mode = (mode or os.environ.get(ENV_SIM) or "mock").lower()
        if self.mode not in ("mock", "gemini"):
            raise GeminiError(f"{ENV_SIM} must be 'mock' or 'gemini', got {self.mode!r}")
        self.phase = phase or os.environ.get(ENV_PHASE)
        if self.mode == "gemini":
            if self.phase not in PHASES:
                raise GeminiError(f"real calls need {ENV_PHASE} in {PHASES}; got {self.phase!r}")
        self._key: str | None = None            # loaded lazily on the first real call
        self._transport = transport
        self._mock = mock_responder or scripted_user_reply
        self._timeout, self._max_retries, self._retry_sleep = timeout, max_retries, retry_sleep
        self._thread_lock = threading.Lock()
        self.stats = SimStats()

    def __repr__(self) -> str:
        return f"GuardedGemini(mode={self.mode!r}, phase={self.phase!r}, model={self.budget.model!r})"

    def __getstate__(self) -> dict[str, Any]:  # pickling must never carry the key
        d = dict(self.__dict__)
        d["_key"] = None
        d["_thread_lock"] = None
        return d

    # ---- ledger -----------------------------------------------------------------------
    def ledger_lines(self) -> list[dict[str, Any]]:
        p = self.budget.ledger
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def spend_usd(self) -> float:
        """Total real spend across every phase and session."""
        return sum(float(r.get("cost_usd", 0.0)) for r in self.ledger_lines() if not r.get("cache_hit"))

    def _append_ledger(self, rec: dict[str, Any]) -> None:
        self.budget.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(self.budget.ledger, "a", encoding="utf-8") as f:
            f.write(_canonical(rec) + "\n")

    @contextlib.contextmanager
    def _locked(self) -> Generator[None, None, None]:
        """One lock for the cap check + the call + the ledger write, across threads and processes."""
        self.budget.ledger.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.budget.ledger.with_suffix(".lock")
        with self._thread_lock:
            fh = open(lock_path, "a")
            try:
                if fcntl is not None:
                    fcntl.flock(fh, fcntl.LOCK_EX)
                yield
            finally:
                if fcntl is not None:
                    with contextlib.suppress(Exception):
                        fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()

    # ---- cap --------------------------------------------------------------------------
    def _cap(self) -> float:
        b = self.budget
        cap = b.caps_usd.get(self.phase or "")
        if cap is None:
            raise BudgetExceeded(f"no cap is set for phase {self.phase!r} in api_budget.yaml; "
                                 "refusing to call (raising a cap needs the user's OK in chat)")
        if b.price_in is None or b.price_out is None:
            raise BudgetExceeded("pricing_usd_per_million_tokens is null in api_budget.yaml; the cap cannot be "
                                 "enforced without a price, so real calls are refused")
        return float(cap)

    def worst_case_usd(self, request_json: str) -> float:
        b = self.budget
        assert b.price_in is not None and b.price_out is not None
        est_in = len(request_json.encode("utf-8")) / 2.0   # pessimistic: real text is ~4 bytes/token
        est_out = 2 * b.max_output_tokens                    # headroom for thinking tokens
        return (est_in * b.price_in + est_out * b.price_out) / 1e6

    def _actual_usd(self, tokens_in: int, tokens_out: int) -> float:
        b = self.budget
        assert b.price_in is not None and b.price_out is not None
        return (tokens_in * b.price_in + tokens_out * b.price_out) / 1e6

    # ---- public API -------------------------------------------------------------------
    def generate(self, messages: list[dict], tools: list[dict] | None = None) -> GeminiReply:
        """One user-simulator turn. ``messages`` are OpenAI-style (system/user/assistant/tool)."""
        self.stats.calls += 1
        if self.mode == "mock":
            r = self._mock(copy.deepcopy(messages), tools)
            return GeminiReply(text=r.get("text", ""), tool_calls=r.get("tool_calls") or [], mock=True)

        b = self.budget
        system, contents = messages_to_contents(messages)
        gen_cfg: dict[str, Any] = {"temperature": b.temperature, "maxOutputTokens": b.max_output_tokens}
        if b.thinking_level is not None:        # pinned, so it is part of the cache key via gen_cfg
            gen_cfg["thinkingConfig"] = {"thinkingLevel": b.thinking_level}
        decls = tools_to_declarations(tools)
        body: dict[str, Any] = {"contents": contents, "generationConfig": gen_cfg}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if decls:
            body["tools"] = decls
        key = hashlib.sha256(_canonical({"model": b.model, "params": gen_cfg, "system": system,
                                         "tools": decls, "messages": contents}).encode()).hexdigest()

        # 1. cache lookup
        cache_file = b.cache_dir / key[:2] / f"{key}.json"
        if b.reuse_cache and cache_file.is_file():
            reply = GeminiReply.from_cache(json.loads(cache_file.read_text(encoding="utf-8")))
            self.stats.cache_hits += 1
            with self._locked():
                self._append_ledger(self._ledger_rec(reply, cache_key=key))
            return reply

        request_json = _canonical(body)
        with self._locked():
            # 2. cap check (cumulative spend + worst case of this call)
            cap = self._cap()
            worst = self.worst_case_usd(request_json)
            spent = self.spend_usd()
            if spent + worst > cap + 1e-12:
                raise BudgetExceeded(
                    f"refused: phase {self.phase!r} cap ${cap:.4f}; spent ${spent:.4f} + worst case of this call "
                    f"${worst:.4f} would cross it")
            # 3. the call
            reply = self._post_with_retries(body)
            reply.cost_usd = self._actual_usd(reply.tokens_in, reply.tokens_out)
            self.stats.real_calls += 1
            self.stats.cost_usd += reply.cost_usd
            # 4. cache write
            if b.reuse_cache:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(reply.to_cache(), sort_keys=True), encoding="utf-8")
                tmp.replace(cache_file)
            # 5. ledger line
            self._append_ledger(self._ledger_rec(reply, cache_key=key, worst=worst))
        return reply

    def _ledger_rec(self, reply: GeminiReply, *, cache_key: str, worst: float | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "phase": self.phase, "model": self.budget.model, "thinking_level": self.budget.thinking_level,
            "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
            "cost_usd": 0.0 if reply.cache_hit else round(reply.cost_usd, 8),
            "cache_hit": reply.cache_hit, "cache_key": cache_key[:16],
        }
        if worst is not None:
            rec["worst_case_usd"] = round(worst, 8)
        return rec

    def arm(self) -> list[str]:
        """Prepare a process that must not hold a key in its environment (the tau2 adapter).

        In real mode the key is loaded into this client now, then every API key is removed from os.environ, so
        nothing else in the process (litellm, tau2, a stray ``os.environ`` read) can reach the API. The client's
        own copy is the only one left. In mock mode no key is read. Returns the variable names removed."""
        key = self._get_key() if self.mode == "gemini" else None
        removed = scrub_environment(key)
        leftover = environment_is_clean(key)
        if leftover:
            raise GeminiError(f"environment still has key-like variables after scrubbing: {leftover}")
        return removed

    def list_models(self) -> list[str]:
        """GET /models: free and explicitly allowed (CLAUDE.md rule 9). Returns model ids."""
        key = self._get_key()
        try:
            with httpx.Client(transport=self._transport, timeout=self._timeout) as c:
                r = c.get(f"{API_BASE}/models", headers={"x-goog-api-key": key}, params={"pageSize": 200})
        except httpx.HTTPError as e:
            raise GeminiError(redact(f"network error listing models: {type(e).__name__}: {e}", key)) from None
        if r.status_code != 200:
            raise GeminiHTTPError(r.status_code, redact(r.text[:300], key))
        return [m["name"].removeprefix("models/") for m in r.json().get("models", [])]

    # ---- transport --------------------------------------------------------------------
    def _get_key(self) -> str:
        if self._key is None:
            self._key = resolve_key(self.root)
        return self._key

    def _post_with_retries(self, body: dict[str, Any]) -> GeminiReply:
        key = self._get_key()
        url = f"{API_BASE}/models/{self.budget.model}:generateContent"
        attempt, dummy = 0, False
        while True:
            payload = body
            if dummy:  # Gemini 3 replay of function calls without a signature: documented dummy value
                _, contents = messages_to_contents(self._rebuild_messages(body), dummy_signature=True)
                payload = {**body, "contents": contents}
            try:
                with httpx.Client(transport=self._transport, timeout=self._timeout) as c:
                    r = c.post(url, headers={"x-goog-api-key": key, "content-type": "application/json"},
                               content=json.dumps(payload).encode("utf-8"))
            except httpx.HTTPError as e:
                if attempt < self._max_retries:
                    attempt += 1
                    log.warning("gemini network error (%s); retry %d", type(e).__name__, attempt)
                    time.sleep(self._retry_sleep * attempt)
                    continue
                raise GeminiError(redact(f"network error: {type(e).__name__}: {e}", key)) from None
            if r.status_code == 200:
                return parse_response(r.json())
            msg = redact(r.text[:500], key)
            if r.status_code == 400 and "signature" in msg.lower() and not dummy:
                dummy = True            # a 400 is never billed; resend once with the dummy signature
                continue
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                attempt += 1
                log.warning("gemini HTTP %s; retry %d", r.status_code, attempt)
                time.sleep(self._retry_sleep * attempt)
                continue
            raise GeminiHTTPError(r.status_code, msg)

    @staticmethod
    def _rebuild_messages(body: dict[str, Any]) -> list[dict]:
        """Turn Gemini ``contents`` back into OpenAI-ish messages (only used for the signature resend)."""
        msgs: list[dict] = []
        for c in body["contents"]:
            for p in c["parts"]:
                if "text" in p:
                    msgs.append({"role": "assistant" if c["role"] == "model" else "user", "content": p["text"]})
                elif "functionCall" in p:
                    msgs.append({"role": "assistant", "content": "", "tool_calls": [
                        {"id": None, "function": {"name": p["functionCall"]["name"], "arguments": p["functionCall"].get("args", {})}}]})
                elif "functionResponse" in p:
                    fr = p["functionResponse"]
                    msgs.append({"role": "tool", "name": fr["name"], "content": json.dumps(fr["response"])})
        if "systemInstruction" in body:
            msgs.insert(0, {"role": "system", "content": body["systemInstruction"]["parts"][0]["text"]})
        return msgs


# --------------------------------------------------------------------------- process-wide client
_client: GuardedGemini | None = None
_client_lock = threading.Lock()


def get_client() -> GuardedGemini:
    """The shared client for this process (the tau2 adapter's only route to Gemini)."""
    global _client
    with _client_lock:
        if _client is None:
            _client = GuardedGemini()
        return _client


def reset_client() -> None:
    global _client
    with _client_lock:
        _client = None


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Guarded Gemini client: spend report and free model check")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("spend", help="cumulative real spend vs each cap (reads the ledger, no network)")
    sub.add_parser("models", help="GET /models (free): check the pinned model exists")
    args = ap.parse_args(argv)
    budget = Budget.load()
    if args.cmd == "spend":
        g = GuardedGemini(budget, mode="mock")
        lines = g.ledger_lines()
        spent = g.spend_usd()
        print(json.dumps({"model": budget.model, "ledger_lines": len(lines),
                          "real_calls": sum(1 for r in lines if not r.get("cache_hit")),
                          "cache_hits": sum(1 for r in lines if r.get("cache_hit")),
                          "spent_usd": round(spent, 6), "caps_usd": budget.caps_usd,
                          "price_in": budget.price_in, "price_out": budget.price_out}, indent=2))
    else:
        g = GuardedGemini(budget, mode="mock")
        ids = g.list_models()
        print(json.dumps({"pinned_model": budget.model, "pinned_model_listed": budget.model in ids,
                          "n_models": len(ids), "similar": sorted(i for i in ids if "3.5" in i)[:20]}, indent=2))


if __name__ == "__main__":
    main()
