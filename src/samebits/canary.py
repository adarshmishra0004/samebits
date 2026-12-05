"""Canary prompts: did the machine drift (throttling, an update, a stale cache)?

Five fixed prompts (``configs/canaries.yaml``) go through the proxy at the start and at the end
of every run, as ordinary traced requests (``X-Samebits-Bench: canary``). Their output token
IDs are hashed *from the trace events*, so ``verify`` can recompute the hash from the
hash-chained trace and compare it with ``run.json``.

* The first observation of a (config, sampler) is stored in ``runs/canary_expected.json``.
* Every later observation must match it bit for bit; so must the end canary of the same run.
* A mismatch raises :class:`CanaryMismatch`; the runner aborts the batch.

One more prompt, the **sampled canary** (``sampled`` in the YAML), is drawn with the study's sampler and a fixed seed
(header ``X-Samebits-Canary: sampled``): it exercises the sampler path the greedy canaries skip. It is deterministic
within a runtime, so it has its own expectation per config; its turns are 2 (start) and 3 (end).

Greedy: the proxy samples any request with ``X-Samebits-Bench: canary`` greedily (temperature 0,
top-p 1, no top-k or min-p, a fixed seed), whatever sampler the study pins for the benchmarks. So
there is one expectation per config, shared by all run seeds. The sampling that was actually
used is read back from the trace events (``sampling``), not assumed, and the expectation is stored
under it; a proxy that does not do this would simply get a separate, non-greedy expectation.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

from .ledger import canonical, sha256_hex

PHASE_TURN = {"start": 0, "end": 1}
SAMPLED_TURN = {"start": 2, "end": 3}
SAMPLED_HEADER, SAMPLED = "X-Samebits-Canary", "sampled"
BENCH = "canary"
# sampling fields (as recorded in each trace event) that decide the canary tokens
SAMPLER_KEYS = ("temperature", "top_p", "top_k", "min_p", "max_tokens")
SAMPLED_KEYS = SAMPLER_KEYS + ("seed",)


class CanaryError(Exception):
    """The canary could not be run or read back (not a drift verdict)."""


class CanaryMismatch(Exception):
    """The canary outputs differ from the expectation. The batch must stop."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.details = details or {}


@dataclass(frozen=True)
class CanaryPrompt:
    id: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None


@dataclass(frozen=True)
class SampledCanary:
    prompt: CanaryPrompt
    sampler: dict[str, Any]      # the study sampler, max_tokens and the fixed seed (SAMPLED_KEYS)
    sha256: str


@dataclass(frozen=True)
class CanarySet:
    version: int
    max_tokens: int
    prompts: list[CanaryPrompt]
    sha256: str  # of the resolved content (comments and key order in the YAML do not matter)
    sampled: SampledCanary | None = None


def load_canaries(path: str | Path) -> CanarySet:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    tool_defs = {
        name: {"type": "function", "function": {"name": name, **spec}} for name, spec in (raw.get("tools") or {}).items()
    }

    def prompt(p: dict[str, Any]) -> CanaryPrompt:
        names = p.get("tools") or []
        missing = [n for n in names if n not in tool_defs]
        if missing:
            raise ValueError(f"canary {p['id']!r} uses undefined tools {missing}")
        return CanaryPrompt(p["id"], p["messages"], [tool_defs[n] for n in names] or None)

    prompts = [prompt(p) for p in raw["prompts"]]
    ids = [p.id for p in prompts] + ([raw["sampled"]["id"]] if raw.get("sampled") else [])
    if len(set(ids)) != len(ids):
        raise ValueError("canary prompt ids must be unique")
    resolved = {"version": raw["version"], "max_tokens": raw["max_tokens"],
                "prompts": [{"id": p.id, "messages": p.messages, "tools": p.tools} for p in prompts]}
    sampled = None
    if s := raw.get("sampled"):
        p = prompt(s)
        sampler = {**{k: s["sampler"][k] for k in ("temperature", "top_p", "top_k", "min_p")},
                   "max_tokens": int(s["max_tokens"]), "seed": int(s["seed"])}
        if not sampler["temperature"] > 0:
            raise ValueError("the sampled canary must sample (temperature > 0)")
        sampled = SampledCanary(p, sampler, sha256_hex(canonical({"id": p.id, "messages": p.messages, "tools": p.tools,
                                                                    "sampler": sampler})))
    return CanarySet(int(raw["version"]), int(raw["max_tokens"]), prompts, sha256_hex(canonical(resolved)), sampled)


def canary_headers(run_id: str, prompt_id: str, phase: str) -> dict[str, str]:
    return {
        "X-Samebits-Run": run_id,
        "X-Samebits-Bench": BENCH,
        "X-Samebits-Item": prompt_id,
        "X-Samebits-Episode": f"{BENCH}:{prompt_id}:s0",
        "X-Samebits-Turn": str(PHASE_TURN[phase]),
    }


def canary_hash(events: list[dict[str, Any]]) -> str:
    """Hash of one canary phase from its trace events (in order). Used by the runner and by verify."""
    rows = [[e.get("item_id"), e.get("prompt_sha256"), sha256_hex(canonical(e.get("output_ids"))), e.get("finish_reason")]
            for e in events]
    return sha256_hex(canonical(rows))


def phase_events(events: list[dict[str, Any]], phase: str, turns: dict[str, int] = PHASE_TURN) -> list[dict[str, Any]]:
    """The canary events of a phase, in trace order: the greedy ones, or with ``turns=SAMPLED_TURN`` the sampled one."""
    return [e for e in events if e.get("bench") == BENCH and e.get("turn") == turns[phase]]


def sampler_from_events(events: list[dict[str, Any]], enable_thinking: Any,
                        keys: tuple[str, ...] = SAMPLER_KEYS) -> dict[str, Any]:
    """What decided the canary tokens: the sampling the proxy recorded in the first canary event,
    plus whether thinking was on (greedy: the seed is left out, argmax does not use it; sampled: ``SAMPLED_KEYS``)."""
    sampling = (events[0].get("sampling") or {}) if events else {}
    out = {k: sampling.get(k) for k in keys}
    out["enable_thinking"] = enable_thinking
    return out


def tail_lines(path: Path, n: int, block: int = 1 << 16) -> list[str]:
    """The last ``n`` complete lines of a (possibly large) text file, without reading all of it."""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        buf = b""
        while pos > 0 and buf.count(b"\n") <= n:
            step = min(block, pos)
            pos -= step
            f.seek(pos)
            buf = f.read(step) + buf
    lines = buf.decode("utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines[-n:]


@dataclass
class CanaryResult:
    phase: str
    hash: str
    greedy: bool
    sampler: dict[str, Any]
    per_prompt: list[dict[str, Any]]
    canaries_sha256: str
    seqs: list[int] = field(default_factory=list)


def _send(endpoint: str, requests: list[tuple[CanaryPrompt, dict[str, Any], dict[str, str]]], timeout: float) -> Any:
    """POST every request; returns the proxy's /samebits/info."""
    base = endpoint.rstrip("/")
    with httpx.Client(timeout=timeout) as client:
        info = client.get(f"{base}/samebits/info").json()
        for p, body, headers in requests:
            r = client.post(f"{base}/v1/chat/completions", json=body, headers=headers)
            if r.status_code != 200:
                raise CanaryError(f"canary {p.id!r} got HTTP {r.status_code}: {r.text[:200]}")
    return info


def _read_back(trace_path: str | Path, want: list[str], turn: int, run_id: str) -> list[dict[str, Any]]:
    try:
        events = [json.loads(line) for line in tail_lines(Path(trace_path), len(want))]
    except (OSError, ValueError) as e:
        raise CanaryError(f"cannot read canary events from {trace_path}: {e}") from e
    got = [e.get("item_id") for e in events]
    if got != want or any(e.get("bench") != BENCH or e.get("turn") != turn or e.get("run_id") != run_id for e in events):
        raise CanaryError(f"the last {len(want)} trace events are not this canary phase: {got} != {want}")
    return events


def _result(phase: str, events: list[dict[str, Any]], sampler: dict[str, Any], canaries_sha256: str) -> CanaryResult:
    per_prompt = [{"id": e["item_id"], "seq": e["seq"], "prompt_sha256": e["prompt_sha256"],
                   "output_sha256": sha256_hex(canonical(e["output_ids"])), "finish_reason": e["finish_reason"],
                   "n_output_tokens": len(e["output_ids"])} for e in events]
    return CanaryResult(phase, canary_hash(events), (sampler.get("temperature") or 0) <= 0, sampler, per_prompt,
                        canaries_sha256, [e["seq"] for e in events])


def _body(p: CanaryPrompt, **kw: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"model": "canary", "messages": p.messages, **kw}
    if p.tools:
        body["tools"] = p.tools
    return body


def run_canaries(endpoint: str, canaries: CanarySet, run_id: str, trace_path: str | Path, phase: str,
                 timeout: float = 600.0) -> CanaryResult:
    """Send every greedy canary prompt, then read the resulting events back from the (still open) trace."""
    if phase not in PHASE_TURN:
        raise ValueError(f"phase must be one of {list(PHASE_TURN)}")
    info = _send(endpoint, [(p, _body(p, temperature=0, max_tokens=canaries.max_tokens), canary_headers(run_id, p.id, phase))
                            for p in canaries.prompts], timeout)
    events = _read_back(trace_path, [p.id for p in canaries.prompts], PHASE_TURN[phase], run_id)
    return _result(phase, events, sampler_from_events(events, info.get("enable_thinking")), canaries.sha256)


def run_sampled_canary(endpoint: str, canaries: CanarySet, run_id: str, trace_path: str | Path, phase: str,
                       timeout: float = 600.0) -> CanaryResult:
    """The sampled canary: the study sampler and its fixed seed, as written in the YAML."""
    sc = canaries.sampled
    if sc is None:
        raise CanaryError("this canary set has no sampled canary")
    headers = {**canary_headers(run_id, sc.prompt.id, phase), "X-Samebits-Turn": str(SAMPLED_TURN[phase]), SAMPLED_HEADER: SAMPLED}
    info = _send(endpoint, [(sc.prompt, _body(sc.prompt, **sc.sampler), headers)], timeout)
    events = _read_back(trace_path, [sc.prompt.id], SAMPLED_TURN[phase], run_id)
    sampler = sampler_from_events(events, info.get("enable_thinking"), SAMPLED_KEYS)
    if {k: sampler[k] for k in SAMPLED_KEYS} != sc.sampler:
        raise CanaryError(f"the proxy did not draw the sampled canary as asked: {sampler} != {sc.sampler}")
    return _result(phase, events, sampler, sc.sha256)


# ------------------------------------------------------------------ expected hashes
class ExpectedStore:
    """``runs/canary_expected.json``: the canary hash of the first observation of each
    (config, sampler, canary set). Written atomically; entries are never overwritten."""

    SCHEMA = "canary-expected/1"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {"schema": self.SCHEMA, "entries": []}
        data = json.loads(self.path.read_text(encoding="utf-8"))
        if data.get("schema") != self.SCHEMA:
            raise CanaryError(f"{self.path}: unknown schema {data.get('schema')!r}")
        return data

    @staticmethod
    def _text(data: dict[str, Any]) -> str:
        return json.dumps(data, sort_keys=True, indent=2) + "\n"

    def history(self) -> dict[str, list[dict[str, Any]]]:
        """{sha256 of the file after the first k entries: those entries}, for every k. Entries are only ever appended,
        so the hash a run recorded when it closed must be one of these, however many were added later."""
        entries = self.entries()
        return {sha256_hex(self._text({"schema": self.SCHEMA, "entries": entries[:k]})): entries[:k]
                for k in range(1, len(entries) + 1)}

    def entries(self) -> list[dict[str, Any]]:
        return self._load()["entries"]

    def find(self, config_id: str, sampler: dict[str, Any], canaries_sha256: str) -> dict[str, Any] | None:
        for e in self.entries():
            if e["config_id"] == config_id and e["sampler"] == sampler and e["canaries_sha256"] == canaries_sha256:
                return e
        return None

    def add(self, config_id: str, result: CanaryResult, run_id: str, created_utc: str) -> dict[str, Any]:
        data = self._load()
        if any(e["config_id"] == config_id and e["sampler"] == result.sampler
               and e["canaries_sha256"] == result.canaries_sha256 for e in data["entries"]):
            raise CanaryError(f"an expectation for {config_id} with this sampler already exists")
        entry = {"config_id": config_id, "sampler": result.sampler, "canaries_sha256": result.canaries_sha256,
                 "hash": result.hash, "greedy": result.greedy,
                 "per_prompt": {p["id"]: p["output_sha256"] for p in result.per_prompt},
                 "first_run_id": run_id, "created_utc": created_utc}
        data["entries"].append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(self._text(data), encoding="utf-8")
        os.replace(tmp, self.path)
        return entry


def diff_prompts(expected: dict[str, str], result: CanaryResult) -> list[str]:
    """Ids of the prompts whose output differs from the stored per-prompt hashes."""
    got = {p["id"]: p["output_sha256"] for p in result.per_prompt}
    return sorted(k for k in set(expected) | set(got) if expected.get(k) != got.get(k))


def check_start(store: ExpectedStore, config_id: str, result: CanaryResult) -> dict[str, Any]:
    """Compare the start canary with the stored expectation.

    Returns ``{"passed": True, "hash": ..., "first": bool, "greedy": bool}``; raises
    :class:`CanaryMismatch` on drift. ``first`` means no expectation existed yet (it is stored
    by :func:`check_end` once the end canary agrees).
    """
    entry = store.find(config_id, result.sampler, result.canaries_sha256)
    if entry is not None and entry["hash"] != result.hash:
        bad = diff_prompts(entry["per_prompt"], result)
        raise CanaryMismatch(f"canary drift for {config_id} at start: prompts {bad} differ from the stored expectation "
                             f"(first seen in run {entry['first_run_id']})", {"phase": "start", "prompts": bad})
    return {"passed": True, "hash": result.hash, "first": entry is None, "greedy": result.greedy,
            "canaries_sha256": result.canaries_sha256}


def check_end(store: ExpectedStore, config_id: str, start: CanaryResult, end: CanaryResult, run_id: str,
              created_utc: str) -> dict[str, Any]:
    """The end canary must equal the start canary (and the stored expectation). On the first
    observation of a config this is also what makes the expectation trustworthy, so it is
    stored only now."""
    if end.hash != start.hash:
        bad = sorted(p["id"] for p, q in zip(start.per_prompt, end.per_prompt) if p["output_sha256"] != q["output_sha256"])
        raise CanaryMismatch(f"canary drift inside run {run_id}: prompts {bad} changed between start and end",
                             {"phase": "end", "prompts": bad})
    entry = store.find(config_id, end.sampler, end.canaries_sha256)
    if entry is None:
        store.add(config_id, start, run_id, created_utc)
    elif entry["hash"] != end.hash:  # cannot happen after check_start, but the store may have changed meanwhile
        raise CanaryMismatch(f"canary drift for {config_id} at end", {"phase": "end", "prompts": diff_prompts(entry["per_prompt"], end)})
    return {"passed": True, "hash": end.hash, "first": entry is None, "greedy": end.greedy,
            "canaries_sha256": end.canaries_sha256}
