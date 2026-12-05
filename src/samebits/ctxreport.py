"""``samebits ctx-report``: how long were the prompts, per benchmark, against the context window of the server?

The study sizes the llama-server window from the item lists (StateCarry) or from a floor in ``configs/study.yaml``
(BFCL, tau2: their prompts grow while they run). The pilot uses this report to set the final floor: it reads every
closed run's hash-chained trace, takes ``prompt_tokens`` of each model call, and prints per benchmark the longest
prompt (and where it was), the longest prompt + completion, the window the servers had (``run.json`` ``server.ctx``)
and the headroom left once the sampler's ``max_tokens`` is added. Read-only, a pure function of ``runs/``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .ledger import ChainReport, Layout, find_trace, iter_checked
from .manifest import read_json
from .score import closed_run_dirs


@dataclass
class BenchStats:
    bench: str
    runs: int = 0
    episodes: set[str] = field(default_factory=set)
    calls: int = 0
    max_prompt: int = 0
    max_prompt_at: dict[str, Any] = field(default_factory=dict)
    max_used: int = 0                    # prompt + completion tokens of one call
    min_ctx: int | None = None           # the smallest server window any run of this benchmark had
    max_tokens: int = 0
    runs_without_ctx: int = 0
    min_headroom: int | None = None      # the smallest (server ctx - (longest prompt of the run + max_tokens)) of any single run
    min_headroom_at: str = ""


def collect(layout: Layout) -> dict[str, BenchStats]:
    stats: dict[str, BenchStats] = {}
    for d in closed_run_dirs(layout):
        meta = read_json(d / "run.json")
        trace = find_trace(d)
        if trace is None or trace.suffix != ".zst":
            continue
        st = stats.setdefault(meta["bench"], BenchStats(meta["bench"]))
        st.runs += 1
        ctx = (meta.get("server") or {}).get("ctx")
        if ctx is None:
            st.runs_without_ctx += 1
        else:
            st.min_ctx = ctx if st.min_ctx is None else min(st.min_ctx, ctx)
        max_tokens = int((meta.get("sampling") or {}).get("max_tokens") or 0)
        st.max_tokens = max(st.max_tokens, max_tokens)
        run_max_prompt = 0
        for e in iter_checked(trace, ChainReport(str(trace))):
            if e.get("bench") == "canary" or not isinstance(e.get("prompt_tokens"), int):
                continue
            st.calls += 1
            st.episodes.add(e.get("episode_id") or "")
            p = e["prompt_tokens"]
            run_max_prompt = max(run_max_prompt, p)
            st.max_used = max(st.max_used, p + len(e.get("output_ids") or []))
            if p > st.max_prompt:
                st.max_prompt = p
                st.max_prompt_at = {"run_id": meta["run_id"], "config_id": meta["config_id"], "episode_id": e.get("episode_id"),
                                    "turn": e.get("turn")}
        if ctx is not None and run_max_prompt:       # headroom is a property of ONE run: its own window against its own longest prompt
            head = int(ctx) - (run_max_prompt + max_tokens)
            if st.min_headroom is None or head < st.min_headroom:
                st.min_headroom, st.min_headroom_at = head, meta["config_id"]
    return stats


def render(stats: dict[str, BenchStats]) -> str:
    if not stats:
        return "no closed runs: nothing to report (run the pilot first)"
    lines = [f"{'bench':<11} {'runs':>4} {'episodes':>8} {'calls':>7} {'max prompt':>10} {'max prompt+out':>14} "
             f"{'server ctx (min)':>16} {'headroom':>9}   longest prompt at"]
    for b in sorted(stats):
        s = stats[b]
        head = s.min_headroom
        lines.append(f"{b:<11} {s.runs:>4} {len(s.episodes):>8} {s.calls:>7} {s.max_prompt:>10} {s.max_used:>14} "
                     f"{('?' if s.min_ctx is None else s.min_ctx):>16} {('?' if head is None else head):>9}   "
                     f"{s.max_prompt_at.get('config_id', '-')} {s.max_prompt_at.get('episode_id', '')} turn {s.max_prompt_at.get('turn', '-')}")
    lines.append("headroom = the smallest, over the runs, of (that run's server ctx - (its longest prompt + max_tokens)): negative means a request would have been refused.")
    if any(s.runs_without_ctx for s in stats.values()):
        lines.append("'?' = a run was made before run.json recorded the server context.")
    return "\n".join(lines)
