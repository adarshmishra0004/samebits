"""``samebits replay``: the replay audit (PLAN.md §2). Are the traced outputs reproducible?

After collection, N traced model calls are chosen at random across the closed runs. Each one is **re-sent exactly**
(messages, tools, tool choice) through a fresh proxy of the same config, started with the sampler of the run it came
from, so the per-request seed (derived from the run seed and the prompt) is the same. The generated token ids must be
identical to the traced ones, and so must the rendered prompt (``prompt_sha256``) and the sampling parameters
(including the seed). Anything else is reported, never "fixed".

* **Which calls can be replayed at all.** Re-sending needs the exact prompt. The trace is canonical JSON (sorted keys),
  but the Qwen chat template prints every tool schema in its key order, so a ``trace/1`` call whose tools were not
  written in sorted order cannot be rebuilt from the trace alone. Before sampling, every call's prompt is rendered
  again (tokenizer only, no model) and compared with its ``prompt_sha256``, trying in turn: the tools exactly as sent
  (``request.tools_json``, ``trace/2``), the tools as traced, and the tools with their original key order restored from
  a table (``--tool-order``, built by BFCL's own loader). A call whose prompt cannot be rebuilt is **not sampled, and
  is neither a pass nor a mismatch**: it is counted and reported.
* Only calls that went through the proxy exist in a trace, so a tau2 replay is the **agent's** calls only. The Gemini
  user simulator is never called: the replay sends the traced messages as they were, tool results and user turns
  included.
* Calls are grouped by (config, sampler, server window) so that each model server starts once.
* The replay's own traces go to ``<output root>/runs/_replay/<audit id>/`` (a folder starting with ``_`` is not a run);
  the report is ``<output root>/replay/<audit id>.json`` and ``.md``.
* Read-only with respect to the evidence: nothing under ``runs/<run_id>/`` is touched.

    samebits replay --sample 30 --seed 0 [--cover] [--sample-from statecarry --sample-from bfcl-single-turn]
                    [--tool-order TOOLS.json] [--output-root pilot]
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx

from .ledger import ChainReport, Layout, canonical, find_trace, iter_checked, read_trace, split_config_id
from .manifest import read_json, utc_now
from .score import closed_run_dirs

SCHEMA = "replay/1"
REPLAY_TIMEOUT_S = 3600.0          # one call; a 64k-token prefill of the 9B takes minutes, not an hour
KINDS = ("statecarry", "bfcl-single-turn", "bfcl-multi-turn", "tau2")
REBUILT = ("as_sent", "as_traced", "tools_restored", "not_checked")      # every status but "unrebuildable" can be replayed
RendererFor = Callable[[str, bool], Any]                                   # (config_id, enable_thinking) -> ChatRenderer


class ReplayError(RuntimeError):
    """The audit could not be carried out (a damaged trace, nothing to sample): a setup problem, not a mismatch."""


def kind_of(bench: str, category: str) -> str:
    """The benchmark, with BFCL split by turn type (their traces differ in what can be rebuilt)."""
    if bench == "bfcl":
        return "bfcl-multi-turn" if category.startswith("multi_turn") else "bfcl-single-turn"
    return bench


@dataclass
class Call:
    """One traced model call chosen for replay, with everything needed to send it again."""
    run_id: str
    config_id: str
    bench: str
    seed: int
    seq: int
    run_sampling: dict[str, Any]       # run.json ``sampling``: what the proxy of that run was started with
    ctx: int | None                    # run.json ``server.ctx``: the llama-server window of that run
    event: dict[str, Any]              # the trace event
    kind: str = ""
    rebuild: str = "not_checked"       # how the exact prompt was rebuilt (REBUILT), or "unrebuildable"
    tools: Any = None                  # the tools to send: in their original key order when they had to be restored

    @property
    def runtime(self) -> str:
        return split_config_id(self.config_id)[1]

    @property
    def tag(self) -> str:
        """Names this call in the replay's own trace (sent as the episode header; it is how the answer is found again)."""
        return f"replay:{self.run_id}:{self.seq}"

    @property
    def group(self) -> tuple[str, str, int | None]:
        return self.config_id, json.dumps(self.run_sampling, sort_keys=True), self.ctx


@dataclass
class Result:
    call: Call
    status: str                        # identical | different | error
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        e = self.call.event
        return {"run_id": self.call.run_id, "config_id": self.call.config_id, "runtime": self.call.runtime, "bench": self.call.bench,
                "kind": self.call.kind, "rebuild": self.call.rebuild, "seed": self.call.seed, "seq": self.call.seq,
                "episode_id": e.get("episode_id"), "item_id": e.get("item_id"), "turn": e.get("turn"),
                "prompt_tokens": e.get("prompt_tokens"), "n_output_tokens": len(e.get("output_ids") or []),
                "status": self.status, **self.detail}


# ------------------------------------------------------------------ rebuilding a prompt from the trace
def load_tool_order(path: str | Path) -> dict[str, Any]:
    """``{canonical JSON of a tool: the tool in its original key order}`` (needed for ``trace/1`` runs only)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def restore_tools(tools: Any, table: dict[str, Any] | None) -> list[Any] | None:
    """The tools with their original key order, for every tool the table knows; None if nothing could be restored."""
    if not tools or not table:
        return None
    out = [table.get(canonical(t), t) for t in tools]
    return out if any(o is not t for o, t in zip(out, tools)) else None


def messages_of(req: dict[str, Any]) -> Any:
    """The messages as sent (``messages_json``, ``trace/2``): the canonical trace line sorts the keys of tool-call
    arguments, which the template prints in their own order. ``trace/1`` only has the logged object."""
    return json.loads(req["messages_json"]) if req.get("messages_json") else req["messages"]


def rebuild_prompt(event: dict[str, Any], renderer: Any, table: dict[str, Any] | None = None) -> tuple[str, Any]:
    """(how, tools): the first way of writing the tools that renders EXACTLY the traced prompt (``prompt_sha256``), tried in
    this order: as sent (trace/2), as traced, with the original key order restored. ``("unrebuildable", ...)`` if none does."""
    req = event["request"]
    choices: list[tuple[str, Any]] = []
    if req.get("tools_json"):
        choices.append(("as_sent", json.loads(req["tools_json"])))
    choices.append(("as_traced", req.get("tools")))
    restored = restore_tools(req.get("tools"), table)
    if restored is not None:
        choices.append(("tools_restored", restored))
    for how, tools in choices:
        shown = None if req.get("tool_choice") == "none" else (tools or None)
        try:
            sha = renderer.render(messages_of(req), shown).sha256
        except Exception:                  # a request the template cannot render at all is not rebuildable either
            continue
        if sha == event.get("prompt_sha256"):
            return how, tools
    return "unrebuildable", req.get("tools")


def hf_renderers(layout: Layout) -> RendererFor:
    """The proxy's own renderer (the original HF tokenizer and chat template) per config, loaded once per checkpoint."""
    from .chat import ChatRenderer
    from .runner import LocalLauncher

    paths = LocalLauncher(layout)
    cache: dict[tuple[str, bool], Any] = {}

    def get(config_id: str, thinking: bool) -> Any:
        d = paths.tokenizer_dir(config_id)
        if (str(d), thinking) not in cache:
            cache[(str(d), thinking)] = ChatRenderer.from_pretrained(str(d), enable_thinking=thinking)
        return cache[(str(d), thinking)]

    return get


# ------------------------------------------------------------------ choosing the calls
def categories_of(run_dir: Path) -> dict[str, str]:
    """item_id -> category, from the adapter's results (BFCL: tells single-turn from multi-turn)."""
    path = run_dir / "results.jsonl"
    if not path.exists():
        return {}
    return {r["item_id"]: r.get("category", "") for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())}


def population(layout: Layout, include_canary: bool = False, configs: Sequence[str] | None = None) -> dict[str, list[int]]:
    """``{run_id: [seq, ...]}`` of every traced call with its request, of every closed run (canary calls only with
    ``include_canary``). The chain of every trace is checked on the way: a damaged trace is an error, because evidence that
    fails ``samebits verify`` is not something to sample."""
    out: dict[str, list[int]] = {}
    for d in closed_run_dirs(layout):
        meta = read_json(d / "run.json")
        if configs and meta["config_id"] not in configs:
            continue
        trace = find_trace(d)
        if trace is None or trace.suffix != ".zst":
            raise ReplayError(f"{meta['run_id']}: no closed trace; run `samebits verify` first")
        rep = ChainReport(str(trace))
        seqs = [e["seq"] for e in iter_checked(trace, rep)
                if isinstance(e.get("request"), dict) and (include_canary or e.get("bench") != "canary")]
        if not rep.ok:
            raise ReplayError(f"{meta['run_id']}: the trace chain is damaged ({rep.errors[0]}); run `samebits verify`")
        if seqs:
            out[meta["run_id"]] = seqs
    return out


@dataclass(frozen=True)
class Traits:
    """What is known about one traced call before sampling."""
    runtime: str
    kind: str
    rebuild: str


def classify(layout: Layout, pop: dict[str, list[int]], renderer_for: RendererFor | None = None,
             tool_order: dict[str, Any] | None = None, log: Callable[[str], None] = print) -> dict[tuple[str, int], Traits]:
    """For every call of ``pop``: its runtime, kind, and whether (and how) its exact prompt can be rebuilt. Without a
    ``renderer_for`` nothing is checked (``not_checked``: every call is taken as it was traced)."""
    out: dict[tuple[str, int], Traits] = {}
    for i, (rid, seqs) in enumerate(sorted(pop.items())):
        d = layout.run_dir(rid)
        meta = read_json(d / "run.json")
        runtime = split_config_id(meta["config_id"])[1]
        cats = categories_of(d)
        renderer = renderer_for(meta["config_id"], bool((meta.get("sampling") or {}).get("enable_thinking"))) if renderer_for else None
        wanted = set(seqs)
        trace = find_trace(d)
        assert trace is not None
        for e in iter_checked(trace, ChainReport(str(trace))):
            if e.get("seq") not in wanted or e.get("schema", "").split("/")[0] != "trace":
                continue
            bench = e.get("bench") or meta["bench"]
            how = rebuild_prompt(e, renderer, tool_order)[0] if renderer is not None else "not_checked"
            out[(rid, e["seq"])] = Traits(runtime, kind_of(bench, cats.get(e.get("item_id") or "", "")), how)
        if renderer_for and (i + 1) % 10 == 0:
            log(f"[replay] checked the prompts of {i + 1} of {len(pop)} runs")
    return out


def rebuild_table(traits: dict[tuple[str, int], Traits]) -> dict[str, dict[str, int]]:
    """``{"gguf bfcl-multi-turn": {"calls": n, "as_traced": a, "tools_restored": b, "unrebuildable": c, ...}}``."""
    out: dict[str, Counter[str]] = {}
    for t in traits.values():
        c = out.setdefault(f"{t.runtime} {t.kind}", Counter())
        c["calls"] += 1
        c[t.rebuild] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def eligible(traits: dict[tuple[str, int], Traits], sample_from: Sequence[str] | None = None) -> dict[tuple[str, int], Traits]:
    """The calls that may be sampled: the prompt can be rebuilt, and (with ``sample_from``) the kind is one of those."""
    return {k: t for k, t in traits.items() if t.rebuild in REBUILT and (not sample_from or t.kind in sample_from)}


def choose(pool: dict[tuple[str, int], Traits], n: int, seed: int, cover: bool = False) -> list[tuple[str, int]]:
    """``n`` (run_id, seq) pairs of ``pool``, seeded and reproducible. Plain: a uniform random sample. ``cover``: first one random
    call from each (runtime, kind) in the pool, then uniform for the rest, so that no path through the harness is left out."""
    pairs = sorted(pool)
    if not pairs:
        raise ReplayError("no closed run with replayable calls: nothing to audit")
    rng = random.Random(f"replay/{seed}")
    n = min(n, len(pairs))
    picked: list[tuple[str, int]] = []
    if cover:
        cells: dict[tuple[str, str], list[tuple[str, int]]] = {}
        for p in pairs:
            cells.setdefault((pool[p].runtime, pool[p].kind), []).append(p)
        for key in sorted(cells):
            if len(picked) < n:
                picked.append(rng.choice(cells[key]))
    chosen = set(picked)
    rest = [p for p in pairs if p not in chosen]
    picked += rng.sample(rest, n - len(picked))
    return sorted(picked)


def load_calls(layout: Layout, picks: Sequence[tuple[str, int]], renderer_for: RendererFor | None = None,
               tool_order: dict[str, Any] | None = None) -> list[Call]:
    wanted: dict[str, set[int]] = {}
    for rid, seq in picks:
        wanted.setdefault(rid, set()).add(seq)
    calls: list[Call] = []
    for rid, seqs in sorted(wanted.items()):
        d = layout.run_dir(rid)
        meta = read_json(d / "run.json")
        cats = categories_of(d)
        renderer = renderer_for(meta["config_id"], bool((meta.get("sampling") or {}).get("enable_thinking"))) if renderer_for else None
        trace = find_trace(d)
        assert trace is not None
        for e in iter_checked(trace, ChainReport(str(trace))):
            if e.get("seq") in seqs and e.get("schema", "").split("/")[0] == "trace" and isinstance(e.get("request"), dict):
                bench = e.get("bench") or meta["bench"]
                req = e["request"]
                how, tools = rebuild_prompt(e, renderer, tool_order) if renderer is not None else \
                    ("not_checked", json.loads(req["tools_json"]) if req.get("tools_json") else req.get("tools"))
                calls.append(Call(rid, meta["config_id"], bench, int(meta["seed"]), int(e["seq"]), meta["sampling"],
                                  (meta.get("server") or {}).get("ctx"), e, kind_of(bench, cats.get(e.get("item_id") or "", "")), how, tools))
    return sorted(calls, key=lambda c: (c.run_id, c.seq))


# ------------------------------------------------------------------ sending them again
def request_of(call: Call) -> tuple[dict[str, Any], dict[str, str]]:
    """The exact request of the traced call (body, headers). In override mode the proxy ignores the client's sampling
    fields and derives the seed from (run seed, prompt), so the sampler of the original run reproduces it."""
    req = call.event["request"]
    body: dict[str, Any] = {"model": call.config_id, "messages": messages_of(req)}
    tools = call.tools if call.tools is not None else req.get("tools")
    if tools:
        body["tools"] = tools
    if req.get("tool_choice") is not None:
        body["tool_choice"] = req["tool_choice"]
    for k, v in (req.get("client_sampling") or {}).items():
        if v is not None:
            body[k] = v
    e = call.event
    headers = {"X-Samebits-Run": f"replay-of-{call.run_id}", "X-Samebits-Bench": str(e.get("bench") or call.bench),
               "X-Samebits-Item": str(e.get("item_id") or ""), "X-Samebits-Episode": call.tag,
               "X-Samebits-Turn": str(e.get("turn") if e.get("turn") is not None else 0)}
    return body, headers


def compare(orig: dict[str, Any], new: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """identical, or different with the first thing that differs: prompt, sampler, tokens, stop."""
    detail: dict[str, Any] = {"prompt_sha256_equal": orig.get("prompt_sha256") == new.get("prompt_sha256"),
                              "sampling_equal": orig.get("sampling") == new.get("sampling")}
    a, b = list(orig.get("output_ids") or []), list(new.get("output_ids") or [])
    detail["tokens_equal"] = a == b
    detail["stop_equal"] = (orig.get("stop_token"), orig.get("finish_reason")) == (new.get("stop_token"), new.get("finish_reason"))
    if a != b:
        i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        detail.update(first_diff_index=i, n_original=len(a), n_replay=len(b),
                      original_token=a[i] if i < len(a) else None, replay_token=b[i] if i < len(b) else None)
    if not detail["sampling_equal"]:
        detail["sampling_original"], detail["sampling_replay"] = orig.get("sampling"), new.get("sampling")
    ok = detail["prompt_sha256_equal"] and detail["sampling_equal"] and detail["tokens_equal"] and detail["stop_equal"]
    return ("identical" if ok else "different"), detail


def replay_group(launcher: Any, calls: Sequence[Call], scratch: Path, log: Callable[[str], None]) -> list[Result]:
    """One server for ``calls`` (the same config, sampler and window): send every call, close the replay's trace, compare."""
    first = calls[0]
    scratch.mkdir(parents=True, exist_ok=True)
    trace_path = scratch / "trace.jsonl"
    sampling = dict(first.run_sampling)
    results: dict[str, Result] = {}
    server = None
    replayed: dict[Any, dict[str, Any]] = {}
    try:
        launcher.prepare(first.config_id, first.ctx)
        server = launcher.start(first.config_id, sampling, trace_path, scratch)
        with httpx.Client(timeout=REPLAY_TIMEOUT_S) as client:
            for c in calls:
                body, headers = request_of(c)
                try:
                    r = client.post(f"{server.endpoint}/chat/completions", json=body, headers=headers)
                except httpx.HTTPError as e:
                    results[c.tag] = Result(c, "error", {"error": f"{type(e).__name__}: {e}"})
                    log(f"[replay]   {c.run_id} seq {c.seq}: ERROR {type(e).__name__}")
                    if not server.alive():
                        break                          # the server died: the rest of the group cannot be replayed
                    continue
                if r.status_code != 200:
                    results[c.tag] = Result(c, "error", {"error": f"HTTP {r.status_code}: {r.text[:300]}"})
                    log(f"[replay]   {c.run_id} seq {c.seq}: ERROR HTTP {r.status_code}")
        info = server.close_trace()
        replayed = {e.get("episode_id"): e for e in read_trace(info["path"])}
    except Exception as e:                              # the group could not run at all: report every call as an error
        for c in calls:
            results.setdefault(c.tag, Result(c, "error", {"error": f"{type(e).__name__}: {e}"}))
        log(f"[replay] {first.config_id}: group failed: {type(e).__name__}: {e}")
    finally:
        if server is not None:
            server.stop()
    for c in calls:
        if c.tag in results:
            continue
        new = replayed.get(c.tag)
        if new is None:
            results[c.tag] = Result(c, "error", {"error": "the replay's trace has no event for this call"})
        else:
            status, detail = compare(c.event, new)
            results[c.tag] = Result(c, status, detail)
            log(f"[replay]   {c.run_id} seq {c.seq} ({c.kind}, turn {c.event.get('turn')}, {len(c.event.get('output_ids') or [])} tokens): {status}")
    return [results[c.tag] for c in calls]


def audit(layout: Layout, launcher: Any, n: int, seed: int = 0, *, cover: bool = False, include_canary: bool = False,
          configs: Sequence[str] | None = None, renderer_for: RendererFor | None = None, tool_order: dict[str, Any] | None = None,
          sample_from: Sequence[str] | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    started = utc_now()
    pop = population(layout, include_canary, configs)
    traits = classify(layout, pop, renderer_for, tool_order, log)
    pool = eligible(traits, sample_from)
    picks = choose(pool, n, seed, cover)
    calls = load_calls(layout, picks, renderer_for, tool_order)
    audit_id = re.sub(r"[^0-9T]", "", started)[:15] + f"-n{len(calls)}-s{seed}"
    log(f"[replay] {len(calls)} of {len(pool)} replayable calls ({len(traits)} traced calls in {len(pop)} closed runs; "
        f"{'covering every runtime x kind, ' if cover else ''}seed {seed})")
    groups: dict[tuple[str, str, int | None], list[Call]] = {}
    for c in calls:
        groups.setdefault(c.group, []).append(c)
    results: list[Result] = []
    try:
        for gi, (key, members) in enumerate(sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0))):
            log(f"[replay] server {gi + 1}/{len(groups)}: {key[0]} ({len(members)} calls)")
            results += replay_group(launcher, members, layout.runs / "_replay" / audit_id / f"{gi:02d}-{key[0].replace('/', '_')}", log)
    finally:
        launcher.shutdown()
    return build_report(audit_id, started, utc_now(), seed, n, cover, include_canary, len(traits), len(pool), len(pop), results,
                        rebuild_table(traits), list(sample_from or []), renderer_for is not None)


# ------------------------------------------------------------------ the report
def _tally(results: Sequence[Result], key: Callable[[Result], str]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter[str]] = {}
    for r in results:
        out.setdefault(key(r), Counter())[r.status] += 1
    return {k: {"sampled": sum(v.values()), "identical": v["identical"], "different": v["different"], "error": v["error"]}
            for k, v in sorted(out.items())}


def build_report(audit_id: str, started: str, ended: str, seed: int, n_requested: int, cover: bool, include_canary: bool,
                 total_calls: int, replayable: int, n_runs: int, results: Sequence[Result], rebuild: dict[str, dict[str, int]],
                 sample_from: list[str], checked: bool) -> dict[str, Any]:
    c = Counter(r.status for r in results)
    return {"schema": SCHEMA, "audit_id": audit_id, "started_utc": started, "ended_utc": ended, "seed": seed,
            "n_requested": n_requested, "cover": cover, "include_canary": include_canary,
            "population": {"closed_runs": n_runs, "calls": total_calls, "replayable": replayable,
                           "unrebuildable": sum(v.get("unrebuildable", 0) for v in rebuild.values())},
            "prompts_checked": checked, "sample_from": sample_from, "rebuild": rebuild,
            "n_replayed": len(results), "n_identical": c["identical"], "n_different": c["different"], "n_error": c["error"],
            "ok": bool(results) and c["identical"] == len(results),
            "by_runtime": _tally(results, lambda r: r.call.runtime), "by_bench": _tally(results, lambda r: r.call.kind),
            "by_config": _tally(results, lambda r: r.call.config_id),
            "calls": [r.to_dict() for r in results]}


def render_markdown(rep: dict[str, Any]) -> str:
    verdict = "ALL IDENTICAL" if rep["ok"] else f"NOT IDENTICAL ({rep['n_different']} different, {rep['n_error']} errors)"
    pop = rep["population"]
    lines = [f"# Replay audit {rep['audit_id']}", "",
             f"**{verdict}**: {rep['n_identical']} of {rep['n_replayed']} replayed calls gave the identical token ids "
             f"(and the identical prompt and sampler).", "",
             f"- sampled {rep['n_replayed']} of {pop['replayable']} replayable calls ({rep['n_replayed'] / max(pop['replayable'], 1):.2%}), "
             f"out of {pop['calls']} traced calls in {pop['closed_runs']} closed runs; seed {rep['seed']}; "
             f"{'at least one call from every runtime x kind' if rep['cover'] else 'uniform random'}"
             f"{'; sampled only from: ' + ', '.join(rep['sample_from']) if rep.get('sample_from') else ''}"
             f"{'; canary calls included' if rep['include_canary'] else '; canary calls excluded'}",
             f"- {rep['started_utc']} to {rep['ended_utc']}", "- a tau2 call is the agent's call only: the Gemini simulator is never replayed", ""]
    if rep.get("prompts_checked"):
        lines += ["## Which traced prompts can be rebuilt exactly", "",
                  "A call that cannot be rebuilt from its trace is not sampled and is neither a pass nor a mismatch.", "",
                  "| runtime and kind | traced calls | as traced / as sent | after restoring the tool order | cannot be rebuilt |", "|---|---:|---:|---:|---:|"]
        lines += [f"| {k} | {v['calls']} | {v.get('as_traced', 0) + v.get('as_sent', 0)} | {v.get('tools_restored', 0)} | {v.get('unrebuildable', 0)} |"
                  for k, v in rep["rebuild"].items()]
        lines += ["", f"Total: {pop['calls']} traced calls, {pop['unrebuildable']} cannot be rebuilt.", ""]
    for title, key in (("runtime", "by_runtime"), ("kind", "by_bench"), ("config", "by_config")):
        lines += [f"## Replayed, by {title}", "", f"| {title} | sampled | identical | different | error |", "|---|---:|---:|---:|---:|"]
        lines += [f"| {k} | {v['sampled']} | {v['identical']} | {v['different']} | {v['error']} |" for k, v in rep[key].items()]
        lines.append("")
    bad = [c for c in rep["calls"] if c["status"] != "identical"]
    if bad:
        lines += ["## Calls that did not replay identically", ""]
        for c in bad:
            what = c.get("error") or ", ".join(
                k for k, ok in (("prompt differs", c.get("prompt_sha256_equal")), ("sampler differs", c.get("sampling_equal")),
                                ("tokens differ", c.get("tokens_equal")), ("stop differs", c.get("stop_equal"))) if ok is False)
            at = f" (first difference at token {c['first_diff_index']}: {c.get('original_token')} became {c.get('replay_token')})" \
                if "first_diff_index" in c else ""
            lines.append(f"- `{c['run_id']}` seq {c['seq']} ({c['kind']}, {c['episode_id']}, turn {c['turn']}): {what}{at}")
        lines.append("")
    lines += ["## Every replayed call", "", "| run | seq | kind | prompt rebuilt | episode | turn | prompt tokens | output tokens | result |",
              "|---|---:|---|---|---|---:|---:|---:|---|"]
    lines += [f"| `{c['run_id']}` | {c['seq']} | {c['kind']} | {c['rebuild']} | {c['episode_id']} | {c['turn']} | {c['prompt_tokens']} | "
              f"{c['n_output_tokens']} | {c['status']} |" for c in rep["calls"]]
    return "\n".join(lines) + "\n"


def write_report(layout: Layout, rep: dict[str, Any], out_dir: Path | None = None) -> tuple[Path, Path]:
    d = out_dir or layout.out_root / "replay"
    d.mkdir(parents=True, exist_ok=True)
    j, m = d / f"{rep['audit_id']}.json", d / f"{rep['audit_id']}.md"
    j.write_text(json.dumps(rep, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    m.write_text(render_markdown(rep), encoding="utf-8")
    return j, m
