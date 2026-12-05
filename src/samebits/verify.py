"""``samebits verify [--deep]``: check that nothing was edited, deleted or invented.

Checks, in this order (every check runs; failures are collected, not fatal):

1. **ledger**: ``LEDGER.md`` parses, has no duplicate run, its lines are chained (each carries the sha256 of the one
   before it), and it matches the runs on disk
   (a ledger line without a run folder = a deleted run; a closed run without a line = an unledgered run).
2. **runs**: for each closed run:
   * the trace is strict canonical JSON, its hash chain is unbroken, its close record is intact;
   * the chain head equals ``run.json``'s ``trace_last_hash`` and the ledger's;
   * ``run.json`` and ``results.jsonl`` still hash to what the ledger recorded;
   * ``run.json`` has every contract field, and every event carries its run, bench, item, episode, turn;
   * the canary hashes in ``run.json`` equal the hashes recomputed from the trace, start equals end,
     and both equal the stored expectation;
   * the artifact manifest and the item list still hash to what ``run.json`` recorded;
   * every episode in ``results.jsonl`` has the trace events it claims (``n_model_calls``);
   * no (episode, turn) occurs twice; every event carries the run's config, its pinned sampler, and a
     ``backend_prompt_tokens`` equal to ``prompt_tokens`` (gate G2 at full scale);
   * ``trace/2`` runs also: every prompt rebuilds from the request exactly as sent (``prompt_sha256``, and the seed
     derived from it); every GGUF event has ``cache_n == 0`` (the prompt cache was off); the sampled canary matches;
     ``canary_expected.json`` still contains, unchanged, what it contained when the run closed; the ledger line is
     chained. ``trace/1`` runs (the pilot) never recorded these, and the report says so;
   * every tau2 run of the root used one simulator (provider, model, temperature, thinking level, output limit).
3. **artifacts**: every artifact manifest is well formed (``--deep``: every model file is re-hashed).
4. **score**: rescoring ``runs/`` into a temporary folder gives ``data/items.parquet`` byte for byte.
5. **claims**: rebuilding ``data/claims.json`` with the registered resample counts, from ``data/items.parquet``, the
   saved results, the artifact manifests and the copy of the spend ledger beside it, gives the published file byte for
   byte (:mod:`samebits.analysis`). A root without a claims.json yet passes, with a note; with ``release`` (checking
   something published) it fails.
"""
from __future__ import annotations

import json
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import canary as canary_mod
from . import manifest as mf
from .ledger import (ChainReport, Layout, canonical, check_ledger_chain, find_trace, iter_checked, parse_ledger,
                     sha256_file, split_config_id)
from .score import ScoreError, read_results, write_items

SIM_BENCH = "tau2"
SIMULATOR_KEYS = ("provider", "model", "temperature", "thinking_level", "max_output_tokens")
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}      # what the proxy pins for the greedy canaries
MAX_EXAMPLES = 3

RendererFor = Callable[[str, bool], Any]                                   # (config_id, enable_thinking) -> ChatRenderer


def study_renderers(layout: Layout) -> RendererFor:
    """The proxy's own renderers (original HF tokenizer and chat template). Tests with a fake tokenizer replace this."""
    from .replay import hf_renderers

    return hf_renderers(layout)


@dataclass
class Check:
    name: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


@dataclass
class VerifyReport:
    checks: list[Check] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)

    def render(self) -> str:
        lines = []
        for c in self.checks:
            lines.append(f"{'PASS' if c.ok else 'FAIL'}  {c.name}" + (f"  ({'; '.join(c.notes)})" if c.notes else ""))
            lines += [f"        error: {e}" for e in c.errors]
            lines += [f"        warning: {w}" for w in c.warnings]
        lines.append("")
        lines.append("VERIFIED: every check passed" if self.ok else f"NOT VERIFIED: {sum(len(c.errors) for c in self.checks)} problem(s)")
        return "\n".join(lines)


class _Events:
    """The event-by-event checks of one closed run. Problems are collected and reported once per kind, with examples."""

    def __init__(self, meta: dict[str, Any], renderer_for: RendererFor, tally: Counter[str]):
        self.meta, self.renderer_for, self.tally = meta, renderer_for, tally
        self.sampling = meta.get("sampling") or {}
        self.runtime = split_config_id(meta["config_id"])[1]
        self.sampled = ((meta.get("canary_start") or {}).get("sampled") or {}).get("sampler") or {}
        self.problems: dict[str, list[str]] = {}
        self.warnings: dict[str, list[str]] = {}
        self.turns: Counter[tuple[str, int]] = Counter()
        self._renderer: Any = None
        self._renderer_error: str | None = None
        self._rendered: dict[str, tuple[str, list[int]]] = {}      # canary requests repeat: render each once

    def bad(self, what: str, e: dict[str, Any], detail: str = "") -> None:
        self.problems.setdefault(what, []).append(f"seq {e.get('seq')}" + (f": {detail}" if detail else ""))

    def odd(self, what: str, e: dict[str, Any], detail: str = "") -> None:
        self.warnings.setdefault(what, []).append(f"seq {e.get('seq')}" + (f": {detail}" if detail else ""))

    def add(self, e: dict[str, Any]) -> None:
        self.tally["events"] += 1
        if e.get("episode_id") and e.get("turn") is not None:
            self.turns[(e["episode_id"], e["turn"])] += 1
        if e.get("config") != self.meta["config_id"]:
            self.bad("carry another config than the run's", e, repr(e.get("config")))
        if e.get("backend_prompt_tokens") != e.get("prompt_tokens"):
            self.bad("have backend_prompt_tokens != prompt_tokens (G2: the backend did not read the prompt we built)", e,
                     f"{e.get('backend_prompt_tokens')} != {e.get('prompt_tokens')}")
        self._sampler(e)
        if e.get("schema") == "trace/1":
            self.tally["trace1_events"] += 1
            return
        self.tally["trace2_events"] += 1
        if self.runtime == "gguf":
            if e.get("cache_n") != 0:
                self.bad("do not show cache_n == 0 (llama.cpp's prompt cache must be off)", e, f"cache_n={e.get('cache_n')!r}")
            else:
                self.tally["cache_n0"] += 1
            if e.get("prompt_n") != e.get("prompt_tokens"):
                self.odd("have llama.cpp prompt_n != prompt_tokens", e, f"{e.get('prompt_n')} vs {e.get('prompt_tokens')}")
        self._prompt(e)

    def _sampler(self, e: dict[str, Any]) -> None:
        got = e.get("sampling") or {}
        turn = e.get("turn")
        if e.get("bench") != canary_mod.BENCH:
            if self.sampling.get("sampling") != "override":
                self.odd("belong to a run whose sampler is the client's, so none is pinned", e)
                return
            want, keys = self.sampling, canary_mod.SAMPLER_KEYS
        elif turn in canary_mod.SAMPLED_TURN.values():
            want, keys = self.sampled, canary_mod.SAMPLED_KEYS
        else:
            want, keys = GREEDY, tuple(GREEDY)
        off = {k: got.get(k) for k in keys if k not in want or got.get(k) != want[k]}
        if off:
            self.bad("were not sampled with the run's pinned sampler", e, f"{off} != {({k: want.get(k) for k in off})}")

    def _prompt(self, e: dict[str, Any]) -> None:
        from .proxy import derive_seed

        req = e.get("request") or {}
        if not isinstance(req.get("messages_json"), str):
            return self.bad("lack request.messages_json (the request as sent)", e)
        if self._renderer is None and self._renderer_error is None:
            try:
                self._renderer = self.renderer_for(self.meta["config_id"], bool(self.sampling.get("enable_thinking")))
            except Exception as ex:
                self._renderer_error = f"{type(ex).__name__}: {ex}"
        if self._renderer is None:
            return self.bad("could not be rebuilt: the tokenizer does not load", e, self._renderer_error or "")
        try:
            messages = json.loads(req["messages_json"])
            tools = json.loads(req["tools_json"]) if req.get("tools_json") else None
            if canonical(messages) != canonical(req.get("messages")) or canonical(tools) != canonical(req.get("tools")):
                return self.bad("have a request as sent that differs from the request logged beside it", e)
            shown = None if req.get("tool_choice") == "none" else tools
            key = canonical([req["messages_json"], req.get("tools_json"), req.get("tool_choice")]) if e.get("bench") == canary_mod.BENCH else ""
            if key and key in self._rendered:
                sha, ids = self._rendered[key]
            else:
                r = self._renderer.render(messages, shown)
                sha, ids = r.sha256, r.ids
                if key:
                    self._rendered[key] = (sha, ids)
        except Exception as ex:
            return self.bad("could not be rebuilt", e, f"{type(ex).__name__}: {ex}")
        if sha != e.get("prompt_sha256") or len(ids) != e.get("prompt_tokens"):
            return self.bad("do not rebuild to the traced prompt (prompt_sha256)", e)
        self.tally["rebuilt"] += 1
        turn = e.get("turn")
        if e.get("bench") == canary_mod.BENCH:
            run_seed = None if turn in canary_mod.SAMPLED_TURN.values() else 0
        else:
            run_seed = self.sampling.get("run_seed") if self.sampling.get("sampling") == "override" else None
        if run_seed is not None and (e.get("sampling") or {}).get("seed") != derive_seed(int(run_seed), ids):
            self.bad("do not carry the seed derived from the run seed and the prompt", e)

    def report(self, err: Callable[[str], None], warn: Callable[[str], None]) -> None:
        twice = sorted(k for k, n in self.turns.items() if n > 1)
        if twice:
            err(f"{len(twice)} (episode, turn) pair(s) occur more than once, e.g. {twice[0]}")
        for what, where in self.problems.items():
            err(f"{len(where)} event(s) {what} ({'; '.join(where[:MAX_EXAMPLES])})")
        for what, where in self.warnings.items():
            warn(f"{len(where)} event(s) {what} ({'; '.join(where[:MAX_EXAMPLES])})")


def _check_canaries(meta: dict[str, Any], canary_events: list[dict[str, Any]], store: canary_mod.ExpectedStore,
                    err: Callable[[str], None], sampled: bool) -> list[dict[str, Any]]:
    """The greedy canaries (or the sampled one) against run.json and the stored expectation. Returns the expectation used."""
    turns = canary_mod.SAMPLED_TURN if sampled else canary_mod.PHASE_TURN
    keys = canary_mod.SAMPLED_KEYS if sampled else canary_mod.SAMPLER_KEYS
    what = "sampled canary" if sampled else "canary"
    recorded = {}
    for phase, field_name in (("start", "canary_start"), ("end", "canary_end")):
        rec = meta.get(field_name) or {}
        rec = (rec.get("sampled") or {}) if sampled else rec
        recorded[phase] = rec
        label = f"{field_name}.sampled" if sampled else field_name
        evs = canary_mod.phase_events(canary_events, phase, turns)
        if not evs:
            err(f"no {phase} {what} events in the trace")
            continue
        if rec.get("hash") != canary_mod.canary_hash(evs):
            err(f"{label} hash in run.json does not match the {what} events in the trace")
        if rec.get("passed") is not True:
            err(f"{label} did not pass")
    s, e_ = canary_mod.phase_events(canary_events, "start", turns), canary_mod.phase_events(canary_events, "end", turns)
    if s and e_ and canary_mod.canary_hash(s) != canary_mod.canary_hash(e_):
        err(f"{what} outputs differ between the start and the end of the run")
    csha = recorded.get("start", {}).get("canaries_sha256")
    sampler = canary_mod.sampler_from_events(s, (meta.get("sampling") or {}).get("enable_thinking"), keys) if s else None
    expected = store.find(meta.get("config_id", ""), sampler, csha) if csha and sampler else None
    if expected is None:
        err(f"no stored {what} expectation for this config and sampler (runs/canary_expected.json)")
        return []
    if s and canary_mod.canary_hash(s) != expected["hash"]:
        err(f"{what} outputs differ from the stored expectation for this config")
    return [expected]


def _check_run(layout: Layout, run_dir: Path, ledger_entry: Any, store: canary_mod.ExpectedStore, chk: Check,
               renderer_for: RendererFor, tally: Counter[str]) -> None:
    rid = run_dir.name

    def err(msg: str) -> None:
        chk.errors.append(f"{rid}: {msg}")

    def warn(msg: str) -> None:
        chk.warnings.append(f"{rid}: {msg}")

    try:
        meta = mf.read_json(run_dir / "run.json")
    except (OSError, json.JSONDecodeError) as e:
        return err(f"run.json unreadable ({e})")
    for p in mf.validate_run_manifest(meta):
        err(p)
    if meta.get("run_id") != rid:
        err(f"run.json run_id is {meta.get('run_id')!r}")

    # ---- ledger vs files
    if ledger_entry is None:
        err("closed run is not in LEDGER.md")
    else:
        if ledger_entry.trace_last_hash != meta.get("trace_last_hash"):
            err("LEDGER.md trace_last_hash differs from run.json")
        if ledger_entry.run_json_sha256 and ledger_entry.run_json_sha256 != sha256_file(run_dir / "run.json"):
            err("run.json was changed after the run closed (hash differs from LEDGER.md)")
    results_path = run_dir / "results.jsonl"
    if not results_path.exists():
        err("results.jsonl is missing")
    elif ledger_entry is not None and ledger_entry.results_sha256 and ledger_entry.results_sha256 != sha256_file(results_path):
        err("results.jsonl was changed after the run closed (hash differs from LEDGER.md)")

    # ---- trace
    trace = find_trace(run_dir)
    if trace is None or trace.suffix != ".zst":
        return err("no closed trace (trace.jsonl.zst)")
    rep = ChainReport(str(trace))
    per_episode: Counter[str] = Counter()
    canary_events: list[dict[str, Any]] = []
    unattributed = 0
    no_prompt_tokens = 0
    events = _Events(meta, renderer_for, tally)
    for e in iter_checked(trace, rep):
        if not isinstance(e.get("prompt_tokens"), int) or isinstance(e.get("prompt_tokens"), bool):
            no_prompt_tokens += 1
        if e.get("run_id") != rid:
            unattributed += 1
        if e.get("bench") == canary_mod.BENCH:
            canary_events.append(e)
        elif e.get("bench") is None or e.get("item_id") is None or not e.get("episode_id") or e.get("turn") is None:
            unattributed += 1
        else:
            per_episode[e["episode_id"]] += 1
        events.add(e)
    for e in rep.errors:
        err(f"trace: {e}")
    if rep.ok:
        if rep.last_hash != meta.get("trace_last_hash"):
            err("trace chain head differs from run.json trace_last_hash (the trace was rewritten)")
        if ledger_entry is not None:
            if rep.last_hash != ledger_entry.trace_last_hash:
                err("trace chain head differs from LEDGER.md (the trace was rewritten)")
            if ledger_entry.n_events is not None and ledger_entry.n_events != rep.n_events:
                err(f"trace has {rep.n_events} events, LEDGER.md says {ledger_entry.n_events}")
    if no_prompt_tokens:
        err(f"{no_prompt_tokens} trace event(s) do not record prompt_tokens (the pilot reports the longest prompt per benchmark from it)")
    if unattributed:
        err(f"{unattributed} trace event(s) lack run_id/bench/item_id/episode_id/turn headers or carry another run's id")
    events.report(err, warn)

    # ---- canaries
    used = _check_canaries(meta, canary_events, store, err, sampled=False)
    if rep.schema == "trace/1":
        tally["trace1_runs"] += 1
    else:
        tally["trace2_runs"] += 1
        used += _check_canaries(meta, canary_events, store, err, sampled=True)
        then = meta.get("canary_expected_sha256")
        if not then:
            err("run.json does not record canary_expected_sha256")
        else:
            held = store.history().get(then)
            if held is None or any(x not in held for x in used):
                err("canary_expected.json no longer contains, unchanged, what it contained when this run closed")
            else:
                tally["expected_file_ok"] += 1
        if ledger_entry is not None and not ledger_entry.prev_line_sha256:
            err("its LEDGER.md line is not chained (prev_line_sha256 is empty)")
        if "memory" not in meta:
            err("run.json does not record peak memory (decision 18)")
        else:
            mem = meta["memory"] or {}
            parts = [mem.get("model_process"), mem.get("proxy") if events.runtime == "gguf" else None]
            if not mem or any(p is not None and not p.get("peak_bytes") for p in parts) or not parts[0]:
                warn("peak memory was not measured")
            else:
                tally["memory_ok"] += 1

    # ---- artifact manifest and item list
    if meta.get("artifact_manifest_sha256") is not None:
        _, now = mf.load_artifact_manifest(layout, meta["config_id"])
        if now != meta["artifact_manifest_sha256"]:
            err("artifact manifest differs from the one the run used")
    else:
        warn("ran without an artifact manifest (model files not pinned by hash)")
    il = meta.get("item_list") or {}
    if il.get("path"):
        p = layout.root / il["path"]
        if not p.exists():
            err(f"item list {il['path']} is missing")
        elif sha256_file(p) != il.get("sha256"):
            err(f"item list {il['path']} changed since the run")

    # ---- results vs trace
    if results_path.exists():
        try:
            results = read_results(results_path)
        except ScoreError as ex:
            return err(str(ex))
        if il.get("n") is not None and il["n"] != len(results):
            warn(f"item list has {il['n']} items, results.jsonl has {len(results)} episodes")
        for r in results:
            n_trace, claimed = per_episode.get(r["episode_id"], 0), r.get("n_model_calls")
            if isinstance(claimed, int) and n_trace < claimed:
                err(f"{r['episode_id']}: results claim {claimed} model calls, the trace holds {n_trace}")
            elif isinstance(claimed, int) and n_trace > claimed:
                warn(f"{r['episode_id']}: trace holds {n_trace} model calls, results claim {claimed}")
        orphans = sorted(set(per_episode) - {r["episode_id"] for r in results})
        if orphans:
            warn(f"{len(orphans)} episode(s) in the trace have no results line, e.g. {orphans[0]}")


def _check_simulators(closed_dirs: list[Path], chk: Check) -> None:
    """Every tau2 run of a root must have had the same user: a config scored against another simulator is not comparable."""
    seen: dict[str, list[str]] = {}
    recorded_limits = True
    for d in closed_dirs:
        try:
            meta = mf.read_json(d / "run.json")
        except (OSError, json.JSONDecodeError):
            continue
        if meta.get("bench") != SIM_BENCH:
            continue
        sim = meta.get("simulator")
        if not isinstance(sim, dict) or not sim.get("provider"):
            chk.errors.append(f"{d.name}: a {SIM_BENCH} run without a recorded simulator")
            continue
        recorded_limits = recorded_limits and all(k in sim for k in SIMULATOR_KEYS)
        seen.setdefault(canonical({k: sim.get(k) for k in SIMULATOR_KEYS}), []).append(d.name)
    if len(seen) > 1:
        chk.errors.append(f"{SIM_BENCH} runs used {len(seen)} different simulators: "
                          + "; ".join(f"{k} in {len(v)} run(s), e.g. {v[0]}" for k, v in sorted(seen.items())))
    elif seen:
        (k, v), = seen.items()
        chk.notes.append(f"one {SIM_BENCH} simulator in {len(v)} run(s): {k}"
                         + ("" if recorded_limits else " (thinking_level and max_output_tokens not recorded by these runs)"))


def _tally_notes(t: Counter[str]) -> list[str]:
    notes = [f"{t['events']} events: config, pinned sampler and backend_prompt_tokens == prompt_tokens checked"]
    if t["trace2_runs"]:
        notes.append(f"trace/2: {t['rebuilt']}/{t['trace2_events']} prompts rebuilt, cache_n == 0 on {t['cache_n0']} GGUF events, "
                     f"canary_expected.json unchanged for {t['expected_file_ok']}/{t['trace2_runs']} runs, "
                     f"peak memory in {t['memory_ok']}/{t['trace2_runs']} runs")
    if t["trace1_runs"]:
        notes.append(f"trace/1: {t['trace1_runs']} runs ({t['trace1_events']} events): cache_n, the request as sent, the sampled "
                     "canary and peak memory not recorded")
    return notes


def _check_claims(layout: Layout, chk: Check) -> None:
    """Rebuild claims.json (registered resample counts, the saved copy of the spend ledger) and compare the bytes."""
    try:
        from .analysis.claims import build, differences

        published = layout.claims_json.read_bytes()
        found = differences(published, build(layout.out_root, repo=layout.root))
    except Exception as e:  # missing or damaged inputs must be reported, never crash the verifier
        chk.errors.append(f"the claims could not be rebuilt ({type(e).__name__}: {e})")
        return
    if found:
        chk.errors.append("rebuilt claims.json differs from data/claims.json")
        chk.errors += found


def verify(layout: Layout, deep: bool = False, ledger_path: Path | None = None,
           renderer_for: RendererFor | None = None, release: bool = False) -> VerifyReport:
    """Run every check. ``ledger_path`` is a copy of LEDGER.md obtained elsewhere (the public git
    repository, a dataset release); without it the local LEDGER.md is used, which proves the runs
    match the ledger but not that the ledger itself is the one that was published. ``renderer_for`` rebuilds the
    prompts of ``trace/2`` runs (default: the study's tokenizers, :func:`study_renderers`). ``release`` also demands
    ``data/claims.json``: a published data set without its numbers proves nothing about them."""
    report = VerifyReport()
    ledger_file = ledger_path or layout.ledger

    # 1. ledger
    ledger_chk = Check("ledger matches the runs on disk")
    report.checks.append(ledger_chk)
    try:
        entries = parse_ledger(ledger_file)
    except ValueError as e:
        ledger_chk.errors.append(str(e))
        entries = []
    if not ledger_file.exists():
        ledger_chk.warnings.append(f"{ledger_file.name} does not exist yet")
    if ledger_path is not None:
        ledger_chk.notes.append(f"against {ledger_path}")
    chain_errors, unchained = check_ledger_chain(entries)
    ledger_chk.errors += chain_errors
    if unchained:
        ledger_chk.notes.append(f"{unchained} line(s) unchained (written before the chain existed)")
    by_id: dict[str, Any] = {}
    for en in entries:
        if en.run_id in by_id:
            ledger_chk.errors.append(f"{en.run_id}: listed twice in LEDGER.md")
        by_id[en.run_id] = en
    run_dirs = layout.run_dirs()
    closed_dirs = []
    for d in run_dirs:
        try:
            status = mf.read_json(d / "run.json").get("status")
        except (OSError, json.JSONDecodeError):
            ledger_chk.errors.append(f"{d.name}: run.json is unreadable")
            continue
        if status == "closed":
            closed_dirs.append(d)
        else:
            ledger_chk.warnings.append(f"{d.name}: not closed (status {status}); it is not part of the evidence")
    on_disk = {d.name for d in closed_dirs}
    for rid in sorted(set(by_id) - on_disk):
        ledger_chk.errors.append(f"{rid}: in LEDGER.md but its run folder is missing or not closed (deleted run?)")
    ledger_chk.notes.append(f"{len(entries)} ledger lines, {len(closed_dirs)} closed runs")

    # 2. runs
    runs_chk = Check("runs: traces, chains, canaries, manifests")
    report.checks.append(runs_chk)
    store = canary_mod.ExpectedStore(layout.canary_expected)
    renderers: RendererFor | None = renderer_for

    def renderer(config_id: str, thinking: bool) -> Any:
        nonlocal renderers
        if renderers is None:                    # loaded only if a run needs it
            renderers = study_renderers(layout)
        return renderers(config_id, thinking)

    tally: Counter[str] = Counter()
    for d in closed_dirs:
        try:
            _check_run(layout, d, by_id.get(d.name), store, runs_chk, renderer, tally)
        except Exception as e:  # a damaged run must be reported, never crash the verifier
            runs_chk.errors.append(f"{d.name}: could not be checked ({type(e).__name__}: {e})")
    runs_chk.notes.append(f"{len(closed_dirs)} runs")
    if closed_dirs:
        runs_chk.notes += _tally_notes(tally)
    _check_simulators(closed_dirs, runs_chk)

    # 3. artifact manifests
    art_chk = Check("artifact manifests" + (" and model files (deep)" if deep else ""))
    report.checks.append(art_chk)
    configs = set()
    if layout.artifacts.is_dir():
        for p in sorted(layout.artifacts.glob("*/*.manifest.json")):
            try:
                configs.add(json.loads(p.read_text(encoding="utf-8"))["config_id"])
            except (OSError, ValueError, KeyError):
                art_chk.errors.append(f"{p.relative_to(layout.root)}: unreadable or lacks config_id")
    for d in closed_dirs:
        try:
            configs.add(mf.read_json(d / "run.json")["config_id"])
        except (OSError, KeyError, json.JSONDecodeError):
            pass
    for cid in sorted(configs):
        try:
            declared = json.loads(layout.artifact_manifest_path(cid).read_text(encoding="utf-8")).get("status", "built")
            if declared != "built":   # p1-models may record a config it could not build; nothing to hash
                art_chk.warnings.append(f"{cid}: manifest status is {declared!r}, not checked")
                continue
        except (OSError, ValueError):
            pass                      # missing or unreadable: check_artifact_manifest reports it
        try:
            art_chk.errors += mf.check_artifact_manifest(layout, cid, deep=deep)
        except Exception as e:
            art_chk.errors.append(f"{cid}: {type(e).__name__}: {e}")
    art_chk.notes.append(f"{len(configs)} configs")

    # 4. rescore
    score_chk = Check("rescoring reproduces data/items.parquet byte for byte")
    report.checks.append(score_chk)
    if not layout.items_parquet.exists():
        score_chk.errors.append(f"{layout.rel(layout.items_parquet)} does not exist (run: samebits score)")
    else:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out, table = write_items(layout, Path(tmp) / "items.parquet")
                if sha256_file(out) != sha256_file(layout.items_parquet):
                    score_chk.errors.append("rescored items.parquet differs from data/items.parquet")
                score_chk.notes.append(f"{table.num_rows} rows")
        except ScoreError as e:
            score_chk.errors.append(f"rescoring failed: {e}")
        except Exception as e:
            score_chk.errors.append(f"rescoring crashed ({type(e).__name__}: {e})")

    # 5. claims
    claims_chk = Check("claims.json rebuild reproduces data/claims.json byte for byte")
    report.checks.append(claims_chk)
    if not layout.claims_json.exists():
        if release:
            claims_chk.errors.append("data/claims.json is missing, and a release must publish it")
        else:
            claims_chk.notes.append("no claims.json yet")
    else:
        _check_claims(layout, claims_chk)
    return report
