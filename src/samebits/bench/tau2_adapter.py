"""tau2-bench adapter (retail / airline / telecom).

    agent  -> samebits.proxy   (OpenAI-compatible; carries the X-Samebits-* headers, CONTRACTS §2)
    user   -> samebits.gemini  (the ONLY route to Gemini; mock simulator unless SAMEBITS_SIM=gemini)
    score  -> tau2's own evaluator (see "Judge-free scoring" below)

How bypassing is made impossible
--------------------------------
tau2 calls ``litellm.completion`` from exactly one place (``tau2.utils.llm_utils.generate``). This module
replaces that function, in ``litellm`` and in ``tau2.utils.llm_utils``, with a dispatcher that accepts only
two model-name prefixes:

    ``samebits-agent/<anything>``  -> the proxy
    ``samebits-sim/<anything>``    -> samebits.gemini.GuardedGemini
    anything else                  -> BlockedModelError (never a network call)

On top of that, :func:`sanitize_environment` removes every Gemini/Google API key (and any variable whose value
equals the key) from ``os.environ`` before tau2 is imported, so litellm's own Gemini provider could not
authenticate even if something reached it.

Judge-free scoring (documented deviation from tau2's defaults; reported to the master)
-------------------------------------------------------------------------------------
tau2's default scorer makes paid LLM-judge calls that CLAUDE.md rule 9 forbids (only the user simulator may use
the API), and none of them can go to a local model without breaking the fixed-judge requirement:

* airline ``COMMUNICATE`` facts default to a *semantic* LLM judge -> we use tau2's original SUBSTRING scorer;
* retail ``NL_ASSERTION`` (40 of 114 tasks have a non-empty list) uses an OpenAI judge -> those tasks are scored
  on their remaining reward basis (DB) and flagged ``nl_assertions_skipped`` in the result record.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from .. import gemini
from ..errors import (CONTEXT_WINDOW_EXCEEDED, BatchStop, ContextWindowExceeded, InfrastructureError, is_fatal_exception,
                      is_infrastructure_exception, run_adapter_main)
from ..gemini import GuardedGemini
from .common import (Episode, ProxyClient, ResultsWriter, add_runner_args, current_episode, emit_summary,
                     endpoint_to_proxy_url, episode_id, make_run_id, set_episode, sha256_file)

log = logging.getLogger("samebits.tau2")

AGENT_PREFIX = "samebits-agent/"
SIM_PREFIX = "samebits-sim/"
DOMAINS = ("retail", "airline", "telecom")

class BlockedModelError(RuntimeError):
    """tau2 tried to reach a model that is neither the proxy nor the guarded simulator."""


# ---------------------------------------------------------------- environment hygiene
def sanitize_environment(key: str | None = None) -> list[str]:
    """Remove API keys from os.environ. Returns the NAMES removed (never values)."""
    return gemini.scrub_environment(key)


def assert_environment_clean(key: str | None = None) -> None:
    bad = gemini.environment_is_clean(key)
    if bad:
        raise RuntimeError(f"tau2 environment must not contain API keys; found variables: {bad}")


# ---------------------------------------------------------------- the dispatcher (replaces litellm.completion)
class Dispatcher:
    def __init__(self, proxy: ProxyClient, sim: GuardedGemini):
        self.proxy = proxy
        self.sim = sim
        self.agent_calls = 0
        # The first infrastructure failure seen since the last reset. tau2 (or a library under it) may wrap or
        # swallow an exception, so run_episode asks this instead of trusting what finally comes out.
        self.infra_error: BaseException | None = None
        self.fatal_error: BaseException | None = None      # a refused budget: the whole batch must stop
        self.window_error: ContextWindowExceeded | None = None  # the conversation crossed the registered window

    def __call__(self, model: str | None = None, messages: list[dict] | None = None, tools: list[dict] | None = None,
                 tool_choice: Any = None, **kwargs: Any):
        try:
            return self._dispatch(model, messages, tools, tool_choice)
        except BaseException as e:
            if self.fatal_error is None and is_fatal_exception(e):
                self.fatal_error = e
            elif self.infra_error is None and is_infrastructure_exception(e):
                self.infra_error = e
            elif self.window_error is None and isinstance(e, ContextWindowExceeded):
                self.window_error = e
            raise

    def _dispatch(self, model: str | None, messages: list[dict] | None, tools: list[dict] | None, tool_choice: Any):
        model = model or ""
        messages = messages or []
        if model.startswith((AGENT_PREFIX, SIM_PREFIX)):
            import litellm  # imported lazily: only inside .venv-bench

            if model.startswith(AGENT_PREFIX):
                return self._agent(model, messages, tools, tool_choice, litellm)
            return self._sim(model, messages, tools, litellm)
        raise BlockedModelError(f"model {model!r} is not routable: only {AGENT_PREFIX}* (proxy) and {SIM_PREFIX}* "
                                "(guarded simulator) are allowed")

    # -- agent: the proxy
    def _agent(self, model: str, messages: list[dict], tools: list[dict] | None, tool_choice: Any, litellm: Any):
        body: dict[str, Any] = {"model": model.removeprefix(AGENT_PREFIX), "messages": messages}
        if tools:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        data = self.proxy.chat(body, current_episode())
        self.agent_calls += 1
        data = {k: data[k] for k in ("id", "object", "created", "model", "choices", "usage") if k in data}
        resp = litellm.ModelResponse(**data)
        resp._hidden_params["response_cost"] = 0.0     # local model: no money
        return resp

    # -- user simulator: the guarded client
    def _sim(self, model: str, messages: list[dict], tools: list[dict] | None, litellm: Any):
        reply = self.sim.generate(messages, tools)
        tool_calls = [{"id": c["id"], "type": "function",
                       "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                      for c in reply.tool_calls]
        msg: dict[str, Any] = {"role": "assistant", "content": reply.text or (None if tool_calls else "")}
        if tool_calls:
            msg["tool_calls"] = tool_calls
        resp = litellm.ModelResponse(
            id=f"sim-{uuid.uuid4().hex[:12]}", model=model, created=int(time.time()),
            choices=[{"index": 0, "message": msg, "finish_reason": "tool_calls" if tool_calls else "stop"}],
            usage={"prompt_tokens": reply.tokens_in, "completion_tokens": reply.tokens_out,
                   "total_tokens": reply.tokens_in + reply.tokens_out})
        resp._hidden_params["response_cost"] = reply.cost_usd
        return resp


def install_dispatcher(dispatcher: Dispatcher) -> None:
    """Route every tau2 LLM call through ``dispatcher`` (call after sanitize_environment)."""
    import litellm
    import tau2.utils.llm_utils as lu

    litellm.completion = dispatcher
    lu.completion = dispatcher
    lu.get_response_cost = lambda response: float(response._hidden_params.get("response_cost", 0.0) or 0.0)
    # tau2 would otherwise try to use a Redis response cache for LLM calls
    lu.LLM_CACHE_ENABLED = False if hasattr(lu, "LLM_CACHE_ENABLED") else False
    if hasattr(litellm, "acompletion"):
        async def _blocked(*a: Any, **k: Any) -> None:
            raise BlockedModelError("litellm.acompletion is blocked; use the dispatcher")
        litellm.acompletion = _blocked


# ---------------------------------------------------------------- item lists
MAX_STEPS = 200      # tau2's own default (tau2.config.DEFAULT_MAX_STEPS); PREREGISTRATION decision 20


def task_item_id(domain: str, task_id: str) -> str:
    return f"{domain}/{task_id}"


def load_item_list(path: str | Path) -> list[dict[str, str]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["items"] if isinstance(data, dict) else data


def select_tasks(domain: str, task_ids: list[str] | None, split: str = "base"):
    from tau2.run import get_tasks

    return get_tasks(domain, task_split_name=split, task_ids=task_ids)


def strip_nl_assertions(task) -> tuple[Any, int]:
    """Judge-free scoring: drop NL_ASSERTION from the reward basis. Returns (task copy, n assertions skipped)."""
    from tau2.data_model.tasks import RewardType

    ec = task.evaluation_criteria
    if ec is None or RewardType.NL_ASSERTION not in (ec.reward_basis or []):
        return task, 0
    t = task.model_copy(deep=True)
    t.evaluation_criteria.reward_basis = [b for b in ec.reward_basis if b != RewardType.NL_ASSERTION]
    return t, len(ec.nl_assertions or [])


def make_subset(per_domain: dict[str, int], *, seed: int = 0, split: str = "base") -> dict[str, Any]:
    """A fixed subset stratified by domain. Each domain's tasks are put in a seeded random order and the first k are taken,
    so a smaller subset is always a prefix of a larger one. The full order is recorded for later resizing."""
    import random

    order: dict[str, list[str]] = {}
    items: list[dict[str, str]] = []
    for domain in DOMAINS:
        ids = sorted(str(t.id) for t in select_tasks(domain, None, split))
        random.Random(f"tau2-subset/{seed}/{domain}").shuffle(ids)
        order[domain] = ids
        items += [{"domain": domain, "task_id": i, "split": split} for i in ids[: per_domain.get(domain, 0)]]
    return {"schema": "tau2-items/1", "split": split, "seed": seed, "per_domain": per_domain, "items": items, "order": order}


def write_subset(doc: dict[str, Any], path: str | Path) -> str:
    import hashlib

    blob = json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8") + b"\n"
    Path(path).write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------- expected (CONTRACTS §6, docs/METRICS.md)
_DOMAIN_TOOLS: dict[str, tuple[list[str], list[str]]] = {}


def domain_tools(domain: str) -> tuple[list[str], list[str]]:
    """(lookup tools, state-changing tools) of the assistant in ``domain``. State-changing = tau2's own
    ``tool_mutates_state`` (its WRITE tools). The rest (READ, GENERIC, THINK) never change the database."""
    if domain not in _DOMAIN_TOOLS:
        from tau2.registry import registry

        env = registry.get_env_constructor(domain)()
        names = sorted(t.name for t in env.get_tools())
        mutating = [n for n in names if env.tools.tool_mutates_state(n)]
        _DOMAIN_TOOLS[domain] = ([n for n in names if n not in mutating], mutating)
    return _DOMAIN_TOOLS[domain]


def domain_lookup_tools(domain: str) -> list[str]:
    """Assistant tools of ``domain`` that do not change state. An agent may call them freely, so they are never a
    "wrong tool" even when the reference trajectory skips them."""
    return domain_tools(domain)[0]


def build_expected(domain: str, ec: dict[str, Any]) -> dict[str, Any]:
    """Ground truth for scoring. Only actions whose requestor is the *assistant* count: tau2's reference
    trajectory also lists actions the simulated USER performs (telecom's ``toggle_airplane_mode``...), which the
    agent under test never calls. ``compare_args`` is tau2's own rule for which arguments are compared.

    ``calls`` holds every assistant action (lookups too): they decide ``needs_tool`` and ``called_tool``.
    ``arg_calls`` holds only the state-changing ones: ``arg_exact`` is computed over those, never over lookups
    (a correct agent may skip or reorder a lookup the reference made). No state-changing action: ``arg_exact`` null."""
    actions = [a for a in (ec.get("actions") or []) if a.get("requestor", "assistant") == "assistant"]
    calls = []
    for a in actions:
        c: dict[str, Any] = {"name": a["name"], "arguments": a.get("arguments") or {}}
        if a.get("compare_args") is not None:
            c["compare_args"] = list(a["compare_args"])
        calls.append(c)
    lookups, mutating = domain_tools(domain)
    return {
        "calls": calls, "arg_calls": [c for c in calls if c["name"] in mutating], "needs_tool": bool(calls),
        "allowed_tools": lookups,
        "raw": {"actions": ec.get("actions"), "communicate_info": ec.get("communicate_info"),
                "env_assertions": ec.get("env_assertions"), "nl_assertions": ec.get("nl_assertions"),
                "reward_basis": ec.get("reward_basis")},
    }


def simulator_info(sim: GuardedGemini) -> dict[str, Any]:
    """``run.json`` ``simulator``: who played the user. ``verify`` requires these five to be identical in every
    tau2 run of a root, so that no config is compared against a differently set simulator."""
    if sim.mode == "mock":
        return {"provider": "mock", "model": "scripted_user_reply", "temperature": 0.0,
                "thinking_level": None, "max_output_tokens": None}
    return {"provider": "gemini", "model": sim.budget.model, "temperature": sim.budget.temperature,
            "thinking_level": sim.budget.thinking_level, "max_output_tokens": sim.budget.max_output_tokens}


# ---------------------------------------------------------------- one episode
def sim_file(sim_dir: Path, domain: str, task_id: str) -> Path:
    """Where the saved trajectory of one task lives: ``<sim_dir>/<domain>__<task id, made safe>-<8 hex of its sha256>.json``."""
    import hashlib
    import re

    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", task_id)[:60]
    return sim_dir / f"{domain}__{safe}-{hashlib.sha256(task_id.encode()).hexdigest()[:8]}.json"


def save_simulation(sim_dir: Path, domain: str, task_id: str, episode_id: str, sim_run: Any) -> Path:
    """Keep the whole trajectory (tau2's ``SimulationRun``: every message, tool call and result, termination reason) so
    that the official evaluator can be run on it again later (``samebits.bench.agreement``). Not part of the evidence
    hashes: the trace is, and it holds every agent call."""
    path = sim_file(sim_dir, domain, task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "tau2-sim/1", "episode_id": episode_id, "domain": domain, "task_id": task_id,
           "simulation": sim_run.model_dump(mode="json")}
    path.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    return path


def run_episode(*, domain: str, task, seed: int, run_id: str, dispatcher: Dispatcher, agent_model: str,
                user_model: str, max_steps: int = MAX_STEPS, max_errors: int = 10, save_dir: Path | None = None,
                sim_dir: Path | None = None) -> dict:
    from tau2.data_model.simulation import TextRunConfig
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.runner.batch import run_single_task

    item_id = task_item_id(domain, str(task.id))
    ep = Episode(run_id=run_id, bench="tau2", item_id=item_id, seed=seed)
    set_episode(ep)
    sim_before = (dispatcher.sim.stats.calls, dispatcher.sim.stats.cache_hits, dispatcher.sim.stats.cost_usd)
    scored_task, n_nl_skipped = strip_nl_assertions(task)
    config = TextRunConfig(
        domain=domain, agent="llm_agent", user="user_simulator",
        llm_agent=agent_model, llm_args_agent={}, llm_user=user_model, llm_args_user={},
        max_steps=max_steps, max_errors=max_errors, seed=seed, max_concurrency=1, num_trials=1,
        communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING),
    )
    t0 = time.time()
    dispatcher.infra_error = dispatcher.fatal_error = dispatcher.window_error = None
    sim_run = None
    try:
        sim_run = run_single_task(config, scored_task, seed=seed, evaluation_type=EvaluationType.ALL, save_dir=save_dir)
    except Exception as e:
        # A refused budget (BudgetExceeded) stops the whole batch (exit 76, never retried). Infrastructure (proxy
        # down, timeout, GeminiError) must never become a model failure either: abort the adapter (exit 75) so the
        # runner redoes the whole run. Any other crash is a harness bug and propagates too; only what the model
        # actually did (bad call, wrong answer, max steps) is scored.
        if dispatcher.fatal_error is not None or is_fatal_exception(e):
            cause = dispatcher.fatal_error or e
            raise BatchStop(f"{ep.episode_id}: {type(cause).__name__}: {cause}") from e
        if dispatcher.infra_error is not None or is_infrastructure_exception(e):
            cause = dispatcher.infra_error or e
            raise InfrastructureError(f"{ep.episode_id}: {type(cause).__name__}: {cause}"[:500]) from e
        if dispatcher.window_error is None and isinstance(e, ContextWindowExceeded):
            dispatcher.window_error = e
        if dispatcher.window_error is None:
            log.exception("episode %s raised a non-infrastructure error", ep.episode_id)
            raise
    finally:
        set_episode(None)
    if dispatcher.fatal_error is not None:       # tau2 swallowed it and carried on: the batch still stops
        raise BatchStop(f"{ep.episode_id}: {type(dispatcher.fatal_error).__name__}: {dispatcher.fatal_error}")
    if dispatcher.infra_error is not None:       # tau2 swallowed it and carried on: the episode is not valid
        raise InfrastructureError(f"{ep.episode_id}: {type(dispatcher.infra_error).__name__}: {dispatcher.infra_error}"[:500])
    error: str | None = None
    if dispatcher.window_error is not None:      # the model's failure: the episode ends where it crossed the window
        sim_run = None
        error = str(dispatcher.window_error)[:400]
    sim_calls = dispatcher.sim.stats.calls - sim_before[0]
    sim_hits = dispatcher.sim.stats.cache_hits - sim_before[1]
    sim_cost = dispatcher.sim.stats.cost_usd - sim_before[2]

    if sim_run is None:       # crossed the window: tau2's own rule for a premature end (evaluator.py) gives reward 0
        reward, termination, n_messages = 0.0, CONTEXT_WINDOW_EXCEEDED, None
        official = {"reward": 0.0, "reward_basis": None,
                    "info": {"note": f"Simulation terminated prematurely. Termination reason: {CONTEXT_WINDOW_EXCEEDED}"}}
    else:
        if sim_dir is not None:
            save_simulation(sim_dir, domain, str(task.id), ep.episode_id, sim_run)
        reward = sim_run.reward_info.reward if sim_run.reward_info else 0.0
        termination, n_messages = sim_run.termination_reason.value, len(sim_run.messages or [])
        official = (sim_run.reward_info.model_dump(mode="json") if sim_run.reward_info
                    else {"reward": 0.0, "info": {"note": "no reward info"}})
    ec = task.evaluation_criteria.model_dump(mode="json") if task.evaluation_criteria else {}
    rec = {
        "episode_id": ep.episode_id, "item_id": item_id, "category": domain, "seed": seed,
        "official": official,
        "success": bool(abs(reward - 1.0) < 1e-6),
        "n_model_calls": ep.n_model_calls,
        "sim_calls": sim_calls, "sim_cache_hits": sim_hits, "sim_cost_usd": round(sim_cost, 8),
        "expected": build_expected(domain, ec),
        "meta": {
            "termination_reason": termination,
            "n_messages": n_messages,
            "duration_s": round(time.time() - t0, 3),
            "nl_assertions_skipped": n_nl_skipped,
            "scorer": {"communicate": "substring", "nl_assertions": "skipped" if n_nl_skipped else "n/a"},
            "infra_retries": ep.infra_retries, "error": error,
            "simulator": dispatcher.sim.mode if dispatcher.sim.mode == "mock" else dispatcher.sim.budget.model,
        },
    }
    return rec


# ---------------------------------------------------------------- driver
def run_tau2(*, proxy_url: str, run_id: str, seed: int, items: list[dict[str, str]], out_path: str | Path,
             agent_model: str = "qwen35", sim: GuardedGemini | None = None, max_steps: int = MAX_STEPS,
             proxy_client: ProxyClient | None = None) -> dict[str, Any]:
    """Run ``items`` ([{"domain": ..., "task_id": ...}]) through the proxy; append to ``out_path`` (resumable)."""
    sim = sim or gemini.get_client()
    sim.arm()                                 # load the key into the client, then scrub every key from os.environ
    proxy = proxy_client or ProxyClient(proxy_url)
    dispatcher = Dispatcher(proxy, sim)
    install_dispatcher(dispatcher)
    writer = ResultsWriter(out_path, "tau2")
    n_ok = n_done = 0
    for it in items:
        domain, tid = it["domain"], str(it["task_id"])
        eid = episode_id("tau2", task_item_id(domain, tid), seed)
        if eid in writer.done:
            continue
        task = select_tasks(domain, [tid], it.get("split", "base"))[0]
        rec = run_episode(domain=domain, task=task, seed=seed, run_id=run_id, dispatcher=dispatcher,
                          agent_model=AGENT_PREFIX + agent_model, user_model=SIM_PREFIX + sim.budget.model,
                          max_steps=max_steps, sim_dir=Path(out_path).parent / "tau2_sims")
        writer.write(rec)
        n_done += 1
        n_ok += rec["success"]
        log.info("%s success=%s calls=%d sim_calls=%d cost=$%.5f", eid, rec["success"], rec["n_model_calls"],
                 rec["sim_calls"], rec["sim_cost_usd"])
    return {"run_id": run_id, "episodes": n_done, "successes": n_ok, "sim_mode": sim.mode, "simulator": simulator_info(sim),
            "sim_calls": sim.stats.calls, "sim_cache_hits": sim.stats.cache_hits, "sim_real_calls": sim.stats.real_calls,
            "sim_cost_usd": round(sim.stats.cost_usd, 8)}


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "subset":
        sp = argparse.ArgumentParser(prog="tau2_adapter subset", description="Write a stratified, seeded item list")
        sp.add_argument("--retail", type=int, required=True)
        sp.add_argument("--airline", type=int, required=True)
        sp.add_argument("--telecom", type=int, required=True)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--out", required=True)
        a = sp.parse_args(argv[1:])
        doc = make_subset({"retail": a.retail, "airline": a.airline, "telecom": a.telecom}, seed=a.seed)
        print(json.dumps({"out": a.out, "sha256": write_subset(doc, a.out), "n_items": len(doc["items"])}))
        return
    ap = argparse.ArgumentParser(description="Run tau2-bench items against samebits.proxy (simulator via the guarded client). "
                                             "The runner calls it as: --endpoint E --items F --seed S --run-id R --out-dir D")
    add_runner_args(ap)
    ap.add_argument("--proxy-url", help="same as --endpoint (older spelling)")
    ap.add_argument("--run-id", help="default: generated from --config-id")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--items", help="item-list JSON ({'items': [{'domain','task_id'}...]})")
    ap.add_argument("--domain", choices=DOMAINS, help="with --task-ids/--limit: ad-hoc items")
    ap.add_argument("--task-ids", nargs="*")
    ap.add_argument("--limit", type=int, help="only the first N items")
    ap.add_argument("--out", help="results.jsonl path (default <out-dir>/results.jsonl)")
    ap.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    gemini.get_client().arm()           # BEFORE tau2/litellm are imported: no key may be in this process's environment

    if args.items:
        items = load_item_list(args.items)
    elif args.domain:
        ids = args.task_ids
        if not ids:
            ids = [str(t.id) for t in select_tasks(args.domain, None)]
        items = [{"domain": args.domain, "task_id": i} for i in ids]
    else:
        ap.error("give --items or --domain")
    if args.limit:
        items = items[: args.limit]
    run_id = args.run_id or make_run_id(args.config_id or "adhoc/gguf/adhoc", args.seed, "tau2")
    out = args.out or str((Path(args.out_dir) if args.out_dir else gemini.repo_root() / "runs" / run_id) / "results.jsonl")
    proxy_url = endpoint_to_proxy_url(args.endpoint or args.proxy_url or "http://127.0.0.1:8100")
    summary = run_tau2(proxy_url=proxy_url, run_id=run_id, seed=args.seed, items=items, out_path=out,
                       max_steps=args.max_steps)
    emit_summary({**summary, "results": out})


if __name__ == "__main__":
    run_adapter_main(main)
