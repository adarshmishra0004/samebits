"""BFCL v4 adapter (Berkeley Function-Calling Leaderboard, ``third_party/gorilla`` at the pinned commit).

    BFCL's own OpenAI-compatible function-calling handler -> samebits.proxy -> HF chat template -> model
    BFCL's own evaluator (bfcl_eval.eval_checker.eval_runner) -> score files -> results.jsonl (CONTRACTS §6)

* The model is reached ONLY through the proxy: the handler's OpenAI client points at the proxy, so prompts are
  rendered by our HF template, never by BFCL's. Nothing here has a Gemini key; no BFCL category uses a judge.
* Each model call carries the X-Samebits-* headers (item = BFCL test id, turn = index of the call in the episode).
* BFCL writes its raw ``result/`` and ``score/`` trees under ``runs/<run_id>/bfcl/`` (``BFCL_PROJECT_ROOT``),
  never inside ``third_party/``.
* The official scorer lists only FAILING entries in its score files, so ``success`` = "not in the failure list".
"""
from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

from .. import gemini
from ..errors import (CONTEXT_WINDOW_EXCEEDED, ContextWindowExceeded, HarnessAbort, InfrastructureAbort,
                      InfrastructureError, run_adapter_main)
from .common import (Episode, ResultsWriter, add_runner_args, current_episode, emit_summary, endpoint_to_proxy_url,
                     episode_id, load_items_file, make_run_id, set_episode)

log = logging.getLogger("samebits.bfcl")

REGISTRY_NAME = "samebits-qwen35-FC"
# PREREGISTRATION §3.6: multi-turn (base, miss-func, miss-param, long-context), relevance/irrelevance, live.
DEFAULT_CATEGORIES = (
    "multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context",
    "irrelevance", "live_irrelevance", "live_relevance",
    "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple",
)

# Test hook: an httpx transport for the handler's OpenAI client (None in production).
TEST_TRANSPORT: Any = None
_RUN: dict[str, Any] = {"run_id": "adhoc", "seed": 0}
CALLS: dict[str, int] = {}                          # test id -> number of model calls (this process)
INFRA_RETRIES: dict[str, list[dict[str, Any]]] = {}  # test id -> logged infrastructure retries
MAX_INFRA_RETRIES = 2
RETRY_SLEEP_S = 3.0


def prepare_environment(workdir: str | Path, proxy_url: str) -> None:
    """Point BFCL at the proxy and at a run-local output tree. Must run BEFORE ``import bfcl_eval``."""
    import sys

    if "bfcl_eval.constants.eval_config" in sys.modules:
        from bfcl_eval.constants import eval_config

        if Path(eval_config.PROJECT_ROOT).resolve() != Path(workdir).resolve():
            raise RuntimeError("bfcl_eval was already imported with a different BFCL_PROJECT_ROOT; "
                               "start a fresh process per run")
    Path(workdir).mkdir(parents=True, exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = str(Path(workdir).resolve())
    base = proxy_url.rstrip("/")
    os.environ["OPENAI_BASE_URL"] = base if base.endswith("/v1") else base + "/v1"
    os.environ["OPENAI_API_KEY"] = "samebits-local-proxy"     # a dummy: the proxy needs no key
    os.environ.pop("OPENAI_DEFAULT_HEADERS", None)


def _handler_class():
    import httpx
    import openai
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

    class SamebitsHandler(OpenAICompletionsHandler):
        """BFCL's OpenAI function-calling handler + per-call X-Samebits-* headers + logged infra retries."""

        def __init__(self, *a: Any, **kw: Any) -> None:
            super().__init__(*a, **kw)
            http = httpx.Client(timeout=900.0, transport=TEST_TRANSPORT)
            self.client = openai.OpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"],
                                        http_client=http, max_retries=0)

        def inference(self, test_entry: dict, include_input_log: bool, exclude_state_log: bool):
            ep = Episode(run_id=_RUN["run_id"], bench="bfcl", item_id=test_entry["id"], seed=_RUN["seed"])
            set_episode(ep)
            try:
                return super().inference(test_entry, include_input_log, exclude_state_log)
            finally:
                CALLS[ep.item_id] = ep.n_model_calls
                INFRA_RETRIES[ep.item_id] = ep.infra_retries
                set_episode(None)

        def generate_with_backoff(self, **kwargs: Any):   # replaces BFCL's RateLimit-only retry
            """One model call through the proxy. Infrastructure trouble (lost connection, timeout, 5xx) is retried
            on the same turn and, if it lasts, aborts the WHOLE adapter (:class:`InfrastructureAbort`, exit 75): BFCL
            would otherwise record it as the model's answer. A conversation that crossed the registered window
            (:class:`ContextWindowExceeded`) is the model's failure: BFCL records it as the item's answer and goes on.
            Any other 4xx is a harness bug (:class:`HarnessAbort`)."""
            ep = current_episode()
            headers = ep.next_headers() if ep else {}
            attempt = 0
            while True:
                t0 = time.time()
                try:
                    resp = self.client.chat.completions.create(extra_headers=headers, **kwargs)
                    return resp, time.time() - t0
                except (openai.APIConnectionError, openai.APITimeoutError) as e:   # incl. timeouts
                    reason = type(e).__name__
                except openai.APIStatusError as e:
                    code = int(getattr(e, "status_code", 0) or 0)
                    if code in (502, 503, 504):
                        reason = f"http_{code}"
                    elif code >= 500:
                        raise InfrastructureAbort(f"proxy failed on its side (http_{code}): {str(e)[:300]}") from None
                    elif error_type(e) == CONTEXT_WINDOW_EXCEEDED:
                        raise ContextWindowExceeded(window_message(e)) from None
                    else:
                        raise HarnessAbort(f"proxy refused the request (http_{code}): {str(e)[:300]}") from None
                if attempt >= MAX_INFRA_RETRIES:
                    raise InfrastructureAbort(f"proxy unreachable or failing after {attempt} infra retries ({reason})")
                attempt += 1
                if ep:
                    ep.infra_retries.append({"reason": reason, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
                time.sleep(RETRY_SLEEP_S)

    return SamebitsHandler


def error_type(e: Any) -> str | None:
    """The ``error.type`` of an OpenAI-client status error (``e.type``, else its parsed body)."""
    t = getattr(e, "type", None)
    if t:
        return str(t)
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        inner = body.get("error", body)
        return inner.get("type") if isinstance(inner, dict) else None
    return None


def window_message(e: Any) -> str:
    """The proxy's own message for a crossed window; it starts with ``context_window_exceeded``."""
    body = getattr(e, "body", None)
    inner = body.get("error", body) if isinstance(body, dict) else None
    msg = inner.get("message") if isinstance(inner, dict) else None
    msg = str(msg or e)[:400]
    return msg if msg.startswith(CONTEXT_WINDOW_EXCEEDED) else f"{CONTEXT_WINDOW_EXCEEDED}: {msg}"


def register_model(model_name: str = "qwen35") -> str:
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig

    MODEL_CONFIG_MAPPING[REGISTRY_NAME] = ModelConfig(
        model_name=model_name, display_name="samebits proxy (Qwen3.5, FC)", url="", org="samebits",
        license="n/a", model_handler=_handler_class(), is_fc_model=True, underscore_to_dot=True)
    return REGISTRY_NAME


# ---------------------------------------------------------------- items
def load_items(categories: list[str], ids_by_category: dict[str, list[str]] | None = None) -> dict[str, list[dict]]:
    from bfcl_eval.utils import load_dataset_entry

    out: dict[str, list[dict]] = {}
    for cat in categories:
        entries = load_dataset_entry(cat)
        if ids_by_category is not None:
            wanted = set(ids_by_category.get(cat, []))
            entries = [e for e in entries if e["id"] in wanted]
        out[cat] = entries
    return out


def _ground_truth(category: str) -> dict[str, Any]:
    from bfcl_eval.utils import is_relevance_or_irrelevance, load_ground_truth_entry

    if is_relevance_or_irrelevance(category):
        return {}
    return {g["id"]: g["ground_truth"] for g in load_ground_truth_entry(category)}


def tool_name(name: str) -> str:
    """The name the model sees: BFCL's handler replaces '.' by '_' in function names (OpenAI names have no dots)."""
    return name.replace(".", "_")


def _first_accepted(accepted: Any) -> Any:
    """The first accepted value of a BFCL ground-truth parameter (``None`` if it is optional-only). A nested dict
    value (``{key: [accepted values]}``) is reduced key by key the same way."""
    if not isinstance(accepted, list):
        return accepted
    first = next((v for v in accepted if v != ""), None)
    if isinstance(first, dict):
        reduced = {k: _first_accepted(v) for k, v in first.items()}
        return {k: v for k, v in reduced.items() if v is not None}
    return first


def single_turn_calls(ground_truth: list[dict[str, dict[str, list[Any]]]]) -> list[dict[str, Any]]:
    """BFCL single-turn ground truth (``[{func: {param: [accepted values]}}]``) -> contract calls. Every parameter
    takes its first accepted value; a parameter whose only accepted value is "" is optional and left out. The full
    accepted-value lists stay in ``expected.raw``: the official checker, not this list, decides ``arg_exact``."""
    calls = []
    for one in ground_truth:
        for fname, params in one.items():
            args = {p: v for p, accepted in params.items() if (v := _first_accepted(accepted)) is not None}
            calls.append({"name": tool_name(fname), "arguments": args})
    return calls


def _literal(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, SyntaxError):
        return ast.unparse(node)


def multi_turn_calls(ground_truth: list[list[str]], docs: list[dict] | None = None) -> list[dict[str, Any]]:
    """BFCL multi-turn ground truth (``[[ "cd(folder='x')", ...], ...]``, one list per turn) -> the flat list of calls.
    Positional arguments take the parameter names of the function's doc when it has one, else ``$0``, ``$1``..."""
    order = {tool_name(d["name"]): list((d.get("parameters") or {}).get("properties", {})) for d in docs or []}
    calls = []
    for turn in ground_truth:
        for src in turn:
            try:
                node = ast.parse(src.strip(), mode="eval").body
            except SyntaxError:
                continue
            if not isinstance(node, ast.Call):
                continue
            name = ast.unparse(node.func)
            params = order.get(tool_name(name), [])
            args: dict[str, Any] = {}
            for i, a in enumerate(node.args):
                args[params[i] if i < len(params) else f"${i}"] = _literal(a)
            for kw in node.keywords:
                if kw.arg:
                    args[kw.arg] = _literal(kw.value)
            calls.append({"name": tool_name(name), "arguments": args})
    return calls


def _expected(category: str, item_id: str, gt: dict[str, Any], entry: dict[str, Any] | None = None,
              success: bool = False) -> dict[str, Any]:
    """CONTRACTS §6 ``expected`` for one BFCL item (per-benchmark definitions: docs/METRICS.md).

    * irrelevance / live_irrelevance: no tool is needed (``calls: []``).
    * live_relevance: a call is needed but BFCL has no ground truth for it (``calls: null``; the name/argument
      metrics are not defined).
    * multi-turn: tools are needed; state-checked, so ``arg_exact`` and ``wrong_tool`` are null.
    * single-turn with ground truth: ``arg_exact`` is the official AST checker's verdict (= ``success``).
    """
    if "irrelevance" in category:
        return {"calls": [], "needs_tool": False, "allowed_tools": [], "raw": {"expect_no_call": True}}
    if "relevance" in category:
        return {"calls": None, "needs_tool": True, "allowed_tools": [], "arg_exact": None, "wrong_tool": None,
                "raw": {"expect_call": True}}
    raw = gt.get(item_id)
    if category.startswith("multi_turn"):
        docs = (entry or {}).get("function") if entry else None
        return {"calls": multi_turn_calls(raw or [], docs), "needs_tool": True, "allowed_tools": [],
                "arg_exact": None, "wrong_tool": None, "raw": raw}
    return {"calls": single_turn_calls(raw or []), "needs_tool": True, "allowed_tools": [],
            "arg_exact": bool(success), "raw": raw}


# ---------------------------------------------------------------- the pre-registered subset (Decision 10)
SUBSET_SEED = 0
PER_CATEGORY = {"multi_turn": 15, "other": 25}
SUBSET_FILE = gemini.repo_root() / "src" / "samebits" / "bench" / "items" / "bfcl_subset.json"


def make_subset(seed: int = SUBSET_SEED, categories: list[str] | None = None,
                ids_by_category: dict[str, list[str]] | None = None) -> dict[str, Any]:
    """A seeded sample, stratified by category: 15 per multi-turn category, 25 per other category, or every entry
    of a category that has fewer. Each category's ids are put in a seeded random order (``random.Random`` on a
    string seed, stable across Python versions) and the first k are taken; the result lists them in the dataset's
    own order. ``ids_by_category`` replaces the BFCL dataset (tests)."""
    import random

    cats = categories or list(DEFAULT_CATEGORIES)
    if ids_by_category is None:
        ids_by_category = {c: [e["id"] for e in v] for c, v in load_items(cats).items()}
    items: list[dict[str, str]] = []
    population: dict[str, int] = {}
    taken: dict[str, int] = {}
    for cat in cats:
        ids = list(ids_by_category[cat])
        k = PER_CATEGORY["multi_turn" if cat.startswith("multi_turn") else "other"]
        order = sorted(ids)
        random.Random(f"bfcl-subset/{seed}/{cat}").shuffle(order)
        keep = set(order[:k])
        chosen = [i for i in ids if i in keep]
        items += [{"category": cat, "id": i} for i in chosen]
        population[cat], taken[cat] = len(ids), len(chosen)
    return {"schema": "bfcl-items/1", "seed": seed, "per_category_cap": PER_CATEGORY,
            "population": population, "taken": taken, "items": items}


def write_subset(doc: dict[str, Any], path: str | Path = SUBSET_FILE) -> str:
    import hashlib

    blob = json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8") + b"\n"
    Path(path).write_bytes(blob)
    return hashlib.sha256(blob).hexdigest()


# ---------------------------------------------------------------- run
def generate(model: str, categories: list[str], entries: dict[str, list[dict]], result_dir: Path) -> None:
    """Run BFCL's own generation loop (resumable: ids already in the result files are skipped)."""
    from bfcl_eval import _llm_response_generation as gen

    args = Namespace(result_dir=result_dir, allow_overwrite=False, run_ids=False, include_input_log=False,
                     exclude_state_log=False, num_threads=1, temperature=0.001)
    all_entries = [e for cat in categories for e in entries[cat]]
    todo = gen.collect_test_cases(args, model, categories, all_entries)
    if todo:
        gen.generate_results(args, model, todo)


def evaluate(model: str, categories: list[str], result_dir: Path, score_dir: Path) -> None:
    from bfcl_eval.eval_checker import eval_runner

    eval_runner.main([model], categories, str(result_dir), str(score_dir), partial_eval=True)


def collect_results(model: str, categories: list[str], entries: dict[str, list[dict]], result_dir: Path,
                    score_dir: Path) -> list[dict]:
    from bfcl_eval.constants.category_mapping import VERSION_PREFIX
    from bfcl_eval.utils import get_directory_structure_by_category

    recs: list[dict] = []
    for cat in categories:
        d = get_directory_structure_by_category(cat)
        res_file = result_dir / model / d / f"{VERSION_PREFIX}_{cat}_result.json"
        score_file = score_dir / model / d / f"{VERSION_PREFIX}_{cat}_score.json"
        results = {}
        if res_file.exists():
            for line in res_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    results[r["id"]] = r
        failures: dict[str, dict] = {}
        header: dict[str, Any] = {}
        if score_file.exists():
            lines = [json.loads(x) for x in score_file.read_text(encoding="utf-8").splitlines() if x.strip()]
            header, failures = lines[0], {f["id"]: f for f in lines[1:]}
        gt = _ground_truth(cat)
        for e in entries[cat]:
            iid = e["id"]
            if iid not in results:
                continue
            failed = iid in failures
            res = results[iid]
            recs.append({
                "item_id": iid, "category": cat,
                "official": failures[iid] if failed else {"valid": True, "note": "absent from the official score file (it lists failures only)"},
                "success": not failed,
                "expected": _expected(cat, iid, gt, e, not failed),
                "meta": {"category_accuracy": header.get("accuracy"), "n_input_tokens": res.get("input_token_count"),
                         "n_output_tokens": res.get("output_token_count"), "latency": res.get("latency"),
                         "result_file": str(res_file),
                         "infra_retries": INFRA_RETRIES.get(iid, []),
                         "inference_error": isinstance(res.get("result"), str) and res["result"].startswith("Error during inference"),
                         "context_window_exceeded": isinstance(res.get("result"), str) and CONTEXT_WINDOW_EXCEEDED in res["result"]},
            })
    return recs


def run_bfcl(*, proxy_url: str, run_id: str, seed: int, categories: list[str], out_path: str | Path,
             workdir: str | Path | None = None, ids_by_category: dict[str, list[str]] | None = None,
             limit_per_category: int | None = None, agent_model: str = "qwen35") -> dict[str, Any]:
    out_path = Path(out_path)
    workdir = Path(workdir) if workdir else out_path.parent / "bfcl"
    prepare_environment(workdir, proxy_url)
    _RUN.update(run_id=run_id, seed=seed)
    model = register_model(agent_model)
    entries = load_items(categories, ids_by_category)
    if limit_per_category:
        entries = {c: v[:limit_per_category] for c, v in entries.items()}
    result_dir, score_dir = workdir / "result", workdir / "score"
    try:
        generate(model, categories, entries, result_dir)
    except InfrastructureAbort as e:        # the proxy or the machine failed: nothing may be scored
        raise InfrastructureError(e.reason) from None
    except HarnessAbort as e:
        raise RuntimeError(f"harness error: {e.reason}") from None
    evaluate(model, categories, result_dir, score_dir)
    recs = collect_results(model, categories, entries, result_dir, score_dir)
    writer = ResultsWriter(out_path, "bfcl")
    n = ok = 0
    for r in recs:
        eid = episode_id("bfcl", r["item_id"], seed)
        if eid in writer.done:
            continue
        r.update(episode_id=eid, seed=seed, n_model_calls=CALLS.get(r["item_id"], _count_calls(r)))
        # published as written: relative to the run folder, never the machine's own path
        r["meta"]["result_file"] = os.path.relpath(r["meta"]["result_file"], out_path.resolve().parent)
        writer.write(r)
        n += 1
        ok += r["success"]
    by_cat: dict[str, list[bool]] = {}
    for r in recs:
        by_cat.setdefault(r["category"], []).append(r["success"])
    return {"run_id": run_id, "episodes": n, "successes": ok,
            "accuracy_by_category": {c: round(sum(v) / len(v), 4) for c, v in by_cat.items()}}


def _count_calls(rec: dict) -> int:
    """Fallback for entries generated by an earlier process: one response per step is stored in the result file."""
    path = Path(rec["meta"]["result_file"])
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r["id"] == rec["item_id"]:
                res = r["result"]
                if rec["category"].startswith("multi_turn"):
                    return sum(len(turn) if isinstance(turn, list) else 1 for turn in res)
                return 1
    return 0


def main(argv: list[str] | None = None) -> None:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "subset":
        sp = argparse.ArgumentParser(prog="bfcl_adapter subset", description="Write the seeded, stratified item list")
        sp.add_argument("--seed", type=int, default=SUBSET_SEED)
        sp.add_argument("--out", default=str(SUBSET_FILE))
        a = sp.parse_args(argv[1:])
        doc = make_subset(a.seed)
        emit_summary({"out": a.out, "sha256": write_subset(doc, a.out), "n_items": len(doc["items"]), "taken": doc["taken"]})
        return
    ap = argparse.ArgumentParser(description="Run BFCL v4 categories against samebits.proxy (official evaluator). "
                                             "The runner calls it as: --endpoint E --items F --seed S --run-id R --out-dir D")
    add_runner_args(ap)
    ap.add_argument("--proxy-url", help="same as --endpoint (older spelling)")
    ap.add_argument("--run-id")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--categories", nargs="*", default=list(DEFAULT_CATEGORIES))
    ap.add_argument("--items", help="item-list JSON ({'items': [{'category','id'}...]}); default: all entries")
    ap.add_argument("--limit-per-category", type=int, help="only the first N entries of each category")
    ap.add_argument("--out", help="results.jsonl path (default <out-dir>/results.jsonl)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    proxy_url = endpoint_to_proxy_url(args.endpoint or args.proxy_url or "http://127.0.0.1:8100")
    run_id = args.run_id or make_run_id(args.config_id or "adhoc/gguf/adhoc", args.seed, "bfcl")
    out_dir = Path(args.out_dir) if args.out_dir else (Path(args.out).parent if args.out else gemini.repo_root() / "runs" / run_id)
    out = Path(args.out) if args.out else out_dir / "results.jsonl"
    ids = None
    if args.items:
        ids = {}
        for it in load_items_file(args.items):
            ids.setdefault(it["category"], []).append(it["id"])
        args.categories = [c for c in args.categories if c in ids]
    summary = run_bfcl(proxy_url=proxy_url, run_id=run_id, seed=args.seed, categories=args.categories,
                       out_path=out, workdir=out_dir / "bfcl", ids_by_category=ids,
                       limit_per_category=args.limit_per_category)
    emit_summary({**summary, "results": str(out)})


if __name__ == "__main__":
    run_adapter_main(main)
