"""Does our scoring agree with the official scorers? (docs/briefs/p2-pilot.md, step 10)

For every episode of every closed run under an output root, three verdicts must be the same:

1. ``results.jsonl`` ``success``: what the adapter wrote, from the benchmark's own scorer;
2. ``data/items.parquet`` ``success``: what ``samebits score`` made of it;
3. the **official verdict, derived again from the saved outputs**, by code that does not go through the adapter's
   record keeping:

   * **BFCL**: gorilla's own evaluator (``bfcl_eval.eval_checker.eval_runner``) is run again over a copy of the run's
     ``bfcl/result`` tree, and success is read from the fresh score files ("not on the failure list", plus each
     category's official ``accuracy`` against the share of successes we recorded);
   * **tau2**: the trajectory the adapter saved (``tau2_sims/*.json``, tau2's ``SimulationRun``) is evaluated again
     with tau2's own ``evaluate_simulation`` in the judge-free setting of Decision 6 (substring COMMUNICATE scoring,
     NL assertions out of the reward basis); no model is called (``litellm.completion`` is blocked);
   * **StateCarry**: there is no third-party scorer. The verdict is derived again from the hash-chained trace (the
     tool call re-parsed from the model's text, compared with the generator's own ``expected`` in the dataset that
     the run's item list names, with its sha256 checked; a list that names none is version 1's), and a handful of
     episodes are listed in full for a check by hand.

Any disagreement is reported, never repaired: a disagreement goes to the master (CLAUDE.md).

    .venv/bin/python -m samebits.bench.agreement --output-root pilot            # all of it; writes <output root>/agreement/
    .venv-bench/bin/python -m samebits.bench.agreement reeval --output-root pilot --out FILE   # only the .venv-bench half
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SCHEMA = "agreement/1"
REPO = Path(__file__).resolve().parents[3]
TAU2_SPLIT = "base"


# ------------------------------------------------------------------ shared: reading runs (json only, no pyarrow)
def closed_runs(runs_dir: Path, bench: str | None = None) -> list[Path]:
    out = []
    for d in sorted(runs_dir.iterdir()) if runs_dir.is_dir() else []:
        if not d.is_dir() or d.name.startswith(("_", ".")) or not (d / "run.json").exists():
            continue
        meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
        if meta.get("status") == "closed" and (bench is None or meta.get("bench") == bench):
            out.append(d)
    return out


def read_results(run_dir: Path) -> dict[str, dict[str, Any]]:
    """episode_id -> the adapter's record."""
    path = run_dir / "results.jsonl"
    return {r["episode_id"]: r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip())}


# ------------------------------------------------------------------ the .venv-bench half: official re-evaluation
def reeval_bfcl_one(run_dir: Path, scratch: Path) -> dict[str, Any]:
    """Run BFCL's evaluator again over a copy of ``run_dir/bfcl/result``. One process per run: ``bfcl_eval`` reads
    ``BFCL_PROJECT_ROOT`` once, at import."""
    from . import bfcl_adapter as ba

    src = run_dir / "bfcl" / "result"
    if not src.is_dir():
        return {"error": f"{src} does not exist"}
    shutil.rmtree(scratch, ignore_errors=True)
    shutil.copytree(src, scratch / "result")
    results = read_results(run_dir)
    categories = sorted({r["category"] for r in results.values()})
    ba.prepare_environment(scratch, "http://127.0.0.1:1")
    model = ba.register_model()
    from bfcl_eval.constants.category_mapping import VERSION_PREFIX
    from bfcl_eval.eval_checker import eval_runner
    from bfcl_eval.utils import get_directory_structure_by_category

    eval_runner.main([model], categories, str(scratch / "result"), str(scratch / "score"), partial_eval=True)
    out: dict[str, Any] = {"model": model, "categories": {}}
    for cat in categories:
        d = get_directory_structure_by_category(cat)
        res_file = scratch / "result" / model / d / f"{VERSION_PREFIX}_{cat}_result.json"
        score_file = scratch / "score" / model / d / f"{VERSION_PREFIX}_{cat}_score.json"
        evaluated = [json.loads(x)["id"] for x in res_file.read_text(encoding="utf-8").splitlines() if x.strip()] if res_file.exists() else []
        header: dict[str, Any] = {}
        failed: list[str] = []
        if score_file.exists():
            lines = [json.loads(x) for x in score_file.read_text(encoding="utf-8").splitlines() if x.strip()]
            header, failed = lines[0], [f["id"] for f in lines[1:]]
        out["categories"][cat] = {"evaluated": evaluated, "failed": failed, "header": header, "has_score_file": score_file.exists()}
    return out


def _tau2_rewards(run_dir: Path) -> dict[str, Any]:
    """Evaluate every saved trajectory of a tau2 run with tau2's own evaluator, judge-free."""
    from tau2.data_model.semantic_communication import CommunicateScorer, CommunicateScoring
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import RewardType
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation
    from tau2.run import get_tasks

    out: dict[str, Any] = {}
    for f in sorted((run_dir / "tau2_sims").glob("*.json")):
        doc = json.loads(f.read_text(encoding="utf-8"))
        domain, task_id = doc["domain"], str(doc["task_id"])
        sim = SimulationRun.model_validate(doc["simulation"])
        task = get_tasks(domain, task_split_name=TAU2_SPLIT, task_ids=[task_id])[0]
        ec = task.evaluation_criteria
        skipped = 0
        if ec is not None and RewardType.NL_ASSERTION in (ec.reward_basis or []):   # Decision 6: no paid judge grades anything
            task = task.model_copy(deep=True)
            task.evaluation_criteria.reward_basis = [b for b in ec.reward_basis if b != RewardType.NL_ASSERTION]
            skipped = len(ec.nl_assertions or [])
        info = evaluate_simulation(simulation=sim, task=task, evaluation_type=EvaluationType.ALL, solo_mode=False, domain=domain,
                                   strict_replay=True, communicate_scoring=CommunicateScoring(scorer=CommunicateScorer.SUBSTRING))
        out[doc["episode_id"]] = {"reward": info.reward, "success": bool(abs(info.reward - 1.0) < 1e-6),
                                  "termination": sim.termination_reason.value, "nl_assertions_skipped": skipped,
                                  "saved_reward": sim.reward_info.reward if sim.reward_info else None}
    return out


def reeval_tau2(runs_dir: Path) -> dict[str, Any]:
    """All tau2 runs, in this process. The paid API is out of reach: no key in the environment, no model call."""
    from .. import gemini

    gemini.scrub_environment(None)
    import litellm
    import tau2.utils.llm_utils as lu

    def blocked(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("the agreement check calls no model: a judge or simulator call was attempted")

    litellm.completion = lu.completion = blocked
    return {d.name: _tau2_rewards(d) for d in closed_runs(runs_dir, "tau2")}


def reeval_main(args: argparse.Namespace) -> int:
    from ..ledger import Layout

    layout = Layout.at(args.root, args.output_root)
    out: dict[str, Any] = {"schema": SCHEMA + "/reeval", "bfcl": {}, "tau2": {}}
    scratch_root = layout.out_root / "agreement" / "scratch"
    for d in closed_runs(layout.runs, "bfcl"):
        if args.only and d.name not in args.only:
            continue
        child = subprocess.run([sys.executable, "-m", "samebits.bench.agreement", "_bfcl", str(d), str(scratch_root / d.name)],
                               capture_output=True, text=True, check=False, cwd=layout.root)
        try:
            out["bfcl"][d.name] = json.loads(child.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            out["bfcl"][d.name] = {"error": f"the evaluator process failed (exit {child.returncode}): {child.stderr[-600:]}"}
    if not args.only or any("tau2" in n for n in args.only):
        out["tau2"] = reeval_tau2(layout.runs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
    return 0


# ------------------------------------------------------------------ the .venv half: compare
def statecarry_recheck(run_dir: Path, dataset: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Per episode: the verdict derived again from the trace and the generator's own ``expected``."""
    from ..ledger import TRACE_SCHEMAS, ChainReport, find_trace, iter_checked
    from ..toolparse import parse

    tasks = {t["id"]: t for t in dataset["tasks"]}
    out: dict[str, dict[str, Any]] = {}
    trace = find_trace(run_dir)
    assert trace is not None
    for e in iter_checked(trace, ChainReport(str(trace))):
        if e.get("bench") != "statecarry" or e.get("schema") not in TRACE_SCHEMAS:
            continue
        task = tasks[e["item_id"]]
        tools = e["request"].get("tools")
        reparsed = parse(e["text"], tools, thinking=False)
        calls = [{"name": c.name, "arguments": c.arguments} for c in reparsed.valid_calls]
        exp = task["expected"]
        ok = (len(calls) == 1 and calls[0]["name"] == exp["name"] and _same_args(exp["arguments"], calls[0]["arguments"]))
        out[e["episode_id"]] = {"success": bool(ok), "calls": calls, "expected": exp, "bucket": task["bucket"], "item_id": e["item_id"],
                                "prompt_is_the_datasets": e["request"]["messages"] == task["messages"],
                                "reparse_equals_trace": [c["name"] for c in calls] == [c.get("name") for c in (e.get("parsed") or {}).get("calls", []) if c.get("name")]}
    return out


def statecarry_dataset(run_dir: Path, root: Path) -> dict[str, Any]:
    """The dataset this run ran: the one named by ``items.json``, the runner's copy of the run's item list (its sha256
    must match the file), or version 1's for a list that names none. A run without that copy is not guessed at."""
    from ..bench.statecarry2.run import dataset_for_items

    return dataset_for_items(run_dir / "items.json", root=root)[0]


def _same_args(expected: dict[str, Any], got: dict[str, Any]) -> bool:
    """Exact typed equality, written afresh here: same keys, strings equal, numbers equal, ``bool`` is not a number."""
    if set(expected) != set(got):
        return False
    for k, ev in expected.items():
        gv = got[k]
        if isinstance(ev, bool) or isinstance(gv, bool):
            if ev is not gv:
                return False
        elif isinstance(ev, (int, float)):
            if not isinstance(gv, (int, float)) or abs(ev - gv) > 1e-9:
                return False
        elif ev != gv:
            return False
    return True


def compare(layout: Any, reeval: dict[str, Any], *, n_hand: int = 5, seed: int = 0) -> dict[str, Any]:
    import pyarrow.parquet as pq

    parquet: dict[tuple[str, str], bool] = {}
    if layout.items_parquet.exists():
        t = pq.read_table(layout.items_parquet, columns=["run_id", "item_id", "bench", "seed", "success"]).to_pylist()
        parquet = {(r["run_id"], f"{r['bench']}:{r['item_id']}:s{r['seed']}"): bool(r["success"]) for r in t}
    rows: list[dict[str, Any]] = []
    notes: list[str] = []
    categories: dict[str, dict[str, Any]] = {}
    for d in closed_runs(layout.runs):
        meta = json.loads((d / "run.json").read_text(encoding="utf-8"))
        bench, rid = meta["bench"], d.name
        results = read_results(d)
        if bench == "bfcl":
            ev = reeval["bfcl"].get(rid, {})
            if "error" in ev or "categories" not in ev:
                notes.append(f"{rid}: BFCL re-evaluation failed: {ev.get('error', 'no result')}")
            for eid, r in results.items():
                cat = ev.get("categories", {}).get(r["category"]) if "categories" in ev else None
                official = None if cat is None or r["item_id"] not in cat["evaluated"] else r["item_id"] not in cat["failed"]
                rows.append(_row(bench, rid, meta, r, official, parquet, "bfcl_eval re-run"))
            for cname, cat in (ev.get("categories") or {}).items():
                mine = [r["success"] for r in results.values() if r["category"] == cname]
                acc = (cat["header"] or {}).get("accuracy")
                agree = acc is not None and mine and abs(acc - sum(mine) / len(mine)) < 1e-9
                categories[f"{rid}/{cname}"] = {"official_accuracy": acc, "our_accuracy": (sum(mine) / len(mine)) if mine else None,
                                                "n": len(mine), "agree": bool(agree) if acc is not None else None}
        elif bench == "tau2":
            ev = reeval["tau2"].get(rid, {})
            for eid, r in results.items():
                official = ev[eid]["success"] if eid in ev else None
                rows.append(_row(bench, rid, meta, r, official, parquet, "tau2 evaluate_simulation, judge-free"))
        elif bench == "statecarry":
            try:
                ev = statecarry_recheck(d, statecarry_dataset(d, layout.root))
            except (OSError, ValueError, KeyError) as e:       # no verdict for the run, which fails the check
                ev = {}
                notes.append(f"{rid}: StateCarry re-derivation failed: {type(e).__name__}: {e}")
            for eid, r in results.items():
                row = _row(bench, rid, meta, r, ev[eid]["success"] if eid in ev else None, parquet, "re-derived from the trace + the generator's expected")
                if eid in ev:
                    row["detail"] = {k: ev[eid][k] for k in ("calls", "expected", "prompt_is_the_datasets", "reparse_equals_trace")}
                rows.append(row)
    sc = [r for r in rows if r["bench"] == "statecarry" and "detail" in r]
    rng = random.Random(f"agreement/{seed}")
    fails, passes = [r for r in sc if not r["ours"]], [r for r in sc if r["ours"]]
    pick = rng.sample(fails, min(len(fails), max(1, n_hand // 2))) if fails else []
    pick += rng.sample(passes, min(len(passes), n_hand - len(pick)))
    hand = [{k: r[k] for k in ("episode_id", "config_id", "ours", "official", "detail")} for r in pick[:n_hand]]
    by_bench: dict[str, dict[str, int]] = {}
    for r in rows:
        b = by_bench.setdefault(r["bench"], {"episodes": 0, "agree": 0, "disagree": 0, "no_official_verdict": 0, "parquet_differs": 0})
        b["episodes"] += 1
        b["agree"] += r["agrees"] is True
        b["disagree"] += r["agrees"] is False
        b["no_official_verdict"] += r["official"] is None
        b["parquet_differs"] += r["parquet"] is not None and r["parquet"] != r["ours"]
    bad_cat = [k for k, v in categories.items() if v["agree"] is False]
    ok = bool(rows) and all(b["disagree"] == 0 and b["no_official_verdict"] == 0 and b["parquet_differs"] == 0 for b in by_bench.values()) \
        and not bad_cat and not notes
    return {"schema": SCHEMA, "ok": ok, "by_bench": by_bench, "bfcl_category_accuracy": categories, "notes": notes,
            "disagreements": [r for r in rows if r["agrees"] is False or r["official"] is None or
                              (r["parquet"] is not None and r["parquet"] != r["ours"])],
            "statecarry_hand_check": hand,
            "statecarry_prompt_checks": {"prompt_is_the_datasets": all(r["detail"]["prompt_is_the_datasets"] for r in sc) if sc else None,
                                         "reparse_equals_trace": all(r["detail"]["reparse_equals_trace"] for r in sc) if sc else None},
            "n_episodes": len(rows)}


def _row(bench: str, rid: str, meta: dict[str, Any], r: dict[str, Any], official: bool | None, parquet: dict[tuple[str, str], bool],
         how: str) -> dict[str, Any]:
    ours = bool(r["success"])
    return {"bench": bench, "run_id": rid, "config_id": meta["config_id"], "episode_id": r["episode_id"], "item_id": r["item_id"],
            "category": r["category"], "ours": ours, "official": official, "agrees": None if official is None else official == ours,
            "parquet": parquet.get((rid, r["episode_id"])), "how": how}


def render_markdown(rep: dict[str, Any]) -> str:
    verdict = "AGREES" if rep["ok"] else "DOES NOT AGREE"
    lines = [f"# Agreement with the official scorers: {verdict}", "",
             f"{rep['n_episodes']} episodes. For each: our `success` (results.jsonl and items.parquet) against the official verdict "
             "derived again from the saved outputs.", "",
             "| benchmark | episodes | agree | disagree | no official verdict | items.parquet differs |", "|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {b} | {v['episodes']} | {v['agree']} | {v['disagree']} | {v['no_official_verdict']} | {v['parquet_differs']} |"
              for b, v in sorted(rep["by_bench"].items())]
    lines += ["", "How the official verdict is derived: BFCL = gorilla's `eval_runner` run again over a copy of the result tree; "
              "tau2 = `evaluate_simulation` on the saved trajectory, judge-free (substring COMMUNICATE, NL assertions out of the basis); "
              "StateCarry = re-derived from the trace against the generator's `expected` (no third-party scorer exists).", ""]
    if rep["notes"]:
        lines += ["## Problems", ""] + [f"- {n}" for n in rep["notes"]] + [""]
    if rep["disagreements"]:
        lines += ["## Disagreements", "", "| run | episode | ours | official | items.parquet |", "|---|---|---|---|---|"]
        lines += [f"| `{r['run_id']}` | {r['episode_id']} | {r['ours']} | {r['official']} | {r['parquet']} |" for r in rep["disagreements"]]
        lines.append("")
    cats = rep["bfcl_category_accuracy"]
    if cats:
        bad = [k for k, v in cats.items() if v["agree"] is False]
        lines += [f"BFCL category accuracy: official header `accuracy` equals our share of successes in {len(cats) - len(bad)} of {len(cats)} "
                  f"(run, category) pairs." + (f" Differing: {', '.join(bad)}" if bad else ""), ""]
    sp = rep["statecarry_prompt_checks"]
    if sp["prompt_is_the_datasets"] is not None:
        lines += [f"StateCarry: every traced prompt equals the dataset's messages: {sp['prompt_is_the_datasets']}; the call re-parsed from the "
                  f"model's text equals the traced parse: {sp['reparse_equals_trace']}.", ""]
    if rep["statecarry_hand_check"]:
        lines += ["## StateCarry, listed for a check by hand", ""]
        for h in rep["statecarry_hand_check"]:
            d = h["detail"]
            lines += [f"- `{h['episode_id']}` ({h['config_id']}): expected `{json.dumps(d['expected'], sort_keys=True)}`, "
                      f"the model called `{json.dumps(d['calls'], sort_keys=True)}`; ours = {h['ours']}, re-derived = {h['official']}"]
        lines.append("")
    return "\n".join(lines)


def compare_main(args: argparse.Namespace) -> int:
    from ..ledger import Layout

    layout = Layout.at(args.root, args.output_root)
    out_dir = Path(args.out) if args.out else layout.out_root / "agreement"
    out_dir.mkdir(parents=True, exist_ok=True)
    reeval_file = out_dir / "reeval.json"
    if args.reuse and reeval_file.exists():
        reeval = json.loads(reeval_file.read_text(encoding="utf-8"))
    else:
        py = Path(args.bench_python) if args.bench_python else REPO / ".venv-bench" / "bin" / "python"
        cmd = [str(py), "-m", "samebits.bench.agreement", "reeval", "--output-root", str(layout.out_root), "--out", str(reeval_file)]
        if args.root:
            cmd += ["--root", str(args.root)]
        r = subprocess.run(cmd, cwd=layout.root, check=False)
        if r.returncode != 0:
            print("the .venv-bench re-evaluation failed", file=sys.stderr)
            return 2
        reeval = json.loads(reeval_file.read_text(encoding="utf-8"))
    rep = compare(layout, reeval, n_hand=args.hand, seed=args.seed)
    (out_dir / "AGREEMENT.json").write_text(json.dumps(rep, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_markdown(rep)
    (out_dir / "AGREEMENT.md").write_text(md + "\n", encoding="utf-8")
    shutil.rmtree(out_dir / "scratch", ignore_errors=True)
    print(md)
    return 0 if rep["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_bfcl":                       # internal: one BFCL run in its own process
        print(json.dumps(reeval_bfcl_one(Path(argv[1]), Path(argv[2])), sort_keys=True))
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=None, help="repository root (default: the folder that holds configs/)")
    common.add_argument("--output-root", default=None, help="where runs/ and data/ are, relative to the root (the pilot: pilot)")
    common.add_argument("--out", default=None, help="where the files go (default: <output root>/agreement/)")
    re_p = sub.add_parser("reeval", parents=[common], help="the .venv-bench half: BFCL's and tau2's own evaluators, again")
    re_p.add_argument("--only", nargs="*", help="only these run ids (and tau2 with `tau2`)")
    re_p.set_defaults(fn=reeval_main)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--bench-python", help="python of .venv-bench (default: <repo>/.venv-bench/bin/python)")
    ap.add_argument("--reuse", action="store_true", help="reuse <out>/reeval.json instead of running the evaluators again")
    ap.add_argument("--hand", type=int, default=5, help="how many StateCarry episodes to list for a check by hand")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    if args.cmd == "reeval":
        if args.out is None:
            ap.error("reeval needs --out FILE")
        return reeval_main(args)
    return compare_main(args)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    raise SystemExit(main())
