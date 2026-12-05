"""The StateCarry adapter for item lists that name their dataset (CONTRACTS §6). A version 2 list runs here; a
version 1 list is handed to version 1's adapter unchanged, so the pilot's lists keep working."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from samebits.bench import statecarry as v1
from samebits.bench.common import (Episode, ProxyClient, ResultsWriter, episode_id, item_allowed_for_model, set_episode)
from samebits.gemini import repo_root

from .generate import SCHEMA, STUDY_FILE, load_dataset
from .scoring import expected_for, score_message


def named_dataset(doc: Any) -> tuple[str, str] | None:
    """(file, sha256) of the dataset an item list names, on the list itself or on all of its items (the runner's copy
    of a list holds only the items). None for a list that names none: those are version 1's."""
    items = doc["items"] if isinstance(doc, dict) else doc
    named = {(it.get("dataset"), it.get("dataset_sha256")) if isinstance(it, dict) else (None, None) for it in items}
    if isinstance(doc, dict) and doc.get("dataset"):
        top = (doc["dataset"], doc.get("dataset_sha256"))
        if named - {(None, None), top}:
            raise ValueError("the items name another dataset than their list")
        return top
    if named <= {(None, None)}:
        return None
    if len(named) != 1 or not all(next(iter(named))):
        raise ValueError("the items of one list must all name the same dataset and its sha256")
    return next(iter(named))


def dataset_for_items(path: str | Path, root: Path | None = None) -> tuple[dict[str, Any], list[Any]]:
    """(the dataset an item list names, its items). The name is relative to the repository, and the recorded sha256
    must match the file. A list that names no dataset gets version 1's."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    items = doc["items"] if isinstance(doc, dict) else doc
    named = named_dataset(doc)
    if named is None:
        return v1.load_dataset(), items
    file = Path(named[0])
    file = file if file.is_absolute() else (root or repo_root()) / file
    blob = file.read_bytes()
    if hashlib.sha256(blob).hexdigest() != named[1]:
        raise ValueError(f"{file} is not the file {path} was made from (sha256 differs)")
    return json.loads(blob), items


def selected_ids(items: list[Any], model: str | None) -> list[str]:
    return [it["id"] if isinstance(it, dict) else str(it) for it in items if item_allowed_for_model(it, model)]


def run(*, proxy_url: str, run_id: str, seed: int, out_path: str | Path, dataset: dict[str, Any] | None = None,
        buckets: list[str] | None = None, limit_per_bucket: int | None = None, proxy_client: ProxyClient | None = None,
        agent_model: str = "qwen35", task_ids: list[str] | None = None) -> dict[str, Any]:
    ds = dataset or load_dataset(STUDY_FILE)
    if ds["schema"] != SCHEMA:
        return v1.run_statecarry(proxy_url=proxy_url, run_id=run_id, seed=seed, out_path=out_path, dataset=ds, buckets=buckets,
                                 limit_per_bucket=limit_per_bucket, proxy_client=proxy_client, agent_model=agent_model,
                                 task_ids=task_ids)
    tasks = ds["tasks"]
    if task_ids is not None:
        want = set(task_ids)
        unknown = want - {t["id"] for t in tasks}
        if unknown:
            raise ValueError(f"item list names tasks that are not in the dataset: {sorted(unknown)[:5]}")
        tasks = [t for t in tasks if t["id"] in want]
    proxy = proxy_client or ProxyClient(proxy_url)
    writer = ResultsWriter(out_path, "statecarry")
    n = ok = 0
    per_bucket: dict[str, list[bool]] = {}
    seen: dict[str, int] = {}
    for task in tasks:
        b = task["bucket"]
        if buckets and b not in buckets:
            continue
        seen[b] = seen.get(b, 0) + 1
        if limit_per_bucket and seen[b] > limit_per_bucket:
            continue
        eid = episode_id("statecarry", task["id"], seed)
        if eid in writer.done:
            continue
        ep = Episode(run_id=run_id, bench="statecarry", item_id=task["id"], seed=seed)
        set_episode(ep)
        try:
            resp = proxy.chat({"model": agent_model, "messages": task["messages"], "tools": ds["tools"][task["scenario"]]}, ep)
        finally:
            set_episode(None)
        verdict = score_message(task, resp["choices"][0]["message"])
        writer.write({
            "episode_id": eid, "item_id": task["id"], "category": b, "seed": seed,
            "official": verdict, "success": verdict["match"], "n_model_calls": ep.n_model_calls,
            "expected": expected_for(task),
            "meta": {"level": task["level"], "scenario": task["scenario"], "prompt_tokens_nominal": task["prompt_tokens"],
                     "usage": resp.get("usage"), "finish_reason": resp["choices"][0].get("finish_reason"),
                     "diagnostics": (resp.get("samebits") or {}).get("diagnostics"), "infra_retries": ep.infra_retries},
        })
        n += 1
        ok += verdict["match"]
        per_bucket.setdefault(b, []).append(verdict["match"])
    return {"run_id": run_id, "episodes": n, "successes": ok,
            "accuracy_by_bucket": {b: round(sum(v) / len(v), 4) for b, v in per_bucket.items()}}
