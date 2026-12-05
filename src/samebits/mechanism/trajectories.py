"""The sequences both runtimes replay.

**Items.** A seeded quarter of every stratum of the frozen item lists (BFCL category, tau2 domain), ``ceil(n/4)``
per stratum: 58 BFCL items and 15 tau2 tasks. The same items for every size (9B: BFCL only).

**Whose trajectory.** One shared set per size. Each item takes the seed-0 episode of ONE of the size's two reference
configs, alternating within the stratum (seeded), so half of the sequences were produced by llama.cpp and half by
MLX and neither format plays at home. Both runtimes then replay exactly the same token ids. An item whose assigned
episode does not exist is dropped and counted; the other runtime's episode is never substituted.

**Exact prompts.** A prompt is rebuilt from the traced request with the HF template (:func:`samebits.replay.rebuild_prompt`:
``request.messages_json`` and ``tools_json``, the request as sent) and must match the traced ``prompt_sha256``. A
``trace/1`` run did not log them, and canonical JSON sorts keys the template prints in their own order: such a call
needs a table of the tools in their original order, or it cannot be replayed.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from samebits import replay
from samebits.chat import ChatRenderer
from samebits.ledger import TRACE_SCHEMAS, read_trace

from . import labels
from .design import BENCHES, ITEMS_SHA256, REFERENCES, SUBSET_DENOMINATOR, SUBSET_SEED

REPO = Path(__file__).resolve().parents[3]                              # the samebits folder
ITEMS_DIR = Path(__file__).resolve().parents[1] / "bench" / "items"
PARENTS = {"bfcl": "bfcl_subset.json", "tau2": "tau2_subset_60.json"}
RUNTIMES = ("gguf", "mlx")
SCHEMA = "mechanism-items/1"


class PromptMismatch(ValueError):
    """The rebuilt prompt is not the traced one: this call cannot be replayed."""


def item_key(bench: str, item: Mapping[str, Any]) -> tuple[str, str]:
    """(stratum, item_id as the trace writes it)."""
    if bench == "bfcl":
        return str(item["category"]), str(item["id"])
    if bench == "tau2":
        return str(item["domain"]), f"{item['domain']}/{item['task_id']}"
    raise ValueError(f"the mechanism test has no {bench!r} trajectories")


def select(items: list[dict[str, Any]], bench: str, seed: int = SUBSET_SEED) -> list[dict[str, Any]]:
    """The mechanism subset of a parent list, in parent order, each item with the runtime its trajectory comes from."""
    by: dict[str, list[int]] = {}
    for i, it in enumerate(items):
        by.setdefault(item_key(bench, it)[0], []).append(i)
    chosen: dict[int, str] = {}
    turn = 0
    for stratum in sorted(by):
        order = list(by[stratum])
        random.Random(f"mechanism/{seed}/{bench}/{stratum}").shuffle(order)
        for i in order[: math.ceil(len(order) / SUBSET_DENOMINATOR)]:
            chosen[i] = RUNTIMES[turn % 2]
            turn += 1
    return [{**items[i], "trajectory": chosen[i]} for i in sorted(chosen)]


def subset_document(bench: str, items_dir: Path | None = None) -> tuple[dict[str, Any], bytes]:
    items_dir = items_dir or ITEMS_DIR
    blob = (items_dir / PARENTS[bench]).read_bytes()
    parent = json.loads(blob)["items"]
    items = select(parent, bench)
    doc = {"schema": SCHEMA, "bench": bench, "seed": SUBSET_SEED, "rule": f"ceil(n/{SUBSET_DENOMINATOR}) of every stratum; "
           "reference runtime alternates in the seeded order", "n": len(items), "items": items,
           "parent": {"path": f"src/samebits/bench/items/{PARENTS[bench]}", "sha256": hashlib.sha256(blob).hexdigest(),
                      "n": len(parent)}}
    return doc, json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=1).encode("utf-8") + b"\n"


def frozen_items(bench: str) -> list[dict[str, Any]]:
    """The registered mechanism items of ``bench``: the file whose sha256 Decision 17 writes down, which must also be
    what the rule above derives from the parent list."""
    path = ITEMS_DIR / f"mechanism_{bench}.json"
    blob = path.read_bytes()
    if hashlib.sha256(blob).hexdigest() != ITEMS_SHA256[bench] or blob != subset_document(bench)[1]:
        raise ValueError(f"{path} is not the registered item list (Decision 17)")
    return json.loads(blob)["items"]


# ---------------------------------------------------------------------------- calls
@dataclass(frozen=True)
class Call:
    """One traced model call of a reference trajectory: replayed as ``prompt_ids`` + teacher-forced ``targets``."""

    episode_id: str
    item_id: str
    seq: int
    bench: str
    stratum: str
    source: str                       # config_id the trajectory came from
    prompt_ids: tuple[int, ...]
    prompt_sha256: str
    targets: tuple[int, ...]
    classes: tuple[str, ...]
    text: str

    @property
    def call_id(self) -> str:
        return f"{self.episode_id}#{self.seq}"


def rebuild_prompt(renderer: ChatRenderer, event: Mapping[str, Any],
                   tool_order: Mapping[str, Any] | None = None) -> list[int]:
    """The traced prompt's token ids, rendered from the traced request as :mod:`samebits.replay` renders it.
    ``tool_order`` (``replay.load_tool_order``) is only for ``trace/1`` runs, which did not log the tools as sent."""
    how, tools = replay.rebuild_prompt(dict(event), renderer, dict(tool_order) if tool_order else None)
    if how == "unrebuildable":
        raise PromptMismatch(f"{event.get('episode_id')} seq {event.get('seq')}: no rebuilt prompt is the traced one "
                             f"({event.get('prompt_tokens')} tokens); does the trace log the request as sent "
                             "(request.messages_json and tools_json)?")
    req = event["request"]
    shown = None if req.get("tool_choice") == "none" else (tools or None)
    return renderer.render(replay.messages_of(req), shown).ids


def make_call(renderer: ChatRenderer, event: Mapping[str, Any], stratum: str,
              tool_order: Mapping[str, Any] | None = None) -> Call:
    prompt = rebuild_prompt(renderer, event, tool_order)
    lab = labels.label(renderer.tokenizer, event["output_ids"], event.get("stop_token"),
                       thinking=renderer.enable_thinking)
    return Call(str(event["episode_id"]), str(event["item_id"]), int(event["seq"]), str(event["bench"]), stratum,
                str(event["config"]), tuple(prompt), str(event["prompt_sha256"]), lab.targets, lab.classes, lab.text)


def closed_runs(root: Path, config_id: str, bench: str, seed: int = 0) -> list[Path]:
    out = []
    for meta_path in sorted((root / "runs").glob("*/run.json")):
        if meta_path.parent.name.startswith("_"):
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("config_id"), meta.get("bench"), meta.get("seed"), meta.get("status")) == (config_id, bench, seed, "closed"):
            out.append(meta_path.parent)
    return out


def run_events(run_dir: Path, bench: str) -> Iterable[dict[str, Any]]:
    for e in read_trace(run_dir / "trace.jsonl.zst"):
        if e.get("schema") in TRACE_SCHEMAS and e.get("bench") == bench:
            yield e


def load_trajectories(root: Path, size: str, renderer: ChatRenderer,
                      tool_order: Mapping[str, Any] | None = None) -> tuple[list[Call], list[dict[str, str]]]:
    """(calls of the shared set of ``size``, dropped items) from the closed seed-0 reference runs under ``root``."""
    calls: list[Call] = []
    dropped: list[dict[str, str]] = []
    for bench in BENCHES[size]:
        items = frozen_items(bench)
        for runtime in RUNTIMES:
            config = REFERENCES[size][runtime]
            wanted = {item_key(bench, it)[1]: item_key(bench, it)[0] for it in items if it["trajectory"] == runtime}
            found: set[str] = set()
            runs = closed_runs(root, config, bench)
            if len(runs) > 1:
                raise ValueError(f"{config} {bench}: {len(runs)} closed seed-0 runs, expected one")
            for e in (run_events(runs[0], bench) if runs else ()):
                if e["item_id"] in wanted:
                    calls.append(make_call(renderer, e, wanted[e["item_id"]], tool_order))
                    found.add(e["item_id"])
            dropped += [{"bench": bench, "item_id": i, "config": config} for i in sorted(set(wanted) - found)]
    return calls, dropped
