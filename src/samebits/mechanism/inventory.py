"""What the reference trajectories contain and what replaying them costs. Reads closed traces only: token ids,
token counts and timings, never ``results.jsonl`` or any score.

    .venv/bin/python -B -m samebits.mechanism.inventory --root pilot
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from . import labels, spans
from .design import (BENCHES, CALIBRATED, CLASSES, DECISION, FALLBACK_DECISION_PER_EPISODE, FALLBACK_PROSE_PER_SIZE,
                     FALLBACK_REPLY_PER_EPISODE, MARGIN_EDGES, MATCHED, MIN_PROSE_PER_BIN, PROSE, REFERENCES, SIZE_LABEL)
from .trajectories import REPO, RUNTIMES, closed_runs, run_events, subset_document

HTTP_OVERHEAD_S = 0.008            # assumed per llama.cpp position on the cached route (request, vocabulary sort, JSON)
MLX_STEP_OVERHEAD_S = 0.005        # assumed per MLX position forced alone: top-256 of the vocabulary, evaluated each step
FULL_OVERHEAD_S = 0.02             # assumed per llama.cpp position on full prefill (the whole prompt is sent and parsed)
# Speeds assumed for a 9B config the pilot has not run yet: the 4B scaled by the parameter count (prefill) and by the
# file size read per token (decode).
FALLBACK_9B = {"gguf": {"ref": (750.0, 30.0), "q": (730.0, 45.0)}, "mlx": {"ref": (1200.0, 30.0), "q": (1150.0, 45.0)}}


def _events(root: Path, config: str, bench: str) -> list[dict[str, Any]]:
    runs = closed_runs(root, config, bench)
    return list(run_events(runs[-1], bench)) if runs else []


def composition(root: Path, tokenizer: Any) -> list[dict[str, Any]]:
    """Token classes per episode on every closed seed-0 reference run (all items), and the span/parser check."""
    rows = []
    for size, by_runtime in REFERENCES.items():
        for bench in BENCHES[size]:
            for config in by_runtime.values():
                events = _events(root, config, bench)
                if not events:
                    continue
                counts: dict[str, int] = defaultdict(int)
                per_episode: dict[str, set[str]] = defaultdict(set)
                disagreements = unlabelled = 0
                for e in events:
                    try:
                        lab = labels.label(tokenizer, e["output_ids"], e.get("stop_token"))
                    except labels.LabelError:
                        unlabelled += 1
                        continue
                    disagreements += bool(spans.check_against_parser(lab.text)) or lab.text != e["text"]
                    for c in lab.classes:
                        counts[c] += 1
                        per_episode[e["episode_id"]].add(c)
                n = len(per_episode)
                rows.append({"config": config, "bench": bench, "episodes": n, "calls": len(events),
                             "per_episode": {c: round(counts[c] / n, 1) for c in CLASSES},
                             "episodes_with_decision": sum(bool(s & {"opener", "name", "value"}) for s in per_episode.values()),
                             "episodes_with_both": sum(bool(s & {"opener", "name", "value"}) and "prose" in s
                                                       for s in per_episode.values()),
                             "parser_disagreements": disagreements, "unlabelled": unlabelled})
    return rows


def _per_item(root: Path, size: str, bench: str) -> tuple[float, float, float] | None:
    """(prompt tokens, prompt tokens if each episode's history were reused, scored positions) per item, over both
    reference runs."""
    full = reuse = out = 0.0
    n = 0
    for config in REFERENCES[size].values():
        episodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in _events(root, config, bench):
            episodes[e["episode_id"]].append(e)
        for group in episodes.values():
            full += sum(e["prompt_tokens"] for e in group)
            reuse += max(e["prompt_tokens"] for e in group)
            out += sum(len(e["output_ids"]) + (e.get("stop_token") is not None) for e in group)
            n += 1
    return (full / n, reuse / n, out / n) if n else None


def _speeds(root: Path, config: str) -> tuple[float, float] | None:
    """(prefill tok/s, decode tok/s) of a config over its closed BFCL and tau2 runs."""
    tokens = prompt_ms = steps = decode_ms = 0.0
    for bench in ("bfcl", "tau2"):
        for e in _events(root, config, bench):
            tokens += e["prompt_tokens"]
            prompt_ms += e["prompt_ms"]
            steps += e["extra"].get("decode_steps", 0)
            decode_ms += e["decode_ms"]
    return (tokens / prompt_ms * 1000, steps / decode_ms * 1000) if prompt_ms and decode_ms else None


def speeds_of(root: Path, model: str, runtime: str, config: str) -> tuple[tuple[float, float], bool]:
    """((prefill tok/s, decode tok/s), estimated?) of ``config`` from the pilot, else from the nearest measured one."""
    measured = _speeds(root, config)
    if measured:
        return measured, False
    if model != "qwen35-9b":
        return _speeds(root, MATCHED[model][runtime]) or _speeds(root, REFERENCES[model][runtime]), True
    ref = _speeds(root, REFERENCES[model][runtime])
    if ref and config != REFERENCES[model][runtime]:          # the 9B's quant from its measured reference, as the 4B's
        four_q, four_ref = _speeds(root, MATCHED["qwen35-4b"][runtime]), _speeds(root, REFERENCES["qwen35-4b"][runtime])
        return (ref[0] * four_q[0] / four_ref[0], FALLBACK_9B[runtime]["q"][1]), True
    return FALLBACK_9B[runtime]["ref" if config == REFERENCES[model][runtime] else "q"], True


def _tier_configs(model: str, tier: str) -> list[tuple[str, str]]:
    if tier == "matched":
        return [(r, c) for r in RUNTIMES for c in (REFERENCES[model][r], MATCHED[model][r])]
    return [(r, CALIBRATED[model][r]) for r in RUNTIMES] if model in CALIBRATED else []


def cost(root: Path, overhead: float = HTTP_OVERHEAD_S) -> list[dict[str, Any]]:
    """Hours to replay the shared set once per config on the primary route, scored the way the benchmark generates:
    every prompt prefilled, then one step per position at the pilot's decode speed plus an assumed overhead
    (llama.cpp: a request; MLX: reading the top 256). Prompts are counted in full for every call. ``hours_no_overhead``
    leaves the overhead out; ``hours_batched`` is MLX's batched pass (the fallback route)."""
    n_items = {bench: subset_document(bench)[0]["n"] for bench in ("bfcl", "tau2")}
    rows = []
    for tier in ("matched", "calibrated 2x2"):
        for model in REFERENCES:
            configs = _tier_configs(model, "matched" if tier == "matched" else "calibrated")
            if not configs:
                continue
            full = reuse = out = 0.0
            borrowed = False
            for bench in BENCHES[model]:
                per = _per_item(root, model, bench)
                if per is None:                       # a size the pilot has not run: take the 4B's trajectories
                    per, borrowed = _per_item(root, "qwen35-4b", bench), True
                if per is None:
                    raise ValueError(f"no closed reference run for {bench} under {root}")
                full += per[0] * n_items[bench]
                reuse += per[1] * n_items[bench]
                out += per[2] * n_items[bench]
            for runtime, config in configs:
                (prefill, decode), estimated = speeds_of(root, model, runtime, config)
                extra = overhead if runtime == "gguf" else MLX_STEP_OVERHEAD_S
                row = {"tier": tier, "size": model, "config": config, "runtime": runtime,
                       "hours": (full / prefill + out * (1 / decode + extra)) / 3600,
                       "hours_no_overhead": (full / prefill + out / decode) / 3600,
                       "hours_if_history_reused": (reuse / prefill + out * (1 / decode + extra)) / 3600
                       if runtime == "gguf" else None,                # MLX starts a new cache for every call
                       "hours_batched": (full + out) / prefill / 3600 if runtime == "mlx" else None}
                rows.append({**{k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()},
                             "positions": int(out), "prompt_tokens": int(full), "prefill_tps": round(prefill),
                             "decode_tps": round(decode, 1), "estimated": estimated or borrowed})
    return rows


# ---------------------------------------------------------------------------- the full-prefill fallback scope
def reference_episodes(root: Path, model: str, bench: str, tokenizer: Any) -> list[list[tuple[int, list[str]]]]:
    """Per pilot reference episode: (prompt tokens, token classes) of every call."""
    out = []
    for config in REFERENCES[model].values():
        episodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in _events(root, config, bench):
            episodes[e["episode_id"]].append(e)
        out += [[(e["prompt_tokens"], list(labels.label(tokenizer, e["output_ids"], e.get("stop_token")).classes))
                 for e in sorted(group, key=lambda e: e["seq"])] for group in episodes.values()]
    return out


def scope_work(root: Path, tokenizer: Any) -> dict[str, dict[str, Any]]:
    """Per size, for the mechanism set (pilot reference episodes scaled to its item counts): expected positions and
    prefix tokens of every position and of the fallback scope (scope.select's rule, in expectation)."""
    n_items = {bench: subset_document(bench)[0]["n"] for bench in ("bfcl", "tau2")}
    out: dict[str, dict[str, Any]] = {}
    for model in REFERENCES:
        every = np.zeros(2)                                       # positions, prefix tokens
        kinds = {k: np.zeros(2) for k in ("decision", "reply", "prose")}
        pool = {"decision": 0.0, "prose": 0.0}
        borrowed = False
        with_decision = 0.0
        for bench in BENCHES[model]:
            episodes = reference_episodes(root, model, bench, tokenizer)
            if not episodes:
                episodes, borrowed = reference_episodes(root, "qwen35-4b", bench, tokenizer), True
            w = n_items[bench] / len(episodes)
            for calls in episodes:
                found: dict[str, list[int]] = {k: [] for k in kinds}
                for prompt, classes in calls:
                    every += w * np.array([len(classes), len(classes) * prompt + len(classes) * (len(classes) - 1) / 2])
                    for i, cls in enumerate(classes):
                        kind = "decision" if cls in DECISION else "reply" if cls == "reply_start" else cls
                        if kind in found:
                            found[kind].append(prompt + i)
                with_decision += w * bool(found["decision"])
                pool["decision"] += w * len(found["decision"])
                pool["prose"] += w * len(found["prose"])
                for kind, cap in (("decision", FALLBACK_DECISION_PER_EPISODE), ("reply", FALLBACK_REPLY_PER_EPISODE),
                                  ("prose", None)):
                    if found[kind]:
                        share = 1.0 if cap is None else min(1.0, cap / len(found[kind]))
                        kinds[kind] += w * share * np.array([len(found[kind]), sum(found[kind])])
        kinds["prose"] *= min(1.0, FALLBACK_PROSE_PER_SIZE / pool["prose"]) if pool["prose"] else 0.0
        scoped = sum(kinds.values())
        out[model] = {"every_positions": every[0], "every_tokens": every[1], "positions": scoped[0], "tokens": scoped[1],
                      "by_kind": {k: v[0] for k, v in kinds.items()}, "all_decision": pool["decision"],
                      "all_prose": pool["prose"], "episodes_with_decision": with_decision, "borrowed": borrowed}
    return out


def fallback_cost(root: Path, work: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """GPU-hours per config if the llama.cpp check fails: llama.cpp reads the whole prefix at each chosen position; MLX
    scores every position in batched passes."""
    cached = {r["config"]: r for r in cost(root)}
    rows = []
    for tier in ("matched", "calibrated"):
        for model in REFERENCES:
            for runtime, config in _tier_configs(model, tier):
                w, row = work[model], {"tier": tier, "size": SIZE_LABEL[model], "config": config}
                if runtime == "gguf":
                    (prefill, _), estimated = speeds_of(root, model, runtime, config)
                    row.update(hours=(w["tokens"] / prefill + w["positions"] * FULL_OVERHEAD_S) / 3600,
                               hours_every_position=(w["every_tokens"] / prefill
                                                     + w["every_positions"] * FULL_OVERHEAD_S) / 3600,
                               prefill_tps=prefill, estimated=estimated or w["borrowed"])
                else:
                    r = cached[config]
                    row.update(hours=r["hours_batched"], hours_every_position=r["hours_batched"],
                               prefill_tps=r["prefill_tps"], estimated=r["estimated"])
                rows.append(row)
    return rows


def bin_check(work: dict[str, dict[str, Any]], tokenizer: Any) -> list[dict[str, Any]]:
    """Prose positions per margin bin under the fallback scope. The pilot traces carry no logprobs, so the share of
    prose positions in each reference-margin bin comes from the Week-1 parity generations of the size's two references
    (top-5 logprobs); the number of prose positions comes from the pilot trajectories."""
    rows = []
    for model in REFERENCES:
        margins: list[float] = []
        for path in sorted((REPO / "results" / "parity").glob(f"{model}-*.jsonl")):
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                if r["type"] == "gen" and r["repeat"] == 0:
                    classes = labels.label(tokenizer, r["gen_ids"], r["stop_token"]).classes
                    margins += [lp["top"][0][1] - lp["top"][1][1] for c, lp in zip(classes, r["logprobs"]) if c == PROSE]
        share = np.bincount(np.searchsorted(MARGIN_EDGES, margins, side="right"), minlength=len(MARGIN_EDGES) + 1) / len(margins)
        n = int(min(FALLBACK_PROSE_PER_SIZE, work[model]["all_prose"]))
        below = [sum(math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * math.log(p)
                              + (n - k) * math.log1p(-p)) for k in range(MIN_PROSE_PER_BIN)) if 0 < p < 1 else float(p == 0)
                 for p in share]
        rows.append({"size": SIZE_LABEL[model], "prose_sampled": n, "parity_prose_positions": len(margins),
                     "bin_share": [round(float(s), 3) for s in share],
                     "expected_per_bin": [round(float(n * s)) for s in share],
                     "p_bin_under_30": [round(float(x), 4) for x in below]})
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="pilot", help="output root that holds runs/")
    ap.add_argument("--tokenizer", default="~/llm-models/samebits/hf/Qwen3.5-4B")
    ap.add_argument("--write-items", action="store_true", help="write items/mechanism_{bfcl,tau2}.json")
    args = ap.parse_args(argv)
    from samebits.chat import ChatRenderer

    if args.write_items:
        for bench in ("bfcl", "tau2"):
            _, blob = subset_document(bench)
            path = Path(__file__).parent / "items" / f"mechanism_{bench}.json"
            path.write_bytes(blob)
            import hashlib
            print(f"{path.name}: sha256 {hashlib.sha256(blob).hexdigest()}")
    root = (REPO / args.root).resolve()
    tokenizer = ChatRenderer.from_pretrained(os.path.expanduser(args.tokenizer)).tokenizer
    for row in composition(root, tokenizer):
        print(json.dumps(row))
    rows = cost(root)
    for row in rows:
        print(json.dumps(row))
    for tier in ("matched", "calibrated 2x2"):
        picked = [r for r in rows if r["tier"] == tier]
        by = {rt: sum(r["hours"] for r in picked if r["runtime"] == rt) for rt in RUNTIMES}
        print(f"PRIMARY {tier}: {sum(by.values()):.2f} h (llama.cpp {by['gguf']:.2f}, MLX one token at a time "
              f"{by['mlx']:.2f}); without the assumed per-position overheads {sum(r['hours_no_overhead'] for r in picked):.2f} h; "
              f"estimated speeds: {sorted(r['config'] for r in picked if r['estimated'])}")
    work = scope_work(root, tokenizer)
    for model, w in work.items():
        print(json.dumps({"size": SIZE_LABEL[model], **{k: (round(v) if isinstance(v, float) else v) for k, v in w.items()
                                                         if k != "by_kind"},
                          "by_kind": {k: round(v) for k, v in w["by_kind"].items()}}))
    fallback = fallback_cost(root, work)
    for row in fallback:
        print(json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}))
    for tier in ("matched", "calibrated"):
        picked = [r for r in fallback if r["tier"] == tier]
        print(f"FALLBACK {tier}: {sum(r['hours'] for r in picked):.2f} h "
              f"(every position: {sum(r['hours_every_position'] for r in picked):.1f} h)")
    for row in bin_check(work, tokenizer):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
