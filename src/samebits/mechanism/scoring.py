"""Replaying trajectories: for every target position, the top-M next-token distribution. One ``.npz`` per episode
(written atomically, so a replay resumes), then the comparison of two replays of the same sequences."""
from __future__ import annotations

import json
import os
import re
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from . import aggregate, metrics
from .design import TOP_K, TOP_M
from .trajectories import Call

SCHEMA = "mechanism-scores/1"
TopLists = list[list[tuple[int, float]]]


class Scorer(Protocol):
    def info(self) -> dict[str, Any]: ...

    def score(self, prompt_ids: Sequence[int], targets: Sequence[int], top_m: int) -> TopLists:
        """For every i: the ``top_m`` (token id, logprob) of the next token given ``prompt_ids + targets[:i]``."""
        ...

    def score_at(self, prompt_ids: Sequence[int], targets: Sequence[int], indices: Sequence[int], top_m: int) -> TopLists:
        """The same lists, for the positions in ``indices`` only."""
        ...


class BackendScorer:
    """A samebits backend that has ``score_positions``. ``options`` go to it: llama.cpp takes
    ``cache=`` (the route the cache check decided); MLX takes none."""

    def __init__(self, backend: Any, **options: Any):
        self.backend, self.options = backend, options

    def info(self) -> dict[str, Any]:
        return {**self.backend.info(), **self.options}

    def score(self, prompt_ids: Sequence[int], targets: Sequence[int], top_m: int) -> TopLists:
        return self.backend.score_positions(list(prompt_ids), list(targets), top_m, **self.options)

    def score_at(self, prompt_ids: Sequence[int], targets: Sequence[int], indices: Sequence[int], top_m: int) -> TopLists:
        """Without the cache each wanted position is its own request that reads ``prompt_ids + targets[:i]``; any other
        route scores the call and keeps the wanted rows."""
        if not indices:
            return []
        if self.options.get("cache") is False:
            return [self.score(list(prompt_ids) + list(targets[:i]), [targets[i]], top_m)[0] for i in indices]
        every = self.score(prompt_ids, targets[: max(indices) + 1], top_m)
        return [every[i] for i in indices]


class MockScorer:
    """A toy "model": the distribution depends only on the prefix, and favours the trajectory's own next token.
    ``noise`` > 0 imitates a quant: the same logits plus prefix-seeded noise."""

    def __init__(self, vocab: int = 64, strength: float = 4.0, noise: float = 0.0, noise_seed: int = 1):
        self.vocab, self.strength, self.noise, self.noise_seed = vocab, strength, noise, noise_seed
        self.prefixes: list[tuple[int, ...]] = []

    def info(self) -> dict[str, Any]:
        return {"backend": "mock", "noise": self.noise}

    def score_at(self, prompt_ids: Sequence[int], targets: Sequence[int], indices: Sequence[int], top_m: int) -> TopLists:
        every = self.score(prompt_ids, targets, top_m)
        return [every[i] for i in indices]

    def score(self, prompt_ids: Sequence[int], targets: Sequence[int], top_m: int) -> TopLists:
        out: TopLists = []
        for i, target in enumerate(targets):
            prefix = tuple(prompt_ids) + tuple(targets[:i])
            self.prefixes.append(prefix)
            seed = zlib.crc32(json.dumps(prefix).encode())
            logits = np.random.default_rng(seed).standard_normal(self.vocab)
            logits[target % self.vocab] += self.strength
            if self.noise:
                logits += self.noise * np.random.default_rng([self.noise_seed, seed]).standard_normal(self.vocab)
            lp = logits - np.log(np.exp(logits).sum())
            top = np.argsort(-lp)[: min(top_m, self.vocab)]
            out.append([(int(t), float(lp[t])) for t in top])
        return out


def _file_of(out_dir: Path, episode_id: str) -> Path:
    return out_dir / (re.sub(r"[^A-Za-z0-9._-]+", "_", episode_id)[:150] + f"-{zlib.crc32(episode_id.encode()):08x}.npz")


def _pack(lists: TopLists, top_m: int) -> tuple[np.ndarray, np.ndarray]:
    ids = np.full((len(lists), top_m), -1, dtype=np.int32)
    lps = np.full((len(lists), top_m), -np.inf, dtype=np.float32)
    for row, entries in enumerate(lists):
        for col, (t, lp) in enumerate(entries[:top_m]):
            ids[row, col], lps[row, col] = t, max(lp, -1e30)       # llama.cpp writes -FLT_MAX for p = 0
    return ids, lps


def replay(scorer: Scorer, calls: Sequence[Call], out_dir: Path, *, config_id: str, top_m: int = TOP_M,
           positions: Mapping[str, Sequence[int]] | None = None, log: Any = None) -> dict[str, Any]:
    """Score every call into ``out_dir``; episodes already there are skipped. ``positions`` (call_id -> indices; the
    fallback scope) limits what is scored; None scores every position. Returns counts and seconds."""
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes: dict[str, list[Call]] = {}
    for c in calls:
        episodes.setdefault(c.episode_id, []).append(c)
    done = skipped = scored = 0
    started = time.perf_counter()
    for episode_id, group in sorted(episodes.items()):
        path = _file_of(out_dir, episode_id)
        if path.exists():
            skipped += 1
            continue
        group = sorted(group, key=lambda c: c.seq)
        arrays: dict[str, list[np.ndarray]] = {k: [] for k in ("ids", "lps", "target", "cls", "seq", "index")}
        meta_calls = []
        for c in group:
            wanted = list(range(len(c.targets))) if positions is None else sorted(positions.get(c.call_id, ()))
            lists = (scorer.score(c.prompt_ids, c.targets, top_m) if positions is None
                     else scorer.score_at(c.prompt_ids, c.targets, wanted, top_m))
            if len(lists) != len(wanted):
                raise ValueError(f"{c.call_id}: {len(lists)} distributions for {len(wanted)} positions")
            ids, lps = _pack(lists, top_m)
            n = len(wanted)
            arrays["ids"].append(ids)
            arrays["lps"].append(lps)
            arrays["target"].append(np.array([c.targets[i] for i in wanted], dtype=np.int32))
            arrays["cls"].append(np.array([c.classes[i] for i in wanted], dtype="U12"))
            arrays["seq"].append(np.full(n, c.seq, dtype=np.int32))
            arrays["index"].append(np.array(wanted, dtype=np.int32))
            meta_calls.append({"seq": c.seq, "prompt_sha256": c.prompt_sha256, "n_prompt": len(c.prompt_ids),
                               "n_targets": len(c.targets), "n_scored": n})
            scored += n
        meta = {"schema": SCHEMA, "episode_id": episode_id, "item_id": group[0].item_id, "bench": group[0].bench,
                "stratum": group[0].stratum,
                "source": group[0].source, "config_id": config_id, "top_m": top_m, "calls": meta_calls,
                "scorer": scorer.info()}
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta, sort_keys=True)),
                            **{k: np.concatenate(v) for k, v in arrays.items()})
        os.replace(tmp, path)
        done += 1
        if log:
            log(f"{config_id}: {episode_id} ({len(group)} calls)")
    return {"episodes": done, "skipped": skipped, "positions": scored, "seconds": time.perf_counter() - started}


def load(out_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(out_dir).glob("*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            out[meta["episode_id"]] = {"meta": meta, **{k: z[k] for k in z.files if k != "meta"}}
    return out


class SequenceMismatch(ValueError):
    """The two replays did not score the same sequences with the same labels."""


# the per-position part of a ``positions.parquet`` row (records.py adds the comparison columns)
POSITION_COLUMNS = ("bench", "category", "item_id", "episode_id", "source_config", "seq", "position", "token_id",
                    "token_class", "flip", "margin", "kl", "kl_renorm", "n_support", "n_floored", "ref_tie", "q_tie",
                    "ref_argmax", "q_argmax")


def _rows(replayed: dict[str, Any]) -> dict[tuple[int, int], int]:
    return {(int(s), int(i)): row for row, (s, i) in enumerate(zip(replayed["seq"], replayed["index"]))}


def compare_columns(ref_dir: Path, q_dir: Path, *, k: int = TOP_K,
                    only: Mapping[str, set[tuple[int, int]]] | None = None) -> tuple[dict[str, list[Any]], list[str]]:
    """Per position, ``q`` against ``ref``: (columns, ids of the episodes only one replay has). An episode present in
    both must hold identical prompts and, at every compared position, identical targets and classes. Without ``only``
    both replays must have scored the same positions. ``only`` (episode id -> {(seq, index)}, the fallback scope)
    names the positions to compare; each replay must hold all of them and may hold more."""
    ref, q = load(ref_dir), load(q_dir)
    columns: dict[str, list[Any]] = {name: [] for name in POSITION_COLUMNS}
    for eid in sorted(set(ref) & set(q)):
        a, b = ref[eid], q[eid]
        ka = [(c["seq"], c["prompt_sha256"], c["n_prompt"], c["n_targets"]) for c in a["meta"]["calls"]]
        kb = [(c["seq"], c["prompt_sha256"], c["n_prompt"], c["n_targets"]) for c in b["meta"]["calls"]]
        if ka != kb:
            raise SequenceMismatch(f"{eid}: the two replays scored different sequences")
        at_a, at_b = _rows(a), _rows(b)
        wanted = set(at_a) | set(at_b) if only is None else set(only.get(eid, ()))
        if not (wanted <= set(at_a) and wanted <= set(at_b)):
            raise SequenceMismatch(f"{eid}: the two replays did not score the same positions")
        meta = a["meta"]
        for key in sorted(wanted):
            i, j = at_a[key], at_b[key]
            if a["target"][i] != b["target"][j] or a["cls"][i] != b["cls"][j]:
                raise SequenceMismatch(f"{eid}: another token or class at seq {key[0]}, position {key[1]}")
            p = metrics.compare(a["ids"][i], a["lps"][i], b["ids"][j], b["lps"][j], k=k)
            row = (meta["bench"], meta["stratum"], meta["item_id"], eid, meta["source"], key[0], key[1],
                   int(a["target"][i]), str(a["cls"][i]), p.flip, p.margin, p.kl, p.kl_renorm,
                   min(k, int((a["ids"][i] >= 0).sum())), p.floored, p.ref_tie, p.q_tie, p.ref_argmax, p.q_argmax)
            for name, value in zip(POSITION_COLUMNS, row):
                columns[name].append(value)
    return columns, sorted(set(ref) ^ set(q))


def compare_replays(ref_dir: Path, q_dir: Path, *, k: int = TOP_K) -> dict[str, Any]:
    """The same comparison as flip and KL episodes, with totals (for checks outside ``positions.parquet``)."""
    columns, dropped = compare_columns(ref_dir, q_dir, k=k)
    arrays = {name: np.asarray(values) for name, values in columns.items()}
    n = len(arrays["episode_id"])
    return {"flip": aggregate.episodes(arrays, "flip"), "kl": aggregate.episodes(arrays, "kl"),
            "columns": arrays, "dropped": dropped,
            "fractions": aggregate.fractions(arrays),
            "ref_argmax_is_target": float(np.mean(arrays["ref_argmax"] == arrays["token_id"])) if n else None,
            "kl_renorm_mean": float(np.mean(arrays["kl_renorm"])) if n else None}
