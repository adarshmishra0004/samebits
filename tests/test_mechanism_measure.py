"""The cache check, the replay runner and ``positions.parquet``, on fake runs and a fake backend. No model, no GPU."""
import json
import zlib
from pathlib import Path

import numpy as np
import pytest

from samebits.backends.base import GenResult
from samebits.canary import CanaryMismatch, load_canaries
from samebits.chat import ChatRenderer
from samebits.mechanism import aggregate as ag
from samebits.mechanism import cachecheck, measure, records, scope, scoring
from samebits.mechanism import trajectories as tr
from samebits.mechanism.design import TOP_M

from .test_mechanism_replay import CharTokenizer, assigned, write_run

REPO = Path(__file__).resolve().parents[1]


def call(episode, seq, n_targets, n_prompt=50):
    targets = tuple(range(1, n_targets + 1))
    return tr.Call(episode, episode, seq, "bfcl", "x", "qwen35-4b/gguf/BF16", tuple(range(n_prompt)), "sha",
                   targets, ("prose",) * n_targets, "")


class FakeBackend:
    """A MockScorer behind the backend interface. It "generates" a pseudo-random token per prefix, so forced scoring of
    those tokens gives the generation's distributions. ``drift`` shifts, and ``swap`` exchanges the last id of, what
    the primary route returns (llama.cpp: the cache; MLX: chunk 1)."""

    def __init__(self, config, *, drift=0.0, swap=False, seen=None):
        self.config, self.drift, self.swap, self.seen = config, drift, swap, seen if seen is not None else []
        self.scored: list[tuple[object, int]] = []                  # (cache flag or chunk, targets) of every call
        self.scorer = scoring.MockScorer(vocab=96, noise=1.5 if ("Q4" in config or "gs32" in config) else 0.0)
        if "/gguf/" not in config:
            self.score_positions = self._mlx_positions

    def _scores(self, prompt, targets, top_m, mode, primary):
        self.seen.append((self.config, mode))
        self.scored.append((mode, len(targets)))
        out = self.scorer.score(prompt, targets, top_m)
        if primary and self.drift:
            out = [[(t, lp - (self.drift if rank == 1 else 0.0)) for rank, (t, lp) in enumerate(row)] for row in out]
        if primary and self.swap:
            out = [[*row[:-1], (1000, row[-1][1] + 0.0004)] for row in out]
        return out

    def score_positions(self, prompt, targets, top_m, *, cache=True):
        return self._scores(prompt, targets, top_m, cache, cache)

    def _mlx_positions(self, prompt, targets, top_m, *, chunk=256):
        return self._scores(prompt, targets, top_m, chunk, chunk == 1)

    def generate_positions(self, prompt, max_tokens, top_m, stop_ids=frozenset()):
        tokens, tops, prefix = [], [], list(prompt)
        for _ in range(min(max_tokens, 40)):
            token = zlib.crc32(json.dumps(prefix).encode()) % 96
            tops.append(self.scorer.score(prefix, [token], top_m)[0])
            tokens.append(token)
            prefix.append(token)
        tops[2] = None                                           # as for half of a UTF-8 character
        return tokens, tops

    def info(self):
        return {"backend": "fake", "config": self.config}

    def generate(self, prompt_ids, params, stop_ids):
        assert params.greedy
        return GenResult([len(prompt_ids) % 7, 1], "stop", min(stop_ids), len(prompt_ids), 1.0, 1.0)


# ---------------------------------------------------------------------------- the cache check
def test_the_sample_covers_long_chains_and_reuse_across_calls():
    calls = [call("long", 0, 400), call("busy", 0, 5), call("busy", 1, 6), call("busy", 2, 7), call("busy", 3, 3),
             call("a", 0, 90), call("b", 0, 80), call("c", 0, 2)]
    got = [c.call_id for c in cachecheck.sample(calls)]
    assert got == ["a#0", "b#0", "busy#0", "busy#1", "busy#2", "long#0"]
    assert got == [c.call_id for c in cachecheck.sample(list(reversed(calls)))]
    assert cachecheck.predecessor(calls, calls[3]).call_id == "busy#1" and cachecheck.predecessor(calls, calls[1]) is None
    assert cachecheck.probes([True] * 128) == [0, 42, 85, 127] and cachecheck.probes([True, True, False, True]) == [0, 1, 3]
    assert cachecheck.probes([False, *[True] * 9]) == [1, 4, 6, 9] and cachecheck.probes([False] * 3) == []


def test_what_counts_as_equal():
    base = [(1, -0.1), (2, -3.0), (3, -9.0)]
    same = cachecheck.compare_lists(base, [(2, -3.0005), (1, -0.1), (3, -9.0)])
    assert same["passed"] and same["strict_passed"]
    off = cachecheck.compare_lists(base, [(1, -0.1), (2, -3.002), (3, -9.0)])         # a shared id off by 2e-3
    assert not off["passed"] and not off["strict_passed"] and off["max_abs_delta"] == pytest.approx(0.002)
    swap = cachecheck.compare_lists(base, [(1, -0.1), (2, -3.0), (4, -9.0004)])      # near-equal ids at the last rank
    assert swap["passed"] and not swap["strict_passed"] and swap["ids_in_one_list_only"] == 2   # registered rule passes
    above = cachecheck.compare_lists([(1, -0.1), (3, -9.0), (4, -9.0005)], [(1, -0.1), (5, -8.998), (4, -9.0005)])
    assert not above["passed"]                                  # id 5 sits 2.5e-3 above its own list's last id
    wrong = cachecheck.compare_lists(base, [(1, -0.1), (5, -3.0), (3, -9.0)])        # a swap high up
    assert not wrong["passed"] and not wrong["strict_passed"]


def test_the_check_and_the_route_it_gives():
    calls = [call("a", 0, 20), call("a", 1, 9)]
    gguf, mlx = "qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16"
    backend = FakeBackend(gguf)
    good = cachecheck.check(backend, calls, "gguf", top_m=16)
    assert good["passed"] and good["strict_passed"] and good["positions"] == 8 and good["max_abs_delta"] == 0
    assert good["generated_tokens"] == 80 and good["generated_without_distribution"] == 2
    assert good["diagnostic"]["forced_against"] == "an uncached full prefill" and good["uncached_prefix_tokens"] > 0
    assert (True, 20) in backend.scored                      # call 1 is reached through call 0's targets, cached
    swapped = cachecheck.check(FakeBackend(gguf, swap=True), calls, "gguf", top_m=16)
    assert swapped["passed"] and not swapped["strict_passed"] and swapped["strict_passed_positions"] == 0
    bad = cachecheck.check(FakeBackend(gguf, drift=0.005), calls, "gguf", top_m=16)
    assert not bad["passed"] and bad["failures"] and bad["max_abs_delta"] == pytest.approx(0.005)
    steps = FakeBackend(mlx)
    one = cachecheck.check(steps, calls, "mlx", top_m=16)
    assert one["passed"] and one["diagnostic"]["forced_against"] == "one batched pass" and one["uncached_seconds"] == 0
    assert {mode for mode, _ in steps.scored} == {1, 256}                     # forced alone; batched beside it
    off = cachecheck.check(FakeBackend(mlx, drift=0.005), calls, "mlx", top_m=16)
    assert not off["passed"] and off["diagnostic"]["max_abs_delta"] == pytest.approx(0.005)
    assert cachecheck.route_of([good, swapped]) == cachecheck.CACHED
    assert cachecheck.route_of([good, bad]) == cachecheck.FULL_PREFILL == cachecheck.route_of([])
    assert cachecheck.mlx_route(cachecheck.CACHED) == "mlx-steps"
    assert cachecheck.mlx_route(cachecheck.FULL_PREFILL) == "mlx-batched"
    report = {"uncached_prefix_tokens": 1000, "uncached_seconds": 1.0}
    three = [call("a", 0, 3, n_prompt=10)]
    assert cachecheck.full_prefill_hours(three, [report]) == pytest.approx(33 * 0.001 / 3600)
    assert cachecheck.full_prefill_hours(three, [report], {"a#0": [2]}) == pytest.approx(12 * 0.001 / 3600)


# ---------------------------------------------------------------------------- the fallback scope
def labelled(episode, seq, **counts):
    classes = tuple(c for c, n in counts.items() for _ in range(n))
    return tr.Call(episode, episode, seq, "bfcl", "x", "qwen35-4b/gguf/BF16", (1,) * 10, "sha",
                   tuple(range(len(classes))), classes, "")


def test_the_fallback_scope_follows_its_rule():
    calls = [labelled("a", 0, opener=1, name=9, value=40, scaffold=30, stop=1), labelled("a", 1, reply_start=1, prose=900),
             labelled("a", 2, reply_start=1, value=30), *[labelled("a", s, reply_start=1) for s in range(3, 9)],
             labelled("b", 0, opener=1, name=2, value=2, other=3), labelled("c", 0, reply_start=1, prose=2000)]
    got = scope.select(calls, "qwen35-4b")
    count = lambda ids, *cls: sum(c.classes[i] in cls for c in calls if c.episode_id in ids for i in got[c.call_id])
    decision = ("opener", "name", "value")
    assert count("a", *decision) == 24 and count("b", *decision) == 5                  # a cap per episode
    assert count("a", "reply_start") == 4 and count("c", "reply_start") == 1
    assert count("abc", "prose") == 1500 and count("abc", "scaffold", "stop", "other") == 0
    assert {c.seq for c in calls if c.episode_id == "a" and any(c.classes[i] in decision for i in got[c.call_id])} == {0, 2}
    assert 0 < count("a", "prose") < 900 and count("a", "prose") == pytest.approx(1500 * 900 / 2900, rel=0.15)  # uniform
    assert scope.select(list(reversed(calls)), "qwen35-4b") == got and scope.digest(got) == scope.digest(dict(got))
    assert scope.select(calls, "qwen35-2b") != got
    without_b = scope.select([c for c in calls if c.episode_id != "b"], "qwen35-4b")   # no draw moves another
    assert all(without_b[c.call_id] == got[c.call_id] for c in calls if c.call_id in ("a#0", "a#2"))


# ---------------------------------------------------------------------------- the runner and its records
@pytest.fixture()
def study(tmp_path):
    """A root with fake 4B reference runs."""
    write_run(tmp_path, "qwen35-4b/gguf/BF16", "bfcl", assigned("bfcl", "gguf")[:3])
    write_run(tmp_path, "qwen35-4b/mlx/bf16", "bfcl", assigned("bfcl", "mlx")[:3])
    renderer = ChatRenderer(CharTokenizer())

    def run(drifting=(), replayed=None, log=None, **kw):
        def stage(kind, config, route):
            flags = replayed if kind == measure.REPLAY else None             # the cache flags of replay calls only
            backend = FakeBackend(config, drift=0.005 if config in drifting else 0.0, seen=flags)
            if log is not None:
                log.append((kind, config, route))
            calls = measure.trajectories(tmp_path, config.split("/")[0], renderer)
            if kind == measure.CHECK:
                return measure.run_check(tmp_path, config, backend, renderer, calls)
            return measure.run_replay(tmp_path, config, backend, renderer, calls, route, log=lambda *_: None)
        return measure.measure(tmp_path, measure.plan(["4B"]), stage, lambda _: renderer, log=lambda *_: None, **kw)
    return tmp_path, run


def test_the_plan_puts_the_matched_pair_first():
    jobs = [c for _, c in measure.plan(tiers=("calibrated", "matched"))]
    assert len(jobs) == 16 and jobs[:2] == ["qwen35-2b/gguf/BF16", "qwen35-2b/gguf/Q4_K_M"]
    assert jobs[12:] == ["qwen35-2b/gguf/Q4_K_M-imat", "qwen35-2b/mlx/dwq-4bit-gs32",
                         "qwen35-4b/gguf/Q4_K_M-imat", "qwen35-4b/mlx/dwq-4bit-gs32"]
    assert len(measure.plan()) == 12


def test_check_first_then_replay_then_records(study):
    root, run = study
    log, replayed = [], []
    path = run(log=log, replayed=replayed)
    assert {mode for config, mode in replayed if "/gguf/" in config} == {True}      # llama.cpp through the cache
    assert {mode for config, mode in replayed if "/mlx/" in config} == {1}          # MLX one token at a time
    assert [k for k, _, _ in log] == ["check"] * 4 + ["replay"] * 4
    assert {r for k, c, r in log if k == "replay"} == {"cached"}
    columns, meta = records.read(root)
    assert (meta["llamacpp_route"], meta["mlx_route"]) == ("cached", "mlx-steps") and meta["schema"] == records.SCHEMA_NAME
    got = {(c["comparison"], c["runtime"]) for c in meta["comparisons"]}
    assert got == {("matched", "gguf"), ("matched", "mlx"), ("placebo", "gguf"), ("placebo", "mlx")}
    assert {m["comparison"] for m in meta["missing"]} == {"matched", "calibrated", "placebo"}   # what was not planned
    assert all(len(c["dropped"]) == 58 + 15 - 6 and c["n_episodes"] == 6 for c in meta["comparisons"])
    matched = ag.select(columns, comparison="matched", size="4B", runtime="gguf")
    placebo = ag.select(columns, comparison="placebo", size="4B", runtime="gguf")
    assert len(matched["flip"]) == len(placebo["flip"]) > 0 and np.array_equal(matched["token_id"], placebo["token_id"])
    assert set(matched["ref_config"]) == {"qwen35-4b/gguf/BF16"} and set(placebo["q_config"]) == {"qwen35-4b/mlx/bf16"}
    assert matched["flip"].dtype == bool and matched["flip"].sum() > 0 and placebo["flip"].sum() == 0
    assert set(matched["source_config"]) == {"qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16"}
    floor = ag.floor_of(ag.excess(ag.episodes(placebo), np.random.default_rng(0), n_boot=100, n_perm=9))
    claim = ag.excess(ag.episodes(matched), np.random.default_rng(0), n_boot=100, n_perm=9)
    assert floor == 0 and claim["n_episodes"] == 6

    first = path.read_bytes()
    assert records.write(root).read_bytes() == first                        # a pure function of the raw replays
    log.clear()
    run(log=log)
    assert log == [] and path.read_bytes() == first                         # nothing left to do, nothing re-checked


def test_a_failed_check_selects_the_fallback_scope_for_both_runtimes(study, monkeypatch):
    root, run = study
    monkeypatch.setattr(scope, "FALLBACK_PROSE_PER_SIZE", 100)             # small enough that prose is sampled here
    log, replayed = [], []
    drifting = ("qwen35-4b/gguf/Q4_K_M",)
    with pytest.raises(measure.FullPrefillNeeded) as stop:
        run(drifting, log=log, replayed=replayed)
    assert "fallback scope" in str(stop.value) and "--accept-full-prefill" in str(stop.value)
    assert [k for k, _, _ in log] == ["check"] * 4 and not replayed         # nothing replayed without consent
    log.clear()
    path = run((), log=log, replayed=replayed, accept_full_prefill=True)    # a later pass does not undo it
    assert {r for k, c, r in log if k == "replay"} == {"full_prefill"}
    # the reference too, although its own check passed: one route per study; MLX in batched passes
    assert {mode for config, mode in replayed if config == "qwen35-4b/gguf/BF16"} == {False}
    assert {mode for config, mode in replayed if "/mlx/" in config} == {256}
    stored = records.read_json(records.scope_file(root, "qwen35-4b"))
    selected = sum(len(v) for v in stored["positions"].values())
    assert stored["counts"]["prose"] == 100 and stored["counts"]["value"] + stored["counts"].get("name", 0) > 0
    assert sum(config == "qwen35-4b/gguf/BF16" for config, _ in replayed) == selected   # one request per position
    columns, meta = records.read(root)
    assert (meta["llamacpp_route"], meta["mlx_route"]) == ("full_prefill", "mlx-batched")
    assert meta["scope"]["name"] == "fallback"
    assert meta["scope"]["sha256"] == {"4B": stored["sha256"]}
    want = {(call_id.rsplit("#", 1)[0], int(call_id.rsplit("#", 1)[1]), i) for call_id, v in stored["positions"].items() for i in v}
    for comparison in ("matched", "placebo"):
        for runtime in ("gguf", "mlx"):                                     # MLX scored everything; records keep the scope
            rows = ag.select(columns, comparison=comparison, runtime=runtime)
            assert set(zip(rows["episode_id"].tolist(), rows["seq"].tolist(), rows["position"].tolist())) == want
    assert set(columns["token_class"]) <= {"opener", "name", "value", "prose", "reply_start"}
    assert ag.select(columns, comparison="placebo")["flip"].sum() == 0
    mlx = scoring.load(records.config_dir(root, "qwen35-4b/mlx/bf16"))
    assert sum(len(e["target"]) for e in mlx.values()) > selected
    assert records.write(root).read_bytes() == path.read_bytes()
    manifest = records.read_json(records.config_dir(root, "qwen35-4b/gguf/BF16") / records.REPLAY_FILE)
    assert manifest["scope"] == stored["sha256"]


def test_an_mlx_failure_stops_before_anything_is_replayed(study):
    root, run = study
    log = []
    with pytest.raises(measure.MLXCheckFailed):
        run(("qwen35-4b/mlx/4bit-gs32",), log=log)
    assert [k for k, _, _ in log] == ["check"] * 4
    assert not list(records.raw_dir(root).glob("*/*.npz"))
    state = records.route_state(root)
    assert state["route"] == "cached" and not state["checks"][-1]["configs"]["qwen35-4b/mlx/4bit-gs32"]["passed"]
    with pytest.raises(measure.MLXCheckFailed):                # and there is no fallback that gets past it
        run(("qwen35-4b/mlx/4bit-gs32",), accept_full_prefill=True)


def test_primary_and_fallback_replays_are_never_mixed(study):
    root, run = study
    run()
    for config in ("qwen35-4b/gguf/BF16", "qwen35-4b/gguf/Q4_K_M"):       # only MLX's primary replays are left
        folder = records.config_dir(root, config)
        (folder / records.REPLAY_FILE).unlink()
        for npz in folder.glob("*.npz"):
            npz.unlink()
    with pytest.raises(measure.RouteConflict):
        run(("qwen35-4b/gguf/Q4_K_M",), accept_full_prefill=True)


def test_a_canary_that_differs_stops_the_replay(study):
    root, run = study
    canaries = load_canaries(REPO / "configs" / "canaries.yaml")
    entry = {"config_id": "qwen35-4b/gguf/BF16", "canaries_sha256": canaries.sha256, "greedy": True, "sampler": {},
             "hash": "x", "per_prompt": {p.id: "0" * 64 for p in canaries.prompts}}
    (root / "runs" / "canary_expected.json").write_text(json.dumps({"schema": "canary-expected/1", "entries": [entry]}))
    with pytest.raises(CanaryMismatch):
        run()
    manifest = records.read_json(records.config_dir(root, "qwen35-4b/gguf/BF16") / records.REPLAY_FILE)
    assert manifest["status"] == "canary_mismatch" and not list(records.config_dir(root, "qwen35-4b/gguf/BF16").glob("*.npz"))


def test_the_reference_runs_may_not_change_under_a_replay(study):
    root, run = study
    run()
    renderer = ChatRenderer(CharTokenizer())
    extra = records.raw_dir(root) / "trajectories-qwen35-4b.json"
    changed = json.loads(extra.read_text())
    changed["calls"] = changed["calls"][1:]
    extra.write_text(json.dumps(changed))
    with pytest.raises(measure.InputsChanged):
        measure.trajectories(root, "qwen35-4b", renderer)
    assert TOP_M == 256
