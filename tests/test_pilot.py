"""The pilot's own machinery (docs/briefs/p2-pilot.md): a separate output root, the pilot item lists and spec.
Nothing here needs a model, the network or a GPU."""
from __future__ import annotations

import hashlib
import io
import json
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

import pytest
import yaml

from samebits import cli
from samebits.ledger import Layout, parse_ledger
from samebits.runner import RunSpec
from samebits.score import write_items
from samebits.verify import verify

from .test_runner import CONFIG_GGUF, make_repo, make_spec, run

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ output_root
def test_layout_output_root(tmp_path):
    main = Layout.at(tmp_path)
    assert main.out_root == main.root and main.runs == main.root / "runs" and main.ledger == main.root / "LEDGER.md"
    for same in (None, "", ".", tmp_path):
        assert Layout.at(tmp_path, same) == main                 # "." and the root itself both mean "no separate output root"
    pilot = Layout.at(tmp_path, "pilot")
    assert pilot.root == main.root and pilot.out_root == main.root / "pilot"
    assert pilot.runs == main.root / "pilot" / "runs" and pilot.data == main.root / "pilot" / "data"
    assert pilot.ledger == main.root / "pilot" / "LEDGER.md" and pilot.items_parquet == main.root / "pilot" / "data" / "items.parquet"
    assert pilot.canary_expected == main.root / "pilot" / "runs" / "canary_expected.json"
    assert pilot.artifacts == main.artifacts and pilot.configs == main.configs      # what the pilot shares with the main study
    assert pilot.run_dir("r1") == main.root / "pilot" / "runs" / "r1"
    assert Layout.at(tmp_path, tmp_path / "elsewhere").out_root == (tmp_path / "elsewhere").resolve()   # an absolute path works too
    assert Layout.at(tmp_path, "pilot").rel(pilot.items_parquet) == Path("pilot/data/items.parquet")


def test_the_run_spec_has_an_output_root_defaulting_to_the_repository(tmp_path):
    assert RunSpec().output_root == "."
    p = tmp_path / "s.yaml"
    p.write_text(yaml.safe_dump({"output_root": "pilot", "configs": [CONFIG_GGUF], "benches": ["fake"], "seeds": [0], "items": {"fake": "x.json"}}))
    assert RunSpec.from_yaml(p).output_root == "pilot"


def tree(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_a_pilot_run_leaves_everything_under_the_output_root(tmp_path):
    root = tmp_path / "r"
    make_repo(root)
    before = tree(root)
    layout = Layout.at(root, "pilot")
    res = run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], output_root="pilot"))
    assert len(res.ran) == 1
    added = tree(root) - before
    assert added and all(f.startswith("pilot/") for f in added), sorted(f for f in added if not f.startswith("pilot/"))
    assert "pilot/LEDGER.md" in added and any(f.startswith("pilot/runs/") and f.endswith("run.json") for f in added)
    assert not (root / "runs").exists() and not (root / "LEDGER.md").exists()           # the main study's folders are untouched
    assert {e.run_id for e in parse_ledger(layout.ledger)} == set(res.ran)
    assert parse_ledger(Layout.at(root).ledger) == []

    out, table = write_items(layout)
    assert out == root / "pilot" / "data" / "items.parquet" and table.num_rows == 6 and not (root / "data" / "items.parquet").exists()
    report = verify(layout)
    assert report.ok, report.render()
    assert layout.rel(layout.items_parquet).as_posix() in report.render() or report.ok


def test_score_and_verify_commands_take_the_output_root(tmp_path):
    root = tmp_path / "r"
    make_repo(root)
    layout = Layout.at(root, "pilot")
    run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0]))

    def main(*argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli.main(["--root", str(root), *argv])
        return code, buf.getvalue()

    assert main("verify", "--output-root", "pilot")[0] == 1                       # nothing scored yet: the table is missing
    code, text = main("score", "--output-root", "pilot")
    assert code == 0 and "pilot/data/items.parquet" in text and (root / "pilot" / "data" / "items.parquet").exists()
    assert not (root / "data" / "items.parquet").exists()
    code, text = main("verify", "--output-root", "pilot")
    assert code == 0, text
    main_code, main_text = main("verify")                                         # the main root has no runs and must not read pilot/
    assert main_code == 1 and "0 closed runs" in main_text and "0 runs" in main_text and "pilot" not in main_text
    assert "nothing to report" in main("ctx-report")[1] and "nothing to report" not in main("ctx-report", "--output-root", "pilot")[1]


def test_the_cli_run_takes_its_output_root_from_the_spec(tmp_path, monkeypatch):
    """`samebits run configs/pilot.yaml` needs no flag: the spec says `output_root: pilot`."""
    seen = []
    import samebits.runner as runner

    def fake_run_batch(_spec, layout, _launcher, **_kw):
        seen.append(layout.out_root)
        return runner.BatchResult()

    monkeypatch.setattr(runner, "run_batch", fake_run_batch)
    root = tmp_path / "r"
    root.mkdir()
    spec = {"configs": [CONFIG_GGUF], "benches": ["fake"], "seeds": [0], "items": {"fake": "x.json"}}
    (root / "s.yaml").write_text(yaml.safe_dump({**spec, "output_root": "pilot"}))
    (root / "t.yaml").write_text(yaml.safe_dump(spec))
    with redirect_stdout(io.StringIO()):
        cli.main(["--root", str(root), "run", str(root / "s.yaml"), "--dry-run"])
        cli.main(["--root", str(root), "run", str(root / "t.yaml"), "--dry-run"])
        cli.main(["--root", str(root), "run", str(root / "t.yaml"), "--dry-run", "--output-root", "pilot"])
    assert seen == [root.resolve() / "pilot", root.resolve(), root.resolve() / "pilot"]


def test_the_gemini_ledger_and_cache_stay_at_the_repository_root(tmp_path):
    """Spend caps are cumulative over every phase: the pilot (output root `pilot`) must read and write the SAME ledger."""
    from samebits.gemini import Budget

    budget = Budget.load(REPO / "configs" / "api_budget.yaml", root=tmp_path)
    assert budget.ledger == tmp_path / "runs" / "api_ledger.jsonl" and budget.cache_dir == tmp_path / "cache" / "gemini"
    assert Layout.at(tmp_path, "pilot").runs != budget.ledger.parent


def test_the_site_exporter_and_checker_read_the_output_root(tmp_path):
    import importlib.util

    mod_spec = importlib.util.spec_from_file_location("site_export", REPO / "site" / "scripts" / "export.py")
    assert mod_spec is not None and mod_spec.loader is not None
    export = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(export)
    root = tmp_path / "r"
    layout = make_repo(root)
    layout = Layout.at(root, "pilot")
    run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0]))
    write_items(layout)
    (root / "runs").mkdir()
    (root / "runs" / "api_ledger.jsonl").write_text("")          # the paid-API ledger lives at the repository root
    out = tmp_path / "out"
    meta = export.export_once(root, out, True, output_root=root / "pilot")
    assert meta["counts"]["runs"] == 1 and meta["has_items"] is True
    runs = json.loads((out / "runs.json").read_text())
    assert runs[0]["run"]["config_id"] == CONFIG_GGUF
    out2 = tmp_path / "out2"
    assert export.export_once(root, out2, True)["counts"]["runs"] == 0         # without the output root: the main study has none
    assert (REPO / "site" / "scripts" / "check_data.py").read_text().count("--output-root") >= 1


# ------------------------------------------------------------------ the pilot item lists (brief step 2)
ITEMS = REPO / "src" / "samebits" / "bench" / "items"
BENCH_CFG = yaml.safe_load((REPO / "configs" / "benchmarks.yaml").read_text())
STRATUM = {"bfcl": "category", "tau2": "domain", "statecarry": "bucket", "statecarry2": "bucket"}
PARENT = {"bfcl": "bfcl_subset.json", "tau2": "tau2_subset_60.json", "statecarry": "statecarry_150.json",     # version 1: the pilot ran it
          "statecarry2": "statecarry2_150.json"}                                                             # version 2: the study's


def items_of(name: str) -> list[dict]:
    doc = json.loads((ITEMS / name).read_text())
    return doc["items"] if isinstance(doc, dict) else doc


@pytest.mark.parametrize("bench", list(STRATUM))
def test_a_pilot_list_is_a_stratified_ten_percent_subset_of_its_main_list(bench):
    parent, pilot = items_of(PARENT[bench]), items_of(f"pilot_{bench}.json")
    key = STRATUM[bench]
    assert all(it in parent for it in pilot), "every pilot item is an item of the main list, unchanged"
    assert [parent.index(it) for it in pilot] == sorted(parent.index(it) for it in pilot)       # in the parent's order
    by_parent, by_pilot = Counter(str(i[key]) for i in parent), Counter(str(i[key]) for i in pilot)
    assert set(by_pilot) == set(by_parent), "every stratum has at least one item"
    assert all(by_pilot[s] == -(-n // 10) for s, n in by_parent.items()), (bench, by_pilot, by_parent)     # ceil(10%)
    doc = json.loads((ITEMS / f"pilot_{bench}.json").read_text())
    assert doc["seed"] == 2 and doc["n"] == len(pilot) and doc["stratified_by"] == key
    assert doc["parent"]["sha256"] == hashlib.sha256((ITEMS / PARENT[bench]).read_bytes()).hexdigest() and doc["parent"]["n"] == len(parent)


def test_the_pilot_sizes_match_the_brief():
    assert {b: len(items_of(f"pilot_{b}.json")) for b in STRATUM} == {"bfcl": 27, "tau2": 6, "statecarry": 15, "statecarry2": 15}
    cats = Counter(i["category"] for i in items_of("pilot_bfcl.json"))
    assert set(cats.values()) == {2, 3} and len(cats) == 11                # about 1-3 per BFCL category
    assert Counter(i["domain"] for i in items_of("pilot_tau2.json")) == {"retail": 2, "airline": 2, "telecom": 2}
    for name in ("pilot_statecarry.json", "pilot_statecarry2.json"):
        assert set(Counter(i["bucket"] for i in items_of(name)).values()) == {3}


def test_the_9b_skips_the_64k_pilot_items_as_in_the_main_study():
    from samebits.runner import load_items

    for name in ("pilot_statecarry.json", "pilot_statecarry2.json"):
        kept, meta = load_items(ITEMS / name, "qwen35-9b")
        assert meta["n"] == 12 and {i["bucket"] for i in kept} == {"4k", "8k", "16k", "32k"} and meta["filtered_for_model"] == "qwen35-9b"
        assert load_items(ITEMS / name, "qwen35-4b")[1]["n"] == 15


def test_the_lists_are_reproducible_from_their_parents_and_the_seed(tmp_path):
    from samebits.bench import pilot_items

    for bench, (_, _, stem) in pilot_items.PARENTS.items():
        _, blob = pilot_items.make_pilot(bench)
        assert blob == (ITEMS / f"pilot_{stem}.json").read_bytes(), f"pilot_{stem}.json is stale: regenerate it"
    _, blob = pilot_items.make_pilot("statecarry", parent=pilot_items.V1_STATECARRY)
    assert blob == (ITEMS / "pilot_statecarry.json").read_bytes(), "version 1's pilot list must stay what the pilot ran"
    for parent, stem in ((None, "statecarry2"), (pilot_items.V1_STATECARRY, "statecarry")):
        doc, blob = pilot_items.make_pilot("statecarry", parent=parent)
        assert pilot_items.make_smoke("statecarry", doc, blob, stem)[1] == (ITEMS / f"pilot_smoke_{stem}.json").read_bytes()
    other, _ = pilot_items.make_pilot("bfcl", seed=3)
    assert other["items"] != items_of("pilot_bfcl.json"), "the seed matters"
    assert [pilot_items.take(n) for n in (1, 10, 11, 15, 16, 20, 24, 25, 30)] == [1, 1, 2, 2, 2, 2, 3, 3, 3]


def test_the_smoke_lists_are_small_subsets_of_the_pilot_lists():
    bfcl = items_of("pilot_smoke_bfcl.json")
    assert [i["category"] for i in bfcl] == ["live_simple", "live_multiple", "irrelevance"] and all(i in items_of("pilot_bfcl.json") for i in bfcl)
    for stem in ("statecarry", "statecarry2"):
        sc = items_of(f"pilot_smoke_{stem}.json")
        assert len(sc) == 3 and {i["bucket"] for i in sc} == {"4k"} and all(i in items_of(f"pilot_{stem}.json") for i in sc)
        assert not any("models" in i for i in sc)                              # every config, the 9B included, runs them


def test_benchmarks_yaml_has_the_hash_of_every_pilot_list():
    assert set(BENCH_CFG["pilot"]) == {"bfcl", "tau2", "statecarry", "smoke_bfcl", "smoke_statecarry"}
    for name, rec in [*BENCH_CFG["pilot"].items(), *BENCH_CFG["statecarry_v1"]["lists"].items()]:
        blob = (REPO / rec["path"]).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == rec["sha256"], f"{name}: benchmarks.yaml is out of date"
        assert len(json.loads(blob)["items"]) == rec["n"]


# ------------------------------------------------------------------ configs/pilot.yaml (brief step 3)
from samebits.runner import InProcessLauncher, load_items, plan_runs, run_batch  # noqa: E402

PILOT = RunSpec.from_yaml(REPO / "configs" / "pilot.yaml")
STUDY = RunSpec.from_yaml(REPO / "configs" / "study.yaml")
LAYOUT = Layout.at(REPO)
DWQ = {"qwen35-2b/mlx/dwq-4bit-gs32", "qwen35-4b/mlx/dwq-4bit-gs32"}


def test_the_pilot_uses_the_same_sampling_adapters_and_server_as_the_study():
    # `estimates` may differ: only the dry run reads it, and the study's holds the cost the pilot and its re-check measured
    for field in ("sampling", "enable_thinking", "server", "canaries", "max_retries", "require_ac_power"):
        assert getattr(PILOT, field) == getattr(STUDY, field), field
    # one registered difference (Decision 19, made after the pilot): the pilot ran StateCarry version 1, the study runs version 2
    assert {b: a for b, a in PILOT.adapters.items() if b != "statecarry"} == {b: a for b, a in STUDY.adapters.items() if b != "statecarry"}
    assert set(PILOT.adapters) == set(STUDY.adapters)
    assert PILOT.adapters["statecarry"]["cmd"] == [".venv/bin/python", "-m", "samebits.bench.statecarry", "run"]
    assert STUDY.adapters["statecarry"]["cmd"] == [".venv/bin/python", "-m", "samebits.bench.statecarry2", "run"]
    assert PILOT.output_root == "pilot" and STUDY.output_root == "."


def test_p1_is_the_15_t1_configs_and_p2_is_every_other_config_of_the_study():
    p1, p2 = PILOT.all_tiers()
    assert [t.name for t in PILOT.all_tiers()] == ["P1", "P2"]
    study = {t.name: t for t in STUDY.all_tiers()}
    assert p1.configs == study["T1"].configs and p1.benches == study["T1"].benches and p1.benches_by_model == study["T1"].benches_by_model
    others = [c for n in ("T2", "T3", "T4") for c in study[n].configs]
    assert p2.configs == others and len(others) == 18 and DWQ <= set(p2.configs)
    assert set(p1.configs).isdisjoint(p2.configs)
    study_configs = {c for t in STUDY.all_tiers() for c in t.configs}
    assert set(p1.configs) | set(p2.configs) == study_configs, "every config of the study is exercised, except none"
    assert p1.seeds == p2.seeds == [0] and p2.benches == ["bfcl", "statecarry"]


def test_the_pilot_items_are_the_files_registered_in_benchmarks_yaml():
    v1_lists = BENCH_CFG["statecarry_v1"]["lists"]                       # the pilot ran StateCarry version 1
    for bench in ("bfcl", "tau2"):
        assert PILOT.items[bench] == BENCH_CFG["pilot"][bench]["path"]
    assert PILOT.items["statecarry"] == v1_lists["pilot"]["path"]
    p2 = PILOT.all_tiers()[1]
    assert p2.items == {"bfcl": BENCH_CFG["pilot"]["smoke_bfcl"]["path"], "statecarry": v1_lists["smoke"]["path"]}
    for it in (*PILOT.items.values(), *p2.items.values()):
        assert it.startswith("src/samebits/bench/items/pilot_")


def test_the_pilot_plan_has_the_expected_cells_and_runs_p1_first():
    plan = plan_runs(PILOT, LAYOUT)
    p1, p2 = [c for c in plan if c.tier == "P1"], [c for c in plan if c.tier == "P2"]
    assert (len(p1), len(p2)) == (40, 36) and plan[: len(p1)] == p1          # P1 first
    assert Counter(c.bench for c in p1) == {"bfcl": 15, "tau2": 10, "statecarry": 15}
    assert not [c for c in plan if c.bench == "tau2" and "9b" in c.config_id] and not [c for c in p2 if c.bench == "tau2"]
    assert {c.seed for c in plan} == {0} and all(c.sampling["run_seed"] == 0 for c in plan)
    n = {(c.tier, c.bench): load_items(REPO / c.items, c.config_id.split("/")[0])[1]["n"] for c in plan if "9b" not in c.config_id}
    assert n == {("P1", "bfcl"): 27, ("P1", "tau2"): 6, ("P1", "statecarry"): 15, ("P2", "bfcl"): 3, ("P2", "statecarry"): 3}
    sc9 = {load_items(REPO / c.items, "qwen35-9b")[1]["n"] for c in p1 if c.bench == "statecarry" and "9b" in c.config_id}
    assert sc9 == {12}
    # one server per config: a config's cells are consecutive (the llama-server is not restarted between its benchmarks)
    order = [c.config_id for c in plan]
    assert all(order.index(cid) + order.count(cid) - 1 == max(i for i, x in enumerate(order) if x == cid) for cid in set(order))


def test_the_pilot_dry_run_shows_60_tau2_episodes_and_at_most_44_cents(tmp_path):
    lines: list[str] = []
    launcher = InProcessLauncher(lambda *a: None)
    out = tmp_path / "pilot"                  # an empty output root: the plan, not how far the real pilot has got
    res = run_batch(PILOT, Layout.at(REPO, out), launcher, log=lines.append, dry_run=True)
    text = "\n".join(lines)
    assert launcher.servers == [] and res.ran == []
    assert "60 tau2 episodes" in text and "$0.44" in text, text
    assert {c.config_id for c in res.unbuilt} <= DWQ
    assert f"{76 - len(res.unbuilt)} runs to do" in text
    for tier in ("P1", "P2"):
        assert any(line.strip().startswith(tier) for line in lines)
    assert not list(out.glob("runs/*/run.json")), "a dry run starts nothing and writes no run"


def test_the_pilot_server_window_fits_the_longest_pilot_prompt():
    """StateCarry's 64k bucket needs 69,632 for the 2B and 4B; BFCL and tau2 use the spec's 65,536 (the 9B has no 64k item)."""
    from samebits.runner import ctx_needed

    def items_for(path, config_id):
        return load_items(REPO / path, config_id.split("/")[0])

    assert ctx_needed(PILOT, "qwen35-4b/gguf/BF16", items_for) == 69632 and ctx_needed(PILOT, "qwen35-2b/gguf/Q4_K_M", items_for) == 69632
    assert ctx_needed(PILOT, "qwen35-9b/gguf/Q8_0", items_for) == 65536
    assert ctx_needed(PILOT, "qwen35-4b/gguf/Q6_K", items_for) == 65536            # P2 smoke: BFCL window of the spec, 4k StateCarry


# ------------------------------------------------------------------ the replay audit (brief step 4)
from samebits import replay as replay_mod  # noqa: E402
from samebits.backends.mock import MockBackend  # noqa: E402
from samebits.chat import ChatRenderer  # noqa: E402
from samebits.ledger import canonical, find_trace, iter_checked  # noqa: E402
from samebits.proxy import ProxyConfig, create_app  # noqa: E402

from .conftest import FakeTokenizer  # noqa: E402
from .test_runner import CONFIG_MLX, app_factory, responder  # noqa: E402


def launcher_with(reply):
    """A launcher whose scripted model answers with ``reply(prompt)``: the same model, or a changed one."""
    def factory(config_id, sampling, trace_path):
        tok = FakeTokenizer()
        cfg = ProxyConfig(config_id=config_id, sampling=sampling["sampling"], temperature=sampling["temperature"], top_p=sampling["top_p"],
                          top_k=sampling["top_k"], min_p=sampling["min_p"], max_tokens=sampling["max_tokens"],
                          run_seed=sampling["run_seed"] + replay_seed_shift["n"], trace_path=str(trace_path))
        return create_app(MockBackend(tok, reply), ChatRenderer(tok, enable_thinking=sampling["enable_thinking"]), cfg)
    return InProcessLauncher(factory)


replay_seed_shift = {"n": 0}


@pytest.fixture(scope="module")
def pilot_repo(tmp_path_factory):
    """Two configs x one seed, run with the mock backend under the pilot output root."""
    from .test_runner import DRIFT

    DRIFT["on"] = False
    root = tmp_path_factory.mktemp("replay") / "r"
    make_repo(root)
    layout = Layout.at(root, "pilot")
    res = run(layout, make_spec(seeds=[0], output_root="pilot"))
    assert len(res.ran) == 2
    return layout


def total_calls(layout):
    return sum(len(v) for v in replay_mod.population(layout).values())


def test_the_replay_population_is_every_non_canary_call_of_every_closed_run(pilot_repo):
    pop = replay_mod.population(pilot_repo)
    assert len(pop) == 2 and all(seqs for seqs in pop.values())
    with_canary = replay_mod.population(pilot_repo, include_canary=True)
    # per run, at the start and at the end: the 5 greedy canaries and the sampled one
    assert sum(map(len, with_canary.values())) == sum(map(len, pop.values())) + 2 * 12
    only = replay_mod.population(pilot_repo, configs=[CONFIG_GGUF])
    assert len(only) == 1


def test_choosing_is_seeded_and_reproducible_and_cover_takes_every_runtime(pilot_repo):
    pool = replay_mod.eligible(replay_mod.classify(pilot_repo, replay_mod.population(pilot_repo)))
    a = replay_mod.choose(pool, 8, seed=3)
    assert a == replay_mod.choose(pool, 8, seed=3) and a != replay_mod.choose(pool, 8, seed=4)
    assert len(set(a)) == 8
    for seed in range(5):
        picked = replay_mod.choose(pool, 2, seed=seed, cover=True)
        assert {("gguf" if "_gguf_" in rid else "mlx") for rid, _ in picked} == {"gguf", "mlx"}, picked      # one call per runtime
    assert len(replay_mod.choose(pool, 10**6, seed=0)) == total_calls(pilot_repo)                            # asking for more takes all


def test_a_faithful_replay_is_identical_for_every_call(pilot_repo):
    rep = replay_mod.audit(pilot_repo, InProcessLauncher(app_factory), 12, seed=1, cover=True, log=lambda *_: None)
    assert rep["ok"] and rep["n_replayed"] == 12 and rep["n_identical"] == 12 and rep["n_different"] == rep["n_error"] == 0
    assert set(rep["by_runtime"]) == {"gguf", "mlx"} and set(rep["by_bench"]) == {"fake"}
    assert all(c["prompt_sha256_equal"] and c["sampling_equal"] and c["tokens_equal"] and c["stop_equal"] for c in rep["calls"])
    md = replay_mod.render_markdown(rep)
    assert "ALL IDENTICAL" in md and "12 of 12" in md and "Calls that did not replay identically" not in md


def test_the_replay_never_changes_the_evidence(pilot_repo):
    before = {p: p.read_bytes() for p in pilot_repo.runs.glob("*/*") if p.is_file()}
    ledger = pilot_repo.ledger.read_bytes()
    replay_mod.audit(pilot_repo, InProcessLauncher(app_factory), 5, seed=2, log=lambda *_: None)
    assert {p: p.read_bytes() for p in pilot_repo.runs.glob("*/*") if p.is_file() and not p.parent.name.startswith("_")} == \
        {p: b for p, b in before.items() if not p.parent.name.startswith("_")}
    assert pilot_repo.ledger.read_bytes() == ledger
    assert (pilot_repo.runs / "_replay").is_dir() and len(pilot_repo.run_dirs()) == 2          # the replay traces are scratch, not runs


def test_the_replay_resends_the_exact_request(pilot_repo):
    pop = replay_mod.population(pilot_repo)
    call = replay_mod.load_calls(pilot_repo, [(next(iter(pop)), pop[next(iter(pop))][0])])[0]
    body, headers = replay_mod.request_of(call)
    assert body["messages"] == call.event["request"]["messages"] and body["tools"] == call.event["request"]["tools"]
    assert body.get("tool_choice", "auto") == call.event["request"]["tool_choice"]
    assert headers["X-Samebits-Episode"] == f"replay:{call.run_id}:{call.seq}" and headers["X-Samebits-Bench"] == "fake"
    assert headers["X-Samebits-Item"] == call.event["item_id"] and headers["X-Samebits-Turn"] == str(call.event["turn"])


def test_a_model_that_answers_differently_is_caught_with_the_first_differing_token(pilot_repo):
    changed = launcher_with(lambda p: responder(p).replace("sunny", "rainy").replace("Hello", "Howdy"))
    rep = replay_mod.audit(pilot_repo, changed, 30, seed=0, log=lambda *_: None)
    assert not rep["ok"] and rep["n_different"] > 0 and rep["n_identical"] > 0 and rep["n_error"] == 0
    bad = [c for c in rep["calls"] if c["status"] == "different"]
    assert all(not c["tokens_equal"] and c["prompt_sha256_equal"] and "first_diff_index" in c for c in bad)
    md = replay_mod.render_markdown(rep)
    assert "NOT IDENTICAL" in md and "tokens differ" in md and "first difference at token" in md


def test_a_different_sampler_or_seed_is_caught_too(pilot_repo):
    replay_seed_shift["n"] = 1                       # the replay proxy runs with another run seed: another per-request seed
    try:
        rep = replay_mod.audit(pilot_repo, launcher_with(responder), 6, seed=0, log=lambda *_: None)
    finally:
        replay_seed_shift["n"] = 0
    assert not rep["ok"] and rep["n_different"] == 6
    assert all(not c["sampling_equal"] and c["tokens_equal"] for c in rep["calls"])      # the mock ignores the seed: only the sampler differs
    assert "sampler differs" in replay_mod.render_markdown(rep)


def test_a_server_that_cannot_start_is_an_error_not_a_pass(pilot_repo):
    class Broken(InProcessLauncher):
        def start(self, *a, **k):
            raise RuntimeError("out of memory")

    rep = replay_mod.audit(pilot_repo, Broken(app_factory), 4, seed=0, log=lambda *_: None)
    assert not rep["ok"] and rep["n_error"] == 4 and rep["n_identical"] == 0
    assert all("out of memory" in c["error"] for c in rep["calls"])


def test_a_damaged_trace_stops_the_audit(pilot_repo, tmp_path):
    import shutil

    root = tmp_path / "copy"
    shutil.copytree(pilot_repo.root, root)
    layout = Layout.at(root, "pilot")
    trace = find_trace(layout.run_dirs()[0])
    data = bytearray(trace.read_bytes())
    data[len(data) // 2] ^= 0xFF
    trace.write_bytes(bytes(data))
    before = sorted(layout.runs.glob("_replay/*"))
    with pytest.raises(replay_mod.ReplayError, match="damaged"):
        replay_mod.audit(layout, InProcessLauncher(app_factory), 5, log=lambda *_: None)
    assert sorted(layout.runs.glob("_replay/*")) == before, "nothing was replayed"


def test_nothing_to_audit_is_an_error(tmp_path):
    root = tmp_path / "r"
    make_repo(root)
    with pytest.raises(replay_mod.ReplayError, match="nothing to audit"):
        replay_mod.audit(Layout.at(root, "pilot"), InProcessLauncher(app_factory), 5, log=lambda *_: None)


def test_the_cli_writes_a_json_and_a_markdown_report_and_exits_by_the_verdict(pilot_repo, capsys, monkeypatch):
    import samebits.runner as runner

    monkeypatch.setattr(runner, "MockLauncher", lambda layout: InProcessLauncher(app_factory))
    code = cli.main(["--root", str(pilot_repo.root), "replay", "--output-root", "pilot", "--sample", "7", "--seed", "5", "--cover", "--mock"])
    out = capsys.readouterr().out
    assert code == 0 and "ALL IDENTICAL" in out and "7 of 7" in out
    reports = sorted((pilot_repo.out_root / "replay").glob("*"))
    assert [p.suffix for p in reports[-2:]] == [".json", ".md"]
    doc = json.loads(reports[-2].read_text())
    assert doc["schema"] == "replay/1" and doc["ok"] is True and doc["n_replayed"] == 7 and doc["seed"] == 5 and doc["cover"] is True
    assert cli.main(["--root", str(pilot_repo.root), "replay", "--sample", "3"]) == 2          # the main root has no runs: not auditable


# ------------------------------------------------------------------ rebuilding a trace/1 prompt (the tool-order defect)
class OrderedRenderer:
    """Like the Qwen template, it prints every tool in its key order, so a re-sorted tool renders another prompt."""

    def render(self, messages, tools=None):
        class Rendered:
            sha256 = hashlib.sha256(json.dumps([messages, tools], ensure_ascii=False).encode()).hexdigest()

        return Rendered()


WRITTEN = [{"type": "function", "function": {"parameters": {"type": "dict", "properties": {}}, "name": "f", "description": "d"}}]
TRACED = json.loads(canonical(WRITTEN))                          # what trace/1 keeps: the same tool with its keys sorted
TABLE = {canonical(WRITTEN[0]): WRITTEN[0]}
MESSAGES = [{"role": "user", "content": "hi"}]


def traced_event(tools_sent, **request):
    return {"request": {"messages": MESSAGES, "tool_choice": "auto", **request},
            "prompt_sha256": OrderedRenderer().render(MESSAGES, tools_sent).sha256}


def test_a_prompt_is_rebuilt_only_when_it_renders_exactly_as_traced():
    r = OrderedRenderer()
    e = traced_event(WRITTEN, tools=TRACED)
    assert replay_mod.rebuild_prompt(e, r)[0] == "unrebuildable", "sorted keys render another prompt"
    how, tools = replay_mod.rebuild_prompt(e, r, TABLE)
    assert how == "tools_restored" and json.dumps(tools) == json.dumps(WRITTEN)
    assert replay_mod.rebuild_prompt(traced_event(TRACED, tools=TRACED), r, TABLE)[0] == "as_traced"
    how, tools = replay_mod.rebuild_prompt(traced_event(WRITTEN, tools=TRACED, tools_json=json.dumps(WRITTEN)), r)
    assert how == "as_sent" and json.dumps(tools) == json.dumps(WRITTEN)
    wrong = {canonical(WRITTEN[0]): {**WRITTEN[0], "type": "other"}}
    assert replay_mod.rebuild_prompt(e, r, wrong)[0] == "unrebuildable", "a table that does not reproduce the hash is not used"


def test_the_replayed_request_carries_the_restored_key_order():
    e = {**traced_event(WRITTEN, tools=TRACED), "bench": "bfcl", "item_id": "i", "turn": 0, "seq": 3}
    tools = replay_mod.rebuild_prompt(e, OrderedRenderer(), TABLE)[1]
    call = replay_mod.Call("r", CONFIG_GGUF, "bfcl", 0, 3, {}, None, e, "bfcl-single-turn", "tools_restored", tools)
    body, _ = replay_mod.request_of(call)
    assert json.dumps(body["tools"]) == json.dumps(WRITTEN) != json.dumps(TRACED)


def test_only_rebuildable_calls_of_the_chosen_kinds_are_sampled_and_the_others_are_counted():
    T = replay_mod.Traits
    traits = {("a", 0): T("gguf", "statecarry", "as_traced"), ("a", 1): T("gguf", "bfcl-multi-turn", "unrebuildable"),
              ("b", 0): T("mlx", "bfcl-single-turn", "tools_restored"), ("b", 1): T("mlx", "tau2", "unrebuildable")}
    assert set(replay_mod.eligible(traits)) == {("a", 0), ("b", 0)}
    assert set(replay_mod.eligible(traits, ["statecarry", "bfcl-multi-turn"])) == {("a", 0)}
    table = replay_mod.rebuild_table(traits)
    assert table["gguf bfcl-multi-turn"] == {"calls": 1, "unrebuildable": 1} and table["mlx bfcl-single-turn"]["tools_restored"] == 1
    assert replay_mod.kind_of("bfcl", "multi_turn_base") == "bfcl-multi-turn" and replay_mod.kind_of("bfcl", "live_simple") == "bfcl-single-turn"
    assert replay_mod.kind_of("tau2", "retail") == "tau2"


def test_a_call_that_cannot_be_rebuilt_is_neither_sampled_nor_counted_as_a_mismatch(pilot_repo):
    with pytest.raises(replay_mod.ReplayError, match="nothing to audit"):      # a renderer that reproduces nothing leaves no pool
        replay_mod.audit(pilot_repo, InProcessLauncher(app_factory), 5, renderer_for=lambda *_: OrderedRenderer(), log=lambda *_: None)


# ------------------------------------------------------------------ the parity report names the pair it compared
def test_the_parity_report_heading_names_the_reference_pair_that_was_compared():
    from samebits import parity

    def res(a, b):
        return {"gates": {"G1_tokenizer_parity": {"pass": True, "detail": {}}}, "rows": [],
                "summary": {"a": a, "b": b, "n_fixtures": 0, **{k: None for k in (
                    "exact_match_rate", "tool_choice_agreement_rate", "decision_agreement_rate", "median_first_div", "shared_prefix_tokens",
                    "abs_dlogprob_mean", "abs_dlogprob_p95", "abs_dlogprob_max", "top_k_jaccard_mean", "margin_at_divergence_median",
                    "margin_at_divergence_max")}}}

    nine = parity.render_report(res("qwen35-9b/gguf/Q8_0", "qwen35-9b/mlx/8bit"))
    assert "## Agreement (greedy, Q8_0 vs 8bit)" in nine and "BF16" not in nine
    four = parity.render_report(res("qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16"))
    assert "## Agreement (greedy, BF16 vs bf16)" in four
    assert parity.pair_label("a/gguf/Q4_K_M", "a/mlx/4bit-gs32") == "Q4_K_M vs 4bit-gs32"
