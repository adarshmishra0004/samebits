"""The descriptive records (H4 without 4k, the tau2 step limit, the StateCarry failure types, the Python overhead),
the saved copy of the spend ledger, and the two commands: ``samebits analyze`` and ``samebits verify``."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from samebits import cli
from samebits.bench.statecarry2.scenarios import SCENARIOS
from samebits.bench.statecarry2.scoring import FAILURE_TYPES, score_message
from samebits.bench.tau2_adapter import MAX_STEPS
from samebits.ledger import Layout, sha256_file
from samebits.verify import verify

from samebits.analysis import design
from samebits.analysis.claims import build, build_records, differences, write_claims
from samebits.analysis.context import Analysis
from samebits.analysis.hypotheses import h4
from samebits.analysis.load import LEDGER_COPY_RELPATH, REPO, Items, LoadError, read_manifests
from samebits.analysis.runfiles import (FAILURE_KINDS, LOOKED_UP_AGAIN, OTHER_FAILURE, STEP_LIMIT, failure_counts,
                                        failure_type_records, hit_step_limit, read_results, step_limit_records)
from samebits.analysis.synth import (Effects, generate, synth_results, to_table, true_descriptives, true_values,
                                     write_ledger, write_results)

from .test_runner import CONFIG_GGUF, ITEMS, FakeAdapter, make_repo, make_spec, run
from samebits.score import write_items


def _write(rows, root: Path, results=None) -> Path:
    path = root / "data" / "items.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(to_table(rows), path)
    write_results(root, synth_results(rows) if results is None else results)
    return root


@pytest.fixture(scope="module")
def study(planted, tmp_path_factory):
    """(root, results by run id, Analysis, {claim id: record}) of the synthetic study with its results files."""
    root = _write(planted[0], tmp_path_factory.mktemp("study"))
    items = Items.read(root / "data" / "items.parquet")
    results, _ = read_results(root, items)
    an = Analysis(items, n_boot=300, n_perm=10, manifests=read_manifests(items.configs())[0], results=results)
    claims = {r["id"]: r for r in [*step_limit_records(an), *failure_type_records(an), *h4(an)]}
    return root, results, an, claims


def _table_items(rows):
    return Items.from_table(to_table(rows))


def _all(rows, config, bench):
    return [r for r in rows if r["config_id"] == config and r["bench"] == bench and r["seed"] == 0]


# ------------------------------------------------------------------ H4 without the 4k bucket
def test_h4_without_4k_is_the_slope_over_the_other_buckets(planted, study):
    _, _, an, claims = study
    rows = planted[0]
    for size in design.SIZES:
        got, main = claims[f"H4/{size}/without_4k"], claims[f"H4/{size}"]
        cells = [{r["item_id"]: r for r in rows if r["config_id"] == c and r["bench"] == "statecarry" and r["seed"] == 0}
                 for c in design.pair_configs(size, design.MATCHED)]
        ids = sorted(i for i, r in cells[0].items() if r["category"] != "4k")
        x = np.log2([design.BUCKET_TOKENS[cells[0][i]["category"]] for i in ids])
        ref_m, q_m, ref_g, q_g = cells
        d = [(int(ref_m[i]["success"]) - int(q_m[i]["success"])) - (int(ref_g[i]["success"]) - int(q_g[i]["success"]))
             for i in ids]
        assert got["estimate"] == pytest.approx(np.polyfit(x, d, 1)[0], abs=1e-12)
        assert got["n_items"] == len(ids) == (90 if size == "9B" else 120) == main["n_items"] - 30
        assert got["verdict"] == "descriptive" and got["p"] is None and got["p_holm"] is None
        assert got["kind"] != main["kind"] and got["ci"][0] <= got["estimate"] <= got["ci"][1]


def test_h4_without_4k_recovers_the_planted_slope(planted, study):
    _, _, an, claims = study
    truth = true_values(an, planted[1])
    for size in design.SIZES:
        cid = f"H4/{size}/without_4k"
        assert truth[cid] == pytest.approx(0.04, abs=0.005)                      # Effects.context_slope
        lo, hi = claims[cid]["ci"]
        assert abs(claims[cid]["estimate"] - truth[cid]) <= 1.25 * (hi - lo), cid


def test_the_main_h4_record_does_not_move(planted_items):
    an = Analysis(planted_items, n_boot=200, n_perm=10)
    from samebits.analysis.stats import percentile_ci, bootstrap_means
    from samebits.analysis.hypotheses import format_effect, pair_format, slope_weights
    main = next(r for r in h4(an) if r["id"] == "H4/4B")
    _, paired, _ = pair_format(an, "4B", "statecarry", design.MATCHED, apply_exclusions=False)
    w = slope_weights(np.array([np.log2(design.BUCKET_TOKENS[c]) for _, c, _ in paired.keys]))
    boot = bootstrap_means(w * format_effect(paired.values), paired.strata, 200, an.rng("H4/4B"))
    assert main["ci"] == list(percentile_ci(boot))                               # its own stream, untouched


def test_an_h4_interval_that_ends_at_zero_does_not_exclude_it(planted):
    """One discordant item at 4k and five at 16k (whose weight is 0 up to rounding): more than 2.5% of the resamples
    have a slope of exactly 0, which floating point returns as +1e-17, and the interval would then "exclude" 0."""
    quant = "qwen35-4b/gguf/Q4_K_M"
    rows = [dict(r, success=True) for r in planted[0] if r["bench"] == "statecarry"]
    mine = [r for r in rows if r["config_id"] == quant and r["seed"] == 0]
    for bucket, count in (("4k", 1), ("16k", 5)):
        for r in sorted((r for r in mine if r["category"] == bucket), key=lambda r: r["item_id"])[:count]:
            r["success"] = False
    got = next(r for r in h4(Analysis(_table_items(rows), n_boot=10_000, n_perm=10)) if r["id"] == "H4/4B")
    assert got["estimate"] > 0 and got["ci"][0] == 0.0 and got["verdict"] == "not supported"


# ------------------------------------------------------------------ tau2 step limit
def test_the_step_limit_reason_is_the_benchmarks():
    from samebits.analysis import runfiles

    assert MAX_STEPS == 200 and runfiles.STEP_LIMIT == "max_steps"
    source = REPO / "third_party" / "tau2-bench" / "src" / "tau2" / "data_model" / "simulation.py"
    if source.is_file():
        assert f'MAX_STEPS = "{STEP_LIMIT}"' in source.read_text(encoding="utf-8")
    assert hit_step_limit({"meta": {"termination_reason": "max_steps"}}) is True
    assert hit_step_limit({"meta": {"termination_reason": "too_many_errors"}}) is False
    assert hit_step_limit({"meta": {}}) is None and hit_step_limit({}) is None


def test_step_limit_shares_are_the_counted_ones(planted, study):
    _, results, an, claims = study
    seen = [i for i in claims if i.startswith("tau2_step_limit/")]
    assert sorted(seen) == sorted(f"tau2_step_limit/{c}" for c in
                                  {r["config_id"] for r in planted[0] if r["bench"] == "tau2"})
    for cid in seen:
        config = cid.split("/", 1)[1]
        mine = _all(planted[0], config, "tau2")
        hits = [results[r["run_id"]][r["item_id"]]["meta"]["termination_reason"] == "max_steps" for r in mine]
        got = claims[cid]
        assert got["estimate"] == pytest.approx(np.mean(hits)) and got["n_items"] == len(mine) and got["n_dropped"] == 0
        assert got["verdict"] == "descriptive" and got["p"] is None and got["ci"][0] <= got["estimate"] <= got["ci"][1]


def test_failure_type_counts_are_the_counted_ones(planted, study):
    _, results, an, claims = study
    configs = {r["config_id"] for r in planted[0] if r["bench"] == "statecarry"}
    assert sum(i.startswith("statecarry_failures/") for i in claims) == 6 * len(configs)
    for config in configs:
        mine = _all(planted[0], config, "statecarry")
        officials = [results[r["run_id"]][r["item_id"]]["official"] for r in mine]
        for kind in FAILURE_TYPES:
            got = claims[f"statecarry_failures/{config}/{kind}"]
            assert got["estimate"] == sum(list(o["arg_failures"].values()).count(kind) for o in officials), (config, kind)
            assert got["n_items"] == len(mine) and got["verdict"] == "descriptive" and got["ci"] is None
        lookups = sum(not o["name_ok"] and bool(o["called"]) for o in officials)
        assert claims[f"statecarry_failures/{config}/looked_up_again"]["estimate"] == lookups
        silent = sum(not r["success"] and not o["arg_failures"] for r, o in zip(mine, officials)) - lookups
        assert claims[f"statecarry_failures/{config}/other_failure"]["estimate"] == silent


@pytest.mark.parametrize("bench, make", [("tau2", step_limit_records), ("statecarry", failure_type_records)])
def test_step_limits_and_failure_types_take_no_decision_11_exclusion(planted, study, bench, make):
    """A category the references saturate is left out of the pooled tests but still describes how a config fails."""
    results = study[1]
    rows = [dict(r, success=True) if r["bench"] == bench and design.is_reference(r["config_id"]) else r
            for r in planted[0]]
    an = Analysis(_table_items(rows), n_boot=20, n_perm=10, results=results)
    config = "qwen35-4b/gguf/Q4_K_M"
    assert an.excluded("4B", bench) == {r["category"] for r in rows if r["bench"] == bench}     # every category
    got = [r for r in make(an) if r["configs"] == [config]]
    assert got and all(r["n_items"] == len(_all(rows, config, bench)) > 0 and r["verdict"] == "descriptive" for r in got)


def test_planted_step_limits_and_failure_types_are_recovered(planted, study):
    _, _, an, claims = study
    truth = true_descriptives(an, planted[1])
    assert set(truth) == {i for i in claims if not i.startswith("H4/")}
    # the configs share their random numbers, so the number of failed episodes is off in all of them together
    runs = [r for r in planted[0] if r["bench"] == "statecarry" and r["seed"] == 0]
    failed = sum(not r["success"] for r in runs) / sum(1 - planted[1][(r["config_id"], "statecarry", r["item_id"])] for r in runs)
    for kind in FAILURE_KINDS:                                       # summed over the configs: small relative error
        ids = [i for i in truth if i.startswith("statecarry_failures/") and i.endswith(f"/{kind}")]
        assert sum(claims[i]["estimate"] for i in ids) == pytest.approx(failed * sum(truth[i] for i in ids), rel=0.15), kind
    ids = [i for i in truth if i.startswith("tau2_step_limit/")]
    assert np.mean([claims[i]["estimate"] for i in ids]) == pytest.approx(np.mean([truth[i] for i in ids]), abs=0.02)


def _task_and_message(call):
    """A minimal version-2 task and a model reply with that one call."""
    task = {"scenario": "account", "messages": [], "history": {a: {"superseded": ["old"], "other_record": ["theirs"]}
                                                              for a in ("x",)},
            "expected": {"name": "run_standing_payment", "arguments": {"x": "now"}}}
    name, args = call
    return task, {"tool_calls": [{"function": {"name": name, "arguments": json.dumps(args)}}]}


@pytest.mark.parametrize("call, expected", [
    (("run_standing_payment", {"x": "old"}), {"superseded": 1}),
    (("run_standing_payment", {"x": "theirs"}), {"other_record": 1}),
    (("run_standing_payment", {"x": "made up"}), {"other": 1}),
    (("run_standing_payment", {"x": "now"}), {}),
    (("get_account", {"nickname": "n"}), {"looked_up_again": 1}),       # the lookup instead of the action
    (("list_accounts", {"customer_name": "n"}), {"other_failure": 1}),  # another tool: no label, no lookup
    (("get_booking", {}), {"other_failure": 1}),                        # another record type's lookup neither
])
def test_failure_counts_read_what_the_benchmark_writes(call, expected):
    task, message = _task_and_message(call)
    official = score_message(task, message)
    line = {"item_id": "i", "success": official["match"], "official": official,
            "expected": {"raw": {**task["expected"], "scenario": task["scenario"]}}}
    assert SCENARIOS["account"].lookup == "get_account"
    assert failure_counts(line) == {**dict.fromkeys(FAILURE_KINDS, 0), **expected}
    assert set(FAILURE_KINDS) == {*FAILURE_TYPES, LOOKED_UP_AGAIN, OTHER_FAILURE}


@pytest.mark.parametrize("success, called, expected", [
    (False, [], {"other_failure": 1}),                                                  # no call at all
    (False, ["run_standing_payment", "run_standing_payment"], {"other_failure": 1}),    # right values, two calls
    (False, ["get_account"], {"looked_up_again": 1}),                                   # counted once, as the lookup
    (True, ["run_standing_payment"], {}),
])
def test_a_failed_episode_without_a_labelled_argument_is_counted_once(success, called, expected):
    line = {"item_id": "i", "success": success, "expected": {"raw": {"scenario": "account"}},
            "official": {"name_ok": "run_standing_payment" in called, "arg_failures": {},
                         "called": [{"name": n, "arguments": {}} for n in called]}}
    assert failure_counts(line) == {**dict.fromkeys(FAILURE_KINDS, 0), **expected}


def test_results_that_do_not_record_the_figure_are_not_recorded(planted, tmp_path):
    results = synth_results(planted[0])
    for lines in results.values():
        for line in lines:
            if "official" in line:
                del line["official"]["arg_failures"]                    # StateCarry version 1 labels no argument
    gone = next(r for r in planted[0] if r["bench"] == "tau2" and r["seed"] == 0)
    del results[gone["run_id"]]                                         # a run without a results file
    root = _write(planted[0], tmp_path, results)
    items = Items.read(root / "data" / "items.parquet")
    got, inputs = read_results(root, items)
    assert got[gone["run_id"]] is None and not any(gone["run_id"] in i["path"] for i in inputs)
    an = Analysis(items, n_boot=20, n_perm=10, results=got)
    claims = {r["id"]: r for r in [*step_limit_records(an), *failure_type_records(an)]}
    for cid, r in claims.items():
        missing = cid.startswith("statecarry_failures/") or cid == f"tau2_step_limit/{gone['config_id']}"
        assert (r["verdict"] == "not recorded" and r["estimate"] is None and r["n_items"] == 0) is missing, cid


@pytest.mark.parametrize("damage", ["flip", "drop", "extra", "torn"])
def test_a_results_file_that_changed_after_scoring_is_refused(planted, tmp_path, damage):
    root = _write(planted[0], tmp_path)
    run_id = next(r["run_id"] for r in planted[0] if r["bench"] == "statecarry" and r["seed"] == 0)
    path = root / "runs" / run_id / "results.jsonl"
    lines = path.read_text().splitlines()
    first = json.loads(lines[0])
    if damage == "flip":
        lines[0] = json.dumps({**first, "success": not first["success"]})
    elif damage == "drop":
        lines = lines[1:]
    elif damage == "extra":
        lines.append(json.dumps({**first, "item_id": "invented"}))
    else:
        lines.append('{"item_id": ')
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(LoadError):
        read_results(root, Items.read(root / "data" / "items.parquet"))


# ------------------------------------------------------------------ the saved copy of the spend ledger
def test_claims_are_built_from_a_saved_copy_of_the_ledger(planted, tmp_path):
    root = _write(planted[0], tmp_path / "root")
    live = write_ledger(tmp_path / "repo_ledger.jsonl", seed=1)
    out, text = write_claims(root, ledger=live, n_boot=40, n_perm=40)
    copy = root / LEDGER_COPY_RELPATH
    assert copy.parent == out.parent and copy.read_bytes() == live.read_bytes()
    entry = next(i for i in json.loads(text)["inputs"] if i["path"] == LEDGER_COPY_RELPATH)
    assert entry["sha256"] == sha256_file(copy)
    with live.open("a") as f:                                           # a later Gemini call
        f.write(live.read_text().splitlines()[0] + "\n")
    assert differences(out.read_bytes(), build(root, n_boot=40, n_perm=40)) == []
    _, again = write_claims(root, ledger=live, n_boot=40, n_perm=40)    # analyzing again takes a new copy
    assert again != text and copy.read_bytes() == live.read_bytes()
    with pytest.raises(LoadError, match="does not exist"):
        write_claims(root, ledger=tmp_path / "typo.jsonl", n_boot=40, n_perm=40)
    # a published data set: no live ledger anywhere, so the copy beside claims.json is used as it is
    bare = tmp_path / "bare_repo"
    bare.mkdir()
    _, from_copy = write_claims(root, repo=bare, n_boot=40, n_perm=40)
    assert next(i for i in json.loads(from_copy)["inputs"] if i["path"] == LEDGER_COPY_RELPATH)["sha256"] == sha256_file(copy)


def test_differences_names_what_changed():
    doc = {"n_bootstrap": 10, "inputs": [{"path": "a", "sha256": "1"}], "claims": [{"id": "x", "estimate": 0.1}]}
    text = json.dumps(doc)
    assert differences(text.encode(), text) == []
    assert differences(json.dumps({**doc, "claims": [{"id": "x", "estimate": 0.2}]}).encode(), text) == [
        "1 claim(s) differ: x"]
    assert "the bytes do not" in differences((text + " ").encode(), text)[0]
    assert differences(b"{", text) == ["the published file is not a claims document"]


# ------------------------------------------------------------------ samebits analyze / verify
class _AsBfcl(FakeAdapter):
    bench = "bfcl"                  # the analysis knows the study's benchmarks only


@pytest.fixture
def honest(tmp_path):
    """A mock-backend repository with closed runs, scored and analyzed through the command line."""
    layout = make_repo(tmp_path / "r", items=ITEMS[:3])
    run(layout, make_spec(configs=[CONFIG_GGUF], seeds=[0], benches=["bfcl"], items={"bfcl": "data/items/fake.json"},
                          adapters={"bfcl": _AsBfcl()}))
    write_items(layout)
    ledger = write_ledger(layout.root / "runs" / "api_ledger.jsonl")
    assert cli.main(["--root", str(layout.root), "analyze"]) == 0
    return layout, ledger


def _claims_check(layout):
    report = verify(layout)
    return report, report.checks[-1]


def test_analyze_then_verify_passes_and_a_later_gemini_call_changes_nothing(honest, capsys):
    layout, ledger = honest
    report, check = _claims_check(layout)
    assert report.ok, report.render()
    assert check.name.startswith("claims.json rebuild") and not check.notes
    with ledger.open("a") as f:
        f.write(ledger.read_text().splitlines()[0] + "\n")
    assert verify(layout).ok
    assert cli.main(["--root", str(layout.root), "verify"]) == 0


@pytest.mark.parametrize("tamper", ["estimate", "verdict", "added", "removed", "resamples", "bytes", "ledger_copy"])
def test_a_tampered_claim_fails_verify(honest, tamper, capsys):
    layout, _ = honest
    path = layout.claims_json
    doc = json.loads(path.read_text())
    target = next(c for c in doc["claims"] if c["kind"] == "score" and c["estimate"] is not None)

    def save():
        path.write_text(json.dumps(doc, sort_keys=True, indent=1, ensure_ascii=False) + "\n")

    save()
    assert verify(layout).ok                                            # rewriting alone changes no byte
    if tamper == "estimate":
        target["estimate"] = round(target["estimate"] + 0.000001, 6)
    elif tamper == "verdict":
        next(c for c in doc["claims"] if c["id"] == "H1")["verdict"] = "supported"
    elif tamper == "added":
        doc["claims"].append({**target, "id": "invented"})
    elif tamper == "removed":
        doc["claims"].remove(target)
    elif tamper == "resamples":
        doc["n_bootstrap"] = 100
    save()
    if tamper == "bytes":
        path.write_bytes(path.read_bytes() + b"\n")
    if tamper == "ledger_copy":
        copy = layout.root / LEDGER_COPY_RELPATH
        copy.write_text(copy.read_text().splitlines()[0] + "\n")
    report, check = _claims_check(layout)
    assert not report.ok and not check.ok, report.render()
    assert all(c.ok for c in report.checks[:-1])
    words = " ".join(check.errors)
    named = {"estimate": target["id"], "verdict": "H1", "added": "invented", "removed": target["id"],
             "resamples": "n_bootstrap", "bytes": "bytes", "ledger_copy": LEDGER_COPY_RELPATH}[tamper]
    assert named in words, words
    assert cli.main(["--root", str(layout.root), "verify"]) == 1


def test_a_release_without_claims_fails_verify(honest, capsys):
    layout, _ = honest
    assert verify(layout, release=True).ok and cli.main(["--root", str(layout.root), "verify", "--release"]) == 0
    layout.claims_json.unlink()
    report, check = _claims_check(layout)                                       # without the flag, nothing changes
    assert report.ok and check.notes == ["no claims.json yet"] and cli.main(["--root", str(layout.root), "verify"]) == 0
    report = verify(layout, release=True)
    assert not report.ok and "data/claims.json is missing" in report.checks[-1].errors[0]
    assert all(c.ok for c in report.checks[:-1])
    assert cli.main(["--root", str(layout.root), "verify", "--release"]) == 1


def test_claims_without_their_inputs_fail_verify(honest):
    layout, _ = honest
    layout.items_parquet.unlink()
    _, check = _claims_check(layout)
    assert not check.ok and "could not be rebuilt" in check.errors[0]


def test_analyze_takes_the_data_folder_as_root_or_output_root(honest, tmp_path, capsys):
    layout, _ = honest
    first = layout.claims_json.read_bytes()
    layout.claims_json.unlink()
    assert cli.main(["--root", str(layout.root), "analyze", "--root", str(layout.root)]) == 0
    assert layout.claims_json.read_bytes() == first
    assert cli.main(["--root", str(layout.root), "analyze", "--output-root", "."]) == 0
    assert cli.main(["--root", str(layout.root), "analyze", "--root", str(tmp_path / "nowhere")]) == 1
    out = capsys.readouterr().out
    assert "claims" in out and "supported" not in out and "estimate" not in out
