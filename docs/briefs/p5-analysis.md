# Brief: p5-analysis (the analysis code, built now and frozen at `prereg-v1`)

The `prereg-v1` tag must contain the analysis code (PLAN §2). This session builds that code while the pilot runs, so the freeze doesn't wait on it. The master has made every statistical choice already, in **PREREGISTRATION Decision 16** and §5. You implement them. You don't make new ones.

Read these first:
- `CLAUDE.md`
- `PLAN.md` §1–3
- `PREREGISTRATION.md` §2, §4, §5, and Decisions 7–11, 15 and 16
- `docs/CONTRACTS.md` §7
- `docs/METRICS.md`
- `configs/study.yaml`, for the config ids per tier

## Rules while the pilot runs (it ends in about 6 hours)
- **Write only under `staging/`**: `staging/analysis/` is the package and `staging/tests/` holds its tests.
  - Don't touch `src/`, `configs/`, `tests/`, `site/`, `pilot/`, `runs/` or `data/`.
  - `src/` and `configs/` make up the code identity that every run manifest records, and the adapters import fresh code on each run.
- Inside the package, use relative imports only (`from .stats import …`). Import existing code as `samebits.*`.
  - The tests import `analysis` through `staging/conftest.py`, which puts `staging/` on `sys.path`.
  - Part B moves it all to `src/samebits/analysis/`.
- **Be light on the machine.** The pilot is measuring speed.
  - Run Python as `nice -n 19 .venv/bin/python …`.
  - Keep every test and simulation under about a minute of CPU.
  - Use no GPU, no Gemini and no new packages. numpy, scipy, pyarrow and duckdb are already in `.venv`.
- No commit.

## A. Build now, in `staging/`
1. **`load`:** read `<root>/data/items.parquet`, check the columns against CONTRACTS §7, and select rows by tier, config, seed and benchmark.
2. **`stats`:**
   - the stratified paired bootstrap (strata: BFCL category, τ² domain, StateCarry bucket);
   - the sign-flip permutation test with p = (1 + #{|T\*| ≥ |T|}) / 10,001;
   - percentile CIs and Holm;
   - a per-claim random stream: PCG64 seeded from 20261202 and a stable hash of the claim id, so adding a claim never moves another.
3. **`rules`:**
   - Decision 11's floor/ceiling exclusion. It must read reference rows only.
   - The noise floors exactly as Decision 16 defines them, including the 9B using the larger of the 2B and 4B floors.
4. **`hypotheses`:**
   - H1, H2 (including "not applicable"), H4, H5, H0-runtime and the 12-test Holm family;
   - agent retention and the format gap in pp;
   - flips (broke, fixed, net) with the NF baseline;
   - τ² pass^1, and pass^2 for the references;
   - a decision-metric table per config: rates and the relative drop against the same-runtime reference, with CIs.
   - **H3:** add `h3()` raising `NotImplementedError("Decision 17")`. The master specifies it before the freeze and you implement it in part B.
5. **`glmm`:** the random-intercept logistic model by maximum likelihood with adaptive Gauss–Hermite quadrature (20 nodes) and Wald CIs, numpy and scipy only.
6. **`claims`:** write `<root>/data/claims.json`.
   - One record per number: `{id, kind, hypothesis, size, bench, configs, n_items, n_dropped, estimate, ci, p, p_holm, floor, verdict}`.
   - It also lists the sha256 of every input file.
   - Use sorted keys, 6 decimals and no timestamps, so a rebuild is byte-identical.
7. **`synth`:** a synthetic `items.parquet` built from the real config ids, item ids, categories and counts, with effects you choose to plant.
8. **Entry point:** `python -m analysis --root <dir>`.

**Tests** (`staging/tests/`), each small:
- Null data: CI coverage is near 95% and the rejection rate near 5%. Use few replications and resamples here; the full check runs in part B.
- A planted effect is recovered.
- A rebuild is byte-identical.
- Changing only quant rows never changes the Decision 11 exclusions.
- Holm matches a worked example.
- The permutation p formula is correct.
- The GLMM recovers simulated parameters.
- Missing items are dropped and counted.
- Claim streams are independent of each other.

**Smoke run on real data:** once `pilot/data/items.parquet` exists (p2-pilot writes it), run the code on it read-only to catch schema or crash problems.
- Don't report or print effect values from it.
- Never change anything because of them.

**If any part of Decision 16 is ambiguous, ask the master.** Don't decide a statistical question yourself.

## B. Part B (a fresh session; the pilot is closed)

**Status (part B worker, 2026-12-04): all seven items done. Nothing committed.**
- Package in `src/samebits/analysis/`, tests in `tests/`; `samebits analyze` and the claims check of `samebits verify` work. Full suite: 778 passed, 2 skipped.
- Fixed one bug found by the calibration: an H4 interval ending at 0 could count as excluding it (floating point).
- Null calibration (`docs/calibration.md`): H4 still rejects a little more often than nominal (0.060 against 0.05; "supported" 0.027–0.033 against 0.025). No rule changed.
- `staging/tests` (mechanism): 2 failures, both about patch 0001, left to p5-mechanism part B. Until `mechanism` moves, the analysis imports it from `staging/`.
- Open for the master: does Decision 11 apply to the step-limit shares and failure-type counts? It is applied now (Decision 16 "Default").

Part A is done: `staging/analysis/`, with its tests in `staging/tests/test_analysis_*.py`. H3 (Decision 17) is already implemented there. The rules in "Rules while the pilot runs" no longer apply: you may edit `src/`, `tests/` and `docs/`. Still no GPU, no Gemini, no new packages and no commit.

**Known state:** the staged tests give 24 failed, 40 errors and 40 passed, because `load.py` lacks the column `proxy_peak_mem_gb`. With it added, 103 of 104 pass; the last one is item 4 below.

1. **Move** the package to `src/samebits/analysis/` and its tests into `tests/`, and delete the staged copies.
   - The mechanism package stays in `staging/mechanism/` until step 4 moves it. Keep `h3.mechanism()`'s fallback import, and let `tests/conftest.py` put `staging/` on the path until then.
2. **Commands:** `samebits analyze [--root]`. `samebits verify` rebuilds `claims.json` and fails on any byte of difference (PLAN §2). It replaces the stub in `verify.py`.
3. **Inputs:**
   - Accept `proxy_peak_mem_gb` (CONTRACTS §7) and report it as the Python overhead. `peak_mem_gb` is now the same measure in both runtimes (Decision 18), so GGUF and MLX memory may be compared.
   - Build the claims from a copy of `runs/api_ledger.jsonl` saved beside `claims.json`, so a later Gemini call can't change a rebuild. `verify` uses that copy.
4. **`test_h4_finds_a_planted_context_slope`** hangs on one random draw. Keep its estimate checks. Judge "supported" as a rate over the fixed seeds 0–19, and require at least half. Don't pick seeds, and don't change the planted effect or any analysis rule to make it pass.
5. **New descriptive records**, none of them in the Holm family:
   - **H4 without the 4k bucket**, beside the main H4 result (Decision 19's 4k exception), as its own claim record.
   - **τ² step limit:** for every config, the share of conversations that ended at the step limit (Decision 20). The reason is in each run's saved results.
   - **StateCarry failure types** (Decision 19): for every config, the number of superseded, other record, near miss, other and looked-again failures. Look at how `src/samebits/bench/statecarry2/` labels them first.
   - Every file these read must be in `claims.json`'s list of input hashes.
6. **Full null calibration**, once, at normal priority: the CI coverage and rejection rate of H1, H2, H4 and H5 on null data, with the study's real item counts and the registered 10,000 resamples wherever the time allows.
   - Keep it under about 30 minutes of CPU, in the background, and state the replication count and its Monte Carlo error.
   - Write it to `docs/calibration.md`, with the command that reproduces it.
   - If a rate is off by more than its Monte Carlo error, report it. Don't change a rule.
7. **Real-data smoke:** run `analyze`, read-only, on a **copy** of `pilot/` and of `dev-statecarry2/`, to catch crashes. The pilot used StateCarry version 1 and has few items, so missing cells must give clean "not computable" records. Don't print effect values, and change nothing because of them.

If Decision 16, 17, 19 or 20 leaves something open, stop and ask the master in your report. Don't decide a statistical question yourself.

**Cost rules.** Run only the tests you touch while working, and the full suite once, at the end, in the background. Don't start other sessions or subagents. Check the plan limits now and then: if the 5-hour limit reaches 85% or the weekly limit 74%, stop, save a status note at the top of part B, and say so.

## Report
- what was built;
- the test results;
- a `claims.json` excerpt from synthetic data with planted effects, showing estimates against the truth;
- every question for the master.
