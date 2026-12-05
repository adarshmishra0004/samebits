# Brief: p2-pilot (Phase 2 gate: the 10% pilot)

The pieces are built and connected: the end-to-end mock gate passes, and the master re-checked it. This session runs the **first real collection**, a 10% pilot. It proves the pipeline on real models, measures the real time and Gemini cost of every tier, and closes the Phase 2 gate.

Read `CLAUDE.md`, `PLAN.md` §2 and §6, **Decisions 1–15** at the top of `PREREGISTRATION.md`, `docs/CONTRACTS.md`, `docs/METRICS.md` and `configs/study.yaml` before starting.

**Ownership:** you are now the only code writer (p2-integrate and p1-models are finished). The master keeps `docs/`, `PLAN.md`, `PREREGISTRATION.md`, `configs/{models,grid,api_budget}.yaml` and the tiers of `configs/study.yaml`.

## A. Before the GPU (no GPU needed)

0. **Fix three state-dependent tests first.** These fail now only because the 4B DWQ got built:
   - `tests/test_study_spec.py::test_every_config_has_a_manifest_except_the_two_dwq_builds_still_to_come`
   - `tests/test_study_spec.py::test_the_spec_dry_run_starts_nothing_and_skips_the_unbuilt_dwq`
   - `tests/test_site_export.py::test_the_plan_comes_from_the_study_spec_not_from_a_guess`

   Make them independent of which model files exist, for example with a temporary artifacts dir or by deriving the expected set from the manifests. Don't weaken what they check.
1. **Keep pilot outputs apart from the main study.**
   - Add `output_root` to the run spec, default `.`. With `output_root: pilot`, `runs/`, `data/` and `LEDGER.md` live under `pilot/`.
   - `samebits score`, `verify` and the site exporter accept the same root.
   - The Gemini ledger stays the one file `runs/api_ledger.jsonl` (caps are cumulative), and the cache stays `cache/gemini`.
   - Git-ignore `pilot/runs/` and `pilot/data/`. Add tests.
2. **Pilot item lists:** `src/samebits/bench/items/pilot_{bfcl,tau2,statecarry}.json`.
   - Seeded (seed 2) and stratified: ceil(10%) of each stratum of the main lists, at least 1 per stratum.
   - That is about 1–3 per BFCL category, 2 per τ² domain (6 tasks) and 3 per StateCarry bucket. The 9B skips 64k, as in the main study.
   - They are subsets of the main items, run with **run_seed 0**, so the main run must later reproduce them token for token. That is a free reproducibility check, and the Gemini cache makes those τ² conversations free in the main run.
3. **`configs/pilot.yaml`:** the same sampling, adapters and server settings as `study.yaml`, with `output_root: pilot` and two tiers.
   - **P1:** all 15 T1 configs × their T1 benches on the pilot items. τ² runs on the 2B and 4B only.
   - **P2 smoke:** every other built config in `study.yaml` (T2, T3, T4, both DWQ files) on 3 BFCL single-turn items and 3 StateCarry 4k items. This proves each config loads and runs through the real launcher.
   - `--dry-run` must show about 60 τ² episodes, at most about $0.44.
4. **Replay audit tool** (PLAN §2): `samebits replay --sample N --seed S` (with the output root).
   - Pick N traced model calls at random across closed runs. Re-send each exact request (messages, tools, sampler, per-request seed) through the proxy to the same config, and check the generated tokens are identical.
   - Group the calls by config so each server starts once. Write a JSON + Markdown report. Test it on the mock backend.

## B. GPU work

**Wait until the GPU is free:** `pgrep -f "samebits.artifacts dwq"` returns nothing, and nothing else heavy is running.
- `p1-models` is rebuilding DWQ (2B, then 4B), about 1.5–2 hours from 2026-12-02 09:30 UTC.
- Do all of part A first. Then wait with one background command that exits when the GPU is free, not repeated polling.
- Both `dwq-4bit-gs32` manifests must exist (status not `superseded`) before P2 smoke runs them.

5. **Canaries:** run the 4B fp32-head canary.
   ```bash
   .venv/bin/python scripts/canary_arm.py qwen35-4b/mlx/4bit-gs64 qwen35-4b/mlx/4bit-gs64-fp32head
   ```
6. **Parity on 2B and 9B:**
   - `scripts/run_parity.sh qwen35-2b` compares BF16 with BF16.
   - The 9B references are `Q8_0` vs MLX `8bit`, because BF16 doesn't fit. Extend the script to take the reference pair.
   - G1–G4 must pass. Report the agreement metrics, which are not gated. Write the outputs to `results/parity/`.
7. **Run the pilot** in the background, on mains power. It is the only place real Gemini calls are allowed, within the `pilot` cap of $2 cumulative.
   ```bash
   SAMEBITS_SIM=gemini SAMEBITS_API_PHASE=pilot caffeinate -i .venv/bin/samebits run configs/pilot.yaml
   ```
   - Expect about 6–7 hours. It resumes after any interruption.
   - Don't poll in a tight loop. Wait for the background-completion notice, or check every 30 minutes or more.
8. **Replay audit:** `samebits replay --sample 30`, about 1% of calls. Every one must match. For τ², replay the model calls only, never the simulator.
9. **Score and verify:** `samebits score` then `samebits verify --deep`, on the pilot root. Both must pass.
10. **Agreement with the official scorers:** for every pilot episode, our `success` must equal the official verdict.
    - **BFCL:** run gorilla's own evaluator over the pilot outputs (in `.venv-bench`).
    - **τ²:** re-evaluate the saved trajectories with τ²'s evaluator in the judge-free setting (Decision 6).
    - **StateCarry:** check 5 items by hand against the generator's spec.
    - On any disagreement, **stop and report it to the master**. Don't change scoring to make it match.
11. **Dashboard:** export the pilot data and build the site, and check that `check:data` passes on real data.

## C. Report: `pilot/REPORT.md`, summarised in your final message

- **Gate:**
  - `verify` result;
  - replay (identical / sampled);
  - official-scorer agreement per benchmark;
  - canaries at start and end;
  - parity gates for 2B and 9B;
  - the fp32-head canary.
- **Time:**
  - per config × benchmark: wall hours, episodes per hour, prefill and decode tok/s, peak memory;
  - a projection for every tier of `study.yaml` (T1, NF, T2, T3, T4) from the pilot rates × the item counts, with the total in hours.
- **Gemini:** real calls, dollars spent, dollars per τ² episode, cache hit rate, and the projected main-run spend.
- **Context:** the largest prompt in tokens per benchmark and size, against 65,536 (Decision 15).
- **Reference score per benchmark category:** an early warning only (Decision 11).
- **Problems:** every retry and infrastructure failure with its cause, every bug you fixed, and anything that needs a decision.

## Rules
- **Gemini:** only through the τ² simulator, within the pilot cap. Never raise a cap. A `BudgetExceeded` stops the batch: report it.
- **Don't change** main-study item lists, metrics or `study.yaml` tiers. Those are the master's. Fix bugs, and list each fix.
- No commit. Keep every test suite green.
