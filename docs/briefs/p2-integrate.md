# Brief: p2-integrate (Phase 2, make the pieces work together)

Four sessions built the parts separately. An external review confirmed, and the master re-checked against the code, that the parts **don't connect yet**. This session fixes every item below. It is the only code writer now, except `p1-models`, which keeps `src/samebits/artifacts.py` and `scripts/build_*.sh` while it builds DWQ.

Read `CLAUDE.md`, `PLAN.md` §6, the **Decisions 1–14** at the top of `PREREGISTRATION.md`, and `docs/CONTRACTS.md` before starting.

## A. Blocking fixes

1. **Scoring loses the decision metrics on real benchmarks.** `score.py` expects `expected.calls`, which no adapter writes.
   - Make every adapter write the contract form, `expected = {calls: [{name, arguments}], needs_tool, allowed_tools, raw: <original>}`, and update CONTRACTS §6 to match.
   - **τ²:** count only actions whose requestor is the assistant. Drop `requestor: "user"` actions, such as telecom's `toggle_airplane_mode`.
   - **BFCL:** `arg_exact` = the official AST checker's verdict for single-turn items, and `null` for multi-turn (state-checked). `needs_tool` = false for irrelevance and live_irrelevance.
   - **StateCarry:** exact name + typed arguments.
   - Write down the per-benchmark metric definitions in `docs/METRICS.md`, one table.
2. **The runner can't call the real adapters.** Give all three adapters the runner's contract:
   - the flags `--endpoint --items --seed --run-id --out-dir`;
   - a **single-line** JSON summary as the last line of stdout;
   - for StateCarry, an items file that supports per-model bucket filtering.
3. **Infrastructure failures must not count as model failures.**
   - A proxy or connection error, server crash, timeout, `BudgetExceeded` or `GeminiError` inside an episode (τ² `run_episode`, BFCL's handler) must abort the adapter with **exit code 75**.
   - The runner then retries, logs the retry, and never closes or ledgers that run.
   - Only genuine model behaviour (bad call, wrong answer, max steps) is scored as failure.
   - Add tests for each failure path.
4. **Context size per config.** The llama-server `-c` must fit the longest prompt + `max_tokens`: 69,632 for 64k StateCarry, 36,864 for 32k.
   - Size it from the spec per config, one server per config at its maximum.
   - The 9B gets StateCarry 4k–32k only (Decision 10).
5. **End-to-end integration test**, mock backend and no Gemini (`SAMEBITS_SIM=mock`):
   - `samebits run` over all three **real** adapters → `samebits score` → `samebits verify` passes.
   - Assert that `needs_tool`, `called_tool` and `wrong_tool` are non-null where the benchmark defines them, and that `arg_exact` is non-null for StateCarry and BFCL single-turn.
   - This is the gate.

## B. Remaining pieces

6. **fp32-head arm:** in `backends/mlx_backend.py`, the config `qwen35-4b/mlx/4bit-gs64-fp32head` loads the 4bit-gs64 files and runs the final norm and LM head in float32.
   - Wire it through the proxy and runner.
   - Add a unit test, then run its canary (short GPU use is fine).
7. **MLX timing asymmetry:** `prompt_ms` and `decode_ms` must mean the same thing in both backends (first generated token counted the same way), so decode tok/s is comparable. Add a test.
8. **Dashboard fixes:**
   - `site/scripts/export.py` skips `_`-prefixed run folders.
   - The spend card in `site/src/views/health.ts` compares **cumulative** spend (all phases) against the caps.
9. **Study spec (revised 2026-12-02: one run per config):** write `configs/study.yaml`, the runner spec for tiers T1, NF, T2, T3 and T4 exactly as in PLAN.md §6 and Decisions 7–10.
   - Every config runs with run_seed 0. The NF tier is run_seed 1 on the four 2B/4B references, restricted to `src/samebits/bench/items/nf_half_*.json`: a seeded (seed 1) half of each benchmark's item list.
   - τ² runs only in T1 for 2B/4B and in NF. StateCarry for the 9B is 4k–32k.
   - `samebits run configs/study.yaml --dry-run` prints the cell list with counts per tier, and an estimated number of τ² conversations.
10. **BFCL subset:** write `src/samebits/bench/items/bfcl_subset.json`.
    - Seeded (seed 0), stratified by category: 15 per multi-turn category, 25 per other category, or all entries if fewer.
    - Record its sha256 in `configs/benchmarks.yaml`.
11. **Git:** the folder is now a git repository **with no commits yet** (the user hasn't approved committing).
    - Make sure `manifest.py`'s code identity works in that state (fall back to the tree sha256, not a crash), and that it hashes `configs/` as well as `src/`.
    - **Do not commit.**

## Rules
- **No real Gemini calls.** Everything uses the mock simulator.
- **GPU:** `p1-models` is building DWQ on the GPU now. Keep your own GPU use to short canaries and single-item checks.
- Keep the full test suite green.

## Done when
- Items 1–5 pass. The end-to-end test is the gate, and the master will re-run it.
- Items 6–11 are done.

**Final report:** what changed, the gate commands, the dry-run cell counts per tier, and anything that needs a decision.
