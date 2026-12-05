# Brief: p2-pilot part D (fairness-audit fixes, after the pilot closes)

A read-only fairness audit ran during the pilot, and the master checked its main findings against the code. The rules these fixes implement are in **PREREGISTRATION Decision 18**.

**Start only once part C is done:** the pilot's runs, replay, score, `verify --deep`, scorer agreement, dashboard and `pilot/REPORT.md`. Changing `src/` earlier would change the code that later pilot runs record. In REPORT.md's Problems section, cite Decision 18 for the sampler finding.

## Fixes
1. **Sampler order** (Decision 18): temperature → top-k → top-p → min-p in both runtimes.
   - `backends/llamacpp.py:14`: `_SAMPLER_CHAIN = ["temperature", "top_k", "top_p", "min_p"]`.
   - `backends/mlx_backend.py`: replace `make_sampler` with our own sampler, and leave the pinned library alone. The steps:
     - logits / T;
     - top-k;
     - top-p with llama.cpp's semantics: softmax over the survivors, sort descending, keep up to and including the first token where the cumulative mass ≥ p, keeping at least one. Cite the source lines;
     - a categorical draw.
   - The greedy path is unchanged.
   - **Tests:**
     - a numpy model of llama.cpp's chain, written from its source, against our MLX sampler: the same kept set and the same renormalised probabilities on synthetic logits, ties included;
     - the payload test pins the new list.
2. **Stop set:** add `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>` to `chat.py` `DEFAULT_STOP_TOKENS`. Test that both backends stop on them and strip them identically.
3. **Simulator guard:**
   - The runner aborts a τ² cell whose simulator provider isn't `gemini`, unless it is run with `--mock`.
   - `run.json` `simulator` gains `thinking_level` and `max_output_tokens`.
   - `verify` fails unless every τ² run in a root has an identical `{provider, model, temperature, thinking_level, max_output_tokens}`.
4. **Parser crashes are not infrastructure.** An exception in the proxy's parse or decode must not become a retryable 500 or exit 75. Make it a harness error: exit 1, the batch stops, and the error is logged. Test it.
5. **`verify` additions:**
   - A duplicate (episode, turn) is an error.
   - Each event's `sampling` must equal the run's pinned sampler.
   - Each event's config must equal the run's config.
   - `backend_prompt_tokens` must equal `prompt_tokens` on every event. That is G2 at full scale.
6. **Context, the same on both runtimes:**
   - The llama backend fails hard if `n_ctx` is unknown.
   - The MLX backend enforces the same token ceiling as that config's llama `-c`, taken from the spec, and raises the same `ContextTooLong`.
7. **Evidence:**
   - Bump the trace to `trace/2`, which records llama.cpp's `timings.prompt_n` and `cache_n`. `verify` requires `cache_n == 0` on every GGUF `trace/2` event, which proves the prompt cache is off. On `trace/1` runs it reports "not recorded".
   - Chain `LEDGER.md`: each line carries the sha256 of the line before it, and `verify` checks the chain.
   - Record the sha256 of `canary_expected.json` in `run.json`.
   - Add one **sampled** canary: fixed seed, the study sampler, per runtime. It is deterministic within a runtime and exercises the sampler path that greedy canaries skip.

8. **Prompts must be rebuildable from the trace** (found by p5-mechanism).
   - The trace stores `tools` with sorted keys, but the chat template renders schemas in key order. So no BFCL or τ² prompt can be rebuilt (`prompt_sha256` misses on every call), and both the replay audit and H3's teacher forcing break.
   - `trace/2` must log the messages and tools **exactly as sent**, for example as an order-preserving JSON string. Start from `staging/mechanism/patches/0001`, re-checked against your other changes.
   - `verify` rebuilds the prompt of every `trace/2` event and checks it against `prompt_sha256`.

9. **Peak memory, the same measure in both runtimes** (Decision 18). At the end of every run, record `ri_lifetime_max_phys_footprint` (macOS `proc_pid_rusage`):
   - for the process that holds the model: llama-server for GGUF, the proxy for MLX;
   - and for the proxy in GGUF runs, which is the Python overhead.

   Write it into the run record, and have scoring fill `peak_mem_gb` (the model's process) and the new column `proxy_peak_mem_gb` (the proxy in GGUF runs, else null) from it. Both are in CONTRACTS §7. GGUF rows are empty today.

10. **A dead server must leave its cause in the evidence.** In the pilot, `llama-server` was quit by hand from Activity Monitor (2026-12-03 00:53–00:54 IST). The run record showed only "adapter exited 75", and the cause had to be dug out of the macOS system log.
    - `scripts/serve_llamacpp.sh` passes `--log-disable`, so `_llama-server.log` is empty. Log warnings and errors to that file instead, without changing any inference setting.
    - The runner records llama-server's exit code or signal in the retry reason.

## Re-validation (GPU, after the fixes)
**The GPU is yours** (changed 2026-12-03 evening): the other sessions are paused and stay paused. Check `pgrep -fl 'llama-server|mlx'` first.

- **Full test suite green.**
- **Real cross-runtime sampler check:**
  - 4B, BF16 GGUF vs MLX bf16.
  - The 5 canary prompts plus 5 tool prompts.
  - llama-server's `post_sampling_probs: true, n_probs: 20` for the first generated token, against our MLX post-chain distribution.
  - The kept sets must match except at exact bf16 ties, and the probabilities must agree to within a small tolerance. Report the table.
- **Small rerun** into the separate root `pilot-recheck/`:
  - the 4B BF16 (both runtimes), Q4_K_M and 4bit-gs32, on 3 BFCL and 3 StateCarry pilot items;
  - plus **2 τ² tasks** for the two 4B BF16 references, with `SAMEBITS_SIM=gemini SAMEBITS_API_PHASE=pilot`, inside the existing pilot cap (about $0.30):
    - one retail pilot task;
    - one telecom `mms_issue` task with **8 or 9 faults that is not in `tau2_subset_60.json`**. The pilot's two telecom tasks had 3 and 4 faults, while the study's 20 average 4.6 and go up to 9. So the pilot's cost, time and context projections for telecom are too low. Report this task's simulator calls, cost, wall time and largest prompt, and whether it hit `max_steps`.
  - Then all of these must pass: `score`, `verify --deep` (prompt rebuild included), `samebits replay` over **every** model call of the rerun (all three benchmarks, identical tokens), and the greedy and sampled canaries.

## Report
- each fix with file:line and its test;
- the cross-runtime table;
- the rerun's verify output;
- anything that needs a decision.

No commit. Keep every suite green.
