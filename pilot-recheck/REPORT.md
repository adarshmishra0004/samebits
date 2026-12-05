# Pilot part D: the ten fixes and their GPU re-validation (2026-12-03)

All ten fixes are in `src/`, tested and re-validated on the GPU. Nothing is committed. `pilot/runs/` is unchanged (hash of hashes identical before and after). `PREREGISTRATION.md`, `PLAN.md`, `docs/CONTRACTS.md` and `staging/` were not edited.

**Read before `prereg-v1`:** GGUF `peak_mem_gb` does not include the weights (§5), so it cannot be compared with MLX. Both hard telecom runs hit `max_steps` (§6).

## 1. The ten fixes

Tests: `tests/test_fairness_sampler.py` (S) and `tests/test_fairness_evidence.py` (E), cited by line.

| # | fix | code | tests |
|---|---|---|---|
| 1 | Sampler order temperature → top-k → top-p → min-p; our own MLX sampler with llama.cpp semantics | `backends/llamacpp.py:16`, `backends/mlx_backend.py:78` (`study_logits`), `:112` (`study_sampler`) | S:66, 77, 91, 103, 110, 149; `tests/test_llamacpp_parse.py:42` |
| 2 | Same five stop tokens | `chat.py:16` | S:170, 176 |
| 3 | τ² must use the real pinned simulator; `verify` wants one simulator per root | `bench/tau2_adapter.py:251`, `runner.py:663`, `:731`, `:963`, `:970`, `verify.py:366` | E:79, 88, 97, 117, 126, 135 |
| 4 | Parser crash → HTTP 422 `harness_error`, batch stops | `proxy.py:37`, `:256` | E:164, 174, 179 |
| 5 | Per-event `verify` rules; a turn traced twice is an error and the run is redone | `verify.py:89` (`_Events`), `ledger.py:278`, `runner.py:744` | E:211, 230, 249, 257, 280 |
| 6 | MLX has the same context ceiling as llama `-c`; unknown `n_ctx` is refused | `backends/llamacpp.py:83`, `backends/mlx_backend.py:160`, `proxy.py:346`, `runner.py:369`, `:479` | E:292, 305, 336 |
| 7 | `trace/2` (`prompt_n`, `cache_n`), chained ledger, expected-file hash, sampled canary | `ledger.py:33`, `:378`, `:433`, `backends/llamacpp.py:128`, `canary.py:219`, `configs/canaries.yaml:58`, `runner.py:723`, `:736`, `:739` | E:365, 372, 387, 394, 408, 415, 428, 436, 445, 455 |
| 8 | Messages and tools stored exactly as sent; prompts rebuilt by `verify` and replay | `proxy.py:55`, `:309`, `verify.py:149`, `replay.py:119` | E:494, 506, 515 |
| 9 | Peak memory = `ri_lifetime_max_phys_footprint`, from `run.json` | `procinfo.py:50`, `:56`, `runner.py:422`, `:740`, `score.py:241` | E:529, 553, 562, 570 (but see §5) |
| 10 | llama-server logs warnings; retry reason says how processes ended | `scripts/serve_llamacpp.sh:16`, `procinfo.py:64`, `runner.py:428`, `:775` | E:584, 596, 621 |

A choice to accept or reject: `LocalLauncher` now starts a fresh llama-server for every run, so each run's lifetime peak is its own (as for the MLX proxy). It adds one model load per GGUF cell.

Found and fixed on the way: `bench/agreement.py`, `bench/evidence.py`, `pilotreport.py`, `scripts/canary_arm.py` and one e2e test filtered on `schema == "trace/1"` and would have silently skipped every `trace/2` event. `tests/conftest.py` broke all `.venv-bench` tests (no pyarrow there). `score.py` is now `SCORE_VERSION` 3 with the column `proxy_peak_mem_gb`.

## 2. Suites and `pilot/` (step 1)

- `.venv`: 589 passed, 2 skipped (the two files that need `.venv-bench`), rerun after the GPU work.
- `.venv-bench` (6 files): 103 passed.
- `site`: typecheck, 11 node tests, `check:data` (fixture), `check:data:pilot`, build: all green.
- `pilot/data` rescored: 783 rows, every old column identical, `proxy_peak_mem_gb` all null.
- `samebits verify --deep --output-root pilot`: VERIFIED (76 closed runs, 3,562 events; warnings only for dropped or superseded DWQ builds). The old runs are `trace/1`: `cache_n`, request as sent, sampled canary and peak memory report "not recorded"; simulator limits were not recorded.

## 3. Cross-runtime sampler check (4B BF16, GGUF vs MLX bf16)

Sampler T 0.7, top-p 0.8, top-k 20, min-p 0. Tolerances were fixed before the first run. **A** = our MLX sampler fed llama.cpp's own float32 logprobs, against llama-server's `post_sampling_probs` (same kept set, |dp| ≤ 1e-4). **B** = MLX end to end against llama (same kept set except exact bf16 ties; |dp| ≤ 0.05).

First generated token (the brief's table):

| prompt | kept llama / MLX | A | B: same set | B: max dp | max dlogprob, top 20 |
|---|---|---|---|---|---|
| canary:arith | 1 / 1 | pass, 0 | yes | 0 | 0.25 |
| canary:tool-weather | 1 / 1 | pass, 0 | yes | 0 | 0.18 |
| canary:no-tool-needed | 1 / 1 | pass, 0 | yes | 0 | 0.14 |
| canary:tool-result-followup | 1 / 1 | pass, 0 | yes | 0 | 0.16 |
| canary:countdown | 1 / 1 | pass, 0 | yes | 0 | 0.22 |
| tool:call_flights_typed | 1 / 1 | pass, 0 | yes | 0 | 0.41 |
| tool:call_event_nested | 1 / 1 | pass, 0 | yes | 0 | 0.69 |
| tool:call_sql | 1 / 1 | pass, 0 | yes | 0 | 0.53 |
| tool:mt_after_result | 1 / 1 | pass, 0 | yes | 0 | 0.15 |
| tool:mt_tool_error | 1 / 1 | pass, 0 | yes | 0 | 0.16 |

Every first token keeps one candidate, so this table says little about the chain. I therefore also compared up to 32 further positions per prompt (llama's greedy continuation), 235 positions in all, of which 10 keep more than one candidate:

- **A: 235 / 235 pass**, max |dp| 6.4e-7.
- **B: 231 / 235 pass. 4 fail.** Where the sets agree, max |dp| is 0.035.

| failing position | kept llama / MLX | max dp | distance of llama's cumulative mass from top-p | max dlogprob |
|---|---|---|---|---|
| canary:no-tool-needed, 2 | 2 / 3 | 0.09 | 0.0091 | 0.28 |
| canary:tool-result-followup, 1 | 2 / 1 | 0.20 | 0.0030 | 0.16 |
| tool:call_sql, 21 | 1 / 2 | 0.22 | 0.0027 | 0.20 |
| tool:call_sql, 27 | 1 / 2 | 0.22 | 0.0008 | 0.16 |

None of the four is an exact tie. Since A passes everywhere, the differences come from the two runtimes' logits, not from the sampler: all four sit within 0.01 of the top-p boundary. The likely cause is MLX's bf16 logits against llama.cpp's float32 (not isolated). Over all positions, max dlogprob in the top 20 has median 0.21, p95 0.53 and one outlier of 5.2 (canary:tool-weather, 22; kept set identical). Full rows: `xruntime.json`, `xruntime.md`.

## 4. Rerun into `pilot-recheck/`

10 runs closed, 28 episodes, 0 skipped, 0 infrastructure retries.

| config | BFCL | StateCarry | τ² | `peak_mem_gb` (BFCL / SC / τ²) | `proxy_peak_mem_gb` |
|---|---|---|---|---|---|
| gguf/BF16 | 2/3 | 3/3 | 1/2 | 3.54 / 3.89 / 4.17 | 0.29 |
| mlx/bf16 | 2/3 | 3/3 | 1/2 | 10.69 / 11.72 / 12.00 | null |
| gguf/Q4_K_M | 3/3 | 3/3 | – | 3.53 / 3.89 / – | 0.29 |
| mlx/4bit-gs32 | 3/3 | 3/3 | – | 4.98 / 5.69 / – | null |

- **`score`:** 28 rows. **Agreement with official scorers:** 28 / 28.
- **`verify --deep`: VERIFIED.** 10 ledger lines and 10 closed runs; 239 events with config, pinned sampler and `backend_prompt_tokens == prompt_tokens`; 239 / 239 prompts rebuilt; `cache_n == 0` on 120 GGUF events; `canary_expected.json` unchanged for 10 / 10; peak memory in 10 / 10; one simulator in both τ² runs (`gemini-3.5-flash-lite`, temperature 0.0, `thinking_level` minimal, `max_output_tokens` 512); 58 artifact configs; rescoring byte-identical. Warnings: only dropped or superseded DWQ builds.
- **`prompt_n == prompt_tokens`: yes, on 120 / 120 GGUF events.**
- **Replay of every call:** 119 / 119 non-canary calls identical (token ids, prompt, sampler); 0 cannot be rebuilt.
- **Canaries:** greedy 20 / 20 and sampled 20 / 20 start/end checks passed (the first run of each config records the expectation). Greedy hashes equal the pilot's for all four configs. GGUF BF16 and Q4_K_M give identical greedy canary output (as in the pilot), so greedy canaries cannot tell those builds apart; the sampled canary does.
- **Context:** largest prompt 13,118 tokens (retail, turn 19), server ctx 65,536.
- **Gemini:** $0.7725 → $0.9232 ($0.151 for this rerun), pilot cap $2.00.

## 5. Peak memory: llama-server's footprint excludes the mmapped weights

| 4B BF16 (bytes / 1e9) | GGUF file / MLX weights | footprint after load | after work | resident after work |
|---|---|---|---|---|
| llama-server, default (mmap) | 8.67 | 0.77 | 1.34 | 9.92 |
| llama-server, `--load-mode none` | 8.67 | 10.47 | 11.05 | 10.78 |
| MLX (proxy process) | 8.41 | – | 10.49 | – |

The same shows in the rerun: BF16 and Q4_K_M GGUF have the same peak (3.54 vs 3.53 GB), while MLX scales with the weights. So **fix 9 records the chosen measure correctly, but with mmap that measure does not mean what Decision 18 intends** ("recorded the same way in both runtimes"). With `--load-mode none`, 20 / 20 compared probabilities were identical to the mmap server. That is a small probe, not a replay. Load time and larger models (9B BF16 is an 18.4 GB file on a 24 GB machine) are untested.

## 6. The hard telecom task

`[mms_issue]airplane_mode_on|bad_network_preference|bad_wifi_calling|break_apn_mms_setting|break_app_both_permissions|data_mode_off|data_usage_exceeded|unseat_sim_card|user_abroad_roaming_disabled_on[PERSONA:Hard]`: 9 faults. Rule: first sorted id with 9 faults that is not in `tau2_subset_60.json`.

| 4B BF16 | result | agent calls | simulator calls (cache hits) | cost | wall | largest prompt | ended |
|---|---|---|---|---|---|---|---|
| GGUF | fail | 28 | 46 (0) | $0.0730 | 288 s | 11,421 | **`max_steps` (100)** |
| MLX | fail | 29 | 45 (1) | $0.0695 | 242 s | 11,461 | **`max_steps` (100)** |
| pilot telecom, same configs (4 episodes) | pass | 14–24 | 13–37 | $0.015–0.054 | 114–252 s | | `user_stop` |

The tails of both trajectories show troubleshooting still in progress, so these are truncations; whether more steps would solve the task is unknown. 100 is our adapter's default (`bench/tau2_adapter.py:358`); the pinned τ² package's own `DEFAULT_MAX_STEPS` is 200, and `PREREGISTRATION.md` states neither. The cost is 2.1–2.2 × the pilot's telecom mean ($0.033). If all 240 telecom episodes cost this much, telecom would be about $17 instead of the projected $7.92 (a pessimistic bound from one task; at 100 steps). Context is not a concern.

The retail task (`retail/76`) passed on both: 20 / 18 agent calls, 9 / 7 simulator calls, $0.0048 / $0.0034, 206 / 151 s.

## 7. Decisions for the master (before `prereg-v1`)

1. **GGUF memory.** Recommended: run the study's llama-server with `--load-mode none`, then a short GPU check (canaries, replay, memory, load time, and whether 9B BF16 fits). The alternative is to keep mmap and report footprint plus file size, which means rewording Decision 18 (line 163) and giving up a like-for-like memory column. Not changed here.
2. **`max_steps`.** Recommended: 200 (τ²'s own default), written into the pre-registration. Keeping 100 scores truncated hard tasks as failures; 200 raises the worst-case Gemini cost, so redo the telecom projection before the main cap is set (it needs the user's OK).
3. **Check B's 4 / 235.** Recommended: accept and report it: the samplers are equivalent on identical logits (A), and runtime logit differences can flip a candidate at the top-p boundary. The tolerance was not changed. The batch script treats only an A failure as fatal.
4. **Fresh llama-server per run** (§1): accept or reject.

## 8. Changes needed elsewhere (listed, not made)

`docs/CONTRACTS.md`:
- §2: header `X-Samebits-Canary: sampled`.
- §3: `trace/2` (readers accept `trace/1` too, never both in one file); new `request.messages_json`, `request.tools_json`, `prompt_n`, `cache_n` (null on MLX).
- §5: `simulator` gains `thinking_level`, `max_output_tokens`; new `memory` and `canary_expected_sha256`; `canary_start` / `canary_end` gain the `sampled` record.
- §6: same simulator keys in the adapter summary; a 422 `harness_error` stops the batch (not exit 75).
- §8: `LEDGER.md` column `prev_line_sha256` (the line also lists fewer columns than the file has).
- §7 already lists `proxy_peak_mem_gb`.

`PREREGISTRATION.md`: Decision 18 memory wording (per decision 1); `max_steps` (decision 2); the cross-runtime result (decision 3). `PLAN.md`: telecom cost and time projections (§6).

**p5-mechanism:** filter on `ledger.TRACE_SCHEMAS`, not `"trace/1"`; rebuild prompts with `replay.messages_of` and `tools_json`; fix 8 replaces `staging/mechanism/patches/0001`; `MLXBackend` takes `n_ctx` and refuses longer prompts; the MLX sampler is now `study_sampler`; `canaries.yaml` has `sampled`. Its stopped real check should be redone against the current `src/`.

**p5-analysis:** `SCORE_VERSION` 3; new column `proxy_peak_mem_gb` after `peak_mem_gb`; `peak_mem_gb` comes from `run.json` when recorded. Do not compare GGUF and MLX memory until decision 1.

## 9. How it was run

`caffeinate -i bash pilot-recheck/batch.sh` on AC power, GPU otherwise free, 22:36–23:15 (logs in `logs/`). A first attempt stopped after the sampler comparison because the memory probe used `--no-mmap`, which llama.cpp 1715275 rejects (`logs/*-attempt1.log`); nothing else had run and nothing was spent. The batch was then rerun from the start.
