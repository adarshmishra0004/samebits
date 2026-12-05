# Part D hand-over (copied from the pilot session, which stopped 2026-12-03 at 13:25 IST)

Brief: [`p2-pilot-fixes.md`](p2-pilot-fixes.md). Paths are relative to `samebits/`. Nothing is committed.

Brief: samebits/docs/briefs/p2-pilot-fixes.md (re-read it: the rerun text changed). pilot/REPORT.md (part C) is done.

State: all edited modules import and serve_llamacpp.sh parses. THE TEST SUITES HAVE NOT BEEN RUN since the edits for fixes 3-10; some old tests are expected to fail until updated.

Done and tested: fix 1 (sampler order, tests/test_fairness_sampler.py), fix 2 (stop set).
Code written, tests not yet written:
- 3: tau2_adapter.simulator_info (+thinking_level, max_output_tokens); runner _require_real_simulator + pre-batch SAMEBITS_SIM check + skipped-run check; run_batch(mock=) from cli; verify _check_simulators.
- 4: proxy answers 422 harness_error when decode/parse/trace-record crashes (MemoryError/OSError stay infra).
- 5: verify _Events (duplicate turn, config, pinned sampler, G2); runner redoes a run whose trace has a turn twice (ledger.repeated_turns).
- 6: llama backend refuses unknown n_ctx; MLXBackend(n_ctx=) + check_context; proxy --ctx required for mlx; proxy_args(ctx=), LocalLauncher.ctx_of. (3 old tests already updated.)
- 7: trace/2 (reads trace/1 too, no mixing); prompt_n/cache_n; LEDGER prev_line_sha256 + check_ledger_chain; sampled canary (canary.py, configs/canaries.yaml `sampled`, turns 2/3, header X-Samebits-Canary); run.json canary_*.sampled, canary_expected_sha256 (ExpectedStore.history).
- 8: request.messages_json + tools_json; verify rebuilds every trace/2 prompt and seed (verify.study_renderers; autouse fake renderer in tests/conftest.py).
- 10: serve_llamacpp.sh --log-verbosity 2; exit code/signal of llama-server and proxy in run.json error and retry reason.
- 9 (half): procinfo.py (checked against a 500 MB allocation); run.json `memory`; LocalLauncher now starts a fresh llama-server per run so the lifetime peak is per run, like MLX (flag this choice in the report).

To do:
1. score.py: peak_mem_gb from run.json memory + new column proxy_peak_mem_gb after it (old runs without `memory`: keep event peak, proxy null); bump SCORE_VERSION; test_score columns.
2. replay.py request_of/rebuild_prompt: use messages_json.
3. site: check_data.py ITEMS_COLS and accept trace/2; fixture.py; export.py peak.
4. Fix old tests (test_ledger ~l.306 expects trace/1; test_verify N_LINES 16 -> 18; test_e2e_real_adapters simulator dict; whatever the suite shows); add tests for 3-10; run .venv suite, the .venv-bench list, site checks; rescore pilot/data and re-verify pilot/.
5. GPU: only after p5-mechanism says its real check is done. Cross-runtime sampler table; pilot-recheck/ rerun per brief (incl. retail pilot task + a telecom mms_issue task with 8-9 faults not in tau2_subset_60.json, ~$0.30; add pilot-recheck to .gitignore); score, verify --deep, replay every call.
   Check there: does llama-server's footprint include the mmapped weights (Metal buffers)? If not, it is a design question for the master. Is prompt_n == prompt_tokens?
6. Report: file:line + test per fix; CONTRACTS updates for master (§3 trace/2 fields, §5 simulator keys/memory/canary_expected_sha256/sampled canary, LEDGER column); p5-mechanism: messages_json, MLXBackend n_ctx, canaries `sampled`; p5-analysis: proxy_peak_mem_gb.

Stopped at the user's request (13:22 IST): p5-mechanism's GPU real check (SIGINT; 4B BF16 stage file written, Q4_K_M stage interrupted; staging/mechanism/out/real_check.log) and p5-analysis's `statecarry2 dev` run. Both sessions were messaged not to restart. Ollama: a `ollama ps` check by p2-pilot launched the app; it was quit right after (no model was loaded).

## Update, 2026-12-03 evening (the fresh session): step 1 DONE
- To-do items 1-4 are done. `.venv`: 589 passed, 2 skipped (the two files that need `.venv-bench`). `.venv-bench` list: 103 passed. Site: typecheck, 11 node tests, `check:data`, `check:data:pilot`, build: green. `pilot/data` rescored (783 rows; every old column identical, `proxy_peak_mem_gb` null) and `samebits verify --deep --output-root pilot` passes; `pilot/runs` unchanged (hash of hashes before = after).
- New tests: `tests/test_fairness_evidence.py` (fixes 3-10). `.gitignore`: pilot-recheck/runs, pilot-recheck/data.
- Found and fixed: `bench/agreement.py`, `bench/evidence.py`, `pilotreport.py`, `scripts/canary_arm.py` and one e2e test filtered on `schema == "trace/1"`, so they would have silently skipped every `trace/2` event. `tests/conftest.py`'s autouse fixture broke all 103 `.venv-bench` tests (no pyarrow there).
- Left: to-do item 5 (GPU) and item 6 (report in `pilot-recheck/REPORT.md`).

## Update, 2026-12-03 night: to-do items 5 and 6 DONE
- GPU re-validation ran (`pilot-recheck/batch.sh`): score, `verify --deep`, replay 119/119, agreement 28/28, canaries all passed. `.venv` suite rerun afterwards: 589 passed, 2 skipped.
- Report: `pilot-recheck/REPORT.md`. Nothing committed.
- Open for the master (REPORT §7): GGUF peak memory excludes mmapped weights; both hard telecom runs hit `max_steps` 100; cross-runtime check B fails 4 of 235 positions (check A passes all); fresh llama-server per run.
