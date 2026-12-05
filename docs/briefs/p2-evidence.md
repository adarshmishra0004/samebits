# Brief: p2-evidence (Phase 2, the evidence pipeline)

**Goal:** every run leaves tamper-evident, re-checkable evidence, and one command re-checks all of it. Implement `docs/CONTRACTS.md` §2, §3, §5, §7 and §8, and `PLAN.md` §2.

## Pieces
1. **Proxy traces** (only the trace-writing part of `src/samebits/proxy.py`):
   - read the `X-Samebits-*` headers;
   - add the `trace/1` fields, `seq`, `prev_hash` and `hash`;
   - write the close record;
   - zstd-compress when the run closes.

   Keep the existing tests green.
2. **Run manifest** (`manifest.py`). Machine facts come from `sysctl`, `sw_vers` and `pmset -g batt` (AC power, low-power mode). Code identity is the git commit if one exists, otherwise a sha256 of the `src/` tree.
3. **Canaries** (`canary.py`, `configs/canaries.yaml`): 5 fixed greedy prompts.
   - The first run of a config stores the expected output hash; later runs must match bit for bit.
   - A mismatch aborts the batch.
4. **Runner** (`runner.py`, `cli.py` → `samebits run spec.yaml`):
   - expands configs × benches × seeds, ordered by priority (`PLAN.md` §6);
   - starts and stops llama-server or the MLX proxy, with a health check;
   - calls the benchmark adapter through a small Protocol (`run(endpoint, items, seed, run_id, out_dir)`). Use a fake adapter in tests; `p1-bench` provides the real ones;
   - is resumable: closed runs are skipped;
   - runs under `caffeinate -i`;
   - retries infrastructure failures only, and logs each one;
   - appends one `LEDGER.md` line per closed run.
5. **Scoring** (`score.py`): `runs/` → `data/items.parquet` (§7).
   - The decision and format metrics come from traces + `expected`.
   - It must be a pure function: rescoring gives identical bytes.
6. **Verify** (`verify.py`, `samebits verify [--deep]`):
   - check every hash chain and close record against `LEDGER.md`;
   - re-hash the manifests (`--deep` also re-hashes the model files);
   - rescore into a temporary folder and compare byte for byte;
   - leave a stub for the `claims.json` rebuild (Phase 5).

## Done when
- A fake end-to-end run with the **mock backend** produces `run.json`, a valid chained trace, `results.jsonl` and `items.parquet`.
- `samebits verify` passes on it.
- A test shows that **editing or deleting any single trace line makes verify fail**.
- All tests pass.

New Python dependencies (expected: `duckdb`, `pyarrow`, `zstandard`) go in your final report. Don't edit `pyproject.toml`.

**Final report:** what's done, the commands, and the files you touched.
