# Contracts between parallel sessions

Several sessions build different parts at the same time, in the same folder. They meet only through the interfaces below. **To change a contract, ask the master session.** Don't change it unilaterally.

## 0. File ownership

| Owner | May create or edit |
|---|---|
| master (Opus) | `CLAUDE.md`, `PLAN.md`, `PREREGISTRATION.md`, `docs/`, `configs/models.yaml`, `configs/grid.yaml`, `configs/api_budget.yaml`, `pyproject.toml`, `README.md` |
| `p1-models` | `scripts/build_*.sh`, `src/samebits/artifacts.py`, `artifacts/`, `tests/test_artifacts.py`, files under `~/llm-models/samebits/` |
| `p1-bench` | `src/samebits/bench/`, `src/samebits/gemini.py`, `configs/benchmarks.yaml`, `data/statecarry/`, `third_party/gorilla/`, `third_party/tau2-bench/`, `.venv-bench/`, `cache/`, `tests/test_bench_*.py`, `tests/test_gemini*.py` |
| `p2-evidence` | `src/samebits/{runner,manifest,ledger,canary,score,verify,cli}.py`, the trace-writing part of `src/samebits/proxy.py`, `configs/canaries.yaml`, `runs/`, `data/`, `tests/test_{runner,manifest,ledger,canary,score,verify}.py` |
| `p2-dashboard` | `site/` only |

- **From 2026-12-02 (integration):** `p2-integrate` may edit all code, tests, `configs/benchmarks.yaml`, `configs/study.yaml`, `configs/canaries.yaml` and `site/`. Exceptions: `p1-models` keeps `src/samebits/artifacts.py`, `scripts/build_*.sh` and `artifacts/` while it builds DWQ, and the master keeps the documents and the grid/model/budget configs.
- **From 2026-12-02 (pilot):** `p2-pilot` takes over `p2-integrate`'s rights (p2-integrate is finished), plus `configs/pilot.yaml`, `pilot/` and `scripts/run_parity.sh`. The tiers in `configs/study.yaml` stay the master's. The same exceptions apply.
- **A new dependency:** don't edit `pyproject.toml`. Name the dependency in your final report, or ask the master. Benchmark dependencies live in `.venv-bench`.
- **Anything else** (existing parser, backends, tests): read it freely. Ask the master before changing it.

## 1. IDs

- `config_id` = `<model>/<runtime>/<quant>`, e.g. `qwen35-4b/gguf/Q4_K_M` or `qwen35-9b/mlx/4bit-gs64`
  - runtime ∈ {`gguf`, `mlx`}
  - quant = the `id` in `configs/grid.yaml`
- `run_id` = `<UTC yyyymmddThhmmss>-<config_id with / → _>-s<seed>-<bench>`
- `episode_id` = `<bench>:<item_id>:s<seed>`. One full multi-turn attempt at one item.

## 2. Request headers: benchmark adapter → proxy

Every chat request a benchmark sends to the proxy carries these headers:

| Header | Meaning |
|---|---|
| `X-Samebits-Run` | the run_id |
| `X-Samebits-Bench` | `bfcl`, `tau2`, `statecarry` or `canary` |
| `X-Samebits-Item` | the benchmark's own item id |
| `X-Samebits-Episode` | the episode_id |
| `X-Samebits-Turn` | 0-based index of the model call within the episode |
| `X-Samebits-Canary` | `sampled` on the sampled canary's calls, otherwise absent |

The proxy copies them into the trace. A missing header is logged as `null`. It is never guessed.

## 3. Trace event v2: one JSON line per model call

File: `runs/<run_id>/trace.jsonl`, compressed to `.jsonl.zst` when the run closes.

Fields:
- every field the proxy writes today;
- `schema: "trace/2"` (the pilot's runs are `trace/1`; readers accept both, never mixed in one file), `run_id`, `bench`, `item_id`, `episode_id`, `turn`;
- `request.messages_json`, `request.tools_json`: the messages and tools exactly as sent, so the prompt can be rebuilt and checked against `prompt_sha256`;
- `prompt_n`, `cache_n`: llama.cpp's own counts (null on MLX). `cache_n` must be 0;
- `seq`: 0, 1, 2… within the file;
- `prev_hash`: the `hash` of the previous line, or 64 zeros for the first line;
- `hash` = sha256 of the canonical JSON of the event without `hash` (sorted keys, UTF-8, no spaces).

**Close record.** The final line is `{"schema":"trace-close/1","n_events":N,"last_hash":…}`. Its hash is copied into `LEDGER.md`.

## 4. Artifact manifest: one per model file set

File: `artifacts/<model>/<runtime>-<quant>.manifest.json`

| Field | Content |
|---|---|
| identity | `schema: "artifact/1"`, `config_id`, `tier` |
| `source` | `{hf_repo, revision}` |
| `command` | the exact command that was run |
| `tools` | `{llama_cpp_commit, mlx, mlx_lm, converter_env}` |
| `files` | `[{path, bytes, sha256}]` |
| `calibration` | `{source, n_samples, seed, sha256}`, or `null` |
| `n_params_total` | total parameter count |
| `bpw_all` | total bits ÷ total params |
| `bpw_linear` | bits ÷ params in quantized linear layers |
| `canary` | `{passed, details}` |
| `created_utc` | when it was built |

`bpw_all` is the x-axis of every plot.

## 5. Run manifest

File: `runs/<run_id>/run.json`

| Field | Content |
|---|---|
| identity | `schema: "run/1"`, `run_id`, `config_id`, `bench`, `seed` |
| `artifact_manifest_sha256` | which model files were tested |
| `item_list` | `{path, sha256, n}` |
| `sampling` | the sampler settings used |
| `code` | `{samebits_commit_or_tree_sha256, dirty_diff_sha256}` |
| `env` | `{uv_lock_sha256, python, llama_cpp_commit, mlx, mlx_lm}` |
| `machine` | `{chip, ram_gb, macos, on_ac_power, low_power_mode}` |
| `simulator` | `{provider, model, temperature, thinking_level, max_output_tokens}`, or `null`; identical in every τ² run of a root |
| `canary_start`, `canary_end` | `{passed, hash}`, with the same record for the sampled canary under `sampled` |
| `canary_expected_sha256` | sha256 of `canary_expected.json` |
| `memory` | lifetime maximum physical footprint of the model's process, and of the proxy in GGUF runs |
| timing | `started_utc`, `ended_utc` |
| `trace_last_hash` | the close-record hash |
| `retries` | `[{reason, at}]`, infrastructure failures only |

## 6. Benchmark adapter: command line, output, and the `expected` record

**How the runner calls an adapter.** `<cmd> --endpoint E --items F --seed S --run-id R --out-dir D`

| Flag | Meaning |
|---|---|
| `--endpoint` | the proxy's OpenAI base URL, **ending in `/v1`** |
| `--items` | `D/items.json` = `{"items": [...]}`: exactly the items of this run. The runner has already cut the list for the config's model (an item with `"models": [...]` runs only for those models: the 9B skips the 64k StateCarry bucket) |
| `--seed` / `--run-id` | the run seed; the run id (§1) |
| `--out-dir` | the run folder: write `results.jsonl` here (BFCL also keeps its own `bfcl/` tree here) |

- **stdout:** the **last line** is one JSON object on one line (the summary). `{"simulator": {provider, model, temperature, thinking_level, max_output_tokens}}` in it goes into `run.json`.
- **Exit codes:** `0` done · **`75` infrastructure failure** (the runner retries the whole cell, logs the retry, never closes or ledgers the failed attempt) · **`76` fatal: stop the whole batch** (a refused Gemini budget: `BudgetExceeded`; no retry, no ledger line, no further cell; the runner's message names the cap) · anything else = a bug (the batch stops).
- **Infrastructure failure** = the proxy or machine failed, never the model: connection lost, timeout, proxy 5xx, a crashed server, any `GeminiError` except `BudgetExceeded`, which is fatal (exit 76). The adapter must abort with 75 and must **not** write the episode as a failure. A proxy 4xx (a prompt the template cannot render, a context that does not fit) is a harness bug: exit 1. So is a 422 `harness_error` (the proxy's own parser crashed): the batch stops. Only genuine model behaviour (a bad call, a wrong answer, running out of steps) is scored as failure.
- `samebits.errors.run_adapter_main` does the exit-code mapping; an in-process adapter just raises `InfrastructureError`.
- A StateCarry/BFCL/τ² item list may also be run by hand: `--config-id` is accepted (and used for the per-model filter), `--proxy-url` and `--out` are older spellings.

**`results.jsonl`**, one line per episode:
- identity: `episode_id`, `item_id`, `category`, `seed`;
- the official score: `official: {…}`, exactly as the official scorer returned it;
- `success` (bool, from the official scorer);
- `n_model_calls`;
- for τ²: `sim_calls`, `sim_cache_hits`, `sim_cost_usd`;
- `expected` (below); `meta` (free, adapter-specific).

**`expected`**, the ground truth scoring needs. Every adapter writes this one form (the per-benchmark meaning of each key is in [METRICS.md](METRICS.md)):

```
expected = {
  "calls":         [{"name", "arguments", "compare_args"?}]  # ground-truth tool calls; [] = no tool needed; null = no ground truth
  "arg_calls":     [call, ...],       # optional: the calls arg_exact is computed over (default: all of calls); tau2: its state-changing actions
  "needs_tool":    bool,
  "allowed_tools": [name, ...],       # not "wrong" although not in calls (read-only lookups)
  "arg_exact":     bool | null,       # optional: the benchmark's own verdict; present (even null) replaces the generic comparison
  "wrong_tool":    null,              # optional: null = not defined for this item
  "injected_error": bool,             # optional: a tool error was injected (recovery metric)
  "raw":           <the benchmark's original ground truth>
}
```

Scoring never reads `raw`. Argument equality is exact typed JSON equality; `compare_args` limits the comparison to those names (τ²'s own rule). A benchmark that cannot define a metric leaves it null; it never fills in `false`.

**Item lists** (`items.<bench>` in the run spec): a `.json` list or `{"items": [...]}`. An item may carry `"models": [model, ...]` (per-model filtering) and, for benchmarks whose prompts do not grow (StateCarry), `"prompt_tokens_max"`: the runner sizes the llama-server context from it (longest prompt + `max_tokens`, rounded up to 4096; BFCL and τ² use `server.ctx` of the spec). `run.json` `item_list` is `{path, sha256, n}` with `sha256` of the whole file and `n` the number of items this run got (plus `filtered_for_model` when the list was cut).

## 7. Scored items table (written by scoring, read by analysis and dashboard)

File: `data/items.parquet`, one row per episode.

| Group | Columns |
|---|---|
| run and config | `run_id`, `config_id`, `model`, `size_b`, `runtime`, `quant`, `tier`, `bpw_all` |
| item | `bench`, `category`, `item_id`, `seed` |
| outcome | `success`, `strict_success` |
| decision | `needs_tool`, `called_tool`, `wrong_tool`, `hallucinated_tool`, `arg_exact` |
| format | `malformed`, `malformed_kinds` (list) |
| process | `n_turns`, `loop`, `recovered` |
| context | `ctx_tokens_max` |
| cost | `prefill_tps`, `decode_tps`, `peak_mem_gb` (the process that holds the model), `proxy_peak_mem_gb` (the proxy in GGUF runs, else null), `sim_calls`, `sim_cost_usd` |
| traceability | `trace_first_seq`, `trace_last_seq` |

Scoring is a **pure function** of `runs/`. Deleting `data/` and rescoring must reproduce it byte for byte.

## 8. Layout

```
artifacts/      model manifests (committed)
runs/           one folder per run: run.json, trace.jsonl.zst, results.jsonl
                raw data, published as a dataset, not in git
data/           items.parquet, claims.json (rebuilt from runs/), claims_api_ledger.jsonl (the spend ledger as the claims read it)
figures/        generated
site/           dashboard (static, reads data/ and runs/)
cache/gemini/   simulator reply cache (not in git)
LEDGER.md       one line per closed run: run_id, trace_last_hash, prev_line_sha256 (the line before it), date … (committed)
```
