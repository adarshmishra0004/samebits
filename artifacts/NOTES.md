# artifacts/NOTES.md: what to know about the model files

Written by the `p1-models` session (Phase 1). Numbers come from `artifacts/*/*.manifest.json`, `artifacts/build.log` and the files themselves.
Table of every config: [`SUMMARY.md`](SUMMARY.md). Regenerate it with `python -m samebits.artifacts summary`.

## How the files were built
- **Scripts** (idempotent, each output is written as `*.partial` and renamed): `scripts/build_fetch.sh`, `build_gguf.sh`, `build_mlx.sh`, `build_verify.sh`. Every command and its seconds are in `build.log`.
- **GGUF:** `convert_hf_to_gguf.py --outtype bf16` (in `.venv-convert`), then `llama-quantize` from the BF16 GGUF (llama.cpp `1715275`). The `-imat` files use one `imatrix.dat` per model, computed with `llama-imatrix` from the BF16 GGUF on the calibration text (`--parse-special -c 512 --no-ppl`, all layers on the GPU, 334 chunks). This includes the 9B: its BF16 GGUF is 18.4 GB, but the 2 GB token embedding and the unused MTP layer stay on the CPU side, so about 16 GB of weights go to the GPU and `-ngl 999` fits (267 s, 3.5 s per 2048-token pass). No partial offload and no Q8_0 stand-in were needed.
- **MLX:** `mlx_lm convert` from the pinned HF checkpoint, with the exact flags in `configs/grid.yaml` (mlx 0.32.5 / mlx-lm 0.32.2). Nothing was converted from another quant.
- **Manifests** (`artifacts/<model>/<runtime>-<quant>.manifest.json`): sha256 of every file; `bpw_all`, `bpw_linear` and `n_params_total` read from the tensor tables (GGUF header / safetensors headers plus the quantization block of `config.json`, cross-checked against the tensor shapes). Extra fields beyond CONTRACTS §4: `status` (`built` / `not_built`), `details` (per-group bytes, `bpw_all_excl_mtp`, parent files, notes).
- **Canary** (`python -m samebits.artifacts canary <config_id>`): the proxy's ASGI app with the real backend, greedy, 3 tool prompts (`call_weather`, `call_flights_typed`, `call_sql`) + 2 chat prompts (`nocall_chitchat`, `plain_no_tools`), 384 max tokens. Pass = stop token reached, parser strict-clean, the expected tool called on the tool prompts. Smoke test only; no speed or quality numbers were taken.

## Calibration set (one for imatrix and DWQ, all three sizes)
- `allenai/tulu-3-sft-mixture` at `b14afda6…`, file `data/train-00000-of-00006.parquet` (361,046,463 bytes, sha256 `41d45243…`). Rule: shuffle all 156,558 rows with `random.Random(0)`, keep the first 512 whose rendering has ≤ 1024 tokens (612 scanned, 100 too long). Rendered with the HF chat template, `add_generation_prompt=False`. Text for imatrix: `calib/tulu512.txt` (sha256 `63000a12…`); JSONL `{id, source, text}` for DWQ: `calib/tulu512/train.jsonl` (sha256 `9773bba6…`).
- 171,092 tokens in total (mean 334, max 1000). The 2B and 9B templates render all 512 samples identically to the 4B template (0 of 512 differ), so one set serves all sizes.
- **Shard 0 is not a diverse corpus:** 341 FLAN-converted, 115 WildChat, 30 no_robots, 26 oasst1. No code, math or tool-use source. It is the same for both runtimes. A different shard needs a new download OK.

## Things that differ between GGUF and MLX files (matter for the x-axis)
- **bpw is not matched by name.** Measured `bpw_linear` (projection matrices only): GGUF Q4_K_M 4.94 (4B) / 4.98 (2B) / 5.13 (9B); GGUF IQ4_XS 4.52; MLX 4bit-gs64 4.50; mixed_4_6 4.72; 4bit-gs32 5.00; mxfp4 4.25. Closest 4-bit pairs: Q4_K_M ↔ 4bit-gs32 / mixed_4_6.
- **The GGUF files carry the Qwen3.5 MTP layer** (`blk.32.*`: 15 tensors, 120,599,552 params on the 4B, 243,290,624 on the 9B). llama.cpp ignores it at load ("unused tensor … ignoring"); the MLX conversion drops it. `bpw_all` follows the contract (everything in the file); `details.bpw_all_excl_mtp` is the like-for-like number. Excluding MTP, the 4B BF16 GGUF and the 4B BF16 MLX folder have exactly the same parameter count, 4,205,751,296.
- **Output-head precision differs by format.** On the tied 2B/4B the GGUF stores `token_embd` (which is also the output head) as Q6_K, 6.56 bpw, in every mix from Q6_K down to Q3_K_M-imat (Q8_0 keeps 8.5). On the untied 9B the GGUF `output.weight` is Q6_K in every mix below Q8_0 while `token_embd` follows the base type. MLX quantizes embedding and head at the file's bit width (4.5 bpw for 4bit-gs64; `mixed_4_6` raises only `lm_head`/`down_proj`/`v_proj` layers to 6 bit, and a tied model has no separate `lm_head`). This is part of what the `4bit-gs64-fp32head` arm probes.
- **`mixed_4_6`:** mlx-lm 0.32.2 writes `"group_size": null` into every per-layer entry of `config.json` when `--q-group-size` is not given (the weights are group size 64, the default; shapes verified). The files load and pass the canary. Left as in `grid.yaml`.

## Canary results (49 of 53 grid configs have one; 48 pass, 1 fails)
- All pass except **qwen35-2b/mlx/3bit-gs64: FAIL.** 3 of 5 prompts never emit a stop token (384 tokens), one has an unclosed `<tool_call>` (`unclosed_tool_call`), `call_sql` makes no call. **It stays in the grid as a stress point** (master, 2026-12-02): the failure is a model-quality finding for a 3-bit group-64 quant of the smallest model, not an infrastructure fault. The file is built correctly (bpw 3.50 measured, same layout as the other 3-bit files, which pass on 4B and 9B). It was not rebuilt or retried. Its manifest keeps `canary.passed: false` with the per-prompt results, so analysis must treat this config as "fails the smoke test", not as missing.
- `qwen35-4b/gguf/BF16` canary failed once with an infrastructure error (llama-server returned HTTP 500 while another session's 4B BF16 server held the GPU); logged in `build.log`, re-run alone later, passed.
- The `4bit-gs64-fp32head` arm: manifest points at the `4bit-gs64` files (same sha256); canary `null` because the load-time patch does not exist in `backends/mlx_backend.py`.
- 9B BF16 GGUF (`qwen35-9b/gguf/BF16`, tier `source`): built and hashed, never loaded; it is the source for the 9B GGUF quants and is not a grid config.

## DWQ: gs64 dropped; `dwq-4bit-gs32` (2B, 4B) replaces it
- **History.** `mlx/dwq-4bit` (gs64, as in the old grid) could not be built: out of GPU memory (table below). In chat on 2026-12-02 the user said "Skip DWQ"; the three manifests were marked `not_built`. The master then reversed this (PREREGISTRATION Decision 8, `configs/grid.yaml`): DWQ comes back as `dwq-4bit-gs32` for 2B and 4B, size-matched to Q4_K_M (5.00 vs 5.19 bpw), with the two-stage recipe measured below. The three old `dwq-4bit` manifests are now `status: dropped`. The 9B has no DWQ (its BF16 teacher alone is 19.33 GB).
- **v1 (built 2026-12-02, set aside):** the recipe below with the stock learning rate 1e-6 at batch 1. Both sizes built and passed the canary (bpw_all 5.0025 / 5.0032, same as plain `4bit-gs32`), but the validation KL did not improve and ended worse than it started, and mlx-lm printed its "quality will likely be degraded" warning:

  | size | KL at it 0 | it 199 | it 399 | it 479 (final) | stage 1 (targets) | stage 2 (student) |
  |---|---|---|---|---|---|---|
  | 4B | 0.053 | 0.069 | 0.057 | **0.061** | 13.0 GB peak, 134 s | 17.01 GB peak, 3,882 s |
  | 2B | 0.052 | 0.048 | 0.095 | **0.080** | 8.35 GB peak, 85 s | 8.83 GB peak, 1,998 s |

  (Validation KL = KL to the teacher's top-1024 logits on the 32 held-out calibration samples; peaks are MLX peaks, GPU limit 19.07 GB; the 4B stage 2 ran at 17.01 GB, 2 GB under the limit.) Reason: v1 cut the batch from 4 to 1 but kept lr 1e-6, so each step is about 4x noisier. The v1 model folders are `mlx/qwen35-{2b,4b}-dwq-4bit-gs32-v1-lr1e-6`; their manifests are `artifacts/<model>/mlx-dwq-4bit-gs32-v1.manifest.json` (`status: superseded`, `tier: dropped`, validation trajectory included). Nothing was deleted.
- **v2 (built 2026-12-02, accepted):** the same recipe with `--learning-rate 2.5e-7` (linear scaling rule), reusing the stage-1 targets in `~/llm-models/samebits/dwq-targets/<model>/`. Accepted whatever its validation result (PREREGISTRATION Decision 8); no further tuning was done. The validation KL now falls:

  | size | KL at it 0 | it 199 | it 399 | it 479 (final) | change | stage 2 time | stage 2 peak (MLX) | bpw_all / bpw_linear | canary |
  |---|---|---|---|---|---|---|---|---|---|
  | 4B | 0.053 | 0.041 | 0.043 | **0.040** | -25% | 3,208 s (53 min) | 16.87 GB | 5.0025 / 5.000 | pass (5/5) |
  | 2B | 0.052 | 0.034 | 0.030 | **0.029** | -44% | 1,386 s (23 min) | 8.83 GB | 5.0032 / 5.000 | pass (5/5) |

  GPU limit 19.07 GB, so the 4B still has only about 2 GB of headroom: it must run with nothing else on the GPU. `details.build_stats` lists the stage-1 stats of the shared targets (13.0 GB / 134 s on the 4B, 8.35 GB / 85 s on the 2B), measured during the v1 run and reused, not re-run, for v2. Manifest: `artifacts/<model>/mlx-dwq-4bit-gs32.manifest.json` (`status: built`, `canary.passed: true`, `details.recipe.version: v2`, `details.dwq_validation`). The two v1 manifests (`*-v1.manifest.json`) carry the same field for the failed attempt.
- **Re-running v2:** `scripts/build_mlx.sh <model> dwq-4bit-gs32` skips finished builds; to rebuild, first set the current one aside with `python -m samebits.artifacts supersede <config_id> --tag v2 --suffix -v2-lr2.5e-7 --reason "..."`. A half-finished stage 2 restarts from step 0 (mlx-lm saves only at the end).
- **`details.dwq_validation`** (`points`, `initial`, `final`, `final_worse_than_initial`) is read from the stage-2 log by `build_manifest`; it was empty in the first 4B manifest only because that manifest was written before this field existed. Both v1 manifests were regenerated and now carry it.
- **Departures from stock `mlx_lm dwq`** (also stored in each manifest as `details.recipe`; v2 text): (1) two stages, teacher alone then student alone; (2) targets are the teacher's top-1024 logits per position, not the full 248k-token vocabulary; (3) batch size 1 with `--grad-checkpoint` (default batch 4) and learning rate 2.5e-7 in v2 (stock 1e-6); (4) the student starts from the plain `4bit-gs32` files; (5) `--num-samples 480` + 32 validation = the 512 calibration samples; (6) a local-JSONL loader instead of the `datasets` package. Adam, seed 123, max_seq 1025 and KL temperature 2.0 are unchanged from stock.
- **Measurements behind the decision** (GPU working-set limit on this Mac: **19.07 GB**, `mx.device_info()["max_recommended_working_set_size"]`; a Metal out-of-memory error is a clean failure, not swapping; "peak at failure" is roughly the limit, not the real need; logs in `~/llm-models/samebits/logs/*dwq*`):

| Attempt (all with `--num-samples 480`, see below) | Result |
|---|---|
| 4B, mlx-lm defaults (teacher + student resident, batch 4, max_seq 1025) | OOM in the first validation pass |
| 4B, batch 1 + `--grad-checkpoint` | validation passes, OOM in the first training step |
| 2B, mlx-lm defaults | OOM in the first validation pass (peak at failure 19.27 GB) |
| 9B, mlx-lm defaults | OOM in the very first validation forward (peak at failure 20.25 GB); the BF16 teacher alone is 19.33 GB |
| 4B two-stage, batch 1: stage 1 `--targets-only --target-dir D` | works, peak **12.85 GB** (88 MB of targets for 8+32 samples) |
| 4B two-stage, batch 1 (gs64 probe): stage 2 `--quantized-model <4bit-gs64 files> --target-dir D --grad-checkpoint` | works, peak **12.67 GB**; validation loss 0.058 to 0.056 over 8 samples. Without `--grad-checkpoint`: OOM in the first training step |

- **9B:** stage 1 of the two-stage flow also needs the BF16 teacher on the GPU, so it cannot work there. Only a quantized teacher (8-bit, about 9.5 GB) would fit, which changes the method: not tried, and the master excluded the 9B from H2.
- **Two things any DWQ build needs on this setup:** `--num-samples 480` (mlx-lm's default 2048 leaves no validation samples out of 512; 480 + 32 = 512), and the local-JSONL loader in `python -m samebits.artifacts dwq` (the `datasets` package is not installed in `.venv`; adding it would remove the shim).

## Timings (seconds, from build.log)
- Downloads: tulu shard 35, Qwen3.5-2B 343, Qwen3.5-9B 1419.
- BF16 GGUF conversion: 2B 23, 9B 80. llama-quantize: 4B 7 to 17 each, 9B 17 (Q8_0) to 75 (Q5_K_M).
- llama-imatrix (BF16, GPU): 2B 87, 4B 157, 9B 267.
- mlx_lm convert: 3 to 6 per quant on 4B, about 10 on 9B (OS-reported peak footprint 9.3 to 11.7 GB on the 9B, which fits next to nothing else).
- Canary: 10 to 40 per config.

## Environment notes
- Other sessions run llama-server and benchmarks on the same GPU. One 4B BF16 canary hit an HTTP 500 (GPU memory shared with another session's 4B BF16 server) and one MLX canary stalled in swap; both were stopped and re-run alone. The 4B/2B DWQ probes were run while no other model was loaded. Swap reached 16.7 of 17.4 GB once while two 8.5 GB models were resident together.
- The Mac was on battery for the first hour; the build scripts refuse to start a step below 25% battery. It was plugged in later.
