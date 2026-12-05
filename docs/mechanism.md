# The H3 teacher-forcing test (PREREGISTRATION Decision 17)

`samebits.mechanism` **measures** and writes per-position records. `samebits.analysis.h3` computes D, the CIs, the
floors and the verdicts into `claims.json`, calling the pure functions of `mechanism/aggregate.py`.

## The retry of the route check, 2026-12-04: passed, route **cached**

The one retry allowed by the amendment, on all four 4B configs, same tolerance (1e-3) and rules. 24.6 minutes, on
mains power. Raw output: `mechanism-check/2026-12-04/` (not committed). Two groups of reference calls, each sampled
and judged on its own:

- **failed-first:** the three pilot episodes of the first check (10 calls, 620 positions). The sample is the same 5
  calls of `bfcl:multi_turn_base_76`, #25, #26 and #29 (which failed) among them.
- **recheck:** `trace/2` reference runs of `pilot-recheck/`: three BFCL single-turn calls and one τ² retail episode
  (llama.cpp reference), one τ² telecom episode (MLX reference); first 5 calls of each τ² episode. 13 calls, 1,232
  positions; the sample is one BFCL call and 4 retail calls.

| Config | Group | Within 1e-3 | Largest difference | Argmax changes | Same 256 ids | Verdict |
|---|---|---|---|---|---|---|
| gguf BF16 | failed-first | 20/20 | 0 | 0 | 20/20 | pass |
| gguf BF16 | recheck | 20/20 | 0 | 0 | 20/20 | pass |
| gguf Q4_K_M | failed-first | 20/20 | 0 | 0 | 20/20 | pass |
| gguf Q4_K_M | recheck | 20/20 | 0 | 0 | 20/20 | pass |
| mlx bf16 | failed-first | 20/20 | 0 | 0 | 20/20 | pass |
| mlx bf16 | recheck | 20/20 | 0 | 0 | 20/20 | pass |
| mlx 4bit-gs32 | failed-first | 20/20 | 0 | 0 | 20/20 | pass |
| mlx 4bit-gs32 | recheck | 20/20 | 0 | 0 | 20/20 | pass |

The forced route reproduces uninterrupted generation exactly at all 160 positions.

**Diagnostics, deciding nothing.**

| Config | Forced route against | Within 1e-3 (failed-first / recheck) | Largest difference | Argmax changes |
|---|---|---|---|---|
| gguf BF16 | uncached full prefill | 5/20, 5/20 | 0.042, 0.026 | 0 |
| gguf Q4_K_M | uncached full prefill | 5/20, 5/20 | 3.97, 0.46 | 0 |
| mlx bf16 | one batched pass | 0/20, 0/20 | 0.31, 0.50 | 0 |
| mlx 4bit-gs32 | one batched pass | 0/20, 0/20 | 0.38, 0.84 | 0 |

So the batched computation of either runtime is far from its one-token steps in some logprobs (a difference is the
largest over the ids both top-256 lists hold). This is why the check is against generation.

**Other results.**

- **Canaries** matched `pilot-recheck/` at start and end on all four configs.
- **llama.cpp requests** in the replays, per config: 23 with the cache off (the first of each call), all reusing 0
  tokens; 1,829 with the cache on, each evaluating exactly one new token. The scorer now refuses anything else.
- **Token labels are the same on both runtimes:** all four configs scored identical sequences with identical targets
  and classes (1,852 positions). Against the shared parser: no disagreement in the 17 calls written by llama.cpp
  (1,439 positions) or the 6 written by MLX (413).
- **References against each other** (llama.cpp BF16, MLX bf16): 2 of 620 and 1 of 1,232 positions differ in argmax.
  No quant was compared with its reference.

**Speed on the primary route, 4B** (assumed = the pilot's decode time plus 8 ms per llama.cpp request or 5 ms per
MLX step; replay times are the 1,852 positions with every prompt):

| Config | ms per forced position, measured / assumed | Prefill tok/s, measured / pilot | Replay s, measured / predicted |
|---|---|---|---|
| gguf BF16 | 35.3 / 40.2 | 1,719 / 1,669 | 147 / 159 |
| gguf Q4_K_M | 17.5 / 22.1 | 1,558 / 1,600 | 123 / 130 |
| mlx bf16 | 33.4 / 37.7 | 2,546 / 2,633 | 117 / 124 |
| mlx 4bit-gs32 | 13.0 / 17.5 | 2,413 / 2,592 | 83 / 87 |

## Route and GPU hours for the main study

**Route:** llama.cpp cached (first request of every call with the cache off), MLX forced one token at a time. The
runner still checks every config before replaying it (below); only a failure there would bring in the fallback.

| Part | Pilot speeds, assumed overheads | With the 4B overheads and prefill ratios measured here |
|---|---|---|
| Matched pair, three sizes, 12 configs | 7.4 GPU-h (llama.cpp 4.2, MLX 3.2) | **6.9** (3.9 + 3.0) |
| Calibrated pair, 2B and 4B, 4 configs | 2.1 | **1.9** (1.1 + 0.8) |
| Route checks | about 0.5 for the matched pair, 0.2 for the calibrated | |

**About 9.5 GPU-hours** for everything, plus model loads and canaries. The 4B's overheads are applied to the other
sizes. Per size (matched, pilot speeds): 2B 1.5, 4B 3.6, 9B 2.4. Reproduce the middle column with
`python -m samebits.mechanism.inventory --root pilot`.

## The first check, 2026-12-03: failed on the one config that completed

Started 13:17 IST, stopped 13:22 at the user's request (usage limit; not a code fault). Raw output:
`mechanism-check/2026-12-03/`. gguf BF16 completed; Q4_K_M got load and start canary only; MLX did not run.

- **FAIL:** 8 of 20 positions within 1e-3; largest difference 0.0110; argmax never differed. Not tuned.
- Diagnostic: forced against uncached full prefill 2 of 20, largest 0.052.
- Canaries matched the pilot at start and end. Harness: 377 positions, argmax is the generated token at all of them,
  bit-identical on rerun, largest difference from the Week-1 generation logprobs 0.034.
- Full prefill 1,667 tok/s (pilot 1,669). 38.4 ms per forced position against 40.2 assumed; 620 positions replayed in
  36.1 s against 68.0 predicted, because llama.cpp read only 21,163 of 71,855 prompt tokens.
- The 10 replayed calls (9 written by llama.cpp, 1 by MLX) had no label disagreement with the shared parser.

**Cause, confirmed from that output** (`mechanism-check/2026-12-03/cause.py`): llama-server reuses a hybrid model's
slot only if all of it is a prefix of the new prompt. Applying that rule to the old requests:

| Sampled call | Tokens its first request reused | Positions |
|---|---|---|
| #24, #30 | 0 | all 8 passed |
| #25, #26, #29 | 8,111 · 8,261 · 8,523 | all 12 failed |

Exactly the failing calls started from a reused cache. The same rule reproduces the replay's measured 21,163 tokens
read (6 of its 10 calls started on a cached state).

## The code

| Module (`src/samebits/mechanism/`) | Does |
|---|---|
| `design.py` | the constants Decision 17 fixes, the sha256 of the two item lists (`bench/items/mechanism_*.json`) |
| `spans.py`, `labels.py` | one class per generated token (shared parser spans → HF offsets) |
| `trajectories.py` | item subset, reference assignment, exact prompt rebuilding (checked against `prompt_sha256`) |
| `scoring.py`, `metrics.py` | replay into one `.npz` per episode (resumable); two replays → per-position flip, margin, KL |
| `cachecheck.py` | the route check and the route it gives |
| `scope.py` | the full-prefill fallback scope |
| `measure.py` | the runner: route checks → replay → `positions.parquet`; canaries before and after each replay |
| `records.py` | `positions.parquet`, a pure function of the raw replays (columns below) |
| `aggregate.py` | pure statistic functions: arrays and an `rng` in, numbers out |
| `servers.py` | opens one model (the study's llama-server line plus `--cache-ram 0 --ctx-checkpoints 0`, or MLX) |
| `inventory.py` | token classes, hours on both routes and the fallback's margin bins, from closed traces (no scores) |
| `real_check.py` | the 4B retry above (a record of how it ran, not part of the main run) |

```bash
.venv/bin/python -m samebits.mechanism.measure --root <root> --dry-run
```

```bash
caffeinate -i .venv/bin/python -B -m samebits.mechanism.measure --root <root>
```

The runner needs reference runs that log the request as sent (`trace/2`).

| Path under the output root | What |
|---|---|
| `runs/_mechanism/trajectories-<model>.json` | the shared set: reference runs and trace hashes, every call, dropped items |
| `runs/_mechanism/<config>/*.npz` | raw measurement: per position the top 256 (id, logprob), target, class |
| `runs/_mechanism/<config>/replay.json` | status, route, code identity, artifacts, sessions with canaries and seconds |
| `runs/_mechanism/<config>/cache_check.json`, `runs/_mechanism/llamacpp_route.json` | each config's check; the study's route |
| `runs/_mechanism/scope-<model>.json` | full-prefill route only: the fallback positions, sha256, counts |
| `data/mechanism/positions.parquet` | the interface to the analysis (`--records-only` rebuilds it) |

`runs/_mechanism/` is raw data: remaking it needs the GPU.

### `positions.parquet` (`mechanism-positions/1`)

One row per scored position **per comparison**, ordered by comparison, model, runtime, episode id, seq, position.
zstd, no timestamps: the same raw replays give the same bytes.

| Column | Type | Meaning |
|---|---|---|
| `comparison` | string | `matched` (verdict pair) · `calibrated` (2B, 4B) · `placebo` (reference vs reference; 2B, 4B) |
| `size` | string | `2B`, `4B`, `9B` |
| `runtime` | string | `gguf` or `mlx`: the runtime of `ref_config` (the r of D and floor(r)) |
| `ref_config`, `q_config` | string | config ids; in `placebo`, `q_config` is the other runtime's reference |
| `bench`, `category` | string | `bfcl` + category, or `tau2` + domain; the bootstrap stratum is `bench/category` |
| `item_id`, `episode_id` | string | as in the trace; episode ids repeat across comparisons, which pairs them |
| `source_config` | string | the reference whose trajectory this episode is |
| `seq`, `position` | int32 | the traced call; 0-based index in its forced tokens (output ids, then the stop token) |
| `token_id` | int32 | the trajectory's token there |
| `token_class` | string | `opener` `name` `value` (decision) · `prose` · `scaffold` `reply_start` `stop` `other` |
| `flip` | bool | quant argmax ≠ reference argmax (ties to the lowest id) |
| `margin` | float64 | reference top-1 minus top-2 logprob, nats |
| `kl` | float64 | KL(ref ‖ q) over the reference's top 64 plus a rest outcome |
| `kl_renorm` | float64 | the same over the top 64 alone, renormalised (not registered) |
| `n_support`, `n_floored` | int16 | support tokens; how many the quant's 256 did not contain |
| `ref_tie`, `q_tie` | bool | an exact tie between the top two |
| `ref_argmax`, `q_argmax` | int32 | |

Schema metadata, key `samebits_mechanism` (canonical JSON): `schema`, `top_m`, `top_k`, `items_sha256`,
`llamacpp_route` (`cached` / `full_prefill`), `mlx_route` (`mlx-steps` / `mlx-batched`), `scope` (`all`, or the
fallback with its seed, sizes and sha256), `comparisons[]` (with `n_episodes` and `dropped[]`), `missing[]`
(comparisons whose replays are not complete; they have no rows), `replays{config: {route, sha256}}`.

## The route check and the fallback

Per config: the 3 calls with the most targets and the first 3 calls of the episode with the most calls. Each is
generated greedily in **one uninterrupted request** (up to 128 tokens, top 256 per token), then the same tokens are
forced through the scoring route; up to 4 positions per call are compared, at most 24. llama.cpp replays the
episode's preceding call first. **Pass:** shared ids agree within 1e-3, and an id in only one list is within 1e-3 of
that list's 256th. llama-server gives no distribution for a token that is half a UTF-8 character, so such positions
cannot be probed. An MLX failure stops the study step; there is no fallback for it. A llama.cpp failure puts the
whole study, permanently, on the fallback scope: llama.cpp reads the whole prefix at each chosen position, MLX scores
in batched passes (chunk 256), and the runner waits for `--accept-full-prefill`. The two routes are never mixed.

### Fallback: costs and why this scope (not in use)

At the pilot speeds known when it was registered:

| Size | llama.cpp ref / Q4 | MLX ref / gs32 | Total (GPU-h) | Positions (decision / prose / call-or-answer) |
|---|---|---|---|---|
| 2B | 1.13 / 1.16 | 0.12 / 0.13 | 2.54 | 1,232 / 1,500 / 140 |
| 4B | 3.18 / 3.31 | 0.35 / 0.36 | 7.20 | 1,356 / 1,500 / 139 |
| 9B | 4.27 / 4.45 | 0.37 / 0.38 | 9.47 | 1,027 / 1,500 / 73 |

19.2 for the matched pair (calibrated: 2B +1.29, 4B +3.67); every position would be 268.6.

| Rejected scope | Hours | Why not |
|---|---|---|
| all decision + all prose | 208 | |
| all decision + 1,000 prose per size | 31 | decision positions alone exceed the budget |
| all decision + prose ≤ 0.5× / 1× / 2× decision per call | 32 / 39 / 48 | over budget; prose only from calls with a decision |
| calls with prompt ≤ 4,096 | 8 | keeps 22–36% of decision positions; drops multi-turn and τ² |
| calls ≤ 8,192 and prose ≤ 1× per call | 17 | loses a third to a half of the decision positions |
| **chosen:** ≤ 24 decision per episode + 1,500 prose per size (+ ≤ 4 call-or-answer) | **19.2** | keeps every episode and prompt length |

Expected prose positions per margin bin out of 1,500 (bin shares from the Week-1 parity generations): 2B 58 / 226 /
186 / 213 / 278 / 539, 4B 57 / 217 / 174 / 231 / 276 / 545, 9B 64 / 158 / 139 / 213 / 272 / 655; the chance of any bin
under 30 is below 0.0001, and the merging rule still guarantees 30. A simulation with assumed flip rates gave the
sampled D the same mean as D on every position and 1.2 to 1.4 times its standard deviation.
