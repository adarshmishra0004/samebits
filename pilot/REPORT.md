# Pilot report (2026-12-03)

The pilot is closed: **76 of 76 runs**, 783 episodes (P1: the 15 T1 configs on the pilot items; P2: the other 18 configs on 3 + 3 smoke items). Its timing, cost, pipeline and scorer-agreement results stand. **Its accuracy numbers are pilot-only** (Decision 18, Problem 4).

Generated tables: [`REPORT_TABLES.md`](REPORT_TABLES.md) (`python -m samebits.pilotreport --output-root pilot`) and [`report_data.json`](report_data.json). All paths are relative to the repository root.

## Gate

| Check | Result | Where |
|---|---|---|
| `samebits verify --deep --output-root pilot` | **PASS**: ledger (76 lines, 76 closed runs); traces, chains, canaries and manifests; every model file re-hashed (58 configs); rescoring reproduces `data/items.parquet` byte for byte (783 rows). 5 warnings: DWQ manifests marked `dropped` or `superseded`, not used here | `pilot/logs/verify_deep.log` |
| Replay audit | **30 / 30 identical** (token ids, prompt hash, sampler, stop): 16 BFCL single-turn (tool order restored) and 14 StateCarry; 20 MLX and 10 GGUF; seed 0; sampled from 603 of 2,802 traced calls. τ²-bench calls cannot be rebuilt and are not audited (Problem 3). Supplementary, BFCL multi-turn (tool order restored): **12 / 12 identical** (6 MLX, 6 GGUF; seed 1) | `pilot/replay/` |
| Scorer agreement, BFCL (gorilla's `eval_runner` run again) | **459 / 459** episodes; official category accuracy equals ours in 219 / 219 (run, category) pairs | `pilot/agreement/AGREEMENT.md` |
| Scorer agreement, τ²-bench (`evaluate_simulation`, judge-free) | **60 / 60** | same |
| Scorer agreement, StateCarry (re-derived from the trace) | **264 / 264**; every traced prompt equals the dataset's messages; the call re-parsed from the model's text equals the traced parse | same |
| StateCarry hand check (5 listed episodes) | All 5 verdicts follow the dataset's expected answer. 3 passes: the call carries the value the lookup tool returned early in the conversation (ticket 943908; payment `pay_V3oSWgM2h2kj`, 344.04; booking `8HNPV5`). 2 fails (`sc-16k-15`, two configs): the model passed the account nickname "Everyday checking" where the expected argument is the account number (Problem 6) | |
| Canaries, start and end of every run | **76 / 76 passed**, start equal to end; each of the 33 configs gave one hash across all its runs | `pilot/runs/*/run.json` |
| Runtime parity 2B (BF16 vs bf16) | G1-G4 PASS; exact match 14/15, tool choice and decision 15/15 | `results/parity/qwen35-2b-parity-report.md` |
| Runtime parity 9B (Q8_0 vs 8bit) | G1-G4 PASS; exact match 11/15, tool choice and decision 15/15; median margin at divergence 0.075 nats (near-ties) | `results/parity/qwen35-9b-parity-report.md` |
| Runtime parity 4B (BF16 vs bf16, earlier) | G1-G4 PASS; exact match 11/15, tool choice 15/15, decision 14/15 | `results/parity/qwen35-4b-parity-report.md` |
| 4B fp32-head canary (4bit-gs64 vs 4bit-gs64-fp32head) | PASS: both stable start vs end, same canary hash `6c2bac28…`, leading tokens identical 5/5, decode 94.2 vs 94.8 tok/s | `pilot/logs/canary_fp32head.json` |

Parity and the fp32-head canary are greedy and were run with the old defaults, like the rest of the pilot.

## Time

**Pilot:** 4.72 h of run time in 76 runs (model load, canaries and benchmark; pauses, downtime and the aborted attempts excluded).

**Projection for the main study** (machine hours, pilot rates x main item counts; pauses and downtime excluded):

| tier | cells | episodes | projected hours | days |
|---|---:|---:|---:|---:|
| T1 | 40 | 5,940 | 38.4 | 1.60 |
| NF | 12 | 868 | 6.4 | 0.26 |
| T2 | 16 | 2,928 | 8.8 | 0.37 |
| T3 | 18 | 3,294 | 14.7 | 0.61 |
| T4 | 2 | 366 | 1.2 | 0.05 |
| **total** | | | **69.5** | **2.90** |

How far to trust it:
- T1 and NF use each config's own pilot rates (27 BFCL, 12-15 StateCarry, 6 τ² items).
- T2, T3 and T4 configs ran only the 3 + 3 smoke items. Their rows scale the rates of T1 peers (same model and runtime) by the ratio seen on those smoke items. Treat them as rough.
- τ² time includes waiting for the Gemini API.
- If the main run keeps the cooling duty cycle (10 min frozen after at least 45 min of running), add up to about 22%.

Per-cell projection: [`REPORT_TABLES.md`](REPORT_TABLES.md).

### Per config x benchmark

Do not compare the memory column across runtimes: GGUF shows the sampled resident size of `llama-server`, which misses short spikes (and one cell has no sample), MLX mostly the allocator's own peak. Part D item 9 records the same measure for both.

Wall = `run.json` started to ended (model load, canaries and the benchmark), minus any pause of 5+ minutes between two model calls (a suspended machine; the column `pauses` counts them). `on AC` is blank when on mains power, NO when it was not. Episodes per hour counts the benchmark time only (first call to last call of each episode). Prefill tok/s = prompt tokens / `prompt_ms` (first token included); decode tok/s = decode steps / `decode_ms`. Memory = peak resident size of the model server (sampler) / MLX's own peak.

| config | bench | items | episodes | wall h | episodes/h | prefill tok/s | decode tok/s | peak mem GB | retries | pauses | on AC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen35-2b/gguf/BF16 | bfcl | 27 | 27 | 0.102 | 273.0 | 4,220 | 67.2 | 7.0 | 0 |  |  |
| qwen35-2b/gguf/BF16 | statecarry | 15 | 15 | 0.041 | 388.7 | 2,858 | 62.6 | 12.5 | 0 |  |  |
| qwen35-2b/gguf/BF16 | tau2 | 6 | 6 | 0.083 | 77.9 | 4,214 | 66.4 | 7.4 | 0 |  |  |
| qwen35-2b/gguf/IQ4_XS-imat | bfcl | 3 | 3 | 0.003 | 3,104.5 | 4,117 | 156.2 | 2.7 | 0 |  |  |
| qwen35-2b/gguf/IQ4_XS-imat | statecarry | 3 | 3 | 0.002 | 2,988.4 | 4,429 | 151.7 | – | 0 |  |  |
| qwen35-2b/gguf/Q4_K_M | bfcl | 27 | 27 | 0.076 | 363.9 | 4,129 | 146.6 | 4.7 | 0 |  |  |
| qwen35-2b/gguf/Q4_K_M | statecarry | 15 | 15 | 0.041 | 375.7 | 2,652 | 121.7 | 9.7 | 0 |  |  |
| qwen35-2b/gguf/Q4_K_M | tau2 | 6 | 6 | 0.079 | 81.0 | 4,086 | 142.3 | 5.2 | 0 |  |  |
| qwen35-2b/gguf/Q4_K_M-imat | bfcl | 3 | 3 | 0.003 | 2,834.9 | 4,013 | 153.3 | 2.6 | 0 |  |  |
| qwen35-2b/gguf/Q4_K_M-imat | statecarry | 3 | 3 | 0.002 | 2,934.0 | 4,349 | 148.9 | 2.9 | 0 |  |  |
| qwen35-2b/mlx/4bit-gs32 | bfcl | 27 | 27 | 0.066 | 423.2 | 6,120 | 158.5 | 1.7 | 0 |  |  |
| qwen35-2b/mlx/4bit-gs32 | statecarry | 15 | 15 | 0.022 | 710.8 | 5,116 | 146.7 | 1.7 | 0 |  |  |
| qwen35-2b/mlx/4bit-gs32 | tau2 | 6 | 6 | 0.064 | 102.3 | 6,709 | 161.9 | 1.7 | 0 |  |  |
| qwen35-2b/mlx/4bit-gs64 | bfcl | 27 | 27 | 0.059 | 478.7 | 6,607 | 178.4 | 1.6 | 0 |  |  |
| qwen35-2b/mlx/4bit-gs64 | statecarry | 15 | 15 | 0.022 | 708.1 | 5,070 | 155.8 | 1.6 | 0 |  |  |
| qwen35-2b/mlx/4bit-gs64 | tau2 | 6 | 6 | 0.092 | 68.5 | 6,390 | 164.5 | 1.6 | 0 |  |  |
| qwen35-2b/mlx/bf16 | bfcl | 27 | 27 | 0.079 | 356.0 | 6,530 | 68.2 | 4.1 | 0 |  |  |
| qwen35-2b/mlx/bf16 | statecarry | 15 | 15 | 0.025 | 659.6 | 5,111 | 64.5 | 4.1 | 0 |  |  |
| qwen35-2b/mlx/bf16 | tau2 | 6 | 6 | 0.073 | 89.5 | 6,673 | 67.4 | 4.1 | 0 |  |  |
| qwen35-2b/mlx/dwq-4bit-gs32 | bfcl | 3 | 3 | 0.003 | 3,517.7 | 6,519 | 173.8 | 1.7 | 0 |  |  |
| qwen35-2b/mlx/dwq-4bit-gs32 | statecarry | 3 | 3 | 0.002 | 4,314.5 | 7,053 | 169.1 | 1.7 | 0 |  |  |
| qwen35-2b/mlx/mixed_4_6 | bfcl | 3 | 3 | 0.003 | 3,793.0 | 6,520 | 181.5 | 3.0 | 0 |  |  |
| qwen35-2b/mlx/mixed_4_6 | statecarry | 3 | 3 | 0.002 | 4,353.8 | 7,053 | 176.6 | 2.6 (mlx) | 0 |  |  |
| qwen35-4b/gguf/BF16 | bfcl | 27 | 27 | 0.248 | 111.2 | 1,669 | 31.1 | 13.8 | 0 |  |  |
| qwen35-4b/gguf/BF16 | statecarry | 15 | 15 | 0.100 | 156.0 | 1,136 | 29.0 | 11.2 | 0 |  |  |
| qwen35-4b/gguf/BF16 | tau2 | 6 | 6 | 0.254 | 24.5 | 1,668 | 30.9 | 10.8 | 0 |  |  |
| qwen35-4b/gguf/IQ4_XS-imat | bfcl | 3 | 3 | 0.005 | 1,483.0 | 1,672 | 79.8 | 5.3 | 0 |  |  |
| qwen35-4b/gguf/IQ4_XS-imat | statecarry | 3 | 3 | 0.004 | 1,254.6 | 1,760 | 76.7 | 6.6 | 0 |  |  |
| qwen35-4b/gguf/Q3_K_M-imat | bfcl | 3 | 3 | 0.005 | 1,502.6 | 1,638 | 79.1 | 5.4 | 0 |  |  |
| qwen35-4b/gguf/Q3_K_M-imat | statecarry | 3 | 3 | 0.004 | 1,247.1 | 1,731 | 76.1 | 5.6 | 0 |  |  |
| qwen35-4b/gguf/Q4_K_M | bfcl | 27 | 27 | 0.176 | 156.6 | 1,578 | 72.9 | 11.0 | 0 |  |  |
| qwen35-4b/gguf/Q4_K_M | statecarry | 15 | 15 | 0.094 | 163.1 | 1,147 | 62.4 | 9.6 | 0 |  |  |
| qwen35-4b/gguf/Q4_K_M | tau2 | 6 | 6 | 0.166 | 37.6 | 1,631 | 69.3 | 12.2 | 0 |  |  |
| qwen35-4b/gguf/Q4_K_M-imat | bfcl | 3 | 3 | 0.005 | 1,371.1 | 1,645 | 78.3 | 5.9 | 0 |  |  |
| qwen35-4b/gguf/Q4_K_M-imat | statecarry | 3 | 3 | 0.004 | 1,247.0 | 1,733 | 75.4 | 6.1 | 0 |  |  |
| qwen35-4b/gguf/Q5_K_M | bfcl | 3 | 3 | 0.005 | 1,281.7 | 1,587 | 68.8 | 5.8 | 0 |  |  |
| qwen35-4b/gguf/Q5_K_M | statecarry | 3 | 3 | 0.004 | 1,173.7 | 1,680 | 66.6 | 6.7 | 0 |  |  |
| qwen35-4b/gguf/Q6_K | bfcl | 3 | 3 | 0.006 | 1,140.3 | 1,636 | 65.7 | 6.6 | 0 |  |  |
| qwen35-4b/gguf/Q6_K | statecarry | 3 | 3 | 0.005 | 1,192.3 | 1,737 | 63.7 | 6.7 | 0 |  |  |
| qwen35-4b/gguf/Q8_0 | bfcl | 3 | 3 | 0.006 | 1,120.2 | 1,706 | 54.2 | 7.6 | 0 |  |  |
| qwen35-4b/gguf/Q8_0 | statecarry | 3 | 3 | 0.005 | 1,166.0 | 1,800 | 52.8 | 8.4 | 0 |  |  |
| qwen35-4b/mlx/3bit-gs64 | bfcl | 3 | 3 | 0.004 | 1,743.3 | 2,678 | 109.3 | 2.3 | 0 |  |  |
| qwen35-4b/mlx/3bit-gs64 | statecarry | 3 | 3 | 0.003 | 1,897.2 | 2,747 | 102.1 | 2.3 | 0 |  |  |
| qwen35-4b/mlx/4bit-gs32 | bfcl | 27 | 27 | 0.127 | 217.5 | 2,543 | 80.8 | 3.0 | 0 |  |  |
| qwen35-4b/mlx/4bit-gs32 | statecarry | 15 | 15 | 0.057 | 272.3 | 1,936 | 70.0 | 3.0 | 0 |  |  |
| qwen35-4b/mlx/4bit-gs32 | tau2 | 6 | 6 | 0.152 | 40.8 | 2,643 | 79.2 | 3.0 | 0 |  |  |
| qwen35-4b/mlx/4bit-gs64 | bfcl | 27 | 27 | 0.134 | 205.3 | 2,458 | 86.4 | 3.0 | 0 |  |  |
| qwen35-4b/mlx/4bit-gs64 | statecarry | 15 | 15 | 0.057 | 270.8 | 1,919 | 74.6 | 2.8 | 0 |  |  |
| qwen35-4b/mlx/4bit-gs64 | tau2 | 6 | 6 | 0.117 | 53.8 | 2,589 | 85.4 | 2.8 | 0 |  |  |
| qwen35-4b/mlx/4bit-gs64-fp32head | bfcl | 3 | 3 | 0.004 | 1,616.4 | 1,819 | 92.5 | 2.8 | 0 |  |  |
| qwen35-4b/mlx/4bit-gs64-fp32head | statecarry | 3 | 3 | 0.003 | 1,865.5 | 2,814 | 88.8 | 2.8 | 0 |  |  |
| qwen35-4b/mlx/5bit | bfcl | 3 | 3 | 0.005 | 1,691.7 | 2,561 | 79.7 | 3.3 | 0 |  |  |
| qwen35-4b/mlx/5bit | statecarry | 3 | 3 | 0.004 | 1,714.9 | 2,662 | 75.7 | 3.3 | 0 |  |  |
| qwen35-4b/mlx/6bit | bfcl | 3 | 3 | 0.005 | 1,450.5 | 2,567 | 68.6 | 3.8 | 0 |  |  |
| qwen35-4b/mlx/6bit | statecarry | 3 | 3 | 0.004 | 1,639.0 | 2,660 | 65.2 | 3.8 | 0 |  |  |
| qwen35-4b/mlx/8bit | bfcl | 3 | 3 | 0.006 | 1,169.9 | 2,581 | 55.6 | 4.7 | 0 |  |  |
| qwen35-4b/mlx/8bit | statecarry | 3 | 3 | 0.004 | 1,566.3 | 2,742 | 53.8 | 4.7 | 0 |  |  |
| qwen35-4b/mlx/bf16 | bfcl | 27 | 27 | 0.198 | 139.8 | 2,631 | 30.7 | 7.3 | 0 |  |  |
| qwen35-4b/mlx/bf16 | statecarry | 15 | 15 | 0.062 | 259.3 | 1,968 | 28.9 | 7.8 | 0 |  |  |
| qwen35-4b/mlx/bf16 | tau2 | 6 | 6 | 0.171 | 36.9 | 2,635 | 30.4 | 8.1 | 0 |  |  |
| qwen35-4b/mlx/dwq-4bit-gs32 | bfcl | 3 | 3 | 0.005 | 1,547.4 | 2,661 | 86.8 | 3.0 | 0 |  |  |
| qwen35-4b/mlx/dwq-4bit-gs32 | statecarry | 3 | 3 | 0.004 | 1,694.6 | 2,569 | 79.6 | 3.0 | 0 |  |  |
| qwen35-4b/mlx/mixed_4_6 | bfcl | 3 | 3 | 0.004 | 1,800.0 | 2,575 | 89.4 | 2.9 | 0 |  |  |
| qwen35-4b/mlx/mixed_4_6 | statecarry | 3 | 3 | 0.003 | 1,864.7 | 2,835 | 86.9 | 2.9 | 0 |  |  |
| qwen35-4b/mlx/mxfp4 | bfcl | 3 | 3 | 0.004 | 1,961.7 | 2,560 | 92.5 | 2.7 | 0 |  |  |
| qwen35-4b/mlx/mxfp4 | statecarry | 3 | 3 | 0.003 | 1,801.5 | 2,686 | 88.7 | 2.7 | 0 |  |  |
| qwen35-9b/gguf/Q4_K_M | bfcl | 27 | 27 | 0.264 | 103.8 | 942 | 43.5 | 12.5 | 0 |  |  |
| qwen35-9b/gguf/Q4_K_M | statecarry | 12 | 12 | 0.064 | 197.3 | 864 | 43.0 | 9.3 | 0 |  |  |
| qwen35-9b/gguf/Q8_0 | bfcl | 27 | 27 | 0.316 | 87.1 | 957 | 30.0 | 11.6 | 0 |  |  |
| qwen35-9b/gguf/Q8_0 | statecarry | 12 | 12 | 0.062 | 206.9 | 938 | 29.0 | 12.5 | 1 |  |  |
| qwen35-9b/mlx/4bit-gs32 | bfcl | 27 | 27 | 0.222 | 124.1 | 1,393 | 49.0 | 5.8 | 0 |  |  |
| qwen35-9b/mlx/4bit-gs32 | statecarry | 12 | 12 | 0.041 | 318.1 | 1,425 | 47.4 | 5.8 | 0 |  |  |
| qwen35-9b/mlx/4bit-gs64 | bfcl | 27 | 27 | 0.212 | 129.5 | 1,400 | 53.5 | 5.3 | 0 |  |  |
| qwen35-9b/mlx/4bit-gs64 | statecarry | 12 | 12 | 0.043 | 296.1 | 1,311 | 50.6 | 5.3 | 0 |  |  |
| qwen35-9b/mlx/8bit | bfcl | 27 | 27 | 0.262 | 105.2 | 1,158 | 30.6 | 4.5 | 0 |  |  |
| qwen35-9b/mlx/8bit | statecarry | 12 | 12 | 0.056 | 232.3 | 1,058 | 29.5 | 6.2 | 0 |  |  |

## Gemini (the τ² user simulator)

| | |
|---|---|
| τ² episodes | 60 |
| simulator calls | 656: 599 real, 57 from the cache (hit rate 8.7%) |
| spent in the pilot | **$0.7505** ($0.0125 per episode); cumulative over every phase $0.7725; pilot cap $2.00 |
| per episode, by domain | airline $0.0024, retail $0.0021, telecom $0.0330 |
| main study, 720 episodes (240 per domain) | **about $9.01** projected ($9.38 with no cache hits); telecom is about $7.92 of it |

The main phase has **no cap set** (`configs/api_budget.yaml`), so it needs the user's OK before the main run. The replay audit and everything after the pilot runs made no Gemini calls.

## Context window

| bench | largest prompt | where | plus max_tokens 2048 | server window of that run |
|---|---:|---|---:|---:|
| BFCL | 13,718 | 4B mlx 4bit-gs64, `multi_turn_long_context_177` turn 8 | 15,766 | 69,632 |
| τ²-bench | 24,791 | 2B mlx 4bit-gs64, a telecom task, turn 28 | 26,839 | 69,632 |
| StateCarry (64k bucket) | 62,887 | 2B and 4B, `sc-64k-08` | 64,935 | 69,632 |

- **65,536 is large enough for BFCL and τ²-bench** (Decision 15): the longest prompt plus max_tokens uses 41% of it. The pilot has about 10% of the main items, so a longer main item is possible.
- StateCarry's 64k bucket would leave only 601 tokens in a 65,536 window. The runner already gives those configs 69,632.

## Reference score per category (early warning only, pilot-only)

Both references of a size pooled; 4-6 episodes per category, so these are not estimates (Decision 11).

| bench | category | model | n | success | warning |
|---|---|---|---:|---:|---|
| bfcl | irrelevance | qwen35-2b | 6 | 100% | above 95% |
| bfcl | irrelevance | qwen35-4b | 6 | 100% | above 95% |
| bfcl | irrelevance | qwen35-9b | 6 | 100% | above 95% |
| bfcl | live_irrelevance | qwen35-2b | 6 | 67% |  |
| bfcl | live_irrelevance | qwen35-4b | 6 | 67% |  |
| bfcl | live_irrelevance | qwen35-9b | 6 | 50% |  |
| bfcl | live_multiple | qwen35-2b | 6 | 67% |  |
| bfcl | live_multiple | qwen35-4b | 6 | 67% |  |
| bfcl | live_multiple | qwen35-9b | 6 | 67% |  |
| bfcl | live_parallel | qwen35-2b | 4 | 25% |  |
| bfcl | live_parallel | qwen35-4b | 4 | 75% |  |
| bfcl | live_parallel | qwen35-9b | 4 | 100% | above 95% |
| bfcl | live_parallel_multiple | qwen35-2b | 6 | 33% |  |
| bfcl | live_parallel_multiple | qwen35-4b | 6 | 67% |  |
| bfcl | live_parallel_multiple | qwen35-9b | 6 | 100% | above 95% |
| bfcl | live_relevance | qwen35-2b | 4 | 100% | above 95% |
| bfcl | live_relevance | qwen35-4b | 4 | 100% | above 95% |
| bfcl | live_relevance | qwen35-9b | 4 | 100% | above 95% |
| bfcl | live_simple | qwen35-2b | 6 | 100% | above 95% |
| bfcl | live_simple | qwen35-4b | 6 | 50% |  |
| bfcl | live_simple | qwen35-9b | 6 | 100% | above 95% |
| bfcl | multi_turn_base | qwen35-2b | 4 | 25% |  |
| bfcl | multi_turn_base | qwen35-4b | 4 | 75% |  |
| bfcl | multi_turn_base | qwen35-9b | 4 | 50% |  |
| bfcl | multi_turn_long_context | qwen35-2b | 4 | 0% | below 10% |
| bfcl | multi_turn_long_context | qwen35-4b | 4 | 50% |  |
| bfcl | multi_turn_long_context | qwen35-9b | 4 | 75% |  |
| bfcl | multi_turn_miss_func | qwen35-2b | 4 | 0% | below 10% |
| bfcl | multi_turn_miss_func | qwen35-4b | 4 | 25% |  |
| bfcl | multi_turn_miss_func | qwen35-9b | 4 | 25% |  |
| bfcl | multi_turn_miss_param | qwen35-2b | 4 | 50% |  |
| bfcl | multi_turn_miss_param | qwen35-4b | 4 | 75% |  |
| bfcl | multi_turn_miss_param | qwen35-9b | 4 | 50% |  |
| statecarry | 16k | qwen35-2b | 6 | 100% | above 95% |
| statecarry | 16k | qwen35-4b | 6 | 67% |  |
| statecarry | 16k | qwen35-9b | 6 | 83% |  |
| statecarry | 32k | qwen35-2b | 6 | 100% | above 95% |
| statecarry | 32k | qwen35-4b | 6 | 100% | above 95% |
| statecarry | 32k | qwen35-9b | 6 | 100% | above 95% |
| statecarry | 4k | qwen35-2b | 6 | 100% | above 95% |
| statecarry | 4k | qwen35-4b | 6 | 100% | above 95% |
| statecarry | 4k | qwen35-9b | 6 | 100% | above 95% |
| statecarry | 64k | qwen35-2b | 6 | 100% | above 95% |
| statecarry | 64k | qwen35-4b | 6 | 67% |  |
| statecarry | 8k | qwen35-2b | 6 | 100% | above 95% |
| statecarry | 8k | qwen35-4b | 6 | 100% | above 95% |
| statecarry | 8k | qwen35-9b | 6 | 100% | above 95% |
| tau2 | airline | qwen35-2b | 4 | 100% | above 95% |
| tau2 | airline | qwen35-4b | 4 | 100% | above 95% |
| tau2 | retail | qwen35-2b | 4 | 0% | below 10% |
| tau2 | retail | qwen35-4b | 4 | 25% |  |
| tau2 | telecom | qwen35-2b | 4 | 100% | above 95% |
| tau2 | telecom | qwen35-4b | 4 | 100% | above 95% |

## Problems

### 1. The batch aborted once (exit 3)

- **What:** at 2026-12-02 19:24 UTC (00:54 IST, 3 December) `qwen35-9b/gguf/Q8_0` StateCarry failed 3 times with an infrastructure failure (adapter exit 75), and the batch stopped as designed.
- **Cause** (established by the master session after the abort): `llama-server` was quit by hand from Activity Monitor four times. The clicks at 00:53:49.824, 00:53:59.294, 00:54:12.136 and 00:54:34.443 IST match the server exits at 00:53:49.824, 00:53:59.55, 00:54:12.137 and 00:54:34.443. No jetsam event, no crash report; free memory was 17-36%.
- **What the evidence did not show:** `_llama-server.log` is empty because `serve_llamacpp.sh` passes `--log-disable`, and the retry reason does not carry the server's exit code or signal. Part D item 10 fixes both.
- **Recovery:** the run was resumed on 2026-12-03 05:44:57 UTC with the same command and spec, after checking that all 31 closed runs recorded the current code identity. The three failed attempts are kept in `runs/20261202T192335-…/attempts/1-3`; their `run.json` files were not edited. The resumed run closed.
- The downtime is in no time figure above.

### 2. Retries, pauses, power

- **Retries:** only that one cell (3 failed attempts, then the resumed one). No other run of the 76 had an infrastructure failure.
- **Cooling pauses** (the runner frozen with SIGSTOP at a run boundary; `pilot/health/pauses.jsonl`), UTC: 2 Dec 16:32:59-16:42:59, 17:38:28-18:00:10 (extended at the user's request), 18:17:50-18:27:50, 18:44:12-18:54:12; 3 Dec 06:40:52-06:50:52. Total 61.7 min. None falls inside any run's started-to-ended window.
- **Duty-cycle change:** it first paused after every 5 closed runs, which fired too often on small cells. It was changed to time-based: 10 min frozen after at least 45 min of running.
- **Power:** all 76 runs were on mains power, low-power mode off.
- **Same code:** all 76 runs record one code identity (tree sha256 `a5a4cf85…6391c2ad` over `src/` and `configs/`).

### 3. Replay: BFCL and τ² prompts cannot be rebuilt from a `trace/1`

The trace is canonical JSON (keys sorted), but the Qwen chat template prints every tool schema in its key order. So a call whose tools were not written in sorted order renders to another prompt when re-sent from the trace. Calls that cannot be rebuilt exactly are **neither passes nor mismatches**: they are not sampled.

Counts over every traced call of the pilot (each prompt rendered again with the checkpoint's own tokenizer):

| runtime and kind | traced calls | rebuilt from the trace alone | only after restoring the tool order | cannot be rebuilt |
|---|---:|---:|---:|---:|
| gguf bfcl-multi-turn | 587 | 0 | 587 | 0 |
| gguf bfcl-single-turn | 138 | 0 | 138 | 0 |
| gguf statecarry | 108 | 108 | 0 | 0 |
| gguf tau2 | 284 | 0 | 0 | 284 |
| mlx bfcl-multi-turn | 893 | 0 | 893 | 0 |
| mlx bfcl-single-turn | 201 | 0 | 201 | 0 |
| mlx statecarry | 156 | 156 | 0 | 0 |
| mlx tau2 | 435 | 0 | 0 | 435 |

- **StateCarry:** 264 of 264 rebuild from the trace alone.
- **BFCL:** 0 of 1,819 rebuild from the trace alone; 1,819 rebuild exactly once the tools get their original key order from BFCL's own loader (`staging/mechanism/recover_bfcl.py` writes `pilot/replay/bfcl_tool_order.json`; every rebuilt prompt is checked against `prompt_sha256`).
- **τ²-bench:** 719 of 719 cannot be rebuilt. The replay audit therefore says nothing about τ² calls.
- Total unrebuildable: **719 of 2,802**.

The fix is part D item 8 (the trace also records the tools exactly as sent); the full replay gate across all three benchmarks is then run on `pilot-recheck/`.

### 4. Sampler order and stop set (Decision 18)

The pre-freeze fairness audit found that the two runtimes' default sampler orders differ (llama.cpp: top-k, top-p, min-p, temperature; mlx-lm: top-p on the full vocabulary, top-k, temperature), and that llama.cpp always stops on three tokens MLX did not. Greedy parity could not show either. The pilot ran with the old defaults, so **its accuracy numbers are pilot-only** and the main run will not reproduce pilot items token for token. Part D fixes both.

### 5. Defects fixed on the way

| Defect | Fix |
|---|---|
| Three tests depended on whether the DWQ files had been built | made hermetic |
| `ctx-report` computed headroom from the window of one run and the longest prompt of another | computed per run |
| The parity report headed every comparison "BF16 vs bf16", also the 9B's Q8_0 vs 8bit | the heading names the pair compared |
| τ² saved no trajectory an official re-evaluation could read | the adapter also saves each `SimulationRun` under `runs/<run_id>/tau2_sims/` (additive; in place for every pilot run) |
| The first 9B parity run was killed by a 10-minute tool limit, and a later one spanned a machine sleep | rerun in the background; the clean rerun is the one reported |
| `samebits replay` could not tell a rebuildable call from an unrebuildable one (after the last pilot run) | prompts are re-rendered and compared with `prompt_sha256` before sampling; `--tool-order`, `--sample-from` |
| A dry-run test read the real pilot root; an MLX timing test failed on timer overshoot of about 5 ms per sleep (after the last pilot run) | empty temporary root; longer scripted delays, assertions unchanged |

The pilot's context table now says that its last column is the room left in a 65,536 window, not in the server's window.

### 6. StateCarry: one tool's argument is ambiguous

`transfer_funds` declares `to_account` as a plain string with no description, and the final request names the account by its nickname. Of the pilot's 16 StateCarry failures (in 264 episodes), **all 16 are on `transfer_funds`**: in 15 the model passes the nickname from the request, with the right amount, instead of the account number the lookup returned; in 1 it makes no call and asks for the source account. The other three tools failed 0 times in 176 episodes. The scoring does what the dataset says; whether the nickname should count as wrong is a design question.

### 7. The dry run's Gemini estimate was too low

`configs/pilot.yaml` calls $0.0073 per τ² episode an upper bound; it is the mean of the 3-task smoke test, one task per domain (`configs/benchmarks.yaml` `measured_cost`). The pilot measured $0.0125, because telecom cost $0.033 an episode. The pilot's dry run said at most $0.44; it cost $0.75.

## Decisions needed

1. **StateCarry `to_account`** (Problem 6), before the main run: keep as is; or describe the argument as the account number (a new dataset version, since the tool schema is part of every prompt); or accept the nickname in scoring.
2. **Gemini cap for the main phase** (about $9 projected): the user's OK.
3. **Cooling duty cycle in the main run:** 69.5 machine hours without it, up to about 85 with it.

## Site

`cd site && npm run export:pilot && npm run check:data:pilot && npm run build` all pass: 76 runs, 783 item rows and 58 manifests exported and checked against CONTRACTS §3-§7; type check and the 11 node tests pass. The built pages were not looked at in a browser. `site/public/data` now holds the pilot export.
