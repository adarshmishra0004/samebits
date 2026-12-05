# StateCarry version 2: development scores

Development set `statecarry-v2-dev.json`, sha256 `634c8d5c31d4ddba33fc82c9805b9e1555effa623b585f5977d38c2ab89617f0`: 60 tasks, seed 0, none used in the study. Run by the six references only. The rule is PREREGISTRATION Decision 19; this file is written by `python -m samebits.bench.statecarry2 levels`.

## Score by size and level

Both references of a size and both context lengths: 24 episodes a cell.

| size | L1 | L2 | L3 | L4 | L5 |
|---|---|---|---|---|---|
| 2B | 24/24 (100.0%) | 4/24 (16.7%) | 6/24 (25.0%) | 1/24 (4.2%) | 0/24 (0.0%) |
| 4B | 24/24 (100.0%) | 23/24 (95.8%) | 16/24 (66.7%) | 7/24 (29.2%) | 0/24 (0.0%) |
| 9B | 24/24 (100.0%) | 24/24 (100.0%) | 19/24 (79.2%) | 11/24 (45.8%) | 0/24 (0.0%) |

## The rule

A triple qualifies if every size's mean is between 15.0% and 90.0%; the one closest to 60.0% over the three sizes wins, a tie going to the easier one.

| levels | 2B | 4B | 9B | mean of sizes | distance from 60.0% | qualifies |
|---|---|---|---|---|---|---|
| 1-2-3 | 47.2% | 87.5% | 93.1% | 75.9% | 15.9% | no |
| 2-3-4 | 15.3% | 63.9% | 75.0% | 51.4% | 8.6% | yes |
| 3-4-5 | 9.7% | 31.9% | 41.7% | 27.8% | 32.2% | no |

**Chosen: levels 2-3-4.**

## By config and level (descriptive)

| config | L1 | L2 | L3 | L4 | L5 | all |
|---|---|---|---|---|---|---|
| `qwen35-2b/gguf/BF16` | 12/12 | 2/12 | 5/12 | 1/12 | 0/12 | 20/60 |
| `qwen35-2b/mlx/bf16` | 12/12 | 2/12 | 1/12 | 0/12 | 0/12 | 15/60 |
| `qwen35-4b/gguf/BF16` | 12/12 | 12/12 | 8/12 | 4/12 | 0/12 | 36/60 |
| `qwen35-4b/mlx/bf16` | 12/12 | 11/12 | 8/12 | 3/12 | 0/12 | 34/60 |
| `qwen35-9b/gguf/Q8_0` | 12/12 | 12/12 | 10/12 | 5/12 | 0/12 | 39/60 |
| `qwen35-9b/mlx/8bit` | 12/12 | 12/12 | 9/12 | 6/12 | 0/12 | 39/60 |

## By size and context length (descriptive)

| size | 32k | 8k |
|---|---|---|
| 2B | 16/60 | 19/60 |
| 4B | 33/60 | 37/60 |
| 9B | 35/60 | 43/60 |
