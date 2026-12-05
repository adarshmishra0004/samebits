# Cross-runtime sampler check: `qwen35-4b/gguf/BF16` vs `qwen35-4b/mlx/bf16`

Sampler {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'min_p': 0.0}; MLX logprobs are mlx.core.bfloat16; tolerances: A 0.0001, B 0.05.

## First generated token (the brief's table)

| prompt | kept llama / MLX | A: our chain on llama's logits (same set, max dp) | B: same set | B: tie / non-tie tokens | B: max dp | max dlogprob, top 20 | B |
|---|---|---|---|---|---|---|---|
| canary:arith | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.25 | pass |
| canary:tool-weather | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.18 | pass |
| canary:no-tool-needed | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.14 | pass |
| canary:tool-result-followup | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.16 | pass |
| canary:countdown | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.22 | pass |
| tool:call_flights_typed | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.41 | pass |
| tool:call_event_nested | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.69 | pass |
| tool:call_sql | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.53 | pass |
| tool:mt_after_result | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.15 | pass |
| tool:mt_tool_error | 1 / 1 | yes, 0 | yes | 0 / 0 | 0 | 0.16 | pass |

## Summary: first_token

- positions: 10
- with_more_than_one_kept: 0
- A_pass: 10
- A_max_dp: 0.0
- B_same_set: 10
- B_differs_only_at_ties: 0
- B_differs_not_at_a_tie: 0
- B_max_dp_where_sets_equal: 0.0
- B_median_dp_where_sets_equal: 0.0
- B_over_tolerance_where_sets_equal: 0
- B_pass: 10
- max_dlogprob_top20: 0.6853189468383789
- mean_dlogprob_top20: 0.1330318469798658

## Summary: all_positions

- positions: 235
- with_more_than_one_kept: 10
- A_pass: 235
- A_max_dp: 6.372704852708466e-07
- B_same_set: 231
- B_differs_only_at_ties: 0
- B_differs_not_at_a_tie: 4
- B_max_dp_where_sets_equal: 0.03489996187867356
- B_median_dp_where_sets_equal: 0.0
- B_over_tolerance_where_sets_equal: 0
- B_pass: 231
- max_dlogprob_top20: 5.1511688232421875
- mean_dlogprob_top20: 0.10705339498917293

## Positions that fail check B (4)

| prompt | position | kept llama / MLX | non-tie tokens | max dp | nearest cumulative mass to top_p (llama) | max dlogprob |
|---|---|---|---|---|---|---|
| canary:no-tool-needed | 2 | 2 / 3 | 1 | 0.09 | 0.0091 | 0.28 |
| canary:tool-result-followup | 1 | 2 / 1 | 1 | 0.2 | 0.003 | 0.16 |
| tool:call_sql | 21 | 1 / 2 | 1 | 0.22 | 0.0027 | 0.2 |
| tool:call_sql | 27 | 1 / 2 | 1 | 0.22 | 0.0008 | 0.16 |

## Memory (bytes)

```
{
 "gguf_file_bytes": 8665617664,
 "mlx_weight_bytes": 8411559671,
 "llama_mmap_after_load": {
  "ri_lifetime_max_phys_footprint": 767630800,
  "ri_phys_footprint": 767630800,
  "ri_resident_size": 9341632512,
  "ri_wired_size": 0
 },
 "llama_mmap_after_work": {
  "ri_lifetime_max_phys_footprint": 1343741824,
  "ri_phys_footprint": 1343741824,
  "ri_resident_size": 9918562304,
  "ri_wired_size": 0
 },
 "llama_nommap_after_load": {
  "ri_lifetime_max_phys_footprint": 10473005288,
  "ri_phys_footprint": 10473005288,
  "ri_resident_size": 10370826240,
  "ri_wired_size": 0
 },
 "llama_nommap_after_work": {
  "ri_lifetime_max_phys_footprint": 11045757592,
  "ri_phys_footprint": 11045692056,
  "ri_resident_size": 10782703616,
  "ri_wired_size": 0
 },
 "nommap_same_probabilities": "20/20",
 "mlx_process_after_work": {
  "ri_lifetime_max_phys_footprint": 10493926984
 }
}
```
