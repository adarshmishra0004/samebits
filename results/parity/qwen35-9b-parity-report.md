# Runtime parity: `qwen35-9b/gguf/Q8_0` vs `qwen35-9b/mlx/8bit`

## Hard gates

| Gate | Result | Detail |
|---|---|---|
| G1_tokenizer_parity | PASS |  |
| G2_prompt_accounting | PASS |  |
| G3_same_prompts | PASS |  |
| G4_self_determinism | PASS |  |

## Agreement (greedy, Q8_0 vs 8bit)

| Metric | Value |
|---|---|
| n_fixtures | 15 |
| exact_match_rate | 0.7333 |
| tool_choice_agreement_rate | 1.0000 |
| decision_agreement_rate | 1.0000 |
| median_first_div | 5.0000 |
| shared_prefix_tokens | 811 |
| abs_dlogprob_mean | 0.0072 |
| abs_dlogprob_p95 | 0.0522 |
| abs_dlogprob_max | 0.1241 |
| top_k_jaccard_mean | 0.9533 |
| margin_at_divergence_median | 0.0753 |
| margin_at_divergence_max | 0.1421 |

## Per fixture

| Fixture | Category | Exact | First div | Margin@div (A/B) | Same decision | Calls A | Calls B | tok/s A | tok/s B |
|---|---|---|---|---|---|---|---|---|---|
| ask_missing_date | should_clarify | yes | n/a | n/a / n/a | yes | - | - | 30.7 | 30.8 |
| call_event_nested | should_call | yes | n/a | n/a / n/a | yes | create_event | create_event | 30.6 | 31.3 |
| call_flights_typed | should_call | yes | n/a | n/a / n/a | yes | search_flights | search_flights | 30.4 | 31.1 |
| call_parallel | should_call | yes | n/a | n/a / n/a | yes | get_weather,get_weather | get_weather,get_weather | 30.7 | 31.2 |
| call_sql | should_call | yes | n/a | n/a / n/a | yes | run_sql | run_sql | 30.7 | 31.3 |
| call_weather | should_call | yes | n/a | n/a / n/a | yes | get_weather | get_weather | 30.7 | 30.7 |
| long_lookup | long_context | yes | n/a | n/a / n/a | yes | - | - | 30.3 | 30.4 |
| mt_after_result | multi_turn | yes | n/a | n/a / n/a | yes | - | - | 30.6 | 30.9 |
| mt_chain | multi_turn | yes | n/a | n/a / n/a | yes | create_event | create_event | 30.7 | 31.3 |
| mt_tool_error | multi_turn | no | 2 | 0.018 / 0.125 | yes | - | - | 30.3 | 30.9 |
| nocall_capability | should_not_call | no | 1 | 0.119 / 0.125 | yes | - | - | 30.7 | 31.2 |
| nocall_chitchat | should_not_call | no | 8 | 0.032 / 0.000 | yes | - | - | 30.7 | 31.2 |
| nocall_math | should_not_call | yes | n/a | n/a / n/a | yes | - | - | 30.7 | 30.4 |
| plain_code | no_tools | yes | n/a | n/a / n/a | yes | - | - | 30.8 | 31.5 |
| plain_no_tools | no_tools | no | 36 | 0.142 / 0.000 | yes | - | - | 30.7 | 31.4 |

Margin@div = top-1 minus top-2 logprob (nats) at the first diverging token. Small margins mean the
runtimes split on a near-tie (expected numerical noise); large margins would point to a real bug.
Same decision = same tool calls with identical arguments (or both answered in text).
