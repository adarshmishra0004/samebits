# Runtime parity: `qwen35-2b/gguf/BF16` vs `qwen35-2b/mlx/bf16`

## Hard gates

| Gate | Result | Detail |
|---|---|---|
| G1_tokenizer_parity | PASS |  |
| G2_prompt_accounting | PASS |  |
| G3_same_prompts | PASS |  |
| G4_self_determinism | PASS |  |

## Agreement (greedy, BF16 vs bf16)

| Metric | Value |
|---|---|
| n_fixtures | 15 |
| exact_match_rate | 0.9333 |
| tool_choice_agreement_rate | 1.0000 |
| decision_agreement_rate | 1.0000 |
| median_first_div | 94 |
| shared_prefix_tokens | 990 |
| abs_dlogprob_mean | 0.0096 |
| abs_dlogprob_p95 | 0.0575 |
| abs_dlogprob_max | 0.1021 |
| top_k_jaccard_mean | 0.9710 |
| margin_at_divergence_median | 0.0514 |
| margin_at_divergence_max | 0.0514 |

## Per fixture

| Fixture | Category | Exact | First div | Margin@div (A/B) | Same decision | Calls A | Calls B | tok/s A | tok/s B |
|---|---|---|---|---|---|---|---|---|---|
| ask_missing_date | should_clarify | yes | n/a | n/a / n/a | yes | search_flights | search_flights | 63.3 | 63.6 |
| call_event_nested | should_call | yes | n/a | n/a / n/a | yes | create_event | create_event | 64.3 | 64.3 |
| call_flights_typed | should_call | yes | n/a | n/a / n/a | yes | search_flights | search_flights | 64.1 | 64.2 |
| call_parallel | should_call | yes | n/a | n/a / n/a | yes | get_weather,get_weather | get_weather,get_weather | 62.6 | 65.0 |
| call_sql | should_call | yes | n/a | n/a / n/a | yes | run_sql | run_sql | 63.2 | 64.5 |
| call_weather | should_call | yes | n/a | n/a / n/a | yes | get_weather | get_weather | 62.6 | 63.5 |
| long_lookup | long_context | yes | n/a | n/a / n/a | yes | - | - | 41.9 | 59.6 |
| mt_after_result | multi_turn | yes | n/a | n/a / n/a | yes | - | - | 63.6 | 64.2 |
| mt_chain | multi_turn | yes | n/a | n/a / n/a | yes | create_event | create_event | 63.0 | 64.6 |
| mt_tool_error | multi_turn | yes | n/a | n/a / n/a | yes | get_weather | get_weather | 61.7 | 64.2 |
| nocall_capability | should_not_call | yes | n/a | n/a / n/a | yes | - | - | 64.0 | 63.8 |
| nocall_chitchat | should_not_call | yes | n/a | n/a / n/a | yes | - | - | 64.1 | 64.0 |
| nocall_math | should_not_call | yes | n/a | n/a / n/a | yes | - | - | 64.1 | 61.8 |
| plain_code | no_tools | yes | n/a | n/a / n/a | yes | - | - | 61.6 | 66.0 |
| plain_no_tools | no_tools | no | 94 | 0.051 / 0.000 | yes | - | - | 63.5 | 65.8 |

Margin@div = top-1 minus top-2 logprob (nats) at the first diverging token. Small margins mean the
runtimes split on a near-tie (expected numerical noise); large margins would point to a real bug.
Same decision = same tool calls with identical arguments (or both answered in text).
