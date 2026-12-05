# Runtime parity: `qwen35-4b/gguf/BF16` vs `qwen35-4b/mlx/bf16`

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
| exact_match_rate | 0.7333 |
| tool_choice_agreement_rate | 1.0000 |
| decision_agreement_rate | 0.9333 |
| median_first_div | 17.0000 |
| shared_prefix_tokens | 705 |
| abs_dlogprob_mean | 0.0120 |
| abs_dlogprob_p95 | 0.0621 |
| abs_dlogprob_max | 0.1654 |
| top_k_jaccard_mean | 0.9645 |
| margin_at_divergence_median | 0.0417 |
| margin_at_divergence_max | 0.0941 |

## Per fixture

| Fixture | Category | Exact | First div | Margin@div (A/B) | Same decision | Calls A | Calls B | tok/s A | tok/s B |
|---|---|---|---|---|---|---|---|---|---|
| ask_missing_date | should_clarify | yes | n/a | n/a / n/a | yes | - | - | 30.5 | 30.5 |
| call_event_nested | should_call | yes | n/a | n/a / n/a | yes | create_event | create_event | 30.4 | 30.7 |
| call_flights_typed | should_call | yes | n/a | n/a / n/a | yes | search_flights | search_flights | 29.9 | 30.7 |
| call_parallel | should_call | yes | n/a | n/a / n/a | yes | get_weather,get_weather | get_weather,get_weather | 30.0 | 30.6 |
| call_sql | should_call | yes | n/a | n/a / n/a | yes | run_sql | run_sql | 30.3 | 30.6 |
| call_weather | should_call | yes | n/a | n/a / n/a | yes | get_weather | get_weather | 30.3 | 29.0 |
| long_lookup | long_context | yes | n/a | n/a / n/a | yes | - | - | 27.1 | 30.0 |
| mt_after_result | multi_turn | no | 16 | 0.000 / 0.000 | yes | - | - | 30.2 | 30.3 |
| mt_chain | multi_turn | no | 18 | 0.094 / 0.000 | **no** | create_event | create_event | 30.8 | 30.6 |
| mt_tool_error | multi_turn | yes | n/a | n/a / n/a | yes | get_weather | get_weather | 30.8 | 30.4 |
| nocall_capability | should_not_call | yes | n/a | n/a / n/a | yes | - | - | 30.1 | 30.6 |
| nocall_chitchat | should_not_call | yes | n/a | n/a / n/a | yes | - | - | 30.4 | 30.5 |
| nocall_math | should_not_call | yes | n/a | n/a / n/a | yes | - | - | 30.2 | 29.9 |
| plain_code | no_tools | no | 4 | 0.024 / 0.000 | yes | - | - | 31.2 | 30.8 |
| plain_no_tools | no_tools | no | 132 | 0.059 / 0.000 | yes | - | - | 29.7 | 30.8 |

Margin@div = top-1 minus top-2 logprob (nats) at the first diverging token. Small margins mean the
runtimes split on a near-tie (expected numerical noise); large margins would point to a real bug.
Same decision = same tool calls with identical arguments (or both answered in text).
