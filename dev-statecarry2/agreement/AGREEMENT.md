# Agreement with the official scorers: AGREES

360 episodes. For each: our `success` (results.jsonl and items.parquet) against the official verdict derived again from the saved outputs.

| benchmark | episodes | agree | disagree | no official verdict | items.parquet differs |
|---|---:|---:|---:|---:|---:|
| statecarry | 360 | 360 | 0 | 0 | 0 |

How the official verdict is derived: BFCL = gorilla's `eval_runner` run again over a copy of the result tree; tau2 = `evaluate_simulation` on the saved trajectory, judge-free (substring COMMUNICATE, NL assertions out of the basis); StateCarry = re-derived from the trace against the generator's `expected` (no third-party scorer exists).

StateCarry: every traced prompt equals the dataset's messages: True; the call re-parsed from the model's text equals the traced parse: True.

## StateCarry, listed for a check by hand

- `statecarry:sc2dev-32k-L5-2:s0` (qwen35-9b/gguf/Q8_0): expected `{"arguments": {"booking_code": "25KGGB", "departure_date": "2026-11-14", "seat": "35A"}, "name": "check_in"}`, the model called `[{"arguments": {"booking_code": "SGV8EV", "departure_date": "2026-11-23", "seat": "35A"}, "name": "check_in"}]`; ours = False, re-derived = False
- `statecarry:sc2dev-32k-L3-0:s0` (qwen35-9b/gguf/Q8_0): expected `{"arguments": {"asset_tag": "AT-DBDZY", "assignee_id": "AGT-6560", "ticket_id": 811784}, "name": "escalate_ticket"}`, the model called `[{"arguments": {"asset_tag": "AT-DBDZY", "assignee_id": "AGT-6560", "ticket_id": 811784}, "name": "escalate_ticket"}]`; ours = True, re-derived = True
- `statecarry:sc2dev-8k-L2-5:s0` (qwen35-9b/mlx/8bit): expected `{"arguments": {"account_number": "8080471694", "amount": 35.49, "payment_reference": "REF-DNUVWB9"}, "name": "run_standing_payment"}`, the model called `[{"arguments": {"account_number": "8080471694", "amount": 35.49, "payment_reference": "REF-DNUVWB9"}, "name": "run_standing_payment"}]`; ours = True, re-derived = True

