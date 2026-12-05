# Agreement with the official scorers: AGREES

783 episodes. For each: our `success` (results.jsonl and items.parquet) against the official verdict derived again from the saved outputs.

| benchmark | episodes | agree | disagree | no official verdict | items.parquet differs |
|---|---:|---:|---:|---:|---:|
| bfcl | 459 | 459 | 0 | 0 | 0 |
| statecarry | 264 | 264 | 0 | 0 | 0 |
| tau2 | 60 | 60 | 0 | 0 | 0 |

How the official verdict is derived: BFCL = gorilla's `eval_runner` run again over a copy of the result tree; tau2 = `evaluate_simulation` on the saved trajectory, judge-free (substring COMMUNICATE, NL assertions out of the basis); StateCarry = re-derived from the trace against the generator's `expected` (no third-party scorer exists).

BFCL category accuracy: official header `accuracy` equals our share of successes in 219 of 219 (run, category) pairs.

StateCarry: every traced prompt equals the dataset's messages: True; the call re-parsed from the model's text equals the traced parse: True.

## StateCarry, listed for a check by hand

- `statecarry:sc-16k-15:s0` (qwen35-4b/gguf/BF16): expected `{"arguments": {"amount": 1000, "to_account": "9295747232"}, "name": "transfer_funds"}`, the model called `[{"arguments": {"amount": 1000, "to_account": "Everyday checking"}, "name": "transfer_funds"}]`; ours = False, re-derived = False
- `statecarry:sc-16k-15:s0` (qwen35-2b/mlx/4bit-gs64): expected `{"arguments": {"amount": 1000, "to_account": "9295747232"}, "name": "transfer_funds"}`, the model called `[{"arguments": {"amount": 1000, "to_account": "Everyday checking"}, "name": "transfer_funds"}]`; ours = False, re-derived = False
- `statecarry:sc-32k-06:s0` (qwen35-9b/mlx/4bit-gs32): expected `{"arguments": {"ticket_id": 943908}, "name": "close_ticket"}`, the model called `[{"arguments": {"ticket_id": 943908}, "name": "close_ticket"}]`; ours = True, re-derived = True
- `statecarry:sc-16k-13:s0` (qwen35-9b/mlx/4bit-gs64): expected `{"arguments": {"amount": 344.04, "payment_id": "pay_V3oSWgM2h2kj"}, "name": "issue_refund"}`, the model called `[{"arguments": {"amount": 344.04, "payment_id": "pay_V3oSWgM2h2kj"}, "name": "issue_refund"}]`; ours = True, re-derived = True
- `statecarry:sc-32k-28:s0` (qwen35-9b/gguf/Q4_K_M): expected `{"arguments": {"booking_code": "8HNPV5"}, "name": "cancel_booking"}`, the model called `[{"arguments": {"booking_code": "8HNPV5"}, "name": "cancel_booking"}]`; ours = True, re-derived = True

