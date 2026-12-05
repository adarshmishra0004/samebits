# Agreement with the official scorers: AGREES

28 episodes. For each: our `success` (results.jsonl and items.parquet) against the official verdict derived again from the saved outputs.

| benchmark | episodes | agree | disagree | no official verdict | items.parquet differs |
|---|---:|---:|---:|---:|---:|
| bfcl | 12 | 12 | 0 | 0 | 0 |
| statecarry | 12 | 12 | 0 | 0 | 0 |
| tau2 | 4 | 4 | 0 | 0 | 0 |

How the official verdict is derived: BFCL = gorilla's `eval_runner` run again over a copy of the result tree; tau2 = `evaluate_simulation` on the saved trajectory, judge-free (substring COMMUNICATE, NL assertions out of the basis); StateCarry = re-derived from the trace against the generator's `expected` (no third-party scorer exists).

BFCL category accuracy: official header `accuracy` equals our share of successes in 12 of 12 (run, category) pairs.

StateCarry: every traced prompt equals the dataset's messages: True; the call re-parsed from the model's text equals the traced parse: True.

## StateCarry, listed for a check by hand

- `statecarry:sc-4k-03:s0` (qwen35-4b/mlx/4bit-gs32): expected `{"arguments": {"amount": 120, "to_account": "7671201024"}, "name": "transfer_funds"}`, the model called `[{"arguments": {"amount": 120, "to_account": "7671201024"}, "name": "transfer_funds"}]`; ours = True, re-derived = True
- `statecarry:sc-4k-10:s0` (qwen35-4b/gguf/Q4_K_M): expected `{"arguments": {"ticket_id": 979259}, "name": "close_ticket"}`, the model called `[{"arguments": {"ticket_id": 979259}, "name": "close_ticket"}]`; ours = True, re-derived = True
- `statecarry:sc-4k-10:s0` (qwen35-4b/mlx/4bit-gs32): expected `{"arguments": {"ticket_id": 979259}, "name": "close_ticket"}`, the model called `[{"arguments": {"ticket_id": 979259}, "name": "close_ticket"}]`; ours = True, re-derived = True
- `statecarry:sc-4k-03:s0` (qwen35-4b/gguf/BF16): expected `{"arguments": {"amount": 120, "to_account": "7671201024"}, "name": "transfer_funds"}`, the model called `[{"arguments": {"amount": 120, "to_account": "7671201024"}, "name": "transfer_funds"}]`; ours = True, re-derived = True
- `statecarry:sc-4k-05:s0` (qwen35-4b/gguf/Q4_K_M): expected `{"arguments": {"amount": 451.62, "payment_id": "pay_bNdoRGhoQdb3"}, "name": "issue_refund"}`, the model called `[{"arguments": {"amount": 451.62, "payment_id": "pay_bNdoRGhoQdb3"}, "name": "issue_refund"}]`; ours = True, re-derived = True

