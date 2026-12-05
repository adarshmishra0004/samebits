# Metric definitions per benchmark

One table. Every decision column of `data/items.parquet` ([CONTRACTS §7](CONTRACTS.md)) is computed by `samebits/score.py` from two things only: the **trace** (what the model called, per episode) and the adapter's **`expected`** record ([CONTRACTS §6](CONTRACTS.md)). `—` means *not defined for this benchmark or item*: the column is **null**, never `false`.

`called_tool`, `hallucinated_tool`, `malformed`, `malformed_kinds`, `strict_success`, `n_turns`, `loop`, the context and speed columns come from the trace alone and are defined for every episode of every benchmark, so they are not repeated per row below. `success` is always the benchmark's **official** verdict.

| Column | BFCL single-turn with ground truth<br>`simple` `multiple` `parallel` `parallel_multiple` and the `live_*` equivalents | BFCL `live_relevance` | BFCL `irrelevance`, `live_irrelevance` | BFCL multi-turn<br>`base` `miss_func` `miss_param` `long_context` | τ²-bench<br>`retail` `airline` `telecom` | StateCarry |
|---|---|---|---|---|---|---|
| **`success`** | BFCL's own AST checker accepts the call(s): right function(s), every argument within the accepted values (`bfcl_eval.eval_checker`) | BFCL's relevance check: at least one call was made | BFCL's irrelevance check: no call was made | BFCL's state-and-response checker: the final backend state and the responses equal the ground truth's | τ²'s own evaluator, made judge-free (Decision 6): database state; airline `COMMUNICATE` by substring; retail NL assertions skipped (`nl_assertions_skipped`) | exactly one call, with the right tool name and exactly equal typed arguments |
| **`expected.calls`** | the first accepted value of every parameter of every ground-truth call (names with `.` written with `_`, as the model sees them); the full accepted-value lists are in `expected.raw` | null (BFCL has no ground truth) | `[]` | the ground-truth call strings of all turns, flattened and parsed (`cd(folder='x')` → name + typed arguments) | **only actions whose requestor is the assistant** from the task's `evaluation_criteria.actions`; actions of the simulated *user* (telecom's `toggle_airplane_mode`) are dropped | the single buried-value action, e.g. `cancel_booking(booking_code="K7M2QX")` |
| **`needs_tool`** | true | true | **false** | true | true iff the task has ≥ 1 assistant action (lookups count) | true |
| **`wrong_tool`** | a call whose name is not among the ground-truth names | — (any call is right) | any call at all | — (state-checked: exploring with other tools is legitimate) | a call whose name is neither an assistant action of the task nor a **non-state-changing tool** of the domain (τ²'s READ, GENERIC and THINK tools); so only an unneeded *write* counts | a call whose name is not the expected tool |
| **`arg_exact`** | **BFCL's AST checker verdict** (equal to `success`; unlike the generic comparison it accepts every listed alternative value) | — | — | — (state-checked, no single argument list) | every **state-changing** assistant action (τ²'s `tool_mutates_state`, i.e. its WRITE tools) was made by some call with exactly equal typed arguments; only the arguments in the action's `compare_args` are compared when it has any (τ²'s own rule). **Lookups never count**: a correct agent may skip or reorder a read the reference made. Null when the task has no state-changing assistant action | every expected argument present, exactly equal and correctly typed (`1 == 1.0`; `true` is not a number; strings exact), and no extra argument |
| **`recovered`** | — | — | — | — | — (no error is injected) | — |

## How the generic columns are computed

- **`needs_tool`** = `expected.needs_tool`, else "`expected.calls` is non-empty"; null without either.
- **`wrong_tool`** = some call in the episode has a name that is not in `expected.calls ∪ expected.allowed_tools`, ignoring calls the parser flagged `unknown_tool` (those are `hallucinated_tool`). A key `expected.wrong_tool: null` means *not defined for this item*.
- **`arg_exact`** = an explicit `expected.arg_exact` (the benchmark's own verdict; `null` = not defined), else: every call of `expected.arg_calls` (default: all of `expected.calls`) is matched by a *distinct* call of the episode with the same name and exactly equal typed arguments, in any order; extra calls do not matter. Null when that list is empty or absent. τ² sets `arg_calls` to its state-changing actions, so lookups feed `needs_tool` and `called_tool` but never `arg_exact`.
- **`hallucinated_tool`** = the parser flagged a call to a tool that was not offered (`unknown_tool`) or a call although no tool was offered.
- Argument equality is exact JSON equality, with `bool` ≠ number and `1 == 1.0`. There is no fuzzy matching anywhere except where the official checker itself has it (BFCL's alternative values).

## Reading the decision metrics (H3)

| Question | Metric | Defined on |
|---|---|---|
| Does it call a tool when one is needed? (recall) | `called_tool` where `needs_tool` | every benchmark; BFCL irrelevance supplies the *abstention* side: `called_tool` where not `needs_tool` |
| Does it call the right tool? | `wrong_tool` (false = right) where `needs_tool` | BFCL single-turn, τ², StateCarry |
| Are the arguments right? | `arg_exact` | BFCL single-turn, τ², StateCarry |
| Is the call well-formed? | `malformed`, `malformed_kinds` | everywhere |

Multi-turn BFCL contributes `needs_tool` and `called_tool` only: its verdict is the end state, so a per-call "wrong tool" or "exact arguments" would count legitimate alternative paths as errors.
