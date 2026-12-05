# Brief: StateCarry version 2 (owner: `p2-statecarry`, a fresh session since 2026-12-03 evening)

**Status 2026-12-04 (worker session after the hand-over): part A and part B steps 1, 2 and the script of step 4 are done. Stopped before the GPU run.**
- Code: `src/samebits/bench/statecarry2/`, `tests/test_statecarry2.py`, `configs/statecarry2_dev.yaml`; `staging/statecarry2/` is gone. Suite: 633 passed, 2 skipped. No commit.
- Dev set `data/statecarry/statecarry-v2-dev.json` (sha256 634c8d5c…9617f0), item list `dev-statecarry2/items/statecarry.json`, examples `dev-statecarry2/EXAMPLES.md`.
- Next, after the master's go: `caffeinate -i bash dev-statecarry2/batch.sh > dev-statecarry2/logs/batch.log 2>&1`, then steps 5 and 6.
- Step 5 must also cover: the statecarry adapter in `configs/study.yaml` (`samebits.bench.statecarry2 run`); `bench/agreement.py:205-211` (loads version 1's dataset, so it cannot recheck a version 2 run); `bench/halves.py:27`, `bench/pilot_items.py:33`, `bench/evidence.py:103`. Give the new lists new file names: `configs/pilot.yaml` and the re-check specs use the version 1 lists.

**Status 2026-12-04, later (study-set session): the GPU run, the level rule (levels 2-3-4) and part B steps 5 and 6 are done, pending the master's check. No commit.**
- Dev run `dev-statecarry2/`: 6 runs closed, 0 infrastructure retries, `verify --deep` passed; `bench.agreement` agrees on 360 of 360 (`dev-statecarry2/agreement/`).
- Study set `data/statecarry/statecarry-v2.json`, sha256 `a975eca01aa5a1130061d63fe6107b332a43f33536cafcb84d8060fbfeab3ec0`: 150 tasks, solver and checks pass, two builds identical.
- New lists: `statecarry2_150`, `nf_half_statecarry2`, `pilot_statecarry2`, `pilot_smoke_statecarry2`. Version 1's files are unchanged; `configs/pilot.yaml` still names them (`statecarry_v1` in `benchmarks.yaml`).
- `staging/analysis/synth.py` needed no edit: it reads the item ids through `configs/study.yaml`.
- Suite: 637 passed, 2 skipped. `verify --output-root pilot` passes; the dry run plans 88 cells, 13,396 episodes.
- Open, for the master (nothing in `staging/` was changed):
  - staging analysis tests: 24 failed, 40 errors, because `analysis/load.py` lacks CONTRACTS §7's `proxy_peak_mem_gb`.
  - With that column added in a scratch copy: version 1 lists pass 104 of 104; version 2 lists pass 103 and fail `test_h4_finds_a_planted_context_slope` (9B, seed 3). Over seeds 0-19 the 9B verdict is "supported" in 13 (version 2 ids) and 17 (version 1 ids).

**State at the hand-over:** the p5-analysis session wrote `staging/statecarry2/` (generator, scenarios, solver, checks, scoring, run, CLI) and `staging/tests/test_statecarry2.py`, then stopped in its first `dev` run at the usage limit. Treat that code as unreviewed and possibly untested: read it against this brief first, run its tests, then fix what is missing. Don't rewrite what already works.

Version 1 is too easy: in the pilot the references scored 100% in 11 of 14 cells. **PREREGISTRATION Decision 19** registers version 2 and holds every design choice. You implement it. Ask the master about anything it leaves open.

Read first: Decision 19, `src/samebits/bench/statecarry.py` (version 1), `docs/CONTRACTS.md` §6, `docs/METRICS.md`.

## A. Build now, in `staging/statecarry2/` (CPU only)

**One record type per scenario, three carried values each.** Names may change; the structure may not.

| Scenario | Named by | Carried values | Final call |
|---|---|---|---|
| booking | destination city | booking code, seat, departure date | `check_in(booking_code, seat, departure_date)` |
| order | item | payment id, refundable amount, pickup point | `issue_refund(payment_id, amount, pickup_point)` |
| ticket | subject | ticket id (integer), assignee id, asset tag | `escalate_ticket(ticket_id, assignee_id, asset_tag)` |
| account | nickname | account number, payment reference, standing amount | `run_standing_payment(account_number, payment_reference, amount)` |

**Conversation**
1. Each record is looked up (one call each). The result shows the full record.
2. The changes follow, in the numbers Decision 19 gives for the level. Three kinds:
   - *set:* one field gets a new value. In half of them the user states it; in the other half the tool assigns it ("any window seat"), so it appears only in the tool result. The result restates only the changed field.
   - *swap:* two records exchange one field. The result only confirms.
   - *undo:* the target's last change to one field is reverted. The result only confirms.
3. Filler turns sit between these events and after them, using version 1's filler generator. It must never name a record of this task.
4. The final user turn names one record and asks for the action with its **current** values.

**Rules**
- Assistant replies to lookups and changes are short and never restate a value.
- All state events come in the first half of the messages. In the 4k bucket, where filler is scarce, at least one filler turn must follow the last event.
- Only the tools of the task's scenario, its list tool and the generic filler tools are offered. Keep the tool list identical for every task of a scenario.
- Every argument has a description stating its format, for example "The 10-digit account number, not the nickname".
- Within a task, all carried values (current, superseded, other records') differ from each other.
- An undo or swap must be unambiguous to a careful reader. If two readings exist, change the wording.
- The level and scenario of task *i* are the same in every bucket. The records are drawn independently per bucket.
- Seeds: `statecarry-v2/<seed>/<bucket>/<index>` for the study, `statecarry-v2-dev/<seed>/<bucket>/<level>/<index>` for the development set. The development set rotates the four scenarios across the 60 tasks as evenly as possible.

**Scoring:** version 1's exact match, plus the failure type of each wrong argument (superseded, other record, near miss, other) inside `official`.

**Tests**
- An **independent solver** reads only the messages (tool calls, tool results, user turns), never the generator's state, and derives the expected call. It must agree on every task of the development set and the study set.
- Two builds are byte-identical.
- The second half of a conversation holds none of the target's current or superseded values.
- Lengths are within 2% of the target, in every bucket and at every level, including level 5 at 4k.
- Scoring: each failure type, wrong types, two calls, no call.
- Then read 5 development tasks of levels 4 and 5 yourself, as a person would. Check that each has exactly one right answer, and report one in full.

Run Python as `nice -n 19` while another session is using the GPU.

## B. `src/` is free (part D is done and checked)
**Wait for `pilot-recheck2/logs/batch.log` to end with `BATCH DONE` or `BATCH FAILED` before editing `src/` or `configs/`:** the batch imports them.

1. Move it to `src/samebits/bench/`.
   - The adapter takes the dataset from the item list's `dataset` field, so version 1 and the pilot's `verify --deep` keep working.
   - Don't rename or edit the version 1 files.
2. Generate the development set and `configs/statecarry2_dev.yaml`: the six references, StateCarry only, output root `dev-statecarry2/`.
3. **GPU run, about 2 hours:** 60 tasks × 6 references. **Stop and report before this run:** the master reviews the example task and then says go. Have everything up to it finished, including a mock run of `configs/statecarry2_dev.yaml`, so that only the GPU run and steps 4 to 6 remain. Use `caffeinate -i` and mains power, with canaries on.
4. Apply Decision 19's level rule with a small script that reads only those six configs. Write the scores and the chosen triple to `data/statecarry/statecarry-v2-dev.md`.
5. Generate the study set (`statecarry-v2.json` + sha256) and new item lists: the 150 tasks, the noise-floor half, the pilot and smoke lists. Point `configs/study.yaml` and `configs/benchmarks.yaml` at them.
6. Update the synthetic-data generator of the analysis code, then run the whole suite.

## Report
- test results, and the one example task in full;
- the level table and the chosen triple;
- every question for the master.

No commit. No Gemini. No downloads.
