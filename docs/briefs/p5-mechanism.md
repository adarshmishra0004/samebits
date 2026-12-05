# Brief: p5-mechanism

> **Status of part D (2026-12-04): done, for the master to check.** All six items are in; nothing committed.
> The one real check passed on all four 4B configs (20/20 positions in each of two call groups, largest difference 0,
> canaries match): **route cached**, about 9.5 GPU-hours for the main study (matched pair 6.9). The first check's cause
> is confirmed: exactly its 12 failing positions were in calls that started from a reused cache.
> Result, route and hours: `docs/mechanism.md`. The package is `src/samebits/mechanism/`; `staging/` and
> `recover_bfcl.py` are gone. Suite: 845 passed, 2 skipped (BFCL and τ² live in `.venv-bench`).
> `PREREGISTRATION.md` was not edited.

**Current work: part D below** (a fresh session, 2026-12-04). Parts A to C are done: Decision 17 is registered and the prototype is in `staging/mechanism/`. Read them only if you need the background.

## D. Finish the H3 measurement code before the freeze
Read first: `CLAUDE.md`, PREREGISTRATION Decision 17 (with its amendment of 2026-12-04), `staging/mechanism/README.md`, `REAL_CHECK.md` and `FALLBACK.md` in the same folder, and `pilot-recheck/REPORT.md` §8.

You may edit `src/`, `tests/`, `staging/` and `docs/`, but not `PREREGISTRATION.md`. No Gemini, no downloads, no new packages, no commit. The evidence folders (`pilot*/`, `dev-statecarry2/`, `data/statecarry/`) are read only. The GPU is yours: check `pgrep -fl 'llama-server|mlx'` first.

1. **Small analysis fixes** (the master's decisions on `p5-analysis`):
   - The τ² step-limit shares and the StateCarry failure types are exempt from Decision 11 (the filter in `analysis/runfiles.py` `_episodes`).
   - Add a StateCarry count *other failure*: failed episodes with no labelled argument that aren't *looked up again* (Decision 19). Add it to the synthetic data too.
   - `samebits verify --release` fails if `data/claims.json` is missing. Without the flag nothing changes.
   - Check whether H3's statistics (`aggregate.py`) can turn an exact 0 into ±1e-17 and so pass "CI excludes 0". If they can, fix it the way H4's was fixed (`_snap` in `analysis/hypotheses.py`), with a test.
2. **Move** `staging/mechanism/` to `src/samebits/mechanism/` and its tests to `tests/`.
   - Put patch 0002 (the backends score positions) into `src/samebits/backends/`. It must not change how the benchmark generates: the payload and sampler tests stay as they are.
   - Drop patch 0001: `trace/2` logs the request as sent.
   - Delete `staging/` and every import fallback to it (`analysis/h3.py`, `tests/conftest.py`, the CLI).
   - Move the notes worth keeping to `docs/mechanism.md`, short. `REAL_CHECK.md`'s first result must stay readable there, because the amendment cites it.
3. **Current interfaces:** accept `ledger.TRACE_SCHEMAS`; rebuild prompts with `replay.messages_of` and `tools_json`; `MLXBackend` takes `n_ctx`; llama-server starts with the study's own settings (`--load-mode none` included) plus `--cache-ram 0 --ctx-checkpoints 0`.
4. **The amendment:** the first request of every call reads its whole prompt with the cache off. Test it on the mock backend.
5. **Real check, once** (about 20 minutes of GPU): 4B BF16 and Q4_K_M on llama.cpp, bf16 and 4bit-gs32 on MLX.
   - Cover the calls that failed the first time (pilot, `bfcl:multi_turn_base_76`, rebuilt with `recover_bfcl.py`) **and** calls from the `trace/2` reference runs in `pilot-recheck/`. Delete `recover_bfcl.py` only after this check.
   - First confirm the amendment's suspected cause from the old output in `staging/mechanism/out/`: did exactly the failing calls start from a reused cache? Report it either way.
   - Run it under `caffeinate -i` in the background, with a fresh output folder.
   - Report per config: positions within 1e-3, the largest difference, argmax changes, canaries, and measured against assumed speed. Also report whether both runtimes give the same token labels.
   - If a llama.cpp config fails, the fallback applies. Don't change the tolerance, the positions or the route again. If an MLX config fails, stop and report.
   - Write the result to `docs/mechanism.md`, with the route it gives and the GPU hours for the main study.
6. **Full suite** once at the end, then a status note at the top of this file.

**Cost rules.** Run only the tests you touch while working. Don't start other sessions or subagents, and don't read large files whole. If the 5-hour limit reaches 85% or the weekly limit 76%, stop, save a status note here, and say so.

**Report:** what changed (file:line), the test counts, the check's table, the route and GPU hours, and every question for the master.

---

# Background: parts A to C (make the H3 teacher-forcing measurement real before the freeze)

H3 says quantization damage concentrates on **decision tokens**. Its mechanism test (PREREGISTRATION §4, "Mechanism") works like this:
- Replay the reference trajectories under teacher forcing.
- At every position, compare each quant's next-token distribution with the reference's.
- Compare decision tokens (the tool-call opener, the tool name, the argument values) with prose tokens.

Before the freeze the master must write this down exactly, as Decision 17. This session finds out what is **feasible on both runtimes at the pinned versions**, proposes the exact design, and prototypes it.

Read these first:
- `CLAUDE.md`
- `PREREGISTRATION.md` §2–§5 and Decisions 13, 15 and 16
- `results/parity/NOTES.md`
- `src/samebits/{proxy,chat,toolparse}.py`
- `src/samebits/backends/`

## Rules while the pilot runs (it ends in about 6 hours)
- **No GPU and no model loading.**
- Write only under `staging/mechanism/` and `staging/tests/`. Don't touch `src/` or `configs/`: they make up the code identity every run manifest records.
  - If a backend needs a new method (for example, prompt logprobs), write it as a patch file in `staging/mechanism/patches/` and explain it.
- Run Python under `nice -n 19`.
- No new packages and no downloads. Never change the pinned llama.cpp `1715275`, mlx 0.32.5 or mlx-lm 0.32.2. Read their **local** source.
- No Gemini. No commit.

## A. Answer, with file:line evidence
1. **llama.cpp at the pinned commit:** how do we get the next-token distribution at every position of a fixed token sequence? Compare these routes:
   - prompt-token logprobs from `llama-server`;
   - step-wise forced decoding with `n_probs` and `cache_prompt`. Check whether reusing the cache is correct on this hybrid recurrent model, which is 3/4 Gated DeltaNet;
   - `llama-perplexity --kl-divergence`.

   For each route, give the largest top-K, the cost in passes, and whether it accepts our token IDs exactly.
2. **MLX:** one forward pass that gives logits for every position, for plain configs and for the fp32-head variant. What precision are the logits in?
3. **Fairness:** both runtimes must see identical token IDs (the HF tokenizer and template), and use the same K and the same normalisation.

## B. Propose (a draft of Decision 17)
- **Trajectories:** which reference's seed-0 episodes to use, from which benchmarks, and how many.
  - Use one shared set for both runtimes, so both formats are measured on identical sequences. Say whose trajectories you would use and why.
- **Token classes:**
  - decision tokens: the tool-call opener, the name, the argument values. Argument keys and JSON punctuation are a separate class;
  - prose: assistant text outside tool calls.
  - Labelling: the shared parser's character spans mapped to HF tokenizer offsets. Prompt and tool-result tokens are never scored.
- **Metrics:**
  - top-1 flip (the quant's argmax ≠ the reference's);
  - KL(ref ‖ q) on a common top-K support, renormalised, with the same K for both runtimes;
  - a **margin control**: decision tokens are often near-certain, so compare the two classes within bins of the reference's top-1 − top-2 margin.
  - Aggregate per episode first.
- **The H3 mechanism verdict rule:** a statistic, a CI method that matches Decision 16, and the threshold.
- **Configs and cost:**
  - the matched 4-bit pair at every size first, then the H2 2×2;
  - GPU hours per config and in total. Aim for ≤ 0.3 days.

## C. Prototype in `staging/mechanism/`
- Token labelling from a trace event.
- The metric computation from two sets of per-position top-K lists.
- Aggregation per episode and per class.
- Tests on hand-built tokens and logprob lists, plus the mock backend. Keep every test tiny.

**After the master says the pilot is closed:** run one short real check per runtime, on 2–3 trajectories of the 4B (BF16 vs Q4_K_M, and bf16 vs 4bit-gs32). It shows that the numbers are sane and that the same tokens get the same labels on both runtimes.

## Report
- the feasibility verdict per runtime, with the evidence;
- the proposed Decision 17 text, ready to paste;
- the cost;
- the risks;
- what the prototype covers.
