# CLAUDE.md: working rules for samebits

**What this is:** a pre-registered study of whether MLX and GGUF quantizations of the same Qwen3.5 checkpoint behave differently as tool-using agents on Apple Silicon.

**Read first:**
- [`PLAN.md`](PLAN.md): architecture, proof mechanisms, metrics, paper, phases and gates
- [`PREREGISTRATION.md`](PREREGISTRATION.md): hypotheses, design, analysis plan
- [`results/parity/NOTES.md`](results/parity/NOTES.md): the Week 1 findings

## Where things are
- **Code:** `src/samebits/`.
  - The proxy is the only path to a model. Never call llama-server or mlx-lm directly from benchmark code.
- **Model files:** `~/llm-models/samebits/{hf,gguf,mlx}`, outside the repo.
- **Python environments:**
  - `.venv` is for mlx and the study code.
  - `.venv-convert` is only for the llama.cpp GGUF converter. It pins transformers 4.57; mlx-lm needs 5.7 or newer.
- **Tests:** `.venv/bin/python -m pytest -q`. Keep them green, and add tests for new parsing or scoring code.

## Hard rules
1. **Downloads need the user's explicit OK first.** Give the filename, the source and the size.
   - Approved (2026-12-02): Qwen/Qwen3.5-4B, Qwen/Qwen3.5-2B, Qwen/Qwen3.5-9B (pinned revisions), one shard of allenai/tulu-3-sft-mixture (keep 512 samples), and the BFCL v4 and τ²-bench GitHub repos.
   - Anything else still needs a new OK.
2. **No git commit or push unless the user asks.**
3. **Pinned versions never change mid-study:** llama.cpp `1715275`, mlx 0.32.5, mlx-lm 0.32.2, and the model revisions in `configs/models.yaml`. Any forced change goes in the PREREGISTRATION §8 deviations log.
4. **After the `prereg-v1` freeze:**
   - Never change item lists, metrics or analysis code because of results seen.
   - A necessary fix is logged as a deviation, with its date and reason.
5. **Retries only for infrastructure failures** (crash, timeout, out of memory). Each one is logged, and none may depend on the model's answer.
6. **Fairness invariants:**
   - Both runtimes get the HF chat template and tokenizer, one shared parser, the same sampler settings **in the same order** (temperature → top-k → top-p) and the same stop tokens (PREREGISTRATION Decision 18).
   - No constrained decoding and no forced tool choice.
   - llama.cpp prompt cache stays off.
7. **Every number in the paper comes from `data/claims.json`.** None is typed by hand.
8. **Long runs:**
   - Run in the background under `caffeinate -i`, on mains power, with nothing else heavy running.
   - Run the canary prompts at the start and end of each session.
9. **The Gemini API costs the user money. Use it as little as possible.**
   - **Key:** read at runtime from the file and variable named in `.env.local` (`GEMINI_API_KEY` in the environment wins if set). Never copy, print or log the key. Never put it in a URL; send it in the `x-goog-api-key` header.
   - **Only the τ²-bench user simulator may call it.** Nothing else (no judging, no data generation, no "quick checks").
   - **Every call goes through one guarded client** that enforces `configs/api_budget.yaml`:
     - check the cache first;
     - refuse any call that would cross the current cap;
     - log every real call to the ledger.
   - **Develop and test against a mock simulator.** Real calls only for the final smoke test (3 tasks at most) and the pilot.
   - Model listing (`GET /models`) is free and allowed.
   - Raising a cap or changing the pinned model needs the user's OK in chat.
10. **Privacy:** never put the user's email or personal details into files, requests or commits.
   - The pre-registration author line is filled in by the user.

## Phase gates
A phase is done only when its gate in PLAN.md §6 passes. Report a failing gate plainly, with its output. Don't work around it.

## Hand back to a stronger model or to the user
- When a statistical design choice, or anything else that changes the pre-registration, comes up
- When parity or canary gates fail for an unclear reason
- When our scoring disagrees with an official scorer
- Before the freeze (Phase 3), for a review
- For Phase 5 (analysis) and Phase 6 (writing)
