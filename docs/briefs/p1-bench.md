# Brief: p1-bench (Phase 1, benchmark adapters + the guarded Gemini client)

**Goal:** three benchmark adapters that talk to a model **only through `samebits.proxy`** (OpenAI-compatible, plus the `X-Samebits-*` headers from `docs/CONTRACTS.md` §2) and write `results.jsonl` (§6). Plus one guarded client, the only code allowed to call Gemini.

## 1. Guarded Gemini client (`src/samebits/gemini.py`). Build and test this first.
Read **CLAUDE.md rule 9** first. The client:
- loads the key as rule 9 says;
- calls Gemini's `generateContent` with the key in the `x-goog-api-key` header;
- uses the model, temperature and max tokens from `configs/api_budget.yaml`.

Order on every call:
1. **cache lookup:** sha256 of (model, params, messages) → `cache/gemini/`;
2. **cap check:** cumulative spend in `runs/api_ledger.jsonl` + this call's worst case against the active cap (`dev_smoke` / `pilot` / `main`, chosen by an env var) → refuse with a clear error;
3. **call;**
4. **write the cache;**
5. **write a ledger line** (time, phase, tokens in/out, est. cost, cache hit). Never the key.

**Mock mode** (`SAMEBITS_SIM=mock`) returns scripted replies and makes no network calls. It is the default for all tests.

**Tests:**
- the cap refuses a call;
- a cache hit makes no call;
- the ledger is appended;
- the key never appears in logs or exceptions.

Look up the current price of the pinned model on Google's pricing page and **report** it. The master writes it into `api_budget.yaml`.

## 2. τ²-bench (`third_party/tau2-bench`, pinned commit; its deps in `.venv-bench`)
- **Agent:** the proxy (OpenAI-compatible base URL).
- **User simulator:** must go through the guarded client.
  - Route it with a small LiteLLM custom provider or adapter that calls `samebits.gemini`.
  - Make bypassing impossible: τ²'s environment must not contain any Gemini key.
- **Domains:** retail, airline, telecom. Use the official evaluation.
- **Proposed task subset:** a fixed subset stratified by domain, with the item list committed and its sha256 recorded. τ² will run only on the priority-1/2 configs (H1/H2), not the full bpw curve. Recommend a subset size from the measured cost per task; the master decides with the user.
- **Develop entirely with the mock simulator.** Then one real smoke test: **3 tasks at most**, under the `dev_smoke` cap. Report the measured tokens and $ per task.

## 3. BFCL v4 (`third_party/gorilla`, pinned commit)
- Categories from `PREREGISTRATION.md` §3.6: multi-turn (base, miss-func, miss-param, long-context), relevance/irrelevance, live.
- Use the OpenAI-compatible function-calling handler pointed at the proxy, so prompts are rendered by our HF template, not BFCL's.
- Use the official evaluator.

## 4. StateCarry (`src/samebits/bench/statecarry.py` → `data/statecarry/`)
**~150 tasks, generated deterministically from seed 0.**
- **Structure:** an early tool result holds a value (a booking code, an amount, an ID). It is buried under N realistic filler tool turns, including near-miss distractor values. The final request needs that exact value as a tool-call argument.
- **Context lengths:** 4k, 8k, 16k, 32k and 64k, measured with the HF tokenizer.
- **Scoring:** exact match on the call. No LLM judge.
- **Output:** publish the generated JSON and its sha256.

## Done when
- Each adapter runs 5 items end to end, against the mock backend **and** against the 4B BF16 GGUF through the proxy. (Another session is building quants on the same GPU, so expect slowness, and don't time anything.)
- `results.jsonl` matches the contract.
- The τ² smoke test is done, with its cost reported.
- All tests pass.

**Final report:** commands to run each adapter, the measured $ per τ² task, the proposed τ² subset, the pricing found, and the files you touched.
