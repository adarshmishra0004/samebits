# Pre-registration: Same Weights, Same Bits, Different Agent?

**MLX vs GGUF quantization for local tool-using agents on Apple Silicon**

- Author: Adarsh Mishra
- Status: **Frozen on 2026-12-05 at git tag `prereg-v1`**, before any main-run data, and published in a public repository. The tagged commit's timestamp is the registration date. Any later change is a dated amendment that says whether it came before or after main-run data.
- All former **[DECIDE]** items were resolved on 2026-12-02 (see §3 and the decisions list below).

**Decisions (2026-12-02)**
1. Calibration corpus: allenai/tulu-3-sft-mixture, 512 samples, seed 0, the same for imatrix and DWQ.
2. Thinking mode off for the primary analysis.
3. presence_penalty is not applied.
4. τ² user simulator: a Gemini model via API, pinned to a dated model version chosen in Phase 1 (no `-latest` alias), temperature 0, identical for every config.
5. Add the MLX float32 LM-head sensitivity arm, 4B only, lowest run priority.
6. τ² scoring is judge-free (accepted by the user 2026-12-02): communicate checks use τ²'s original substring scorer instead of its LLM judge, and the natural-language assertions on 40 of 114 retail tasks are skipped. Those tasks are scored on database state only and flagged `nl_assertions_skipped`. Our τ² numbers are therefore not comparable to the public leaderboard; within-study comparisons are unaffected, because every config is scored identically.
7. **Matched size is measured, not named (2026-12-02, after building the files).** GGUF Q4_K_M measures 5.07–5.42 bpw because it keeps embeddings and the output head at Q6_K. MLX 4bit-gs64 measures 4.50. So H1's primary test uses the nearest measured pair, Q4_K_M vs MLX 4bit-gs32 (5.00), and reports the residual gap. The famous pairing, Q4_K_M vs 4bit-gs64, becomes a secondary, clearly labelled *default-recipe* comparison.
8. **H2 becomes a 2×2 at matched size:** {GGUF, MLX} × {plain, calibrated} = Q4_K_M, 4bit-gs32, Q4_K_M-imat, DWQ 4-bit gs32. DWQ is built with a memory-fitting recipe: two stages, the teacher's top-1024 logits as targets, batch 1, gradient checkpointing. That recipe is documented as an adaptation. On the 9B the teacher does not fit in memory, so H2 is tested on the 2B and 4B only. **Learning rate (2026-12-02, before any benchmark data):** the first build kept the stock learning rate of 1e-6 while cutting the batch from 4 to 1, and the 4B's held-out KL to the teacher rose from 0.053 to 0.061. The recipe is corrected once, by the standard linear-scaling rule, to 2.5e-7 at batch 1, and both sizes are rebuilt. That build is used whatever its validation result, with no further tuning. The first build is kept and reported as a documented failed attempt.
9. **One sampled run per config, more items instead of repeats (revised 2026-12-02 for time and cost).**
    - Every config runs once (run seed 0). Inference is over items, with each paired item difference including its sampling noise, so the bootstrap CIs stay valid with one run. For the same budget, extra items buy more precision than repeats of the same items.
    - **Common random numbers:** the per-request seed is derived from (run seed, prompt), so every config draws the same random numbers for the same prompt. That makes paired differences more precise.
    - **Noise floor:** a second run (seed 1) of the four 2B/4B references on a seeded half of the items, all three benchmarks.
      - **Considered and kept (2026-12-04):** running the τ² noise floor on all 60 tasks instead of 30. It would narrow the τ² floor, but add about 120 paid conversations, and the budget would no longer fit under its cap. The half keeps the floor conservative, which can only make a claim harder to support.
    - This cuts machine time from about 14 days to about 4.
10. **Item sets, fixed before the freeze:**
    - BFCL: a seeded (seed 0), stratified subset of **216 items** (15 per multi-turn category, 25 per other category, or all entries if fewer; three live categories have fewer than 25). The file is `src/samebits/bench/items/bfcl_subset.json`, and its sha256 is in `configs/benchmarks.yaml`.
    - τ²: the 60-task subset (20 per domain), run on the tier-1 configs of the 2B and 4B only. The 9B uses BFCL and StateCarry. This keeps the paid simulator to about 720 conversations (first estimate $5; about $12 to $19 after the pilot and the 200-step check of Decision 20).
    - StateCarry: all 150 tasks; the 9B skips the 64k bucket (120 tasks).
11. **Floor and ceiling rule (revised 2026-12-02, before the pilot):** a benchmark category is still reported, but left out of the pooled H1/H2 tests, if its **reference** score (each size's two references pooled, main run seed 0) is below 10% or above 95%. The pilot has only 1–3 items per category, too few to decide this, so its reference scores are an early warning only. The rule is applied by code frozen at `prereg-v1`, and it reads reference data only, never a quantized config, so it cannot favour either format.
12. **presence_penalty stays off.** The loops seen so far repeat across turns, and a within-generation penalty does not prevent those. Loops are measured as a process metric instead.
13. **The llama.cpp prompt cache stays off.** Every call stays exactly reproducible on its own (replay audit), at the cost of roughly twice the machine time.
14. **Calibration stays on tulu-3 shard 0:** general chat, no tool-use data, identical for both formats. This mirrors common community practice for imatrix files, and it is stated as a limitation.
15. **Decision-metric details (2026-12-02, set before any pilot data):**
    - τ² `arg_exact` counts only **state-changing** assistant actions (τ²'s own write tools). Read lookups count toward `needs_tool` and `called_tool` but not `arg_exact`, because a correct agent may legitimately skip or reorder lookups. A task with no write action has `arg_exact` = null.
    - The context window for BFCL and τ² is 65,536 tokens. The pilot reports the largest prompt seen per benchmark, and the frozen value is fixed from that before the main run.
    - **Gemini spend cap:** $20 in total over every phase (set 2026-12-05, `configs/api_budget.yaml`). Hitting the cap stops the batch. It is never retried and never counted as a model failure.
      - **If the cap would stop the study early:** the runs already closed stand, and the missing cells are reported as not run. The cap is not raised to finish them unless the user agrees, and that is logged here.
16. **Analysis details (2026-12-02, written while the pilot runs, before its report and without looking at any pilot score).** These complete §5. They are implemented by code frozen at `prereg-v1`.
    - **Data:** run_seed 0 rows for every estimate. Seed-1 rows are used only for the noise floor and for τ² pass^2 of the references. A comparison uses only the items present for every config it involves. Dropped items are counted and reported, and nothing is imputed.
    - **Pooling:** a benchmark score is the plain mean over its items, after removing the categories excluded by Decision 11. Every bootstrap resamples items *within* strata, so per-stratum counts stay fixed. Strata are the BFCL category, the τ² domain and the StateCarry context bucket.
    - **Effects and tests:** the 95% CI is a percentile bootstrap with 10,000 resamples. p is a two-sided sign-flip permutation test with 10,000 permutations, p = (1 + #{|T\*| ≥ |T|}) / 10,001. For a single quant-vs-reference contrast, this test is McNemar's exact test up to Monte Carlo error, so no separate McNemar is run.
    - **References:** BF16 for the 2B and 4B, and Q8_0 / MLX 8bit for the 9B, always within the same runtime.
    - **Noise floor:**
      - For the 2B and 4B, the placebo per item is the same contrast computed between seed 0 and seed 1 of the references, on the NF half. The floor is max(|L|, |U|) of the placebo mean's 95% CI.
      - The format-effect floor uses (refM_s0 − refM_s1) − (refG_s0 − refG_s1). The single-config floor uses ref_s0 − ref_s1, the larger of the two runtimes.
      - The 9B has no NF run, so it uses the larger of the 2B and 4B floors per benchmark.
      - The NF half has half the items, so the floor is conservative.
    - **H1:**
      - The test is per size and benchmark, on the matched pair Q4_K_M vs 4bit-gs32.
      - It is supported on a benchmark if the estimate is > 0, the CI excludes 0, the estimate exceeds the floor, and the Holm-adjusted p is < 0.05.
      - H1 holds for a size if it is supported on ≥ 2 of that size's benchmarks (both of the 9B's two). The headline says "supported" if H1 holds at ≥ 2 of the 3 sizes.
    - **H2:** per size (2B, 4B) and benchmark (BFCL, StateCarry), with the calibrated format effect e_cal (Q4_K_M-imat vs DWQ-gs32) beside H1's e_plain.
      - The interaction is e_plain − e_cal, tested like H1.
      - It is supported if the interaction's CI excludes 0, its Holm-adjusted p is < 0.05, and the 95% CI upper bound of |e_cal| − 0.5·e_plain is < 0, taken from the same resamples.
      - It is reported as "not applicable" where H1 is not supported on that cell.
    - **Holm family (α = 0.05), 12 tests:**
      - H1: 2B × 3 benchmarks, 4B × 3 and 9B × 2;
      - the H2 interaction: 2B and 4B × BFCL and StateCarry.
      - Everything else is secondary and is shown with unadjusted CIs, labelled exploratory: the default-recipe pair, IQ4_XS-imat vs mixed_4_6, the T3 curve, fp32-head, per-category results and the decision metrics.
    - **H3:** its first wording compares against "answer quality on no-tool items". Our benchmarks have few such items, and on BFCL single-turn and StateCarry, success is itself a decision metric. The exact behavioural and teacher-forcing tests are therefore fixed in Decision 17, before the freeze.
    - **H4:** StateCarry, per size and on the matched pair. It is the OLS slope of the per-item format effect on log2(context tokens of the bucket), with a CI from the stratified bootstrap. It is supported if the slope is > 0 and the CI excludes 0.
    - **H5:**
      - Damage at the matched 4-bit pair, per runtime, on what every size shares: BFCL and StateCarry 4k–32k. Items are paired across sizes too.
      - It is supported if the damage is ordered 2B > 4B > 9B in both runtimes, and the 2B − 9B difference's CI excludes 0.
    - **H0-runtime:** BF16 GGUF vs BF16 MLX (2B, 4B) per benchmark. It holds if the 95% CI of the difference lies within ± the single-config floor.
    - **Headline numbers:**
      - agent retention = mean(q) / mean(ref), same runtime, with its ratio CI from the paired bootstrap;
      - format gap (pp) = 100 × the H1 estimate.
    - **Flips:** broke, fixed and net damage per config, with the references' seed-0 vs seed-1 flip rate on the NF half shown as the baseline.
    - **Mixed model:** this is secondary and descriptive, and it decides no hypothesis.
      - Per benchmark, T1 at seed 0, on the references and the matched 4-bit pair: logit P(success) ~ runtime × {ref, q4} × size + (1 | item).
      - It is fitted by maximum likelihood with adaptive Gauss–Hermite quadrature (20 nodes) on the item intercept, using numpy and scipy only, with Wald CIs.
    - **τ² pass^k:** pass^1 for every config, and pass^2 for the four references on the NF half. pass^k is not defined for single-run configs.
    - **Reproducibility:**
      - Each claim's random stream is numpy PCG64, seeded from the study seed 20261202 and a stable hash of the claim id. Adding a claim never changes another claim's resamples.
      - `claims.json` has sorted keys, floats rounded to 6 decimals, no timestamps, and the sha256 of every input. It is byte-identical on rebuild.
    - **Scope (2026-12-03, answers to implementation questions, none chosen from data):**
      - **Decision 11:** the exclusions apply to H1, H2, their floors, retention, the format gap, H0-runtime and H5. They do not apply to H4 (its buckets are the variable under test), the decision metrics, the mixed model or per-category results.
      - **H5:** uses the shared BFCL and StateCarry 4k–32k items present in all 12 configs. A category excluded at any size is dropped at every size.
      - **Holm:** the family stays at 12. A test that is not run (for example, if T2 is cut) counts as p = 1 and is reported as not run.
      - **H1 robustness (the 4B bit-width curves):** each format's curve uses every uncalibrated 4B config of that format in T1–T3, references included. imatrix, DWQ and fp32-head are excluded. Damage is interpolated linearly in measured bpw between adjacent points. The format difference is reported every 0.25 bpw inside the overlap of the two curves, with joint paired-bootstrap CIs. It is descriptive.
      - **Relative drop:** (ref − q) / ref on success-oriented rates: recall, abstention, right tool, exact arguments, well-formed (1 − malformed).
      - **fp32-head:** the main contrast is against 4bit-gs64 (same weights, only the head precision differs). Retention against MLX bf16 is also shown.
      - **Mixed model:** uses only items present in every config, so StateCarry 64k drops out. The 9B has no flip baseline, because it has no NF run.
      - **Default:** every pooled number applies the Decision 11 exclusions unless this list exempts it. The failure composition (Decision 17) is exempt, like the decision metrics. So are the τ² step-limit shares (Decision 20) and the StateCarry failure types (Decision 19), which describe how a config fails (added 2026-12-04, before any main-run data). So are the H3 teacher-forcing statistics, whose item set Decision 17 fixes, and the cost figures, which are not scores.
      - **Tool calls on no-tool items** count as "unneeded call", not "wrong tool". "Wrong tool" is counted only where a tool is needed.
      - **Missing H3 replays:** an H3 size that cannot be computed counts as not supported. If no H3 replay exists at all, the headline reads "not run".
      - **Cost:** written to `claims.json` as descriptive numbers per config, with no tests:
        - disk GB and bpw (from the manifests);
        - peak memory (the maximum over episodes);
        - median prefill and decode tok/s with the IQR, per benchmark and at StateCarry 4k and 32k;
        - Gemini spend, in total and per τ² episode, from the scored runs. The total of the spend ledger is reported beside it: every phase, including calls made by runs that later failed. A request that itself returned an error writes no ledger line and is not in the total. The claims are built from a copy of the ledger taken at that moment, so later calls cannot change a rebuild.
      - **Calibration (2026-12-04):** the frozen code was run on 5,000 synthetic data sets with no true effect (`docs/calibration.md`).
        - H1, H2 and H5 keep their nominal error rates. Any of the 12 Holm tests fires in 1.9% of null studies (bound 5%).
        - The H4 interval is slightly too narrow: it excludes 0 in 6.0% of null data sets instead of 5%, and "supported" fires in 2.7% to 3.3% instead of 2.5%. The registered rule is kept, and this rate is reported beside every H4 result.
        - The calibration also found a rounding bug, fixed before the freeze: an H4 interval ending exactly at 0 could count as excluding it.
      - **H4 without the 4k bucket** (Decision 19) has an estimate and an interval but no verdict.
      - **Python overhead** (Decision 18) is reported for GGUF configs only, because the MLX number already includes it.
17. **H3 tests (2026-12-03, before any main-run data; pilot reference traces were read for token ids, counts and timings only, never for scores).**
    - **The confirmatory test is teacher forcing.** §2's behavioural wording cannot be tested fairly: on BFCL single-turn and StateCarry, success *is* a decision metric, and few items need no tool while having an answer to grade.
    - **Behaviour is described, not tested.** For each config, the items it broke are classified by the first flag that applies: malformed, hallucinated tool, wrong tool, missing call, unneeded call, wrong arguments, otherwise "non-decision". Beside it is the same breakdown of the references' seed-0 vs seed-1 breaks on the NF half. No verdict is drawn from it.
    - **Trajectories:** one shared set per size, replayed identically by both runtimes.
      - The items are a seeded (seed 3) quarter of every stratum, ceil(n/4): 58 BFCL items and 15 τ² tasks.
        - `src/samebits/bench/items/mechanism_bfcl.json`, sha256 `38bf56a1a211786c8140e3a4ff3c33f9e914f97776cca51e3da41903e408a0b7`
        - `mechanism_tau2.json`, sha256 `ac0cbae7c34b1f8c197e2305ca6b35549cc30a06370558fb328356a5548ba743`
      - The 2B and 4B use both sets. The 9B uses BFCL. StateCarry is not used, because its reply is a single call with no prose.
      - Each item takes the main run's seed-0 episode from **one** of the size's two references. The source alternates within each stratum, so half of the sequences come from each runtime.
      - A missing episode is dropped and counted. The other runtime's episode is never used in its place.
    - **Replay:**
      - Every model call of the episode is replayed with its exact prompt token ids. These are rebuilt from the trace and must match the traced `prompt_sha256`.
      - The reference's generated tokens are then forced one at a time, the stop token included.
      - Prompt, tool-result and user tokens are never scored.
    - **Distributions:** at each position, each runtime gives its top 256 (token id, logprob), normalised in float32 over the full 248,320-token vocabulary, from the logits as that runtime ships them.
      - **llama.cpp:** llama-server `/completion`, one request per position (`n_predict` 1, `n_probs` 256).
        - The prompt cache is on for these requests only, because each one extends the previous by exactly one token. The server runs with `--cache-ram 0 --ctx-checkpoints 0`.
        - A logit bias fixes the discarded sampled token and does not enter the reported probabilities.
        - **The cache route is checked before use, against the way the benchmark generates.** Generation is a prompt prefill followed by one-token steps. llama.cpp's Metal backend uses different kernels, with different rounding, for batched prefill (`kernel_mul_mm`) and for one-token steps (`kernel_mul_mv`), so a full prefill is a different computation, not the ground truth.
          - For up to 24 positions per llama.cpp config, the config generates greedily in **one uninterrupted request** with `n_probs` 256. The same tokens are then forced through the cached route, one request per position. Positions whose generated token is half a UTF-8 character are not picked, because llama-server returns no probabilities for them.
          - It passes if shared ids agree within 1e-3, and every id present in only one list has a logprob within 1e-3 of that list's 256th. This allows harmless swaps at the rank-256 boundary.
          - Reported beside it, deciding nothing: whether the 256 ids are identical, and the difference between the cached route and an uncached full prefill.
          - **Amendment (2026-12-04, before any main-run data):** a first check on the 4B BF16 failed (8 of 20 positions within 1e-3, largest difference 0.011, no argmax changed).
            - **Suspected cause:** the first request of a call reused the cached state of the *previous call*. That is not the design above, where a cached request extends the one before it by exactly one token. Generation reads every prompt whole.
            - **Change:** the first request of every call now reads its whole prompt with the cache off. Only the following one-token requests use the cache. The cost estimate already assumed this.
            - **One retry:** the check runs again on all four 4B configs, with the same tolerance and rules. It covers the calls that failed and calls from the newer reference runs (`pilot-recheck/`). If any llama.cpp config fails, the fallback below applies and nothing is changed again. Both results are reported.
            - **Outcome (2026-12-04, before any main-run data):** the retry passed on all four 4B configs, with 20 of 20 positions in each of two call groups and a largest difference of 0. The cause is confirmed: the 12 failing positions of the first check were exactly those of calls whose first request had reused a cached state. The study uses the cached route (`docs/mechanism.md`), about 9.5 GPU-hours in all.
            - The main run still checks every config before its replay. A llama.cpp failure there, at any size, brings in the fallback for the whole study.
          - If it fails, every llama.cpp replay uses full prefill, never a mix with cached replays, and the fallback scope below applies to both runtimes.
      - **MLX:** the prompt is prefilled in 2048-token chunks, as in generation, then the reply tokens are forced **one at a time** through the model's own cache. Both runtimes are therefore scored the way they generate. The same check is run against an uninterrupted MLX generation, and a failure there stops the study step until it is explained.
      - **Fallback scope** (registered before the real check; designed from the reference trajectories' token ids, counts and timings, and the Week-1 parity margins):
        - The scored positions are fixed per size from the token classes of the shared set, before any quant is replayed:
          - *decision:* a simple random sample of 24 of each episode's decision positions (all, if it has no more);
          - *prose:* one simple random sample of 1,500 of the size's prose positions (all, if fewer);
          - *call-or-answer* (secondary): up to 4 per episode, drawn the same way;
          - no other position is scored.
        - The draws are Python's `random.Random(s).sample` over the positions in (episode id, seq, position) order, with s = `mechanism-fallback/4/<model>/decision/<episode id>`, `mechanism-fallback/4/<model>/reply/<episode id>` and `mechanism-fallback/4/<model>/prose`. The drawn positions and their sha256 are stored with the replays.
        - llama.cpp scores each chosen position with its own request that reads the whole prefix. MLX scores in one batched pass per call (256-position chunks), so both runtimes use their batched computation. Every comparison uses exactly the chosen positions.
        - The statistic, the margin bins and their merging, the bootstrap, the floors and the verdict are unchanged.
        - Estimated cost: 19 GPU-hours for the matched pair at all sizes, both runtimes, and about 5 more for the calibrated pair.
    - **Token classes:** by the reference's own token at each position. The shared parser's character spans are mapped to the HF tokenizer's offsets, and a token that touches a decision span counts as decision.
      - *decision:* the tool-call opener, the tool name, the argument values;
      - *prose:* reply text outside tool calls that contains a non-space character;
      - reported separately: call markup (keys and JSON punctuation), the first token of a reply that does not open a call (the call-or-answer choice), the stop token, and whitespace.
    - **Per position** (quant against the reference **of the same runtime**):
      - *margin:* the reference's top-1 minus top-2 logprob;
      - *top-1 flip:* the argmax differs, with ties going to the lowest token id;
      - *KL(ref ‖ quant):* over the reference's top-64 tokens plus one "rest" outcome. A token missing from the quant's 256 gets the 256th logprob, and the fraction of such cases is reported.
    - **Statistic:**
      - The margin bins are [0, 0.25), [0.25, 1), [1, 2), [2, 4), [4, 8) and [8, ∞). A bin with fewer than 30 prose positions is merged into its neighbour.
      - g(b) is the quant's flip rate over all prose positions in bin b.
      - For each episode, d is the mean over its decision positions of (flip − g(bin)).
      - **D** is the mean of d over episodes. D > 0 means decision tokens flip more than prose tokens the reference was equally sure of.
    - **Inference:**
      - The 95% CI is a percentile bootstrap with 10,000 resamples of episodes within strata, with g recomputed in each resample, and one random stream per claim id.
      - The sign-flip p is descriptive only (d is not symmetric under the null). It is outside the Holm family.
    - **Noise floor:** D computed between the two runtimes' references on the same positions, which differ only in numerics. floor(r) is max(|L|, |U|) of that D's CI, with runtime r's reference as "ref". The 9B uses the larger of the 2B and 4B floors for the same runtime.
    - **Verdict** (matched pair Q4_K_M and 4bit-gs32, on flips):
      - A (size, runtime) cell is supported if D > 0, the CI excludes 0, and D exceeds floor(r).
      - A size is supported if both of its runtimes are.
      - **H3 is supported if at least 2 of the 3 sizes are.**
    - **Secondary, deciding nothing:**
      - D for KL;
      - flip and KL rates per class (opener, name, value, call-or-answer);
      - the per-bin table;
      - D(MLX) − D(GGUF) per size;
      - the calibrated pair (2B, 4B);
      - the fractions of ties and missing tokens.
    - **Order and budget:**
      - The matched pair at every size first: 12 replays, an estimated 7.6 GPU-hours, plus about half an hour of route checks.
      - Then the calibrated pair: 4 replays, an estimated 2.2 hours.
    - **Code:** `samebits.mechanism` measures and writes the per-position records. `samebits.analysis` computes D, the CIs and the verdicts into `claims.json`.
18. **Sampler order and stop set (2026-12-03, from the pre-freeze fairness audit, before any main-run data).**
    - **The defaults differ.** llama.cpp applies top-k → top-p → min-p → temperature. mlx-lm applies top-p (on the full vocabulary) → top-k → temperature. So MLX sampled from a wider nucleus whenever the top-20 tokens held less than all the mass. Greedy parity could not show this.
    - **Both runtimes now use the reference implementation's order** (Hugging Face Transformers, also vLLM): temperature → top-k → top-p (renormalised over the surviving tokens) → min-p (0, a no-op).
      - llama.cpp gets it through the `samplers` list.
      - MLX gets it through our own sampler in `mlx_backend.py`. The pinned library is unchanged.
      - It is checked on the real servers by comparing llama.cpp's post-sampling candidate probabilities with ours on the same prompts.
    - **Stop set:** llama.cpp always ends generation on `<|fim_pad|>`, `<|repo_name|>` and `<|file_sep|>`. Both runtimes now stop on these, as well as on `<|im_end|>` and `<|endoftext|>`, and strip them the same way.
    - **Peak memory:** recorded the same way in both runtimes, as the lifetime maximum physical footprint of the process that holds the model (llama-server for GGUF, the proxy for MLX). The proxy's own footprint in GGUF runs is reported beside it as the Python overhead that the MLX number includes.
      - llama-server runs with `--load-mode none`. With its default (mmap), macOS leaves the mapped weights out of the footprint: the 4B BF16 and Q4_K_M files both showed 3.5 GB in the re-check.
      - Checked: with the setting, the 4B peaks are 13.2 GB (BF16) and 6.8 GB (Q4_K_M), and all 119 calls of the re-check replay token for token.
      - llama.cpp reserves the cache for the whole context window when it starts, and MLX grows it as needed. The two numbers are therefore each runtime's real peak in this study's setup, and not a comparison of weight sizes.
      - Every run starts its own llama-server, so its lifetime maximum belongs to that run, as it already does for MLX.
    - **Result of the sampler check** (4B BF16 and bf16, 235 token positions, `pilot-recheck/REPORT.md` §3):
      - Given llama.cpp's own log-probabilities, our MLX sampler keeps the same tokens at all 235 positions, with probabilities within 1e-6.
      - End to end, 4 of 235 positions keep one token more or fewer. All four sit within 0.01 of the top-p boundary, where small differences between the two runtimes' logits decide. This is a property of the runtimes, which H0-runtime measures, so it is reported and not tuned away.
    - **Pilot data:** the pilot ran with the old defaults. Its timing, cost, pipeline and scorer-agreement results stand. Its accuracy numbers are pilot-only, and the main run will not reproduce pilot items token for token.
19. **StateCarry version 2 (2026-12-03, after the pilot, before any main-run data).**
    - **Why:** version 1 is too easy to measure anything, and one of its tools is ambiguous.
      - **Ceiling:** in the pilot, the two references of each size scored 100% in 11 of the 14 (size, context length) cells. Decision 11 would exclude most of the benchmark, which leaves H4 untestable and weakens H1, H2 and H5.
      - **Ambiguity:** every reference failure was on `transfer_funds`. Its `to_account` argument had no description, and the final request named the account by nickname.
    - **What was seen:** the master session read the pilot's StateCarry results for every config, quantized ones included, when checking the report. Outside `transfer_funds`, no config of any kind failed an item (176 of 176). The change is therefore driven by the ceiling, not by any difference between formats, and every difficulty choice below uses reference models only.
    - **What stays the same:** 150 tasks (30 per context length; the 9B skips 64k), the five context lengths, one model call per task, the 2% length tolerance, exact-match scoring of one tool call, and generation from a fixed seed.
    - **What changes:**
      - The customer has several similar records (bookings, orders, tickets or accounts). Each has three values the model must carry.
      - The conversation changes some of those values: new values, swaps between two records, and undos. Superseded values stay in the history.
      - The final request names one record. The call needs its three **current** values, so all three must be right.
      - Every argument has a description that states its format. The request never uses a nickname where an identifier is expected.
      - Every event that matters comes in the first half of the conversation, and only filler follows. The mix of scenarios and levels is the same in every context length, so length is the only thing that varies (H4).
        - **Exception, found while building the tasks (before any model ran one):** at 4k, the events of levels 3 to 5 take up more than half of the conversation. There they come first, back to back, followed by at least four filler turns. So 4k differs in layout as well as in length, and H4 is also reported without the 4k bucket.
      - Rules that keep every task to one right answer: an undo never follows a swap of the same value and is never buried by a later change, the target's swap always affects the answer, and two records never swap the same value twice.
    - **Difficulty ladder:**

      | Level | Records | Changes |
      |---|---|---|
      | 1 | 2 | none |
      | 2 | 3 | 2: one to the target record, one to another |
      | 3 | 4 | 5: three to the target (two of them to the same field), two to others |
      | 4 | 4 | 6: level 3 plus one swap that involves the target |
      | 5 | 4 | 8: level 4 plus one undo on the target and one more swap |

    - **Choosing the levels:**
      - A separate development set is generated from its own seed: 6 tasks per level at 8k and at 32k, 60 tasks. None of them is used in the study.
      - Only the six references run it (2B and 4B at BF16/bf16, 9B at Q8_0/8bit), with the Decision 18 sampler.
      - Each (size, level) score pools the size's two references and both lengths: 24 episodes.
      - The study uses three consecutive levels, 10 tasks of each per context length. A triple qualifies if every size's mean score over its three levels is between 15% and 90%.
      - Among the qualifying triples, the one whose mean over the three sizes is closest to 60% is used. A tie goes to the easier triple. If none qualifies, the ladder is revised and the revision is logged here.
      - The development scores are published with the dataset.
      - **Outcome (2026-12-04): levels 2, 3 and 4.** Mean scores: 2B 15.3%, 4B 63.9%, 9B 75.0%, overall 51.4%. It is the only triple that qualifies: 1-2-3 is too easy for the 9B (93.1%) and 3-4-5 too hard for the 2B (9.7%). Scores: `data/statecarry/statecarry-v2-dev.md`.
        - The 2B passes the 15% bound by one episode (11 of 72). Its references scored 7 of 36 at 8k and 4 of 36 at 32k, so some of its context lengths may fall below Decision 11's 10% floor in the main run. They would then be reported but left out of the pooled tests, as registered. The rule was applied as written and the ladder was not adjusted for this.
    - **Failure types** (descriptive): a wrong argument is labelled *superseded* (an old value of the right record), *other record*, *near miss* (a filler value) or *other*.
      - **Counting:** the four labels count wrong arguments, so one episode can add up to three.
      - **Looked up again:** a model that calls the lookup tool of the record's type instead of the requested action fails, because each task is one model call and the request asks for the action. These episodes are counted separately, as *looked up again*. Every other failed episode without a labelled argument is counted as *other failure*. In the development run they were 5 of the 4B's 50 failures, all at 32k, and none at the 2B or 9B.
    - **Study set (2026-12-04):** `data/statecarry/statecarry-v2.json`, sha256 `a975eca01aa5a1130061d63fe6107b332a43f33536cafcb84d8060fbfeab3ec0`. It has 150 tasks, 10 per level and context length, and shares none with the development set. The master's separate solver, which reads only the conversations, agrees on 150 of 150 answers.
    - Version 1 stays in the repository, because the pilot used it.

---
20. **τ² step limit (2026-12-03, before any main-run data).**
    - A conversation ends after **200 steps**, τ²-bench's own default, and at most 10 tool errors. Reaching the limit is scored as a failure, and the share of conversations that reach it is reported for every config.
    - **Why it is stated here:** the pilot used 100, an adapter default that nobody had chosen. No pilot conversation reached it, because the pilot's telecom tasks had only 3 or 4 faults. In the re-check, a 9-fault task reached it on both 4B references while still being worked on. 8 of the study's 20 telecom tasks have 5 to 9 faults, so a limit of 100 would cut off many of them.
    - **Check at 200 steps** (4B BF16 GGUF, `pilot-recheck2/`): the same 9-fault conversation, identical up to step 100, ended by itself at 116 messages with the task solved. A limit of 100 had scored it as a failure.
    - The choice follows the benchmark's default and not any config's score. Only the two references have been run on a task that reaches the limit.

## 1. Question

At the same effective bits-per-weight, does the quantization *format* (Apple MLX vs llama.cpp GGUF) of the same checkpoint change how well a local model works as a tool-using agent? If it does, which decisions break?

**Why it is open (Dec 2026).** Several 2026 preprints show that quantization damages agent behavior in ways aggregate scores hide:
- Whether-to-call decisions drift toward inaction at 3 bits.
- Hallucinated tool calls rise at 4 bits.
- There is a drop-off between Q4_K_M and Q5_K_M.

None of these compares MLX and GGUF quants of the same weights on agent tasks. The closest work is an Apple Silicon study on IFBench, which is not agentic and found differences within noise. There is also an untested public claim that MLX affine 4-bit breaks long-context agent work. See `READING_LIST.md`.

## 2. Hypotheses

Notation: for a model *m* and runtime *r*, **damage**(*q*) = score(reference_r) − score(*q*). The reference is BF16 for 2B/4B and 8-bit for 9B, measured *within the same runtime*. The **format effect** at a matched-size tier is damage(MLX quant) − damage(GGUF quant). This difference-in-differences removes any constant runtime offset.

| ID | Hypothesis | Supported if |
|---|---|---|
| H1 | At matched measured size (~5 bpw), plain MLX 4-bit (gs32) shows more agent damage than plain GGUF Q4_K_M | format effect > 0, 95% CI excludes 0, and the effect exceeds the noise floor, on at least 2 of 3 benchmarks. Secondary, labelled default-recipe: Q4_K_M vs 4bit-gs64. Robustness: the 4B bit-width curves compared at common bpw |
| H2 | Calibration closes most of that gap (2B, 4B) | \|format effect\| of Q4_K_M-imat vs DWQ-gs32 < half the H1 effect (format × calibration interaction in the 2×2) |
| H3 | Damage concentrates on decision points: tool-call recall/abstention, argument values and format validity degrade more (relative to the reference) than final-answer quality on no-tool items | under teacher forcing, quant top-1 flips at decision tokens exceed those at prose tokens the reference was equally sure of, beyond the noise floor, in both runtimes at ≥ 2 of 3 sizes (Decision 17). The failure composition is descriptive |
| H4 | The format effect grows with context length | positive slope of format effect vs. log(context) on StateCarry |
| H5 | Effects shrink with model size (2B > 4B > 9B) | monotone ordering of damage at the 4-bit tier |
| H0-runtime | BF16 llama.cpp and BF16 MLX are interchangeable | parity gates G1–G4 pass, and BF16-vs-BF16 benchmark differences are within the noise floor |

Null results are reported with the same prominence as positive ones.

## 3. Design

### 3.1 Models
The Qwen3.5 dense instruct models at **2B, 4B and 9B** (Apache-2.0, Feb 2026). Revisions are pinned in `configs/models.yaml`. One family means size is the only thing that changes along the ladder. These are hybrid models: 3 of every 4 layers are Gated-DeltaNet linear attention. That makes long contexts cheap, and how quantization treats those layers is itself part of the finding. Only the text model is used; the vision tower is dropped.

### 3.2 Runtimes (pinned)
| | Version |
|---|---|
| llama.cpp | v1.1.0, commit `1715275`, Metal build |
| mlx / mlx-lm | 0.32.5 / 0.32.2 |
| GGUF converter env | transformers 4.57.6, torch 2.11.0 |
| Hardware | MacBook M5 Pro, 24 GB unified memory, macOS 27.0.1 |

No upgrades during the study. Any forced change is logged in §8.

### 3.3 Quantization grid
See `configs/grid.yaml`. All quants are produced by us from the pinned BF16 checkpoint. Imatrix and DWQ use **the same calibration corpus**: tulu-3-sft-mixture, 512 samples, seed 0. Effective bpw is measured from the files and is the x-axis of every plot.

### 3.4 Controls (the parity proxy)
Every request goes through `samebits.proxy`:
- **Prompt:** the original HF chat template and tokenizer. Identical token IDs reach both runtimes, never a runtime's own template.
- **Output:** decoded by the same HF tokenizer and parsed by one shared tool-call parser (`samebits/toolparse.py`).
- **llama.cpp:** one slot, prompt cache off, all layers on GPU, flash attention on, and only the samplers we set (top-k, top-p, min-p, temperature).
- **MLX:** in-process `generate_step` with the same sampler settings.
- **Thinking mode:** off for the primary analysis (`enable_thinking=false`). Thinking-on is an optional secondary arm on the 4B only.
- **Tool choice:** never forced. No constrained decoding: we measure raw model behavior.
- **Logit precision (found in Week 1).** MLX produces bfloat16 logits while llama.cpp produces float32, so MLX has exact ties among top tokens. The primary analysis uses each runtime as shipped; within-runtime damage absorbs this offset. **Sensitivity arm (decided):** MLX with the final norm and LM head in float32, on the 4B only, run last.

### 3.5 Sampling
- **Primary:** Qwen3.5's recommended non-thinking settings: temperature 0.7, top_p 0.8, top_k 20, min_p 0, applied in the order temperature → top-k → top-p in both runtimes, with the same stop tokens (Decision 18). Each config runs once (run_seed 0); the noise-floor reruns use run_seed 1 (Decision 9). The per-request seed is derived from (run_seed, prompt), so a given prompt gets the same seed in every config.
- **Deviation from the model card:** presence_penalty 1.5 is **not** applied. The two runtimes implement penalties differently, which would break parity.
- **Secondary:** greedy, 1 run.

### 3.6 Benchmarks
1. **BFCL v4.** Multi-turn (base, miss-func, miss-param, long-context), relevance/irrelevance and live categories. The primary metric is the official accuracy per category.
2. **τ²-bench.** Retail, airline and telecom. The primary metric is pass^1. pass^2 is reported for the references that have two runs. The user simulator is fixed for all configs: a Gemini model via API, pinned to a stable model ID (never a `-latest` alias), temperature 0. Its exact model ID and every simulator turn are recorded in the run manifest and traces. Replies are cached on the full conversation so far, so the simulator is a deterministic function of the conversation for every config alike: identical conversations get identical replies. The API's own nondeterminism enters only the first time a conversation prefix is seen, and it is a stated limitation. Scoring is judge-free (decision 6): no paid model grades anything.
3. **StateCarry version 2 (ours, 150 tasks, Decision 19).** The final tool call needs three current values of one record. Earlier turns looked the record up and then changed it, and those turns are buried under N filler tool turns. Context lengths are 4k, 8k, 16k and 32k, plus 64k for the 2B and 4B. It is generated from a fixed seed and published.
4. _Stretch:_ a 30-task SWE-bench Verified subset with mini-SWE-agent, best and worst 4-bit quant only.

## 4. Outcomes

| Level | Metric | Definition |
|---|---|---|
| Outcome | accuracy / pass^k | official benchmark scoring, lenient parse |
| Outcome (strict) | strict success | success AND `strict_ok` on every turn (no format deviation) |
| Decision | tool-call recall | called ≥1 tool on items that need one |
| Decision | abstention | made no call on items that need none |
| Decision | wrong tool / hallucinated tool | name not expected / `unknown_tool` |
| Decision | argument accuracy | exact match of typed arguments vs. ground truth |
| Format | malformed rate | any parser diagnostic (unclosed tags, bad JSON, format drift, type errors) |
| Process | loops, turns-to-finish, recovery after an injected tool error | from traces |
| Mechanism | decision-token divergence | replay reference trajectories under teacher forcing and measure KL and top-1 flips at decision tokens (tool-call opener, tool name, argument values) vs. prose tokens |
| Efficiency | GB on disk, peak memory, prefill and decode tok/s at 4k and 32k | measured on the same machine, nothing else running |

## 5. Analysis plan

- **Unit:** the item, one run per config (Decision 9). Score = success (0/1).
- **Format effect per item:** (ref_MLX − q_MLX) − (ref_GGUF − q_GGUF). The estimate is its mean over items.
- **Inference:** paired bootstrap 95% CIs (10,000 resamples of items, stratified) and a sign-flip permutation test on the item-level effects (10,000 permutations). For a single quant-vs-reference contrast, this test is McNemar's exact test, so McNemar is not run separately (Decision 16).
- **Noise floor (placebo):** the same statistic computed between run seeds 0 and 1 of the *same* reference config, on the noise-floor half of the items. The floor is the larger absolute end of the placebo's 95% CI (Decision 16). An effect counts as real only if its CI excludes 0 **and** it exceeds the floor.
- **Model:** mixed-effects logistic regression on seed-0 episodes, `success ~ runtime × {ref, q4} × size + (1 | item)`. It is secondary and descriptive (Decision 16).
- **Multiple comparisons:** Holm correction across the 12 core tests: H1 per size × benchmark, and the H2 interaction (Decision 16).
- **Reporting:** effect sizes with CIs first, p-values second. Every figure caption states the hardware and versions.

## 6. Runtime-parity gate (must pass before any benchmark run)
`scripts/run_parity.sh` compares BF16 llama.cpp and BF16 MLX on fixed prompts:
- **G1:** identical tokenization.
- **G2:** the backend evaluated exactly the prompt tokens we sent.
- **G3:** identical prompts in both runs.
- **G4:** each runtime is deterministic on greedy reruns.

Also reported: greedy exact-match rate, the top-2 margin where outputs diverge (near-ties mean benign numerical noise), decision agreement and logprob deltas. If a gate fails, the cause is fixed and the fix is logged before anything else runs.

**Result for Qwen3.5-4B (2026-12-01): all gates pass.**
- Same tool on 15/15 prompts; same tool and arguments on 14/15; token-identical output on 11/15.
- Every divergence is an exact bf16 tie in MLX's logits.

Details are in `results/parity/NOTES.md`. The 2B is checked the same way when it is downloaded. The 9B has no BF16 in memory, so its 8-bit references are checked instead.

## 7. Exclusions and stopping rules
- Items whose *reference* config fails because of a harness or infrastructure bug are fixed during the pilot. The item list is frozen at registration. No item is removed after results are seen.
- Retries only for infrastructure failures (crash, timeout, OOM). Every retry is logged and none is ever conditional on the answer.
- Tiers run in order (T1, noise floor, T2, T3, T4). If time runs out, later tiers are cut whole, and that is reported. Items are never cut within a tier.

## 8. Deviations log
| Date | Change | Reason |
|---|---|---|
| 2026-12-05 | **A BFCL or τ² conversation that would cross the registered 65,536-token window (Decision 15) ends there and is scored as failed.** The run goes on. Before this change, such a request stopped the whole batch as a harness error. In BFCL, the item's answer is recorded as an inference error, which the official scorer marks wrong. In τ², the episode gets reward 0 with termination reason `context_window_exceeded`, the rule τ²'s own evaluator applies to any premature end. The proxy now enforces the window for every config, whatever the server's own context size. Before, a 2B or 4B server sized for StateCarry's 64k bucket (69,632) allowed a little more room than a 9B server (65,536). Overflows are counted per config and reported as a process metric. Code: `proxy.py` (`--window`), `runner.growing_windows`, both adapters, tests in `tests/test_context_window.py`. | The first main-study run (`qwen35-4b/gguf/BF16`, BFCL, seed 0) stopped at item 180 of 216. In `multi_turn_long_context_117`, a long-context tool output took the prompt from 52,832 to 84,573 tokens. The pilot's few items never came near the window, so Decision 15's sizing did not catch this. This follows official BFCL, which records any inference error as that item's answer and continues. No score from the stopped run was computed or seen, and no quantized config had run. The failed run is kept, marked `failed`, and redone from the start under this rule. |
