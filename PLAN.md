# samebits: research plan

Four things are planned here: how the study is built, how every number is proven, what is measured, and how the results are presented. Hypotheses and statistics live in [`PREREGISTRATION.md`](PREREGISTRATION.md). This file covers how the work gets done and shown.

---

## 1. Architecture: six layers, one direction of flow

```
 ① ARTIFACTS        ② ORCHESTRATION       ③ CAPTURE            ④ SCORING            ⑤ ANALYSIS           ⑥ PRESENTATION
 pinned models  ──▶ run spec → runner ──▶ proxy writes    ──▶ pure function   ──▶ stats + figures ──▶ paper, dashboard,
 + manifests        (resumable, ordered   hash-chained        traces → items      → claims.json        LinkedIn, video
 (sha256, bpw)      by priority)          traces              table (Parquet)      (every number)
```

| Layer | What it does | Output (the "state" we keep) |
|---|---|---|
| ① Artifacts | Builds every quant from the pinned BF16. Records the exact command, tool versions, sha256 and **measured bpw**. | `artifacts/<model>/<config>.manifest.json` |
| ② Orchestration | `samebits run spec.yaml`. Loops configs × benchmarks × seeds: starts the server and proxy, runs the benchmark, stops. Resumable. Runs the most important cells first. | `runs/<run_id>/run.json` |
| ③ Capture | The proxy (already built) logs every model call. **New:** each event gets the benchmark item and turn IDs (via request headers) and the hash of the previous event. | `runs/<run_id>/trace.jsonl.zst` |
| ④ Scoring | Turns raw traces into one row per (config, seed, item). Uses the official scorer plus our decision and format metrics. Rescoring never needs the model. | `data/items.parquet` |
| ⑤ Analysis | Noise floor, paired bootstrap CIs, sign-flip permutation tests, mixed model, Holm (PREREGISTRATION Decision 16). Every number the paper cites is written to one file. | `data/claims.json`, `figures/*.svg` |
| ⑥ Presentation | Paper, an interactive dashboard, the LinkedIn package, and later the video. All of them read only from ④ and ⑤. | `paper/`, `site/` |

**The rule that makes it research grade:** data only flows left to right. Nothing in ⑥ is typed by hand. A number exists in the paper only if it exists in `claims.json`.

**Storage:** Parquet files queried with DuckDB. That is one file format for scoring, the analysis and the dashboard, with no database server to run.

---

## 2. Proof: how a reader can trust every number

| Mechanism | What it proves | How |
|---|---|---|
| **Frozen before data** | We didn't move the goalposts | Git tag `prereg-v1` covers the pre-registration, the item lists and the analysis code. Its timestamp comes before the first run. Optional: archive it on Zenodo or OSF. |
| **Content hashes** | The exact files we tested | sha256 of every model file, item list, prompt and config, kept in the manifests |
| **Run manifest** | The exact conditions | Code commit (plus a hash of any uncommitted diff), lockfile hash, runtime versions, macOS, chip, RAM, power source, start and end time |
| **Hash-chained traces** | Nothing was edited or deleted afterwards | Each trace event stores the hash of the one before it. Each run's final hash goes into a public `LEDGER.md` commit the same day. |
| **Canary prompts** | The machine didn't drift (throttling, an update) | 5 fixed greedy prompts at the start and end of every session must be bit-identical. A mismatch stops the batch. |
| **Replay audit** | The outputs are reproducible | After collection, 1% of calls are chosen at random and re-run. They must give identical tokens (gate G4 at scale). |
| **One-command verify** | Anyone can check all of the above | `samebits verify` checks the hash chains, recomputes `items.parquet` from the traces, rebuilds `claims.json`, and diffs it against the published one. The diff must be empty. |
| **Data release** | Others can audit it | Traces, items and manifests are published as a dataset with a DOI (Zenodo, or Hugging Face Datasets). |

---

## 3. Metrics, in tiers from headline to deep

**Two headline numbers, readable by anyone:**
- **Agent retention (%)** = quant score ÷ the same runtime's reference score. Example of the form: "MLX 4-bit keeps 91% of the agent skill; GGUF Q4_K_M keeps 96%."
- **Format gap (pp)** = damage(MLX) − damage(GGUF) at matched bpw, with a 95% CI. This is the H1 answer.

| Tier | Metrics | Answers |
|---|---|---|
| 1. Outcome | BFCL accuracy · τ² pass^1 (pass^2 for the references) · StateCarry accuracy · strict success | Does it still do the job? (H1, H2, H5) |
| 2. Decision | tool-call recall · abstention · wrong or hallucinated tool · argument exact-match | Which decision broke? (H3) |
| 3. Format | malformed-call rate, by type (unclosed tag, bad JSON, type error, drift) | Is it a "can't write the call" problem? |
| 4. Process | turns to finish · loops · recovery after an injected tool error | Does it fall apart over many steps? |
| 5. Mechanism | KL divergence and top-1 flips at decision tokens vs prose tokens (teacher forcing) | *Why* it broke (H3) |
| 6. Long context | accuracy vs context length, 4k–64k | Does memory fail first? (H4) |
| 7. Cost | GB on disk · peak RAM · prefill and decode tok/s | Is the trade-off worth it? |

**Per-item flip accounting**, the most intuitive view of damage:
- **broke** = the reference solved it, the quant failed;
- **fixed** = the reference failed, the quant solved it;
- **net damage** = broke − fixed.

Only flips above the seed-to-seed noise floor count.

---

## 4. Dashboard (the trace UI)

A static web app (DuckDB-WASM reading the Parquet files). The same build runs locally during collection and goes onto your website at publication, so readers can open any trace behind any claim.

| View | Shows | Used for |
|---|---|---|
| **Run health** (live) | Progress per cell, crashes and retries, canary status, tok/s, memory, ETA | Catching bugs during collection |
| **Frontier** | Score vs bpw, one line per format, faceted by size, noise band shaded | The headline result |
| **Gap matrix** | A heatmap of configs × benchmark categories, colored by damage | Where differences live |
| **Item diff** | One item: the reference, GGUF and MLX trajectories side by side, with the first divergent tool call highlighted | The story, and the video's best footage |
| **Token lens** | Token-level logprobs and margins around a decision point | The mechanism (H3) |
| **Provenance** | Click any number to see its run manifest, hashes and trace lines | Proof |

**Fixed visual identity**, used the same in figures, dashboard and video: GGUF = blue, MLX = orange, reference = gray, noise band = light gray. Calibrated variants use the same hue, dashed.

---

## 5. The paper: crisp by design

**Layered reading:** a reader gets the point at whatever depth they stop.

| Time | What they read |
|---|---|
| 10 s | Title + Figure 1 + a one-sentence answer |
| 1 min | TL;DR box: 3–5 findings + a "which file should I use?" table |
| 5 min | Figures with captions that stand alone |
| 20 min | Full paper, about 8 pages |
| Unlimited | Dashboard + data + `samebits verify` |

**Outline.** Every results section opens with its answer in bold, for example: "**H1: supported.** MLX 4-bit loses X pp more than Q4_K_M (95% CI …)."

1. TL;DR box + Fig 1 (frontier)
2. Why this matters (½ page) + 3 contributions
3. Setup (1 page): Fig 2 the fair-comparison pipeline · grid table · benchmarks table
4. Result per hypothesis: Fig 3 format-gap forest plot (H1/H2) · Fig 4 error composition (H3) · Fig 5 decision-token divergence (H3) · Fig 6 accuracy vs context length (H4) · Fig 7 size ladder (H5)
5. One real trace, side by side (the "booked the wrong flight" moment)
6. Practical guide: a recommendation table by Mac RAM (8 / 16 / 24 / 32+ GB) · Fig 8 cost vs score Pareto
7. Limitations and threats to validity
8. Reproducibility: hashes, DOI, `samebits verify`
9. Appendix: full tables, parity, deviations log

**Built from code:** the paper is Markdown or Typst. Figures and numbers are pulled in from `figures/` and `claims.json`, and `make paper` rebuilds everything.

**Publishing package (cut from the same sources):**
- PDF on your website and arXiv
- Public dashboard
- Repo + dataset DOI
- LinkedIn: one post + a 6–8 slide carousel (Fig 1, the gap, one trace diff, the recommendation table)
- Explainer video later, built from dashboard footage

---

## 6. Phases and gates

Each phase ends with a **gate**: a checkable condition that must hold before the next phase starts.

| Phase | When | Work | Gate (done when…) |
|---|---|---|---|
| **0 Foundation** ✅ | Week 1 | Toolchain, proxy, parser, parity, pre-registration draft | All parity gates pass on 4B BF16 ✅ |
| **1 Lock the design** | Week 2 | Resolve the 5 [DECIDE] items · download 2B/9B + calibration data (needs your OK) · build all quants with manifests and measured bpw · benchmark adapters (BFCL, τ², StateCarry generator) | Every config loads, passes the canaries, and has a manifest |
| **2 Evidence infrastructure** | Week 2–3 | Item and turn IDs in traces · hash chain · run manifests · runner · scoring to Parquet · dashboard v0 (run health + item diff) · `samebits verify` | A 10% pilot runs end to end, our scoring matches the official scorers, `verify` passes, and the **compute budget is measured** |
| **3 Freeze** | End of week 3 | Fix the item lists and finalize the grid from the pilot budget · tag `prereg-v1` · make it public | The tag is public before any main run |
| **4 Collect** | Weeks 3–5 | Overnight batches in priority order (below) · canaries every session · deviations logged | T1 and NF cells complete, `verify` passes, ledger hashes committed |
| **5 Analyze** | Week 5–6 | Stats pipeline · figures · `claims.json` · teacher-forcing mechanism study · full dashboard | `verify` reproduces `claims.json` byte for byte |
| **6 Write and publish** | Week 6–7 | Paper · public dashboard · dataset DOI · LinkedIn post + carousel | You've read it in 10 s / 1 min / 20 min and each layer works |
| **7 Explainer video** | Later | Script from the TL;DR · dashboard screen footage · narration | — |

**Compute budget (measured 2026-12-02, revised for speed).** The time is set by re-reading long prompts, because the prompt cache stays off (Decision 13). On the 4B at full precision, one call took about 5 s per StateCarry item, 69 s per BFCL multi-turn item and 113 s per τ² task. Each config runs **once**, and the statistics use more items rather than repeats (Decision 9). Runs execute in tiers, so a partial run still answers the main question:

| Tier | What | Machine time |
|---|---|---|
| **T1** | Main question + size ladder: both references, Q4_K_M, 4bit-gs32, 4bit-gs64 for 2B / 4B / 9B. BFCL + StateCarry for all sizes; τ² for 2B and 4B | ≈ 2.3 days |
| **NF** | Noise floor: a second run of the four 2B/4B references on half the items | ≈ 0.3 days |
| **T2** | Calibration 2×2 + second matched pair (Q4_K_M-imat, DWQ-gs32, IQ4_XS-imat, mixed_4_6), 2B and 4B; BFCL + StateCarry | ≈ 0.5 days |
| **T3** | 4B bit-width curve, both formats (the headline frontier figure); BFCL + StateCarry | ≈ 0.8 days |
| **T4** | 4B fp32-head mechanism arm | ≈ 0.1 days |

The H3 teacher-forcing study (Phase 5, PREREGISTRATION Decision 17) adds about 0.4 days: an estimated 7.6 GPU-hours for the matched pair, 2.2 for the calibrated pair and half an hour of checks.

That is about **4 days of unattended machine time**, down from 14. The pilot projects 69.5 machine-hours, or up to about 85 with the 10-minute cooling breaks. The runner works by itself and resumes after any interruption, so Claude is barely used during collection. Gemini is used only for τ² on the 2B and 4B: about 720 simulated conversations, projected at **about $12 to $19**. The pilot measured $0.033 per telecom conversation on tasks with 3 or 4 faults; at the 200-step limit (Decision 20), a 6-fault task cost $0.044 and a 9-fault task $0.084. The high figure assumes that every task with 7 or more faults runs to 200 steps in every config (about $0.22 each). The first estimate of $5 was too low. Repeated conversations come from the cache.

**Considered and rejected:** turning the prompt cache on would save roughly another 40%. It would break per-call reproducibility and needs new parity checks on a hybrid recurrent model, so the speed is not worth the proof.

The Phase 2 pilot measures the real hours per cell. The frozen grid is whatever fits the budget, chosen *before* any results are seen.
