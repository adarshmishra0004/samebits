# Week 1 reading list

Read in this order. For each paper, fill in the "take" column: what it measured, what it missed, and the sentence you'll cite.

| # | Paper | Why it matters here | What to extract | Your take |
|---|---|---|---|---|
| 1 | [Flat Score, Amplified Failures: How the Error Budget Masks Damage in Quantized LLM Agents](https://arxiv.org/html/2607.27275v1) | Closest framing: 4-bit damage hidden by flat scores | which quant formats and runtimes; their behavior metrics; how they define hallucinated calls | |
| 2 | [Which Decisions Low-Bit Quantization Breaks, and How to Predict Them](https://arxiv.org/html/2608.06564v2) | Whether-to-call drift at 3 bits; predicts which decisions break | their decision taxonomy (reuse it for H3); GGUF settings | |
| 3 | [Q4_K_M or Q5_K_M for agents? 19,200 paired results](https://huggingface.co/blog/pbhappliedsystems/q4-k-m-vs-q5-k-m-for-agents) | GGUF-only cliff between Q4 and Q5; paired design | capability list and paired stats (a template for ours) | |
| 4 | [Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon](https://arxiv.org/pdf/2610.31479v1) | The only MLX-DWQ vs GGUF quality comparison (IFBench, not agentic) | exact quant recipes, chips, the "within noise" result we extend | |
| 5 | [Choosing Quantized Code LLMs by File Size and Energy per Solved Task](https://arxiv.org/pdf/2611.17605) | MLX 4-bit losses at 1.5B/3B but not 7B on code | size dependence (motivates H5); how they measured file size | |
| 6 | [What Does a Harness Buy? Tokens, Mostly](https://arxiv.org/abs/2610.04433) | Methodology: rerun noise floor, flip rates | how they compute flip rate; detection limit (~5 pts on 445 tasks) | |
| 7 | [Quantization Thresholds Replicate, Failure Modes Do Not](https://arxiv.org/pdf/2609.32042) | Failure modes vary across models: a warning for generalizing | which failure categories they used | |
| 8 | [GitHub issue: MLX affine 4-bit vs GGUF on long-context agent work](https://github.com/evanwtf/local-llm/issues/855) | The open claim H4 tests | the exact claim, the models involved, what evidence would settle it | |

Background (skim): [MLX vs GGUF: how 4-bit quantisation really works](https://tensorfoundry.io/blog/mlx-vs-gguf-quantisation) (a vendor blog, so treat its numbers with care), and the BFCL v4 and τ²-bench docs (scoring rules).

**Novelty re-check.** Search arXiv and Hugging Face blogs for "MLX GGUF agent", "MLX quantization tool calling" and "DWQ agent" at the end of Week 1 and again in Week 5. Record the date and result here:

| Date | Query | New relevant work? |
|---|---|---|
| | | |
