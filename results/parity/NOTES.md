# Week 1 parity result: Qwen3.5-4B, BF16 llama.cpp vs BF16 MLX (2026-12-01)

Full table: [`qwen35-4b-parity-report.md`](qwen35-4b-parity-report.md). Raw generations: the two `.jsonl` files next to it.

**Setup:** 15 fixed prompts (tool calls, no-call, clarification, multi-turn, ~3k-token context, plain chat), greedy, 256 max tokens, 2 reruns per runtime, top-5 logprobs. Run through the shared template, tokenizer and parser.

## Verdict: the plumbing is fair, so the study can proceed

| Check | Result |
|---|---|
| G1 tokenizer parity (7 stress strings + 15 rendered prompts) | pass |
| G2 runtime evaluated exactly the tokens sent | pass |
| G3 identical prompts | pass |
| G4 each runtime bit-identical on rerun | pass |
| Stop token | `<|im_end|>` in 30/30 generations on both runtimes |
| Parser | 30/30 strict-clean on both runtimes |
| Same tool chosen | 15/15 |
| Same tool calls *and* arguments | 14/15. The one split is free-text title wording ("Flight EK501 from BOM to DXB" vs "Flight EK501 to DXB") |
| Token-identical output | 11/15 |
| Decode speed, BF16 | ~30 tok/s on both (M5 Pro) |

## Finding to carry into the study: MLX logits are bfloat16

- **What we saw.** Every one of MLX's logprobs is exactly representable in bfloat16. Only 3% of llama.cpp's are, because it produces float32 logits.
- **Consequence.** All 4 output divergences happen where MLX has an **exact tie** between its top two tokens (margin 0.000). MLX breaks the tie by token index. llama.cpp resolves the same spot in float32, with margins of 0.00–0.09 nats. Example: after "31°C and", llama.cpp has `' a'` −0.7794 vs `' '` −0.7794, while MLX has both at −0.75.
- **So the BF16-vs-BF16 differences are precision, not a pipeline bug.** The mean |Δ logprob| on the shared prefix is 0.012 nats (p95 0.062), which is about one bf16 step at those magnitudes.

**Implications:**
1. This is a constant *runtime* effect that applies to every MLX config, since quantized MLX models also keep bf16 activations. The pre-registered estimand compares damage relative to each runtime's *own* BF16 reference, so it is not counted as a quantization effect.
2. Under greedy decoding, MLX breaks near-ties more often. With temperature 0.7 sampling (the primary setting) this matters much less, but the greedy secondary analysis should report tie frequency per runtime.
3. Optional sensitivity arm: MLX with the final norm and LM head computed in float32 (see PREREGISTRATION §3.4, [DECIDE]).

## Side observation (model quality, not parity)
On `mt_chain` both runtimes booked EK501 ($212) although the user asked for the cheapest flight (AI983, $189). Identical mistakes across runtimes are what parity should look like, and this is the kind of item where quantization may change behavior.
