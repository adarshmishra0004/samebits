# Brief: p1-models (Phase 1, build the model files)

**Goal:** every configuration in `configs/grid.yaml` exists for `qwen35-4b`, `qwen35-2b` and `qwen35-9b`, each with a manifest (`docs/CONTRACTS.md` §4), a measured bpw and a passed canary.

**Order:** 4B first (it is the core model), then 2B, then 9B. Check free disk space before each big step.

## Steps
1. **Downloads (already approved).** `Qwen/Qwen3.5-2B` and `Qwen/Qwen3.5-9B` at the pinned revisions in `configs/models.yaml`, via the existing `scripts/fetch_and_convert_bf16.sh` pattern.
   - Calibration data: one parquet shard of `allenai/tulu-3-sft-mixture`. State the exact file and size in your log before downloading.
   - Keep 512 samples (seed 0) and render them with the HF chat template. Save them two ways: text for imatrix, JSONL for DWQ. Record the sha256.
2. **References.**
   - BF16 GGUF and BF16 MLX for 2B (4B already exists).
   - 9B: BF16 GGUF on disk only, as the source for quantizing. Never load it. Its references are Q8_0 and MLX 8bit.
3. **GGUF quants** with `third_party/llama.cpp` (`llama-quantize`, `llama-imatrix`).
   - The imatrix runs from BF16 where it fits.
   - **9B BF16 does not fit in GPU memory.** Try `-ngl` partial offload. If that's impractical, stop and ask the master: computing the imatrix from Q8_0 is a design choice.
4. **MLX quants** with `mlx_lm`, exactly as in `grid.yaml`.
   - DWQ needs the full-precision teacher, which may not fit for the 9B. Try it, measure peak memory, and if it doesn't fit, record why and ask the master. Don't improvise a substitute.
   - The `4bit-gs64-fp32head` arm is a load-time patch, not a new file. Write its manifest so it points at the `4bit-gs64` files.
5. **Manifest per config** (`src/samebits/artifacts.py`):
   - sha256 of every file;
   - `bpw_all` and `bpw_linear` measured from the file's tensors, not from names;
   - the exact command and tool versions.
6. **Canary per config.** Serve it through `samebits.proxy` and run the parity fixtures' 3 tool prompts and 2 chat prompts, greedy.
   - Pass = a stop token is reached, the parser is strict-clean, and a tool call appears where one is expected.
   - Record it in the manifest. This is a smoke test, not a result: never compare configs here.
7. **Summary.** Write `artifacts/SUMMARY.md`: a table of config × size × GB × bpw_all × canary.

## Rules
- **Long jobs:** run them in the background under `caffeinate -i`. Keep `artifacts/build.log` with the commands and timings.
- **No speed or quality measurements:** other sessions share the GPU right now.
- **Files:** touch only the files you own (`docs/CONTRACTS.md` §0).

## Done when
Every grid config × size has a manifest with sha256, bpw and a passed canary, **or** a one-paragraph reason (with numbers) why it can't be built. Tests for the bpw and manifest code pass.

**Final report:** the SUMMARY table, anything you need the master to decide, and the files you touched.
