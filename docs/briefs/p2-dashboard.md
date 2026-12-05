# Brief: p2-dashboard (Phase 2, dashboard v0)

**Goal:** a static web dashboard in `site/` that reads the study's own files: `data/items.parquet`, `runs/*/run.json`, traces and `artifacts/*.manifest.json` (`docs/CONTRACTS.md` §3–§8).
- It runs locally during data collection.
- At publication it goes onto a personal website with no server, so every trace behind a claim can be opened.

## Stack
- Vite + TypeScript, DuckDB-WASM for queries, and Observable Plot or Vega-Lite for charts.
- Traces are big. A small export script (`site/scripts/export.py`) slices them into per-episode JSON for the item view.

## v0 views (build fully)
1. **Run health:**
   - progress per config × bench × seed;
   - failures and retries;
   - canary status;
   - tok/s and peak memory;
   - Gemini spend from `runs/api_ledger.jsonl` against the cap.
2. **Item diff:**
   - pick an item and seed;
   - the reference, GGUF and MLX trajectories side by side;
   - the first divergent tool call highlighted;
   - parser diagnostics shown.

## Stubbed (layout only, filled in during Phase 5)
Frontier, Gap matrix, Token lens, Provenance (`PLAN.md` §4).

## Visual identity (fixed)
| Element | Style |
|---|---|
| GGUF | blue |
| MLX | orange |
| Reference | gray |
| Noise band | light gray |
| Calibrated variants | same hue, dashed |

## Data until real runs exist
- Generate a small **synthetic fixture dataset** that follows the contracts exactly.
- Always show a visible "FIXTURE DATA" banner while it is in use. Fake numbers must never look real.

## Done when
- `npm run build` gives a static bundle.
- It opens locally, and both v0 views work on fixture data.
- Your final report includes a screenshot.

**Final report:** the commands and the files you touched. Touch only `site/`.
