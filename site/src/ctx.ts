import type { Bundle } from "./types";

/** What the app gives every view. */
export interface Ctx {
  bundle: Bundle;
  /** Resolves when items.parquet is registered in DuckDB (rejects if there is none). */
  itemsReady: Promise<void>;
  /** Re-read the exported files and re-render the current view. */
  refresh(): Promise<void>;
}

export type ViewFn = (root: HTMLElement, ctx: Ctx, params: URLSearchParams) => void | (() => void) | Promise<void | (() => void)>;
