// Shapes of the files in public/data (written by scripts/export.py from the contracts in docs/CONTRACTS.md).

export interface Meta {
  schema: string;
  source: "fixture" | "real";
  generated_utc: string;
  has_items: boolean;
  has_plan?: boolean;
  counts: { runs: number; episodes: number; configs: number };
}

export interface Canary { passed: boolean; hash: string }

/** run.json (CONTRACTS §5). Fields are optional because a live run may not have written all of them yet. */
export interface RunJson {
  schema: string;
  run_id: string;
  config_id: string;
  bench: string;
  seed: number;
  artifact_manifest_sha256?: string;
  item_list?: { path: string; sha256: string; n: number };
  sampling?: Record<string, unknown>;
  code?: Record<string, unknown>;
  env?: Record<string, unknown>;
  machine?: { chip?: string; ram_gb?: number; macos?: string; on_ac_power?: boolean; low_power_mode?: boolean };
  simulator?: { provider: string; model: string; temperature: number } | null;
  canary_start?: Canary | null;
  canary_end?: Canary | null;
  started_utc?: string;
  ended_utc?: string | null;
  trace_last_hash?: string | null;
  retries?: { reason: string; at: string }[];
}

export type RunStatus = "running" | "done" | "aborted";

export interface Derived {
  status: RunStatus;
  has_run_json: boolean;
  trace_closed: boolean;
  trace_file: string | null;
  n_total: number | null;
  n_done: number;
  n_success: number;
  n_events: number;
  first_event_ts: number | null;
  last_event_ts: number | null;
  decode_tps: number | null;
  prefill_tps: number | null;
  peak_mem_gb: number | null;
  wall_s: number;
  malformed_events: number;
  retries_n: number;
  sim_cost_usd: number | null;
}

export interface RunRecord { run: RunJson; derived: Derived }

export interface Config {
  config_id: string;
  model: string;
  runtime: "gguf" | "mlx";
  quant: string;
  tier: string | null;
  bpw_all: number | null;
  calibrated: boolean;
  size_b: number | null;
  has_manifest: boolean;
  /** artifact manifest status when the builder writes one ("built", ...); null otherwise */
  status?: string | null;
}

export interface LedgerEntry {
  ts: string | null; phase: string; model: string | null;
  input_tokens: number; output_tokens: number; cost_usd: number; cache_hit: boolean;
}
export interface Ledger {
  found: boolean; provider: string | null; model: string | null;
  caps_usd: Record<string, number | null>;
  totals: Record<string, { spent_usd: number; calls: number; cache_hits: number }>;
  entries: LedgerEntry[];
}

export interface ParsedCall { name: string; arguments: Record<string, unknown> | null; format: string; errors: string[]; raw?: string }
export interface Message {
  role: string; content: string | null;
  tool_calls?: { id: string; type: string; function: { name: string; arguments: string } }[];
  tool_call_id?: string;
}
export interface Turn {
  turn: number; seq: number;
  incoming: Message[];
  text: string; content: string | null; reasoning: string | null;
  calls: ParsedCall[]; errors: string[]; strict_ok: boolean | null;
  finish_reason: string | null; prompt_tokens: number | null; completion_tokens: number;
  prompt_ms: number | null; decode_ms: number | null; wall_ms: number | null;
  peak_memory_gb: number | null; hash: string | null;
}
export interface Episode {
  schema: string; episode_id: string; run_id: string; config_id: string; bench: string; item_id: string;
  category: string | null; seed: number | null;
  result: {
    success?: boolean; official?: unknown; n_model_calls?: number; expected?: { calls?: { name: string; arguments: Record<string, unknown> }[]; answer?: string | null };
    sim_calls?: number; sim_cache_hits?: number; sim_cost_usd?: number;
  } | null;
  tools: { name: string; description: string; parameters: unknown }[];
  turns: Turn[];
}

/** One scored row of data/items.parquet that the views use (CONTRACTS §7). */
export interface ItemRow {
  run_id: string; config_id: string; model: string; runtime: string; quant: string; tier: string; bpw_all: number;
  bench: string; category: string; item_id: string; seed: number;
  success: boolean; strict_success: boolean; malformed: boolean; malformed_kinds: string[];
  n_turns: number; loop: boolean; recovered: boolean; ctx_tokens_max: number;
}

/** plan.json: what configs/study.yaml intends to run (scripts/export.py, built with the runner's own planner). */
export interface PlanCell { tier: string; config_id: string; bench: string; seed: number; priority: number; n_items: number; built: boolean; reason: string | null }
export interface Plan {
  schema: string;
  source: string;
  name: string;
  tiers: { name: string; priority: number | null; note: string }[];
  cells: PlanCell[];
}

export interface Bundle {
  meta: Meta;
  runs: RunRecord[];
  configs: Config[];
  ledger: Ledger;
  plan: Plan | null;
}
