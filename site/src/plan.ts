// What the study plans to run, read from configs/study.yaml by scripts/export.py (plan.json). DOM-free, so it can be tested.
import type { Plan, PlanCell } from "./types";

export const BENCH_ORDER = ["bfcl", "tau2", "statecarry"];

export interface Column { bench: string; seed: number }

const benchRank = (b: string) => { const i = BENCH_ORDER.indexOf(b); return i < 0 ? BENCH_ORDER.length : i; };

/** The columns of the progress matrix: every (benchmark, seed) the plan has, benchmark first. Without a plan (the
 *  fixture): every benchmark × every seed seen in the runs so far, at least seed 0. */
export function columns(plan: Plan | null, runs: { bench: string; seed: number }[]): Column[] {
  const pairs = new Map<string, Column>();
  const add = (bench: string, seed: number) => pairs.set(`${bench}|${seed}`, { bench, seed });
  if (plan) {
    for (const c of plan.cells) add(c.bench, c.seed);
    for (const r of runs) add(r.bench, r.seed);      // a run outside the plan is still shown
  } else {
    const seeds = [...new Set([0, ...runs.map((r) => r.seed)])];
    for (const b of BENCH_ORDER) for (const s of seeds) add(b, s);
    for (const r of runs) add(r.bench, r.seed);
  }
  return [...pairs.values()].sort((a, b) => benchRank(a.bench) - benchRank(b.bench) || a.bench.localeCompare(b.bench) || a.seed - b.seed);
}

export const cellKey = (config: string, bench: string, seed: number) => `${config}|${bench}|${seed}`;

export function planIndex(plan: Plan | null): Map<string, PlanCell> {
  return new Map((plan?.cells ?? []).map((c) => [cellKey(c.config_id, c.bench, c.seed), c]));
}

/** Number of planned cells: the plan's own count, or (no plan) every config × every column. */
export function plannedCount(plan: Plan | null, nConfigs: number, nColumns: number): number {
  return plan ? plan.cells.length : nConfigs * nColumns;
}

/** Planned cells that have no run yet (a cell that was run outside the plan does not reduce the count). */
export function notStarted(plan: Plan | null, started: Set<string>, nConfigs: number, nColumns: number): number {
  if (!plan) return Math.max(0, nConfigs * nColumns - started.size);
  return plan.cells.filter((c) => !started.has(cellKey(c.config_id, c.bench, c.seed))).length;
}

/** Cells per tier: planned, started, and waiting for a model build. */
export function tierProgress(plan: Plan | null, started: Set<string>): { tier: string; planned: number; started: number; unbuilt: number; episodes: number }[] {
  if (!plan) return [];
  return plan.tiers.map((t) => {
    const cells = plan.cells.filter((c) => c.tier === t.name);
    return { tier: t.name, planned: cells.length, started: cells.filter((c) => started.has(cellKey(c.config_id, c.bench, c.seed))).length,
             unbuilt: cells.filter((c) => !c.built).length, episodes: cells.reduce((a, c) => a + c.n_items, 0) };
  });
}
