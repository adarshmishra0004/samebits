// Run with: npm test   (Node's built-in test runner; Node >= 22 strips the types)
import assert from "node:assert/strict";
import { test } from "node:test";
import { cellKey, columns, notStarted, plannedCount, planIndex, tierProgress } from "./plan.ts";
import type { Plan } from "./types";

const cell = (tier: string, config_id: string, bench: string, seed: number, n_items = 10, built = true) =>
  ({ tier, config_id, bench, seed, priority: 1, n_items, built, reason: built ? null : "no artifact manifest" });
const plan: Plan = {
  schema: "plan/1", source: "configs/study.yaml", name: "x",
  tiers: [{ name: "T1", priority: 1, note: "" }, { name: "NF", priority: 2, note: "" }],
  cells: [
    cell("T1", "qwen35-4b/gguf/BF16", "bfcl", 0), cell("T1", "qwen35-4b/gguf/BF16", "tau2", 0), cell("T1", "qwen35-4b/gguf/BF16", "statecarry", 0),
    cell("T1", "qwen35-9b/gguf/Q8_0", "bfcl", 0), cell("T1", "qwen35-9b/gguf/Q8_0", "statecarry", 0, 120),   // no tau2 for the 9B
    cell("NF", "qwen35-4b/gguf/BF16", "bfcl", 1, 5, false),
  ],
};

test("the matrix columns are the (benchmark, seed) pairs of the plan, not 3 seeds x 3 benchmarks", () => {
  const cols = columns(plan, []);
  assert.deepEqual(cols.map((c) => `${c.bench}:${c.seed}`), ["bfcl:0", "bfcl:1", "tau2:0", "statecarry:0"]);
  assert.equal(columns(plan, [{ bench: "bfcl", seed: 2 }]).length, 5);          // a run outside the plan is still shown
});

test("without a plan the columns are every benchmark for the seeds seen so far, at least seed 0", () => {
  assert.equal(columns(null, []).length, 3);
  assert.deepEqual(columns(null, [{ bench: "bfcl", seed: 1 }]).map((c) => c.seed), [0, 1, 0, 1, 0, 1]);
});

test("planned and not-started cells come from the plan, per cell", () => {
  assert.equal(plannedCount(plan, 99, 99), 6);
  const started = new Set([cellKey("qwen35-4b/gguf/BF16", "bfcl", 0), cellKey("qwen35-4b/gguf/BF16", "tau2", 0)]);
  assert.equal(notStarted(plan, started, 99, 99), 4);
  assert.equal(notStarted(plan, new Set([cellKey("x/y/z", "bfcl", 0)]), 99, 99), 6);   // a cell outside the plan changes nothing
  assert.equal(plannedCount(null, 4, 3), 12);
  assert.ok(planIndex(plan).has(cellKey("qwen35-9b/gguf/Q8_0", "statecarry", 0)) && !planIndex(plan).has(cellKey("qwen35-9b/gguf/Q8_0", "tau2", 0)));
});

test("tier progress counts cells, episodes (per-model item counts) and cells waiting for a build", () => {
  const started = new Set([cellKey("qwen35-4b/gguf/BF16", "bfcl", 0)]);
  const t = tierProgress(plan, started);
  assert.deepEqual(t.map((x) => [x.tier, x.planned, x.started, x.unbuilt, x.episodes]), [["T1", 5, 1, 0, 160], ["NF", 1, 0, 1, 5]]);
  assert.deepEqual(tierProgress(null, started), []);
});
