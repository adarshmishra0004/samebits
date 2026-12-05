// Run with: npm test   (Node's built-in test runner; Node >= 22 strips the types)
import assert from "node:assert/strict";
import { test } from "node:test";
import { actionsOf, firstDivergence } from "./diverge.ts";

type Call = { name: string; arguments: Record<string, unknown> | null; format: string; errors: string[] };
const turn = (i: number, calls: Call[], errors: string[] = []) => ({ turn: i, seq: i, incoming: [], text: "", content: null, reasoning: null, calls, errors, strict_ok: !errors.length, finish_reason: "stop", prompt_tokens: 1, completion_tokens: 1, prompt_ms: 1, decode_ms: 1, wall_ms: 1, peak_memory_gb: null, hash: null });
const call = (name: string, args: Record<string, unknown>, errors: string[] = [], format = "xml"): Call => ({ name, arguments: args, format, errors });
const ep = (...turns: ReturnType<typeof turn>[]) => ({ schema: "episode-slice/1", episode_id: "x", run_id: "r", config_id: "c", bench: "bfcl", item_id: "i", category: null, seed: 0, result: null, tools: [], turns }) as never;

test("identical decisions are not a divergence, even if only the format differs", () => {
  const a = actionsOf(ep(turn(0, [call("get_weather", { city: "Oslo" })]), turn(1, [])));
  const b = actionsOf(ep(turn(0, [call("get_weather", { city: "Oslo" }, ["unclosed_function"])]), turn(1, [])));
  assert.equal(firstDivergence(a, b), null);
});

test("argument differences name the key, regardless of key order", () => {
  const a = actionsOf(ep(turn(0, [call("f", { b: 1, a: "Oslo" })])));
  const b = actionsOf(ep(turn(0, [call("f", { a: "oslo", b: 1 })])));
  const d = firstDivergence(a, b)!;
  assert.equal(d.argKey, "a");
  assert.match(d.reason, /argument a "Oslo" → "oslo"/);
});

test("a different tool is reported by name", () => {
  const d = firstDivergence(actionsOf(ep(turn(0, [call("f", {})]))), actionsOf(ep(turn(0, [call("g", {})]))))!;
  assert.equal(d.reason, "different tool: f → g");
});

test("an unparseable call (empty name) is its own kind", () => {
  const bad = ep(turn(0, [call("", {}, ["bad_json"], "json")]));
  assert.equal(actionsOf(bad)[0].kind, "malformed");
  const d = firstDivergence(actionsOf(ep(turn(0, [call("f", {})]))), actionsOf(bad))!;
  assert.match(d.reason, /unparseable call where the reference called f/);
});

test("stopping early and running on are both divergences", () => {
  const full = actionsOf(ep(turn(0, [call("f", {})]), turn(1, [call("g", {})]), turn(2, [])));
  const short = actionsOf(ep(turn(0, [call("f", {})]), turn(1, [])));
  assert.match(firstDivergence(full, short)!.reason, /answered in text where the reference called g/);
  assert.match(firstDivergence(short, full)!.reason, /called g/);
  assert.equal(firstDivergence(full, full), null);
});

test("the reference name can be changed for GGUF-vs-MLX wording", () => {
  const d = firstDivergence(actionsOf(ep(turn(0, [call("f", {})]))), actionsOf(ep(turn(0, []))), "GGUF")!;
  assert.match(d.reason, /where GGUF called f/);
});
