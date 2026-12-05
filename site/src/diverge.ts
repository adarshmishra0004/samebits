// "First divergent tool call": compare two trajectories of the same item by the decisions they made, turn by turn.
// A decision is a parsed tool call (name + arguments), a plain-text answer, or an unparseable attempt. Wording of
// text answers is ignored; format deviations (an unclosed tag the parser recovered from) are NOT a divergence
// because the parsed call is identical: they show up as parser diagnostics instead.
import type { Episode } from "./types";

export type Kind = "call" | "say" | "malformed";
export interface Action {
  kind: Kind; turn: number; callIndex: number;
  name?: string; args?: Record<string, unknown>;
  sig: string;
}

export interface Divergence {
  /** index in the action sequence where the two first differ */
  index: number;
  cand: Action | null;
  ref: Action | null;
  /** what differs, in words */
  reason: string;
  /** for a call vs call with the same tool: the argument key that differs */
  argKey?: string;
}

export function canon(v: unknown): string {
  if (v === null || typeof v !== "object") return JSON.stringify(v);
  if (Array.isArray(v)) return `[${v.map(canon).join(",")}]`;
  const o = v as Record<string, unknown>;
  return `{${Object.keys(o).sort().map((k) => `${JSON.stringify(k)}:${canon(o[k])}`).join(",")}}`;
}

export function actionsOf(ep: Episode): Action[] {
  const out: Action[] = [];
  for (const t of ep.turns) {
    const valid = t.calls.filter((c) => c.name);
    if (valid.length) {
      valid.forEach((c, i) => out.push({ kind: "call", turn: t.turn, callIndex: i, name: c.name, args: c.arguments ?? {}, sig: `call:${c.name}:${canon(c.arguments ?? {})}` }));
    } else if (t.calls.length) {
      out.push({ kind: "malformed", turn: t.turn, callIndex: 0, sig: "malformed" });
    } else {
      out.push({ kind: "say", turn: t.turn, callIndex: 0, sig: "say" });
    }
  }
  return out;
}

const show = (v: unknown): string => {
  const s = JSON.stringify(v);
  return s === undefined ? "∅" : s.length > 40 ? s.slice(0, 37) + "…" : s;
};

export function describe(ref: Action | null, cand: Action | null, refName = "the reference"): { reason: string; argKey?: string } {
  if (!ref && cand) return { reason: cand.kind === "call" ? `kept going with ${cand.name}(…) after ${refName} had finished` : `kept going after ${refName} had finished` };
  if (ref && !cand) return { reason: ref.kind === "call" ? `stopped early: ${refName} went on to call ${ref.name}(…)` : "stopped early" };
  if (!ref || !cand) return { reason: "differs" };
  if (ref.kind === "call" && cand.kind === "call") {
    if (ref.name !== cand.name) return { reason: `different tool: ${ref.name} → ${cand.name}` };
    const keys = [...new Set([...Object.keys(ref.args ?? {}), ...Object.keys(cand.args ?? {})])].sort();
    const k = keys.find((x) => canon(ref.args?.[x]) !== canon(cand.args?.[x]));
    return { reason: `${cand.name}: argument ${k} ${show(ref.args?.[k ?? ""])} → ${show(cand.args?.[k ?? ""])}`, argKey: k };
  }
  if (ref.kind === "call" && cand.kind === "say") return { reason: `answered in text where ${refName} called ${ref.name}(…)` };
  if (ref.kind === "call" && cand.kind === "malformed") return { reason: `emitted an unparseable call where ${refName} called ${ref.name}(…)` };
  if (ref.kind === "say" && cand.kind === "call") return { reason: `called ${cand.name}(…) where ${refName} answered in text` };
  if (ref.kind === "say" && cand.kind === "malformed") return { reason: `emitted an unparseable call where ${refName} answered in text` };
  return { reason: `${ref.kind} → ${cand.kind}` };
}

export function firstDivergence(ref: Action[], cand: Action[], refName = "the reference"): Divergence | null {
  const n = Math.max(ref.length, cand.length);
  for (let i = 0; i < n; i++) {
    const r = ref[i] ?? null, c = cand[i] ?? null;
    if (r && c && r.sig === c.sig) continue;
    return { index: i, cand: c, ref: r, ...describe(r, c, refName) };
  }
  return null;
}
