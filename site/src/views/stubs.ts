// Layout-only views for Phase 5: Frontier, Gap matrix, Token lens, Provenance (PLAN.md §4).
// They deliberately draw NO data: only the frame, the fixed visual identity and the contract of what they will read.
import { h } from "../dom";
import { COLOR } from "../identity";
import type { Ctx } from "../ctx";

interface StubSpec {
  title: string;
  question: string;
  shows: string[];
  reads: string[];
  usedFor: string;
  wire: string;   // inline SVG, frame only
}

const FONT = `font-family="system-ui, sans-serif" font-size="11" fill="#747880"`;

const WIRES: Record<string, string> = {
  frontier: `<svg viewBox="0 0 760 270" role="img" aria-label="Wireframe: three empty facets, one per model size, bits per weight on x, score on y">
    ${[0, 1, 2].map((i) => {
      const x = 14 + i * 248;
      return `<g transform="translate(${x},14)">
        <rect width="232" height="196" fill="#fff" stroke="#cfcabb"/>
        <rect x="1" y="62" width="230" height="38" fill="${COLOR.band}" opacity="0.8"/>
        <text x="8" y="76" ${FONT} font-size="10">noise band (seed to seed)</text>
        ${[0.25, 0.5, 0.75].map((f) => `<line x1="0" x2="232" y1="${196 * f}" y2="${196 * f}" stroke="#edebe4"/>`).join("")}
        <text x="116" y="216" text-anchor="middle" ${FONT}>bits per weight (bpw_all) →</text>
        <text transform="translate(-4,98) rotate(-90)" ${FONT} text-anchor="middle">score ↑</text>
        <text x="8" y="-4" ${FONT} font-weight="700">${["2B", "4B", "9B"][i]}</text>
      </g>`;
    }).join("")}
    <text x="380" y="262" text-anchor="middle" ${FONT}>one line per format · reference as a gray line · calibrated variants dashed</text>
  </svg>`,
  gap: `<svg viewBox="0 0 760 250" role="img" aria-label="Wireframe: an empty grid, configs as rows and benchmark categories as columns">
    ${Array.from({ length: 7 }, (_, r) => Array.from({ length: 10 }, (_, c) => `<rect x="${130 + c * 60}" y="${18 + r * 28}" width="56" height="24" rx="3" fill="#f1efe8" stroke="#e2dfd6"/>`).join("")).join("")}
    ${Array.from({ length: 7 }, (_, r) => `<rect x="14" y="${24 + r * 28}" width="104" height="10" rx="2" fill="#e2dfd6"/>`).join("")}
    ${Array.from({ length: 10 }, (_, c) => `<rect x="${136 + c * 60}" y="4" width="44" height="7" rx="2" fill="#e2dfd6"/>`).join("")}
    <text x="380" y="240" text-anchor="middle" ${FONT}>configs × benchmark categories · cell colour = damage vs the reference (broke − fixed)</text>
  </svg>`,
  token: `<svg viewBox="0 0 760 230" role="img" aria-label="Wireframe: a row of tokens with margin bars under the decision tokens">
    ${Array.from({ length: 16 }, (_, i) => {
      const decision = [4, 5, 6, 10].includes(i);
      return `<rect x="${14 + i * 46}" y="30" width="42" height="26" rx="4" fill="${decision ? "#fdf0e2" : "#f1efe8"}" stroke="${decision ? "#e8710a" : "#e2dfd6"}" ${decision ? 'stroke-dasharray="3 2"' : ""}/>`;
    }).join("")}
    ${Array.from({ length: 16 }, (_, i) => `<rect x="${14 + i * 46}" y="70" width="42" height="${[4, 5, 6, 10].includes(i) ? 70 : 28}" fill="#fff" stroke="#cfcabb"/>`).join("")}
    <text x="14" y="20" ${FONT}>tokens around a decision point (tool-call opener, tool name, argument value)</text>
    <text x="14" y="200" ${FONT}>top-1 margin and logprob per token, reference vs GGUF vs MLX · flips at decision tokens vs prose tokens</text>
  </svg>`,
  prov: `<svg viewBox="0 0 760 210" role="img" aria-label="Wireframe: a number links to its claim, run manifest, hashes and trace lines">
    ${["number in the paper", "claims.json entry", "run manifest", "hashes", "trace lines"].map((t, i) => `<g transform="translate(${14 + i * 148},60)"><rect width="130" height="64" rx="6" fill="#fff" stroke="#cfcabb"/><text x="65" y="37" text-anchor="middle" ${FONT} fill="#484c52">${t}</text></g>${i < 4 ? `<path d="M${144 + i * 148} 92 h14" stroke="#9a9588" marker-end="url(#a)"/>` : ""}`).join("")}
    <defs><marker id="a" viewBox="0 0 8 8" refX="6" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="#9a9588"/></marker></defs>
    <text x="380" y="170" text-anchor="middle" ${FONT}>click any number → its run manifest, sha256 of the model files, and the exact trace lines behind it</text>
  </svg>`,
};

const SPECS: Record<string, StubSpec> = {
  frontier: {
    title: "Frontier", usedFor: "The headline result",
    question: "How much agent skill does each format keep as bits per weight go down?",
    shows: ["Score vs bits per weight (bpw_all), one line per format, faceted by model size", "Noise band shaded (seed-to-seed floor)", "Agent retention (%) and the format gap (pp, with 95% CI) as annotations"],
    reads: ["data/items.parquet: success, bpw_all, runtime, quant, tier, size_b, bench, category", "data/claims.json: retention and format-gap numbers (never recomputed in the browser)"],
    wire: WIRES.frontier,
  },
  gap: {
    title: "Gap matrix", usedFor: "Where the differences live",
    question: "Which benchmark categories does quantization damage, and does the damage depend on the format?",
    shows: ["Heatmap: configs × benchmark categories, coloured by damage (broke − fixed)", "Only flips above the noise floor are drawn as damage", "Click a cell to list the items that flipped, then open one in Item diff"],
    reads: ["data/items.parquet: success per (config, seed, item) for the paired comparison", "category, bench, item_id, seed"],
    wire: WIRES.gap,
  },
  token: {
    title: "Token lens", usedFor: "The mechanism (H3)",
    question: "At decision tokens (tool-call opener, tool name, argument values) does a quantized model flip its top-1 choice more often than on prose tokens?",
    shows: ["Per-token logprob and top-1 margin around a decision point", "Reference trajectory replayed under teacher forcing, KL and flips per token", "Decision tokens vs prose tokens, side by side"],
    reads: ["runs/*/trace.jsonl.zst: logprobs, output_ids (needs --logprobs on the proxy)", "teacher-forcing replay outputs from the Phase 5 mechanism study (not defined yet)"],
    wire: WIRES.token,
  },
  prov: {
    title: "Provenance", usedFor: "Proof",
    question: "Where does this number come from, and can I check it myself?",
    shows: ["Click any number to see its claims.json entry, run manifests, sha256 hashes and the trace lines behind it", "Hash-chain status of each trace and the LEDGER.md line for the run", "The `samebits verify` command that reproduces it"],
    reads: ["data/claims.json, runs/*/run.json, artifacts/*/*.manifest.json, LEDGER.md", "runs/*/trace.jsonl.zst (hash chain), data/items.parquet (trace_first_seq / trace_last_seq)"],
    wire: WIRES.prov,
  },
};

export function renderStub(id: keyof typeof SPECS) {
  return (root: HTMLElement, _ctx: Ctx): void => {
    const s = SPECS[id];
    const wire = h("div", { class: "wire" });
    wire.innerHTML = s.wire;
    root.append(
      h("div", { class: "view-head" }, h("div", null, h("h1", null, s.title), h("p", null, s.question))),
      h("div", { class: "stub-banner" }, "STUB · layout only", h("span", { style: { fontWeight: 400 } }, "filled in during Phase 5; shows no data on purpose")),
      h("div", { class: "stub" },
        h("div", { class: "stack" }, wire,
          h("div", { class: "card" }, h("h3", null, "Visual identity (fixed)"),
            h("div", { class: "keyrow" },
              h("span", { style: { "--c": COLOR.gguf } }, h("span", { class: "line" }), "GGUF"), h("span", { style: { "--c": COLOR.mlx } }, h("span", { class: "line" }), "MLX"),
              h("span", { style: { "--c": COLOR.ref } }, h("span", { class: "line" }), "Reference"), h("span", null, h("span", { class: "band" }), "Noise band"),
              h("span", { style: { "--c": COLOR.gguf } }, h("span", { class: "line dashed" }), "Calibrated variant (same hue, dashed)")))),
        h("div", { class: "stack" },
          h("div", { class: "card" }, h("h3", null, "Used for"), h("p", { style: { margin: "4px 0 0" } }, s.usedFor), h("h3", { style: { marginTop: "12px" } }, "Will show"), h("ul", null, s.shows.map((x) => h("li", null, x)))),
          h("div", { class: "card" }, h("h3", null, "Will read"), h("ul", null, s.reads.map((x) => h("li", null, x))))),
      ),
    );
  };
}
