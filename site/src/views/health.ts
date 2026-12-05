// Run health: what is running, what failed, what the machine is doing, what the paid API has cost so far.
// Everything here is derived from run.json + trace + results.jsonl (live) and, for scored columns, items.parquet (DuckDB).
import * as Plot from "@observablehq/plot";
import { cumulativeSpend } from "../spend";
import { cellKey, columns, notStarted, plannedCount, planIndex, tierProgress } from "../plan";
import { query } from "../db";
import { h, clear, tooltip } from "../dom";
import { COLOR, SERIES_LABEL, colorOf, configLabel, seriesOf } from "../identity";
import { fmtAgo, fmtDuration, fmtNum, fmtPct, fmtUsd, fmtUtc, epoch, shortHash } from "../format";
import { linkTo } from "../router";
import type { Config, PlanCell, RunRecord } from "../types";
import type { Ctx } from "../ctx";

const BENCHES = ["bfcl", "tau2", "statecarry"] as const;
const STALL_S = 10 * 60;   // a "running" run with no trace event for this long is flagged

type StatusFilter = "all" | "running" | "done" | "aborted" | "attention";
const ui = {
  selected: null as string | null, filter: "all" as StatusFilter, search: "", sortKey: "started", sortDir: -1, live: false, timer: 0,
  extras: new Map<string, { n: number; strict: number; mal: number; loops: number }>(),
};

const key = (c: string, b: string, s: number) => `${c}|${b}|${s}`;

function canaryFailed(r: RunRecord): boolean {
  return r.run.canary_start?.passed === false || r.run.canary_end?.passed === false;
}
function stalled(r: RunRecord, nowS: number): boolean {
  return r.derived.status === "running" && r.derived.last_event_ts !== null && nowS - r.derived.last_event_ts > STALL_S;
}
function needsAttention(r: RunRecord, nowS: number): boolean {
  return r.derived.status === "aborted" || canaryFailed(r) || r.derived.retries_n > 0 || stalled(r, nowS) || !r.derived.has_run_json;
}
function runStart(r: RunRecord): number | null { return epoch(r.run.started_utc) ?? r.derived.first_event_ts; }
function runEnd(r: RunRecord): number | null { return epoch(r.run.ended_utc) ?? r.derived.last_event_ts; }
function runSeconds(r: RunRecord, nowS: number): number | null {
  const s = runStart(r);
  if (s === null) return null;
  return (r.derived.status === "running" ? nowS : runEnd(r) ?? nowS) - s;
}

export function renderHealth(root: HTMLElement, ctx: Ctx): () => void {
  const { bundle } = ctx;
  const nowS = Date.now() / 1000;
  const runs = bundle.runs;
  const cfgs = bundle.configs;
  const byCell = new Map<string, RunRecord>();
  for (const r of runs) byCell.set(key(r.run.config_id, r.run.bench, r.run.seed), r);
  const cfgOf = (id: string): Config | undefined => cfgs.find((c) => c.config_id === id);

  // ------------------------------------------------------------------ header + live toggle
  const liveBtn = h("button", { class: "btn", "aria-pressed": String(ui.live), title: "Re-read the exported files every 15 s", onclick: () => {
    ui.live = !ui.live;
    liveBtn.setAttribute("aria-pressed", String(ui.live));
    schedule();
  } }, "Live refresh");
  const schedule = () => {
    window.clearInterval(ui.timer);
    if (ui.live) ui.timer = window.setInterval(() => void ctx.refresh(), 15000);
  };
  schedule();
  const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && ui.selected) { ui.selected = null; clear(drawerHost); renderTableBody(); document.querySelectorAll(".cell.selected").forEach((x) => x.classList.remove("selected")); } };
  document.addEventListener("keydown", onKey);

  root.append(
    h("div", { class: "view-head" },
      h("div", null, h("h1", null, "Run health"),
        h("p", null, "Progress per config × benchmark × seed, failures and retries, canaries, throughput, memory and paid-API spend. Read from run.json, the traces and results.jsonl as they are written.")),
      h("div", { class: "toolbar" }, liveBtn, h("button", { class: "btn", onclick: () => void ctx.refresh() }, "Refresh now"))),
  );

  // ------------------------------------------------------------------ KPIs
  const counts = { running: 0, done: 0, aborted: 0 };
  for (const r of runs) counts[r.derived.status]++;
  const eps = runs.reduce((a, r) => a + r.derived.n_done, 0);
  const epsTotal = runs.reduce((a, r) => a + (r.derived.n_total ?? r.derived.n_done), 0);
  const retryRuns = runs.filter((r) => r.derived.retries_n > 0).length;
  const retries = runs.reduce((a, r) => a + r.derived.retries_n, 0);
  const canaryBad = runs.filter(canaryFailed).length;
  // What is planned comes from configs/study.yaml (tiers, benchmarks, seeds, per-model item counts), not from a guess.
  const plan = bundle.plan;
  const cols = columns(plan, runs.map((r) => ({ bench: r.run.bench, seed: r.run.seed })));
  const planned = planIndex(plan);
  const started = new Set(runs.map((r) => cellKey(r.run.config_id, r.run.bench, r.run.seed)));
  const plannedCells = plannedCount(plan, cfgs.length, cols.length);
  const waiting = notStarted(plan, started, cfgs.length, cols.length);
  const last = Math.max(0, ...runs.map((r) => r.derived.last_event_ts ?? 0));
  // The caps in api_budget.yaml limit CUMULATIVE spend over all phases (one ledger), so every cap is compared with the total.
  const spent = cumulativeSpend(bundle.ledger);
  const capPilot = bundle.ledger.caps_usd["pilot"] ?? null;
  const capSmoke = bundle.ledger.caps_usd["dev_smoke"] ?? null;
  const capMain = bundle.ledger.caps_usd["main"] ?? null;
  const capText = (c: number | null) => (c === null ? "no cap" : fmtUsd(c));

  const kpi = (k: string, v: Node | string, s: Node | string, alert = false) =>
    h("div", { class: `kpi${alert ? " alert" : ""}` }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), h("div", { class: "s" }, s));
  root.append(h("div", { class: "kpis" },
    kpi("Runs started", String(runs.length), `${counts.done} done · ${counts.running} running · ${counts.aborted} aborted · ${waiting} of ${plannedCells} planned cells not started`, counts.aborted > 0),
    kpi("Episodes scored", String(eps), `of ${epsTotal} in started runs`),
    kpi("Infrastructure retries", String(retries), retries ? `${retryRuns} run${retryRuns > 1 ? "s" : ""} affected` : "none", retries > 0),
    kpi("Canaries", runs.length === 0 ? "–" : canaryBad ? `${canaryBad} failed` : "all passed", `start + end of every run`, canaryBad > 0),
    kpi("Gemini spend", h("span", null, fmtUsd(spent), h("small", null, "  cumulative")),
      `caps on this total: dev_smoke ${capText(capSmoke)} · pilot ${capText(capPilot)} · main ${capText(capMain)}`,
      [capSmoke, capPilot, capMain].some((c) => c !== null && spent > 0.9 * c)),
    kpi("Last trace event", last ? fmtAgo(last) : "–", last ? fmtUtc(new Date(last * 1000).toISOString().slice(0, 19) + "Z") : "no traces yet"),
  ));

  if (runs.length === 0 && !plan) {
    root.append(h("div", { class: "card empty-state" }, h("b", null, "No runs yet."), h("div", null, "Nothing under runs/*/run.json. Start a run, then press Refresh (or run `npm run export:watch` for live data).")));
    return () => { window.clearInterval(ui.timer); document.removeEventListener("keydown", onKey); };
  }

  // ------------------------------------------------------------------ progress matrix
  const matrix = h("div", { class: "matrix", style: { gridTemplateColumns: `270px repeat(${cols.length}, minmax(64px, 1fr))` } });
  matrix.append(h("div"));
  for (const b of [...new Set(cols.map((c) => c.bench))]) matrix.append(h("div", { class: "mh bench", style: { gridColumn: `span ${cols.filter((c) => c.bench === b).length}` } }, b));
  matrix.append(h("div"));
  for (const c of cols) matrix.append(h("div", { class: "mh seed" }, `seed ${c.seed}`));
  const inPlan = new Set((plan?.cells ?? []).map((c) => c.config_id));
  const withRuns = new Set(runs.map((r) => r.run.config_id));
  const shown = cfgs.filter((c) => !plan || inPlan.has(c.config_id) || withRuns.has(c.config_id));
  const models = [...new Set(shown.map((c) => c.model))];
  for (const m of models) {
    matrix.append(h("div", { class: "group" }, `${m}`));
    const rows = shown.filter((c) => c.model === m).sort((a, b) => (a.runtime === b.runtime ? (b.bpw_all ?? 0) - (a.bpw_all ?? 0) : a.runtime === "gguf" ? -1 : 1));
    for (const c of rows) {
      const tiers = [...new Set((plan?.cells ?? []).filter((x) => x.config_id === c.config_id).map((x) => x.tier))].join("+");
      matrix.append(h("div", { class: "rowlabel", title: c.config_id },
        h("span", { class: `swatch${c.calibrated ? " dashed" : ""}`, style: { "--c": colorOf(c) } }), configLabel(c),
        h("span", { class: "tier" }, `${tiers || c.tier || "?"}${c.bpw_all ? ` · ${fmtNum(c.bpw_all, 2)} bpw` : ""}`),
        c.status && c.status !== "built" ? h("span", { class: "pill warn", style: { marginLeft: "6px" } }, c.status) : null));
      for (const col of cols) {
        const run = byCell.get(key(c.config_id, col.bench, col.seed));
        const p = planned.get(cellKey(c.config_id, col.bench, col.seed));
        matrix.append(run || !plan || p ? matrixCell(run, c, col.bench, col.seed, nowS, p) : h("div", { class: "cell unplanned", "aria-label": `${c.config_id} ${col.bench} seed ${col.seed}: not planned` }));
      }
    }
  }
  const lg = (cls: string, text: string) => h("span", null, h("span", { class: `mini ${cls}`, style: { background: cls === "full" ? "#888" : "transparent", borderStyle: cls === "pend" ? "dashed" : "solid" } }), text);
  root.append(h("div", { class: "card", style: { marginBottom: "14px" } },
    h("div", { class: "card-head" }, h("h2", null, "Progress"), h("span", { class: "card-sub" }, "rows = configs · columns = benchmark × seed · bar length = episodes finished · click a cell for the run")),
    h("div", { class: "matrix-wrap" }, matrix),
    h("div", { class: "legend" },
      h("span", null, h("span", { class: "swatch", style: { "--c": COLOR.gguf } }), "GGUF"), h("span", null, h("span", { class: "swatch", style: { "--c": COLOR.mlx } }), "MLX"),
      h("span", null, h("span", { class: "swatch", style: { "--c": COLOR.ref } }), "Reference (either runtime)"),
      h("span", null, h("span", { class: "swatch dashed", style: { "--c": COLOR.ref } }), "calibrated variant (dashed)"),
      lg("full", "finished"), lg("pend", "not started"),
      h("span", null, h("b", { class: "err-code" }, "↻"), " infrastructure retry"), h("span", null, h("b", { class: "err-code" }, "✗"), " canary failed"), h("span", null, h("b", { class: "err-code" }, "!"), " aborted / incomplete")),
    plan ? h("div", { class: "note" }, `The cells shown are those of ${plan.source} (${plan.cells.length} planned): ` +
      tierProgress(plan, started).map((t) => `${t.tier} ${t.started}/${t.planned} cells, ${fmtNum(t.episodes, 0)} episodes${t.unbuilt ? `, ${t.unbuilt} waiting for a model build` : ""}`).join(" · ") +
      `. A blank cell is not planned (for example τ² for the 9B).`)
         : h("div", { class: "note" }, "No configs/study.yaml found: the grid shown is every known config × every benchmark × the seeds seen so far. “Not started” only means “no run folder yet”."),
  ));
  if (runs.length === 0) {     // a plan, nothing run yet: the matrix above is what is about to happen
    root.append(h("div", { class: "card empty-state" }, h("b", null, "No runs yet."), h("div", null, "Nothing under runs/*/run.json. Start a run, then press Refresh (or run `npm run export:watch` for live data).")));
    return () => { window.clearInterval(ui.timer); document.removeEventListener("keydown", onKey); };
  }

  // ------------------------------------------------------------------ attention + live + compute
  const attn = h("ul", { class: "attn" });
  const flagged = runs.filter((r) => needsAttention(r, nowS));
  for (const r of flagged) {
    const why: Node[] = [];
    if (r.derived.status === "aborted") why.push(h("span", { class: "pill bad" }, `aborted at ${r.derived.n_done}/${r.derived.n_total}`));
    if (canaryFailed(r)) why.push(h("span", { class: "pill bad" }, `canary ${r.run.canary_start?.passed === false ? "start" : "end"} failed`));
    if (r.derived.retries_n) why.push(h("span", { class: "pill warn" }, `${r.derived.retries_n} retr${r.derived.retries_n > 1 ? "ies" : "y"}`));
    if (stalled(r, nowS)) why.push(h("span", { class: "pill warn" }, `no event for ${fmtDuration(nowS - (r.derived.last_event_ts ?? nowS))}`));
    if (!r.derived.has_run_json) why.push(h("span", { class: "pill mute" }, "no run.json yet"));
    const li = h("li", { onclick: () => select(r.run.run_id) },
      h("div", { class: "what" }, h("b", null, r.run.config_id), `  ${r.run.bench} s${r.run.seed}`, h("div", { class: "muted small" }, r.run.retries?.map((x) => x.reason).filter((x, i, a) => a.indexOf(x) === i).join(" · ") ?? "")),
      h("div", { style: { display: "flex", gap: "4px", flexWrap: "wrap", justifyContent: "flex-end" } }, why));
    attn.append(li);
  }
  const runningRuns = runs.filter((r) => r.derived.status === "running");
  const livePanel = h("div", { class: "stack" });
  if (runningRuns.length === 0) livePanel.append(h("div", { class: "muted" }, "Nothing is running right now."));
  for (const r of runningRuns) {
    const d = r.derived;
    const elapsed = runSeconds(r, nowS);
    const perEp = d.n_done > 0 && elapsed !== null ? (d.last_event_ts !== null && d.first_event_ts !== null ? (d.last_event_ts - d.first_event_ts) / d.n_done : elapsed / d.n_done) : null;
    const remain = d.n_total !== null && perEp !== null ? (d.n_total - d.n_done) * perEp : null;
    livePanel.append(h("div", { class: "live-run" },
      h("div", { class: "big" }, h("span", { class: "swatch", style: { "--c": colorOf(cfgOf(r.run.config_id) ?? { runtime: "gguf", tier: null }) } }), r.run.config_id, h("span", { class: "muted" }, `  ${r.run.bench} · seed ${r.run.seed}`)),
      h("div", { class: "bar" }, h("i", { style: { width: `${d.n_total ? (100 * d.n_done) / d.n_total : 0}%`, background: colorOf(cfgOf(r.run.config_id) ?? { runtime: "gguf", tier: null }) } })),
      h("dl", { class: "dl" },
        h("dt", null, "Episodes"), h("dd", null, `${d.n_done} / ${d.n_total ?? "?"}  (${d.n_success} succeeded so far)`),
        h("dt", null, "Elapsed"), h("dd", null, fmtDuration(elapsed)),
        h("dt", null, "ETA for this run"), h("dd", null, remain === null ? "–" : `${fmtDuration(remain)}  (≈ ${fmtDuration(perEp)} per episode)`),
        h("dt", null, "Last trace event"), h("dd", null, stalled(r, nowS) ? h("span", { class: "pill warn" }, fmtAgo(d.last_event_ts)) : fmtAgo(d.last_event_ts)),
        h("dt", null, "Decode / prefill"), h("dd", null, `${fmtNum(d.decode_tps)} / ${fmtNum(d.prefill_tps, 0)} tok/s`),
        h("dt", null, "Peak memory"), h("dd", null, d.peak_mem_gb === null ? "–" : `${fmtNum(d.peak_mem_gb, 1)} GB`),
        h("dt", null, "Canary at start"), h("dd", null, canaryPill(r.run.canary_start)))));
  }

  // measured compute per cell (what the pilot exists to measure)
  const cost = h("table", { class: "tbl" }, h("thead", null, h("tr", null, h("th", null, "model"), ...BENCHES.map((b) => h("th", { class: "num" }, b)))), h("tbody"));
  for (const m of models) {
    const tr = h("tr", { style: { cursor: "default" } }, h("td", null, m));
    for (const b of BENCHES) {
      const secs = runs.filter((r) => r.derived.status === "done" && r.run.bench === b && r.run.config_id.startsWith(m + "/")).map((r) => ({ s: runSeconds(r, nowS) ?? 0, n: r.derived.n_total ?? 1 }));
      const med = median(secs.map((x) => x.s));
      tr.append(h("td", { class: "num" }, med === null ? "–" : `${fmtDuration(med)}`, h("span", { class: "muted" }, `  (${secs.length})`)));
    }
    cost.querySelector("tbody")!.append(tr);
  }

  root.append(h("div", { class: "grid two", style: { marginBottom: "14px" } },
    h("div", { class: "stack" },
      h("div", { class: "card" }, h("div", { class: "card-head" }, h("h2", null, "Needs attention"), h("span", { class: "card-sub" }, `${flagged.length} run${flagged.length === 1 ? "" : "s"}`)),
        flagged.length ? attn : h("div", { class: "muted" }, "Nothing flagged: no aborted runs, failed canaries, retries or stalled runs.")),
      h("div", { class: "card" }, h("div", { class: "card-head" }, h("h2", null, "Compute per run"), h("span", { class: "card-sub" }, "median wall time of finished runs (count). Feeds the pilot budget.")), cost)),
    h("div", { class: "stack" },
      h("div", { class: "card" }, h("div", { class: "card-head" }, h("h2", null, "Running now")), livePanel),
      spendCard(ctx))));

  // ------------------------------------------------------------------ throughput and memory
  const chartHost = h("div", { class: "grid two", style: { marginBottom: "14px" } });
  root.append(chartHost);
  chartHost.append(chartCard("Decode speed", "tokens per second, one dot per run", runs, cfgs, "decode_tps", "decode tok/s →"),
    chartCard("Peak memory", "GB, peak footprint of the model process (older runs: largest MLX peak in the trace)", runs, cfgs, "peak_mem_gb", "peak GB →"));

  // ------------------------------------------------------------------ runs table
  const tableCard = h("div", { class: "card" });
  root.append(tableCard);
  const drawerHost = h("div");
  root.append(drawerHost);

  function renderTable() {
    clear(tableCard);
    const f = (id: StatusFilter, label: string) => h("button", { "aria-pressed": String(ui.filter === id), onclick: () => { ui.filter = id; renderTable(); } }, label);
    const search = h("input", { type: "search", placeholder: "filter by run id…", value: ui.search, oninput: (e: Event) => { ui.search = (e.target as HTMLInputElement).value; renderTableBody(); } });
    tableCard.append(h("div", { class: "card-head" }, h("h2", null, `All runs`),
      h("div", { class: "toolbar" }, h("div", { class: "seg" }, f("all", "all"), f("running", "running"), f("done", "done"), f("aborted", "aborted"), f("attention", "needs attention")), search)));
    const cols: [string, string, boolean][] = [["run", "run", false], ["status", "status", false], ["progress", "progress", true], ["success", "success", true], ["strict", "strict", true], ["malformed", "malformed", true],
      ["started", "started (UTC)", false], ["duration", "duration", true], ["retries", "retries", true], ["canary", "canary s/e", false], ["decode", "decode tok/s", true], ["prefill", "prefill tok/s", true], ["mem", "peak GB", true]];
    const tr = h("tr", null, cols.map(([k, label, num]) => h("th", { class: num ? "num" : "", onclick: () => { ui.sortDir = ui.sortKey === k ? -ui.sortDir : 1; ui.sortKey = k; renderTableBody(); } }, label, ui.sortKey === k ? (ui.sortDir > 0 ? " ▲" : " ▼") : "")));
    tableCard.append(h("div", { class: "tbl-scroll" }, h("table", { class: "tbl" }, h("thead", null, tr), h("tbody"))));
    tableCard.append(h("div", { class: "note" }, "success / strict / malformed come from data/items.parquet via DuckDB-WASM (scored); everything else from run.json and the trace. ",
      h("span", { id: "db-state" }, ui.extras.size ? "Scored columns loaded." : "Loading the query engine…")));
    renderTableBody();
  }

  function rowValue(r: RunRecord, k: string): number | string {
    const d = r.derived, x = ui.extras.get(r.run.run_id);
    switch (k) {
      case "run": return r.run.run_id;
      case "status": return d.status;
      case "progress": return d.n_total ? d.n_done / d.n_total : 0;
      case "success": return d.n_done ? d.n_success / d.n_done : -1;
      case "strict": return x ? x.strict / x.n : -1;
      case "malformed": return x ? x.mal / x.n : -1;
      case "started": return r.run.started_utc ?? "";
      case "duration": return runSeconds(r, nowS) ?? -1;
      case "retries": return d.retries_n;
      case "canary": return canaryFailed(r) ? 0 : 1;
      case "decode": return d.decode_tps ?? -1;
      case "prefill": return d.prefill_tps ?? -1;
      case "mem": return d.peak_mem_gb ?? -1;
      default: return 0;
    }
  }

  function renderTableBody() {
    const tbody = tableCard.querySelector("tbody")!;
    clear(tbody);
    const q = ui.search.trim().toLowerCase();
    let rows = runs.filter((r) => (ui.filter === "all" || (ui.filter === "attention" ? needsAttention(r, nowS) : r.derived.status === ui.filter)) && (!q || r.run.run_id.toLowerCase().includes(q)));
    rows = [...rows].sort((a, b) => {
      const va = rowValue(a, ui.sortKey), vb = rowValue(b, ui.sortKey);
      return (va < vb ? -1 : va > vb ? 1 : 0) * ui.sortDir;
    });
    for (const r of rows) {
      const d = r.derived, x = ui.extras.get(r.run.run_id), c = cfgOf(r.run.config_id);
      const tr = h("tr", { class: ui.selected === r.run.run_id ? "selected" : "", tabindex: "0", onclick: () => select(r.run.run_id), onkeydown: (e: KeyboardEvent) => { if (e.key === "Enter") select(r.run.run_id); } },
        h("td", null, h("span", { class: `swatch${c?.calibrated ? " dashed" : ""}`, style: { "--c": c ? colorOf(c) : COLOR.ref } }), h("span", { class: "mono" }, `${r.run.config_id} · ${r.run.bench} · s${r.run.seed}`)),
        h("td", null, statusPill(r, nowS)),
        h("td", { class: "num" }, `${d.n_done}/${d.n_total ?? "?"}`),
        h("td", { class: "num" }, d.n_done ? fmtPct(d.n_success / d.n_done) : "–"),
        h("td", { class: "num" }, x ? fmtPct(x.strict / x.n) : h("span", { class: "muted" }, "…")),
        h("td", { class: "num" }, x ? fmtPct(x.mal / x.n) : h("span", { class: "muted" }, "…")),
        h("td", { class: "mono" }, (r.run.started_utc ?? "–").replace("T", " ").replace("Z", "")),
        h("td", { class: "num" }, fmtDuration(runSeconds(r, nowS))),
        h("td", { class: "num" }, d.retries_n ? h("span", { class: "pill warn" }, String(d.retries_n)) : "0"),
        h("td", null, canaryPill(r.run.canary_start, true), " ", canaryPill(r.run.canary_end, true)),
        h("td", { class: "num" }, fmtNum(d.decode_tps)), h("td", { class: "num" }, fmtNum(d.prefill_tps, 0)), h("td", { class: "num" }, fmtNum(d.peak_mem_gb, 1)));
      tbody.append(tr);
    }
    if (!rows.length) tbody.append(h("tr", null, h("td", { colspan: "13", class: "muted" }, "No runs match.")));
  }

  function select(runId: string) {
    ui.selected = runId;
    renderTableBody();
    document.querySelectorAll(".cell.selected").forEach((e) => e.classList.remove("selected"));
    document.querySelector(`.cell[data-run="${CSS.escape(runId)}"]`)?.classList.add("selected");
    clear(drawerHost);
    const r = runs.find((x) => x.run.run_id === runId);
    if (r) drawerHost.append(drawer(r, nowS, () => { ui.selected = null; clear(drawerHost); renderTableBody(); document.querySelectorAll(".cell.selected").forEach((e) => e.classList.remove("selected")); }));
  }

  // matrix clicks are wired through the data attribute
  matrix.addEventListener("click", (e) => {
    const el = (e.target as HTMLElement).closest<HTMLElement>(".cell[data-run]");
    if (el) select(el.dataset.run!);
  });

  renderTable();
  if (ui.selected) select(ui.selected);

  // scored columns from items.parquet (DuckDB-WASM, loaded lazily)
  ctx.itemsReady
    .then(() => query<{ run_id: string; n: number; strict_n: number; mal_n: number; loops: number }>(
      "select run_id, count(*)::int n, sum(strict_success::int)::int strict_n, sum(malformed::int)::int mal_n, sum(loop::int)::int loops from items group by run_id"))
    .then((rows) => {
      ui.extras = new Map(rows.map((x) => [x.run_id, { n: x.n, strict: x.strict_n, mal: x.mal_n, loops: x.loops }]));
      renderTableBody();
      const s = document.getElementById("db-state");
      if (s) s.textContent = "Scored columns loaded.";
    })
    .catch((err) => {
      const s = document.getElementById("db-state");
      if (s) s.textContent = `Scored columns unavailable: ${err instanceof Error ? err.message : err}`;
    });

  return () => { window.clearInterval(ui.timer); document.removeEventListener("keydown", onKey); };
}

// ---------------------------------------------------------------------- pieces

function median(xs: number[]): number | null {
  if (!xs.length) return null;
  const s = [...xs].sort((a, b) => a - b), m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

function canaryPill(c: { passed: boolean; hash: string } | null | undefined, compact = false): HTMLElement {
  if (!c) return h("span", { class: "pill mute" }, compact ? "–" : "not yet");
  return h("span", { class: `pill ${c.passed ? "ok" : "bad"}`, title: `canary hash ${c.hash}` }, c.passed ? "✓" : "✗", compact ? "" : c.passed ? " passed" : " FAILED");
}

function statusPill(r: RunRecord, nowS: number): HTMLElement {
  const s = r.derived.status;
  if (s === "running") return stalled(r, nowS) ? h("span", { class: "pill warn" }, "running · stalled?") : h("span", { class: "pill run" }, "● running");
  if (s === "aborted") return h("span", { class: "pill bad" }, "aborted");
  return h("span", { class: "pill ok" }, "done");
}

function matrixCell(r: RunRecord | undefined, c: Config, bench: string, seed: number, nowS: number, p?: PlanCell): HTMLElement {
  if (!r) {
    const el = h("div", { class: "cell pending", "aria-label": `${c.config_id} ${bench} seed ${seed}: not started` }, h("div", { class: "lbl" }, p && !p.built ? "build?" : "–"));
    tooltip(el, () => h("div", null, h("b", null, `${configLabel(c)}`), h("div", null, `${bench} · seed ${seed}`),
      p ? h("div", { class: "mono" }, `${p.tier} · ${p.n_items} episodes planned`) : null,
      h("div", { class: "mono" }, p && !p.built ? `model files not built yet (${p.reason})` : "no run folder yet")));
    return el;
  }
  const d = r.derived;
  const frac = d.n_total ? Math.min(1, d.n_done / d.n_total) : 0;
  const el = h("button", { class: `cell ${d.status}`, "data-run": r.run.run_id, style: { "--c": colorOf(c) }, "aria-label": `${c.config_id} ${bench} seed ${seed}: ${d.status}, ${d.n_done} of ${d.n_total} episodes` },
    h("div", { class: "fill", style: { width: `${frac * 100}%` } }),
    h("div", { class: "lbl" }, h("span", null, `${d.n_done}/${d.n_total ?? "?"}`),
      h("span", { class: "badges" },
        d.retries_n ? h("span", { class: "badge retry" }, `↻${d.retries_n}`) : null,
        canaryFailed(r) ? h("span", { class: "badge" }, "✗") : null,
        d.status === "aborted" ? h("span", { class: "badge" }, "!") : null)));
  tooltip(el, () => h("div", null,
    h("b", null, configLabel(c)), h("div", null, `${bench} · seed ${seed} · ${d.status}`),
    h("div", { class: "mono" }, `${d.n_done}/${d.n_total ?? "?"} episodes · ${d.n_success} succeeded`),
    h("div", { class: "mono" }, `decode ${fmtNum(d.decode_tps)} tok/s · peak ${fmtNum(d.peak_mem_gb, 1)} GB`),
    d.retries_n ? h("div", null, `${d.retries_n} infrastructure retr${d.retries_n > 1 ? "ies" : "y"}`) : null,
    canaryFailed(r) ? h("div", null, "canary FAILED") : null,
    stalled(r, nowS) ? h("div", null, "no recent trace event") : null));
  return el;
}

function spendCard(ctx: Ctx): HTMLElement {
  const L = ctx.bundle.ledger;
  const card = h("div", { class: "card" }, h("div", { class: "card-head" }, h("h2", null, "Gemini spend"), h("span", { class: "card-sub" }, "τ²-bench user simulator only · runs/api_ledger.jsonl vs configs/api_budget.yaml")));
  if (!L.found) {
    card.append(h("div", { class: "muted" }, "No runs/api_ledger.jsonl yet: no real API call has been made."));
    return card;
  }
  const total = cumulativeSpend(L);
  card.append(h("div", { class: "muted small" }, `Each cap limits the cumulative spend of all phases together: ${fmtUsd(total, 3)} so far. The per-phase amounts are where it was booked.`));
  const phases = [...new Set([...Object.keys(L.caps_usd), ...Object.keys(L.totals)])];
  for (const p of phases) {
    const t = L.totals[p] ?? { spent_usd: 0, calls: 0, cache_hits: 0 };
    const cap = L.caps_usd[p] ?? null;
    const frac = cap ? total / cap : 0;
    card.append(h("div", { class: "spend-row" },
      h("div", { class: "top" }, h("b", null, `${p} cap`), h("span", null, `${fmtUsd(total, 3)} of ${cap === null ? "no cap set" : fmtUsd(cap)}`)),
      cap === null ? h("div", { class: "muted small" }, p === "main" ? "main cap is null: set by the user after the pilot, before the freeze." : "no cap in api_budget.yaml") : h("div", { class: "bar", title: `${(frac * 100).toFixed(0)}% of cap` }, h("i", { style: { width: `${Math.min(100, frac * 100)}%`, background: frac > 0.9 ? "var(--bad)" : frac > 0.7 ? "var(--warn)" : "var(--ink-2)" } })),
      h("div", { class: "muted small" }, `booked in ${p}: ${fmtUsd(t.spent_usd, 3)} · ${t.calls} simulator calls · ${t.cache_hits} served from cache (${t.calls ? fmtPct(t.cache_hits / t.calls) : "–"}) · ${t.calls - t.cache_hits} billed`)));
  }
  return card;
}

function chartCard(title: string, sub: string, runs: RunRecord[], cfgs: Config[], field: "decode_tps" | "peak_mem_gb", xlabel: string): HTMLElement {
  const order = cfgs.map((c) => c.config_id);
  const label = new Map(cfgs.map((c) => [c.config_id, `${c.model.replace("qwen35-", "")} ${configLabel(c)}`]));
  const data = runs.filter((r) => r.derived[field] !== null && r.derived.n_events > 0).map((r) => {
    const c = cfgs.find((x) => x.config_id === r.run.config_id)!;
    return { cfg: label.get(r.run.config_id)!, v: r.derived[field] as number, series: SERIES_LABEL[seriesOf(c)], run: r.run.run_id, bench: r.run.bench, seed: r.run.seed };
  });
  const card = h("div", { class: "card chart" }, h("div", { class: "card-head" }, h("h2", null, title), h("span", { class: "card-sub" }, sub)));
  if (!data.length) { card.append(h("div", { class: "muted" }, "No trace events yet.")); return card; }
  const domain = order.map((id) => label.get(id)!).filter((l) => data.some((d) => d.cfg === l));
  const plot = Plot.plot({
    width: 620, height: Math.max(200, domain.length * 19 + 64), marginLeft: 150, marginRight: 14, marginTop: 8,
    style: { fontSize: "11px", fontFamily: "system-ui, sans-serif", background: "transparent" },
    x: { label: xlabel, grid: true, nice: true, zero: true },
    y: { label: null, domain, padding: 0.4 },
    color: { domain: ["GGUF", "MLX", "Reference"], range: [COLOR.gguf, COLOR.mlx, COLOR.ref], legend: true },
    marks: [
      Plot.ruleX([0], { stroke: "#cfcabb" }),
      Plot.dot(data, { x: "v", y: "cfg", fill: "series", r: 4.5, stroke: "#ffffff", strokeWidth: 1.5, tip: true, channels: { run: "run", bench: "bench", seed: "seed" } }),
    ],
  });
  card.append(plot);
  return card;
}

function drawer(r: RunRecord, nowS: number, onClose: () => void): HTMLElement {
  const d = r.derived, run = r.run;
  const row = (k: string, v: Node | string | null | undefined) => [h("dt", null, k), h("dd", null, v ?? "–")];
  const el = h("aside", { class: "drawer", role: "dialog", "aria-label": `Run ${run.run_id}` },
    h("button", { class: "btn close", onclick: onClose, "aria-label": "Close" }, "✕"),
    h("h2", null, run.config_id), h("div", { class: "muted mono" }, run.run_id),
    h("div", { style: { margin: "8px 0" } }, statusPill(r, nowS), " ", h("span", { class: "pill" }, `${run.bench} · seed ${run.seed}`)),
    h("section", null, h("h3", null, "Progress"), h("div", { class: "bar" }, h("i", { style: { width: `${d.n_total ? (100 * d.n_done) / d.n_total : 0}%` } })),
      h("dl", { class: "dl", style: { marginTop: "6px" } },
        ...row("Episodes", `${d.n_done} / ${d.n_total ?? "?"} · ${d.n_success} succeeded`),
        ...row("Started", fmtUtc(run.started_utc)), ...row("Ended", run.ended_utc ? fmtUtc(run.ended_utc) : "still running"),
        ...row("Duration", fmtDuration(runSeconds(r, nowS))), ...row("Last trace event", fmtAgo(d.last_event_ts)),
        ...row("Trace", `${d.n_events} model calls · ${d.trace_closed ? "closed" : "open"} (${d.trace_file ?? "none"})`))),
    h("section", null, h("h3", null, "Machine and speed"),
      h("dl", { class: "dl" }, ...row("Decode", `${fmtNum(d.decode_tps)} tok/s`), ...row("Prefill", `${fmtNum(d.prefill_tps, 0)} tok/s`), ...row("Peak memory", d.peak_mem_gb === null ? "–" : `${fmtNum(d.peak_mem_gb, 1)} GB`),
        ...row("Chip", run.machine?.chip), ...row("RAM", run.machine?.ram_gb ? `${run.machine.ram_gb} GB` : null),
        ...row("On AC power", run.machine ? String(run.machine.on_ac_power) : null), ...row("Low-power mode", run.machine ? String(run.machine.low_power_mode) : null))),
    h("section", null, h("h3", null, "Canaries"),
      h("dl", { class: "dl" }, ...row("Start", run.canary_start ? h("span", null, canaryPill(run.canary_start), " ", h("span", { class: "hashline" }, shortHash(run.canary_start.hash, 16))) : "–"),
        ...row("End", run.canary_end ? h("span", null, canaryPill(run.canary_end), " ", h("span", { class: "hashline" }, shortHash(run.canary_end.hash, 16))) : run.ended_utc ? "missing" : "not yet (run still open)"))),
    h("section", null, h("h3", null, `Retries (infrastructure only) · ${run.retries?.length ?? 0}`),
      run.retries?.length ? h("ul", { style: { margin: 0, paddingLeft: "18px" } }, run.retries.map((x) => h("li", null, h("span", { class: "mono" }, fmtUtc(x.at)), ` · ${x.reason}`))) : h("div", { class: "muted" }, "none")),
    h("section", null, h("h3", null, "Provenance"),
      h("dl", { class: "dl" }, ...row("Item list", run.item_list ? `${run.item_list.path} (n=${run.item_list.n})` : null),
        ...row("Item list sha256", h("span", { class: "hashline" }, shortHash(run.item_list?.sha256, 24))),
        ...row("Model files (manifest sha256)", h("span", { class: "hashline" }, shortHash(run.artifact_manifest_sha256, 24))),
        ...row("Trace last hash", h("span", { class: "hashline" }, shortHash(run.trace_last_hash, 24))),
        ...row("Simulator", run.simulator ? `${run.simulator.provider} · ${run.simulator.model} · T=${run.simulator.temperature}` : "none (not a τ² run)"))),
    h("section", null, h("a", { class: "btn", href: linkTo("diff", { model: run.config_id.split("/")[0], bench: run.bench, seed: run.seed }) }, "Open this benchmark in Item diff →")));
  return el;
}
