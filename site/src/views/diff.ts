// Item diff: one item, one seed. The reference, GGUF and MLX trajectories side by side, turn by turn, with the first
// divergent tool call highlighted and the parser's diagnostics shown on every turn. Whole state lives in the URL.
import { loadEpisode } from "../data";
import { query } from "../db";
import { actionsOf, firstDivergence, type Action, type Divergence } from "../diverge";
import { h, clear } from "../dom";
import { COLOR, configLabel, colorOf, type Series } from "../identity";
import { esc, fmtNum, fmtTokens, shortHash } from "../format";
import { replaceParams } from "../router";
import type { Config, Episode, ParsedCall, RunRecord, Turn } from "../types";
import type { Ctx } from "../ctx";

type Filter = "all" | "differ" | "broke" | "fixed";
interface ListRow { item_id: string; category: string; r: number | null; g: number | null; m: number | null }
interface Scored {
  config_id: string; success: boolean; strict_success: boolean; malformed_kinds: string[]; n_turns: number; loop: boolean; recovered: boolean;
  needs_tool: boolean; called_tool: boolean; wrong_tool: boolean; hallucinated_tool: boolean; arg_exact: boolean; ctx_tokens_max: number;
  trace_first_seq: number; trace_last_seq: number; run_id: string;
}

const persist = { filter: "all" as Filter, search: "" };

export function renderDiff(root: HTMLElement, ctx: Ctx, params: URLSearchParams): () => void {
  const { bundle } = ctx;
  const cfgs = bundle.configs, runs = bundle.runs;
  const withRuns = new Set(runs.map((r) => r.run.config_id));
  const models = [...new Set(cfgs.filter((c) => withRuns.has(c.config_id)).map((c) => c.model))];
  const cfgOf = (id: string) => cfgs.find((c) => c.config_id === id);

  root.append(h("div", { class: "view-head" }, h("div", null, h("h1", null, "Item diff"),
    h("p", null, "Pick an item and a seed. The three trajectories are the same task answered by the reference, a GGUF quantization and an MLX quantization. The first place a trajectory makes a different decision from the reference is highlighted."))));
  if (!models.length) {
    root.append(h("div", { class: "card empty-state" }, h("b", null, "No runs to compare yet."), h("div", null, "Item diff needs at least one finished run with traces.")));
    return () => undefined;
  }

  // ---------------------------------------------------------------- state from the URL (with defaults)
  const st = {
    model: params.get("model") && models.includes(params.get("model")!) ? params.get("model")! : (models.includes("qwen35-4b") ? "qwen35-4b" : models[0]),
    bench: params.get("bench") ?? "bfcl", seed: Number(params.get("seed") ?? 0),
    ref: params.get("ref") ?? "", gguf: params.get("gguf") ?? "", mlx: params.get("mlx") ?? "", item: params.get("item") ?? "",
  };
  let listRows: ListRow[] = [];
  let version = 0;

  const modelCfgs = () => cfgs.filter((c) => c.model === st.model && withRuns.has(c.config_id));
  const refOptions = () => modelCfgs().filter((c) => c.tier === "ref").sort((a, b) => (b.bpw_all ?? 0) - (a.bpw_all ?? 0) || (a.runtime === "gguf" ? -1 : 1));
  const rtOptions = (rt: "gguf" | "mlx") => modelCfgs().filter((c) => c.runtime === rt && c.tier !== "ref").sort((a, b) => (b.bpw_all ?? 0) - (a.bpw_all ?? 0));
  const benchesFor = () => [...new Set(runs.filter((r) => r.run.config_id.startsWith(st.model + "/")).map((r) => r.run.bench))];
  const seedsFor = () => [...new Set(runs.filter((r) => r.run.config_id.startsWith(st.model + "/") && r.run.bench === st.bench).map((r) => r.run.seed))].sort();

  function fixDefaults() {
    const bs = benchesFor();
    if (!bs.includes(st.bench)) st.bench = bs[0] ?? "bfcl";
    const ss = seedsFor();
    if (!ss.includes(st.seed)) st.seed = ss[0] ?? 0;
    const refs = refOptions();
    if (!refs.some((c) => c.config_id === st.ref)) st.ref = (refs.find((c) => c.runtime === "gguf") ?? refs[0])?.config_id ?? "";
    const gs = rtOptions("gguf");
    if (!gs.some((c) => c.config_id === st.gguf)) st.gguf = (gs.find((c) => c.quant === "Q4_K_M") ?? gs[0])?.config_id ?? "";
    const ms = rtOptions("mlx");
    if (!ms.some((c) => c.config_id === st.mlx)) st.mlx = (ms.find((c) => c.quant === "4bit-gs64") ?? ms[0])?.config_id ?? "";
  }
  const runFor = (cfgId: string): RunRecord | undefined => runs.find((r) => r.run.config_id === cfgId && r.run.bench === st.bench && r.run.seed === st.seed);
  const sync = () => replaceParams("diff", { model: st.model, bench: st.bench, seed: st.seed, ref: st.ref, gguf: st.gguf, mlx: st.mlx, item: st.item });

  // ---------------------------------------------------------------- skeleton
  const controls = h("div", { class: "card diff-controls" });
  const listCard = h("div", { class: "card item-list" });
  const content = h("div");
  root.append(controls, h("div", { style: { height: "14px" } }), h("div", { class: "diff-layout" }, listCard, content));

  function select(label: string, value: string, options: { v: string; t: string }[], onChange: (v: string) => void, extraClass = "") {
    const sel = h("select", { onchange: (e: Event) => onChange((e.target as HTMLSelectElement).value) }, options.map((o) => h("option", { value: o.v, selected: o.v === value }, o.t)));
    return h("label", { class: `field ${extraClass}` }, label, sel);
  }
  const cfgOpt = (c: Config) => ({ v: c.config_id, t: `${configLabel(c)}${c.bpw_all ? ` · ${fmtNum(c.bpw_all, 2)} bpw` : ""}${c.calibrated ? " · calibrated" : ""}` });

  function renderControls() {
    clear(controls);
    controls.append(
      select("Model", st.model, models.map((m) => ({ v: m, t: m })), (v) => { st.model = v; st.item = ""; st.ref = st.gguf = st.mlx = ""; refresh(); }),
      select("Benchmark", st.bench, benchesFor().map((b) => ({ v: b, t: b })), (v) => { st.bench = v; st.item = ""; refresh(); }),
      select("Seed", String(st.seed), seedsFor().map((s) => ({ v: String(s), t: `seed ${s}` })), (v) => { st.seed = Number(v); refresh(); }),
      h("span", { style: { width: "1px", alignSelf: "stretch", background: "var(--line)" } }),
      select("Reference", st.ref, refOptions().map(cfgOpt), (v) => { st.ref = v; refresh(); }),
      select("GGUF", st.gguf, rtOptions("gguf").map(cfgOpt), (v) => { st.gguf = v; refresh(); }),
      select("MLX", st.mlx, rtOptions("mlx").map(cfgOpt), (v) => { st.mlx = v; refresh(); }),
    );
  }

  // ---------------------------------------------------------------- the item list (DuckDB)
  function inFilter(r: ListRow, f: Filter): boolean {
    if (f === "differ") return r.g !== null && r.m !== null && r.g !== r.m;
    if (f === "broke") return r.r === 1 && (r.g === 0 || r.m === 0);
    if (f === "fixed") return r.r === 0 && (r.g === 1 || r.m === 1);
    return true;
  }
  const dot = (v: number | null, color: string, name: string) =>
    h("span", { class: `dot${v === null ? " none" : v ? "" : " fail"}`, style: { "--c": color }, title: `${name}: ${v === null ? "no run" : v ? "succeeded" : "failed"}` }, v === null ? "–" : v ? "✓" : "✗");

  function renderList() {
    clear(listCard);
    const chip = (f: Filter, label: string) => {
      const n = listRows.filter((r) => inFilter(r, f)).length;
      return h("button", { "aria-pressed": String(persist.filter === f), title: label, onclick: () => { persist.filter = f; renderList(); } }, `${label} ${n}`);
    };
    const search = h("input", { type: "search", placeholder: "search item id…", value: persist.search, oninput: (e: Event) => { persist.search = (e.target as HTMLInputElement).value; renderRows(); } });
    listCard.append(h("div", { class: "filters" },
      h("div", { class: "seg", style: { alignSelf: "flex-start" } }, chip("all", "all"), chip("differ", "GGUF≠MLX"), chip("broke", "broke"), chip("fixed", "fixed")),
      search,
      h("div", { class: "muted small" }, "dots: reference · GGUF · MLX.  broke = reference ✓, a quant ✗.  fixed = reference ✗, a quant ✓.")));
    listCard.append(h("ul", { role: "listbox", "aria-label": "items" }));
    renderRows();
  }

  function visibleRows(): ListRow[] {
    const q = persist.search.trim().toLowerCase();
    return listRows.filter((r) => inFilter(r, persist.filter) && (!q || r.item_id.toLowerCase().includes(q)));
  }

  function renderRows() {
    const ul = listCard.querySelector("ul");
    if (!ul) return;
    clear(ul);
    const rows = visibleRows();
    for (const r of rows) {
      ul.append(h("li", { role: "option", "aria-selected": String(r.item_id === st.item), tabindex: "0", dataset: { item: r.item_id },
        onclick: () => pick(r.item_id), onkeydown: (e: KeyboardEvent) => { if (e.key === "Enter") pick(r.item_id); } },
        h("div", { class: "iid" }, r.item_id, h("small", null, r.category)),
        h("div", { class: "dots" }, dot(r.r, COLOR.ref, "reference"), dot(r.g, COLOR.gguf, "GGUF"), dot(r.m, COLOR.mlx, "MLX"))));
    }
    if (!rows.length) ul.append(h("li", { style: { cursor: "default" } }, h("span", { class: "muted" }, "No items match this filter.")));
  }

  function pick(id: string) {
    st.item = id;
    sync();
    document.querySelectorAll<HTMLElement>(".item-list li").forEach((li) => li.setAttribute("aria-selected", String(li.dataset.item === id)));
    void renderCompare();
  }

  async function loadList(my: number) {
    clear(listCard);
    listCard.append(h("div", { class: "loading", style: { padding: "14px" } }, "Loading the query engine (DuckDB-WASM)…"));
    try {
      await ctx.itemsReady;
    } catch (err) {
      if (my !== version) return;
      clear(listCard);
      listCard.append(h("div", { class: "error", style: { margin: "10px" } }, `Cannot read items.parquet: ${err instanceof Error ? err.message : err}`));
      return;
    }
    const sql = `select item_id, any_value(category) as category,
        max(case when config_id='${esc(st.ref)}' then success::int end) as r,
        max(case when config_id='${esc(st.gguf)}' then success::int end) as g,
        max(case when config_id='${esc(st.mlx)}' then success::int end) as m
      from items where model='${esc(st.model)}' and bench='${esc(st.bench)}' and seed=${Number(st.seed)}
        and config_id in ('${esc(st.ref)}','${esc(st.gguf)}','${esc(st.mlx)}')
      group by item_id order by 2, 1`;
    const rows = await query<ListRow>(sql);
    if (my !== version) return;
    listRows = rows;
    if (!st.item || !rows.some((r) => r.item_id === st.item)) {
      // land on an interesting item: one a quant broke (reference ✓, quant ✗), else one where the quants disagree
      st.item = (rows.find((r) => inFilter(r, "broke")) ?? rows.find((r) => inFilter(r, "differ")) ?? rows[0])?.item_id ?? "";
    }
    sync();
    renderList();
    document.querySelector<HTMLElement>(`.item-list li[aria-selected="true"]`)?.scrollIntoView({ block: "nearest" });
  }

  // ---------------------------------------------------------------- comparison
  async function renderCompare() {
    const my = ++version;
    clear(content);
    if (!st.item) {
      content.append(h("div", { class: "card empty-state" }, h("b", null, "No item selected."), h("div", null, "No scored items for this model, benchmark and seed.")));
      return;
    }
    content.append(h("div", { class: "loading" }, "Loading trajectories…"));
    const slots = [
      { role: "Reference", series: "ref" as Series, cfg: cfgOf(st.ref) },
      { role: "GGUF", series: "gguf" as Series, cfg: cfgOf(st.gguf) },
      { role: "MLX", series: "mlx" as Series, cfg: cfgOf(st.mlx) },
    ];
    const episodeId = `${st.bench}:${st.item}:s${st.seed}`;
    const eps = await Promise.all(slots.map((s) => {
      const run = s.cfg ? runFor(s.cfg.config_id) : undefined;
      return run ? loadEpisode(run.run.run_id, episodeId) : Promise.resolve(null);
    }));
    let scored = new Map<string, Scored>();
    try {
      await ctx.itemsReady;
      const ids = slots.map((s) => `'${esc(s.cfg?.config_id ?? "")}'`).join(",");
      const rows = await query<Scored>(`select run_id, config_id, success, strict_success, malformed_kinds, n_turns, loop, recovered, needs_tool, called_tool, wrong_tool, hallucinated_tool, arg_exact, ctx_tokens_max, trace_first_seq, trace_last_seq
        from items where model='${esc(st.model)}' and bench='${esc(st.bench)}' and seed=${Number(st.seed)} and item_id='${esc(st.item)}' and config_id in (${ids})`);
      scored = new Map(rows.map((r) => [r.config_id, r]));
    } catch { /* the trajectories still render without scored columns */ }
    if (my !== version) return;
    clear(content);

    const acts = eps.map((e) => (e ? actionsOf(e) : null));
    const divs: (Divergence | null)[] = [null, acts[0] && acts[1] ? firstDivergence(acts[0], acts[1]) : null, acts[0] && acts[2] ? firstDivergence(acts[0], acts[2]) : null];
    const gm = acts[1] && acts[2] ? firstDivergence(acts[1], acts[2], "GGUF") : null;

    // task block (identical prompt for every config: take it from the first episode we have)
    const any = eps.find((e) => e) ?? null;
    if (any) content.append(taskBlock(any, st.item, episodeId));

    // summary strip
    const strip = h("div", { class: "summary-strip" });
    slots.forEach((s, i) => {
      if (i === 0) return;
      const ep = eps[i], d = divs[i];
      const msg = !ep ? "no trajectory available" : !acts[0] ? "no reference trajectory to compare with"
        : !d ? h("span", null, h("b", null, "same decisions as the reference"), ` (${acts[i]!.length} step${acts[i]!.length === 1 ? "" : "s"}); any difference is in wording or format only`)
          : h("span", null, h("b", null, `first divergence at turn ${(d.cand ?? d.ref)!.turn}`), ` · ${d.reason}`);
      strip.append(h("div", { class: "sline", style: { "--c": COLOR[s.series] } }, h("span", { style: { color: COLOR[s.series], fontWeight: 700 } }, `${s.role} vs reference`), msg));
    });
    if (acts[1] && acts[2]) {
      strip.append(h("div", { class: "sline", style: { "--c": "var(--ink-3)" } }, h("span", { style: { fontWeight: 700 } }, "GGUF vs MLX"),
        gm ? h("span", null, h("b", null, `first differ at turn ${(gm.cand ?? gm.ref)!.turn}`), ` · MLX relative to GGUF: ${gm.reason}`) : h("span", null, h("b", null, "identical decisions"))));
    }
    content.append(strip);

    // the three columns
    const maxTurns = Math.max(0, ...eps.map((e) => e?.turns.length ?? 0));
    const grid = h("div", { class: "cols" });
    slots.forEach((s, i) => grid.append(colHead(s.role, s.series, s.cfg, eps[i], scored.get(s.cfg?.config_id ?? ""), runFor(s.cfg?.config_id ?? ""), divs[i])));
    for (let t = 0; t < maxTurns; t++) {
      slots.forEach((s, i) => {
        const ep = eps[i];
        const color = s.cfg ? colorOf(s.cfg) : COLOR[s.series];
        const d = divs[i];
        const refD = i > 0 && divs[i] && acts[0] ? divs[i]!.ref : null;
        if (i === 0) {
          // the reference column marks the call each quant diverged from
          grid.append(turnCell(ep, t, color, null, [divs[1], divs[2]].map((x, k) => (x && x.ref ? { who: ["GGUF", "MLX"][k], ref: x.ref } : null)).filter((x): x is { who: string; ref: Action } => !!x)));
        } else grid.append(turnCell(ep, t, color, d, refD ? [{ who: s.role, ref: refD }] : [], true));
      });
    }
    // trajectories that ended before the divergent reference call
    if (!maxTurns) grid.append(h("div", { class: "turn empty", style: { gridColumn: "1 / -1" } }, "No turns recorded for this item in any selected config."));
    content.append(grid);
  }

  function refresh() {
    version++;
    fixDefaults();
    sync();
    renderControls();
    void loadList(version).then(() => renderCompare());
  }

  // keyboard: j / k move through the (filtered) items
  const onKey = (e: KeyboardEvent) => {
    if ((e.target as HTMLElement | null)?.closest?.("input, select, textarea")) return;
    if (e.key !== "j" && e.key !== "k") return;
    const rows = visibleRows();
    const i = rows.findIndex((r) => r.item_id === st.item);
    const next = rows[Math.min(rows.length - 1, Math.max(0, i + (e.key === "j" ? 1 : -1)))];
    if (next) { pick(next.item_id); document.querySelector(`.item-list li[aria-selected="true"]`)?.scrollIntoView({ block: "nearest" }); }
  };
  document.addEventListener("keydown", onKey);

  refresh();
  return () => document.removeEventListener("keydown", onKey);
}

// ---------------------------------------------------------------------- pieces

function taskBlock(ep: Episode, itemId: string, episodeId: string): HTMLElement {
  const first = ep.turns[0];
  const prompt = first?.incoming ?? [];
  const expected = ep.result?.expected;
  const box = h("div", { class: "card task" },
    h("div", { class: "card-head" }, h("h2", null, itemId), h("span", { class: "card-sub" }, `${ep.category ?? ""} · ${episodeId}`)),
    h("div", { class: "prompt" }, prompt.map((m) => h("div", null, h("span", { class: "role" }, m.role), m.content ?? ""))),
    h("details", { class: "fold" }, h("summary", null, `Tools offered (${ep.tools.length}): ${ep.tools.map((t) => t.name).join(", ")}`),
      h("pre", { class: "code" }, JSON.stringify(ep.tools, null, 1))),
  );
  if (expected) {
    box.append(h("details", { class: "fold" }, h("summary", null, `Ground truth from the benchmark (expected): ${expected.calls?.length ?? 0} call${expected.calls?.length === 1 ? "" : "s"}${expected.answer ? ` · answer ${expected.answer}` : ""}`),
      h("pre", { class: "code" }, (expected.calls ?? []).map((c) => `${c.name}(${Object.entries(c.arguments ?? {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})`).join("\n") || "(no calls expected)")));
  }
  return box;
}

function colHead(role: string, series: Series, cfg: Config | undefined, ep: Episode | null, sc: Scored | undefined, run: RunRecord | undefined, div: Divergence | null): HTMLElement {
  const c = COLOR[series];
  const el = h("div", { class: `colhead${cfg?.calibrated ? " dashed" : ""}`, style: { "--c": c } },
    h("div", { class: "role" }, role),
    h("div", { class: "cfg" }, cfg ? configLabel(cfg) : "(none)", cfg?.bpw_all ? h("span", { class: "muted small", style: { fontWeight: 400 } }, `  ${fmtNum(cfg.bpw_all, 2)} bpw`) : null, cfg?.calibrated ? h("span", { class: "pill mute", style: { marginLeft: "6px" } }, "calibrated") : null));
  if (!run) { el.append(h("div", { class: "meta" }, h("span", { class: "pill mute" }, "no run for this seed yet"))); return el; }
  if (!ep) { el.append(h("div", { class: "meta" }, h("span", { class: "pill warn" }, "no episode for this item in this run"))); return el; }
  const ok = sc ? sc.success : ep.result?.success;
  el.append(h("div", { class: "meta" },
    h("span", { class: `pill ${ok ? "ok" : "bad"}` }, ok ? "✓ success" : "✗ failed"),
    sc ? h("span", { class: `pill ${sc.strict_success ? "ok" : "mute"}`, title: "strict success = success AND no parser diagnostic on any turn" }, sc.strict_success ? "strict ✓" : "strict ✗") : null,
    h("span", { class: "pill" }, `${ep.turns.length} turn${ep.turns.length === 1 ? "" : "s"}`),
    sc?.loop ? h("span", { class: "pill bad" }, "loop") : null, sc?.recovered ? h("span", { class: "pill ok" }, "recovered") : null,
    sc?.hallucinated_tool ? h("span", { class: "pill bad" }, "hallucinated tool") : null, sc?.wrong_tool ? h("span", { class: "pill warn" }, "wrong tool") : null,
    (sc?.malformed_kinds ?? []).map((k) => h("span", { class: "err-code" }, k)),
    div ? h("span", { class: "pill bad" }, "diverges") : series !== "ref" ? h("span", { class: "pill ok" }, "= reference") : null),
    h("div", { class: "muted small mono", style: { marginTop: "5px" }, title: run.run.run_id }, `trace seq ${sc ? `${sc.trace_first_seq}–${sc.trace_last_seq}` : "?"} · run ${shortHash(run.run.run_id.split("-")[0], 15)}`));
  return el;
}

function fmtVal(v: unknown): string {
  const s = JSON.stringify(v);
  if (s === undefined) return "∅";
  return s.length > 70 ? s.slice(0, 67) + "…" : s;
}

function callChip(c: ParsedCall, color: string, opts: { first?: Divergence | null; refMark?: string | null; argKey?: string }): HTMLElement {
  const args = Object.entries(c.arguments ?? {});
  const el = h("div", { class: `callchip${opts.first ? " first-div" : ""}${opts.refMark ? " ref-div" : ""}`, style: { "--c": color } },
    c.name ? h("span", { class: "fnname" }, c.name) : h("span", { class: "fnname" }, "(unparseable call)"),
    c.name ? "(" : "",
    args.map(([k, v], i) => h("span", null, h("span", { class: "argk" }, `${k}=`), h("span", { class: opts.first && opts.argKey === k ? "argdiff" : "" }, fmtVal(v)), i < args.length - 1 ? ", " : "")),
    c.name ? ")" : "",
    opts.first ? h("span", { class: "diff-tag" }, "first divergence") : null,
    opts.refMark ? h("span", { class: "diff-tag ref" }, `${opts.refMark} diverged from this`) : null,
    opts.first ? h("span", { class: "diff-note" }, opts.first.reason) : null,
    c.errors.length || c.format === "json" ? h("div", { class: "errs" }, c.format === "json" && !c.errors.includes("bad_json") && !c.errors.includes("json_format") ? h("span", { class: "err-code" }, "json_format") : null, c.errors.map((e) => h("span", { class: "err-code" }, e))) : null);
  return el;
}

function turnCell(ep: Episode | null, t: number, color: string, div: Divergence | null, refMarks: { who: string; ref: Action }[], isCand = false): HTMLElement {
  const turn: Turn | undefined = ep?.turns[t];
  const divTurn = div ? (div.cand ?? div.ref)?.turn ?? null : null;
  if (!ep) return h("div", { class: "turn empty" }, "–");
  if (!turn) {
    // the candidate ended: if that is where it diverged, say so
    if (isCand && div && !div.cand && divTurn === t) return h("div", { class: "turn diverges empty" }, "trajectory ended here · ", div.reason);
    return h("div", { class: "turn empty" }, "no more turns");
  }
  const after = isCand && div && divTurn !== null && t > divTurn;
  const isDiv = isCand && div && div.cand !== null && div.cand.turn === t;
  const diag = turn.errors.map((e) => h("span", { class: "err-code" }, e));
  const valid = turn.calls.filter((c) => c.name);
  const wasRefMark = (callIndex: number): string | null => {
    const hit = refMarks.find((m) => m.ref.turn === t && m.ref.callIndex === callIndex && m.ref.kind === "call");
    return hit ? hit.who : null;
  };
  const out = h("div", { class: "out" });
  if (turn.calls.length) {
    if (turn.content) out.append(h("div", { class: "say" }, h("span", { class: "tag" }, "text"), turn.content));
    let vi = 0;
    for (const c of turn.calls) {
      const idx = c.name ? vi++ : 0;
      const firstHere = !!(isDiv && div && div.cand && div.cand.kind === (c.name ? "call" : "malformed") && div.cand.callIndex === idx);
      out.append(callChip(c, color, { first: firstHere ? div : null, refMark: c.name ? wasRefMark(idx) : null, argKey: firstHere ? div?.argKey : undefined }));
    }
    if (!valid.length) out.append(h("div", { class: "muted small", style: { marginTop: "4px" } }, "The proxy hands this back as plain text: no tool call was executed."));
  } else {
    const firstHere = !!(isDiv && div && div.cand && div.cand.kind === "say");
    out.append(h("div", { class: "say", style: firstHere ? { background: "var(--bad-tint)", outline: "2px solid #f2c9c5" } : undefined },
      h("span", { class: "tag" }, "answer"), turn.text,
      firstHere && div ? h("div", { class: "callchip first-div", style: { marginTop: "5px" } }, h("span", { class: "diff-tag" }, "first divergence"), h("span", { class: "diff-note" }, div.reason)) : null));
  }
  const incoming = t === 0 ? [] : turn.incoming;
  return h("div", { class: `turn${isDiv ? " diverges" : ""}${after ? " after" : ""}`, style: { "--c": color } },
    h("div", { class: "turn-h" }, h("b", null, `Turn ${t}`), h("span", null, `${fmtTokens(turn.prompt_tokens)} prompt tok · ${turn.completion_tokens} out · ${turn.wall_ms === null ? "–" : (turn.wall_ms / 1000).toFixed(1) + "s"}`)),
    incoming.map((m) => h("div", { class: "inmsg", title: m.content ?? "" }, h("span", { class: "role" }, m.role === "tool" ? "tool result" : m.role), (m.content ?? "").length > 220 ? (m.content ?? "").slice(0, 217) + "…" : m.content ?? "")),
    out,
    diag.length || (turn.finish_reason && turn.finish_reason !== "stop") ? h("div", { class: "diag" }, h("span", { class: "muted small" }, "parser:"), diag, turn.finish_reason && turn.finish_reason !== "stop" ? h("span", { class: "pill warn" }, `finish: ${turn.finish_reason}`) : null) : turn.strict_ok === true ? h("div", { class: "diag" }, h("span", { class: "muted small" }, "parser: clean")) : null,
    h("details", { class: "rawtoggle" }, h("summary", null, "raw model output"), h("pre", { class: "code" }, turn.text)),
  );
}
