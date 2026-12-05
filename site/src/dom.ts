type Child = Node | string | number | null | undefined | false | Child[];
type Attrs = Record<string, unknown>;

/** Tiny hyperscript helper: h("div", {class: "x", onclick: fn}, child, ...). */
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs?: Attrs | null, ...children: Child[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs ?? {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") el.className = String(v);
    else if (k === "style" && typeof v === "object") setStyle(el, v as Record<string, string>);
    else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2).toLowerCase(), v as EventListener);
    else if (k === "dataset" && typeof v === "object") Object.assign(el.dataset, v);
    else if (v === true) el.setAttribute(k, "");
    else el.setAttribute(k, String(v));
  }
  append(el, children);
  return el;
}

/** CSS custom properties ("--c") need setProperty; ordinary camelCase keys go through the style object. */
function setStyle(el: HTMLElement, styles: Record<string, string>): void {
  for (const [k, val] of Object.entries(styles)) {
    if (val === undefined || val === null) continue;
    if (k.startsWith("--")) el.style.setProperty(k, String(val));
    else (el.style as unknown as Record<string, string>)[k] = String(val);
  }
}

function append(el: Node, children: Child[]): void {
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    if (Array.isArray(c)) append(el, c);
    else el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

export function svg(tag: string, attrs?: Attrs, ...children: Child[]): SVGElement {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs ?? {})) if (v !== undefined && v !== null) el.setAttribute(k, String(v));
  append(el, children);
  return el;
}

export function clear(el: Element): void { while (el.firstChild) el.removeChild(el.firstChild); }

// ---- one shared tooltip for hover layers (every mark that carries information gets one) ----
let tipEl: HTMLDivElement | null = null;
export function tooltip(target: Element, content: () => Node | string): void {
  const show = (x: number, y: number) => {
    if (!tipEl) { tipEl = h("div", { class: "tooltip", role: "tooltip" }); document.body.appendChild(tipEl); }
    clear(tipEl);
    const c = content();
    tipEl.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    tipEl.style.display = "block";
    const r = tipEl.getBoundingClientRect();
    const left = Math.min(Math.max(8, x + 14), window.innerWidth - r.width - 8);
    const top = y + 18 + r.height > window.innerHeight ? Math.max(8, y - r.height - 12) : y + 18;
    tipEl.style.left = `${left}px`;
    tipEl.style.top = `${top}px`;
  };
  const hide = () => { if (tipEl) tipEl.style.display = "none"; };
  target.addEventListener("mousemove", (e) => show((e as MouseEvent).clientX, (e as MouseEvent).clientY));
  target.addEventListener("mouseleave", hide);
  target.addEventListener("focus", () => { const r = target.getBoundingClientRect(); show(r.left, r.bottom - 14); });
  target.addEventListener("blur", hide);
}
