// Hash router: #/<view>?k=v&k=v. Hash routing keeps the bundle deployable on any static host, and every
// trace stays linkable (the Item diff view puts its whole state in the URL).
export interface Route { view: string; params: URLSearchParams }

export function parseHash(hash = location.hash): Route {
  const raw = hash.replace(/^#\/?/, "");
  const [path, query = ""] = raw.split("?");
  return { view: path || "health", params: new URLSearchParams(query) };
}

export function linkTo(view: string, params: Record<string, string | number | null | undefined> = {}): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== null && v !== undefined && v !== "") q.set(k, String(v));
  const s = q.toString();
  return `#/${view}${s ? "?" + s : ""}`;
}

/** Update the hash without adding a history entry (used while the user changes filters). */
export function replaceParams(view: string, params: Record<string, string | number | null | undefined>): void {
  history.replaceState(null, "", linkTo(view, params));
}

export function onRoute(cb: (r: Route) => void): void {
  window.addEventListener("hashchange", () => cb(parseHash()));
}
