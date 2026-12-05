export function fmtDuration(s: number | null | undefined): string {
  if (s === null || s === undefined || !isFinite(s)) return "–";
  s = Math.max(0, Math.round(s));
  const d = Math.floor(s / 86400), hh = Math.floor((s % 86400) / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
  if (d) return `${d}d ${hh}h`;
  if (hh) return `${hh}h ${String(m).padStart(2, "0")}m`;
  if (m) return `${m}m ${String(sec).padStart(2, "0")}s`;
  return `${sec}s`;
}

export function fmtAgo(epochS: number | null | undefined, nowMs = Date.now()): string {
  if (epochS === null || epochS === undefined) return "–";
  return `${fmtDuration(nowMs / 1000 - epochS)} ago`;
}

export function fmtPct(x: number | null | undefined, digits = 0): string {
  return x === null || x === undefined || !isFinite(x) ? "–" : `${(x * 100).toFixed(digits)}%`;
}

export function fmtNum(x: number | null | undefined, digits = 1): string {
  return x === null || x === undefined || !isFinite(x) ? "–" : x.toFixed(digits);
}

export function fmtUsd(x: number | null | undefined, digits = 2): string {
  return x === null || x === undefined ? "–" : `$${x.toFixed(digits)}`;
}

export function fmtTokens(n: number | null | undefined): string {
  if (n === null || n === undefined) return "–";
  return n >= 1000 ? `${(n / 1000).toFixed(n >= 10000 ? 0 : 1)}k` : String(n);
}

export function fmtUtc(iso: string | null | undefined): string {
  if (!iso) return "–";
  return iso.replace("T", " ").replace("Z", " UTC");
}

export function shortHash(h: string | null | undefined, n = 10): string {
  return h ? h.slice(0, n) : "–";
}

export function epoch(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const t = Date.parse(iso);
  return isNaN(t) ? null : t / 1000;
}

export const esc = (s: string): string => s.replace(/'/g, "''");
