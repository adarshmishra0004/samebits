import type { Bundle, Episode, Ledger, Meta, Plan, RunRecord, Config } from "./types";

const BASE = `${import.meta.env.BASE_URL}data/`;

async function getJson<T>(path: string, fresh: boolean): Promise<T> {
  const r = await fetch(`${BASE}${path}${fresh ? `?t=${Date.now()}` : ""}`, { cache: fresh ? "no-store" : "default" });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

/** Load the small JSON files. `fresh` bypasses the browser cache (live refresh). */
export async function loadBundle(fresh = false): Promise<Bundle> {
  const meta = await getJson<Meta>("meta.json", true);   // meta last written by the exporter: always fetch fresh
  const [runs, configs, ledger] = await Promise.all([
    getJson<RunRecord[]>("runs.json", fresh), getJson<Config[]>("configs.json", fresh), getJson<Ledger>("ledger.json", fresh),
  ]);
  const plan = meta.has_plan ? await getJson<Plan>("plan.json", fresh).catch(() => null) : null;
  return { meta, runs, configs, ledger, plan };
}

export async function loadItemsParquet(fresh = false): Promise<Uint8Array> {
  const r = await fetch(`${BASE}items.parquet${fresh ? `?t=${Date.now()}` : ""}`, { cache: fresh ? "no-store" : "default" });
  if (!r.ok) throw new Error(`items.parquet: HTTP ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

/** Same slug rule as scripts/export.py. */
export const episodeSlug = (episodeId: string): string => episodeId.replace(/[^A-Za-z0-9._-]/g, "_");

const episodeCache = new Map<string, Promise<Episode | null>>();
export function loadEpisode(runId: string, episodeId: string): Promise<Episode | null> {
  const key = `${runId}/${episodeId}`;
  let p = episodeCache.get(key);
  if (!p) {
    p = fetch(`${BASE}episodes/${runId}/${episodeSlug(episodeId)}.json`)
      .then((r) => (r.ok ? (r.json() as Promise<Episode>) : null))
      .catch(() => null);
    episodeCache.set(key, p);
  }
  return p;
}
