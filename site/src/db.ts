// DuckDB-WASM, bundled locally (no CDN): the published site must work from any static host, offline included.
// Only the "eh" build is shipped (every current browser supports WebAssembly exception handling), which keeps the
// bundle to one ~34 MB wasm file instead of three. The wasm loads lazily; views render from JSON first.
import * as duckdb from "@duckdb/duckdb-wasm";
import ehWasm from "@duckdb/duckdb-wasm/dist/duckdb-eh.wasm?url";
import ehWorker from "@duckdb/duckdb-wasm/dist/duckdb-browser-eh.worker.js?url";
import { loadItemsParquet } from "./data";
import type { ItemRow } from "./types";

let dbPromise: Promise<duckdb.AsyncDuckDB> | null = null;
let conn: duckdb.AsyncDuckDBConnection | null = null;
let loadedVersion = "";

export function getDb(): Promise<duckdb.AsyncDuckDB> {
  if (!dbPromise) {
    dbPromise = (async () => {
      const worker = new Worker(ehWorker);
      const db = new duckdb.AsyncDuckDB(new duckdb.ConsoleLogger(duckdb.LogLevel.WARNING), worker);
      await db.instantiate(ehWasm);
      conn = await db.connect();
      return db;
    })();
  }
  return dbPromise;
}

/** (Re)register data/items.parquet as the `items` view. `version` (the export timestamp) avoids needless reloads. */
export async function loadItems(version: string, fresh = false): Promise<void> {
  const db = await getDb();
  if (version && version === loadedVersion) return;
  const bytes = await loadItemsParquet(fresh);
  await db.registerFileBuffer("items.parquet", bytes);
  await conn!.query("create or replace view items as select * from read_parquet('items.parquet')");
  loadedVersion = version;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type Row = Record<string, any>;

/** Run SQL and return plain JS rows (BigInt -> number, Arrow lists -> arrays). */
export async function query<T = Row>(sql: string): Promise<T[]> {
  await getDb();
  const res = await conn!.query(sql);
  const names = res.schema.fields.map((f) => f.name);
  return res.toArray().map((r) => {
    const o: Row = {};
    for (const n of names) {
      let v = r[n];
      if (typeof v === "bigint") v = Number(v);
      else if (v && typeof v === "object" && typeof v.toArray === "function") v = Array.from(v.toArray(), (x: unknown) => (typeof x === "bigint" ? Number(x) : x));
      o[n] = v;
    }
    return o as T;
  });
}

export type { ItemRow };
