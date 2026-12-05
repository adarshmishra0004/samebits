// predev/prebuild: make sure public/data exists. On a fresh checkout there is no real data yet, so build the
// synthetic fixture and export it (the dashboard then shows its FIXTURE DATA banner).
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const site = resolve(dirname(fileURLToPath(import.meta.url)), "..");
if (existsSync(resolve(site, "public/data/meta.json"))) process.exit(0);
console.log("public/data/meta.json missing: generating the synthetic fixture and exporting it");
const run = (args) => {
  const r = spawnSync("node", [resolve(site, "scripts/run-py.mjs"), ...args], { stdio: "inherit", cwd: site });
  if (r.status !== 0) process.exit(r.status ?? 1);
};
if (!existsSync(resolve(site, "fixture/FIXTURE"))) run(["scripts/fixture.py", "--out", "fixture"]);
run(["scripts/export.py", "--root", "fixture", "--out", "public/data"]);
