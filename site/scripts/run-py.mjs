// Run a Python script with the repo's .venv (pyarrow, zstandard, pyyaml live there), falling back to python3.
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const site = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const venv = resolve(site, "../.venv/bin/python");
const py = process.env.PYTHON || (existsSync(venv) ? venv : "python3");
const r = spawnSync(py, process.argv.slice(2), { stdio: "inherit", cwd: site });
process.exit(r.status ?? 1);
