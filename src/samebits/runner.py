"""``samebits run spec.yaml``: expand configs x benches x seeds, run each cell, leave evidence.

For every cell (config, bench, seed) the runner

1. starts the model server and a proxy that writes the hash-chained trace,
2. runs the 5 canary prompts, then the benchmark adapter, then the canaries again,
3. seals the trace, writes ``run.json`` and appends one line to ``LEDGER.md``.

It is resumable: a cell that already has a closed run (same config, bench, seed, sampler and
item list) is skipped. Infrastructure failures (a crashed server, a timeout, out of memory) are
retried and logged in ``run.json``; nothing the model said can cause a retry (CLAUDE.md rule 5).
A canary mismatch stops the whole batch.

Benchmark adapters implement the :class:`BenchAdapter` protocol, in-process
(``"package.module:Class"``) or as a subprocess (``{cmd: [...]}``, e.g. in ``.venv-bench``).
"""
from __future__ import annotations

import importlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import httpx
import yaml

from . import canary as canary_mod
from . import gemini as gemini_mod
from . import manifest as mf
from . import procinfo
from .bench.common import item_allowed_for_model
from .errors import EX_FATAL, EX_TEMPFAIL, BatchStop, InfrastructureError, is_infrastructure_exception
from .ledger import (ChainReport, Layout, LedgerEntry, append_ledger, canonical, check_trace, find_trace, iter_checked,
                     parse_ledger, repeated_turns, sha256_file, sha256_hex, split_config_id)

TIER_ORDER_MODELS = ["qwen35-4b", "qwen35-2b", "qwen35-9b"]  # 4B is the core model (p1-models brief)
HEADLINE = {"Q4_K_M", "4bit-gs64"}
CALIBRATED = {"Q4_K_M-imat", "IQ4_XS-imat", "dwq-4bit"}
EXTRAS = {"mxfp4", "mixed_4_6", "4bit-gs64-fp32head"}
FP32_HEAD_SUFFIX = "-fp32head"   # config 4bit-gs64-fp32head = the 4bit-gs64 files with the final norm + LM head in float32
DEFAULT_CTX = 32768       # llama-server -c when nothing says otherwise (BFCL, tau2: see configs/study.yaml)
CTX_STEP = 4096           # -c is rounded up to a multiple of this: 64k StateCarry -> 69,632, 32k -> 36,864


class BatchAborted(RuntimeError):
    """The batch must stop (canary mismatch, battery power, infrastructure failed past the retry limit)."""


class BenchAdapter(Protocol):
    def run(self, endpoint: str, items: Sequence[Any], seed: int, run_id: str, out_dir: Path) -> dict[str, Any] | None:
        """Run every item against ``endpoint`` (an OpenAI base URL ending in /v1), sending the
        ``X-Samebits-*`` headers (docs/CONTRACTS.md §2), and write ``out_dir/results.jsonl`` (§6).
        May return ``{"simulator": {provider, model, temperature}}``. Raise
        :class:`InfrastructureError` (or let httpx transport errors out) for infrastructure failures."""
        ...


class Server(Protocol):
    origin: str      # http://127.0.0.1:PORT
    endpoint: str    # origin + /v1

    def alive(self) -> bool: ...
    def close_trace(self) -> dict[str, Any]: ...
    def stop(self) -> None: ...


class Launcher(Protocol):
    def prepare(self, config_id: str, ctx: int | None = None) -> None: ...
    def start(self, config_id: str, sampling: dict[str, Any], trace_path: Path, run_dir: Path) -> Server: ...
    def shutdown(self) -> None: ...


# ------------------------------------------------------------------ spec and plan
@dataclass
class Tier:
    """One group of cells (PLAN.md §6 T1..T4): its own configs, benches, seeds and, optionally, sampler."""
    name: str
    configs: list[str]
    benches: list[str]
    seeds: list[int]
    seeds_by_model: dict[str, list[int]] = field(default_factory=dict)   # e.g. {"qwen35-9b": [0, 1]}
    benches_by_model: dict[str, list[str]] = field(default_factory=dict)  # e.g. {"qwen35-9b": ["bfcl", "statecarry"]}
    items: dict[str, str] = field(default_factory=dict)      # bench -> item list file that replaces the spec's (noise floor)
    priority: int | None = None          # fixed priority of every cell (1 = run first); default: priority_of()
    sampling: dict[str, Any] | None = None   # replaces the spec's sampler (the greedy arm)
    enable_thinking: bool | None = None
    note: str = ""

    def seeds_for(self, config_id: str) -> list[int]:
        return list(self.seeds_by_model.get(split_config_id(config_id)[0], self.seeds))

    def benches_for(self, config_id: str) -> list[str]:
        return list(self.benches_by_model.get(split_config_id(config_id)[0], self.benches))


@dataclass
class RunSpec:
    configs: list[str] = field(default_factory=list)
    benches: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=list)
    items: dict[str, str] = field(default_factory=dict)       # bench -> item list file (relative to the repo root)
    adapters: dict[str, Any] = field(default_factory=dict)
    sampling: dict[str, Any] = field(default_factory=lambda: {
        "mode": "override", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "max_tokens": 2048})
    enable_thinking: bool = False
    priority: dict[str, int] = field(default_factory=dict)
    max_retries: int = 2
    require_ac_power: bool = True
    caffeinate: bool = True
    canaries: str = "configs/canaries.yaml"
    server: dict[str, Any] = field(default_factory=dict)     # health_timeout_s; ctx: int | {bench: int}; ctx_min
    name: str = "batch"
    output_root: str = "."                                   # where runs/, data/ and LEDGER.md go (relative to the repo root); the pilot: "pilot"
    tiers: list[Any] = field(default_factory=list)           # [Tier | dict]; empty = one tier from configs/benches/seeds
    estimates: dict[str, Any] = field(default_factory=dict)  # dry run only: {bench: {usd_per_episode: float}}

    def __post_init__(self) -> None:
        self.tiers = [t if isinstance(t, Tier) else Tier(**t) for t in self.tiers]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunSpec":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown keys in run spec: {sorted(unknown)}")
        spec = cls(**raw)
        spec.validate()
        return spec

    def all_tiers(self) -> list[Tier]:
        if self.tiers:
            return list(self.tiers)
        return [Tier("all", self.configs, self.benches, self.seeds)]

    def validate(self) -> None:
        names = [t.name for t in self.all_tiers()]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate tier names: {names}")
        for t in self.all_tiers():
            for c in t.configs:
                split_config_id(c)
            benches = set(t.benches) | {b for bs in t.benches_by_model.values() for b in bs}
            missing = [b for b in sorted(benches) if b not in self.items and b not in t.items]
            if missing:
                raise ValueError(f"tier {t.name}: no item list for benches {missing}")
            if not t.seeds and not t.seeds_by_model:
                raise ValueError(f"tier {t.name}: no seeds")

    @property
    def all_benches(self) -> list[str]:
        seen: list[str] = []
        for t in self.all_tiers():
            for b in [*t.benches, *(x for bs in t.benches_by_model.values() for x in bs)]:
                if b not in seen:
                    seen.append(b)
        return seen

    def items_path(self, tier: Tier, bench: str) -> str:
        """The item list file a tier uses for a bench (its own override, else the spec's)."""
        return tier.items.get(bench) or self.items[bench]

    def sampling_for(self, seed: int, tier: Tier | None = None) -> dict[str, Any]:
        """The sampler recorded in run.json and given to the proxy for one seed (a tier may replace it)."""
        smp = tier.sampling if tier is not None and tier.sampling is not None else self.sampling
        think = tier.enable_thinking if tier is not None and tier.enable_thinking is not None else self.enable_thinking
        return {"sampling": smp.get("mode", "override"), "temperature": smp["temperature"],
                "top_p": smp.get("top_p", 1.0), "top_k": smp.get("top_k", 0),
                "min_p": smp.get("min_p", 0.0), "max_tokens": smp.get("max_tokens", 2048),
                "run_seed": seed, "enable_thinking": think}


@dataclass(frozen=True)
class Cell:
    config_id: str
    bench: str
    seed: int
    priority: int
    tier: str = ""
    sampling: dict[str, Any] | None = field(default=None, compare=False, hash=False)
    items: str = ""          # item list file of this cell (relative to the repository root)


def load_grid(layout: Layout) -> dict[tuple[str, str], str]:
    """(runtime, quant id) -> tier, from configs/grid.yaml."""
    p = layout.configs / "grid.yaml"
    if not p.exists():
        return {}
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return {(rt, q["id"]): q.get("tier", "") for rt in ("gguf", "mlx") for q in raw.get(rt, [])}


def priority_of(config_id: str, bench: str, grid: Mapping[tuple[str, str], str]) -> int:
    """PLAN.md §6 priority: 1 H1 core, 2 calibrated pairs, 3 their StateCarry, 4 bpw curve, 5 extras."""
    _, runtime, quant = split_config_id(config_id)
    tier = grid.get((runtime, quant), "")
    if tier == "ref" or quant in HEADLINE:
        return 1
    if quant in CALIBRATED:
        return 3 if bench == "statecarry" else 2
    if quant in EXTRAS or tier == "sens":
        return 5
    return 4


def plan_runs(spec: RunSpec, layout: Layout) -> list[Cell]:
    """Every cell, most important first: priority, then seed (so a partial batch has seed 0 of
    everything before seed 1 of anything), then model size order, then the spec's own order."""
    grid = load_grid(layout)
    cells = []
    for ti, tier in enumerate(spec.all_tiers()):
        for ci, config_id in enumerate(tier.configs):
            for bi, bench in enumerate(tier.benches_for(config_id)):
                for seed in tier.seeds_for(config_id):
                    prio = tier.priority if tier.priority is not None else spec.priority.get(
                        config_id, priority_of(config_id, bench, grid))
                    cells.append(((prio, seed, _model_rank(config_id), ti, ci, bi),
                                  Cell(config_id, bench, seed, prio, tier.name, spec.sampling_for(seed, tier),
                                       spec.items_path(tier, bench))))
    return [c for _, c in sorted(cells, key=lambda x: x[0])]


def _model_rank(config_id: str) -> int:
    model = split_config_id(config_id)[0]
    return TIER_ORDER_MODELS.index(model) if model in TIER_ORDER_MODELS else len(TIER_ORDER_MODELS)


def load_items(path: Path, model: str | None = None) -> tuple[list[Any], dict[str, Any]]:
    """Item list file -> (items, {path, sha256, n}). ``.jsonl``: one JSON value per line;
    ``.json``: a list, or an object with an ``items`` list; anything else: one id per line.

    With ``model``, an item that carries ``"models": [...]`` is kept only if ``model`` is listed (the 9B skips the
    64k StateCarry bucket this way, Decision 10). ``sha256`` is always the hash of the whole file; ``n`` counts the
    kept items, and ``filtered_for_model`` says which model the list was cut for."""
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    if path.suffix == ".jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
    elif path.suffix == ".json":
        data = json.loads(text)
        items = data["items"] if isinstance(data, dict) else data
    else:
        items = [line.strip() for line in text.splitlines() if line.strip()]
    meta: dict[str, Any] = {"path": path.as_posix(), "sha256": sha256_hex(raw)}
    kept = [it for it in items if item_allowed_for_model(it, model)]
    if len(kept) != len(items):
        meta["filtered_for_model"] = model
    meta["n"] = len(kept)
    return kept, meta


def cell_key(config_id: str, bench: str, seed: int, sampling: dict[str, Any], item_sha256: str) -> str:
    return sha256_hex(canonical([config_id, bench, seed, sampling, item_sha256]))


def index_runs(layout: Layout) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """({cell_key: run_id of the closed run}, {cell_key: (run_id, status)} of unclosed runs)."""
    closed: dict[str, str] = {}
    unclosed: dict[str, tuple[str, str]] = {}
    for d in layout.run_dirs():
        try:
            m = mf.read_json(d / "run.json")
            k = cell_key(m["config_id"], m["bench"], m["seed"], m["sampling"], m["item_list"]["sha256"])
        except (OSError, KeyError, json.JSONDecodeError):
            continue
        if m.get("status") == "closed":
            closed[k] = m["run_id"]
        else:
            unclosed[k] = (m["run_id"], m.get("status", "?"))
    return closed, unclosed


# ------------------------------------------------------------------ adapters
def without_private_paths(text: str, root: Path) -> str:
    """``text`` with paths under the repository made relative and the home folder written ``~``. Run folders are
    published as they are, and a home path holds the user's name."""
    for base in sorted({str(root), str(Path(root).resolve())}, key=len, reverse=True):
        text = text.replace(base + "/", "")
    return text.replace(str(Path.home()), "~")


class SubprocessAdapter:
    """Runs an adapter as ``<cmd> --endpoint E --items PATH --seed S --run-id R --out-dir D``
    (for benchmarks whose dependencies live in ``.venv-bench``). ``PATH`` is ``out_dir/items.json``: exactly the
    items of this run (already cut for the model, ``{"items": [...]}``). Exit 0 = done; exit 75
    (:data:`~samebits.errors.EX_TEMPFAIL`) = infrastructure failure; anything else = error. The LAST stdout line is
    one JSON object (the outcome; it may carry ``{"simulator": {...}}``)."""

    def __init__(self, cmd: Sequence[str], items_path: Path, cwd: Path):
        self.cmd, self.items_path, self.cwd = list(cmd), items_path, cwd

    def run(self, endpoint: str, items: Sequence[Any], seed: int, run_id: str, out_dir: Path) -> dict[str, Any] | None:
        out_dir.mkdir(parents=True, exist_ok=True)
        items_file = out_dir / "items.json"
        items_file.write_text(json.dumps({"items": list(items)}, ensure_ascii=False), encoding="utf-8")
        args = [*self.cmd, "--endpoint", endpoint, "--items", str(items_file), "--seed", str(seed),
                "--run-id", run_id, "--out-dir", str(out_dir)]
        with open(out_dir / "adapter.log", "ab") as log:
            p = subprocess.run(args, cwd=self.cwd, stdout=subprocess.PIPE, stderr=log, check=False)
        log_path = out_dir / "adapter.log"
        log_path.write_text(without_private_paths(log_path.read_text(encoding="utf-8", errors="replace"), self.cwd), encoding="utf-8")
        log_text = without_private_paths(p.stdout.decode("utf-8", "replace"), self.cwd)
        (out_dir / "adapter.stdout").write_text(log_text, encoding="utf-8")
        if p.returncode == EX_FATAL:      # fatal: stop the whole batch (a refused budget). Never retried.
            raise BatchAborted(f"adapter {self.cmd[0]} stopped the batch (exit {EX_FATAL}): "
                               f"{_fatal_reason(out_dir / 'adapter.log')}; see {out_dir / 'adapter.log'}")
        if p.returncode == EX_TEMPFAIL:
            raise InfrastructureError(f"adapter exited {EX_TEMPFAIL} (infrastructure failure); see {out_dir / 'adapter.log'}")
        if p.returncode != 0:
            raise RuntimeError(f"adapter {self.cmd[0]} exited {p.returncode}; see {without_private_paths(str(out_dir / 'adapter.log'), Path.cwd())}")
        lines = [ln for ln in log_text.strip().splitlines() if ln.strip()]
        if not lines:
            return None
        try:
            out = json.loads(lines[-1])
        except json.JSONDecodeError as e:
            raise RuntimeError(f"adapter {self.cmd[0]}: the last stdout line must be one JSON object, got "
                               f"{lines[-1][:120]!r}") from e
        return out if isinstance(out, dict) else None


def _fatal_reason(log_path: Path) -> str:
    """The "FATAL, STOP THE BATCH: ..." line an adapter printed (it names the cap), from the end of its log."""
    try:
        text = log_path.read_bytes()[-20000:].decode("utf-8", "replace")
    except OSError:
        return "no reason in the log"
    lines = [ln for ln in text.splitlines() if ln.startswith("FATAL, STOP THE BATCH:")]
    return lines[-1].split(":", 1)[1].strip() if lines else "no reason in the log"


def resolve_adapter(entry: Any, items_path: Path, root: Path) -> BenchAdapter:
    if hasattr(entry, "run"):
        return entry
    if isinstance(entry, dict) and "cmd" in entry:
        return SubprocessAdapter(entry["cmd"], items_path, root)
    if isinstance(entry, str) and ":" in entry:
        mod, attr = entry.split(":", 1)
        obj: Any = getattr(importlib.import_module(mod), attr)
        adapter: Any = obj() if isinstance(obj, type) or (callable(obj) and not hasattr(obj, "run")) else obj
        if not hasattr(adapter, "run"):
            raise TypeError(f"{entry} did not give an object with run()")
        return adapter
    raise ValueError(f"cannot resolve adapter from {entry!r}")


# ------------------------------------------------------------------ launchers
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(url: str, timeout: float, alive: Callable[[], bool] | None = None) -> None:
    """Poll ``url`` until it answers 200. Raises InfrastructureError on timeout or if the process died."""
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        if alive is not None and not alive():
            raise InfrastructureError(f"process died while waiting for {url}")
        try:
            if httpx.get(url, timeout=5.0).status_code == 200:
                return
        except httpx.HTTPError as e:
            last = type(e).__name__
        time.sleep(0.25)
    raise InfrastructureError(f"{url} not healthy after {timeout:.0f}s ({last})")


def proxy_args(config_id: str, sampling: dict[str, Any], trace_path: Path, port: int, tokenizer: Path, *,
               llama_url: str | None = None, mlx_model: Path | None = None, ctx: int | None = None,
               windows: dict[str, int] | None = None) -> list[str]:
    """Arguments of ``python -m samebits.proxy`` for one run. Fairness invariants: no ``--cache-prompt``; the same
    registered window per growing benchmark (``windows``, Decision 15) for every config."""
    runtime = split_config_id(config_id)[1]
    args = ["--backend", "llamacpp" if runtime == "gguf" else "mlx", "--tokenizer", str(tokenizer),
            "--config-id", config_id, "--sampling", sampling["sampling"],
            "--temperature", str(sampling["temperature"]), "--top-p", str(sampling["top_p"]),
            "--top-k", str(sampling["top_k"]), "--min-p", str(sampling["min_p"]),
            "--max-tokens", str(sampling["max_tokens"]), "--run-seed", str(sampling["run_seed"]),
            "--trace", str(trace_path), "--host", "127.0.0.1", "--port", str(port)]
    if sampling.get("enable_thinking"):
        args.append("--enable-thinking")
    for bench, n in sorted((windows or {}).items()):
        args += ["--window", f"{bench}={int(n)}"]
    if split_config_id(config_id)[2].endswith(FP32_HEAD_SUFFIX):    # the sensitivity arm: same files, float32 head
        if runtime != "mlx":
            raise ValueError(f"{config_id}: the float32-head arm exists for MLX only")
        args.append("--fp32-head")
    if runtime == "gguf":
        args += ["--llama-url", llama_url or ""]
    else:
        if not ctx:
            raise ValueError(f"{config_id}: an MLX proxy needs the token ceiling (ctx)")
        args += ["--mlx-model", str(mlx_model), "--ctx", str(ctx)]
    return args


def _terminate(p: subprocess.Popen[bytes] | None, grace: float = 20.0) -> None:
    if p is None or p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        p.terminate()
    try:
        p.wait(grace)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            p.kill()
        p.wait()


class ProcessServer:
    """A proxy subprocess (plus the llama-server it talks to, if any)."""

    def __init__(self, proxy: subprocess.Popen[bytes], port: int, backend: subprocess.Popen[bytes] | None = None):
        self.proxy, self.backend = proxy, backend
        self.origin = f"http://127.0.0.1:{port}"
        self.endpoint = self.origin + "/v1"

    def alive(self) -> bool:
        return self.proxy.poll() is None and (self.backend is None or self.backend.poll() is None)

    def memory(self) -> dict[str, Any]:
        """Peak footprints, read while the processes still live (decision 18; procinfo.py)."""
        if self.backend is not None:
            return procinfo.memory_record(("llama-server", self.backend.pid), self.proxy.pid)
        return procinfo.memory_record(("proxy", self.proxy.pid), None)

    def exit_report(self) -> str:
        """The state of both processes, for the retry reason: a dead server must leave its cause in the evidence."""
        parts = []
        if self.backend is not None:       # a server that is dying gets a moment to finish dying
            parts.append(f"llama-server {procinfo.describe_exit(self.backend, wait=2.0)}")
        parts.append(f"proxy {procinfo.describe_exit(self.proxy)}")
        return ", ".join(parts)

    def close_trace(self) -> dict[str, Any]:
        r = httpx.post(f"{self.origin}/samebits/trace/close", timeout=300.0)
        r.raise_for_status()
        return r.json()

    def stop(self) -> None:
        _terminate(self.proxy)   # SIGTERM -> lifespan shutdown seals the trace if it is still open


class LocalLauncher:
    """Real runtimes on this machine. GGUF: ``scripts/serve_llamacpp.sh`` (a fresh llama-server per run, so that its
    lifetime peak memory is that run's, exactly as for the MLX proxy) + a proxy per run. MLX: the proxy loads the model."""

    def __init__(self, layout: Layout, server_cfg: Mapping[str, Any] | None = None, log: Callable[[str], None] = print):
        self.layout, self.cfg, self.log = layout, dict(server_cfg or {}), log
        self._llama: subprocess.Popen[bytes] | None = None
        self._llama_for: str | None = None
        self._llama_ctx = 0
        self._llama_port = 0
        self._llama_served = False          # a llama-server serves one run
        self._ctx: dict[str, int] = {}      # config_id -> the -c its server must have

    # -- model files come from the artifact manifest
    def _files(self, config_id: str) -> list[Path]:
        manifest, _ = mf.load_artifact_manifest(self.layout, config_id)
        if manifest is None:   # a setup error, not an infrastructure failure: do not retry
            raise FileNotFoundError(f"no artifact manifest for {config_id}: cannot locate the model files")
        return [mf.resolve_model_file(self.layout, f["path"]) for f in manifest["files"]]

    def model_path(self, config_id: str) -> Path:
        files = self._files(config_id)
        if split_config_id(config_id)[1] == "gguf":
            ggufs = [f for f in files if f.suffix == ".gguf"]
            if len(ggufs) != 1:
                raise ValueError(f"{config_id}: expected exactly one .gguf in the manifest, found {len(ggufs)}")
            return ggufs[0]
        return Path(os.path.commonpath([str(f.parent) for f in files]))

    def tokenizer_dir(self, config_id: str) -> Path:
        model = split_config_id(config_id)[0]
        models = yaml.safe_load((self.layout.configs / "models.yaml").read_text(encoding="utf-8"))["models"]
        return mf.models_dir() / "hf" / models[model]["hf_repo"].split("/")[-1]

    def ctx_of(self, config_id: str) -> int:
        """The token ceiling of ``config_id``: llama-server's ``-c``, and the same number for an MLX config."""
        return int(self._ctx.get(config_id) or self.cfg.get("ctx") or DEFAULT_CTX)

    def prepare(self, config_id: str, ctx: int | None = None) -> None:
        """Start (or keep) the server of ``config_id``. ``ctx`` is the context window it must have: the longest
        prompt of any cell of this config plus ``max_tokens`` (the runner computes it from the spec). The server is
        restarted if a different window is needed."""
        if ctx is not None:
            self._ctx[config_id] = ctx
        if split_config_id(config_id)[1] != "gguf":
            self._stop_llama()          # free the memory before an MLX model loads
            return
        want = self.ctx_of(config_id)
        if (self._llama_for == config_id and self._llama_ctx == want and not self._llama_served
                and self._llama is not None and self._llama.poll() is None):
            return
        self._stop_llama()
        gguf = self.model_path(config_id)
        self._llama_port = free_port()
        self._llama_ctx = want
        ctx = str(want)
        self.log(f"[launcher] llama-server {gguf.name} on :{self._llama_port} (ctx {ctx})")
        self.layout.runs.mkdir(parents=True, exist_ok=True)
        log_file = open(self.layout.runs / "_llama-server.log", "ab")   # kept: a crash needs its log
        self._llama = subprocess.Popen(
            ["bash", str(self.layout.root / "scripts" / "serve_llamacpp.sh"), str(gguf), str(self._llama_port), ctx],
            stdout=log_file, stderr=log_file, start_new_session=True)
        self._llama_for, self._llama_served = config_id, False
        try:
            wait_http(f"http://127.0.0.1:{self._llama_port}/health", float(self.cfg.get("health_timeout_s", 900)),
                      lambda: self._llama is not None and self._llama.poll() is None)
        except InfrastructureError as e:
            raise InfrastructureError(f"llama-server {procinfo.describe_exit(self._llama, wait=2.0)}: {e}; "
                                      f"see {self.layout.runs / '_llama-server.log'}") from e

    def start(self, config_id: str, sampling: dict[str, Any], trace_path: Path, run_dir: Path) -> ProcessServer:
        runtime = split_config_id(config_id)[1]
        if runtime == "gguf":
            self.prepare(config_id)      # a fresh server, unless prepare() has just started one that served no run yet
            self._llama_served = True
        port = free_port()
        args = proxy_args(config_id, sampling, trace_path, port, self.tokenizer_dir(config_id),
                          llama_url=f"http://127.0.0.1:{self._llama_port}" if runtime == "gguf" else None,
                          mlx_model=self.model_path(config_id) if runtime == "mlx" else None,
                          ctx=self.ctx_of(config_id) if runtime == "mlx" else None,
                          windows=growing_windows(self.cfg))
        log = open(run_dir / "proxy.log", "ab")
        proxy = subprocess.Popen([sys.executable, "-m", "samebits.proxy", *args], stdout=log, stderr=log,
                                 cwd=self.layout.root, start_new_session=True)
        server = ProcessServer(proxy, port, self._llama if runtime == "gguf" else None)
        try:
            wait_http(f"{server.origin}/health", float(self.cfg.get("health_timeout_s", 900)), server.alive)
        except BaseException:
            server.stop()
            raise
        return server

    def _stop_llama(self) -> None:
        _terminate(self._llama)
        self._llama, self._llama_for = None, None

    def shutdown(self) -> None:
        self._stop_llama()


class InProcessServer:
    """A proxy app served by uvicorn on a thread (tests, smoke runs with the mock backend)."""

    def __init__(self, app: Any, port: int):
        import uvicorn

        self.origin = f"http://127.0.0.1:{port}"
        self.endpoint = self.origin + "/v1"
        self._server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        self._thread = threading.Thread(target=self._server.run, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 30
        while not self._server.started and self._thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.02)
        if not self._server.started:
            raise InfrastructureError("in-process server did not start")

    def alive(self) -> bool:
        return self._thread.is_alive() and self._server.started and not self._server.should_exit

    def memory(self) -> dict[str, Any] | None:
        return None          # a thread of this process: there is no model process to measure

    def exit_report(self) -> str:
        return "" if self.alive() else "in-process server stopped"

    def crash(self) -> None:
        """Simulate a server crash (for tests)."""
        self._server.should_exit = True
        self._thread.join(10)

    def close_trace(self) -> dict[str, Any]:
        r = httpx.post(f"{self.origin}/samebits/trace/close", timeout=60.0)
        r.raise_for_status()
        return r.json()

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(30)


class InProcessLauncher:
    """``app_factory(config_id, sampling, trace_path) -> FastAPI``. ``servers`` keeps every server started."""

    def __init__(self, app_factory: Callable[[str, dict[str, Any], Path], Any]):
        self.app_factory = app_factory
        self.servers: list[InProcessServer] = []
        self.ctx_for: dict[str, int | None] = {}     # what the runner asked for (tests check it)

    def prepare(self, config_id: str, ctx: int | None = None) -> None:
        self.ctx_for[config_id] = ctx

    def start(self, config_id: str, sampling: dict[str, Any], trace_path: Path, run_dir: Path) -> InProcessServer:
        server = InProcessServer(self.app_factory(config_id, sampling, trace_path), free_port())
        self.servers.append(server)
        return server

    def shutdown(self) -> None:
        pass


class MockLauncher(InProcessLauncher):
    """The real proxy (HF chat template, tokenizer, tool-call parser, hash-chained trace) in front of a scripted
    backend that never runs a model: ``samebits run spec.yaml --mock`` shakes down the whole pipeline (adapters,
    trace, canaries, run.json, ledger, scoring, verify) on any machine, with no GPU and no model files. Needs only
    the Qwen3.5 tokenizer (shared by 2B/4B/9B). ``responder(prompt) -> reply text`` defaults to
    :func:`samebits.backends.mock.scripted_responder`."""

    def __init__(self, layout: Layout, responder: Callable[[str], str] | None = None, tokenizer_dir: Path | None = None):
        from .backends.mock import scripted_responder
        from .chat import ChatRenderer

        self.layout = layout
        self.responder = responder or scripted_responder
        self.tokenizer_dir = tokenizer_dir or mf.models_dir() / "hf" / "Qwen3.5-4B"
        self._renderers: dict[bool, ChatRenderer] = {}
        super().__init__(self._app)

    def _app(self, config_id: str, sampling: dict[str, Any], trace_path: Path) -> Any:
        from .backends.mock import MockBackend
        from .chat import ChatRenderer
        from .proxy import ProxyConfig, create_app

        think = bool(sampling["enable_thinking"])
        if think not in self._renderers:
            self._renderers[think] = ChatRenderer.from_pretrained(str(self.tokenizer_dir), enable_thinking=think)
        renderer = self._renderers[think]
        cfg = ProxyConfig(config_id=config_id, sampling=sampling["sampling"], temperature=sampling["temperature"],
                          top_p=sampling["top_p"], top_k=sampling["top_k"], min_p=sampling["min_p"],
                          max_tokens=sampling["max_tokens"], run_seed=sampling["run_seed"], trace_path=str(trace_path))
        return create_app(MockBackend(renderer.tokenizer, self.responder), renderer, cfg)


# ------------------------------------------------------------------ the batch
@dataclass
class BatchResult:
    ran: list[str] = field(default_factory=list)       # run ids closed in this batch
    skipped: list[Cell] = field(default_factory=list)  # cells that already had a closed run
    unbuilt: list[Cell] = field(default_factory=list)  # cells whose model files are not built yet (not run)
    retries: int = 0


@dataclass
class _Ctx:
    spec: RunSpec
    layout: Layout
    launcher: Launcher
    adapters: Mapping[str, Any]
    canaries: canary_mod.CanarySet
    store: canary_mod.ExpectedStore
    log: Callable[[str], None]
    ctx_for: Mapping[str, int] = field(default_factory=dict)   # config_id -> llama-server -c
    mock: bool = False                                         # ``samebits run --mock``


SIM_BENCH = "tau2"          # the one benchmark with a user simulator
REAL_SIMULATOR = "gemini"


def _require_real_simulator(simulator: Any, run_id: str) -> None:
    """A tau2 run whose user was not the real, pinned simulator is not evidence: stop the batch, close nothing."""
    provider = simulator.get("provider") if isinstance(simulator, dict) else None
    if provider != REAL_SIMULATOR:
        raise BatchAborted(f"{run_id}: the {SIM_BENCH} user simulator was {provider!r}, not {REAL_SIMULATOR!r} "
                           "(only `samebits run --mock` may use another one)")


def is_infra_failure(exc: BaseException, server: Server | None) -> bool:
    return is_infrastructure_exception(exc) or (server is not None and not server.alive())


def _archive(run_dir: Path) -> int | None:
    """Move whatever an earlier attempt left in ``run_dir`` to ``attempts/<n>/`` (never deleted)."""
    leftovers = [p for p in run_dir.iterdir() if p.name != "attempts"] if run_dir.exists() else []
    if not leftovers:
        return None
    attempts = run_dir / "attempts"
    attempts.mkdir(exist_ok=True)
    n = len([p for p in attempts.iterdir() if p.is_dir()]) + 1
    dest = attempts / str(n)
    dest.mkdir()
    for p in leftovers:
        shutil.move(str(p), dest / p.name)
    return n


def _check_power(machine: dict[str, Any], spec: RunSpec) -> None:
    if spec.require_ac_power and (machine.get("on_ac_power") is False or machine.get("low_power_mode") is True):
        raise BatchAborted("not on mains power or in low power mode (set require_ac_power: false to override). "
                           "Long runs need AC power, CLAUDE.md rule 8.")


def _execute(ctx: _Ctx, cell: Cell, run_id: str, items: list[Any], item_meta: dict[str, Any],
             retries: list[dict[str, Any]]) -> dict[str, Any]:
    """One attempt at one run. Returns the closed run.json. Raises :class:`InfrastructureError` for an
    infrastructure failure (the caller retries), CanaryMismatch (the batch stops), anything else is a bug."""
    layout, spec = ctx.layout, ctx.spec
    run_dir = layout.run_dir(run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    trace_path = run_dir / "trace.jsonl"
    sampling = cell.sampling or spec.sampling_for(cell.seed)
    artifact, artifact_sha = mf.load_artifact_manifest(layout, cell.config_id)
    machine = mf.machine_facts()
    _check_power(machine, spec)
    manifest = mf.new_run_manifest(
        run_id=run_id, config_id=cell.config_id, bench=cell.bench, seed=cell.seed, artifact_sha256=artifact_sha,
        item_list=item_meta, sampling=sampling, code=mf.code_identity(layout.root),
        env=mf.env_facts(layout, artifact), machine=machine, retries=retries)
    manifest["server"] = {"ctx": ctx.ctx_for.get(cell.config_id)}      # the window the server was asked for (ctx-report)
    run_json = run_dir / "run.json"
    mf.write_json(run_json, manifest)

    server: Server | None = None
    try:
        server = ctx.launcher.start(cell.config_id, sampling, trace_path, run_dir)
        start = canary_mod.run_canaries(server.origin, ctx.canaries, run_id, trace_path, "start")
        manifest["canary_start"] = canary_mod.check_start(ctx.store, cell.config_id, start)
        drawn = None
        if ctx.canaries.sampled is not None:
            drawn = canary_mod.run_sampled_canary(server.origin, ctx.canaries, run_id, trace_path, "start")
            manifest["canary_start"]["sampled"] = {**canary_mod.check_start(ctx.store, cell.config_id, drawn),
                                                   "sampler": drawn.sampler}
        mf.write_json(run_json, manifest)

        adapter = ctx.adapters[cell.bench]
        outcome = adapter.run(server.endpoint, items, cell.seed, run_id, run_dir)
        if cell.bench == SIM_BENCH and not ctx.mock:
            _require_real_simulator((outcome or {}).get("simulator"), run_id)

        end = canary_mod.run_canaries(server.origin, ctx.canaries, run_id, trace_path, "end")
        manifest["canary_end"] = canary_mod.check_end(ctx.store, cell.config_id, start, end, run_id, mf.utc_now())
        if drawn is not None:
            drawn_end = canary_mod.run_sampled_canary(server.origin, ctx.canaries, run_id, trace_path, "end")
            manifest["canary_end"]["sampled"] = {**canary_mod.check_end(ctx.store, cell.config_id, drawn, drawn_end, run_id, mf.utc_now()),
                                                 "sampler": drawn_end.sampler}
        manifest["canary_expected_sha256"] = sha256_file(ctx.store.path)
        manifest["memory"] = server.memory()          # while the processes are alive

        closed = server.close_trace()
        report = ChainReport(str(find_trace(run_dir) or trace_path))
        twice = repeated_turns(iter_checked(report.path, report))
        if not report.ok or report.close_last_hash != closed["last_hash"]:
            raise RuntimeError(f"trace of {run_id} did not verify after closing: {report.errors[:3]}")
        if twice:       # only a client retry after the proxy had already answered does this: redo the run
            raise InfrastructureError(f"{len(twice)} turn(s) are in the trace twice (a request retried after the proxy had "
                                      f"answered it), e.g. {twice[0]}")
        results = run_dir / "results.jsonl"
        if not results.exists():
            raise RuntimeError(f"adapter for {cell.bench} wrote no results.jsonl in {run_dir}")
        manifest["simulator"] = (outcome or {}).get("simulator")
        manifest.update(status="closed", ended_utc=mf.utc_now(), trace_last_hash=report.last_hash)
        problems = mf.validate_run_manifest(manifest)
        if problems:
            raise RuntimeError(f"run.json would be invalid: {problems}")
        run_json_sha = mf.write_json(run_json, manifest)
        append_ledger(layout.ledger, LedgerEntry(run_id, report.last_hash, manifest["ended_utc"][:10], report.n_events,
                                                 run_json_sha, sha256_file(results)))
        return manifest
    except canary_mod.CanaryMismatch as e:
        manifest.update(status="aborted", error=str(e), ended_utc=mf.utc_now())
        mf.write_json(run_json, manifest)
        raise
    except (BatchAborted, BatchStop) as e:      # fatal: the whole batch stops now. Never retried, never closed or ledgered.
        manifest.update(status="aborted", error=str(e), ended_utc=mf.utc_now())
        mf.write_json(run_json, manifest)
        if isinstance(e, BatchStop):
            raise BatchAborted(str(e)) from e
        raise
    except Exception as e:
        if is_infra_failure(e, server):   # decided here, while the server is still up to ask
            reason = str(e) if isinstance(e, InfrastructureError) else f"{type(e).__name__}: {e}"
            state = server.exit_report() if server is not None else ""
            if state:
                reason = f"[{state}] {reason}"
            manifest.update(status="failed", error=without_private_paths(reason, ctx.layout.root))   # redone later
            mf.write_json(run_json, manifest)
            raise InfrastructureError(reason) from e
        manifest.update(status="failed", error=without_private_paths(f"{type(e).__name__}: {e}", ctx.layout.root),
                        ended_utc=mf.utc_now())
        mf.write_json(run_json, manifest)
        raise
    finally:
        if server is not None:
            server.stop()


def run_cell(ctx: _Ctx, cell: Cell, run_id: str, items: list[Any], item_meta: dict[str, Any],
             retries: list[dict[str, Any]]) -> dict[str, Any]:
    """Run one cell with infrastructure retries. Every retry is logged in run.json."""
    run_dir = ctx.layout.run_dir(run_id)
    retries = list(retries)
    for attempt in range(ctx.spec.max_retries + 1):
        n = _archive(run_dir)
        if n is not None:
            ctx.log(f"[runner] archived the earlier attempt of {run_id} to attempts/{n}")
        try:
            return _execute(ctx, cell, run_id, items, item_meta, retries)
        except canary_mod.CanaryMismatch as e:
            raise BatchAborted(f"canary mismatch in {run_id}: {e}") from e
        except InfrastructureError as e:
            retries.append({"reason": str(e)[:500], "at": mf.utc_now()})
            ctx.log(f"[runner] infrastructure failure in {run_id} (attempt {attempt + 1}): {e}")
            ctx.launcher.shutdown()
            ctx.launcher.prepare(cell.config_id, ctx.ctx_for.get(cell.config_id))
    raise BatchAborted(f"{run_id}: infrastructure failed {ctx.spec.max_retries + 1} times: {retries[-1]['reason']}")


def _read_status(run_dir: Path) -> str | None:
    try:
        return mf.read_json(run_dir / "run.json").get("status")
    except (OSError, json.JSONDecodeError):
        return None


def _repair_ledger(layout: Layout, log: Callable[[str], None]) -> None:
    """A run that closed but crashed before its ledger line was written gets its line now."""
    ledgered = {e.run_id for e in parse_ledger(layout.ledger)}
    for d in layout.run_dirs():
        try:
            m = mf.read_json(d / "run.json")
        except (OSError, json.JSONDecodeError):
            continue    # `samebits verify` reports damaged run.json files
        trace = find_trace(d)
        if (m.get("status") == "closed" and m.get("run_id") and m["run_id"] not in ledgered and m.get("ended_utc")
                and trace is not None and trace.suffix == ".zst"):
            rep = check_trace(trace)
            if rep.ok and rep.last_hash == m.get("trace_last_hash") and (d / "results.jsonl").exists():
                append_ledger(layout.ledger, LedgerEntry(m["run_id"], rep.last_hash, m["ended_utc"][:10], rep.n_events,
                                                         sha256_file(d / "run.json"), sha256_file(d / "results.jsonl")))
                log(f"[runner] added the missing ledger line of {m['run_id']}")


def round_up(n: int, step: int = CTX_STEP) -> int:
    return -(-int(n) // step) * step


ItemsFor = Callable[[str, str], tuple[list[Any], dict[str, Any]]]   # (item list path, config_id) -> (items, run.json entry)


def growing_windows(server_cfg: dict[str, Any]) -> dict[str, int]:
    """The registered window of each benchmark whose prompts grow while it runs: ``server.ctx`` when it is a
    ``{bench: tokens}`` map (study and pilot: BFCL and tau2, 65,536). The proxy holds every config to it."""
    ctx = server_cfg.get("ctx")
    return {str(b): int(n) for b, n in ctx.items()} if isinstance(ctx, dict) else {}


def ctx_needed(spec: RunSpec, config_id: str, items_for: ItemsFor) -> int:
    """The llama-server ``-c`` for ``config_id``: the maximum over every cell of the config of what that cell needs.

    A bench whose items all state ``prompt_tokens_max`` (StateCarry) needs its longest prompt + the sampler's
    ``max_tokens``, rounded up to a multiple of 4096 (64k bucket: 69,632; 32k: 36,864). A bench whose prompts grow
    while it runs (BFCL multi-turn, tau2) needs ``server.ctx`` (an int for every such bench, or ``{bench: int}``),
    default 32,768. The 9B has no 64k items in its filtered list, so it gets the 32k size."""
    configured = spec.server.get("ctx")
    need = 0
    for tier in spec.all_tiers():
        if config_id not in tier.configs:
            continue
        max_tokens = int(spec.sampling_for(0, tier)["max_tokens"])
        for bench in tier.benches_for(config_id):
            items, _ = items_for(spec.items_path(tier, bench), config_id)
            sizes = [it.get("prompt_tokens_max") for it in items if isinstance(it, dict)]
            if items and all(isinstance(x, (int, float)) for x in sizes):
                need = max(need, round_up(max(sizes) + max_tokens))
            else:
                floor = configured.get(bench) if isinstance(configured, dict) else configured
                need = max(need, int(floor or DEFAULT_CTX))
    return need


def unbuilt_reason(layout: Layout, config_id: str) -> str | None:
    """Why a config cannot run yet: no artifact manifest, or a manifest whose status is not "built"."""
    manifest, _ = mf.load_artifact_manifest(layout, config_id)
    if manifest is None:
        return "no artifact manifest"
    status = manifest.get("status", "built")
    return None if status == "built" else f"artifact status {status!r}"


def summarize_plan(plan: Sequence[tuple[Cell, Any]], spec: RunSpec, items_for: ItemsFor,
                   skipped: Sequence[Cell] = (), unbuilt: Mapping[str, str] | None = None,
                   unbuilt_cells: Sequence[Cell] = ()) -> list[str]:
    """Lines for the dry run: cells, configs and episodes per tier."""
    lines = []
    cells_by_tier: dict[str, list[Cell]] = {}
    for cell, _ in plan:
        cells_by_tier.setdefault(cell.tier, []).append(cell)
    for tier in spec.all_tiers():
        cells = cells_by_tier.get(tier.name, [])
        all_cells = [c for c, _ in plan if c.tier == tier.name] + [c for c in [*skipped, *unbuilt_cells] if c.tier == tier.name]
        episodes = sum(items_for(c.items, c.config_id)[1]["n"] for c in cells)
        by_bench = {b: sum(1 for c in cells if c.bench == b) for b in dict.fromkeys(c.bench for c in cells)}
        lines.append(f"  {tier.name:<4} {len(cells):>4} cells to run ({len(all_cells)} planned, "
                     f"{sum(1 for c in unbuilt_cells if c.tier == tier.name)} not built)  "
                     f"{len({c.config_id for c in cells}):>2} configs  {episodes:>7} episodes  "
                     f"by bench {by_bench}" + (f"  [{tier.note}]" if tier.note else ""))
    total = sum(len(v) for v in cells_by_tier.values())
    lines.append(f"  total {total} cells to run")
    for bench, est in spec.estimates.items():               # e.g. the paid tau2 simulator
        n = sum(items_for(c.items, c.config_id)[1]["n"] for c, _ in plan if c.bench == bench)
        usd = est.get("usd_per_episode")
        lines.append(f"  estimate: {n} {bench} episodes" + (f", at most ~${n * float(usd):.2f} ({usd} per episode, before cache hits)"
                                                            if usd is not None else ""))
    if unbuilt:
        lines.append(f"  NOT BUILT, skipped: {', '.join(f'{c} ({r})' for c, r in sorted(unbuilt.items()))}")
    return lines


def run_batch(spec: RunSpec, layout: Layout, launcher: Launcher, adapters: Mapping[str, Any] | None = None, *,
              log: Callable[[str], None] = print, max_runs: int | None = None, dry_run: bool = False,
              mock: bool = False) -> BatchResult:
    """Run (or, with ``dry_run``, only list) every cell that has no closed run yet. Without ``mock``, a batch with a
    tau2 cell refuses to start unless the real user simulator is selected."""
    result = BatchResult()
    benches = spec.all_benches
    items_cache: dict[tuple[str, str], tuple[list[Any], dict[str, Any]]] = {}

    def items_for(path: str, config_id: str) -> tuple[list[Any], dict[str, Any]]:
        """The items of this item list for this config's model (per-model filtering), and their run.json entry."""
        model = split_config_id(config_id)[0]
        if (path, model) not in items_cache:
            items, meta = load_items(layout.root / path, model)
            meta["path"] = Path(path).as_posix()
            items_cache[(path, model)] = (items, meta)
        return items_cache[(path, model)]

    adapter_objs = {b: resolve_adapter((adapters or {}).get(b, spec.adapters.get(b)), layout.root / spec.items.get(b, ""), layout.root)
                    for b in benches if (adapters or {}).get(b, spec.adapters.get(b)) is not None}
    missing = [b for b in benches if b not in adapter_objs]
    if missing and not dry_run:
        raise ValueError(f"no adapter for benches {missing}")

    plan = plan_runs(spec, layout)
    unbuilt = {c: r for c in dict.fromkeys(cell.config_id for cell in plan) if (r := unbuilt_reason(layout, c))}
    ctx_for = {c: ctx_needed(spec, c, items_for) for c in dict.fromkeys(cell.config_id for cell in plan)}

    canaries = canary_mod.load_canaries(layout.root / spec.canaries)
    ctx = _Ctx(spec, layout, launcher, adapter_objs, canaries, canary_mod.ExpectedStore(layout.canary_expected), log, ctx_for,
               mock=mock)
    _repair_ledger(layout, log)
    closed, unclosed = index_runs(layout)

    todo: list[tuple[Cell, str | None]] = []
    for cell in plan:
        if cell.config_id in unbuilt:
            result.unbuilt.append(cell)
            continue
        meta = items_for(cell.items, cell.config_id)[1]
        key = cell_key(cell.config_id, cell.bench, cell.seed, cell.sampling or spec.sampling_for(cell.seed), meta["sha256"])
        if key in closed:
            result.skipped.append(cell)
        else:
            todo.append((cell, unclosed.get(key, (None, ""))[0]))
    if max_runs is not None:
        todo = todo[:max_runs]
    log(f"[runner] {len(todo)} runs to do, {len(result.skipped)} already closed, {len(result.unbuilt)} waiting for a model build")
    if dry_run:
        for cell, leftover in todo:
            n = items_for(cell.items, cell.config_id)[1]["n"]
            log(f"  P{cell.priority} {cell.tier or '-'} {cell.config_id} {cell.bench} seed {cell.seed}  n={n} ctx={ctx_for[cell.config_id]}"
                + (f"  (resumes unclosed {leftover})" if leftover else ""))
        for line in summarize_plan(todo, spec, items_for, result.skipped, unbuilt, result.unbuilt):
            log(line)
        return result

    if not mock:
        if any(c.bench == SIM_BENCH for c, _ in todo) and os.environ.get(gemini_mod.ENV_SIM) != REAL_SIMULATOR:
            raise BatchAborted(f"the batch has {SIM_BENCH} cells but {gemini_mod.ENV_SIM} is not {REAL_SIMULATOR!r}; set it "
                               f"(and {gemini_mod.ENV_PHASE}), or use --mock for a dry shake-down. Nothing was run.")
        for cell in result.skipped:
            if cell.bench != SIM_BENCH:
                continue
            meta = items_for(cell.items, cell.config_id)[1]
            rid = closed[cell_key(cell.config_id, cell.bench, cell.seed, cell.sampling or spec.sampling_for(cell.seed), meta["sha256"])]
            _require_real_simulator(mf.read_json(layout.run_dir(rid) / "run.json").get("simulator"), rid)

    caffeinate = None
    if spec.caffeinate and shutil.which("caffeinate"):
        caffeinate = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    current_config: str | None = None
    try:
        for cell, leftover in todo:
            items, meta = items_for(cell.items, cell.config_id)
            if cell.config_id != current_config:
                launcher.prepare(cell.config_id, ctx_for[cell.config_id])
                current_config = cell.config_id
            retries: list[dict[str, Any]] = []
            if leftover:
                run_id = leftover
                status = _read_status(layout.run_dir(run_id)) or "unknown"
                retries.append({"reason": f"resumed after an unclosed run (status {status})", "at": mf.utc_now()})
            else:
                run_id = mf.make_run_id(cell.config_id, cell.bench, cell.seed)
                while layout.run_dir(run_id).exists():   # never reuse (and so never archive) another run's folder
                    time.sleep(1.0)
                    run_id = mf.make_run_id(cell.config_id, cell.bench, cell.seed)
            log(f"[runner] P{cell.priority} {cell.tier or '-'} {run_id}")
            manifest = run_cell(ctx, cell, run_id, items, meta, retries)
            result.ran.append(run_id)
            result.retries += len(manifest["retries"])
            log(f"[runner] closed {run_id}: trace {manifest['trace_last_hash'][:12]}")
    finally:
        launcher.shutdown()
        if caffeinate is not None:
            caffeinate.terminate()
    return result
