"""Cross-runtime check of the study sampler on real weights (PREREGISTRATION decision 18; docs/briefs/p2-pilot-fixes.md).

4B BF16 GGUF (llama-server) against 4B MLX bf16, on the 5 greedy canary prompts and 5 tool prompts of the parity set.
A diagnostic, not benchmark code: it asks both backends for the distribution the first token is drawn from.

At every position (the prompt, then the prompt plus the first j tokens of llama.cpp's greedy continuation):
  L  llama-server's own post-chain probabilities (``post_sampling_probs``, ``n_probs`` 20);
  O  our MLX chain (``study_logits``) applied to llama.cpp's OWN float32 logits (its top-100 logprobs);
  M  our MLX post-chain distribution on MLX's own logits, captured inside ``MLXBackend.generate``.

Check A (the sampler: same logits in, same distribution out): L and O keep the same tokens, |dp| <= TOL_SAME_LOGITS.
Check B (end to end, the brief's criterion): L and M keep the same tokens except at exact bf16 ties, and where the
sets are equal |dp| <= TOL_CROSS. MLX logits are bfloat16 (results/parity/NOTES.md): one bf16 step at |logit| 16-32 is
0.125, 0.18 after temperature 0.7, which moves a probability by at most a quarter of that.
Both tolerances were fixed before the first run. Position 0 (the first generated token) is what the brief asks for;
the later positions are extra and reported separately.

It also reads llama-server's memory with and without mmap: does the footprint include the weights?

    .venv/bin/python scripts/xruntime_sampler.py            # writes pilot-recheck/xruntime.{json,md}
Exit 1 if check A fails anywhere; check B is reported as it comes out.
"""
from __future__ import annotations

import gc
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from samebits import canary, procinfo
from samebits.backends import mlx_backend
from samebits.backends.base import SamplingParams
from samebits.backends.llamacpp import LlamaCppBackend
from samebits.fixtures import parity_fixtures
from samebits.ledger import Layout
from samebits.replay import hf_renderers
from samebits.runner import LocalLauncher, free_port, wait_http

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "pilot-recheck"
GGUF_CONFIG, MLX_CONFIG = "qwen35-4b/gguf/BF16", "qwen35-4b/mlx/bf16"
TOOL_PROMPTS = ("call_flights_typed", "call_event_nested", "call_sql", "mt_after_result", "mt_tool_error")
STUDY = dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0)
POSITIONS = 32
CTX = 16384
N_PRE = 100
TOL_SAME_LOGITS = 1e-4
TOL_CROSS = 0.05


def prompts(renderer: Any) -> list[dict[str, Any]]:
    out = []
    for p in canary.load_canaries(ROOT / "configs" / "canaries.yaml").prompts:
        out.append({"id": f"canary:{p.id}", "ids": renderer.render(p.messages, p.tools).ids})
    byid = {f["id"]: f for f in parity_fixtures()}
    for fid in TOOL_PROMPTS:
        out.append({"id": f"tool:{fid}", "ids": renderer.render(byid[fid]["messages"], byid[fid]["tools"]).ids})
    return out


def params(max_tokens: int = 1, greedy: bool = False) -> SamplingParams:
    kw = dict(STUDY, temperature=0.0) if greedy else STUDY
    return SamplingParams(max_tokens=max_tokens, seed=20261203, **kw)


# ------------------------------------------------------------------ llama-server
class Llama:
    def __init__(self, gguf: Path, log: Path, extra: tuple[str, ...] = ()):
        port = free_port()
        if extra:        # the study's script takes no extra flags: same flags, plus the diagnostic one
            cmd = ["bash", "-c", 'source scripts/env.sh; exec "$LLAMA_BIN/llama-server" -m "$0" --host 127.0.0.1 --port "$1" '
                   f'-c {CTX} -np 1 -ngl 999 -fa on -b 2048 -ub 512 --no-webui --log-verbosity 2 "${{@:2}}"', str(gguf), str(port), *extra]
        else:
            cmd = ["bash", "scripts/serve_llamacpp.sh", str(gguf), str(port), str(CTX)]
        self.log = open(log, "ab")
        self.p = subprocess.Popen(cmd, cwd=ROOT, stdout=self.log, stderr=self.log, start_new_session=True)
        self.url = f"http://127.0.0.1:{port}"
        wait_http(self.url + "/health", 900, lambda: self.p.poll() is None)
        self.backend = LlamaCppBackend(self.url)

    def probs(self, ids: list[int], post: bool, n: int) -> dict[int, float]:
        body = self.backend._payload(ids, params())
        body.update(n_probs=n, post_sampling_probs=post)
        r = httpx.post(self.url + "/completion", json=body, timeout=600)
        r.raise_for_status()
        d = r.json()
        assert int(d.get("tokens_evaluated", -1)) == len(ids), "llama-server did not read the prompt we sent"
        first = d["completion_probabilities"][0]
        if post:
            return {int(x["id"]): float(x["prob"]) for x in first["top_probs"]}
        return {int(x["id"]): float(x["logprob"]) for x in first["top_logprobs"]}

    def memory(self) -> dict[str, int]:
        info = procinfo.rusage(self.p.pid) or {}
        return {k: info.get(k) for k in ("ri_lifetime_max_phys_footprint", "ri_phys_footprint", "ri_resident_size", "ri_wired_size")}

    def stop(self) -> None:
        self.p.terminate()
        try:
            self.p.wait(60)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.log.close()


# ------------------------------------------------------------------ the chains
def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def distribution(mx: Any, ids: Any, logits: Any) -> dict[int, float]:
    """study_logits output -> {token id: renormalised probability of the kept tokens} (what the draw sees)."""
    i = np.array(ids.reshape(-1).tolist())
    v = np.array(logits.reshape(-1).tolist(), dtype=np.float64)
    keep = np.isfinite(v)
    return {int(t): float(p) for t, p in zip(i[keep], softmax(v[keep]))}


def ours_on(mx: Any, logprobs: dict[int, float]) -> dict[int, float]:
    toks = list(logprobs)
    ids, logits = mlx_backend.study_logits(mx, mx.array([logprobs[t] for t in toks], dtype=mx.float32), **STUDY)
    return {toks[i]: p for i, p in distribution(mx, ids, logits).items()}


def max_dp(a: dict[int, float], b: dict[int, float]) -> float:
    return max(abs(a.get(t, 0.0) - b.get(t, 0.0)) for t in set(a) | set(b))


# ------------------------------------------------------------------ main
def main() -> int:
    OUT.mkdir(exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    layout = Layout.at(ROOT)
    launcher = LocalLauncher(layout)
    renderer = hf_renderers(layout)(GGUF_CONFIG, False)
    mlx_renderer = hf_renderers(layout)(MLX_CONFIG, False)
    items = prompts(renderer)
    assert [p["ids"] for p in items] == [p["ids"] for p in prompts(mlx_renderer)]
    gguf, mlx_dir = launcher.model_path(GGUF_CONFIG), launcher.model_path(MLX_CONFIG)

    # ---- llama.cpp, as the study runs it (mmap)
    server = Llama(gguf, OUT / "logs" / "xruntime-llama.log")
    try:
        loaded = server.memory()
        for p in items:
            cont = server.backend.generate(p["ids"], params(POSITIONS, greedy=True), renderer.stop_ids).token_ids
            p["positions"] = [p["ids"] + cont[:j] for j in range(min(len(cont) + 1, POSITIONS))]
            p["L"] = [server.probs(x, True, STUDY["top_k"]) for x in p["positions"]]
            p["pre"] = [server.probs(x, False, N_PRE) for x in p["positions"]]
            print(f"[llama] {p['id']}: {len(p['positions'])} positions", flush=True)
        used = server.memory()
    finally:
        server.stop()
    memory: dict[str, Any] = {"gguf_file_bytes": gguf.stat().st_size,
                              "mlx_weight_bytes": sum(f.stat().st_size for f in mlx_dir.glob("*.safetensors")),
                              "llama_mmap_after_load": loaded, "llama_mmap_after_work": used}

    # ---- llama.cpp without mmap: only to learn what the footprint leaves out. A diagnostic: its failure is recorded
    try:
        server = Llama(gguf, OUT / "logs" / "xruntime-llama-nommap.log", ("--load-mode", "none"))      # 1715275's "no mmap"
        try:
            memory["llama_nommap_after_load"] = server.memory()
            same = [server.probs(p["positions"][j], True, STUDY["top_k"]) == p["L"][j] for p in items for j in (0, len(p["positions"]) - 1)]
            memory["llama_nommap_after_work"] = server.memory()
            memory["nommap_same_probabilities"] = f"{sum(same)}/{len(same)}"
        finally:
            server.stop()
    except Exception as e:
        memory["nommap_error"] = f"{type(e).__name__}: {e}"

    # ---- MLX, through the backend's own generate path
    import mlx.core as mx

    captured: list[Any] = []
    real = mlx_backend.study_sampler

    def capturing(mx_: Any, **kw: Any) -> Any:
        assert kw == STUDY, kw
        inner = real(mx_, **kw)

        def sample(logprobs: Any) -> Any:
            if not captured:            # the first call is the first generated token
                captured.append(mx_.array(logprobs))
                mx_.eval(captured[0])
            return inner(logprobs)

        return sample

    mlx_backend.study_sampler = capturing
    backend = mlx_backend.MLXBackend(str(mlx_dir), n_ctx=CTX)
    dtype = None
    for p in items:
        p["M"], p["mlx_lp"] = [], []
        for x in p["positions"]:
            captured.clear()
            backend.generate(x, params(), mlx_renderer.stop_ids)
            lp = captured[0].reshape(-1)
            dtype = str(lp.dtype)
            p["M"].append(distribution(mx, *mlx_backend.study_logits(mx, lp, **STUDY)))
            wide = lp.astype(mx.float32)
            want = sorted(set(p["pre"][len(p["mlx_lp"])]) | set(p["L"][len(p["mlx_lp"])]) | set(p["M"][-1]))
            p["mlx_lp"].append(dict(zip(want, wide[mx.array(want)].tolist())))
        print(f"[mlx] {p['id']}: done", flush=True)
    memory["mlx_process_after_work"] = {"ri_lifetime_max_phys_footprint": procinfo.peak_footprint(__import__("os").getpid())}
    del backend
    gc.collect()

    # ---- compare
    rows = []
    for p in items:
        for j, x in enumerate(p["positions"]):
            L, M, O, lp = p["L"][j], p["M"][j], ours_on(mx, p["pre"][j]), p["mlx_lp"][j]
            diff = set(L) ^ set(M)
            tied, unexplained = [], []
            for t in sorted(diff):
                other = M if t in M else L          # t is kept by one side; a tie = MLX cannot tell it from a token the other side kept
                against = (set(L) if t in M else set(M))
                (tied if any(u != t and lp[u] == lp[t] for u in against) else unexplained).append(t)
            top = sorted(p["pre"][j], key=p["pre"][j].get, reverse=True)[:STUDY["top_k"]]
            dlp = [abs(p["pre"][j][t] - lp[t]) for t in top]
            # how close llama's cumulative mass (over its top-20 at T) comes to top_p: small = a boundary a bf16 step can cross
            q = softmax(np.array([p["pre"][j][t] for t in top], dtype=np.float64) / STUDY["temperature"])
            margin = float(np.min(np.abs(np.cumsum(q) - STUDY["top_p"])))
            a_ok = set(L) == set(O) and max_dp(L, O) <= TOL_SAME_LOGITS
            sets_ok = not unexplained
            dp = max_dp(L, M)
            rows.append({"prompt": p["id"], "position": j, "n_prompt": len(x), "kept_llama": len(L), "kept_mlx": len(M),
                         "A_same_set": set(L) == set(O), "A_max_dp": max_dp(L, O), "A_ok": a_ok,
                         "B_same_set": not diff, "B_tie_tokens": len(tied), "B_non_tie_tokens": len(unexplained), "B_max_dp": dp,
                         "B_ok": sets_ok and (bool(diff) or dp <= TOL_CROSS), "top_p_margin": margin,
                         "max_dlogprob_top20": max(dlp), "mean_dlogprob_top20": float(np.mean(dlp)),
                         "llama": sorted(([t, L[t]] for t in L), key=lambda r: -r[1]),
                         "mlx": sorted(([t, M[t]] for t in M), key=lambda r: -r[1])})

    def summary(rs: list[dict[str, Any]]) -> dict[str, Any]:
        eq = [r for r in rs if r["B_same_set"]]
        return {"positions": len(rs), "with_more_than_one_kept": sum(r["kept_llama"] > 1 for r in rs),
                "A_pass": sum(r["A_ok"] for r in rs), "A_max_dp": max(r["A_max_dp"] for r in rs),
                "B_same_set": len(eq), "B_differs_only_at_ties": sum(not r["B_same_set"] and not r["B_non_tie_tokens"] for r in rs),
                "B_differs_not_at_a_tie": sum(r["B_non_tie_tokens"] > 0 for r in rs),
                "B_max_dp_where_sets_equal": max((r["B_max_dp"] for r in eq), default=None),
                "B_median_dp_where_sets_equal": float(np.median([r["B_max_dp"] for r in eq])) if eq else None,
                "B_over_tolerance_where_sets_equal": sum(r["B_max_dp"] > TOL_CROSS for r in eq),
                "B_pass": sum(r["B_ok"] for r in rs), "max_dlogprob_top20": max(r["max_dlogprob_top20"] for r in rs),
                "mean_dlogprob_top20": float(np.mean([r["mean_dlogprob_top20"] for r in rs]))}

    first = [r for r in rows if r["position"] == 0]
    result = {"configs": [GGUF_CONFIG, MLX_CONFIG], "sampler": STUDY, "mlx_logprob_dtype": dtype,
              "tolerances": {"same_logits": TOL_SAME_LOGITS, "cross_runtime": TOL_CROSS},
              "first_token": summary(first), "all_positions": summary(rows), "memory": memory, "rows": rows}
    (OUT / "xruntime.json").write_text(json.dumps(result, indent=1) + "\n")

    def f(v: float) -> str:
        return f"{v:.2g}"

    lines = [f"# Cross-runtime sampler check: `{GGUF_CONFIG}` vs `{MLX_CONFIG}`", "",
             f"Sampler {STUDY}; MLX logprobs are {dtype}; tolerances: A {TOL_SAME_LOGITS}, B {TOL_CROSS}.", "",
             "## First generated token (the brief's table)", "",
             "| prompt | kept llama / MLX | A: our chain on llama's logits (same set, max dp) | B: same set | B: tie / non-tie tokens | B: max dp | max dlogprob, top 20 | B |",
             "|---|---|---|---|---|---|---|---|"]
    for r in first:
        lines.append(f"| {r['prompt']} | {r['kept_llama']} / {r['kept_mlx']} | {'yes' if r['A_same_set'] else 'NO'}, {f(r['A_max_dp'])} | "
                     f"{'yes' if r['B_same_set'] else 'no'} | {r['B_tie_tokens']} / {r['B_non_tie_tokens']} | {f(r['B_max_dp'])} | "
                     f"{f(r['max_dlogprob_top20'])} | {'pass' if r['B_ok'] else 'FAIL'} |")
    for name in ("first_token", "all_positions"):
        lines += ["", f"## Summary: {name}", ""] + [f"- {k}: {v}" for k, v in result[name].items()]
    bad = [r for r in rows if not r["B_ok"]]
    lines += ["", f"## Positions that fail check B ({len(bad)})", ""]
    if bad:
        lines += ["| prompt | position | kept llama / MLX | non-tie tokens | max dp | nearest cumulative mass to top_p (llama) | max dlogprob |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r['prompt']} | {r['position']} | {r['kept_llama']} / {r['kept_mlx']} | {r['B_non_tie_tokens']} | {f(r['B_max_dp'])} | "
                  f"{f(r['top_p_margin'])} | {f(r['max_dlogprob_top20'])} |" for r in bad]
    lines += ["", "## Memory (bytes)", "", "```", json.dumps(memory, indent=1), "```", ""]
    (OUT / "xruntime.md").write_text("\n".join(lines))
    print("\n".join(lines))
    return 0 if all(r["A_ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
