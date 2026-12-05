"""Runtime-parity check: is llama.cpp-BF16 vs MLX-BF16 a fair baseline?

Two phases, because both BF16 models do not fit in memory at the same time:

  samebits-parity collect --backend llamacpp ... --out A.jsonl   (llama-server running)
  samebits-parity collect --backend mlx      ... --out B.jsonl
  samebits-parity compare A.jsonl B.jsonl --report report.md

Hard gates (must pass, else the study is measuring plumbing, not quantization):
  G1 tokenizer parity   backend tokenizer == HF tokenizer on stress texts and every rendered prompt
  G2 prompt accounting  backend evaluated exactly the token IDs we sent
  G3 same prompts       both files contain identical prompt hashes
  G4 determinism        each backend is bit-identical to itself on greedy reruns

Reported (expected to differ a little; quantization effects must be judged against these):
  greedy exact-match rate, first-divergence position, top-2 margin at divergence,
  decision agreement (same tool calls + args), logprob deltas on the shared prefix.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path
from typing import Any

from . import toolparse
from .backends.base import SamplingParams
from .chat import ChatRenderer
from .fixtures import TOKENIZER_STRESS, parity_fixtures


# ----------------------------------------------------------------------------- collect
def collect(backend: Any, renderer: ChatRenderer, out: str, *, max_tokens: int, n_logprobs: int, repeats: int,
            label: str) -> None:
    fixtures = parity_fixtures()
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    stress = []
    for i, text in enumerate(TOKENIZER_STRESS):
        hf = list(renderer.tokenizer.encode(text, add_special_tokens=False))
        be = backend.tokenize(text)
        stress.append({"idx": i, "match": hf == be, "hf_len": len(hf), "backend_len": len(be)})
    header = {"type": "header", "label": label, "backend": backend.info(), "stop_ids": sorted(renderer.stop_ids),
              "enable_thinking": renderer.enable_thinking, "max_tokens": max_tokens, "n_logprobs": n_logprobs,
              "repeats": repeats, "tokenizer_stress": stress, "created": time.time()}
    with open(out, "w", encoding="utf-8") as f:
        f.write(json.dumps(header) + "\n")
        for fx in fixtures:
            r = renderer.render(fx["messages"], fx["tools"])
            tok_match = backend.tokenize(r.text) == r.ids
            for rep in range(repeats):
                params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=0, n_logprobs=n_logprobs)
                g = backend.generate(r.ids, params, renderer.stop_ids)
                text = renderer.decode(g.token_ids)
                parsed = toolparse.parse(text, fx["tools"], thinking=renderer.enable_thinking)
                rec = {
                    "type": "gen", "fixture": fx["id"], "category": fx["category"], "repeat": rep,
                    "prompt_sha256": r.sha256, "n_prompt_ids": len(r.ids), "backend_prompt_tokens": g.prompt_tokens,
                    "tokenizer_match": tok_match, "gen_ids": g.token_ids, "finish": g.finish_reason,
                    "stop_token": g.stop_token, "text": text,
                    "calls": [{"name": c.name, "arguments": c.arguments} for c in parsed.valid_calls],
                    "content": parsed.content, "diag": parsed.to_diag(),
                    "logprobs": [{"id": x.id, "lp": x.logprob, "top": x.top} for x in (g.logprobs or [])],
                    "prompt_ms": g.prompt_ms, "decode_ms": g.decode_ms, "peak_memory_gb": g.peak_memory_gb,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"[{label}] {fx['id']:<20} rep{rep} tokens={len(g.token_ids):4d} finish={g.finish_reason:<6} "
                      f"calls={[c['name'] for c in rec['calls']]} tok_match={tok_match}", flush=True)


# ----------------------------------------------------------------------------- compare
def _load(path: str) -> tuple[dict, dict[tuple[str, int], dict]]:
    header, gens = {}, {}
    for line in open(path, encoding="utf-8"):
        d = json.loads(line)
        if d["type"] == "header":
            header = d
        else:
            gens[(d["fixture"], d["repeat"])] = d
    return header, gens


def _first_div(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _margin(entry: dict) -> float | None:
    top = entry.get("top") or []
    return (top[0][1] - top[1][1]) if len(top) >= 2 else None


def _decision(rec: dict) -> Any:
    return ("calls", json.dumps(rec["calls"], sort_keys=True)) if rec["calls"] else ("text", None)


def compare(path_a: str, path_b: str) -> dict[str, Any]:
    ha, A = _load(path_a)
    hb, B = _load(path_b)
    fixtures = sorted({k[0] for k in A} & {k[0] for k in B})
    gates: dict[str, dict[str, Any]] = {}

    def gate(name: str, ok: bool, detail: Any) -> None:
        gates[name] = {"pass": bool(ok), "detail": detail}

    stress_fail = [(h["label"], s["idx"]) for h in (ha, hb) for s in h.get("tokenizer_stress", []) if not s["match"]]
    prompt_fail = [(lbl, k[0]) for lbl, G in ((ha["label"], A), (hb["label"], B)) for k, r in G.items() if not r["tokenizer_match"]]
    gate("G1_tokenizer_parity", not stress_fail and not prompt_fail, {"stress_failures": stress_fail, "prompt_failures": prompt_fail})
    acct = [(lbl, k[0], r["backend_prompt_tokens"], r["n_prompt_ids"]) for lbl, G in ((ha["label"], A), (hb["label"], B))
            for k, r in G.items() if r["backend_prompt_tokens"] != r["n_prompt_ids"]]
    gate("G2_prompt_accounting", not acct, acct)
    sha_diff = [fx for fx in fixtures if A[(fx, 0)]["prompt_sha256"] != B[(fx, 0)]["prompt_sha256"]]
    gate("G3_same_prompts", not sha_diff and len(fixtures) == len({k[0] for k in A}), sha_diff)
    nondet = [(lbl, fx) for lbl, G in ((ha["label"], A), (hb["label"], B)) for fx in fixtures
              if (fx, 1) in G and G[(fx, 0)]["gen_ids"] != G[(fx, 1)]["gen_ids"]]
    gate("G4_self_determinism", not nondet, nondet)

    rows, lp_deltas, jacc, div_margins = [], [], [], []
    for fx in fixtures:
        a, b = A[(fx, 0)], B[(fx, 0)]
        div = _first_div(a["gen_ids"], b["gen_ids"])
        shared = len(a["gen_ids"]) if div is None else div
        for i in range(min(shared, len(a["logprobs"]), len(b["logprobs"]))):
            ea, eb = a["logprobs"][i], b["logprobs"][i]
            lp_deltas.append(abs(ea["lp"] - eb["lp"]))
            sa, sb = {t[0] for t in ea["top"]}, {t[0] for t in eb["top"]}
            if sa or sb:
                jacc.append(len(sa & sb) / len(sa | sb))
        m_a = m_b = None
        if div is not None and div < len(a["logprobs"]) and div < len(b["logprobs"]):
            m_a, m_b = _margin(a["logprobs"][div]), _margin(b["logprobs"][div])
            if m_a is not None:
                div_margins.append(m_a)
        rows.append({
            "fixture": fx, "category": a["category"], "len_a": len(a["gen_ids"]), "len_b": len(b["gen_ids"]),
            "exact": div is None, "first_div": div, "margin_at_div_a": m_a, "margin_at_div_b": m_b,
            "same_tools": [c["name"] for c in a["calls"]] == [c["name"] for c in b["calls"]],
            "same_decision": _decision(a) == _decision(b),
            "calls_a": [c["name"] for c in a["calls"]], "calls_b": [c["name"] for c in b["calls"]],
            "strict_ok_a": a["diag"]["strict_ok"], "strict_ok_b": b["diag"]["strict_ok"],
            "decode_tps_a": len(a["gen_ids"]) / (a["decode_ms"] / 1000) if a["decode_ms"] else None,
            "decode_tps_b": len(b["gen_ids"]) / (b["decode_ms"] / 1000) if b["decode_ms"] else None,
        })

    def q(xs: list[float], p: float) -> float | None:
        if not xs:
            return None
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]

    summary = {
        "a": ha["label"], "b": hb["label"], "n_fixtures": len(fixtures),
        "exact_match_rate": sum(r["exact"] for r in rows) / max(1, len(rows)),
        "tool_choice_agreement_rate": sum(r["same_tools"] for r in rows) / max(1, len(rows)),
        "decision_agreement_rate": sum(r["same_decision"] for r in rows) / max(1, len(rows)),
        "median_first_div": st.median([r["first_div"] for r in rows if r["first_div"] is not None] or [0]),
        "shared_prefix_tokens": len(lp_deltas),
        "abs_dlogprob_mean": st.fmean(lp_deltas) if lp_deltas else None,
        "abs_dlogprob_p95": q(lp_deltas, 0.95),
        "abs_dlogprob_max": max(lp_deltas) if lp_deltas else None,
        "top_k_jaccard_mean": st.fmean(jacc) if jacc else None,
        "margin_at_divergence_median": st.median(div_margins) if div_margins else None,
        "margin_at_divergence_max": max(div_margins) if div_margins else None,
        "all_gates_pass": all(g["pass"] for g in gates.values()),
    }
    return {"gates": gates, "summary": summary, "rows": rows, "headers": {"a": ha, "b": hb}}


def pair_label(a: str, b: str) -> str:
    """``qwen35-9b/gguf/Q8_0`` vs ``qwen35-9b/mlx/8bit`` -> ``Q8_0 vs 8bit``: the reference pair that was compared (BF16 vs bf16 for
    the 2B and 4B, Q8_0 vs 8bit for the 9B, whose BF16 does not fit in memory)."""
    return f"{a.rsplit('/', 1)[-1]} vs {b.rsplit('/', 1)[-1]}"


def render_report(res: dict[str, Any]) -> str:
    s, g = res["summary"], res["gates"]
    fmt = lambda x, n=4: "n/a" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))  # noqa: E731
    out = [f"# Runtime parity: `{s['a']}` vs `{s['b']}`", "",
           "## Hard gates", "", "| Gate | Result | Detail |", "|---|---|---|"]
    for name, v in g.items():
        out.append(f"| {name} | {'PASS' if v['pass'] else '**FAIL**'} | {json.dumps(v['detail'])[:160] if not v['pass'] else ''} |")
    out += ["", f"## Agreement (greedy, {pair_label(s['a'], s['b'])})", "", "| Metric | Value |", "|---|---|"]
    for k in ["n_fixtures", "exact_match_rate", "tool_choice_agreement_rate", "decision_agreement_rate",
              "median_first_div", "shared_prefix_tokens",
              "abs_dlogprob_mean", "abs_dlogprob_p95", "abs_dlogprob_max", "top_k_jaccard_mean",
              "margin_at_divergence_median", "margin_at_divergence_max"]:
        out.append(f"| {k} | {fmt(s[k])} |")
    out += ["", "## Per fixture", "",
            "| Fixture | Category | Exact | First div | Margin@div (A/B) | Same decision | Calls A | Calls B | tok/s A | tok/s B |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        out.append(f"| {r['fixture']} | {r['category']} | {'yes' if r['exact'] else 'no'} | {fmt(r['first_div'])} | "
                   f"{fmt(r['margin_at_div_a'], 3)} / {fmt(r['margin_at_div_b'], 3)} | {'yes' if r['same_decision'] else '**no**'} | "
                   f"{','.join(r['calls_a']) or '-'} | {','.join(r['calls_b']) or '-'} | {fmt(r['decode_tps_a'], 1)} | {fmt(r['decode_tps_b'], 1)} |")
    out += ["", "Margin@div = top-1 minus top-2 logprob (nats) at the first diverging token. Small margins mean the",
            "runtimes split on a near-tie (expected numerical noise); large margins would point to a real bug.",
            "Same decision = same tool calls with identical arguments (or both answered in text)."]
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--backend", choices=["llamacpp", "mlx"], required=True)
    c.add_argument("--tokenizer", required=True)
    c.add_argument("--label", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--llama-url", default="http://127.0.0.1:8081")
    c.add_argument("--mlx-model")
    c.add_argument("--max-tokens", type=int, default=256)
    c.add_argument("--logprobs", type=int, default=5)
    c.add_argument("--repeats", type=int, default=2)
    c.add_argument("--enable-thinking", action="store_true")
    m = sub.add_parser("compare")
    m.add_argument("a")
    m.add_argument("b")
    m.add_argument("--report", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "collect":
        renderer = ChatRenderer.from_pretrained(args.tokenizer, enable_thinking=args.enable_thinking)
        if args.backend == "llamacpp":
            from .backends.llamacpp import LlamaCppBackend

            backend = LlamaCppBackend(args.llama_url, cache_prompt=False)
        else:
            from .backends.mlx_backend import MLXBackend

            backend = MLXBackend(args.mlx_model)
        collect(backend, renderer, args.out, max_tokens=args.max_tokens, n_logprobs=args.logprobs,
                repeats=args.repeats, label=args.label)
        return

    res = compare(args.a, args.b)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(render_report(res), encoding="utf-8")
    Path(args.report).with_suffix(".json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(render_report(res))
    sys.exit(0 if res["summary"]["all_gates_pass"] else 1)


if __name__ == "__main__":
    main()
