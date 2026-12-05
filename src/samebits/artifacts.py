"""Model files of the study: measured bits-per-weight, manifests, calibration data, canaries.

Everything here is *measured from the files themselves*:

* GGUF: the tensor table in the file header (type, shape) -> bytes and parameter count per tensor.
* MLX : the safetensors headers (dtype, shape) plus the quantization block of config.json, which is
  cross-checked against the tensor shapes (a mismatch raises instead of guessing).

Nothing is read from file names. ``bpw_all`` is the x-axis of every plot (docs/CONTRACTS.md section 4).

Definitions
-----------
``n_params_total``  logical parameter count of every tensor in the file (quantized MLX weights are
                    un-packed: uint32 words * 32 / bits).
``bpw_all``         8 * (bytes of every tensor, scales and biases included) / n_params_total.
                    Header, metadata and tokenizer bytes are not counted.
``bpw_linear``      the same ratio over the projection matrices only: 2-D ``.weight`` tensors that are not
                    the token embedding, a norm or a conv. The LM head counts when it is a separate tensor.
                    Multi-token-prediction ("nextn"/MTP) tensors are excluded, see below.

The llama.cpp converter keeps the Qwen3.5 MTP layer (``blk.N.nextn.*``) in the GGUF; the MLX conversion
drops it. It is never used at inference here. ``bpw_all`` follows the contract literally (everything in the
file); ``details.bpw_all_excl_mtp`` is the like-for-like number.

CLI: ``python -m samebits.artifacts {inspect,calibration,buildinfo,canary,manifest,summary,dwq,configs}``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = Path(os.environ.get("MODELS_DIR", Path.home() / "llm-models/samebits"))
ARTIFACTS_DIR = ROOT / "artifacts"
BUILDINFO_DIR = MODELS_DIR / "buildinfo"
CALIB_DIR = MODELS_DIR / "calib"
LLAMA_DIR = ROOT / "third_party/llama.cpp"

SCHEMA = "artifact/1"

# --------------------------------------------------------------------------------------- GGUF reader
# ggml type id -> (name, elements per block, bytes per block). Source: gguf-py GGML_QUANT_SIZES of the pinned
# llama.cpp commit; test_artifacts.py cross-checks this table against it when third_party/ is present.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17), 40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18), 42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}
_FLOAT_TYPES = {"F32", "F16", "BF16", "F64"}
_GGUF_SCALARS = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4), 5: ("<i", 4),
                 6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}
_GGUF_STRING, _GGUF_ARRAY = 8, 9
_KEEP_KV = re.compile(r"^(general\.(architecture|name|file_type|quantization_version|size_label)|.*\.(block_count|embedding_length|nextn_predict_layers))$")


@dataclass
class Tensor:
    name: str
    shape: tuple[int, ...]       # logical shape (quantized MLX weights: in-features un-packed)
    dtype: str                   # stored dtype: ggml type name, or "<safetensors dtype>/q<bits>" for packed MLX
    n_params: int                # logical element count
    n_bytes: int                 # bytes stored (MLX: weight + scales + biases of the module)
    group: str = "other"         # embedding | lm_head | linear | mtp | vision | other
    quantized: bool = False


def _prod(xs: Iterable[int]) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n


def read_gguf(path: str | Path) -> tuple[dict[str, Any], list[Tensor]]:
    """Parse a GGUF header: (selected metadata, tensors). Reads only the header, never the weights."""
    with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        if buf[:4] != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
        if version < 2:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        off = 24

        def read_str(o: int) -> tuple[str, int]:
            (n,) = struct.unpack_from("<Q", buf, o)
            return bytes(buf[o + 8:o + 8 + n]).decode("utf-8", "replace"), o + 8 + n

        def skip_value(o: int, vt: int) -> int:
            if vt in _GGUF_SCALARS:
                return o + _GGUF_SCALARS[vt][1]
            if vt == _GGUF_STRING:
                (n,) = struct.unpack_from("<Q", buf, o)
                return o + 8 + n
            if vt == _GGUF_ARRAY:
                et, n = struct.unpack_from("<IQ", buf, o)
                o += 12
                if et in _GGUF_SCALARS:
                    return o + n * _GGUF_SCALARS[et][1]
                for _ in range(n):
                    o = skip_value(o, et)
                return o
            raise ValueError(f"unknown GGUF value type {vt}")

        meta: dict[str, Any] = {"gguf_version": version}
        for _ in range(n_kv):
            key, off = read_str(off)
            (vt,) = struct.unpack_from("<I", buf, off)
            off += 4
            if _KEEP_KV.match(key) and (vt in _GGUF_SCALARS or vt == _GGUF_STRING):
                if vt == _GGUF_STRING:
                    meta[key], off = read_str(off)
                else:
                    fmt, n = _GGUF_SCALARS[vt]
                    (meta[key],) = struct.unpack_from(fmt, buf, off)
                    off += n
            else:
                off = skip_value(off, vt)

        tensors: list[Tensor] = []
        spans: list[tuple[int, int, str]] = []
        for _ in range(n_tensors):
            name, off = read_str(off)
            (nd,) = struct.unpack_from("<I", buf, off)
            dims = struct.unpack_from(f"<{nd}Q", buf, off + 4)
            tid, rel = struct.unpack_from("<IQ", buf, off + 4 + 8 * nd)
            off += 4 + 8 * nd + 12
            if tid not in GGML_TYPES:
                raise ValueError(f"{path}: tensor {name} has unknown ggml type {tid}")
            tname, block, bsz = GGML_TYPES[tid]
            n = _prod(dims)
            if n % block:
                raise ValueError(f"{path}: tensor {name} ({n} elements) is not a multiple of the {tname} block ({block})")
            nbytes = n // block * bsz
            tensors.append(Tensor(name, tuple(int(d) for d in dims[::-1]), tname, n, nbytes,
                                  quantized=tname not in _FLOAT_TYPES and not tname.startswith("I")))
            spans.append((rel, nbytes, name))
        data_start = (off + 31) // 32 * 32  # default GGUF alignment
        size = buf.size()
        last = max(spans, key=lambda s: s[0] + s[1]) if spans else (0, 0, "")
        if data_start + last[0] + last[1] > size:
            raise ValueError(f"{path}: truncated: tensor {last[2]} ends at {data_start + last[0] + last[1]} > file size {size}")
    _group_gguf(tensors)
    return meta, tensors


def _group_gguf(tensors: list[Tensor]) -> None:
    mtp_blocks = {m.group(1) for t in tensors if "nextn" in t.name and (m := re.match(r"blk\.(\d+)\.", t.name))}
    for t in tensors:
        m = re.match(r"blk\.(\d+)\.", t.name)
        if "nextn" in t.name or (m and m.group(1) in mtp_blocks):
            t.group = "mtp"
        elif t.name == "token_embd.weight":
            t.group = "embedding"
        elif t.name == "output.weight":
            t.group = "lm_head"
        elif t.name.endswith(".weight") and len(t.shape) == 2 and "norm" not in t.name and "conv1d" not in t.name:
            t.group = "linear"


# --------------------------------------------------------------------------------- safetensors / MLX
def read_safetensors_header(path: str | Path) -> dict[str, dict[str, Any]]:
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        if n > 100 * 1024 * 1024:
            raise ValueError(f"{path}: implausible safetensors header size {n}")
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return h


def _quant_cfg(cfg: dict[str, Any]) -> dict[str, Any] | None:
    q = cfg.get("quantization") or cfg.get("quantization_config")
    if q is None and isinstance(cfg.get("text_config"), dict):
        q = cfg["text_config"].get("quantization") or cfg["text_config"].get("quantization_config")
    return q


def read_mlx(folder: str | Path) -> tuple[dict[str, Any], list[Tensor]]:
    """Tensors of an mlx-lm model folder. A quantized module (weight + scales [+ biases]) becomes ONE Tensor."""
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    q = _quant_cfg(cfg)
    entries: dict[str, dict[str, Any]] = {}
    for f in sorted(folder.glob("*.safetensors")):
        entries.update(read_safetensors_header(f))
    if not entries:
        raise ValueError(f"{folder}: no *.safetensors files")

    def nbytes(e: dict[str, Any]) -> int:
        a, b = e["data_offsets"]
        return b - a

    modules: dict[str, dict[str, dict[str, Any]]] = {}
    for key, e in entries.items():
        base, _, leaf = key.rpartition(".")
        modules.setdefault(base, {})[leaf] = e
    n_layers = (cfg.get("text_config") or cfg).get("num_hidden_layers")
    warnings: list[str] = []
    tensors: list[Tensor] = []
    for base, leaves in sorted(modules.items()):
        if "scales" in leaves and "weight" in leaves:  # quantized module
            w, s = leaves["weight"], leaves["scales"]
            if q is None:
                raise ValueError(f"{folder}: {base} looks quantized but config.json has no quantization block")
            per_entry = q.get(base)
            per: dict[str, Any] = per_entry if isinstance(per_entry, dict) else {}
            bits = per.get("bits") or q.get("bits")
            gs = per.get("group_size") or q.get("group_size")  # a per-layer group_size of None means "the default"
            mode = per.get("mode") or q.get("mode") or "affine"
            if not bits or not gs:
                raise ValueError(f"{folder}: {base}: quantization bits/group_size missing in config.json")
            n_in = s["shape"][-1] * gs
            expect_words = n_in * bits // 32
            if w["shape"][-1] != expect_words:  # config and tensors disagree: trust the tensors, say so
                inferred = w["shape"][-1] * 32 / n_in
                if inferred != int(inferred):
                    raise ValueError(f"{folder}: {base}: cannot reconcile config bits={bits} gs={gs} with shapes {w['shape']}/{s['shape']}")
                warnings.append(f"{base}: config says {bits} bit, tensor shapes say {int(inferred)}")
                bits = int(inferred)
            shape = (*w["shape"][:-1], n_in)
            total = sum(nbytes(e) for e in leaves.values())
            tensors.append(Tensor(f"{base}.weight", shape, f"{w['dtype']}/q{bits}g{gs}-{mode}", _prod(shape), total,
                                  quantized=True))
        else:
            for leaf, e in leaves.items():
                shape = tuple(e["shape"])
                tensors.append(Tensor(f"{base}.{leaf}", shape, e["dtype"], _prod(shape), nbytes(e)))
    for t in tensors:
        m = re.search(r"layers\.(\d+)\.", t.name)
        if t.name.startswith("mtp.") or ".mtp." in t.name or (m and n_layers is not None and int(m.group(1)) >= int(n_layers)):
            t.group = "mtp"
        elif "visual" in t.name or "vision" in t.name:
            t.group = "vision"
        elif "embed_tokens" in t.name:
            t.group = "embedding"
        elif "lm_head" in t.name and t.name.endswith(".weight"):
            t.group = "lm_head"
        elif t.name.endswith(".weight") and len(t.shape) == 2 and "norm" not in t.name and "conv1d" not in t.name:
            t.group = "linear"
    return {"quantization": q, "warnings": warnings}, tensors


# ----------------------------------------------------------------------------------------- bpw stats
def _bpw(n_bytes: int, n_params: int) -> float | None:
    return round(8 * n_bytes / n_params, 6) if n_params else None


def bpw_stats(tensors: list[Tensor]) -> dict[str, Any]:
    """The contract fields (n_params_total, bpw_all, bpw_linear) plus a breakdown in ``details``."""
    tot_p = sum(t.n_params for t in tensors)
    tot_b = sum(t.n_bytes for t in tensors)
    groups: dict[str, dict[str, Any]] = {}
    by_dtype: dict[str, int] = {}
    for t in tensors:
        g = groups.setdefault(t.group, {"n_tensors": 0, "n_params": 0, "bytes": 0})
        g["n_tensors"] += 1
        g["n_params"] += t.n_params
        g["bytes"] += t.n_bytes
        by_dtype[t.dtype] = by_dtype.get(t.dtype, 0) + t.n_bytes
    for g in groups.values():
        g["bpw"] = _bpw(g["bytes"], g["n_params"])
    lin = [t for t in tensors if t.group in ("linear", "lm_head")]
    lin_p, lin_b = sum(t.n_params for t in lin), sum(t.n_bytes for t in lin)
    linq = [t for t in lin if t.quantized]
    nomtp_p = sum(t.n_params for t in tensors if t.group != "mtp")
    nomtp_b = sum(t.n_bytes for t in tensors if t.group != "mtp")
    return {
        "n_params_total": tot_p,
        "bpw_all": _bpw(tot_b, tot_p),
        "bpw_linear": _bpw(lin_b, lin_p),
        "details": {
            "tensor_bytes_total": tot_b,
            "n_tensors": len(tensors),
            "bpw_all_excl_mtp": _bpw(nomtp_b, nomtp_p),
            "n_params_excl_mtp": nomtp_p,
            "n_params_linear": lin_p,
            "bpw_linear_quantized_tensors_only": _bpw(sum(t.n_bytes for t in linq), sum(t.n_params for t in linq)),
            "by_group": groups,
            "bytes_by_dtype": dict(sorted(by_dtype.items(), key=lambda kv: -kv[1])),
        },
    }


def measure(path: str | Path) -> dict[str, Any]:
    """bpw stats for a .gguf file or an MLX folder."""
    p = Path(path)
    if p.is_dir():
        extra, tensors = read_mlx(p)
        out = bpw_stats(tensors)
        out["details"]["format"] = "mlx"
        out["details"]["quantization_config"] = {k: v for k, v in (extra["quantization"] or {}).items() if not isinstance(v, dict)}
        n_over = sum(1 for v in (extra["quantization"] or {}).values() if isinstance(v, dict))
        out["details"]["quantization_per_layer_entries"] = n_over
        if extra["warnings"]:
            out["details"]["warnings"] = extra["warnings"][:20]
        return out
    meta, tensors = read_gguf(p)
    out = bpw_stats(tensors)
    out["details"]["format"] = "gguf"
    out["details"]["gguf_meta"] = meta
    return out


# ------------------------------------------------------------------------------------- hashing, env
def sha256_file(path: str | Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def utc(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts if ts is not None else time.time(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def venv_versions(venv: Path, names: Iterable[str]) -> dict[str, str]:
    """Package versions of a venv, read from its dist-info folders (nothing is imported or executed)."""
    out: dict[str, str] = {}
    want = {n.lower().replace("_", "-") for n in names}
    for sp in venv.glob("lib/python*/site-packages"):
        for d in sp.glob("*.dist-info"):
            m = re.match(r"(.+?)-(\d[^-]*)\.dist-info$", d.name)
            if m and m.group(1).lower().replace("_", "-") in want:
                out[m.group(1).lower().replace("_", "-")] = m.group(2)
    return dict(sorted(out.items()))


def llama_cpp_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(LLAMA_DIR), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def tool_versions(runtime: str) -> dict[str, Any]:
    main = venv_versions(ROOT / ".venv", ["mlx", "mlx-lm", "transformers", "numpy"])
    conv = venv_versions(ROOT / ".venv-convert", ["transformers", "torch", "gguf", "numpy", "safetensors"])
    env = conv if runtime == "gguf" else main
    where = ".venv-convert" if runtime == "gguf" else ".venv"
    return {
        "llama_cpp_commit": llama_cpp_commit(),
        "mlx": main.get("mlx"),
        "mlx_lm": main.get("mlx-lm"),
        "converter_env": f"{where}: " + ", ".join(f"{k}=={v}" for k, v in env.items()),
    }


# ----------------------------------------------------------------------------- registry of configs
@dataclass
class Config:
    config_id: str
    model: str            # qwen35-4b
    runtime: str          # gguf | mlx
    quant: str            # id in configs/grid.yaml
    tier: str
    grid_cmd: str
    path: Path            # .gguf file or MLX folder

    @property
    def size(self) -> str:
        return self.model.rsplit("-", 1)[-1].upper()

    @property
    def manifest_path(self) -> Path:
        return ARTIFACTS_DIR / self.model / f"{self.runtime}-{self.quant}.manifest.json"

    @property
    def buildinfo_path(self) -> Path:
        return BUILDINFO_DIR / f"{self.model}-{self.runtime}-{self.quant}.build.json"

    @property
    def canary_path(self) -> Path:
        return BUILDINFO_DIR / f"{self.model}-{self.runtime}-{self.quant}.canary.json"


def _yaml(path: Path) -> dict[str, Any]:
    import yaml

    return yaml.safe_load(path.read_text())


def model_keys() -> dict[str, dict[str, Any]]:
    return _yaml(ROOT / "configs/models.yaml")["models"]


def model_path(model: str, runtime: str, quant: str) -> Path:
    if runtime == "gguf":
        return MODELS_DIR / "gguf" / f"{model}-{quant}.gguf"
    return MODELS_DIR / "mlx" / f"{model}-{quant}"


def hf_dir(model: str) -> Path:
    return MODELS_DIR / "hf" / model_keys()[model]["hf_repo"].split("/")[1]


def expected_configs(models: Iterable[str] | None = None) -> list[Config]:
    """Every grid.yaml entry x model, in the build order of the brief (4B, 2B, 9B)."""
    grid = _yaml(ROOT / "configs/grid.yaml")
    order = [m for m in ("qwen35-4b", "qwen35-2b", "qwen35-9b") if m in model_keys()]
    out: list[Config] = []
    for model in order:
        if models and model not in set(models):
            continue
        for runtime in ("gguf", "mlx"):
            for e in grid[runtime]:
                if model in e.get("models", order):
                    out.append(Config(f"{model}/{runtime}/{e['id']}", model, runtime, e["id"], e["tier"], e["cmd"],
                                      model_path(model, runtime, e["id"])))
    return out


def source_configs() -> list[Config]:
    """Files that exist only as the input of other builds and are never loaded: the 9B BF16 GGUF (19.3 GB does not
    fit in GPU memory; its references are Q8_0 and MLX 8bit). Not grid configs, so they are not in expected_configs()."""
    return [Config("qwen35-9b/gguf/BF16", "qwen35-9b", "gguf", "BF16", "source", "convert_hf_to_gguf.py --outtype bf16",
                   model_path("qwen35-9b", "gguf", "BF16"))]


def dropped_configs() -> list[Config]:
    """Grid entries that were removed again (decision 8, 2026-12-02: dwq-4bit gs64 -> dwq-4bit-gs32). Kept only so that their
    manifests say status=dropped and why."""
    cmd = "mlx_lm dwq --bits 4 --group-size 64 --data-path <calibration>"
    return [Config(f"{m}/mlx/dwq-4bit", m, "mlx", "dwq-4bit", "core", cmd, model_path(m, "mlx", "dwq-4bit"))
            for m in ("qwen35-4b", "qwen35-2b", "qwen35-9b")]


def get_config(config_id: str) -> Config:
    for c in [*expected_configs(), *source_configs(), *dropped_configs()]:
        if c.config_id == config_id:
            return c
    raise KeyError(f"{config_id}: not in configs/grid.yaml")


# ------------------------------------------------------------------------------- calibration data
def render_calibration(parquet: str | Path, tokenizer, *, n: int = 512, seed: int = 0, max_tokens: int = 1024,
                       ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Pick ``n`` conversations at random (seed) and render them with the original HF chat template.

    Rule (deterministic): shuffle all rows with ``random.Random(seed)``; walk the shuffled order; keep a
    conversation when its rendering has at most ``max_tokens`` tokens. Both runtimes then see exactly the
    same tokens (DWQ truncates at 1025 by default, so nothing is cut). Rows that fail to render are counted.
    """
    import random

    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["id", "messages", "source"])
    ids, msgs, srcs = table.column("id").to_pylist(), table.column("messages").to_pylist(), table.column("source").to_pylist()
    order = list(range(len(ids)))
    random.Random(seed).shuffle(order)
    kept: list[dict[str, Any]] = []
    stats = {"scanned": 0, "skipped_too_long": 0, "skipped_render_error": 0, "skipped_no_assistant": 0}
    for i in order:
        if len(kept) >= n:
            break
        stats["scanned"] += 1
        m = [{"role": x["role"], "content": x["content"]} for x in msgs[i]]
        if not any(x["role"] == "assistant" for x in m):
            stats["skipped_no_assistant"] += 1
            continue
        try:
            text = tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        except Exception:
            stats["skipped_render_error"] += 1
            continue
        ntok = len(tokenizer.encode(text, add_special_tokens=False))
        if ntok > max_tokens:
            stats["skipped_too_long"] += 1
            continue
        kept.append({"id": ids[i], "source": srcs[i], "n_tokens": ntok, "text": text})
    if len(kept) < n:
        raise ValueError(f"only {len(kept)} usable conversations (< {n}) after scanning {stats['scanned']}")
    return kept, stats


def build_calibration(parquet: str | Path, tokenizer_dir: str | Path, out_dir: str | Path = CALIB_DIR, *, n: int = 512,
                      seed: int = 0, max_tokens: int = 1024, revision: str | None = None) -> dict[str, Any]:
    from transformers import AutoTokenizer

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    kept, stats = render_calibration(parquet, tok, n=n, seed=seed, max_tokens=max_tokens)
    txt = out_dir / f"tulu{n}.txt"
    jsonl_dir = out_dir / f"tulu{n}"
    jsonl_dir.mkdir(exist_ok=True)
    jsonl = jsonl_dir / "train.jsonl"
    txt.write_text("".join(k["text"] for k in kept), encoding="utf-8")
    with open(jsonl, "w", encoding="utf-8") as f:
        for k in kept:
            f.write(json.dumps({"id": k["id"], "source": k["source"], "text": k["text"]}, ensure_ascii=False) + "\n")
    by_source: dict[str, int] = {}
    for k in kept:
        by_source[k["source"]] = by_source.get(k["source"], 0) + 1
    toks = [k["n_tokens"] for k in kept]
    meta = {
        "schema": "calibration/1",
        "source": "allenai/tulu-3-sft-mixture", "revision": revision, "parquet": Path(parquet).name,
        "parquet_sha256": sha256_file(parquet), "n_samples": n, "seed": seed, "max_tokens_per_sample": max_tokens,
        "rendered_with": "original HF chat template (Qwen3.5 tokenizer_config / chat_template.jinja), add_generation_prompt=False",
        "tokenizer_dir": Path(tokenizer_dir).name, "selection": "random.Random(seed).shuffle(all rows); keep first n rendered with <= max_tokens tokens",
        "scan_stats": stats, "by_source": dict(sorted(by_source.items(), key=lambda kv: -kv[1])),
        "tokens_total": sum(toks), "tokens_mean": round(sum(toks) / len(toks), 1), "tokens_max": max(toks),
        "ids_sha256": sha256_bytes("\n".join(k["id"] for k in kept).encode()),
        "text_file": str(txt.relative_to(MODELS_DIR)), "text_sha256": sha256_file(txt),
        "jsonl_file": str(jsonl.relative_to(MODELS_DIR)), "jsonl_sha256": sha256_file(jsonl),
        "created_utc": utc(),
    }
    (out_dir / f"tulu{n}.meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    return meta


def calibration_meta(n: int = 512) -> dict[str, Any] | None:
    p = CALIB_DIR / f"tulu{n}.meta.json"
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------------------------ DWQ recipe record
DWQ_GS32_RECIPE: dict[str, Any] = {
    "name": "two-stage DWQ, gs32, v2 (PREREGISTRATION Decision 8)",
    "version": "v2",
    "learning_rate": 2.5e-7,
    "stock": "mlx_lm dwq as shipped: teacher and student resident together, full-vocabulary KL targets, batch size 4, learning rate 1e-6",
    "why_it_departs": "the stock recipe runs out of GPU memory on this Mac (19.07 GB working-set limit): measured on 4B, 2B and 9B, see artifacts/NOTES.md",
    "departures_from_stock_dwq": [
        "two stages: stage 1 runs the BF16 teacher alone and saves its targets (--targets-only --target-dir); stage 2 trains the student alone, so teacher and student are never on the GPU together",
        "targets are the teacher's top-1024 logits per position with their token ids (mlx-lm's own --target-dir format), not the full 248,320-token vocabulary; the KL loss is computed on those 1024 entries",
        "batch size 1 (mlx-lm default 4) with --grad-checkpoint (exact gradients, only saves memory)",
        "learning rate 2.5e-7 (stock 1e-6 at batch 4): the linear scaling rule for a 4x smaller batch. v1 kept 1e-6 at batch 1 and did not improve the validation KL (see history)",
        "the student starts from the plain 4bit-gs32 files (mlx_lm convert -q --q-bits 4 --q-group-size 32) instead of quantizing in-process",
        "--num-samples 480 train + 32 validation = the 512 calibration samples (the default 2048 leaves no validation set)",
        "calibration JSONL is read by a local loader (samebits.artifacts dwq) because the datasets package is not installed; selection, shuffling and tokenisation copy mlx_lm.quant.dwq.load_data",
    ],
    "unchanged_from_stock": {"optimizer": "Adam, bias_correction=True", "seed": 123, "max_seq_length": 1025,
                             "kl_temperature": 2.0, "trained_parameters": "scales and biases of the quantized layers only (6.27% of the parameters on the 4B at group size 32)"},
    "history": {"v1": "learning rate 1e-6 at batch 1; set aside as *-v1 (status superseded). Validation KL: 4B 0.053 -> 0.069 -> 0.057 -> 0.061, 2B 0.052 -> 0.048 -> 0.095 -> 0.080 (iterations 0, 199, 399, 479)"},
    "acceptance": "v2 is accepted whatever its validation result: no further tuning (PREREGISTRATION Decision 8)",
}
DWQ_RECIPES = {"dwq-4bit-gs32": DWQ_GS32_RECIPE}


# ---------------------------------------------------------------------------------- build info
def write_buildinfo(cfg: Config, *, command: str, parent: list[str] | None = None, calibration: str | None = None,
                    imatrix: str | None = None, notes: str | None = None, created_utc: str | None = None,
                    stats: list[str] | None = None) -> Path:
    """Sidecar written by the build scripts right after they create a file: the exact command, what it was
    built from, which calibration file it used. ``calibration`` is "text" (imatrix) or "jsonl" (DWQ)."""
    BUILDINFO_DIR.mkdir(parents=True, exist_ok=True)
    if created_utc is None:
        created_utc = utc(cfg.path.stat().st_mtime) if cfg.path.exists() else utc()
    info = {"config_id": cfg.config_id, "command": command, "parent": parent or [], "calibration": calibration,
            "imatrix": imatrix, "notes": notes, "created_utc": created_utc,
            "stats": [json.loads(Path(x).read_text()) for x in (stats or [])]}
    cfg.buildinfo_path.write_text(json.dumps(info, indent=1) + "\n")
    return cfg.buildinfo_path


# ------------------------------------------------------------------------------------- manifest
def _file_list(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(p for p in path.rglob("*") if p.is_file() and not p.name.startswith("."))
    return [path]


def _calibration_block(info: dict[str, Any]) -> dict[str, Any] | None:
    kind = info.get("calibration")
    if not kind:
        return None
    meta = calibration_meta()
    if meta is None:
        raise FileNotFoundError("calibration set not built yet (python -m samebits.artifacts calibration)")
    block = {"source": f"{meta['source']}@{meta['revision']} {meta['parquet']}", "n_samples": meta["n_samples"],
             "seed": meta["seed"], "sha256": meta["text_sha256"] if kind == "text" else meta["jsonl_sha256"],
             "format": "rendered text (llama-imatrix --parse-special)" if kind == "text" else "JSONL {text} (mlx_lm dwq)",
             "max_tokens_per_sample": meta["max_tokens_per_sample"]}
    if info.get("imatrix"):
        ip = MODELS_DIR / info["imatrix"]
        block["imatrix_file"] = info["imatrix"]
        block["imatrix_sha256"] = sha256_file(ip)
    return block


def build_manifest(cfg: Config, *, with_hashes: bool = True) -> dict[str, Any]:
    """Assemble the manifest of one built config from the files on disk + sidecars. Raises if the files are missing."""
    if not cfg.path.exists():
        raise FileNotFoundError(cfg.path)
    info = json.loads(cfg.buildinfo_path.read_text()) if cfg.buildinfo_path.exists() else {}
    m = model_keys()[cfg.model]
    stats = measure(cfg.path)
    files = [{"path": str(p.relative_to(MODELS_DIR)), "bytes": p.stat().st_size, "sha256": sha256_file(p) if with_hashes else None}
             for p in _file_list(cfg.path)]
    if cfg.tier == "source":
        canary = {"passed": None, "details": "source file for the quantized builds only; never loaded (does not fit in GPU memory), so no canary"}
    else:
        canary = json.loads(cfg.canary_path.read_text()) if cfg.canary_path.exists() else {"passed": None, "details": "canary not run yet"}
    return {
        "schema": SCHEMA, "config_id": cfg.config_id, "tier": cfg.tier, "status": "built",
        "source": {"hf_repo": m["hf_repo"], "revision": m["revision"]},
        "command": info.get("command", cfg.grid_cmd),
        "tools": tool_versions(cfg.runtime),
        "files": files,
        "calibration": _calibration_block(info),
        "n_params_total": stats["n_params_total"], "bpw_all": stats["bpw_all"], "bpw_linear": stats["bpw_linear"],
        "canary": canary,
        "created_utc": info.get("created_utc") or utc(cfg.path.stat().st_mtime),
        "details": {**stats["details"], "parent": info.get("parent", []), "notes": info.get("notes"),
                    **({"build_stats": info["stats"]} if info.get("stats") else {}),
                    **({"recipe": DWQ_RECIPES[cfg.quant]} if cfg.quant in DWQ_RECIPES else {}),
                    **({"dwq_validation": v} if (v := dwq_validation(cfg)) else {}),
                    "total_gb": round(sum(f["bytes"] for f in files) / 1e9, 3), "grid_cmd": cfg.grid_cmd},
    }


def dwq_validation(cfg: Config) -> dict[str, Any] | None:
    """Validation KL of a DWQ build, read from the stage-2 log: the numbers mlx-lm prints at iteration 0, every 200 steps and at the end
    (KL to the teacher's top-1024 logits on the 32 held-out calibration samples)."""
    log = MODELS_DIR / "logs" / f"{cfg.model}-mlx-{cfg.quant}.stage2.log"
    if cfg.quant not in DWQ_RECIPES or not log.exists():
        return None
    text = log.read_text(errors="replace").replace("\r", "\n")
    pts = [{"it": int(m.group(1)), "loss": float(m.group(2))} for m in re.finditer(r"Validation: it=(\d+), loss=([0-9.]+)", text)]
    if not pts:
        return None
    return {"points": pts, "initial": pts[0]["loss"], "final": pts[-1]["loss"],
            "final_worse_than_initial": pts[-1]["loss"] > pts[0]["loss"] or "is worse than initial validation loss" in text,
            "metric": "KL to the teacher's top-1024 logits, 32 held-out calibration samples, kl_temperature 2.0 (mlx-lm DWQ validation)"}


def supersede_build(cfg: Config, *, tag: str = "v1", suffix: str = "-v1-lr1e-6", reason: str = "") -> Path:
    """Set a finished build aside as a documented, failed attempt so the config can be rebuilt.

    The model folder gets ``suffix``; the manifest moves to ``<runtime>-<quant>-<tag>.manifest.json`` with ``status: superseded``,
    ``tier: dropped`` and the validation trajectory; build sidecars and the stage-2 log get ``-<tag>`` names (the stage-1 stats and
    log are copied: the teacher targets are shared). Nothing is deleted. Returns the new manifest path."""
    import shutil

    if not cfg.manifest_path.exists():
        raise ValueError(f"{cfg.config_id}: no manifest to set aside (already superseded?)")
    man = json.loads(cfg.manifest_path.read_text())
    if man.get("status") != "built":
        raise ValueError(f"{cfg.config_id}: only a built config can be set aside (status={man.get('status')})")
    new_path = cfg.path.with_name(cfg.path.name + suffix)
    if new_path.exists():
        raise FileExistsError(new_path)
    val = dwq_validation(cfg)  # read before the log is renamed
    old_rel, new_rel = str(cfg.path.relative_to(MODELS_DIR)), str(new_path.relative_to(MODELS_DIR))
    for f in man["files"]:
        f["path"] = new_rel + f["path"][len(old_rel):]
    cfg.path.rename(new_path)
    stem = f"{cfg.model}-{cfg.runtime}-{cfg.quant}"
    for ext in (".build.json", ".canary.json", ".stage2.json"):
        src = BUILDINFO_DIR / f"{stem}{ext}"
        if src.exists():
            src.rename(BUILDINFO_DIR / f"{stem}-{tag}{ext}")
    if (BUILDINFO_DIR / f"{stem}.stage1.json").exists():
        shutil.copy2(BUILDINFO_DIR / f"{stem}.stage1.json", BUILDINFO_DIR / f"{stem}-{tag}.stage1.json")
    logs = MODELS_DIR / "logs"
    if (logs / f"{stem}.stage2.log").exists():
        (logs / f"{stem}.stage2.log").rename(logs / f"{stem}-{tag}.stage2.log")
    if (logs / f"{stem}.stage1.log").exists():
        shutil.copy2(logs / f"{stem}.stage1.log", logs / f"{stem}-{tag}.stage1.log")
    man.update({"config_id": f"{cfg.config_id}-{tag}", "tier": "dropped", "status": "superseded", "superseded_by": cfg.config_id,
                "reason": reason})
    man["details"] = {**man["details"], "set_aside_folder": new_rel, **({"dwq_validation": val} if val else {})}
    out = cfg.manifest_path.with_name(f"{cfg.runtime}-{cfg.quant}-{tag}.manifest.json")
    write_manifest(man, out)
    cfg.manifest_path.unlink()
    return out


def fp32head_manifest(cfg: Config, base: dict[str, Any]) -> dict[str, Any]:
    """The fp32-head arm is a load-time patch of the 4bit-gs64 files, not a new file set."""
    out = dict(base)
    out.update({
        "config_id": cfg.config_id, "tier": cfg.tier,
        "command": "4bit-gs64 + samebits fp32-head patch at load time (no new file); files below are those of "
                   + base["config_id"],
        "canary": {"passed": None, "details": "load-time patch is not implemented in the MLX backend yet; "
                                              "the files are exactly those of the 4bit-gs64 manifest, which has its own canary"},
    })
    out["details"] = {**base["details"], "derived_from": base["config_id"], "patch": "final norm + LM head in float32 at load time",
                      "grid_cmd": cfg.grid_cmd}
    return out


def not_built_manifest(cfg: Config, reason: str, status: str = "not_built") -> dict[str, Any]:
    """status: "not_built" (could not be built) or "dropped" (removed from the grid on purpose)."""
    m = model_keys()[cfg.model]
    return {"schema": SCHEMA, "config_id": cfg.config_id, "tier": cfg.tier, "status": status, "reason": reason,
            "source": {"hf_repo": m["hf_repo"], "revision": m["revision"]}, "command": cfg.grid_cmd,
            "tools": tool_versions(cfg.runtime), "files": [], "calibration": None, "n_params_total": None,
            "bpw_all": None, "bpw_linear": None, "canary": {"passed": None, "details": reason},
            "created_utc": utc()}


def write_manifest(man: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
    return path


# ----------------------------------------------------------------------------------------- canary
# 3 tool prompts + 2 chat prompts from the parity fixtures. Pass = stop token reached, parser strict-clean,
# and for the tool prompts a call to the expected tool. A smoke test only: configs are never compared here.
CANARY_FIXTURES = [("call_weather", "get_weather"), ("call_flights_typed", "search_flights"), ("call_sql", "run_sql"),
                   ("nocall_chitchat", None), ("plain_no_tools", None)]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def evaluate_canary_response(fixture_id: str, expect_tool: str | None, resp: dict[str, Any]) -> dict[str, Any]:
    """Pure function of one proxy response (unit-tested)."""
    msg = resp["choices"][0]["message"]
    sb = resp.get("samebits", {})
    calls = [tc["function"]["name"] for tc in (msg.get("tool_calls") or [])]
    stop = sb.get("backend_finish") == "stop"
    strict = bool((sb.get("diagnostics") or {}).get("strict_ok"))
    called = (expect_tool in calls) if expect_tool else True
    return {"fixture": fixture_id, "expect_tool": expect_tool, "stop_token": stop, "strict_ok": strict, "tool_calls": calls,
            "tool_call_as_expected": called, "completion_tokens": resp["usage"]["completion_tokens"],
            "errors": (sb.get("diagnostics") or {}).get("errors", []),
            "pass": stop and strict and called, "text_head": (msg.get("content") or "")[:100]}


def run_canary(cfg: Config, *, ctx: int = 16384, max_tokens: int = 384, server_timeout: float = 900.0) -> dict[str, Any]:
    """Serve the config through samebits.proxy (in-process ASGI app) and run the 5 canary prompts, greedy."""
    from fastapi.testclient import TestClient

    from .chat import ChatRenderer
    from .fixtures import parity_fixtures
    from .proxy import ProxyConfig, Worker, create_app

    renderer = ChatRenderer.from_pretrained(str(hf_dir(cfg.model)), enable_thinking=False)
    pcfg = ProxyConfig(config_id=cfg.config_id, sampling="override", temperature=0.0, max_tokens=max_tokens, run_seed=0)
    worker = Worker()
    server: subprocess.Popen | None = None
    try:
        if cfg.runtime == "gguf":
            import httpx

            from .backends.llamacpp import LlamaCppBackend

            port = _free_port()
            (MODELS_DIR / "logs").mkdir(parents=True, exist_ok=True)
            server_log = open(MODELS_DIR / "logs" / f"{cfg.model}-{cfg.runtime}-{cfg.quant}.canary-server.log", "wb")
            server = subprocess.Popen(  # same flags as scripts/serve_llamacpp.sh, but with logging so a crash is diagnosable
                [str(LLAMA_DIR / "build/bin/llama-server"), "-m", str(cfg.path), "--host", "127.0.0.1", "--port", str(port),
                 "-c", str(ctx), "-np", "1", "-ngl", "999", "-fa", "on", "-b", "2048", "-ub", "512", "--no-webui"],
                stdout=server_log, stderr=server_log, start_new_session=True)
            t0 = time.time()
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited with code {server.returncode} while loading {cfg.path.name}")
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/health", timeout=2).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                if time.time() - t0 > server_timeout:
                    raise TimeoutError("llama-server did not become healthy")
                time.sleep(1)
            backend = LlamaCppBackend(f"http://127.0.0.1:{port}", cache_prompt=False)
        else:
            from .backends.mlx_backend import MLXBackend

            backend = worker.run(MLXBackend, str(cfg.path))
        client = TestClient(create_app(backend, renderer, pcfg, worker))
        fx = {f["id"]: f for f in parity_fixtures()}
        results = []
        for fid, expect in CANARY_FIXTURES:
            body: dict[str, Any] = {"model": cfg.config_id, "messages": fx[fid]["messages"]}
            if fx[fid]["tools"]:
                body["tools"] = fx[fid]["tools"]
            r = client.post("/v1/chat/completions", json=body)
            r.raise_for_status()
            results.append(evaluate_canary_response(fid, expect, r.json()))
        return {"passed": all(x["pass"] for x in results),
                "details": {"results": results, "max_tokens": max_tokens, "ctx": ctx, "sampling": "greedy (proxy override, temperature 0)",
                            "run_utc": utc(), "note": "smoke test only, not a quality or speed measurement"}}
    finally:
        if server is not None and server.poll() is None:
            try:
                os.killpg(server.pid, signal.SIGTERM)
                server.wait(timeout=30)
            except Exception:
                os.killpg(server.pid, signal.SIGKILL)


# -------------------------------------------------------------------------------------- DWQ shim
def run_dwq(argv: list[str]) -> None:
    """``mlx_lm dwq`` with one difference: the local JSONL calibration dir is read without the ``datasets`` package
    (not installed in .venv). Selection, shuffling and tokenisation copy ``mlx_lm.quant.dwq.load_data``."""
    import numpy as np
    from mlx_lm.quant import dwq
    from mlx_lm.tuner.datasets import TextDataset

    def load_data(tokenizer, data_path, num_samples, max_seq_length, num_valid_samples=32):
        rows = [json.loads(line) for line in open(Path(data_path) / "train.jsonl", encoding="utf-8")]
        dataset = TextDataset(rows, tokenizer, "text")
        perm = np.random.permutation(len(dataset))
        train_perm = perm[:num_samples].tolist()
        valid_perm = perm[num_samples:num_samples + num_valid_samples].tolist()

        def process(idx):
            tokens, offset = dataset.process(dataset[idx])
            return (tokens[:max_seq_length], offset)

        return [process(i) for i in train_perm], [process(i) for i in valid_perm]

    import mlx.core as mx

    dwq.load_data = load_data
    sys.argv = ["mlx_lm.dwq", *argv]
    t0, ok = time.time(), False
    try:
        dwq.main()
        ok = True
    except SystemExit as e:  # mlx-lm calls exit(0) after --targets-only
        ok = e.code in (0, None)
        raise
    finally:  # peak memory is a number the study reports, also when the run dies with an out-of-memory error
        limit = mx.device_info().get("max_recommended_working_set_size", 0)
        peak = mx.get_peak_memory() / 1e9
        print(f"[samebits] mlx peak memory {peak:.2f} GB (GPU working-set limit {limit / 1e9:.2f} GB)", flush=True)
        if out := os.environ.get("SAMEBITS_DWQ_STATS"):
            Path(out).write_text(json.dumps({
                "stage": "targets" if "--targets-only" in argv else "student", "ok": ok, "mlx_peak_memory_gb": round(peak, 2),
                "gpu_working_set_limit_gb": round(limit / 1e9, 2), "seconds": round(time.time() - t0, 1),
                "args": [a for a in argv if not a.startswith("/")], "finished_utc": utc()}) + "\n")


# ----------------------------------------------------------------------------------------- summary
def summary_rows(configs: list[Config] | None = None) -> list[dict[str, Any]]:
    rows = []
    for c in configs or [*expected_configs(), *source_configs(), *dropped_configs()]:
        row = {"config_id": c.config_id, "model": c.model, "size": c.size, "tier": c.tier, "status": "missing", "gb": None,
               "bpw_all": None, "bpw_linear": None, "canary": "-", "note": ""}
        if c.manifest_path.exists():
            m = json.loads(c.manifest_path.read_text())
            row["status"] = m.get("status", "built")
            if row["status"] == "built":
                row["gb"] = sum(f["bytes"] for f in m["files"]) / 1e9
                row["bpw_all"], row["bpw_linear"] = m["bpw_all"], m["bpw_linear"]
                p = m["canary"]["passed"]
                row["canary"] = "pass" if p is True else "FAIL" if p is False else "n/a"
                if c.tier == "source":
                    row["note"] = "source for 9B GGUF quants; never loaded"
                if m["details"].get("derived_from"):
                    row["note"] = f"= files of {m['details']['derived_from']}"
                if p is None and c.tier != "source" and m["canary"].get("details"):
                    row["note"] = (row["note"] + " " + str(m["canary"]["details"])[:140]).strip()
            else:
                row["canary"] = "-"
                reason = m.get("reason", "")
                row["note"] = reason if len(reason) <= 200 else reason[:197] + "... (full reason in the manifest)"
        rows.append(row)
    if configs is None:  # attempts that were set aside (status superseded) stay visible
        for f in sorted(ARTIFACTS_DIR.glob("*/*.manifest.json")):
            m = json.loads(f.read_text())
            if m.get("status") == "superseded":
                reason = m.get("reason", "")
                rows.append({"config_id": m["config_id"], "model": m["config_id"].split("/")[0], "size": m["config_id"].split("/")[0].rsplit("-", 1)[-1].upper(),
                             "tier": m["tier"], "status": "superseded", "gb": sum(x["bytes"] for x in m["files"]) / 1e9,
                             "bpw_all": m["bpw_all"], "bpw_linear": m["bpw_linear"],
                             "canary": "pass" if m["canary"]["passed"] is True else "FAIL" if m["canary"]["passed"] is False else "n/a",
                             "note": reason if len(reason) <= 200 else reason[:197] + "... (full reason in the manifest)"})
    return rows


def render_summary(rows: list[dict[str, Any]]) -> str:
    out = ["# Model files: summary", "",
           "Generated by `python -m samebits.artifacts summary` from `artifacts/<model>/*.manifest.json`. "
           "`bpw_all` = all tensors (scales/biases included) / all parameters; `bpw_linear` = projection matrices only; "
           "GB = file bytes / 1e9 (GGUF includes tokenizer metadata and the MTP layer, MLX folders include tokenizer files). "
           "Canary = 3 tool prompts + 2 chat prompts, greedy, through `samebits.proxy`: a smoke test, not a result.", ""]
    for model in dict.fromkeys(r["model"] for r in rows):
        sub = [r for r in rows if r["model"] == model]
        out += [f"## {model} ({sub[0]['size']})", "", "| config | tier | status | GB | bpw_all | bpw_linear | canary | note |",
                "|---|---|---|---|---|---|---|---|"]
        for r in sub:
            f = lambda x, n: "-" if x is None else f"{x:.{n}f}"  # noqa: E731
            out.append(f"| {r['config_id'].split('/', 1)[1]} | {r['tier']} | {r['status']} | {f(r['gb'], 2)} | {f(r['bpw_all'], 3)} | "
                       f"{f(r['bpw_linear'], 3)} | {r['canary']} | {r['note']} |")
        out.append("")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------------------------- CLI
def _cmd_inspect(a: argparse.Namespace) -> None:
    print(json.dumps(measure(a.path), indent=1, default=str))


def _cmd_calibration(a: argparse.Namespace) -> None:
    root = MODELS_DIR / "hf/tulu-3-sft-mixture"
    rev = (root / ".samebits_revision").read_text().strip() if (root / ".samebits_revision").exists() else None
    meta = build_calibration(root / "data/train-00000-of-00006.parquet", hf_dir("qwen35-4b"), n=a.n, seed=a.seed,
                             max_tokens=a.max_tokens, revision=rev)
    print(json.dumps({k: meta[k] for k in ("n_samples", "tokens_total", "tokens_mean", "tokens_max", "by_source", "scan_stats",
                                           "text_sha256", "jsonl_sha256")}, indent=1))


def _cmd_buildinfo(a: argparse.Namespace) -> None:
    cfg = get_config(a.config_id)
    print(write_buildinfo(cfg, command=a.command, parent=a.parent, calibration=a.calibration, imatrix=a.imatrix, notes=a.notes,
                          stats=a.stats))


def _cmd_canary(a: argparse.Namespace) -> None:
    cfg = get_config(a.config_id)
    res = run_canary(cfg)
    BUILDINFO_DIR.mkdir(parents=True, exist_ok=True)
    cfg.canary_path.write_text(json.dumps(res, indent=1) + "\n")
    print(f"{cfg.config_id}: canary {'PASS' if res['passed'] else 'FAIL'}")
    for r in res["details"]["results"]:
        print(f"  {r['fixture']:<20} pass={r['pass']} stop={r['stop_token']} strict={r['strict_ok']} calls={r['tool_calls']}")
    sys.exit(0 if res["passed"] else 3)


def _cmd_manifest(a: argparse.Namespace) -> None:
    cfg = get_config(a.config_id)
    if a.dropped:
        man = not_built_manifest(cfg, a.dropped, status="dropped")
    elif a.not_built:
        man = not_built_manifest(cfg, a.not_built)
    elif cfg.quant == "4bit-gs64-fp32head":
        base_cfg = get_config(cfg.config_id.rsplit("/", 1)[0] + "/4bit-gs64")
        base = json.loads(base_cfg.manifest_path.read_text())
        man = fp32head_manifest(cfg, base)
    else:
        man = build_manifest(cfg, with_hashes=not a.no_hash)
    p = write_manifest(man, cfg.manifest_path)
    print(f"wrote {p.relative_to(ROOT)}  status={man['status']}  bpw_all={man['bpw_all']}  bpw_linear={man['bpw_linear']}  canary={man['canary']['passed']}")


def _cmd_summary(a: argparse.Namespace) -> None:
    text = render_summary(summary_rows())
    (ARTIFACTS_DIR / "SUMMARY.md").write_text(text)
    print(text)


def _cmd_configs(a: argparse.Namespace) -> None:
    for c in expected_configs(a.model):
        print(f"{c.config_id}\t{c.tier}\t{c.path}\t{'exists' if c.path.exists() else 'missing'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inspect", help="print measured bpw of a .gguf file or MLX folder")
    p.add_argument("path")
    p.set_defaults(fn=_cmd_inspect)
    p = sub.add_parser("calibration", help="build the 512-sample calibration set from the downloaded tulu shard")
    p.add_argument("--n", type=int, default=512)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.set_defaults(fn=_cmd_calibration)
    p = sub.add_parser("buildinfo", help="record the exact command that built a file (called by the build scripts)")
    p.add_argument("config_id")
    p.add_argument("--command", required=True)
    p.add_argument("--parent", action="append")
    p.add_argument("--calibration", choices=["text", "jsonl"])
    p.add_argument("--imatrix", help="imatrix path relative to MODELS_DIR")
    p.add_argument("--notes")
    p.add_argument("--stats", action="append", help="JSON file written by `samebits.artifacts dwq` (peak memory, seconds); repeatable")
    p.set_defaults(fn=_cmd_buildinfo)
    p = sub.add_parser("canary")
    p.add_argument("config_id")
    p.set_defaults(fn=_cmd_canary)
    p = sub.add_parser("manifest")
    p.add_argument("config_id")
    p.add_argument("--no-hash", action="store_true")
    p.add_argument("--not-built", metavar="REASON", help="write a status=not_built manifest with this reason")
    p.add_argument("--dropped", metavar="REASON", help="write a status=dropped manifest (config removed from the grid) with this reason")
    p.set_defaults(fn=_cmd_manifest)
    p = sub.add_parser("supersede", help="set a finished build aside as a documented failed attempt (renames, never deletes)")
    p.add_argument("config_id")
    p.add_argument("--tag", default="v1")
    p.add_argument("--suffix", default="-v1-lr1e-6")
    p.add_argument("--reason", required=True)
    p.set_defaults(fn=lambda a: print(supersede_build(get_config(a.config_id), tag=a.tag, suffix=a.suffix, reason=a.reason)))
    p = sub.add_parser("summary")
    p.set_defaults(fn=_cmd_summary)
    p = sub.add_parser("configs")
    p.add_argument("--model", action="append")
    p.set_defaults(fn=_cmd_configs)
    p = sub.add_parser("dwq", help="mlx_lm dwq with local-JSONL loading; all other args are passed through")
    p.set_defaults(fn=None)
    args, rest = ap.parse_known_args(argv)
    if args.cmd == "dwq":
        run_dwq(rest)
        return
    if rest:
        ap.error(f"unrecognized arguments: {' '.join(rest)}")
    args.fn(args)


if __name__ == "__main__":
    main()
