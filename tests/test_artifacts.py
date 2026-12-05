"""Tests for samebits.artifacts: bpw measurement from tensors, manifests, calibration selection, canary logic."""
import hashlib
import json
import struct
import sys
from pathlib import Path

import pytest

from samebits import artifacts as A

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- synthetic file writers
def _gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, tensors: list[tuple[str, tuple[int, ...], int]], *, truncate: int = 0) -> None:
    """tensors: (name, ggml dims (fastest first), ggml type id). Metadata includes a string array and an int array."""
    kv = b""
    kv += _gstr("general.architecture") + struct.pack("<I", 8) + _gstr("qwen35")
    kv += _gstr("qwen35.block_count") + struct.pack("<II", 4, 4)
    kv += _gstr("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 3) + _gstr("a") + _gstr("bb") + _gstr("ccc")
    kv += _gstr("tokenizer.ggml.token_type") + struct.pack("<IIQ", 9, 5, 3) + struct.pack("<3i", 1, 1, 3)
    kv += _gstr("general.file_type") + struct.pack("<II", 4, 32)
    infos, data, off = b"", b"", 0
    for name, dims, tid in tensors:
        _, block, bsz = A.GGML_TYPES[tid]
        n = 1
        for d in dims:
            n *= d
        nbytes = n // block * bsz
        infos += _gstr(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", tid, off)
        pad = (-nbytes) % 32
        data += b"\0" * (nbytes + pad)
        off += nbytes + pad
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 5) + kv + infos
    head += b"\0" * ((-len(head)) % 32)
    blob = head + data
    path.write_bytes(blob[: len(blob) - truncate] if truncate else blob)


def write_safetensors(folder: Path, name: str, entries: dict[str, tuple[str, list[int], int]]) -> None:
    """entries: key -> (dtype, shape, nbytes). Data is zeros."""
    header, off = {}, 0
    for k, (dt, shape, nb) in entries.items():
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(header).encode()
    h += b" " * ((-len(h)) % 8)
    (folder / name).write_bytes(struct.pack("<Q", len(h)) + h + b"\0" * off)


BF16, F32, Q8_0, Q4_K, Q6_K = 30, 0, 8, 12, 14


# ------------------------------------------------------------------------------------------- GGUF
def tiny_gguf(tmp_path: Path, **kw) -> Path:
    p = tmp_path / "m.gguf"
    write_gguf(p, [
        ("token_embd.weight", (256, 8), Q6_K),               # embedding (tied model: no output.weight)
        ("blk.0.attn_norm.weight", (256,), F32),
        ("blk.0.ffn_up.weight", (256, 4), Q4_K),             # linear
        ("blk.0.ssm_conv1d.weight", (4, 64), F32),           # 2-D but not a projection
        ("blk.1.ffn_down.weight", (512, 2), Q8_0),           # linear
        ("blk.2.nextn.eh_proj.weight", (512, 2), Q4_K),      # MTP layer
        ("blk.2.ffn_up.weight", (256, 2), Q4_K),             # MTP layer (no 'nextn' in the name)
        ("output_norm.weight", (256,), F32),
    ], **kw)
    return p


def test_gguf_tensor_bytes_and_groups(tmp_path):
    meta, ts = A.read_gguf(tiny_gguf(tmp_path))
    by = {t.name: t for t in ts}
    assert meta["general.architecture"] == "qwen35" and meta["qwen35.block_count"] == 4 and meta["general.file_type"] == 32
    assert by["token_embd.weight"].n_params == 2048 and by["token_embd.weight"].n_bytes == 2048 // 256 * 210
    assert by["blk.0.ffn_up.weight"].n_bytes == 1024 // 256 * 144
    assert by["blk.1.ffn_down.weight"].n_bytes == 1024 // 32 * 34
    assert by["blk.0.attn_norm.weight"].n_bytes == 256 * 4
    assert {n: t.group for n, t in by.items()} == {
        "token_embd.weight": "embedding", "blk.0.attn_norm.weight": "other", "blk.0.ffn_up.weight": "linear",
        "blk.0.ssm_conv1d.weight": "other", "blk.1.ffn_down.weight": "linear", "blk.2.nextn.eh_proj.weight": "mtp",
        "blk.2.ffn_up.weight": "mtp", "output_norm.weight": "other"}


def test_gguf_bpw_is_measured_from_bytes(tmp_path):
    s = A.measure(tiny_gguf(tmp_path))
    lin_bytes = 1024 // 256 * 144 + 1024 // 32 * 34
    assert s["bpw_linear"] == pytest.approx(8 * lin_bytes / 2048, abs=1e-5)          # MTP and embedding excluded
    assert s["n_params_total"] == 2048 + 256 + 1024 + 256 + 1024 + 1024 + 512 + 256
    all_bytes = sum(t.n_bytes for t in A.read_gguf(tmp_path / "m.gguf")[1])
    assert s["bpw_all"] == pytest.approx(8 * all_bytes / s["n_params_total"], abs=1e-5)
    d = s["details"]
    assert d["n_params_excl_mtp"] == s["n_params_total"] - 1024 - 512
    assert d["bpw_all_excl_mtp"] > 0 and d["by_group"]["mtp"]["n_tensors"] == 2
    assert d["bpw_linear_quantized_tensors_only"] == s["bpw_linear"]


def test_gguf_truncated_file_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="truncated"):
        A.read_gguf(tiny_gguf(tmp_path, truncate=500))


def test_gguf_bad_magic(tmp_path):
    p = tmp_path / "x.gguf"
    p.write_bytes(b"NOPE" + b"\0" * 100)
    with pytest.raises(ValueError, match="not a GGUF"):
        A.read_gguf(p)


def test_ggml_table_matches_pinned_gguf_py():
    gp = ROOT / "third_party/llama.cpp/gguf-py"
    if not gp.exists():
        pytest.skip("third_party/llama.cpp not present")
    sys.path.insert(0, str(gp))
    try:
        import gguf
    except Exception as e:  # pragma: no cover
        pytest.skip(f"gguf-py not importable: {e}")
    finally:
        sys.path.remove(str(gp))
    for t in gguf.GGMLQuantizationType:
        if t.value in A.GGML_TYPES:
            assert A.GGML_TYPES[t.value] == (t.name, *gguf.GGML_QUANT_SIZES[t]), t.name
    # every type that gguf-py knows is known here (a new type in a future pin must fail loudly)
    assert {t.value for t in gguf.GGMLQuantizationType} <= set(A.GGML_TYPES)


def test_real_4b_bf16_gguf_matches_gguf_py():
    p = A.MODELS_DIR / "gguf/qwen35-4b-BF16.gguf"
    gp = ROOT / "third_party/llama.cpp/gguf-py"
    if not p.exists() or not gp.exists():
        pytest.skip("4B BF16 GGUF or gguf-py not present")
    s = A.measure(p)
    assert s["n_params_total"] == 4326350848
    assert s["details"]["tensor_bytes_total"] == 8654651392  # same totals as gguf.GGUFReader
    assert s["bpw_linear"] == 16.0 and s["details"]["by_group"]["mtp"]["n_params"] == 120599552


# -------------------------------------------------------------------------------------------- MLX
def tiny_mlx(tmp_path: Path, *, quant: dict, mode_scales: str = "BF16", biases: bool = True) -> Path:
    """One 4-bit-ish linear (out 64, in 128), one overridden linear, a quantized embedding, a norm, a conv."""
    d = tmp_path / "mlx"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": {"num_hidden_layers": 2}, "quantization": quant}))
    gs = quant["group_size"]
    ent: dict[str, tuple[str, list[int], int]] = {}

    def qmod(base: str, out: int, n_in: int, bits: int, gsz: int) -> None:
        ent[f"{base}.weight"] = ("U32", [out, n_in * bits // 32], out * n_in * bits // 8)
        sb = 1 if mode_scales == "BF16" else 1
        ent[f"{base}.scales"] = (mode_scales, [out, n_in // gsz], out * n_in // gsz * (2 if mode_scales == "BF16" else sb))
        if biases:
            ent[f"{base}.biases"] = ("BF16", [out, n_in // gsz], out * n_in // gsz * 2)

    qmod("language_model.model.layers.0.mlp.up_proj", 64, 128, quant["bits"], gs)
    qmod("language_model.model.layers.0.mlp.down_proj", 64, 128, 6, 64)               # per-layer override below
    qmod("language_model.model.embed_tokens", 100, 128, quant["bits"], gs)
    ent["language_model.model.layers.0.input_layernorm.weight"] = ("BF16", [128], 256)
    ent["language_model.model.layers.0.linear_attn.conv1d.weight"] = ("BF16", [32, 4, 1], 256)
    ent["language_model.model.layers.0.linear_attn.A_log"] = ("F32", [8], 32)
    write_safetensors(d, "model.safetensors", ent)
    return d


def test_mlx_affine_4bit_with_per_layer_override(tmp_path):
    q = {"group_size": 64, "bits": 4, "mode": "affine",
         "language_model.model.layers.0.mlp.down_proj": {"group_size": 64, "bits": 6, "mode": "affine"}}
    s = A.measure(tiny_mlx(tmp_path, quant=q))
    # up_proj: 64*128 params, (4 bits + 2*16 bits / 64) = 4.5 bpw ; down_proj: 6 + 0.5 = 6.5 bpw
    expected = 8 * (64 * 128 * 4.5 / 8 + 64 * 128 * 6.5 / 8) / (2 * 64 * 128)
    assert s["bpw_linear"] == pytest.approx(expected, abs=1e-5)
    assert s["details"]["by_group"]["embedding"]["n_params"] == 100 * 128
    assert s["details"]["by_group"]["embedding"]["bpw"] == pytest.approx(4.5, abs=1e-5)
    assert s["n_params_total"] == 2 * 64 * 128 + 100 * 128 + 128 + 32 * 4 + 8
    assert s["details"]["quantization_per_layer_entries"] == 1
    assert "warnings" not in s["details"]


def test_mlx_mxfp4_has_no_biases(tmp_path):
    q = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    d = tmp_path / "mx"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"quantization": q}))
    write_safetensors(d, "model.safetensors", {
        "language_model.model.layers.0.mlp.up_proj.weight": ("U32", [64, 128 * 4 // 32], 64 * 128 // 2),
        "language_model.model.layers.0.mlp.up_proj.scales": ("U8", [64, 128 // 32], 64 * 128 // 32)})
    s = A.measure(d)
    assert s["bpw_linear"] == pytest.approx(4.25, abs=1e-6)  # 4 bits + one 8-bit scale per 32 weights


def test_mlx_config_disagreeing_with_tensors_trusts_tensors(tmp_path):
    q = {"group_size": 64, "bits": 8, "mode": "affine"}  # config says 8 but the tensors are 4-bit
    d = tmp_path / "lie"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"quantization": q}))
    write_safetensors(d, "model.safetensors", {
        "m.layers.0.mlp.up_proj.weight": ("U32", [64, 128 * 4 // 32], 64 * 128 // 2),
        "m.layers.0.mlp.up_proj.scales": ("BF16", [64, 2], 256), "m.layers.0.mlp.up_proj.biases": ("BF16", [64, 2], 256)})
    s = A.measure(d)
    assert s["n_params_total"] == 64 * 128 and s["details"]["warnings"]


def test_mlx_unreconcilable_shapes_raise(tmp_path):
    d = tmp_path / "bad"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"quantization": {"group_size": 64, "bits": 4}}))
    write_safetensors(d, "model.safetensors", {"a.weight": ("U32", [64, 7], 64 * 7 * 4), "a.scales": ("BF16", [64, 2], 256)})
    with pytest.raises(ValueError, match="cannot reconcile"):
        A.measure(d)


def test_mlx_bf16_folder(tmp_path):
    d = tmp_path / "bf"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"text_config": {"num_hidden_layers": 2}}))
    write_safetensors(d, "model.safetensors", {
        "language_model.model.embed_tokens.weight": ("BF16", [10, 8], 160),
        "language_model.model.layers.0.mlp.up_proj.weight": ("BF16", [16, 8], 256),
        "language_model.model.layers.2.mlp.up_proj.weight": ("BF16", [16, 8], 256),   # layer index >= num_hidden_layers: MTP
        "language_model.model.norm.weight": ("BF16", [8], 16)})
    s = A.measure(d)
    assert s["bpw_all"] == 16.0 and s["bpw_linear"] == 16.0
    assert s["details"]["by_group"]["mtp"]["n_params"] == 128


def test_real_4b_mlx_bf16_params_match_gguf_without_mtp():
    d, g = A.MODELS_DIR / "mlx/qwen35-4b-bf16", A.MODELS_DIR / "gguf/qwen35-4b-BF16.gguf"
    if not d.exists() or not g.exists():
        pytest.skip("4B BF16 references not present")
    m, gg = A.measure(d), A.measure(g)
    assert m["n_params_total"] == gg["details"]["n_params_excl_mtp"] == 4205751296
    assert m["bpw_linear"] == gg["bpw_linear"] == 16.0


# ------------------------------------------------------------------------------------ registry
def test_expected_configs_cover_the_grid():
    cs = A.expected_configs()
    by_model = {m: [c for c in cs if c.model == m] for m in ("qwen35-4b", "qwen35-2b", "qwen35-9b")}
    assert [len(by_model[m]) for m in ("qwen35-4b", "qwen35-2b", "qwen35-9b")] == [19, 18, 15]
    ids = {c.config_id for c in cs}
    assert "qwen35-4b/gguf/Q4_K_M" in ids and "qwen35-9b/mlx/4bit-gs64" in ids
    assert "qwen35-9b/gguf/BF16" not in ids and "qwen35-9b/mlx/bf16" not in ids        # 9B BF16 is not a config
    assert "qwen35-4b/mlx/4bit-gs64-fp32head" in ids and "qwen35-2b/mlx/4bit-gs64-fp32head" not in ids
    c = next(c for c in cs if c.config_id == "qwen35-4b/mlx/dwq-4bit-gs32")
    assert c.path.name == "qwen35-4b-dwq-4bit-gs32" and c.manifest_path == A.ARTIFACTS_DIR / "qwen35-4b/mlx-dwq-4bit-gs32.manifest.json"
    ids = {c.config_id for c in cs}
    assert "qwen35-2b/mlx/dwq-4bit-gs32" in ids and "qwen35-9b/mlx/dwq-4bit-gs32" not in ids   # the 9B teacher does not fit
    assert not any(i.endswith("/mlx/dwq-4bit") for i in ids)                                     # the gs64 DWQ left the grid
    assert next(c for c in cs if c.config_id == "qwen35-2b/gguf/IQ4_XS-imat").path.name == "qwen35-2b-IQ4_XS-imat.gguf"


# ------------------------------------------------------------------------------------ manifest
@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(A, "BUILDINFO_DIR", tmp_path / "models/buildinfo")
    monkeypatch.setattr(A, "CALIB_DIR", tmp_path / "models/calib")
    monkeypatch.setattr(A, "ARTIFACTS_DIR", tmp_path / "artifacts")
    (tmp_path / "models/gguf").mkdir(parents=True)
    return tmp_path


def test_manifest_has_every_contract_field(sandbox):
    cfg = A.get_config("qwen35-4b/gguf/Q4_K_M")
    cfg.path = A.MODELS_DIR / "gguf/qwen35-4b-Q4_K_M.gguf"
    tiny_gguf(sandbox / "models/gguf")
    (sandbox / "models/gguf/m.gguf").rename(cfg.path)
    A.write_buildinfo(cfg, command="llama-quantize BF16.gguf Q4_K_M.gguf Q4_K_M", parent=["gguf/qwen35-4b-BF16.gguf"])
    man = A.build_manifest(cfg)
    for k in ("schema", "config_id", "tier", "source", "command", "tools", "files", "calibration", "n_params_total", "bpw_all",
              "bpw_linear", "canary", "created_utc"):
        assert k in man, k
    assert man["schema"] == "artifact/1" and man["tier"] == "core" and man["calibration"] is None
    assert man["source"] == {"hf_repo": "Qwen/Qwen3.5-4B", "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"}
    assert man["command"].startswith("llama-quantize")
    assert set(man["tools"]) == {"llama_cpp_commit", "mlx", "mlx_lm", "converter_env"}
    [f] = man["files"]
    assert f["path"] == "gguf/qwen35-4b-Q4_K_M.gguf" and f["bytes"] == cfg.path.stat().st_size
    assert f["sha256"] == hashlib.sha256(cfg.path.read_bytes()).hexdigest()
    assert man["canary"]["passed"] is None  # not run yet: never a silent pass
    assert "/Users/" not in json.dumps(man)  # no machine- or user-specific paths


def test_manifest_with_calibration_and_canary(sandbox):
    cfg = A.get_config("qwen35-4b/gguf/Q4_K_M-imat")
    tiny_gguf(sandbox / "models/gguf")
    (sandbox / "models/gguf/m.gguf").rename(cfg.path)
    (A.CALIB_DIR).mkdir(parents=True)
    (A.CALIB_DIR / "tulu512.meta.json").write_text(json.dumps({
        "source": "allenai/tulu-3-sft-mixture", "revision": "abc", "parquet": "p.parquet", "n_samples": 512, "seed": 0,
        "text_sha256": "t" * 64, "jsonl_sha256": "j" * 64, "max_tokens_per_sample": 1024}))
    (sandbox / "models/gguf/qwen35-4b-imatrix.dat").write_bytes(b"imatrix")
    A.write_buildinfo(cfg, command="x", calibration="text", imatrix="gguf/qwen35-4b-imatrix.dat")
    cfg.canary_path.write_text(json.dumps({"passed": True, "details": {}}))
    man = A.build_manifest(cfg)
    assert man["calibration"]["sha256"] == "t" * 64 and man["calibration"]["n_samples"] == 512 and man["calibration"]["seed"] == 0
    assert man["calibration"]["imatrix_sha256"] == hashlib.sha256(b"imatrix").hexdigest()
    assert man["canary"]["passed"] is True


def test_fp32head_manifest_points_at_base_files(sandbox):
    cfg = A.get_config("qwen35-4b/mlx/4bit-gs64-fp32head")
    base = {"config_id": "qwen35-4b/mlx/4bit-gs64", "tier": "core", "status": "built", "files": [{"path": "mlx/x/a.safetensors", "bytes": 1, "sha256": "s"}],
            "bpw_all": 4.6, "bpw_linear": 4.5, "details": {"grid_cmd": "g"}, "canary": {"passed": True, "details": {}}}
    m = A.fp32head_manifest(cfg, base)
    assert m["config_id"] == "qwen35-4b/mlx/4bit-gs64-fp32head" and m["tier"] == "sens"
    assert m["files"] == base["files"] and m["bpw_all"] == 4.6
    assert m["details"]["derived_from"] == "qwen35-4b/mlx/4bit-gs64"
    assert m["canary"]["passed"] is None and "patch" in m["canary"]["details"]


def test_not_built_manifest_keeps_reason(sandbox):
    m = A.not_built_manifest(A.get_config("qwen35-9b/mlx/dwq-4bit"), "teacher needs 19.3 GB, limit is 16 GB")
    assert m["status"] == "not_built" and m["reason"].startswith("teacher") and m["files"] == [] and m["bpw_all"] is None


# ------------------------------------------------------------------------------------ calibration
def make_parquet(path: Path, rows: list[dict]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.table({"id": [r["id"] for r in rows], "messages": [r["messages"] for r in rows],
                             "source": [r["source"] for r in rows]}), path)


def conv(i: int, n_chars: int = 20, assistant: bool = True) -> dict:
    m = [{"role": "user", "content": "q" * n_chars}]
    if assistant:
        m.append({"role": "assistant", "content": "a" * n_chars})
    return {"id": f"id{i}", "source": "s1" if i % 2 else "s2", "messages": m}


def test_calibration_selection_is_deterministic_and_filtered(tmp_path, fake_tokenizer):
    rows = [conv(i, n_chars=10 if i % 3 else 400) for i in range(60)] + [conv(100, assistant=False)]
    p = tmp_path / "t.parquet"
    make_parquet(p, rows)
    a, stats = A.render_calibration(p, fake_tokenizer, n=10, seed=0, max_tokens=200)
    b, _ = A.render_calibration(p, fake_tokenizer, n=10, seed=0, max_tokens=200)
    c, _ = A.render_calibration(p, fake_tokenizer, n=10, seed=1, max_tokens=200)
    assert [x["id"] for x in a] == [x["id"] for x in b] and [x["id"] for x in a] != [x["id"] for x in c]
    assert len(a) == 10 and all(x["n_tokens"] <= 200 for x in a) and len({x["id"] for x in a}) == 10
    assert all(x["text"].startswith("user: ") for x in a)  # rendered through the tokenizer's chat template
    assert stats["scanned"] >= 10


def test_calibration_raises_when_too_few_samples(tmp_path, fake_tokenizer):
    p = tmp_path / "t.parquet"
    make_parquet(p, [conv(i) for i in range(5)])
    with pytest.raises(ValueError, match="only 5 usable"):
        A.render_calibration(p, fake_tokenizer, n=10, seed=0, max_tokens=1000)


# --------------------------------------------------------------------------------------- canary
def _resp(content=None, calls=(), finish="stop", strict=True, errors=()):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"function": {"name": n, "arguments": "{}"}} for n in calls]
    return {"choices": [{"message": msg}], "usage": {"completion_tokens": 7},
            "samebits": {"backend_finish": finish, "diagnostics": {"strict_ok": strict, "errors": list(errors)}}}


def test_evaluate_canary_response_rules():
    ok = A.evaluate_canary_response("call_weather", "get_weather", _resp(calls=["get_weather"]))
    assert ok["pass"] and ok["tool_call_as_expected"]
    assert not A.evaluate_canary_response("call_weather", "get_weather", _resp(content="It is sunny")) ["pass"]      # no call
    assert not A.evaluate_canary_response("call_weather", "get_weather", _resp(calls=["run_sql"]))["pass"]          # wrong tool
    assert not A.evaluate_canary_response("call_sql", "run_sql", _resp(calls=["run_sql"], finish="length"))["pass"]  # no stop token
    assert not A.evaluate_canary_response("call_sql", "run_sql", _resp(calls=["run_sql"], strict=False, errors=["x"]))["pass"]
    assert A.evaluate_canary_response("plain_no_tools", None, _resp(content="Tip one"))["pass"]                    # chat: no call needed
    assert not A.evaluate_canary_response("plain_no_tools", None, _resp(content="x", strict=False))["pass"]


def test_evaluate_canary_response_on_real_proxy_output(fake_tokenizer, tmp_path):
    from fastapi.testclient import TestClient

    from samebits.backends.mock import MockBackend
    from samebits.chat import ChatRenderer
    from samebits.fixtures import TOOLS
    from samebits.proxy import ProxyConfig, create_app

    call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nPune\n</parameter>\n</function>\n</tool_call>"
    client = TestClient(create_app(MockBackend(fake_tokenizer, lambda p: call), ChatRenderer(fake_tokenizer),
                                   ProxyConfig(config_id="t/mock")))
    r = client.post("/v1/chat/completions", json={"model": "x", "messages": [{"role": "user", "content": "weather"}], "tools": TOOLS})
    assert A.evaluate_canary_response("call_weather", "get_weather", r.json())["pass"]
    assert not A.evaluate_canary_response("call_sql", "run_sql", r.json())["pass"]


def test_canary_fixtures_exist_in_parity_fixtures():
    from samebits.fixtures import parity_fixtures

    fx = {f["id"]: f for f in parity_fixtures()}
    assert len(A.CANARY_FIXTURES) == 5 and sum(1 for _, t in A.CANARY_FIXTURES if t) == 3
    for fid, tool in A.CANARY_FIXTURES:
        assert fid in fx
        if tool:
            assert tool in {t["function"]["name"] for t in fx[fid]["tools"]}


# --------------------------------------------------------------------------------------- summary
def test_summary_table(sandbox):
    cfgs = A.expected_configs(["qwen35-4b"])[:3]
    A.write_manifest({"status": "built", "files": [{"bytes": 2_500_000_000}], "bpw_all": 4.8, "bpw_linear": 4.6,
                      "canary": {"passed": True, "details": {}}, "details": {}}, cfgs[0].manifest_path)
    A.write_manifest(A.not_built_manifest(cfgs[1], "no memory"), cfgs[1].manifest_path)
    rows = A.summary_rows(cfgs)
    assert [r["status"] for r in rows] == ["built", "not_built", "missing"]
    md = A.render_summary(rows)
    assert "| gguf/BF16 | ref | built | 2.50 | 4.800 | 4.600 | pass |" in md and "no memory" in md and "missing" in md


def test_source_config_is_not_a_grid_config_but_can_get_a_manifest(sandbox):
    assert "qwen35-9b/gguf/BF16" not in {c.config_id for c in A.expected_configs()}
    cfg = A.get_config("qwen35-9b/gguf/BF16")
    assert cfg.tier == "source" and cfg.path.name == "qwen35-9b-BF16.gguf"
    tiny_gguf(sandbox / "models/gguf")
    (sandbox / "models/gguf/m.gguf").rename(cfg.path)
    man = A.build_manifest(cfg)
    assert man["tier"] == "source" and man["canary"]["passed"] is None and "never loaded" in man["canary"]["details"]


def test_dropped_dwq_gs64_is_known_but_not_a_grid_config(sandbox):
    assert [c.config_id for c in A.dropped_configs()] == ["qwen35-4b/mlx/dwq-4bit", "qwen35-2b/mlx/dwq-4bit", "qwen35-9b/mlx/dwq-4bit"]
    cfg = A.get_config("qwen35-2b/mlx/dwq-4bit")
    m = A.not_built_manifest(cfg, "replaced by dwq-4bit-gs32", status="dropped")
    assert m["status"] == "dropped" and m["files"] == [] and m["bpw_all"] is None
    A.write_manifest(m, cfg.manifest_path)
    rows = {r["config_id"]: r for r in A.summary_rows(A.dropped_configs())}
    assert rows["qwen35-2b/mlx/dwq-4bit"]["status"] == "dropped" and "replaced" in rows["qwen35-2b/mlx/dwq-4bit"]["note"]


def test_dwq_gs32_manifest_records_recipe_and_build_stats(sandbox):
    cfg = A.get_config("qwen35-4b/mlx/dwq-4bit-gs32")
    cfg.path = A.MODELS_DIR / "mlx/qwen35-4b-dwq-4bit-gs32"
    cfg.path.mkdir(parents=True)
    (cfg.path / "config.json").write_text(json.dumps({"quantization": {"group_size": 32, "bits": 4, "mode": "affine"}}))
    write_safetensors(cfg.path, "model.safetensors", {
        "m.layers.0.mlp.up_proj.weight": ("U32", [64, 128 * 4 // 32], 64 * 128 // 2),
        "m.layers.0.mlp.up_proj.scales": ("BF16", [64, 4], 512), "m.layers.0.mlp.up_proj.biases": ("BF16", [64, 4], 512)})
    (A.CALIB_DIR).mkdir(parents=True)
    (A.CALIB_DIR / "tulu512.meta.json").write_text(json.dumps({
        "source": "allenai/tulu-3-sft-mixture", "revision": "abc", "parquet": "p.parquet", "n_samples": 512, "seed": 0,
        "text_sha256": "t" * 64, "jsonl_sha256": "j" * 64, "max_tokens_per_sample": 1024}))
    s1, s2 = sandbox / "s1.json", sandbox / "s2.json"
    s1.write_text(json.dumps({"stage": "targets", "ok": True, "mlx_peak_memory_gb": 12.9, "seconds": 600.0}))
    s2.write_text(json.dumps({"stage": "student", "ok": True, "mlx_peak_memory_gb": 12.7, "seconds": 2400.0}))
    A.write_buildinfo(cfg, command="stage1 && stage2", calibration="jsonl", stats=[str(s1), str(s2)])
    man = A.build_manifest(cfg)
    assert man["calibration"]["sha256"] == "j" * 64 and man["calibration"]["format"].startswith("JSONL")
    assert [b["stage"] for b in man["details"]["build_stats"]] == ["targets", "student"]
    assert man["details"]["build_stats"][1]["mlx_peak_memory_gb"] == 12.7
    r = man["details"]["recipe"]
    assert any("top-1024" in d for d in r["departures_from_stock_dwq"]) and any("batch size 1" in d for d in r["departures_from_stock_dwq"])
    assert r["learning_rate"] == 2.5e-7 and "learning_rate" not in r["unchanged_from_stock"] and r["version"] == "v2"
    assert "recipe" not in A.build_manifest(_plain_cfg(sandbox))["details"]


def _plain_cfg(sandbox):
    cfg = A.get_config("qwen35-4b/gguf/Q4_K_M")
    tiny_gguf(sandbox / "models/gguf")
    (sandbox / "models/gguf/m.gguf").rename(cfg.path)
    return cfg


def test_dwq_validation_is_read_from_the_stage2_log(sandbox):
    cfg = A.get_config("qwen35-4b/mlx/dwq-4bit-gs32")
    (A.MODELS_DIR / "logs").mkdir(parents=True)
    (A.MODELS_DIR / "logs/qwen35-4b-mlx-dwq-4bit-gs32.stage2.log").write_text(
        "Validation: it=0, loss=0.053\rloss=0.07: 41%|\rValidation: it=199, loss=0.069\nValidation: it=479, loss=0.061\n"
        "[WARNING] Final validation loss 0.061 is worse than initial validation loss 0.053.\n")
    v = A.dwq_validation(cfg)
    assert [p["it"] for p in v["points"]] == [0, 199, 479] and v["initial"] == 0.053 and v["final"] == 0.061
    assert v["final_worse_than_initial"] is True
    assert A.dwq_validation(A.get_config("qwen35-4b/mlx/4bit-gs32")) is None   # only DWQ configs have it


def test_supersede_build_renames_everything_and_deletes_nothing(sandbox):
    cfg = A.get_config("qwen35-2b/mlx/dwq-4bit-gs32")
    cfg.path = A.MODELS_DIR / "mlx/qwen35-2b-dwq-4bit-gs32"
    cfg.path.mkdir(parents=True)
    (cfg.path / "model.safetensors").write_bytes(b"w")
    A.BUILDINFO_DIR.mkdir(parents=True)
    stem = "qwen35-2b-mlx-dwq-4bit-gs32"
    for ext in (".build.json", ".canary.json", ".stage1.json", ".stage2.json"):
        (A.BUILDINFO_DIR / f"{stem}{ext}").write_text("{}")
    (A.MODELS_DIR / "logs").mkdir()
    (A.MODELS_DIR / "logs" / f"{stem}.stage2.log").write_text("Validation: it=0, loss=0.052\nValidation: it=479, loss=0.060\n")
    (A.MODELS_DIR / "logs" / f"{stem}.stage1.log").write_text("targets")
    A.write_manifest({"status": "built", "config_id": cfg.config_id, "tier": "core", "bpw_all": 5.0, "bpw_linear": 5.0, "canary": {"passed": True},
                      "files": [{"path": "mlx/qwen35-2b-dwq-4bit-gs32/model.safetensors", "bytes": 1, "sha256": "s"}], "details": {}},
                     cfg.manifest_path)
    out = A.supersede_build(cfg, reason="lr too high for batch 1")
    assert out.name == "mlx-dwq-4bit-gs32-v1.manifest.json" and not cfg.manifest_path.exists()
    m = json.loads(out.read_text())
    assert m["status"] == "superseded" and m["tier"] == "dropped" and m["config_id"].endswith("dwq-4bit-gs32-v1")
    assert m["superseded_by"] == "qwen35-2b/mlx/dwq-4bit-gs32" and m["reason"].startswith("lr too high")
    assert m["files"][0]["path"] == "mlx/qwen35-2b-dwq-4bit-gs32-v1-lr1e-6/model.safetensors"
    assert m["details"]["dwq_validation"]["final_worse_than_initial"] is True
    assert (A.MODELS_DIR / "mlx/qwen35-2b-dwq-4bit-gs32-v1-lr1e-6/model.safetensors").exists() and not cfg.path.exists()
    for ext in (".build.json", ".canary.json", ".stage2.json"):
        assert (A.BUILDINFO_DIR / f"{stem}-v1{ext}").exists() and not (A.BUILDINFO_DIR / f"{stem}{ext}").exists()
    assert (A.BUILDINFO_DIR / f"{stem}.stage1.json").exists() and (A.BUILDINFO_DIR / f"{stem}-v1.stage1.json").exists()  # targets are shared: copied
    assert (A.MODELS_DIR / "logs" / f"{stem}-v1.stage2.log").exists() and not (A.MODELS_DIR / "logs" / f"{stem}.stage2.log").exists()
    assert any(r["status"] == "superseded" and r["tier"] == "dropped" for r in A.summary_rows())
    with pytest.raises(ValueError):  # the manifest is gone/superseded: a second call must not silently proceed
        A.supersede_build(cfg, reason="again")
