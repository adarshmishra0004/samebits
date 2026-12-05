#!/usr/bin/env bash
# Runtime-parity check for one model: the llama.cpp reference file against the MLX reference folder, one after the other
# (both copies do not fit in memory together).
#
# Usage: scripts/run_parity.sh MODEL [GGUF_QUANT MLX_QUANT]
#   scripts/run_parity.sh qwen35-4b                  # BF16 vs bf16 (the default)
#   scripts/run_parity.sh qwen35-2b                  # BF16 vs bf16
#   scripts/run_parity.sh qwen35-9b                  # Q8_0 vs 8bit: the 9B's references (BF16 does not fit in 24 GB)
#   scripts/run_parity.sh qwen35-9b Q8_0 8bit        # the same, spelled out
# Outputs, in results/parity/: MODEL-gguf-<GGUF_QUANT>.jsonl, MODEL-mlx-<MLX_QUANT>.jsonl, MODEL-parity-report.{md,json}
# (the 4B files keep their Week 1 names: qwen35-4b-gguf-BF16.jsonl, qwen35-4b-mlx-bf16.jsonl, qwen35-4b-parity-report.md).
set -euo pipefail
source "$(dirname "$0")/env.sh"
KEY="${1:-qwen35-4b}"
case "$KEY" in
  qwen35-9b) DEFAULT_G=Q8_0; DEFAULT_M=8bit ;;     # the 9B's references are the 8-bit files
  *)         DEFAULT_G=BF16; DEFAULT_M=bf16 ;;
esac
GQ="${2:-$DEFAULT_G}"
MQ="${3:-$DEFAULT_M}"
HF_NAME="$("$PY" -c "import yaml,sys; print(yaml.safe_load(open('$SAMEBITS_ROOT/configs/models.yaml'))['models']['$KEY']['hf_repo'].split('/')[1])")"
TOK="$HF_DIR/$HF_NAME"
GGUF="$GGUF_DIR/$KEY-$GQ.gguf"
MLX="$MLX_DIR/$KEY-$MQ"
OUT="$SAMEBITS_ROOT/results/parity"
mkdir -p "$OUT"
PORT=8081
[ -f "$GGUF" ] || { echo "missing $GGUF" >&2; exit 2; }
[ -d "$MLX" ] || { echo "missing $MLX" >&2; exit 2; }

echo "== llama.cpp $GQ ($KEY)"
"$SAMEBITS_ROOT/scripts/serve_llamacpp.sh" "$GGUF" "$PORT" 16384 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
"$PY" -m samebits.parity collect --backend llamacpp --llama-url "http://127.0.0.1:$PORT" \
  --tokenizer "$TOK" --label "$KEY/gguf/$GQ" --out "$OUT/$KEY-gguf-$GQ.jsonl"
kill $SERVER; wait $SERVER 2>/dev/null || true; trap - EXIT

echo "== MLX $MQ ($KEY)"
"$PY" -m samebits.parity collect --backend mlx --mlx-model "$MLX" \
  --tokenizer "$TOK" --label "$KEY/mlx/$MQ" --out "$OUT/$KEY-mlx-$MQ.jsonl"

echo "== compare"
"$PY" -m samebits.parity compare "$OUT/$KEY-gguf-$GQ.jsonl" "$OUT/$KEY-mlx-$MQ.jsonl" \
  --report "$OUT/$KEY-parity-report.md"
