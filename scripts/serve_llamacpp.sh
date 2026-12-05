#!/usr/bin/env bash
# Start llama-server with the study's fixed settings.
# Usage: scripts/serve_llamacpp.sh <file.gguf> [port] [ctx]
set -euo pipefail
source "$(dirname "$0")/env.sh"
GGUF="${1:?path to .gguf}"
PORT="${2:-8081}"
CTX="${3:-32768}"
# -np 1        one slot: requests never share a batch, so timings and numerics are clean
# -ngl 999     every layer on the GPU (Metal)
# -fa on       same attention kernel path for every quant
# --no-webui   API only
# --log-verbosity 2   warnings and errors only (0 output, 1 error, 2 warning): the runner keeps this log, so a server
#              that fails leaves its cause behind. It changes no inference setting.
# --load-mode none    read the weights into memory instead of mapping the file. macOS leaves mapped pages out of a
#              process's footprint, so with mmap the peak memory would miss the weights (PREREGISTRATION decision 18).
exec "$LLAMA_BIN/llama-server" -m "$GGUF" --host 127.0.0.1 --port "$PORT" \
  -c "$CTX" -np 1 -ngl 999 -fa on -b 2048 -ub 512 --no-webui --log-verbosity 2 --load-mode none
