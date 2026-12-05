#!/usr/bin/env bash
# Build every GGUF config of one model from its BF16 GGUF (configs/grid.yaml, llama.cpp 1715275).
#   scripts/build_gguf.sh <model-key> [quant ...]      default: every quant in grid order
# Idempotent: existing outputs are skipped; each output is written as *.partial and renamed on success.
# Env: IMATRIX_NGL (default 999) = layers offloaded to the GPU for llama-imatrix.
# (macOS bash 3.2: no mapfile, and empty arrays need the ${a[@]+"${a[@]}"} form under set -u.)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/build_common.sh"
KEY="${1:?model key, e.g. qwen35-4b}"; shift || true
WANT=()
for a in "$@"; do WANT+=("$a"); done
[[ ${#WANT[@]} -eq 0 ]] && WANT=(BF16 Q8_0 Q6_K Q5_K_M Q4_K_M Q4_K_M-imat IQ4_XS-imat Q3_K_M-imat)
HF_NAME="$("$PY" -c "import yaml; print(yaml.safe_load(open('$SAMEBITS_ROOT/configs/models.yaml'))['models']['$KEY']['hf_repo'].split('/')[1])")"
SRC="$HF_DIR/$HF_NAME"
BF16="$GGUF_DIR/$KEY-BF16.gguf"
CALIB_TXT="$MODELS_DIR/calib/tulu512.txt"
IMAT="$GGUF_DIR/$KEY-imatrix.dat"
IMATRIX_NGL="${IMATRIX_NGL:-999}"
LOGS="$MODELS_DIR/logs"
art() { "$PY" -m samebits.artifacts "$@"; }
done_file() { [[ -s "$1" ]]; }
# swap FROM TO args...  ->  prints the args NUL-free, one per line, with FROM replaced by TO (paths have no newlines)
swap() { local from="$1" to="$2" a; shift 2; for a in "$@"; do if [[ "$a" == "$from" ]]; then printf '%s\n' "$to"; else printf '%s\n' "$a"; fi; done; }
to_array_run() { RUN=(); local l; while IFS= read -r l; do RUN+=("$l"); done; }

mkdir -p "$LOGS"
need_disk_gb 60

build_bf16() {
  done_file "$BF16" && return 0
  local cmd=("$PY_CONVERT" "$LLAMA_CPP/convert_hf_to_gguf.py" "$SRC" --outtype bf16 --outfile "$BF16")
  to_array_run < <(swap "$BF16" "$BF16.partial" "${cmd[@]}")
  run_logged "$KEY gguf BF16" "${RUN[@]}" > "$LOGS/$KEY-gguf-BF16.log" 2>&1
  mv "$BF16.partial" "$BF16"
  art buildinfo "$KEY/gguf/BF16" --command "$(cmdstr "${cmd[@]}")" --parent "hf/$HF_NAME" \
    --notes "converter env .venv-convert (transformers 4.57 pin); the file keeps the Qwen3.5 MTP (nextn) layer"
}

build_imatrix() {
  done_file "$IMAT" && return 0
  done_file "$CALIB_TXT" || { echo "calibration text missing: python -m samebits.artifacts calibration" >&2; return 1; }
  local cmd=("$LLAMA_BIN/llama-imatrix" -m "$BF16" -f "$CALIB_TXT" -o "$IMAT" --output-format dat --parse-special -c 512 -ngl "$IMATRIX_NGL" --no-ppl)
  to_array_run < <(swap "$IMAT" "$IMAT.partial" "${cmd[@]}")
  run_logged "$KEY imatrix (ngl=$IMATRIX_NGL)" "${RUN[@]}" > "$LOGS/$KEY-imatrix.log" 2>&1
  mv "$IMAT.partial" "$IMAT"
  cmdstr "${cmd[@]}" > "$IMAT.cmd.txt"
  blog "imatrix $KEY done, sha256 $(shasum -a 256 "$IMAT" | cut -d' ' -f1): $(cat "$IMAT.cmd.txt")"
}

build_quant() {
  local q="$1" type="${1%-imat}" out="$GGUF_DIR/$KEY-$1.gguf" cmd c
  done_file "$out" && return 0
  if [[ "$q" == *-imat ]]; then
    build_imatrix
    cmd=("$LLAMA_BIN/llama-quantize" --imatrix "$IMAT" "$BF16" "$out" "$type")
  else
    cmd=("$LLAMA_BIN/llama-quantize" "$BF16" "$out" "$type")
  fi
  to_array_run < <(swap "$out" "$out.partial" "${cmd[@]}")
  run_logged "$KEY gguf $q" "${RUN[@]}" > "$LOGS/$KEY-gguf-$q.log" 2>&1
  mv "$out.partial" "$out"
  c="$(cmdstr "${cmd[@]}")"
  if [[ "$q" == *-imat ]]; then
    c="$(cat "$IMAT.cmd.txt") && $c"
    art buildinfo "$KEY/gguf/$q" --command "$c" --parent "gguf/$KEY-BF16.gguf" --calibration text --imatrix "gguf/$KEY-imatrix.dat"
  else
    art buildinfo "$KEY/gguf/$q" --command "$c" --parent "gguf/$KEY-BF16.gguf"
  fi
}

for q in "${WANT[@]}"; do
  need_power 25
  if [[ "$q" == BF16 ]]; then build_bf16; else build_quant "$q"; fi
done
blog "build_gguf.sh $KEY finished: ${WANT[*]}"
