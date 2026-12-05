#!/usr/bin/env bash
# Build every MLX config of one model from the pinned HF checkpoint (configs/grid.yaml, mlx 0.32.5 / mlx-lm 0.32.2).
#   scripts/build_mlx.sh <model-key> [quant ...]    default: bf16 8bit 6bit 5bit 4bit-gs64 4bit-gs32 mixed_4_6 mxfp4 3bit-gs64 dwq-4bit-gs32
# Idempotent: existing folders are skipped; each folder is written as *.partial and renamed on success.
# dwq-4bit-gs32 (2B and 4B only; needs the 4bit-gs32 files first) is the two-stage memory-fitting DWQ of PREREGISTRATION Decision 8:
#   stage 1: BF16 teacher alone -> top-1024 logit targets on disk (reused when dwq-targets/<model>/.complete exists);
#   stage 2: the 4bit-gs32 student alone, batch 1, --grad-checkpoint, --learning-rate 2.5e-7 (v2; override with DWQ_LR).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/build_common.sh"
KEY="${1:?model key, e.g. qwen35-4b}"; shift || true
WANT=()
for a in "$@"; do WANT+=("$a"); done
[[ ${#WANT[@]} -eq 0 ]] && WANT=(bf16 8bit 6bit 5bit 4bit-gs64 4bit-gs32 mixed_4_6 mxfp4 3bit-gs64 dwq-4bit-gs32)
HF_NAME="$("$PY" -c "import yaml; print(yaml.safe_load(open('$SAMEBITS_ROOT/configs/models.yaml'))['models']['$KEY']['hf_repo'].split('/')[1])")"
SRC="$HF_DIR/$HF_NAME"
LOGS="$MODELS_DIR/logs"
CALIB_DIR="$MODELS_DIR/calib/tulu512"
art() { "$PY" -m samebits.artifacts "$@"; }
done_dir() { [[ -s "$1/config.json" ]] && ls "$1"/*.safetensors >/dev/null 2>&1; }
mkdir -p "$LOGS"
need_disk_gb 60

build_one() {
  local q="$1" out="$MLX_DIR/$KEY-$1" args cmd c
  done_dir "$out" && return 0
  rm -rf "$out.partial"
  case "$q" in
    bf16)        args=(--dtype bfloat16) ;;
    8bit)        args=(-q --q-bits 8 --q-group-size 64) ;;
    6bit)        args=(-q --q-bits 6 --q-group-size 64) ;;
    5bit)        args=(-q --q-bits 5 --q-group-size 64) ;;
    4bit-gs64)   args=(-q --q-bits 4 --q-group-size 64) ;;
    4bit-gs32)   args=(-q --q-bits 4 --q-group-size 32) ;;
    3bit-gs64)   args=(-q --q-bits 3 --q-group-size 64) ;;
    mixed_4_6)   args=(-q --quant-predicate mixed_4_6) ;;
    mxfp4)       args=(-q --q-mode mxfp4) ;;
    *) echo "unknown mlx quant $q" >&2; return 2 ;;
  esac
  cmd=("$PY" -m mlx_lm convert --hf-path "$SRC" --mlx-path "$out" "${args[@]}")
  run_logged "$KEY mlx $q" /usr/bin/time -l "$PY" -m mlx_lm convert --hf-path "$SRC" --mlx-path "$out.partial" "${args[@]}" > "$LOGS/$KEY-mlx-$q.log" 2>&1
  blog "mlx $KEY $q peak (OS-reported): $(grep -E 'maximum resident set size|peak memory footprint' "$LOGS/$KEY-mlx-$q.log" | awk '{printf "%s %.2f GB; ", $0 ~ /footprint/ ? "footprint" : "max-rss", $1/1e9}')"
  mv "$out.partial" "$out"
  art buildinfo "$KEY/mlx/$q" --command "$(cmdstr "${cmd[@]}")" --parent "hf/$HF_NAME"
}


build_dwq_gs32() {
  local q="dwq-4bit-gs32" out="$MLX_DIR/$KEY-dwq-4bit-gs32" student="$MLX_DIR/$KEY-4bit-gs32"
  local tdir="$MODELS_DIR/dwq-targets/$KEY" s1="$MODELS_DIR/buildinfo/$KEY-mlx-dwq-4bit-gs32.stage1.json" s2="$MODELS_DIR/buildinfo/$KEY-mlx-dwq-4bit-gs32.stage2.json"
  case "$KEY" in qwen35-2b|qwen35-4b) ;; *) echo "dwq-4bit-gs32 is only defined for qwen35-2b and qwen35-4b" >&2; return 2 ;; esac
  done_dir "$out" && return 0
  done_dir "$student" || { echo "student files missing: scripts/build_mlx.sh $KEY 4bit-gs32 first" >&2; return 1; }
  rm -rf "$out.partial"
  mkdir -p "$MODELS_DIR/buildinfo"
  # common flags; the targets do not depend on the student, so stage 1 is the same for any later student
  local common=(--model "$SRC" --data-path "$CALIB_DIR" --num-samples 480 --bits 4 --group-size 32 --batch-size 1)
  local c1=("$PY" -m samebits.artifacts dwq "${common[@]}" --target-dir "$tdir" --targets-only)
  # v2: learning rate 2.5e-7 = stock 1e-6 / 4, the linear scaling rule for batch 1 instead of 4 (v1 used 1e-6 and did not improve; see artifacts/NOTES.md)
  local c2=("$PY" -m samebits.artifacts dwq "${common[@]}" --learning-rate "${DWQ_LR:-2.5e-7}" --grad-checkpoint --quantized-model "$student" --target-dir "$tdir" --mlx-path "$out")
  if [[ ! -f "$tdir/.complete" ]]; then
    rm -rf "$tdir"
    export SAMEBITS_DWQ_STATS="$s1"
    run_logged "$KEY dwq stage 1 (teacher targets)" /usr/bin/time -l "${c1[@]}" > "$LOGS/$KEY-mlx-$q.stage1.log" 2>&1
    unset SAMEBITS_DWQ_STATS
    touch "$tdir/.complete"
    blog "dwq $KEY stage 1: $(cat "$s1" | tr -d '\n') | OS peak footprint: $(grep 'peak memory footprint' "$LOGS/$KEY-mlx-$q.stage1.log" | awk '{printf "%.2f GB", $1/1e9}'); targets on disk: $(du -sh "$tdir" | cut -f1)"
  fi
  local run2=("${c2[@]}"); run2[$((${#run2[@]} - 1))]="$out.partial"
  export SAMEBITS_DWQ_STATS="$s2"
  run_logged "$KEY dwq stage 2 (student, batch 1, grad-checkpoint)" /usr/bin/time -l "${run2[@]}" > "$LOGS/$KEY-mlx-$q.stage2.log" 2>&1
  unset SAMEBITS_DWQ_STATS
  blog "dwq $KEY stage 2: $(cat "$s2" | tr -d '\n') | OS peak footprint: $(grep 'peak memory footprint' "$LOGS/$KEY-mlx-$q.stage2.log" | awk '{printf "%.2f GB", $1/1e9}')"
  blog "dwq $KEY validation lines: $(tr '\r' '\n' < "$LOGS/$KEY-mlx-$q.stage2.log" | grep -E 'Validation' | tr '\n' '|')"
  mv "$out.partial" "$out"
  art buildinfo "$KEY/mlx/$q" --command "$(cmdstr "${c1[@]}") && $(cmdstr "${c2[@]}")" \
    --parent "mlx/$KEY-4bit-gs32" --parent "hf/$HF_NAME" --calibration jsonl --stats "$s1" --stats "$s2" \
    --notes "two-stage DWQ, a memory-fitting adaptation of mlx_lm dwq (departures listed in details.recipe); samebits.artifacts dwq is mlx_lm.quant.dwq with a local-JSONL loader and a stats file"
}

for q in "${WANT[@]}"; do
  need_power 25
  if [[ "$q" == dwq-4bit-gs32 ]]; then build_dwq_gs32; else build_one "$q"; fi
done
blog "build_mlx.sh $KEY finished: ${WANT[*]}"
