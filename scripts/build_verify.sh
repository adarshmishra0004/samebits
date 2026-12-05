#!/usr/bin/env bash
# Canary + manifest for every built config of one model.
#   scripts/build_verify.sh <model-key> [runtime/quant ...]     default: every config whose files exist
# Canary = 3 tool prompts + 2 chat prompts, greedy, through samebits.proxy (a smoke test, never a comparison).
# Each canary runs in a fresh process so model memory is always released. FORCE=1 re-runs finished canaries.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/build_common.sh"
KEY="${1:?model key}"; shift || true
art() { "$PY" -m samebits.artifacts "$@"; }
LIST=()
for a in "$@"; do LIST+=("$KEY/$a"); done
if [[ ${#LIST[@]} -eq 0 ]]; then
  while IFS=$'\t' read -r cid _tier _path state; do
    [[ "$state" == exists ]] && LIST+=("$cid")
  done < <(art configs --model "$KEY")
fi
for cid in "${LIST[@]}"; do
  need_power 20
  rt="$(cut -d/ -f2 <<<"$cid")"; q="$(cut -d/ -f3 <<<"$cid")"
  [[ "$q" == 4bit-gs64-fp32head ]] && continue
  cf="$MODELS_DIR/buildinfo/$KEY-$rt-$q.canary.json"
  if [[ -n "${FORCE:-}" || ! -s "$cf" ]]; then
    rc=0; run_logged "canary $cid" art canary "$cid" > "$MODELS_DIR/logs/$KEY-$rt-$q.canary.log" 2>&1 || rc=$?
    blog "canary $cid exit=$rc: $(tr '\n' ' ' < "$MODELS_DIR/logs/$KEY-$rt-$q.canary.log" | cut -c1-300)"
  fi
  run_logged "manifest $cid" art manifest "$cid"
done
if [[ "$KEY" == qwen35-4b ]] && [[ -s "$SAMEBITS_ROOT/artifacts/$KEY/mlx-4bit-gs64.manifest.json" ]]; then
  art manifest "$KEY/mlx/4bit-gs64-fp32head"
fi
art summary > /dev/null
blog "build_verify.sh $KEY finished (${#LIST[@]} configs)"
