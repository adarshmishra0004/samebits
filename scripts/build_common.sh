#!/usr/bin/env bash
# Shared helpers for the p1-models build scripts. Source it: `source scripts/build_common.sh`.
#   blog "message"                     append a timestamped line to artifacts/build.log
#   run_logged <label> <cmd> [args..]  log the exact command, run it, log exit code + seconds
#   cmdstr <cmd> [args..]              the command as text, with machine-specific paths replaced by variables
# Every long job should be started as:  caffeinate -i scripts/build_xxx.sh ...  (in the background)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export BUILD_LOG="${BUILD_LOG:-$SAMEBITS_ROOT/artifacts/build.log}"
mkdir -p "$(dirname "$BUILD_LOG")"

# Paths in logs and manifests stay machine-independent (no home-directory names).
san() { sed -e "s|$LLAMA_BIN|\$LLAMA_BIN|g" -e "s|$LLAMA_CPP|\$LLAMA_CPP|g" -e "s|$SAMEBITS_ROOT|\$SAMEBITS_ROOT|g" -e "s|$MODELS_DIR|\$MODELS_DIR|g" -e "s|$HOME|~|g"; }
cmdstr() { printf '%s ' "$@" | san | sed 's/ $//'; }
blog() { printf '%s  %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(printf '%s' "$*" | san)" >> "$BUILD_LOG"; }

run_logged() {
  local label="$1"; shift
  blog "START [$label] $*"
  local t0=$SECONDS rc=0
  "$@" || rc=$?
  blog "END   [$label] rc=$rc elapsed=$((SECONDS - t0))s"
  return $rc
}

# Refuse to start a heavy job when free disk is below N GB (default 60).
need_disk_gb() {
  local need="${1:-60}" free
  free=$(df -g "$MODELS_DIR" | awk 'NR==2 {print $4}')
  if (( free < need )); then blog "ABORT free disk ${free} GB < ${need} GB"; echo "not enough disk: ${free} GB free" >&2; return 1; fi
  blog "disk check ok: ${free} GB free (need ${need})"
}

# Stop launching new jobs when the battery is low and we are not on mains power (a dying battery would
# kill a job half way). Existing files are never touched: every build step writes *.partial and renames.
need_power() {
  local min="${1:-25}" line pct
  line="$(pmset -g batt)"
  if grep -q "Battery Power" <<<"$line"; then
    pct="$(grep -o '[0-9]*%' <<<"$line" | head -1 | tr -d %)"
    blog "power: on battery, ${pct}%"
    if (( pct < min )); then blog "ABORT battery ${pct}% < ${min}% and not on mains"; echo "battery ${pct}% - plug in" >&2; return 1; fi
  fi
}
