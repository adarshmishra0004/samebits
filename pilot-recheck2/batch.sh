#!/usr/bin/env bash
# caffeinate -i bash pilot-recheck2/batch.sh
set -u
cd "$(dirname "$0")/.."
LOG=pilot-recheck2/logs
run() { local name=$1; shift; echo "== $name start $(date '+%F %T')"; "$@" > "$LOG/$name.log" 2>&1; local rc=$?; echo "== $name rc=$rc end $(date '+%F %T')"; return $rc; }
pmset -g batt | grep -q "AC Power" || { echo "not on AC power"; exit 9; }
# every call of the first re-check, replayed on the server without mmap: the tokens must be identical
run replay .venv/bin/samebits replay --sample 100000 --seed 0 --output-root pilot-recheck
run rerun env SAMEBITS_SIM=gemini SAMEBITS_API_PHASE=pilot .venv/bin/samebits run pilot-recheck2/spec.yaml || { echo BATCH FAILED; exit 2; }
run score .venv/bin/samebits score --output-root pilot-recheck2
run verify .venv/bin/samebits verify --deep --output-root pilot-recheck2
run spend .venv/bin/python -m samebits.gemini spend
echo BATCH DONE
