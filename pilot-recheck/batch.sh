#!/usr/bin/env bash
# Part D re-validation on the GPU, one batch: caffeinate -i bash pilot-recheck/batch.sh
set -u
cd "$(dirname "$0")/.."
LOG=pilot-recheck/logs
mkdir -p "$LOG"
run() { local name=$1; shift; echo "== $name start $(date '+%F %T')"; "$@" > "$LOG/$name.log" 2>&1; local rc=$?; echo "== $name rc=$rc end $(date '+%F %T')"; return $rc; }
pmset -g batt | grep -q "AC Power" || { echo "not on AC power"; exit 9; }
run xruntime .venv/bin/python scripts/xruntime_sampler.py || exit 1
run rerun env SAMEBITS_SIM=gemini SAMEBITS_API_PHASE=pilot .venv/bin/samebits run pilot-recheck/spec.yaml || exit 2
run score .venv/bin/samebits score --output-root pilot-recheck || exit 3
run verify .venv/bin/samebits verify --deep --output-root pilot-recheck
run replay .venv/bin/samebits replay --sample 100000 --seed 0 --output-root pilot-recheck
run agreement .venv/bin/python -m samebits.bench.agreement --output-root pilot-recheck
run ctx .venv/bin/samebits ctx-report --output-root pilot-recheck
run spend .venv/bin/python -m samebits.gemini spend
