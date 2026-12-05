#!/usr/bin/env bash
# StateCarry version 2, development run (Decision 19): 60 tasks x the six references, about 2 GPU-hours.
# Mains power, nothing else heavy running, canaries on. From the repository root:
#   caffeinate -i bash dev-statecarry2/batch.sh > dev-statecarry2/logs/batch.log 2>&1
set -u
cd "$(dirname "$0")/.."
LOG=dev-statecarry2/logs
mkdir -p "$LOG"
run() { local name=$1; shift; echo "== $name start $(date '+%F %T')"; "$@" > "$LOG/$name.log" 2>&1; local rc=$?; echo "== $name rc=$rc end $(date '+%F %T')"; return $rc; }
fail() { echo BATCH FAILED; exit "$1"; }
pmset -g batt | grep -q "AC Power" || { echo "not on AC power"; exit 9; }
run run .venv/bin/samebits run configs/statecarry2_dev.yaml || fail 2
run score .venv/bin/samebits score --output-root dev-statecarry2 || fail 3
run verify .venv/bin/samebits verify --deep --output-root dev-statecarry2 || fail 5
# the level rule: exit 0 = a triple is chosen, 4 = it ran and no triple qualifies (the ladder is then revised)
run levels .venv/bin/python -m samebits.bench.statecarry2 levels --output-root dev-statecarry2
rc=$?
[ $rc -eq 0 ] || [ $rc -eq 4 ] || fail $rc
[ $rc -eq 4 ] && echo "NO TRIPLE QUALIFIES: see data/statecarry/statecarry-v2-dev.md"
echo BATCH DONE
