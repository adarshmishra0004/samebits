#!/usr/bin/env bash
# A cooling duty cycle for a long batch: after at least RUN_MIN minutes of running, freeze the batch for PAUSE_MIN minutes at the
# next cell boundary (scripts/pilot_pause.sh: SIGSTOP/SIGCONT, nothing killed, nothing restarted, caffeinate left running), then
# let it go on. A pause started by hand resets the clock. Ends when the batch ends. Pauses are logged in
# <output root>/health/pauses.jsonl and left out of the times of the report.
#
# Usage: scripts/pilot_duty_cycle.sh [PAUSE_MIN=10] [RUN_MIN=45] [OUTPUT_ROOT=pilot]
set -uo pipefail
PAUSE="${1:-10}"; RUN="${2:-45}"; OUT="${3:-pilot}"
cd "$(dirname "$0")/.."
runner() { pgrep -f "[.]venv/bin/python .venv/bin/samebits run" | head -1; }
stopped() { [ "$(ps -o stat= -p "$(runner)" 2>/dev/null | cut -c1)" = "T" ]; }
echo "$(date -u +%FT%TZ) duty cycle: $PAUSE min frozen after at least $RUN min of running"
while [ -n "$(runner)" ]; do
  while stopped; do sleep 5; done                       # a pause already under way finishes first
  T0="$(date +%s)"
  while [ -n "$(runner)" ] && ! stopped && [ $(( $(date +%s) - T0 )) -lt $((RUN * 60)) ]; do sleep 5; done
  [ -n "$(runner)" ] || break
  stopped && continue                                    # someone else paused it: count again afterwards
  scripts/pilot_pause.sh "$PAUSE" "$OUT"
done
echo "$(date -u +%FT%TZ) the batch ended: duty cycle over"
