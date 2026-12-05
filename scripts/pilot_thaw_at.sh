#!/usr/bin/env bash
# Keep a paused pilot frozen until a given time, then thaw it. Used to EXTEND a pause started by pilot_pause.sh:
# stop that script (the processes stay frozen; only its timer dies), then run this with the new end time.
#
# Usage: scripts/pilot_thaw_at.sh END_EPOCH_SECONDS [OUTPUT_ROOT=pilot]
set -uo pipefail
END="${1:?end time as epoch seconds}"
OUT="${2:-pilot}"
cd "$(dirname "$0")/.."
LOG="$OUT/health/pauses.jsonl"
REC="$(tail -1 "$LOG")"
case "$REC" in *'"pids"'*) ;; *) echo "the last pause record has no frozen pids: nothing to thaw" >&2; exit 2;; esac
PIDS="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["pids"])' "$REC")"
START="$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["start"])' "$REC")"
RUNNER="${PIDS%% *}"
echo "$(date -u +%FT%TZ) holding $PIDS frozen until epoch $END ($(date -r "$END" '+%H:%M %Z'))"
while [ "$(date +%s)" -lt "$END" ]; do sleep 5; done
for p in $PIDS; do [ "$p" = "$RUNNER" ] || kill -CONT "$p" 2>/dev/null; done
kill -CONT "$RUNNER" 2>/dev/null
NOW="$(python3 -c 'import time; print(time.time())')"
echo "{\"end\": $NOW, \"start\": $START, \"extended_until\": $END}" >> "$LOG"
echo "$(date -u +%FT%TZ) resumed"
