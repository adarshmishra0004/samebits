#!/usr/bin/env bash
# Pause a running `samebits run` at the next CELL BOUNDARY (right after a run closes), then resume it, losing no work.
# The runner and every process under it (llama-server, the proxy, the adapter) are frozen with SIGSTOP and thawed with SIGCONT;
# nothing is killed and no cell is restarted. `caffeinate` is left running so the Mac does not sleep. Freezing between cells,
# never inside one, means no model call or Gemini request is in flight (a stopped HTTP request to the API could be dropped), and no
# timing of any run is disturbed. The pause is logged in <output root>/health/pauses.jsonl; samebits.pilotreport leaves it out of the times.
#
# Usage: scripts/pilot_pause.sh [MINUTES=10] [OUTPUT_ROOT=pilot]
set -uo pipefail
MIN="${1:-10}"
OUT="${2:-pilot}"
cd "$(dirname "$0")/.."
LEDGER="$OUT/LEDGER.md"
LOG="$OUT/health/pauses.jsonl"
mkdir -p "$OUT/health"
RUNNER="$(pgrep -f "[.]venv/bin/python .venv/bin/samebits run" | head -1)"
[ -n "$RUNNER" ] || { echo "no running samebits batch found" >&2; exit 2; }

descendants() {   # pids of every process under $1, oldest first, caffeinate left out
  local kids k
  kids="$(pgrep -P "$1" 2>/dev/null)"
  for k in $kids; do
    [ "$(ps -o comm= -p "$k" 2>/dev/null | xargs basename 2>/dev/null)" = "caffeinate" ] && continue
    echo "$k"; descendants "$k"
  done
}

N0="$(grep -c '^| 20' "$LEDGER" 2>/dev/null || echo 0)"
echo "waiting for the current run to close (ledger lines: $N0); runner pid $RUNNER"
while [ "$(grep -c '^| 20' "$LEDGER" 2>/dev/null || echo 0)" -le "$N0" ]; do
  kill -0 "$RUNNER" 2>/dev/null || { echo "the batch ended before a pause point"; exit 0; }
  sleep 0.3
done
AFTER="$(grep '^| 20' "$LEDGER" | tail -1 | cut -d'|' -f2 | xargs)"
kill -STOP "$RUNNER"                     # the parent first: it can start nothing new
PIDS="$RUNNER"
for _ in 1 2 3; do                       # then everything under it, until the set stops growing
  for p in $(descendants "$RUNNER"); do kill -STOP "$p" 2>/dev/null; case " $PIDS " in *" $p "*) ;; *) PIDS="$PIDS $p";; esac; done
done
START="$(python3 -c 'import time; print(time.time())')"
echo "{\"start\": $START, \"reason\": \"pilot_pause.sh: the user asked for a cooling pause\", \"after_run\": \"$AFTER\", \"minutes\": $MIN, \"pids\": \"$PIDS\"}" >> "$LOG"
echo "$(date -u +%FT%TZ) paused after $AFTER: $PIDS; resuming in $MIN min"
sleep $((MIN * 60))
for p in $PIDS; do [ "$p" = "$RUNNER" ] || kill -CONT "$p" 2>/dev/null; done    # the children first,
kill -CONT "$RUNNER" 2>/dev/null                                                  # then the runner
END="$(python3 -c 'import time; print(time.time())')"
echo "{\"end\": $END, \"start\": $START}" >> "$LOG"
echo "$(date -u +%FT%TZ) resumed"
