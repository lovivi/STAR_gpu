#!/usr/bin/env bash
# ==============================================================================
# Submit a command to an isolated host-side vps_worker_iso.sh bridge.
# Default bridge name: "2" -> backend/cuda_hip/.vps_bridge_2
# Usage:
#   VPS_BRIDGE_NAME=2 bash backend/cuda_hip/scripts/submit_vps_job_iso.sh <cmd...>
# ==============================================================================
set -euo pipefail
export COPYFILE_DISABLE=1

NAME="${VPS_BRIDGE_NAME:-2}"
ROOT="/Volumes/nvme2t/project/gpubio"
BRIDGE="$ROOT/backend/cuda_hip/.vps_bridge_${NAME}"
QUEUE="$BRIDGE/queue"
mkdir -p "$QUEUE"

# Fail fast if worker heartbeat is missing or stale (>15s)
NOW="$(date +%s)"
HB="$(tr -d ' \n\r' < "$BRIDGE/worker.heartbeat" 2>/dev/null || echo 0)"
if [ "$((NOW - HB))" -gt 15 ]; then
    echo "[submit_vps_job_iso:$NAME] Worker is not running (heartbeat age=$((NOW - HB))s)." >&2
    echo "Start it in a macOS Terminal tab:" >&2
    echo "  caffeinate -i bash $ROOT/backend/cuda_hip/scripts/vps_worker_iso.sh $NAME" >&2
    exit 2
fi

JOB_ID="$(date +%s)_$$"
TIMEOUT="${VPS_JOB_TIMEOUT:-900}"
DONE_FILE="$BRIDGE/job.done.$JOB_ID"
LOG_FILE="$BRIDGE/job.log.$JOB_ID"
CANCEL_FILE="$BRIDGE/job.cancel.$JOB_ID"

rm -f "$DONE_FILE" "$LOG_FILE" "$CANCEL_FILE"

TMP_FILE="$QUEUE/.tmp.$JOB_ID"
cat << EOF > "$TMP_FILE"
#!/usr/bin/env bash
# JOB_ID=$JOB_ID
# TIMEOUT=$TIMEOUT
set -euo pipefail
export COPYFILE_DISABLE=1
cd "$ROOT"
$*
EOF
mv "$TMP_FILE" "$QUEUE/${JOB_ID}.sh"

max_polls=$(( TIMEOUT * 2 ))
polls=0
while [ ! -f "$DONE_FILE" ]; do
    sleep 0.5
    polls=$((polls + 1))
    if [ "$polls" -ge "$max_polls" ]; then
        echo "[submit_vps_job_iso:$NAME] Timeout after ${TIMEOUT}s" >&2
        touch "$CANCEL_FILE"
        [ -f "$LOG_FILE" ] && tail -n 80 "$LOG_FILE" >&2
        exit 124
    fi
done

rc="$(tr -d ' \n\r' < "$DONE_FILE")"
if [ -f "$LOG_FILE" ]; then
    cat "$LOG_FILE"
fi
rm -f "$DONE_FILE" "$LOG_FILE" "$CANCEL_FILE"
exit "${rc:-1}"
