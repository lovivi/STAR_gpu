#!/usr/bin/env bash
# ==============================================================================
# Submit a local command to the host-side vps_worker.sh v3.
# Runs entirely via local filesystem bridge (.vps_bridge/), zero network sandbox.
# ==============================================================================
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
BRIDGE="$ROOT/backend/cuda_hip/.vps_bridge"
mkdir -p "$BRIDGE"

JOB_ID="$(date +%s)_$$"
TIMEOUT="${VPS_JOB_TIMEOUT:-900}"
DONE_FILE="$BRIDGE/job.done.$JOB_ID"
LOG_FILE="$BRIDGE/job.log.$JOB_ID"

rm -f "$DONE_FILE" "$LOG_FILE"

cat << EOF > "$BRIDGE/job.tmp.$JOB_ID"
#!/usr/bin/env bash
# JOB_ID=$JOB_ID
# TIMEOUT=$TIMEOUT
set -euo pipefail
export COPYFILE_DISABLE=1
cd "$ROOT"
$*
EOF
mv "$BRIDGE/job.tmp.$JOB_ID" "$BRIDGE/job.sh"

max_polls=$(( TIMEOUT * 2 ))
polls=0
while [ ! -f "$DONE_FILE" ]; do
    sleep 0.5
    polls=$((polls + 1))
    if [ "$polls" -ge "$max_polls" ]; then
        echo "[submit_vps_job] Timeout after ${TIMEOUT}s" >&2
        touch "$BRIDGE/job.cancel"
        [ -f "$LOG_FILE" ] && tail -n 80 "$LOG_FILE" >&2
        exit 124
    fi
done

rc="$(tr -d ' \n\r' < "$DONE_FILE")"
if [ -f "$LOG_FILE" ]; then
    cat "$LOG_FILE"
fi
rm -f "$DONE_FILE" "$LOG_FILE"
exit "${rc:-1}"
