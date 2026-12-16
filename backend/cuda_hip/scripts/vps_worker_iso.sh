#!/usr/bin/env bash
# ==============================================================================
# Isolated host-side bridge worker (v4, queue-based, conflict-free).
# Default bridge name: "2" -> backend/cuda_hip/.vps_bridge_2
# Run once in a macOS Terminal tab:
#   caffeinate -i bash /Volumes/nvme2t/project/gpubio/backend/cuda_hip/scripts/vps_worker_iso.sh 2
# ==============================================================================
set -euo pipefail
export COPYFILE_DISABLE=1

NAME="${1:-${VPS_BRIDGE_NAME:-2}}"
ROOT="/Volumes/nvme2t/project/gpubio"
BRIDGE="$ROOT/backend/cuda_hip/.vps_bridge_${NAME}"
QUEUE="$BRIDGE/queue"
mkdir -p "$QUEUE"

# Prevent two workers from watching the same bridge name
LOCKDIR="$BRIDGE/worker.lock"
if ! mkdir "$LOCKDIR" 2>/dev/null; then
    OLD_PID="$(cat "$BRIDGE/worker.pid" 2>/dev/null || true)"
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo "[vps_worker_iso:$NAME] Already running (PID=$OLD_PID) on $BRIDGE" >&2
        exit 1
    fi
    rm -rf "$LOCKDIR"
    mkdir "$LOCKDIR"
fi
trap 'rm -rf "$LOCKDIR" "$BRIDGE/job.running.sh"' EXIT

rm -f "$BRIDGE/job.running.sh"
echo "$$" > "$BRIDGE/worker.pid"
echo "[vps_worker_iso:$NAME] Started v4 PID=$$ watching $BRIDGE (Ctrl+C to stop)"

while true; do
    date +%s > "$BRIDGE/worker.heartbeat"
    NEXT_JOB="$(ls -1 "$QUEUE"/*.sh 2>/dev/null | head -n 1 || true)"
    if [ -n "$NEXT_JOB" ] && [ -f "$NEXT_JOB" ]; then
        mv "$NEXT_JOB" "$BRIDGE/job.running.sh"
        JOB_ID="$(awk -F= '/^# JOB_ID=/{print $2; exit}' "$BRIDGE/job.running.sh" 2>/dev/null || true)"
        JOB_ID="${JOB_ID:-default}"
        TIMEOUT="$(awk -F= '/^# TIMEOUT=/{print $2; exit}' "$BRIDGE/job.running.sh" 2>/dev/null || true)"
        TIMEOUT="${TIMEOUT:-900}"
        LOG_FILE="$BRIDGE/job.log.$JOB_ID"
        DONE_FILE="$BRIDGE/job.done.$JOB_ID"
        CANCEL_FILE="$BRIDGE/job.cancel.$JOB_ID"
        rm -f "$CANCEL_FILE"
        echo "[vps_worker_iso:$NAME] Running job $JOB_ID (timeout=${TIMEOUT}s) ..."

        set +e
        /usr/bin/python3 - "$BRIDGE/job.running.sh" "$LOG_FILE" "$CANCEL_FILE" "$BRIDGE/worker.heartbeat" "$TIMEOUT" << 'PYEOF'
import os, signal, subprocess, sys, time
script, log_path, cancel_path, hb_path = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
try:
    timeout_s = int(sys.argv[5])
except Exception:
    timeout_s = 900
t0 = time.time()
with open(log_path, "wb") as lf:
    p = subprocess.Popen(["/bin/bash", script], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    rc = None
    while True:
        with open(hb_path, "w") as hf:
            hf.write(str(int(time.time())) + "\n")
        rc = p.poll()
        if rc is not None:
            break
        if os.path.exists(cancel_path) or (time.time() - t0 > timeout_s):
            try:
                os.killpg(p.pid, signal.SIGTERM)
                time.sleep(0.5)
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
            rc = 124 if not os.path.exists(cancel_path) else 130
            break
        time.sleep(0.4)
sys.exit(rc if rc is not None else 1)
PYEOF
        rc=$?
        set -e
        cp "$LOG_FILE" "$BRIDGE/job.log" 2>/dev/null || true
        echo "$rc" > "$DONE_FILE"
        echo "$rc" > "$BRIDGE/job.done"
        rm -f "$BRIDGE/job.running.sh" "$CANCEL_FILE"
        echo "[vps_worker_iso:$NAME] Finished job $JOB_ID rc=$rc"
    fi
    sleep 0.4
done
