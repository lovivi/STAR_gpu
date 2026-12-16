#!/usr/bin/env bash
# ==============================================================================
# Host-side bridge worker v3.1 with setsid pgid watchdog & remote job.cancel.
# Run once in a macOS Terminal tab:
#   caffeinate -i bash /Volumes/nvme2t/project/gpubio/backend/cuda_hip/scripts/vps_worker.sh
# ==============================================================================
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
BRIDGE="$ROOT/backend/cuda_hip/.vps_bridge"
mkdir -p "$BRIDGE"
rm -f "$BRIDGE/job.running.sh" "$BRIDGE/job.cancel" "$BRIDGE/job.sh"
echo "$$" > "$BRIDGE/worker.pid"
echo "[vps_worker] Started v3.1 PID=$$ watching $BRIDGE (Ctrl+C to stop)"

while true; do
    date +%s > "$BRIDGE/worker.heartbeat"
    if [ -f "$BRIDGE/job.sh" ]; then
        mv "$BRIDGE/job.sh" "$BRIDGE/job.running.sh"
        rm -f "$BRIDGE/job.cancel"
        JOB_ID="$(awk -F= '/^# JOB_ID=/{print $2; exit}' "$BRIDGE/job.running.sh" 2>/dev/null || true)"
        JOB_ID="${JOB_ID:-default}"
        TIMEOUT="$(awk -F= '/^# TIMEOUT=/{print $2; exit}' "$BRIDGE/job.running.sh" 2>/dev/null || true)"
        TIMEOUT="${TIMEOUT:-900}"
        LOG_FILE="$BRIDGE/job.log.$JOB_ID"
        DONE_FILE="$BRIDGE/job.done.$JOB_ID"
        echo "[vps_worker] Running job $JOB_ID (timeout=${TIMEOUT}s) ..."

        set +e
        /usr/bin/python3 - "$BRIDGE/job.running.sh" "$LOG_FILE" "$BRIDGE/job.cancel" "$BRIDGE/worker.heartbeat" "$TIMEOUT" << 'PYEOF'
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
        rm -f "$BRIDGE/job.running.sh" "$BRIDGE/job.cancel"
        echo "[vps_worker] Finished job $JOB_ID rc=$rc"
    fi
    sleep 0.4
done
