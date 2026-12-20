#!/bin/bash
# ==============================================================================
# Submits a command to gpu_worker.sh v2.0 and streams/returns its output & rc.
# Supports:
#   submit_gpu_job.sh --status          # Fast check if gpu_worker.sh is alive
#   submit_gpu_job.sh --cancel          # Remotely abort any stuck running job
#   GPU_JOB_TIMEOUT=900 submit_gpu_job.sh <command...>
# ==============================================================================
set -eu
export COPYFILE_DISABLE=1

BRIDGE_DIR="/Volumes/nvme2t/project/gpubio/mac_metal/.gpu_bridge"
mkdir -p "$BRIDGE_DIR"

check_worker_alive() {
    local hb_file="$BRIDGE_DIR/worker.heartbeat"
    if [ ! -f "$hb_file" ]; then
        return 1
    fi
    /usr/bin/python3 - "$hb_file" << 'PYEOF'
import sys, time
try:
    with open(sys.argv[1], "r") as f:
        parts = f.read().strip().split()
    ts = float(parts[0])
    age = time.time() - ts
    sys.exit(0 if age <= 10.0 else 1)
except Exception:
    sys.exit(1)
PYEOF
}

if [ $# -eq 0 ]; then
    echo "Usage: submit_gpu_job.sh [--status | --cancel | <command...>]" >&2
    exit 2
fi

if [ "$1" = "--status" ]; then
    if check_worker_alive; then
        echo "[submit_gpu_job] Worker ALIVE: $(cat "$BRIDGE_DIR/worker.heartbeat")"
        exit 0
    else
        echo "[submit_gpu_job] Worker NOT active (heartbeat missing or >10s old)." >&2
        exit 1
    fi
fi

if [ "$1" = "--cancel" ]; then
    touch "$BRIDGE_DIR/job.cancel"
    for _ in 1 2 3 4 5 6 7 8 9 10; do
        [ ! -f "$BRIDGE_DIR/job.running.sh" ] && break
        sleep 0.3
    done
    echo "[submit_gpu_job] Cancel signal processed."
    exit 0
fi

# Safety guard: prevent accidental interactive lldb without crash-batch quit flags
case "$*" in
    *lldb*)
        case "$*" in
            *"-k quit"*|*"-k 'quit'"*) ;;
            *)
                echo "[submit_gpu_job] Refusing interactive lldb without '-k quit' (prevents worker hang)." >&2
                exit 2
                ;;
        esac
        ;;
esac

# Fail fast in <1s if gpu_worker.sh isn't running, rather than hanging 300s!
if ! check_worker_alive; then
    echo "[submit_gpu_job] ERROR: gpu_worker.sh is not running (or stuck on legacy v1 worker)." >&2
    echo "Run once in Terminal: bash /Volumes/nvme2t/project/gpubio/mac_metal/scripts/gpu_worker.sh" >&2
    exit 125
fi

# If a leftover job is still running, cancel it cleanly before dispatching the new job
if [ -f "$BRIDGE_DIR/job.running.sh" ]; then
    touch "$BRIDGE_DIR/job.cancel"
    for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15; do
        [ ! -f "$BRIDGE_DIR/job.running.sh" ] && break
        sleep 0.3
    done
fi

JOB_ID="$(date +%s)_$$"
JOB_TIMEOUT="${GPU_JOB_TIMEOUT:-900}"
DONE_ID="$BRIDGE_DIR/job.done.$JOB_ID"
LOG_ID="$BRIDGE_DIR/job.log.$JOB_ID"

rm -f "$DONE_ID" "$LOG_ID" "$BRIDGE_DIR/job.done"

# If this client process is interrupted/terminated, automatically cancel the GPU job!
cleanup_on_signal() {
    touch "$BRIDGE_DIR/job.cancel" 2>/dev/null || true
    exit 130
}
trap cleanup_on_signal INT TERM

cat << EOF > "$BRIDGE_DIR/job.tmp.$JOB_ID"
#!/bin/bash
# JOB_ID=$JOB_ID
# TIMEOUT=$JOB_TIMEOUT
export COPYFILE_DISABLE=1
cd /Volumes/nvme2t/project/gpubio/mac_metal
$*
EOF
mv "$BRIDGE_DIR/job.tmp.$JOB_ID" "$BRIDGE_DIR/job.sh"

# Stream log lines incrementally while waiting up to (JOB_TIMEOUT + 30)s
MAX_POLLS=$(( (JOB_TIMEOUT + 30) * 4 ))
polls=0
printed_bytes=0

while [ ! -f "$DONE_ID" ]; do
    if [ -f "$LOG_ID" ]; then
        cur_size=$(wc -c < "$LOG_ID" 2>/dev/null | tr -d ' ' || echo 0)
        if [ "${cur_size:-0}" -gt "$printed_bytes" ]; then
            dd if="$LOG_ID" bs=1 skip="$printed_bytes" count=$((cur_size - printed_bytes)) 2>/dev/null || true
            printed_bytes="$cur_size"
        fi
    fi
    sleep 0.25
    polls=$((polls + 1))
    if [ "$polls" -ge "$MAX_POLLS" ]; then
        echo "[submit_gpu_job] Client poll timeout exceeded; sending remote cancel..." >&2
        touch "$BRIDGE_DIR/job.cancel"
        exit 124
    fi
done

if [ -f "$LOG_ID" ]; then
    cur_size=$(wc -c < "$LOG_ID" 2>/dev/null | tr -d ' ' || echo 0)
    if [ "${cur_size:-0}" -gt "$printed_bytes" ]; then
        dd if="$LOG_ID" bs=1 skip="$printed_bytes" count=$((cur_size - printed_bytes)) 2>/dev/null || true
    fi
fi

rc="$(tr -d ' \n\r' < "$DONE_ID")"
rm -f "$DONE_ID" "$LOG_ID"
exit "${rc:-1}"
