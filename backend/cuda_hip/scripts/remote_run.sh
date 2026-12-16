#!/usr/bin/env bash
# ==============================================================================
# Ephemeral remote VPS runner for backend/cuda_hip/.
# Local /Volumes/nvme2t/project/gpubio is the SOLE source of truth.
# Remote VPS only receives minimal synced sources under /tmp/gpubio_run
# (never persists docs or git history; respects ~50GB disk cap).
#
# Usage:
#   SSH_KEY=/Volumes/nvme2t/project/gpubio/id_ed25519 \
#     bash backend/cuda_hip/scripts/remote_run.sh "<remote shell command>"
# ==============================================================================
set -euo pipefail

VPS_HOST="${VPS_HOST:-root@vps-cleanup.example.com}"
VPS_PORT="${VPS_PORT:-17831}"
SSH_KEY="${SSH_KEY:-/Volumes/nvme2t/project/gpubio/id_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-/tmp/gpubio_run}"

if [ ! -f "$SSH_KEY" ]; then
    echo "[remote_run] ERROR: SSH key not found at $SSH_KEY" >&2
    echo "Copy your temporary VPS key to $SSH_KEY (chmod 600) or set SSH_KEY=..." >&2
    exit 2
fi

SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=10 -p "$VPS_PORT" -i "$SSH_KEY")

if [ "${SYNC_CODE:-0}" = "1" ]; then
    ssh "${SSH_OPTS[@]}" "$VPS_HOST" "mkdir -p $REMOTE_DIR/backend/cuda_hip $REMOTE_DIR/shared_ops"
    rsync -az --delete \
        --exclude 'build/' --exclude '._*' \
        -e "ssh ${SSH_OPTS[*]}" \
        /Volumes/nvme2t/project/gpubio/backend/cuda_hip/ \
        "$VPS_HOST:$REMOTE_DIR/backend/cuda_hip/"
    rsync -az \
        -e "ssh ${SSH_OPTS[*]}" \
        /Volumes/nvme2t/project/gpubio/mac_metal/include/star_mmp_ops.hpp \
        "$VPS_HOST:$REMOTE_DIR/shared_ops/star_mmp_ops.hpp"
fi

if [ $# -gt 0 ]; then
    ssh "${SSH_OPTS[@]}" "$VPS_HOST" "cd $REMOTE_DIR 2>/dev/null || cd /tmp; $*"
fi
