#!/usr/bin/env bash
set -euo pipefail
ROOT="/Volumes/nvme2t/project/gpubio"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=10 -p "${VPS_PORT:-17831}" -i "${SSH_KEY:-$ROOT/id_ed25519}")
ssh "${SSH_OPTS[@]}" "${VPS_HOST:-root@vps-cleanup.example.com}" "rm -rf /tmp/gpubio_run /tmp/star_e2e32_idx_tmp && df -h / | tail -n 1 && ([ ! -d /tmp/gpubio_run ] && echo REMOTE_CLEAN_OK)"
