#!/usr/bin/env bash
set -euo pipefail
ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@amd-hip.example.com}"
VPS_PORT="${VPS_PORT:-22}"
SSH_KEY="${SSH_KEY:-$ROOT/id_ed25519}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=10 -p "$VPS_PORT" -i "$SSH_KEY")

ssh "${SSH_OPTS[@]}" "$VPS_HOST" bash -s << 'REMOTE_EOF'
echo "=== AMD GPU ==="
rocm-smi --showproductname --showmeminfo vram 2>/dev/null || true
rocminfo 2>/dev/null | grep -E "Name:|Marketing Name:|Wavefront Size:" | head -n 16 || true
echo "=== HIP / ROCm ==="
export PATH="/opt/rocm/bin:$PATH"
hipcc --version 2>/dev/null || echo "no hipcc"
ls -d /opt/rocm* 2>/dev/null || true
echo "=== CPU / RAM / DISK ==="
nproc
free -h | head -n 2
df -h / /tmp
echo "=== TOOLS ==="
g++ --version | head -n 1 || echo "no g++"
cmake --version | head -n 1 || echo "no cmake"
rsync --version | head -n 1 || echo "no rsync"
tar --version | head -n 1 || echo "no tar"
python3 --version || echo "no python3"
REMOTE_EOF
