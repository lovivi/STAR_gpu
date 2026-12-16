#!/usr/bin/env bash
set -euo pipefail
VPS_HOST="${VPS_HOST:-root@vps-blackwell.example.com}"
VPS_PORT="${VPS_PORT:-21528}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

ssh "${SSH_OPTS[@]}" "$VPS_HOST" 'bash -s' << 'EOF'
export PATH="/usr/local/cuda/bin:$PATH"
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader 2>/dev/null || true
echo "=== TOOLCHAIN ==="
for t in nvcc nsys ncu cmake g++ python3 samtools git rsync; do
    printf "%-10s: %s\n" "$t" "$(which $t 2>/dev/null || echo MISSING)"
done
nvcc --version 2>/dev/null | tail -n 2 || true
g++ --version | head -n 1
echo "=== CPU / MEM / DISK ==="
lscpu | grep -E "Model name|^CPU\(s\):|Thread\(s\) per core|Core\(s\) per socket" || true
free -h
df -h / /tmp
echo "=== CUB / NVCOMP ==="
find /usr/local/cuda* /usr /opt -maxdepth 5 \( -name "device_radix_sort.cuh" -o -name "nvcomp.h" \) 2>/dev/null | head -n 10 || true
EOF
