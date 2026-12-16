#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@vps-cleanup.example.com}"
VPS_PORT="${VPS_PORT:-17831}"
SSH_KEY="${SSH_KEY:-$ROOT/id_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-/tmp/gpubio_run}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=10 -p "$VPS_PORT" -i "$SSH_KEY")

echo "[1/4] Ensuring clean upstream STAR 2.7.11b (b1edc12) source on VPS..."
HAS_STAR=$(ssh "${SSH_OPTS[@]}" "$VPS_HOST" "[ -f $REMOTE_DIR/STAR_cpu ] && [ -f $REMOTE_DIR/libstar_core.a ] && echo 1 || echo 0")
if [ "$HAS_STAR" = "0" ]; then
    ssh "${SSH_OPTS[@]}" "$VPS_HOST" "mkdir -p $REMOTE_DIR/star_vanilla"
    git -C "$ROOT/third_party/STAR" archive b1edc12 source | ssh "${SSH_OPTS[@]}" "$VPS_HOST" "tar -xf - -C $REMOTE_DIR/star_vanilla"
    ssh "${SSH_OPTS[@]}" "$VPS_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'REMOTE_STAR_EOF'
set -euo pipefail
cd "$REMOTE_DIR/star_vanilla/source"
python3 - << 'PYEOF'
data = open("parametersDefault", "rb").read()
with open("parametersDefault.xxd", "w") as f:
    f.write("unsigned char parametersDefault[] = {\n")
    for i in range(0, len(data), 12):
        f.write("  " + ", ".join(f"0x{b:02x}" for b in data[i:i+12]) + ",\n")
    f.write("};\nunsigned int parametersDefault_len = " + str(len(data)) + ";\n")
PYEOF
make -j64 STAR
cp STAR "$REMOTE_DIR/STAR_cpu"
for f in GlobalVariables.cpp Parameters_openReadsFiles.cpp Parameters_closeReadsFiles.cpp \
         ReadAlign_calcCIGAR.cpp ChimericSegment.cpp ChimericAlign.cpp Transcriptome_alignExonOverlap.cpp; do
    g++ -O3 -std=c++11 -fopenmp -c "$f" -o "${f%.cpp}.o" &
done
wait
OBJS=(opal/opal.o)
for o in *.o; do
    case "$o" in STAR.o|serviceFuns.o) continue ;; esac
    OBJS+=("$o")
done
rm -f "$REMOTE_DIR/libstar_core.a"
ar rcs "$REMOTE_DIR/libstar_core.a" "${OBJS[@]}"
echo "STAR_VANILLA_BUILT_OK"
REMOTE_STAR_EOF
else
    echo "      (cached STAR_cpu + libstar_core.a already present; ensuring opal/opal.o)"
    ssh "${SSH_OPTS[@]}" "$VPS_HOST" "ar rcs $REMOTE_DIR/libstar_core.a $REMOTE_DIR/star_vanilla/source/opal/opal.o"
fi

echo "[2/4] Syncing backend/cuda_hip/ to VPS..."
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "mkdir -p $REMOTE_DIR/backend/cuda_hip"
rsync -az --delete \
    --exclude 'build/' --exclude '.vps_bridge/' --exclude '._*' \
    -e "ssh ${SSH_OPTS[*]}" \
    "$ROOT/backend/cuda_hip/" \
    "$VPS_HOST:$REMOTE_DIR/backend/cuda_hip/"

echo "[3/4] Building CUDA/HIP backend + verify_operators + bench_dram_scale on VPS..."
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'REMOTE_BUILD_EOF'
set -euo pipefail
cmake -S "$REMOTE_DIR/backend/cuda_hip" -B "$REMOTE_DIR/build_cuda" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTAR_SRC_DIR="$REMOTE_DIR/star_vanilla/source" \
    -DSTAR_CORE_LIB="$REMOTE_DIR/libstar_core.a"
cmake --build "$REMOTE_DIR/build_cuda" -j32
echo "CUDA_HIP_BUILD_OK"
REMOTE_BUILD_EOF

echo "[4/4] Running verify_operators_cuda_hip (M1+M2 0-DIFF Parity)..."
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "$REMOTE_DIR/build_cuda/verify_operators_cuda_hip $REMOTE_DIR/verify_tb $REMOTE_DIR/STAR_cpu"
