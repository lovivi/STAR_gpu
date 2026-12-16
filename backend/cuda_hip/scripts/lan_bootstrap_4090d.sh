#!/usr/bin/env bash
# Isolated bootstrap on shared LAN machine song@127.0.0.1 (RTX 4090 D 48GB + Ryzen 9 9950X, WSL2)
# Strictly confined to ~/work/gpubio_cuda_hip/
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
HOST="${LAN_HOST:-song@127.0.0.1}"
SSH_KEY="${SSH_KEY:-/Users/user/.ssh/id_ed25519}"
SSH_OPTS=(-o StrictHostKeyChecking=no -o ConnectTimeout=15 -i "$SSH_KEY")
REMOTE_DIR='$HOME/work/gpubio_cuda_hip'

TMP_PKG="/tmp/gpubio_lan_boot_$$"
mkdir -p "$TMP_PKG"
trap 'rm -rf "$TMP_PKG"' EXIT

echo "[1/4] Packaging backend/cuda_hip + STAR vanilla (b1edc12) + read-only latest STAR source..."
tar -czf "$TMP_PKG/cuda_hip.tgz" -C "$ROOT" \
    --exclude='backend/cuda_hip/build' \
    --exclude='backend/cuda_hip/.vps_bridge' \
    --exclude='__pycache__' \
    --exclude='._*' \
    backend/cuda_hip

git -C "$ROOT/third_party/STAR" archive --format=tar.gz -o "$TMP_PKG/star_vanilla.tgz" b1edc12
git -C "$ROOT/third_party/STAR" archive --format=tar.gz -o "$TMP_PKG/star_gpu.tgz" 125f538 source

ssh "${SSH_OPTS[@]}" "$HOST" "mkdir -p ~/work/gpubio_cuda_hip/{star_vanilla,star_gpu,build_cuda,bin,grch38/idx,grch38/fastq,e2e_runs}"
scp -q "${SSH_OPTS[@]}" "$TMP_PKG/cuda_hip.tgz" "$TMP_PKG/star_vanilla.tgz" "$TMP_PKG/star_gpu.tgz" "$HOST:~/work/gpubio_cuda_hip/"

echo "[2/4] Building STAR_cpu + libgpubio_cuda_hip_backend.a + STAR_cuda_s14 on song@127.0.0.1..."
ssh "${SSH_OPTS[@]}" "$HOST" 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/bin:$HOME/work/gpubio_cuda_hip/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/lib64:${LD_LIBRARY_PATH:-}"
RDIR="$HOME/work/gpubio_cuda_hip"

tar -xzf "$RDIR/cuda_hip.tgz" -C "$RDIR"
rm -rf "$RDIR/star_vanilla/source" "$RDIR/star_gpu/source"
tar -xzf "$RDIR/star_vanilla.tgz" -C "$RDIR/star_vanilla"
tar -xzf "$RDIR/star_gpu.tgz" -C "$RDIR/star_gpu"

if ! command -v xxd >/dev/null 2>&1; then
cat << 'XXD_EOF' > "$RDIR/bin/xxd"
#!/usr/bin/env python3
import sys, re
args = [a for a in sys.argv[1:] if a != "-i"]
fn = args[0]
data = open(fn, "rb").read()
var = re.sub(r'[^0-9a-zA-Z_]', '_', fn)
print(f"unsigned char {var}[] = {{")
for i in range(0, len(data), 12):
    print("  " + ", ".join(f"0x{b:02x}" for b in data[i:i+12]) + ",")
print("};")
print(f"unsigned int {var}_len = {len(data)};")
XXD_EOF
chmod +x "$RDIR/bin/xxd"
fi

if [ ! -x "$RDIR/STAR_cpu" ]; then
    echo "  -> Building STAR_cpu (-j16)..."
    cd "$RDIR/star_vanilla/source"
    rm -f parametersDefault.xxd STAR
    make -j16 CXXFLAGSextra="-O3 -march=native" STAR >/dev/null
    cp STAR "$RDIR/STAR_cpu"
fi

echo "  -> Building libgpubio_cuda_hip_backend.a (sm_89)..."
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC \
    -DGPUBIO_ENABLE_CUDA=1 \
    -I"$RDIR/backend/cuda_hip/include" \
    -I"$RDIR/backend/cuda_hip/kernels" \
    -c "$RDIR/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
    -o "$RDIR/build_cuda/cuda_hip_align_backend.o"
ar rcs "$RDIR/build_cuda/libgpubio_cuda_hip_backend.a" "$RDIR/build_cuda/cuda_hip_align_backend.o"

echo "  -> Patching & building STAR_cuda_s14 (-j16)..."
cd "$RDIR/star_gpu/source"
cp StarMetalPipeline.cpp StarMetalPipeline.cpp.orig
cp ReadAlign_stitchPieces.cpp ReadAlign_stitchPieces.cpp.orig_s6
cp STAR.cpp STAR.cpp.orig_s6
python3 "$RDIR/backend/cuda_hip/star_bridge/apply_x86_avx2_seqfuns.py" "$RDIR/star_gpu/source/SequenceFuns.cpp"
sed -i 's|\.\./\.\./\.\./mac_metal/include/[^[:space:]]*||g; s|-std=c++20|-std=c++17|g' "$RDIR/star_gpu/source/Makefile"
python3 "$RDIR/backend/cuda_hip/star_bridge/apply_p2_e2e_opts.py" "$RDIR/star_gpu/source/StarMetalPipeline.cpp"
python3 "$RDIR/backend/cuda_hip/star_bridge/apply_stitch_opts.py" "$RDIR/star_gpu/source"
rm -f Depend.list STAR
make -j16 \
    CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" \
    CXXFLAGSextra="-O3 -march=native -fopenmp -I$RDIR/backend/cuda_hip/include -I$RDIR/backend/cuda_hip/star_bridge -std=c++17" \
    LDFLAGSextra="$RDIR/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda-12.0/lib64 -Wl,-rpath,/usr/local/cuda-12.0/lib64 -lcudart -fopenmp" \
    STAR >/dev/null
cp STAR "$RDIR/STAR_cuda_s14"
echo "  -> Built STAR_cpu and STAR_cuda_s14 successfully!"
REMOTE_EOF

echo "[3/4] Syncing real HCC1395 FASTQ (391k + 2.17M) over LAN..."
rsync -av --exclude='._*' -e "ssh -o StrictHostKeyChecking=no -i $SSH_KEY" \
    "$ROOT/data/grch38_real/fastq/hcc1395_tumor1_391k_R1.fq" \
    "$ROOT/data/grch38_real/fastq/hcc1395_tumor1_391k_R2.fq" \
    "$ROOT/data/grch38_real/fastq/hcc1395_cohort_2.17M_R1.fq" \
    "$ROOT/data/grch38_real/fastq/hcc1395_cohort_2.17M_R2.fq" \
    "$HOST:~/work/gpubio_cuda_hip/grch38/fastq/"

echo "[4/4] Syncing Full Human 28.6GB GRCh38.p14 index over LAN..."
rsync -av --exclude='._*' -e "ssh -o StrictHostKeyChecking=no -i $SSH_KEY" \
    "$ROOT/data/grch38_real/idx/" \
    "$HOST:~/work/gpubio_cuda_hip/grch38/idx/"

echo "=== LAN BOOTSTRAP COMPLETE ==="
