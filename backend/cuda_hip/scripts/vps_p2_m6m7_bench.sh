#!/usr/bin/env bash
# Fast M6+M7 GPU Direct BAM + CUB Coordinate Sort Benchmark & Strike-1 Producer Tuning on Blackwell 48GB
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@vps-blackwell.example.com}"
VPS_PORT="${VPS_PORT:-21528}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="/tmp/gpubio_run"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

TMP_PKG="/tmp/gpubio_m6m7_$$"
mkdir -p "$TMP_PKG"
trap 'rm -rf "$TMP_PKG"' EXIT

tar -czf "$TMP_PKG/cuda_hip_m6m7.tgz" -C "$ROOT" \
    --exclude='backend/cuda_hip/build' \
    --exclude='backend/cuda_hip/.vps_bridge' \
    --exclude='._*' \
    backend/cuda_hip/include/gpu_bam_emitter.cuh \
    backend/cuda_hip/kernels/gpu_bam_sort_kernels.cuh \
    backend/cuda_hip/tests/bench_gpu_bam_sort_cuda.cu

scp -P "$VPS_PORT" -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts \
    "$TMP_PKG/cuda_hip_m6m7.tgz" "$VPS_HOST:$REMOTE_DIR/"

ssh "${SSH_OPTS[@]}" "$VPS_HOST" 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"
tar -xzf "$REMOTE_DIR/cuda_hip_m6m7.tgz" -C "$REMOTE_DIR"

echo "=== [1/2] Building & Running M6+M7 GPU Direct BAM v1 + CUB Coordinate Sort (4M records = 2M PE150) ==="
nvcc -O3 -std=c++17 -arch=sm_120 -DGPUBIO_ENABLE_CUDA=1 \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/backend/cuda_hip/kernels" \
    "$REMOTE_DIR/backend/cuda_hip/tests/bench_gpu_bam_sort_cuda.cu" \
    -o "$REMOTE_DIR/build_cuda/bench_gpu_bam_sort_cuda"
"$REMOTE_DIR/build_cuda/bench_gpu_bam_sort_cuda" 2000000

echo ""
echo "=== [2/2] Strike 1: Scaling Producer kPrepHelpers 3 -> 11 on EPYC 64C + Blackwell 48GB ==="
sed -i 's/static constexpr int      kPrepHelpers = 3;/static constexpr int      kPrepHelpers = 11;/' "$REMOTE_DIR/star_gpu/source/StarMetalPipeline.cpp"
cd "$REMOTE_DIR/star_gpu/source"
rm -f StarMetalPipeline.o STAR
make -j32 CXXFLAGSextra="-O3 -march=native -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_cuda/libgpubio_cuda_backend.a -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -fopenmp" \
     STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_cuda"

BENCH="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_runs"
R1="$BENCH/tumor_500k_R1.fq"; R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"; R2_2M="$R2,$R2,$R2,$R2"
COMMON_2M="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
BSORT="--limitBAMsortRAM 8000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"
ulimit -n 8192 2>/dev/null || true

rm -rf "$OUT/bw_m5_p12_bsort" "$REMOTE_DIR/tmp_bw_m5_p12"
mkdir -p "$OUT/bw_m5_p12_bsort"
t0=$(date +%s.%N)
GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda" --runThreadN 16 $COMMON_2M --useMetal Yes $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_bw_m5_p12" --outFileNamePrefix "$OUT/bw_m5_p12_bsort/" >/dev/null 2>&1
t1=$(date +%s.%N)
el=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")
printf "%-54s | %7s s\n" "2M Blackwell 48G CUDA M5+P12 Tier 1 (16T, BAM Sort)" "$el"
rm -rf "$REMOTE_DIR/tmp_bw_m5_p12"

diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/bw_m5_p12_bsort/SJ.out.tab" && echo "[PASS] M5+P12 2M SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/bw_m5_p12_bsort/ReadsPerGene.out.tab" && echo "[PASS] M5+P12 2M ReadsPerGene.out.tab 0 DIFF"
grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/bw_m5_p12_bsort/Log.out" | tail -n 5 || true
REMOTE_EOF
