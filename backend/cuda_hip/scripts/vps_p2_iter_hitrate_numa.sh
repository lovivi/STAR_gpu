#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@vps-blackwell.example.com}"
VPS_PORT="${VPS_PORT:-21528}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="/tmp/gpubio_run"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

scp -P "$VPS_PORT" -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts \
    "$ROOT/backend/cuda_hip/include/star_mmp_ops_gpu.cuh" \
    "$VPS_HOST:$REMOTE_DIR/backend/cuda_hip/include/star_mmp_ops_gpu.cuh"

ssh "${SSH_OPTS[@]}" "$VPS_HOST" 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"

echo "=== [Track A] Background GRCh38.p14 + GENCODE v47 Progress ==="
tail -n 6 "$REMOTE_DIR/grch38/prep.log" 2>/dev/null | tr '\r' '\n' | tail -n 6 || true
ls -lh "$REMOTE_DIR/grch38/" 2>/dev/null | head -n 8 || true

echo ""
echo "=== [Track B] Rebuilding CUDA Backend (3bp sjdb overhang) & Running 2M NUMA-Pinned E2E ==="
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler -fPIC -DGPUBIO_ENABLE_CUDA=1 \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/backend/cuda_hip/kernels" \
    -c "$REMOTE_DIR/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
    -o "$REMOTE_DIR/build_cuda/cuda_hip_align_backend.o"
ar rcs "$REMOTE_DIR/build_cuda/libgpubio_cuda_backend.a" "$REMOTE_DIR/build_cuda/cuda_hip_align_backend.o"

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

rm -rf "$OUT/bw_3bp_numa" "$REMOTE_DIR/tmp_bw_3bp"
mkdir -p "$OUT/bw_3bp_numa"
t0=$(date +%s.%N)
taskset -c 0-31 env GPUBIO_CUDA_TIER=full GPUBIO_DIAG_FAST=1 "$REMOTE_DIR/STAR_cuda" \
    --runThreadN 16 $COMMON_2M --useMetal Yes $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_bw_3bp" --outFileNamePrefix "$OUT/bw_3bp_numa/" >/dev/null 2>&1
t1=$(date +%s.%N)
el=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")
printf "%-56s | %7s s\n" "2M Blackwell 48G CUDA 3bp-SJDB + NUMA0 (16T, BAM Sort)" "$el"
rm -rf "$REMOTE_DIR/tmp_bw_3bp"

diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/bw_3bp_numa/SJ.out.tab" && echo "[PASS] 3bp-SJDB 2M SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/bw_3bp_numa/ReadsPerGene.out.tab" && echo "[PASS] 3bp-SJDB 2M ReadsPerGene.out.tab 0 DIFF"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/bw_3bp_numa/Chimeric.out.junction") && echo "[PASS] 3bp-SJDB 2M Chimeric.out.junction 0 DIFF"
grep -E 'Metal|PhaseTimer|MetalTimer|FastDiag' "$OUT/bw_3bp_numa/Log.out" | tail -n 6 || true
REMOTE_EOF
