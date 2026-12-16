#!/usr/bin/env bash
# Fast incremental rebuild & verify on song@127.0.0.1 (RTX 4090 D 48GB + Ryzen 9 9950X)
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
HOST="${LAN_HOST:-song@127.0.0.1}"
SSH_KEY="${SSH_KEY:-/Users/user/.ssh/id_ed25519}"
SSH_OPTS=(-o StrictHostKeyChecking=no -o ConnectTimeout=15 -i "$SSH_KEY")
TAG="${1:-s15}"

echo "[1/3] Syncing backend/cuda_hip sources to $HOST:~/work/gpubio_cuda_hip/..."
scp -q "${SSH_OPTS[@]}" \
    "$ROOT/backend/cuda_hip/include/cuda_hip_compat.cuh" \
    "$ROOT/backend/cuda_hip/include/cuda_hip_align_backend.hpp" \
    "$ROOT/backend/cuda_hip/include/star_mmp_ops_gpu.cuh" \
    "$HOST:~/work/gpubio_cuda_hip/backend/cuda_hip/include/"
scp -q "${SSH_OPTS[@]}" \
    "$ROOT/backend/cuda_hip/kernels/star_mmp_kernels.cuh" \
    "$HOST:~/work/gpubio_cuda_hip/backend/cuda_hip/kernels/"
scp -q "${SSH_OPTS[@]}" \
    "$ROOT/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
    "$HOST:~/work/gpubio_cuda_hip/backend/cuda_hip/src/"
scp -q "${SSH_OPTS[@]}" \
    "$ROOT/backend/cuda_hip/star_bridge/metal_align_backend.hpp" \
    "$ROOT/backend/cuda_hip/star_bridge/apply_p2_e2e_opts.py" \
    "$ROOT/backend/cuda_hip/star_bridge/apply_stitch_opts.py" \
    "$ROOT/backend/cuda_hip/star_bridge/apply_x86_avx2_seqfuns.py" \
    "$HOST:~/work/gpubio_cuda_hip/backend/cuda_hip/star_bridge/"

echo "[2/3] Rebuilding libgpubio_cuda_hip_backend.a + STAR_cuda_${TAG}..."
ssh "${SSH_OPTS[@]}" "$HOST" "TAG=$TAG bash -s" << 'REMOTE_EOF'
set -euo pipefail
export PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/bin:$HOME/work/gpubio_cuda_hip/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/lib64:${LD_LIBRARY_PATH:-}"
RDIR="$HOME/work/gpubio_cuda_hip"

nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC -Xptxas -v \
    -DGPUBIO_ENABLE_CUDA=1 \
    -I"$RDIR/backend/cuda_hip/include" \
    -I"$RDIR/backend/cuda_hip/kernels" \
    -c "$RDIR/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
    -o "$RDIR/build_cuda/cuda_hip_align_backend.o" 2>"$RDIR/build_cuda/nvcc.log" || { cat "$RDIR/build_cuda/nvcc.log"; exit 1; }
grep -E "multimap|preresolve|spill|error:" "$RDIR/build_cuda/nvcc.log" | tail -n 12 || true
ar rcs "$RDIR/build_cuda/libgpubio_cuda_hip_backend.a" "$RDIR/build_cuda/cuda_hip_align_backend.o"

cd "$RDIR/star_gpu/source"
python3 "$RDIR/backend/cuda_hip/star_bridge/apply_p2_e2e_opts.py" "$RDIR/star_gpu/source/StarMetalPipeline.cpp"
python3 "$RDIR/backend/cuda_hip/star_bridge/apply_stitch_opts.py" "$RDIR/star_gpu/source"
python3 "$RDIR/backend/cuda_hip/star_bridge/apply_x86_avx2_seqfuns.py" "$RDIR/star_gpu/source/SequenceFuns.cpp"
rm -f STAR StarMetalPipeline.o stitchWindowAligns.o ReadAlign_alignBAM.o htslib/bgzf.o extendAlign.o SequenceFuns.o STAR.o ReadAlign_assignAlignToWindow.o stitchAlignToTranscript.o Parameters.o BAMoutput.o bamSortByCoordinate.o ReadAlign_quantTranscriptome.o Transcriptome_quantAlign.o Parameters_openReadsFiles.o
ZLIB_NG_LIB=""
if [ -s "$RDIR/third_party_opt/zlib-ng-build/libz.a" ]; then
    ZLIB_NG_LIB="$RDIR/third_party_opt/zlib-ng-build/libz.a"
    echo "[s182A] Linking AVX2/AVX-512 static zlib-ng: $ZLIB_NG_LIB"
fi
make -j16 \
    CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" \
    CXXFLAGSextra="-O3 -march=native -fopenmp -I$RDIR/backend/cuda_hip/include -I$RDIR/backend/cuda_hip/star_bridge -std=c++17" \
    LDFLAGSextra="$RDIR/build_cuda/libgpubio_cuda_hip_backend.a $ZLIB_NG_LIB -L/usr/local/cuda-12.0/lib64 -Wl,-rpath,/usr/local/cuda-12.0/lib64 -lcudart -ldl -fopenmp" \
    STAR >/dev/null
cp STAR "$RDIR/STAR_cuda_${TAG}"
echo "BUILT STAR_cuda_${TAG}"

echo "[3/3] 32MB Tumor 2M 0-DIFF Verification + GRCh38 Prep Status..."
BENCH="$RDIR/e2e_32mb_bench"
OUT="$RDIR/e2e_runs/gpu16_${TAG}_32m"
R1="$BENCH/tumor_500k_R1.fq"; R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"; R2_2M="$R2,$R2,$R2,$R2"
COMMON="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
BSORT="--limitBAMsortRAM 8000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"

rm -rf "$OUT" "$RDIR/tmp_${TAG}" && mkdir -p "$OUT"
t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 "$RDIR/STAR_cuda_${TAG}" --runThreadN 16 $COMMON --useMetal Yes $BSORT --outTmpDir "$RDIR/tmp_${TAG}" --outFileNamePrefix "$OUT/" >/dev/null 2>&1
t1=$(date +%s.%N)
rm -rf "$RDIR/tmp_${TAG}"
python3 -c "print(f'32MB_2M_GPU16_${TAG}_WALL={float($t1)-float($t0):.3f}s')"
grep -E "Tier-2/3|MetalTimer|PhaseTimer" "$OUT/Log.out" | tail -n 5
diff -q "$RDIR/e2e_runs/cpu16_32m/SJ.out.tab" "$OUT/SJ.out.tab" && echo "[0 DIFF] 32MB SJ"
diff -q "$RDIR/e2e_runs/cpu16_32m/ReadsPerGene.out.tab" "$OUT/ReadsPerGene.out.tab" && echo "[0 DIFF] 32MB GeneCounts"
diff -q <(sort "$RDIR/e2e_runs/cpu16_32m/Chimeric.out.junction") <(sort "$OUT/Chimeric.out.junction") && echo "[0 DIFF] 32MB Chimeric"

echo "=== GRCh38 Prep Status ==="
if [ -f "$RDIR/grch38/READY" ]; then
    cat "$RDIR/grch38/READY"
else
    tail -n 5 "$RDIR/grch38/prep.log" 2>/dev/null || true
    ls -lh "$RDIR/grch38/ref/" "$RDIR/grch38/idx/" 2>/dev/null | head -n 12 || true
fi
REMOTE_EOF
