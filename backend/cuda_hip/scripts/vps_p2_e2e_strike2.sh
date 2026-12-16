#!/usr/bin/env bash
set -euo pipefail

export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"

echo "=== [1] TRACK A: GRCh38 Status ==="
ps -ef | grep -E "prep_grch38|STAR_cpu" | grep -v grep || true
ls -1 "$REMOTE_DIR/grch38/idx/" 2>/dev/null | grep -c "^SA_" | xargs -I{} echo "GRCh38 SA chunks written: {}" || true
tail -n 6 "$REMOTE_DIR/grch38/prep.log" 2>/dev/null || true

echo "=== [2] Patch & Link STAR_cuda (Strike 2 Parallel FASTQ Scanner + ConsumeDiag) ==="
python3 "$REMOTE_DIR/backend/cuda_hip/star_bridge/apply_p2_e2e_opts.py" \
    "$REMOTE_DIR/star_gpu/source/StarMetalPipeline.cpp"

cd "$REMOTE_DIR/star_gpu/source"
rm -f StarMetalPipeline.o STAR
make -j32 CXXFLAGSextra="-O3 -march=native -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -fopenmp" \
     STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_cuda"

BENCH="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_runs"
R1="$BENCH/tumor_500k_R1.fq"; R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"; R2_2M="$R2,$R2,$R2,$R2"
COMMON_2M="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
BSORT="--limitBAMsortRAM 8000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"
ulimit -n 8192 2>/dev/null || true

echo "=== [3] Run 2M PE150 E2E (16T BAM Sort + GPUBIO_DIAG_FAST=1) ==="
rm -rf "$OUT/bw_s2_16t" "$REMOTE_DIR/tmp_s2_16t"
mkdir -p "$OUT/bw_s2_16t"
t0=$(date +%s.%N)
taskset -c 0-31 env GPUBIO_CUDA_TIER=full GPUBIO_DIAG_FAST=1 "$REMOTE_DIR/STAR_cuda" \
    --runThreadN 16 $COMMON_2M --useMetal Yes $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_s2_16t" --outFileNamePrefix "$OUT/bw_s2_16t/" >/dev/null 2>&1
t1=$(date +%s.%N)
el16=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")
echo "WALL_16T_S2_BAM_SORT=${el16}s"
rm -rf "$REMOTE_DIR/tmp_s2_16t"

diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/bw_s2_16t/SJ.out.tab" && echo "[0 DIFF] SJ.out.tab"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/bw_s2_16t/ReadsPerGene.out.tab" && echo "[0 DIFF] ReadsPerGene.out.tab"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/bw_s2_16t/Chimeric.out.junction") && echo "[0 DIFF] Chimeric.out.junction"
grep -E 'Metal|PhaseTimer|MetalTimer|FastDiag|ConsumeDiag' "$OUT/bw_s2_16t/Log.out" | tail -n 8 || true

echo "=== [4] Run 2M PE150 E2E (32T NUMA0 BAM Sort, no diag overhead) ==="
rm -rf "$OUT/bw_s2_32t" "$REMOTE_DIR/tmp_s2_32t"
mkdir -p "$OUT/bw_s2_32t"
t2=$(date +%s.%N)
taskset -c 0-31 env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda" \
    --runThreadN 32 $COMMON_2M --useMetal Yes $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_s2_32t" --outFileNamePrefix "$OUT/bw_s2_32t/" >/dev/null 2>&1
t3=$(date +%s.%N)
el32=$(python3 -c "print(f'{float($t3)-float($t2):.3f}')")
echo "WALL_32T_S2_BAM_SORT=${el32}s"
rm -rf "$REMOTE_DIR/tmp_s2_32t"
grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/bw_s2_32t/Log.out" | tail -n 5 || true

echo "=== DONE_STRIKE2 ==="
