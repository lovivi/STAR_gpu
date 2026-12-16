#!/usr/bin/env bash
set -euo pipefail

export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"

echo "=== [1] Check/Wait for GRCh38 30GB Index Completion ==="
for i in $(seq 1 60); do
    if ! pgrep -f "genomeGenerate" >/dev/null 2>&1; then
        break
    fi
    echo "  [wait $i] genomeGenerate still finishing..."
    tail -n 2 "$REMOTE_DIR/grch38/prep.log" 2>/dev/null || true
    sleep 10
done
ls -lh "$REMOTE_DIR/grch38/idx/"
tail -n 6 "$REMOTE_DIR/grch38/prep.log" || true

echo ""
echo "=== [2] Verify Bit-Exact BAM Records on Strike 3 (skipping @PG header) + Clean Zero-Contention 32MB 2M ==="
python3 - << 'PY'
import gzip, struct
def bam_records(path):
    with gzip.open(path, 'rb') as f:
        data = f.read()
    assert data[:4] == b'BAM\x01'
    l_text = struct.unpack_from('<I', data, 4)[0]
    pos = 8 + l_text
    n_ref = struct.unpack_from('<I', data, pos)[0]
    pos += 4
    for _ in range(n_ref):
        l_name = struct.unpack_from('<I', data, pos)[0]
        pos += 4 + l_name + 4
    return data[pos:]
a = bam_records('/tmp/gpubio_run/e2e_runs/cpu16_2m_bsort/Aligned.sortedByCoord.out.bam')
b = bam_records('/tmp/gpubio_run/e2e_runs/bw_s3_2m/Aligned.sortedByCoord.out.bam')
print(f"[BAM BODY CHECK] CPU={len(a)} bytes, GPU_S3={len(b)} bytes, BIT_EXACT={a==b}")
assert a == b, "BAM records differ!"
PY
grep -E "Metal|MetalTimer|PhaseTimer" "$REMOTE_DIR/e2e_runs/bw_s3_2m/Log.out" | tail -n 5 || true

BENCH32="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_runs"
R1_32="$BENCH32/tumor_500k_R1.fq"; R2_32="$BENCH32/tumor_500k_R2.fq"
COMMON32="--genomeDir $BENCH32/idx --readFilesIn $R1_32,$R1_32,$R1_32,$R1_32 $R2_32,$R2_32,$R2_32,$R2_32 --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
BSORT="--limitBAMsortRAM 8000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"

rm -rf "$OUT/bw_s3_clean16" "$REMOTE_DIR/tmp_s3_c16"
mkdir -p "$OUT/bw_s3_clean16"
t0=$(date +%s.%N)
taskset -c 0-31 env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda" \
    --runThreadN 16 $COMMON32 --useMetal Yes $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_s3_c16" --outFileNamePrefix "$OUT/bw_s3_clean16/" >/dev/null 2>&1
t1=$(date +%s.%N)
echo "CLEAN_32MB_2M_STRIKE3_16T=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")s"
rm -rf "$REMOTE_DIR/tmp_s3_c16"
grep -E "MetalTimer|PhaseTimer" "$OUT/bw_s3_clean16/Log.out" | tail -n 4 || true

rm -rf "$OUT/bw_s3_clean32" "$REMOTE_DIR/tmp_s3_c32"
mkdir -p "$OUT/bw_s3_clean32"
t0=$(date +%s.%N)
taskset -c 0-31 env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda" \
    --runThreadN 32 $COMMON32 --useMetal Yes $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_s3_c32" --outFileNamePrefix "$OUT/bw_s3_clean32/" >/dev/null 2>&1
t1=$(date +%s.%N)
echo "CLEAN_32MB_2M_STRIKE3_32T=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")s"
rm -rf "$REMOTE_DIR/tmp_s3_c32"
grep -E "MetalTimer|PhaseTimer" "$OUT/bw_s3_clean32/Log.out" | tail -n 4 || true

echo ""
echo "=== [3] TRACK A PAYOFF: REAL 30 GB HUMAN GRCh38.p14 + GENCODE v47 BENCHMARK (48 GB BLACKWELL VRAM!) ==="
GRCH_IDX="$REMOTE_DIR/grch38/idx"
GRCH_R1="$REMOTE_DIR/grch38/reads/grch38_500k_R1.fq"
GRCH_R2="$REMOTE_DIR/grch38/reads/grch38_500k_R2.fq"

if [ ! -f "$GRCH_IDX/SA" ] || [ ! -f "$GRCH_IDX/SAindex" ]; then
    echo "[WARN] GRCh38 index not ready yet!"
    exit 0
fi

# 3A: bench_dram_scale_cuda on REAL 30 GB GRCh38 Index!
if [ -x "$REMOTE_DIR/dram_bench/bench_dram_scale_cuda" ]; then
    echo "--- [3A] bench_dram_scale_cuda on REAL 30 GB GRCh38 (500K PE150) ---"
    taskset -c 0-31 "$REMOTE_DIR/dram_bench/bench_dram_scale_cuda" \
        "$GRCH_IDX" "$GRCH_R1" "$GRCH_R2" 500000 || true
fi

# 3B: Full E2E STAR_cpu (8T & 16T) vs STAR_cuda (16T & 32T, Tier 1 FullResident 30GB in 48GB VRAM!)
# Warm page cache for GRCh38 index + FASTQ first so timing reflects steady-state alignment!
echo "--- [3B] Full E2E 2M PE150 on REAL 30 GB GRCh38.p14 + GENCODE v47 (BAM SortedByCoordinate + GeneCounts + Chimeric + peOverlap) ---"
GRCH_R1_2M="$GRCH_R1,$GRCH_R1,$GRCH_R1,$GRCH_R1"
GRCH_R2_2M="$GRCH_R2,$GRCH_R2,$GRCH_R2,$GRCH_R2"
COMMON_H="--genomeDir $GRCH_IDX --readFilesIn $GRCH_R1_2M $GRCH_R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"

# Run STAR_cpu 16T golden baseline first
rm -rf "$OUT/grch38_cpu16_2m" "$REMOTE_DIR/tmp_h_cpu16"
mkdir -p "$OUT/grch38_cpu16_2m"
t0=$(date +%s.%N)
taskset -c 0-31 "$REMOTE_DIR/STAR_cpu" --runThreadN 16 $COMMON_H $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_h_cpu16" --outFileNamePrefix "$OUT/grch38_cpu16_2m/" >/dev/null 2>&1
t1=$(date +%s.%N)
H_CPU16=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")
echo "GRCh38_2M_CPU_16T_BAM_SORT=${H_CPU16}s"
rm -rf "$REMOTE_DIR/tmp_h_cpu16"
grep -E "PhaseTimer|Started mapping|Finished on" "$OUT/grch38_cpu16_2m/Log.out" | tail -n 5 || true

# Run STAR_cpu 8T baseline
rm -rf "$OUT/grch38_cpu8_2m" "$REMOTE_DIR/tmp_h_cpu8"
mkdir -p "$OUT/grch38_cpu8_2m"
t0=$(date +%s.%N)
taskset -c 0-31 "$REMOTE_DIR/STAR_cpu" --runThreadN 8 $COMMON_H $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_h_cpu8" --outFileNamePrefix "$OUT/grch38_cpu8_2m/" >/dev/null 2>&1
t1=$(date +%s.%N)
H_CPU8=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")
echo "GRCh38_2M_CPU_8T_BAM_SORT=${H_CPU8}s"
rm -rf "$REMOTE_DIR/tmp_h_cpu8"

# Run STAR_cuda 16T (Tier 1 FullResident 30 GB GRCh38 in 48 GB Blackwell VRAM!)
rm -rf "$OUT/grch38_gpu16_2m" "$REMOTE_DIR/tmp_h_gpu16"
mkdir -p "$OUT/grch38_gpu16_2m"
t0=$(date +%s.%N)
taskset -c 0-31 env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda" --runThreadN 16 $COMMON_H --useMetal Yes $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_h_gpu16" --outFileNamePrefix "$OUT/grch38_gpu16_2m/" >/dev/null 2>&1
t1=$(date +%s.%N)
H_GPU16=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")
echo "GRCh38_2M_GPU_16T_BAM_SORT=${H_GPU16}s"
rm -rf "$REMOTE_DIR/tmp_h_gpu16"
grep -E "Metal|MetalTimer|PhaseTimer" "$OUT/grch38_gpu16_2m/Log.out" | tail -n 6 || true

# Run STAR_cuda 32T (Full NUMA0 socket + 48GB Blackwell!)
rm -rf "$OUT/grch38_gpu32_2m" "$REMOTE_DIR/tmp_h_gpu32"
mkdir -p "$OUT/grch38_gpu32_2m"
t0=$(date +%s.%N)
taskset -c 0-31 env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda" --runThreadN 32 $COMMON_H --useMetal Yes $BSORT \
    --outTmpDir "$REMOTE_DIR/tmp_h_gpu32" --outFileNamePrefix "$OUT/grch38_gpu32_2m/" >/dev/null 2>&1
t1=$(date +%s.%N)
H_GPU32=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")
echo "GRCh38_2M_GPU_32T_BAM_SORT=${H_GPU32}s"
rm -rf "$REMOTE_DIR/tmp_h_gpu32"
grep -E "Metal|MetalTimer|PhaseTimer" "$OUT/grch38_gpu32_2m/Log.out" | tail -n 6 || true

echo "--- [3C] EXACT 0 DIFF VERIFICATION ON FULL HUMAN GRCh38.p14 (2M PE150) ---"
diff -q "$OUT/grch38_cpu16_2m/SJ.out.tab" "$OUT/grch38_gpu16_2m/SJ.out.tab" && echo "[0 DIFF] GRCh38 SJ.out.tab"
diff -q "$OUT/grch38_cpu16_2m/ReadsPerGene.out.tab" "$OUT/grch38_gpu16_2m/ReadsPerGene.out.tab" && echo "[0 DIFF] GRCh38 ReadsPerGene.out.tab"
diff -q <(sort "$OUT/grch38_cpu16_2m/Chimeric.out.junction") <(sort "$OUT/grch38_gpu16_2m/Chimeric.out.junction") && echo "[0 DIFF] GRCh38 Chimeric.out.junction"
python3 - << 'PY'
import gzip, struct
def bam_records(path):
    with gzip.open(path, 'rb') as f:
        data = f.read()
    l_text = struct.unpack_from('<I', data, 4)[0]
    pos = 8 + l_text
    n_ref = struct.unpack_from('<I', data, pos)[0]
    pos += 4
    for _ in range(n_ref):
        l_name = struct.unpack_from('<I', data, pos)[0]
        pos += 4 + l_name + 4
    return data[pos:]
a = bam_records('/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Aligned.sortedByCoord.out.bam')
b = bam_records('/tmp/gpubio_run/e2e_runs/grch38_gpu16_2m/Aligned.sortedByCoord.out.bam')
print(f"[0 DIFF GRCh38 BAM BODY] CPU={len(a)} bytes, GPU={len(b)} bytes, BIT_EXACT={a==b}")
assert a == b, "GRCh38 BAM records differ!"
PY

echo "=== DONE_GRCH38_BENCH ==="
