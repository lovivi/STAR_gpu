#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH

echo "=== 1. CPU & NUMA Topology ==="
lscpu | grep -E "Model name|CPU\(s\)|Thread|Core|Socket|NUMA"

echo "=== 2. Warm-Cache STAR_cpu 16T NUMA0 on GRCh38 2M ==="
R1="/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq"
R2="/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq"
OUT="/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m_warm"
TMP="/tmp/gpubio_run/tmp_grch38_cpu16_2m_warm"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"
t0=$(date +%s.%N)
taskset -c 0-31 /tmp/gpubio_run/STAR_cpu \
    --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn "$R1" "$R2" \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 >/dev/null 2>&1
t1=$(date +%s.%N)
python3 -c "print(f'STAR_cpu_16t_2m_WARM_WALL_S={float(\"$t1\") - float(\"$t0\"):.3f}')"
grep -E "Started|Finished|Number of input" "${OUT}/Log.final.out" || true

echo "=== 3. Per-batch timing on 500K GRCh38 (16T vs 32T) ==="
for T in 16 32; do
    OUTD="/tmp/gpubio_run/e2e_runs/grch38_bdiag_${T}t"
    TMPD="/tmp/gpubio_run/tmp_grch38_bdiag_${T}t"
    rm -rf "$OUTD" "$TMPD"; mkdir -p "$OUTD"
    env GPUBIO_CUDA_TIER=full GPUBIO_DIAG_BATCH=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s6 \
        --useMetal Yes --runThreadN ${T} \
        --genomeDir /tmp/gpubio_run/grch38/idx \
        --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
        --outFileNamePrefix "${OUTD}/" \
        --outTmpDir "$TMPD" \
        --outSAMtype BAM SortedByCoordinate \
        --quantMode GeneCounts \
        --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
        --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
        --limitBAMsortRAM 16000000000 >/dev/null 2>&1
    echo "--- ${T}T ---"
    grep -E "MetalTimer|PhaseTimer" "${OUTD}/Log.out" || true
    grep "BatchDiag" "${OUTD}/Log.out" | head -n 6 || true
done
REMOTE_EOF
