#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH

# Run STAR_cuda_s6 (Strike 6E) with GPUBIO_DIAG_FAST=1 on 500K GRCh38 to see exact CpuThreadMs per bucket!
OUT="/tmp/gpubio_run/e2e_runs/grch38_s6e_diag500k"
TMP="/tmp/gpubio_run/tmp_grch38_s6e_diag500k"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 GPUBIO_DIAG_FAST=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s6 \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 >/dev/null 2>&1

grep -E "FastDiag|MetalTimer|PhaseTimer|Tier-2/3" "${OUT}/Log.out"
REMOTE_EOF
