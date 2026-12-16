#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
R1="/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq"
R2="/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq"
R1_8M="${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1},${R1}"
R2_8M="${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2},${R2}"
OUT="/tmp/gpubio_run/e2e_runs/grch38_s8_16t_8m"
TMP="/tmp/gpubio_run/tmp_grch38_s8_16t_8m"
rm -rf "$OUT" "$TMP"
mkdir -p "$OUT"

t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s8 \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn "$R1_8M" "$R2_8M" \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 >/dev/null 2>&1
t1=$(date +%s.%N)
python3 -c "dt=float('$t1')-float('$t0'); print(f's8_16t_8m_WALL_S={dt:.3f} E2E_M_READS_HR={8.0*3600.0/dt:.1f}')"
grep -E "Tier-2/3|MetalTimer|PhaseTimer" "${OUT}/Log.out" || true
REMOTE_EOF
