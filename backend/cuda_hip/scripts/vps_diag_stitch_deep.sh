#!/usr/bin/env bash
set -euo pipefail

SSH_OPTS="-p 22 -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no"
HOST="root@vps-nvidia.example.com"

scp -P 22 -i ~/.ssh/id_ed25519 -o StrictHostKeyChecking=no \
    /Volumes/nvme2t/project/gpubio/backend/cuda_hip/star_bridge/apply_stitch_diag.py \
    ${HOST}:/tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_stitch_diag.py

ssh ${SSH_OPTS} ${HOST} 'bash -s' <<'EOF'
set -euo pipefail
export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
cd /tmp/gpubio_run/star_gpu/source

python3 /tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_stitch_diag.py /tmp/gpubio_run/star_gpu/source
rm -f STAR
make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/tmp/gpubio_run/build_diag.log 2>&1
cp STAR /tmp/gpubio_run/STAR_cuda_s5e_diag

echo "=== Running GPUBIO_DIAG_STITCH=1 on 500K GRCh38 (16T NUMA0) ==="
OUT="/tmp/gpubio_run/e2e_runs/grch38_s5e_diag"
TMP="/tmp/gpubio_run/tmp_grch38_s5e_diag"
rm -rf "$OUT" "$TMP"
mkdir -p "$OUT"
env GPUBIO_CUDA_TIER=full GPUBIO_DIAG_STITCH=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s5e_diag \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 \
    2>&1 | grep -E "SwDeep|StitchDiag|PhaseTimer|FastDiag|CpuThreadMs|Tier-2" || true
grep -E "PhaseTimer|Tier-2/3" "${OUT}/Log.out" || true

cp stitchWindowAligns.cpp.orig_s6 stitchWindowAligns.cpp
EOF
