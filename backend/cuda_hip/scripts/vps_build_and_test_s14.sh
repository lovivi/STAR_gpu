#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"
SCP="scp -o StrictHostKeyChecking=no -P 22 -i ~/.ssh/id_ed25519"

echo "=== 1. Syncing Strike 14A (Latest 0-DIFF STAR Host Upgrades + CUDA Strike 6E+8A+9A+10A+13) ==="
$SCP backend/cuda_hip/include/cuda_hip_align_backend.hpp root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/include/
$SCP backend/cuda_hip/include/star_mmp_ops_gpu.cuh root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/include/
$SCP backend/cuda_hip/kernels/star_mmp_kernels.cuh root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/kernels/
$SCP backend/cuda_hip/src/cuda_hip_align_backend.cu root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/src/
$SCP backend/cuda_hip/star_bridge/metal_align_backend.hpp root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/star_bridge/
$SCP backend/cuda_hip/star_bridge/apply_p2_e2e_opts.py root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/star_bridge/
$SCP backend/cuda_hip/star_bridge/apply_stitch_opts.py root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/star_bridge/

# Sync read-only latest upstream STAR host optimizations into ephemeral remote /tmp/gpubio_run/star_gpu/source/
$SCP third_party/STAR/source/ReadAlign.h \
     third_party/STAR/source/ReadAlign_stitchPieces.cpp \
     third_party/STAR/source/ReadAlign_assignAlignToWindow.cpp \
     third_party/STAR/source/extendAlign.cpp \
     third_party/STAR/source/StarMetalPipeline.cpp \
     third_party/STAR/source/StarMetalPipeline.h \
     third_party/STAR/source/STAR.cpp \
     root@vps-nvidia.example.com:/tmp/gpubio_run/star_gpu/source/

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH

echo "=== 2. Building libgpubio_cuda_hip_backend.a (sm_89) ==="
nvcc -O3 -std=c++17 -arch=sm_89 \
    -I/tmp/gpubio_run/backend/cuda_hip/include \
    -I/tmp/gpubio_run/backend/cuda_hip/kernels \
    -c /tmp/gpubio_run/backend/cuda_hip/src/cuda_hip_align_backend.cu \
    -o /tmp/gpubio_run/cuda_hip_align_backend.o
ar rcs /tmp/gpubio_run/libgpubio_cuda_hip_backend.a /tmp/gpubio_run/cuda_hip_align_backend.o

echo "=== 3. Refreshing Remote .orig Backups & Building STAR_cuda_s14 ==="
cd /tmp/gpubio_run/star_gpu/source
cp StarMetalPipeline.cpp StarMetalPipeline.cpp.orig
cp ReadAlign_stitchPieces.cpp ReadAlign_stitchPieces.cpp.orig_s6
cp STAR.cpp STAR.cpp.orig_s6
python3 /tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_p2_e2e_opts.py /tmp/gpubio_run/star_gpu/source/StarMetalPipeline.cpp
python3 /tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_stitch_opts.py /tmp/gpubio_run/star_gpu/source
rm -f STAR StarMetalPipeline.o ReadAlign_stitchPieces.o ReadAlign_assignAlignToWindow.o extendAlign.o stitchWindowAligns.o STAR.o ReadAlign*.o
make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/dev/null
cp STAR /tmp/gpubio_run/STAR_cuda_s14

echo "=== 4. Running Full Human 28.6GB GRCh38 2M (Strike 14A, 16T NUMA0) ==="
R1="/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq"
R2="/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq"
OUT="/tmp/gpubio_run/e2e_runs/grch38_s14_16t_2m"
TMP="/tmp/gpubio_run/tmp_grch38_s14_16t_2m"
rm -rf "$OUT" "$TMP"
mkdir -p "$OUT"

t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 GPUBIO_DIAG_FAST=1 GPUBIO_DIAG_STITCH=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s14 \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn "$R1" "$R2" \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 2>&1 | grep -E "StitchDiag|Tier-2/3|MetalTimer|PhaseTimer" || true
t1=$(date +%s.%N)
python3 -c "print(f's14_16t_2m_WALL_S={float(\"$t1\") - float(\"$t0\"):.3f}')"
grep -E "Tier-2/3|MetalTimer|PhaseTimer|FastDiag" "${OUT}/Log.out" || true

echo "=== 5. 0-DIFF & BIT-EXACT Verification vs STAR_cpu (GRCh38 2M) ==="
for f in SJ.out.tab ReadsPerGene.out.tab; do
    d=$(diff -u "/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/${f}" "${OUT}/${f}" | wc -l || true)
    echo "s14 DIFF ${f} = ${d}"
done
dc=$(diff -u <(sort /tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Chimeric.out.junction) <(sort "${OUT}/Chimeric.out.junction") | wc -l || true)
echo "s14 DIFF Chimeric.out.junction(sorted) = ${dc}"
python3 - << 'PYEOF'
import gzip, struct, hashlib
def bam_body_sha(path):
    with gzip.open(path, "rb") as f:
        assert f.read(4) == b"BAM\x01"
        l_text = struct.unpack("<I", f.read(4))[0]
        f.read(l_text)
        n_ref = struct.unpack("<I", f.read(4))[0]
        for _ in range(n_ref):
            l_name = struct.unpack("<I", f.read(4))[0]
            f.read(l_name + 4)
        h = hashlib.sha256(); n = 0
        while True:
            b = f.read(1 << 20)
            if not b: break
            h.update(b); n += len(b)
        return n, h.hexdigest()[:16]
n1, h1 = bam_body_sha("/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Aligned.sortedByCoord.out.bam")
n2, h2 = bam_body_sha("/tmp/gpubio_run/e2e_runs/grch38_s14_16t_2m/Aligned.sortedByCoord.out.bam")
print(f"s14 BAM_BODY cpu=({n1}, {h1}) gpu=({n2}, {h2}) SAME_BYTES={n1==n2} BIT_EXACT={n1==n2 and h1==h2}")
PYEOF
REMOTE_EOF
