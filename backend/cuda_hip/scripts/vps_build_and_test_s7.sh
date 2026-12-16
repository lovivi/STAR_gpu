#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"
SCP="scp -o StrictHostKeyChecking=no -P 22 -i ~/.ssh/id_ed25519"

echo "=== 1. Syncing Strike 6D + Fast GPU Backend to RTX 4090 48GB ==="
$SCP backend/cuda_hip/src/cuda_hip_align_backend.cu root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/src/
$SCP backend/cuda_hip/star_bridge/apply_stitch_opts.py root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/star_bridge/

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH

echo "=== 2. Building libgpubio_cuda_hip_backend.a & STAR_cuda_s6d (sm_89) ==="
cd /tmp/gpubio_run/backend/cuda_hip
nvcc -O3 -std=c++17 -arch=sm_89 --use_fast_math -Xcompiler -fPIC,-fopenmp -Iinclude -Ikernels -c src/cuda_hip_align_backend.cu -o /tmp/gpubio_run/cuda_hip_align_backend.o
ar rcs /tmp/gpubio_run/libgpubio_cuda_hip_backend.a /tmp/gpubio_run/cuda_hip_align_backend.o

cd /tmp/gpubio_run/star_gpu/source
python3 /tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_stitch_opts.py /tmp/gpubio_run/star_gpu/source
rm -f STAR
make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/dev/null 2>&1
cp STAR /tmp/gpubio_run/STAR_cuda_s6d

echo "=== 3. Running Full Human 28.6GB GRCh38 2M (Strike 6D + SKIP_FREEGEN, 16T NUMA0) ==="
R1_2M="/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq"
R2_2M="/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq"
OUT="/tmp/gpubio_run/e2e_runs/grch38_s6d_16t_2m"
TMP="/tmp/gpubio_run/tmp_grch38_s6d_16t_2m"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"

t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 GPUBIO_DIAG_STITCH=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s6d \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn "$R1_2M" "$R2_2M" \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 2>&1 | grep -E "StitchDiag|Tier-2/3|MetalTimer|PhaseTimer" || true
t1=$(date +%s.%N)
python3 -c "print(f's6d_16t_2m_WALL_S={float(\"$t1\") - float(\"$t0\"):.3f}')"
grep -E "Tier-2/3|MetalTimer|PhaseTimer" "${OUT}/Log.out" || true

echo "=== 4. 0-DIFF & BAM Byte Verification vs STAR_cpu (GRCh38 2M) ==="
for f in SJ.out.tab ReadsPerGene.out.tab; do
    d=$(diff -u "/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/${f}" "${OUT}/${f}" | wc -l || true)
    echo "s6d DIFF ${f} = ${d}"
done
dc=$(diff -u <(sort /tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Chimeric.out.junction) <(sort "${OUT}/Chimeric.out.junction") | wc -l || true)
echo "s6d DIFF Chimeric.out.junction(sorted) = ${dc}"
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
n2, h2 = bam_body_sha("/tmp/gpubio_run/e2e_runs/grch38_s6d_16t_2m/Aligned.sortedByCoord.out.bam")
print(f"s6d BAM_BODY cpu=({n1}, {h1}) gpu=({n2}, {h2}) SAME_BYTES={n1==n2} BIT_EXACT={n1==n2 and h1==h2}")
PYEOF

echo "=== 5. Steady-State Full Human 28.6GB GRCh38 8M PE150 (16T NUMA0) ==="
R1_8M="${R1_2M},${R1_2M},${R1_2M},${R1_2M}"
R2_8M="${R2_2M},${R2_2M},${R2_2M},${R2_2M}"
OUT8="/tmp/gpubio_run/e2e_runs/grch38_s6d_16t_8m"
TMP8="/tmp/gpubio_run/tmp_grch38_s6d_16t_8m"
rm -rf "$OUT8" "$TMP8"; mkdir -p "$OUT8"
t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s6d \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn "$R1_8M" "$R2_8M" \
    --outFileNamePrefix "${OUT8}/" \
    --outTmpDir "$TMP8" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 >/dev/null 2>&1
t1=$(date +%s.%N)
python3 -c "w=float(\"$t1\")-float(\"$t0\"); print(f's6d_16t_8m_WALL_S={w:.3f} ({8e6/w*3600/1e6:.1f} M reads/hr)')"
grep -E "Tier-2/3|MetalTimer|PhaseTimer" "${OUT8}/Log.out" || true
REMOTE_EOF
