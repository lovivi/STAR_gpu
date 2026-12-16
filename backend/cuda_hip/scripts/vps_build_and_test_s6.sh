#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"
SCP="scp -o StrictHostKeyChecking=no -P 22 -i ~/.ssh/id_ed25519"

echo "=== 1. Syncing Strike 6 Patcher to RTX 4090 48GB ==="
$SCP backend/cuda_hip/star_bridge/apply_stitch_opts.py root@vps-nvidia.example.com:/tmp/gpubio_run/backend/cuda_hip/star_bridge/

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH

echo "=== 2. Applying Strike 6 & Building STAR_cuda_s6 ==="
cd /tmp/gpubio_run/star_gpu/source
python3 /tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_stitch_opts.py /tmp/gpubio_run/star_gpu/source
rm -f STAR
make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR
cp STAR /tmp/gpubio_run/STAR_cuda_s6

echo "=== 3. Running Full Human 28.6GB GRCh38 2M (Strike 6, 16T NUMA0) ==="
R1="/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq"
R2="/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq"
OUT="/tmp/gpubio_run/e2e_runs/grch38_s6_16t_2m"
TMP="/tmp/gpubio_run/tmp_grch38_s6_16t_2m"
rm -rf "$OUT" "$TMP"
mkdir -p "$OUT"

t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full GPUBIO_DIAG_STITCH=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s6 \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn "$R1" "$R2" \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 2>&1 | grep -E "StitchDiag|Tier-2/3|MetalTimer|PhaseTimer|CpuThreadMs" || true
t1=$(date +%s.%N)
python3 -c "print(f's6_16t_2m_WALL_S={float(\"$t1\") - float(\"$t0\"):.3f}')"
grep -E "Tier-2/3|MetalTimer|PhaseTimer" "${OUT}/Log.out" || true

echo "=== 4. 0-DIFF & BIT-EXACT Verification vs STAR_cpu (GRCh38 2M) ==="
for f in SJ.out.tab ReadsPerGene.out.tab; do
    d=$(diff -u "/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/${f}" "${OUT}/${f}" | wc -l || true)
    echo "s6 DIFF ${f} = ${d}"
done
dc=$(diff -u <(sort /tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Chimeric.out.junction) <(sort "${OUT}/Chimeric.out.junction") | wc -l || true)
echo "s6 DIFF Chimeric.out.junction(sorted) = ${dc}"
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
n2, h2 = bam_body_sha("/tmp/gpubio_run/e2e_runs/grch38_s6_16t_2m/Aligned.sortedByCoord.out.bam")
print(f"s6 BAM_BODY cpu=({n1}, {h1}) gpu=({n2}, {h2}) SAME_BYTES={n1==n2} BIT_EXACT={n1==n2 and h1==h2}")
PYEOF

echo "=== 5. Also Test 32T NUMA0 on GRCh38 2M ==="
OUT32="/tmp/gpubio_run/e2e_runs/grch38_s6_32t_2m"
TMP32="/tmp/gpubio_run/tmp_grch38_s6_32t_2m"
rm -rf "$OUT32" "$TMP32"
mkdir -p "$OUT32"
t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s6 \
    --useMetal Yes --runThreadN 32 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn "$R1" "$R2" \
    --outFileNamePrefix "${OUT32}/" \
    --outTmpDir "$TMP32" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 >/dev/null 2>&1
t1=$(date +%s.%N)
python3 -c "print(f's6_32t_2m_WALL_S={float(\"$t1\") - float(\"$t0\"):.3f}')"
grep -E "PhaseTimer" "${OUT32}/Log.out" || true
REMOTE_EOF
