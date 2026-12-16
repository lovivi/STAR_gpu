#!/usr/bin/env bash
# Full Human 28.6GB GRCh38.p14 + GENCODE v47 Benchmark & 0-DIFF Verification on song@127.0.0.1
# Hardware: Ryzen 9 9950X (16C/32T) + RTX 4090 D 48GB (sm_89, CUDA 12.0)
set -euo pipefail
export COPYFILE_DISABLE=1

HOST="${LAN_HOST:-song@127.0.0.1}"
SSH_KEY="${SSH_KEY:-/Users/user/.ssh/id_ed25519}"
TAG="${1:-s16}"
RUN_CPU="${RUN_CPU:-0}"

ssh -o StrictHostKeyChecking=no -i "$SSH_KEY" "$HOST" "TAG=$TAG RUN_CPU=$RUN_CPU bash -s" << 'REMOTE_EOF'
set -euo pipefail
export PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/bin:$HOME/work/gpubio_cuda_hip/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/lib64:${LD_LIBRARY_PATH:-}"
RDIR="$HOME/work/gpubio_cuda_hip"
GDIR="$RDIR/grch38"

if [ ! -f "$GDIR/READY" ]; then
    echo "NOT_READY_YET"
    tail -n 10 "$GDIR/prep.log" 2>/dev/null || true
    exit 2
fi

R1="$GDIR/reads/grch38_500k_R1.fq,$GDIR/reads/grch38_500k_R1.fq,$GDIR/reads/grch38_500k_R1.fq,$GDIR/reads/grch38_500k_R1.fq"
R2="$GDIR/reads/grch38_500k_R2.fq,$GDIR/reads/grch38_500k_R2.fq,$GDIR/reads/grch38_500k_R2.fq,$GDIR/reads/grch38_500k_R2.fq"
COMMON="--genomeDir $GDIR/idx --readFilesIn $R1 $R2 --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --limitBAMsortRAM 16000000000"

CPU_OUT="$RDIR/e2e_runs/grch38_cpu16_2m"
if [ "$RUN_CPU" = "1" ] || [ ! -f "$CPU_OUT/Aligned.sortedByCoord.out.bam" ]; then
    echo "=== [1/3] Running Golden STAR_cpu 16T (GRCh38 2M, warm) ==="
    rm -rf "$CPU_OUT" "$RDIR/tmp_cpu16_g38" && mkdir -p "$CPU_OUT"
    t0=$(date +%s.%N)
    "$RDIR/STAR_cpu" --runThreadN 16 $COMMON --outTmpDir "$RDIR/tmp_cpu16_g38" --outFileNamePrefix "$CPU_OUT/" >/dev/null 2>&1
    t1=$(date +%s.%N)
    rm -rf "$RDIR/tmp_cpu16_g38"
    python3 -c "print(f'GRCH38_2M_CPU16_WALL={float($t1)-float($t0):.3f}s')"
fi

GPU_OUT="$RDIR/e2e_runs/grch38_${TAG}_16t_2m"
echo "=== [2/3] Running STAR_cuda_${TAG} 16T (GRCh38 2M, RTX 4090 D 48GB) ==="
rm -rf "$GPU_OUT" "$RDIR/tmp_${TAG}_g38" && mkdir -p "$GPU_OUT"
t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 GPUBIO_DIAG_FAST=1 "$RDIR/STAR_cuda_${TAG}" \
    --useMetal Yes --runThreadN 16 $COMMON --outTmpDir "$RDIR/tmp_${TAG}_g38" --outFileNamePrefix "$GPU_OUT/" >/dev/null 2>&1
t1=$(date +%s.%N)
rm -rf "$RDIR/tmp_${TAG}_g38"
python3 -c "print(f'GRCH38_2M_GPU16_${TAG}_WALL={float($t1)-float($t0):.3f}s')"
grep -E "Tier-2/3|MetalTimer|PhaseTimer|FastDiag|MraDiag" "$GPU_OUT/Log.out" || true

echo "=== [3/3] 0-DIFF & Exact BAM Body Check vs STAR_cpu ==="
for f in SJ.out.tab ReadsPerGene.out.tab; do
    d=$(diff -u "$CPU_OUT/${f}" "$GPU_OUT/${f}" | wc -l || true)
    echo "${TAG} DIFF ${f} = ${d}"
done
dc=$(diff -u <(sort "$CPU_OUT/Chimeric.out.junction") <(sort "$GPU_OUT/Chimeric.out.junction") | wc -l || true)
echo "${TAG} DIFF Chimeric.out.junction(sorted) = ${dc}"

python3 - << PYEOF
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
n1, h1 = bam_body_sha("$CPU_OUT/Aligned.sortedByCoord.out.bam")
n2, h2 = bam_body_sha("$GPU_OUT/Aligned.sortedByCoord.out.bam")
print(f"${TAG} BAM_BODY cpu=({n1}, {h1}) gpu=({n2}, {h2}) DELTA={n2-n1} BIT_EXACT={n1==n2 and h1==h2}")
PYEOF
REMOTE_EOF
