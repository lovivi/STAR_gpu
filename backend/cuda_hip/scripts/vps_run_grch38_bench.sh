#!/usr/bin/env bash
set -euo pipefail

SSH_CMD="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH_CMD 'bash -s' << 'REMOTE_EOF'
set -euo pipefail

for _i in $(seq 1 36); do
    [ -f /tmp/gpubio_run/grch38/READY ] && break
    sleep 5
done
if [ ! -f /tmp/gpubio_run/grch38/READY ]; then
    echo "=== GRCh38 NOT READY AFTER 180s ==="
    ls -lh /tmp/gpubio_run/grch38/idx/ | tail -n 15
    tail -n 12 /tmp/gpubio_run/grch38/prep.log
    exit 0
fi

echo "=== GRCh38 28.6 GB INDEX READY ==="
ls -lh /tmp/gpubio_run/grch38/idx/ | grep -E "Genome$|SA$|SAindex$"

R1="/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq"
R2="/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq,/tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq"
GDIR="/tmp/gpubio_run/grch38/idx"

run_one() {
    local label="$1"
    local bin="$2"
    local extra="$3"
    local out="/tmp/gpubio_run/e2e_runs/grch38_${label}"
    local tmp="/tmp/gpubio_run/tmp_grch38_${label}"
    rm -rf "$out" "$tmp"
    mkdir -p "$out"
    echo "=== Running ${label} (16T NUMA0, Full Human 28.6GB GRCh38 2M PE150) ==="
    local t0 t1
    t0=$(date +%s.%N)
    env GPUBIO_CUDA_TIER=full GPUBIO_DIAG_FAST=1 taskset -c 0-31 "$bin" \
        $extra --runThreadN 16 \
        --genomeDir "$GDIR" \
        --readFilesIn "$R1" "$R2" \
        --outFileNamePrefix "${out}/" \
        --outTmpDir "$tmp" \
        --outSAMtype BAM SortedByCoordinate \
        --quantMode GeneCounts \
        --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
        --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
        --limitBAMsortRAM 16000000000
    t1=$(date +%s.%N)
    python3 -c "print(f'${label}_WALL_S={float(\"$t1\") - float(\"$t0\"):.3f}')"
    grep -E "Tier-2/3|MetalTimer|PhaseTimer|FastDiag" "${out}/Log.out" || true
}

if [ ! -f /tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Aligned.sortedByCoord.out.bam ]; then
    run_one "cpu16_2m" "/tmp/gpubio_run/STAR_cpu" ""
else
    echo "=== Reusing existing grch38_cpu16_2m golden baseline ==="
fi

run_one "s5b_16t_2m" "/tmp/gpubio_run/STAR_cuda_s5b" "--useMetal Yes"
run_one "s5c_16t_2m" "/tmp/gpubio_run/STAR_cuda_s5c" "--useMetal Yes"

echo "=== 0-DIFF & BIT-EXACT Verification vs STAR_cpu (GRCh38 2M) ==="
for tag in s5b_16t_2m s5c_16t_2m; do
    echo "--- Verifying ${tag} ---"
    for f in SJ.out.tab ReadsPerGene.out.tab; do
        d=$(diff -u "/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/${f}" "/tmp/gpubio_run/e2e_runs/grch38_${tag}/${f}" | wc -l)
        echo "${tag} DIFF ${f} = ${d}"
    done
    dc=$(diff -u <(sort /tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Chimeric.out.junction) <(sort "/tmp/gpubio_run/e2e_runs/grch38_${tag}/Chimeric.out.junction") | wc -l)
    echo "${tag} DIFF Chimeric.out.junction(sorted) = ${dc}"
    python3 - "$tag" << 'PYEOF'
import sys, gzip, struct, hashlib
tag = sys.argv[1]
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
n2, h2 = bam_body_sha(f"/tmp/gpubio_run/e2e_runs/grch38_{tag}/Aligned.sortedByCoord.out.bam")
print(f"{tag} BAM_BODY cpu=({n1}, {h1}) gpu=({n2}, {h2}) BIT_EXACT={n1==n2 and h1==h2}")
PYEOF
done
REMOTE_EOF
