#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@vps-cleanup.example.com}"
VPS_PORT="${VPS_PORT:-17831}"
SSH_KEY="${SSH_KEY:-$ROOT/id_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-/tmp/gpubio_run}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=10 -p "$VPS_PORT" -i "$SSH_KEY")

echo "[1/5] Syncing backend/cuda_hip/ & gen_e2e_tumor_bench.cpp to VPS..."
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "mkdir -p $REMOTE_DIR/backend/cuda_hip $REMOTE_DIR/tools"
rsync -az --delete \
    --exclude 'build/' --exclude '.vps_bridge/' --exclude '._*' \
    -e "ssh ${SSH_OPTS[*]}" \
    "$ROOT/backend/cuda_hip/" \
    "$VPS_HOST:$REMOTE_DIR/backend/cuda_hip/"
rsync -az \
    -e "ssh ${SSH_OPTS[*]}" \
    "$ROOT/mac_metal/tools/gen_e2e_tumor_bench.cpp" \
    "$VPS_HOST:$REMOTE_DIR/tools/gen_e2e_tumor_bench.cpp"

echo "[2/5] Building libgpubio_cuda_hip_backend.a on VPS..."
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'REMOTE_LIB_EOF'
set -euo pipefail
cmake -S "$REMOTE_DIR/backend/cuda_hip" -B "$REMOTE_DIR/build_cuda" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTAR_SRC_DIR="$REMOTE_DIR/star_vanilla/source" \
    -DSTAR_CORE_LIB="$REMOTE_DIR/libstar_core.a"
cmake --build "$REMOTE_DIR/build_cuda" --target gpubio_cuda_hip_backend -j32
REMOTE_LIB_EOF

echo "[3/5] Exporting STAR f71efbd to ephemeral /tmp/gpubio_run/star_gpu and building STAR_cuda_hip..."
HAS_GPU_STAR=$(ssh "${SSH_OPTS[@]}" "$VPS_HOST" "[ -f $REMOTE_DIR/star_gpu/source/STAR ] && echo 1 || echo 0")
if [ "$HAS_GPU_STAR" = "0" ]; then
    ssh "${SSH_OPTS[@]}" "$VPS_HOST" "rm -rf $REMOTE_DIR/star_gpu && mkdir -p $REMOTE_DIR/star_gpu"
    git -C "$ROOT/third_party/STAR" archive f71efbd source | ssh "${SSH_OPTS[@]}" "$VPS_HOST" "tar -xf - -C $REMOTE_DIR/star_gpu"
fi
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'REMOTE_STAR_GPU_EOF'
set -euo pipefail
cd "$REMOTE_DIR/star_gpu/source"

# Point StarMetalPipeline.cpp & Makefile to our Linux CUDA/HIP adapter header
python3 - << 'PYEOF'
import os
rdir = os.environ["REMOTE_DIR"]
with open("StarMetalPipeline.cpp", "r") as f:
    s = f.read()
s = s.replace('#include "../../../mac_metal/include/metal_align_backend.hpp"',
              f'#include "{rdir}/backend/cuda_hip/star_bridge/metal_align_backend.hpp"')
with open("StarMetalPipeline.cpp", "w") as f:
    f.write(s)

with open("Makefile", "r") as f:
    m = f.read()
m = m.replace("../../../mac_metal/include/metal_align_backend.hpp",
              f"{rdir}/backend/cuda_hip/star_bridge/metal_align_backend.hpp")
m = m.replace("../../../mac_metal/include/star_mmp_ops.hpp",
              f"{rdir}/backend/cuda_hip/include/star_mmp_ops_gpu.cuh")
m = m.replace("-DCOMPILE_FOR_MAC", "")
with open("Makefile", "w") as f:
    f.write(m)

data = open("parametersDefault", "rb").read()
with open("parametersDefault.xxd", "w") as f:
    f.write("unsigned char parametersDefault[] = {\n")
    for i in range(0, len(data), 12):
        f.write("  " + ", ".join(f"0x{b:02x}" for b in data[i:i+12]) + ",\n")
    f.write("};\nunsigned int parametersDefault_len = " + str(len(data)) + ";\n")
PYEOF

# Enable BGZF_MT in htslib for Linux multi-thread BAM compression
sed -i 's/CFLAGS   = -g -Wall -O2/CFLAGS   = -O3 -DBGZF_MT -Wall/' htslib/Makefile || true
make -C htslib clean >/dev/null 2>&1 || true
make -C htslib lib-static -j32 >/dev/null

rm -f StarMetalPipeline.o STAR
make -j64 CXXFLAGSextra="-I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda/lib64 -lcudart -fopenmp" \
     STAR
cp STAR "$REMOTE_DIR/STAR_cuda_hip"
echo "STAR_CUDA_HIP_BUILT_OK"
REMOTE_STAR_GPU_EOF

echo "[4/5] Generating 32 MB Tumor RNA-seq 500K PE150 Benchmark on VPS..."
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'REMOTE_GEN_EOF'
set -euo pipefail
BENCH="$REMOTE_DIR/e2e_32mb_bench"
mkdir -p "$BENCH/idx"
if [ ! -f "$BENCH/tumor_500k_R1.fq" ]; then
    g++ -O3 -std=c++17 "$REMOTE_DIR/tools/gen_e2e_tumor_bench.cpp" -o "$REMOTE_DIR/tools/gen_e2e_tumor_bench"
    "$REMOTE_DIR/tools/gen_e2e_tumor_bench" "$BENCH" 500000 "$REMOTE_DIR/STAR_cpu"
fi
if [ ! -f "$BENCH/idx/SA" ]; then
    rm -rf "$REMOTE_DIR/tmp_idx"
    "$REMOTE_DIR/STAR_cpu" --runMode genomeGenerate --runThreadN 32 --outTmpDir "$REMOTE_DIR/tmp_idx" \
        --genomeDir "$BENCH/idx" --genomeFastaFiles "$BENCH/ref.fa" --sjdbGTFfile "$BENCH/genes.gtf" \
        --sjdbOverhang 149 --genomeSAindexNbases 12 --genomeSAsparseD 1 > "$BENCH/idx_build.log" 2>&1
    rm -rf "$REMOTE_DIR/tmp_idx"
fi
du -sh "$BENCH"
REMOTE_GEN_EOF

echo "[5/5] Running E2E Linux CPU (8T/16T/32T) vs RTX 4080S 32GB (Tier 1 / Tier 2A / Tier 2B) + 0-DIFF Parity..."
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'REMOTE_RUN_EOF'
set -euo pipefail
BENCH="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_runs"
rm -rf "$OUT" && mkdir -p "$OUT"
COMMON="--genomeDir $BENCH/idx --readFilesIn $BENCH/tumor_500k_R1.fq $BENCH/tumor_500k_R2.fq --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"

run_case() {
    local label="$1"
    local bin="$2"
    local threads="$3"
    local extra="$4"
    local tag="$5"
    local tier_env="$6"
    rm -rf "$OUT/$tag" "$REMOTE_DIR/tmp_$tag"
    mkdir -p "$OUT/$tag"
    local t0 t1 elapsed
    t0=$(date +%s.%N)
    env $tier_env "$bin" --runThreadN "$threads" $COMMON $extra \
        --outTmpDir "$REMOTE_DIR/tmp_$tag" --outFileNamePrefix "$OUT/$tag/" >/dev/null 2>&1
    t1=$(date +%s.%N)
    elapsed=$(python3 -c "print(f'{float($t1) - float($t0):.3f}')")
    printf "%-42s | %7s s\n" "$label" "$elapsed"
    rm -rf "$REMOTE_DIR/tmp_$tag"
}

echo "=== 500,000 PE150 Pairs (1,000,000 Mates) E2E Wall-Clock Comparison ==="
run_case "Vanilla CPU STAR 2.7.11b (8T,  None)"     "$REMOTE_DIR/STAR_cpu"      8  "--chimOutType Junctions --outSAMtype None"                  "cpu8_none"    ""
run_case "Vanilla CPU STAR 2.7.11b (16T, None)"     "$REMOTE_DIR/STAR_cpu"      16 "--chimOutType Junctions --outSAMtype None"                  "cpu16_none"   ""
run_case "Vanilla CPU STAR 2.7.11b (32T, None)"     "$REMOTE_DIR/STAR_cpu"      32 "--chimOutType Junctions --outSAMtype None"                  "cpu32_none"   ""
run_case "Vanilla CPU STAR 2.7.11b (16T, SAM)"      "$REMOTE_DIR/STAR_cpu"      16 "--chimOutType Junctions --outSAMtype SAM"                   "cpu16_sam"    ""
run_case "Vanilla CPU STAR 2.7.11b (16T, BAM Sort)" "$REMOTE_DIR/STAR_cpu"      16 "--chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate" "cpu16_bsort" ""

# Warmup GPU once
env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda_hip" --useMetal Yes --runThreadN 16 $COMMON \
    --chimOutType Junctions --outSAMtype None --outTmpDir "$REMOTE_DIR/tmp_warm" --outFileNamePrefix "$OUT/warm/" >/dev/null 2>&1 || true
rm -rf "$OUT/warm" "$REMOTE_DIR/tmp_warm"

run_case "RTX 4080S Tier 1 Full (16T, None)"        "$REMOTE_DIR/STAR_cuda_hip" 16 "--useMetal Yes --chimOutType Junctions --outSAMtype None"   "gpu_t1_none"  "GPUBIO_CUDA_TIER=full"
run_case "RTX 4080S Tier 1 Full (16T, SAM)"         "$REMOTE_DIR/STAR_cuda_hip" 16 "--useMetal Yes --chimOutType Junctions --outSAMtype SAM"    "gpu_t1_sam"   "GPUBIO_CUDA_TIER=full"
run_case "RTX 4080S Tier 1 Full (16T, BAM Unsort)"  "$REMOTE_DIR/STAR_cuda_hip" 16 "--useMetal Yes --chimOutType Junctions WithinBAM --outSAMtype BAM Unsorted" "gpu_t1_buns" "GPUBIO_CUDA_TIER=full"
run_case "RTX 4080S Tier 1 Full (16T, BAM Sort)"    "$REMOTE_DIR/STAR_cuda_hip" 16 "--useMetal Yes --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate" "gpu_t1_bsort" "GPUBIO_CUDA_TIER=full"
run_case "RTX 4080S Tier 2A Hybrid50 (16T, None)"   "$REMOTE_DIR/STAR_cuda_hip" 16 "--useMetal Yes --chimOutType Junctions --outSAMtype None"   "gpu_t2a_none" "GPUBIO_CUDA_TIER=hybrid50"
run_case "RTX 4080S Tier 2B MappedSA (16T, None)"   "$REMOTE_DIR/STAR_cuda_hip" 16 "--useMetal Yes --chimOutType Junctions --outSAMtype None"   "gpu_t2b_none" "GPUBIO_CUDA_TIER=mapped"

echo ""
echo "=== Strict 0-DIFF Parity Verification vs Vanilla CPU STAR 2.7.11b (16T) ==="
diff -q "$OUT/cpu16_none/SJ.out.tab"            "$OUT/gpu_t1_none/SJ.out.tab"            && echo "[PASS] Tier 1 SJ.out.tab             0 DIFF"
diff -q "$OUT/cpu16_none/ReadsPerGene.out.tab"  "$OUT/gpu_t1_none/ReadsPerGene.out.tab"  && echo "[PASS] Tier 1 ReadsPerGene.out.tab   0 DIFF"
diff -q <(sort "$OUT/cpu16_none/Chimeric.out.junction") <(sort "$OUT/gpu_t1_none/Chimeric.out.junction") && echo "[PASS] Tier 1 Chimeric.out.junction  0 DIFF ($(wc -l < "$OUT/gpu_t1_none/Chimeric.out.junction") lines)"
diff -q <(grep -v '^@' "$OUT/cpu16_sam/Aligned.out.sam" | sort) <(grep -v '^@' "$OUT/gpu_t1_sam/Aligned.out.sam" | sort) && echo "[PASS] Tier 1 Aligned.out.sam        0 DIFF ($(grep -vc '^@' "$OUT/gpu_t1_sam/Aligned.out.sam") records)"
diff -q "$OUT/cpu16_none/SJ.out.tab"            "$OUT/gpu_t2a_none/SJ.out.tab"           && echo "[PASS] Tier 2A Hybrid50 SJ.out.tab   0 DIFF"
diff -q "$OUT/cpu16_none/ReadsPerGene.out.tab"  "$OUT/gpu_t2a_none/ReadsPerGene.out.tab" && echo "[PASS] Tier 2A Hybrid50 GeneCounts   0 DIFF"
diff -q "$OUT/cpu16_none/SJ.out.tab"            "$OUT/gpu_t2b_none/SJ.out.tab"           && echo "[PASS] Tier 2B MappedSA SJ.out.tab   0 DIFF"
diff -q "$OUT/cpu16_none/ReadsPerGene.out.tab"  "$OUT/gpu_t2b_none/ReadsPerGene.out.tab" && echo "[PASS] Tier 2B MappedSA GeneCounts   0 DIFF"

echo ""
echo "=== GPU Pipeline Internal Timer (Tier 1 None & BAM Sort) ==="
grep -E "Metal|PhaseTimer|MetalTimer" "$OUT/gpu_t1_none/Log.out" | tail -n 6 || true
grep -E "Metal|PhaseTimer|MetalTimer" "$OUT/gpu_t1_bsort/Log.out" | tail -n 6 || true
df -h / | tail -n 1
REMOTE_RUN_EOF
