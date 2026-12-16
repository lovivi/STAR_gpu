#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@vps-cleanup.example.com}"
VPS_PORT="${VPS_PORT:-17831}"
SSH_KEY="${SSH_KEY:-$ROOT/id_ed25519}"
REMOTE_DIR="${REMOTE_DIR:-/tmp/gpubio_run}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=10 -p "$VPS_PORT" -i "$SSH_KEY")

echo "[1/3] Syncing updated adapter and rebuilding STAR_cuda_hip..."
rsync -az --delete \
    --exclude 'build/' --exclude '.vps_bridge/' --exclude '._*' \
    -e "ssh ${SSH_OPTS[*]}" \
    "$ROOT/backend/cuda_hip/" \
    "$VPS_HOST:$REMOTE_DIR/backend/cuda_hip/"

ssh "${SSH_OPTS[@]}" "$VPS_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'REMOTE_REBUILD_EOF'
set -euo pipefail
cmake --build "$REMOTE_DIR/build_cuda" --target gpubio_cuda_hip_backend -j32
cd "$REMOTE_DIR/star_gpu/source"
rm -f StarMetalPipeline.o STAR
make -j64 CXXFLAGSextra="-I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda/lib64 -lcudart -fopenmp" \
     STAR
cp STAR "$REMOTE_DIR/STAR_cuda_hip"
REMOTE_REBUILD_EOF

echo "[2/3] Running 500K + 2M (4-file streaming) E2E Benchmark on RTX 4080S 32GB..."
ssh "${SSH_OPTS[@]}" "$VPS_HOST" "REMOTE_DIR=$REMOTE_DIR bash -s" << 'REMOTE_2M_EOF'
set -euo pipefail
BENCH="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_runs_v2"
rm -rf "$OUT" && mkdir -p "$OUT"
R1="$BENCH/tumor_500k_R1.fq"
R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"
R2_2M="$R2,$R2,$R2,$R2"

COMMON_500K="--genomeDir $BENCH/idx --readFilesIn $R1 $R2 --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
COMMON_2M="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"

run_case() {
    local label="$1"
    local bin="$2"
    local threads="$3"
    local common="$4"
    local extra="$5"
    local tag="$6"
    local tier_env="$7"
    rm -rf "$OUT/$tag" "$REMOTE_DIR/tmp_$tag"
    mkdir -p "$OUT/$tag"
    local t0 t1 elapsed
    t0=$(date +%s.%N)
    env $tier_env "$bin" --runThreadN "$threads" $common $extra \
        --outTmpDir "$REMOTE_DIR/tmp_$tag" --outFileNamePrefix "$OUT/$tag/" >/dev/null 2>&1
    t1=$(date +%s.%N)
    elapsed=$(python3 -c "print(f'{float($t1) - float($t0):.3f}')")
    printf "%-48s | %7s s\n" "$label" "$elapsed"
    rm -rf "$REMOTE_DIR/tmp_$tag"
}

echo "=== 500K PE150 (Compact+SkipCert D2H) ==="
run_case "500K RTX 4080S Tier 1 Full (16T, None)"       "$REMOTE_DIR/STAR_cuda_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype None"  "t1_500k_none"  "GPUBIO_CUDA_TIER=full"
run_case "500K RTX 4080S Tier 1 Full (16T, SAM)"        "$REMOTE_DIR/STAR_cuda_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype SAM"   "t1_500k_sam"   "GPUBIO_CUDA_TIER=full"
run_case "500K RTX 4080S Tier 1 Full (16T, BAM Sort)"   "$REMOTE_DIR/STAR_cuda_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate" "t1_500k_bsort" "GPUBIO_CUDA_TIER=full"

echo ""
echo "=== 2,000,000 PE150 Pairs (4,000,000 Mates, 4-File Streaming) ==="
ulimit -n 8192 2>/dev/null || true
BSORT_EXTRA="--limitBAMsortRAM 4000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"
run_case "2M Vanilla CPU STAR 2.7.11b (8T,  BAM Sort)"  "$REMOTE_DIR/STAR_cpu"      8  "$COMMON_2M"   "$BSORT_EXTRA" "cpu8_2m_bsort"  ""
run_case "2M Vanilla CPU STAR 2.7.11b (16T, BAM Sort)"  "$REMOTE_DIR/STAR_cpu"      16 "$COMMON_2M"   "$BSORT_EXTRA" "cpu16_2m_bsort" ""
run_case "2M RTX 4080S Tier 1 Full (16T, None)"         "$REMOTE_DIR/STAR_cuda_hip" 16 "$COMMON_2M"   "--useMetal Yes --chimOutType Junctions --outSAMtype None"  "t1_2m_none"    "GPUBIO_CUDA_TIER=full"
run_case "2M RTX 4080S Tier 1 Full (16T, BAM Sort)"     "$REMOTE_DIR/STAR_cuda_hip" 16 "$COMMON_2M"   "--useMetal Yes $BSORT_EXTRA" "t1_2m_bsort" "GPUBIO_CUDA_TIER=full"
run_case "2M RTX 4080S Tier 2A Hybrid50 (16T, BAM Sort)" "$REMOTE_DIR/STAR_cuda_hip" 16 "$COMMON_2M"  "--useMetal Yes $BSORT_EXTRA" "t2a_2m_bsort" "GPUBIO_CUDA_TIER=hybrid50"
run_case "2M RTX 4080S Tier 2B MappedSA (16T, BAM Sort)" "$REMOTE_DIR/STAR_cuda_hip" 16 "$COMMON_2M"  "--useMetal Yes $BSORT_EXTRA" "t2b_2m_bsort" "GPUBIO_CUDA_TIER=mapped"

echo ""
echo "=== 2M Strict 0-DIFF Parity Verification vs Vanilla CPU STAR 2.7.11b (16T) ==="
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab"           "$OUT/t1_2m_bsort/SJ.out.tab"           && echo "[PASS] 2M Tier 1 SJ.out.tab            0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/t1_2m_bsort/ReadsPerGene.out.tab" && echo "[PASS] 2M Tier 1 ReadsPerGene.out.tab  0 DIFF"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/t1_2m_bsort/Chimeric.out.junction") && echo "[PASS] 2M Tier 1 Chimeric.out.junction 0 DIFF ($(wc -l < "$OUT/t1_2m_bsort/Chimeric.out.junction") lines)"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab"           "$OUT/t2a_2m_bsort/SJ.out.tab"          && echo "[PASS] 2M Tier 2A SJ.out.tab           0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab"           "$OUT/t2b_2m_bsort/SJ.out.tab"          && echo "[PASS] 2M Tier 2B SJ.out.tab           0 DIFF"

echo ""
echo "=== 500K & 2M GPU Pipeline Timers (Compact D2H) ==="
grep -E "Metal|PhaseTimer|MetalTimer" "$OUT/t1_500k_none/Log.out" | tail -n 5 || true
grep -E "Metal|PhaseTimer|MetalTimer" "$OUT/t1_2m_bsort/Log.out" | tail -n 5 || true
df -h / | tail -n 1
REMOTE_2M_EOF
