#!/usr/bin/env bash
# Fast incremental optimization iteration on AMD RX 7900 XTX (~20s per round!)
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@amd-hip.example.com}"
VPS_PORT="${VPS_PORT:-22}"
SSH_KEY="${SSH_KEY:-$ROOT/id_ed25519}"
REMOTE_DIR="/tmp/gpubio_run"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

TMP_PKG="/tmp/gpubio_hip_iter_$$"
mkdir -p "$TMP_PKG"
trap 'rm -rf "$TMP_PKG"' EXIT

tar -czf "$TMP_PKG/cuda_hip.tgz" -C "$ROOT" \
    --exclude='backend/cuda_hip/build' \
    --exclude='backend/cuda_hip/.vps_bridge' \
    --exclude='._*' \
    backend/cuda_hip

cat << 'REMOTE_ITER_EOF' > "$TMP_PKG/run_iter.sh"
#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/rocm/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"

echo "=== [1/3] Compiling HIP backend with RDNA3 gfx1100 resource usage report ==="
hipcc -x hip -O3 -fPIC -std=c++17 --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 \
    -Rpass-analysis=kernel-resource-usage \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/backend/cuda_hip/kernels" \
    -c "$REMOTE_DIR/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
    -o "$REMOTE_DIR/build_hip/cuda_hip_align_backend.o" 2> "$REMOTE_DIR/build_hip/hipcc.log" || { cat "$REMOTE_DIR/build_hip/hipcc.log"; exit 1; }
grep -E "Function Name:|VGPRs:|ScratchSize|Occupancy|Spill|LDS Size" "$REMOTE_DIR/build_hip/hipcc.log" | head -n 45 || true
ar rcs "$REMOTE_DIR/build_hip/libgpubio_hip_backend.a" "$REMOTE_DIR/build_hip/cuda_hip_align_backend.o"

g++ -O3 -std=c++17 -fopenmp \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/star_vanilla/source" \
    -I"$REMOTE_DIR/star_vanilla/source/htslib" \
    "$REMOTE_DIR/backend/cuda_hip/tests/bench_dram_scale_cuda_hip.cpp" \
    "$REMOTE_DIR/build_hip/libgpubio_hip_backend.a" \
    "$REMOTE_DIR/libstar_core.a" \
    "$REMOTE_DIR/star_vanilla/source/htslib/libhts.a" \
    -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lz -lpthread \
    -o "$REMOTE_DIR/build_hip/bench_dram_scale_hip"

echo "=== [2/3] Running bench_dram_scale_hip (500K PE150) ==="
"$REMOTE_DIR/build_hip/bench_dram_scale_hip" "$REMOTE_DIR/dram_bench" "$REMOTE_DIR/STAR_cpu" 32 500000

echo "=== [3/3] Rebuilding STAR_hip & Running 500K + 2M E2E + 0-DIFF ==="
cd "$REMOTE_DIR/star_gpu/source"
rm -f StarMetalPipeline.o STAR
make -j16 CXXFLAGSextra="-O3 -march=native -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_hip/libgpubio_hip_backend.a -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -fopenmp" \
     STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_hip"

BENCH="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_hip_runs"
R1="$BENCH/tumor_500k_R1.fq"
R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"
R2_2M="$R2,$R2,$R2,$R2"
COMMON_500K="--genomeDir $BENCH/idx --readFilesIn $R1 $R2 --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
COMMON_2M="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
BSORT="--limitBAMsortRAM 4000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"
ulimit -n 8192 2>/dev/null || true

run_case() {
    local label="$1" bin="$2" th="$3" com="$4" ext="$5" tag="$6" envv="$7"
    rm -rf "$OUT/$tag" "$REMOTE_DIR/tmp_$tag"
    mkdir -p "$OUT/$tag"
    local t0 t1 el
    t0=$(date +%s.%N)
    env $envv "$bin" --runThreadN "$th" $com $ext --outTmpDir "$REMOTE_DIR/tmp_$tag" --outFileNamePrefix "$OUT/$tag/" >/dev/null 2>&1
    t1=$(date +%s.%N)
    el=$(python3 -c "print(f'{float($t1)-float($t0):.3f}')")
    printf "%-50s | %7s s\n" "$label" "$el"
    rm -rf "$REMOTE_DIR/tmp_$tag"
}

run_case "500K RX 7900 XTX Pinned-Raw (16T, None)"            "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "hip_r4_500_none" "GPUBIO_CUDA_TIER=full GPUBIO_CUDA_COMPACT=0"
run_case "500K RX 7900 XTX Pinned-Raw (16T, BAM Sort)"        "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes $BSORT" "hip_r4_500_bsort" "GPUBIO_CUDA_TIER=full GPUBIO_CUDA_COMPACT=0"
run_case "2M RX 7900 XTX Pinned-Raw (16T, None)"              "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "hip_r4_2m_none" "GPUBIO_CUDA_TIER=full GPUBIO_CUDA_COMPACT=0"
run_case "2M RX 7900 XTX Pinned-Raw (16T, BAM Sort)"          "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_r4_2m_bsort" "GPUBIO_CUDA_TIER=full GPUBIO_CUDA_COMPACT=0"
run_case "2M RX 7900 XTX Pinned-Compact (16T, BAM Sort)"      "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_r4_2m_cmp_bsort" "GPUBIO_CUDA_TIER=full GPUBIO_CUDA_COMPACT=1"
run_case "2M RX 7900 XTX Pinned-Raw BS64 (16T, BAM Sort)"     "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_r4_2m_bs64" "GPUBIO_CUDA_TIER=full GPUBIO_CUDA_COMPACT=0 GPUBIO_BLOCK_MMP=64"

diff -q "$OUT/cpu16_500_none/SJ.out.tab" "$OUT/hip_r4_500_none/SJ.out.tab" && echo "[PASS] R4 500K SJ 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/hip_r4_2m_bsort/SJ.out.tab" && echo "[PASS] R4 2M Raw SJ 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/hip_r4_2m_bsort/ReadsPerGene.out.tab" && echo "[PASS] R4 2M Raw GeneCounts 0 DIFF"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/hip_r4_2m_bsort/Chimeric.out.junction") && echo "[PASS] R4 2M Raw Chimeric 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/hip_r4_2m_cmp_bsort/SJ.out.tab" && echo "[PASS] R4 2M Compact SJ 0 DIFF"

grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/hip_r4_2m_bsort/Log.out" | tail -n 5 || true
grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/hip_r4_2m_cmp_bsort/Log.out" | tail -n 5 || true
REMOTE_ITER_EOF

{
    echo "stty -echo 2>/dev/null || true; PS1=''; PS2=''"
    echo "base64 -d << 'B64_HIP' | tar -xzf - -C $REMOTE_DIR"
    base64 -b 76 < "$TMP_PKG/cuda_hip.tgz"
    echo "B64_HIP"
    echo "base64 -d << 'B64_RUN' > $REMOTE_DIR/run_iter.sh && chmod +x $REMOTE_DIR/run_iter.sh"
    base64 -b 76 < "$TMP_PKG/run_iter.sh"
    echo "B64_RUN"
    echo "bash $REMOTE_DIR/run_iter.sh; RC=\$?; echo \"===REMOTE_RC=\$RC===\"; exit \$RC"
} | ssh "${SSH_OPTS[@]}" "$VPS_HOST" bash
