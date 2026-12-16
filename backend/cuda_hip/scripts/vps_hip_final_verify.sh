#!/usr/bin/env bash
# Final comprehensive verification & benchmark on AMD RX 7900 XTX (gfx1100, ROCm 7.2.4)
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@amd-hip.example.com}"
VPS_PORT="${VPS_PORT:-22}"
SSH_KEY="${SSH_KEY:-$ROOT/id_ed25519}"
REMOTE_DIR="/tmp/gpubio_run"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

TMP_PKG="/tmp/gpubio_hip_final_$$"
mkdir -p "$TMP_PKG"
trap 'rm -rf "$TMP_PKG"' EXIT

tar -czf "$TMP_PKG/cuda_hip.tgz" -C "$ROOT" \
    --exclude='backend/cuda_hip/build' \
    --exclude='backend/cuda_hip/.vps_bridge' \
    --exclude='._*' \
    backend/cuda_hip

cat << 'REMOTE_FINAL_EOF' > "$TMP_PKG/run_final.sh"
#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/rocm/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"

echo "=== [1/4] Building verify_operators_hip + STAR_hip (with x86_64 AVX2 SequenceFuns) ==="
hipcc -x hip -O3 -fPIC -std=c++17 --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/backend/cuda_hip/kernels" \
    -c "$REMOTE_DIR/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
    -o "$REMOTE_DIR/build_hip/cuda_hip_align_backend.o"
ar rcs "$REMOTE_DIR/build_hip/libgpubio_hip_backend.a" "$REMOTE_DIR/build_hip/cuda_hip_align_backend.o"

g++ -O3 -std=c++17 -fopenmp \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/star_vanilla/source" \
    -I"$REMOTE_DIR/star_vanilla/source/htslib" \
    "$REMOTE_DIR/backend/cuda_hip/tests/verify_operators_cuda_hip.cpp" \
    "$REMOTE_DIR/build_hip/libgpubio_hip_backend.a" \
    "$REMOTE_DIR/libstar_core.a" \
    "$REMOTE_DIR/star_vanilla/source/htslib/libhts.a" \
    -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -lz -lpthread \
    -o "$REMOTE_DIR/build_hip/verify_operators_hip"

echo "=== [2/4] Running verify_operators_hip (sparseD=1/2 x Tier 1/2A/2B + Overflow) ==="
"$REMOTE_DIR/build_hip/verify_operators_hip" "$REMOTE_DIR/verify_work" "$REMOTE_DIR/STAR_cpu"

echo "=== [3/4] Patching ephemeral star_gpu SequenceFuns.cpp with AVX2 & Rebuilding STAR_hip ==="
python3 "$REMOTE_DIR/backend/cuda_hip/star_bridge/apply_x86_avx2_seqfuns.py" "$REMOTE_DIR/star_gpu/source/SequenceFuns.cpp"
cd "$REMOTE_DIR/star_gpu/source"
rm -f SequenceFuns.o StarMetalPipeline.o STAR
make -j16 CXXFLAGSextra="-O3 -march=native -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_hip/libgpubio_hip_backend.a -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -fopenmp" \
     STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_hip"

echo "=== [4/4] Final RX 7900 XTX E2E Suite (500K + 2M, Tier 1/2A/2B) + Strict 0-DIFF ==="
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
    printf "%-52s | %7s s\n" "$label" "$el"
    rm -rf "$REMOTE_DIR/tmp_$tag"
}

run_case "500K RX 7900 XTX Final Tier 1 (16T, None)"          "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "hip_fin_500_none" "GPUBIO_CUDA_TIER=full"
run_case "500K RX 7900 XTX Final Tier 1 (16T, SAM)"           "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype SAM" "hip_fin_500_sam" "GPUBIO_CUDA_TIER=full"
run_case "500K RX 7900 XTX Final Tier 1 (16T, BAM Sort)"      "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes $BSORT" "hip_fin_500_bsort" "GPUBIO_CUDA_TIER=full"
run_case "2M RX 7900 XTX Final Tier 1 (16T, None)"            "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "hip_fin_2m_none" "GPUBIO_CUDA_TIER=full"
run_case "2M RX 7900 XTX Final Tier 1 (16T, BAM Sort)"        "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_fin_2m_bsort" "GPUBIO_CUDA_TIER=full"
run_case "2M RX 7900 XTX Final Tier 2A 50% (16T, BAM Sort)"   "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_fin_2m_hyb50" "GPUBIO_CUDA_TIER=hybrid50"
run_case "2M RX 7900 XTX Final Tier 2B 0MB (16T, BAM Sort)"   "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_fin_2m_mapped" "GPUBIO_CUDA_TIER=mapped"

echo "--- Strict 0-DIFF Verification ---"
diff -q "$OUT/cpu16_500_none/SJ.out.tab" "$OUT/hip_fin_500_none/SJ.out.tab" && echo "[PASS] 500K Tier 1 SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_500_none/ReadsPerGene.out.tab" "$OUT/hip_fin_500_none/ReadsPerGene.out.tab" && echo "[PASS] 500K Tier 1 ReadsPerGene.out.tab 0 DIFF"
diff -q <(sort "$OUT/cpu16_500_none/Chimeric.out.junction") <(sort "$OUT/hip_fin_500_none/Chimeric.out.junction") && echo "[PASS] 500K Tier 1 Chimeric.out.junction 0 DIFF"
diff -q <(grep -v '^@' "$OUT/cpu16_500_sam/Aligned.out.sam" | sort) <(grep -v '^@' "$OUT/hip_fin_500_sam/Aligned.out.sam" | sort) && echo "[PASS] 500K Tier 1 Aligned.out.sam 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/hip_fin_2m_bsort/SJ.out.tab" && echo "[PASS] 2M Tier 1 SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/hip_fin_2m_bsort/ReadsPerGene.out.tab" && echo "[PASS] 2M Tier 1 ReadsPerGene.out.tab 0 DIFF"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/hip_fin_2m_bsort/Chimeric.out.junction") && echo "[PASS] 2M Tier 1 Chimeric.out.junction 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/hip_fin_2m_hyb50/SJ.out.tab" && echo "[PASS] 2M Tier 2A (50% SA) SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/hip_fin_2m_mapped/SJ.out.tab" && echo "[PASS] 2M Tier 2B (0MB SA) SJ.out.tab 0 DIFF"

echo "--- Final PhaseTimer / MetalTimer (2M Tier 1 BAM Sort) ---"
grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/hip_fin_2m_bsort/Log.out" | tail -n 5 || true
REMOTE_FINAL_EOF

{
    echo "stty -echo 2>/dev/null || true; PS1=''; PS2=''"
    echo "base64 -d << 'B64_HIP' | tar -xzf - -C $REMOTE_DIR"
    base64 -b 76 < "$TMP_PKG/cuda_hip.tgz"
    echo "B64_HIP"
    echo "base64 -d << 'B64_RUN' > $REMOTE_DIR/run_final.sh && chmod +x $REMOTE_DIR/run_final.sh"
    base64 -b 76 < "$TMP_PKG/run_final.sh"
    echo "B64_RUN"
    echo "bash $REMOTE_DIR/run_final.sh; RC=\$?; echo \"===REMOTE_RC=\$RC===\"; exit \$RC"
} | ssh "${SSH_OPTS[@]}" "$VPS_HOST" bash
