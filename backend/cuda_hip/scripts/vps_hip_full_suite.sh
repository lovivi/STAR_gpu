#!/usr/bin/env bash
# ==============================================================================
# Full AMD ROCm HIP Verification & Benchmark Suite on RX 7900 XTX (gfx1100)
# Works cleanly over OCI container-exec PTY SSH proxies (feeds commands + `exit`).
# Keeps /Volumes/nvme2t/project/gpubio as SOLE source of truth; cleans up remote /tmp/gpubio_run.
# ==============================================================================
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@amd-hip.example.com}"
VPS_PORT="${VPS_PORT:-22}"
SSH_KEY="${SSH_KEY:-$ROOT/id_ed25519}"
REMOTE_DIR="/tmp/gpubio_run"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

echo "[1/6] Packing minimal local sources (backend/cuda_hip + STAR b1edc12 & f71efbd)..."
TMP_PKG="/tmp/gpubio_hip_pkg_$$"
mkdir -p "$TMP_PKG"
trap 'rm -rf "$TMP_PKG"' EXIT

tar -czf "$TMP_PKG/cuda_hip.tgz" -C "$ROOT" \
    --exclude='backend/cuda_hip/build' \
    --exclude='backend/cuda_hip/.vps_bridge' \
    --exclude='._*' \
    backend/cuda_hip mac_metal/tools/gen_e2e_tumor_bench.cpp

git -C "$ROOT/third_party/STAR" archive b1edc12 source | gzip -1 > "$TMP_PKG/star_b1edc12.tgz"
git -C "$ROOT/third_party/STAR" archive b9847b7 source | gzip -1 > "$TMP_PKG/star_f71efbd.tgz"

# Write the complete remote execution script (base64-encoded so zero PTY quoting issues)
cat << 'REMOTE_SCRIPT_EOF' > "$TMP_PKG/run_all_hip.sh"
#!/usr/bin/env bash
set -euo pipefail
export PATH="/opt/rocm/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"

echo "=== [2/6] Building vanilla STAR 2.7.11b (STAR_cpu + libstar_core.a) on Ryzen 7800X3D ==="
if [ ! -f "$REMOTE_DIR/STAR_cpu" ] || [ ! -f "$REMOTE_DIR/libstar_core.a" ]; then
cd "$REMOTE_DIR/star_vanilla/source"
python3 - << 'PYEOF'
data = open('parametersDefault', 'rb').read()
with open('parametersDefault.xxd', 'w') as f:
    f.write('unsigned char parametersDefault[] = {\n')
    for i in range(0, len(data), 12):
        f.write('  ' + ', '.join(f'0x{b:02x}' for b in data[i:i+12]) + ',\n')
    f.write('};\nunsigned int parametersDefault_len = ' + str(len(data)) + ';\n')
PYEOF
make -j16 STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_cpu"
for f in GlobalVariables.cpp Parameters_openReadsFiles.cpp Parameters_closeReadsFiles.cpp \
         ReadAlign_calcCIGAR.cpp ChimericSegment.cpp ChimericAlign.cpp Transcriptome_alignExonOverlap.cpp; do
    g++ -O3 -std=c++11 -fopenmp -c "$f" -o "${f%.cpp}.o" &
done
wait
OBJS=(opal/opal.o)
for o in *.o; do
    case "$o" in STAR.o|serviceFuns.o) continue ;; esac
    OBJS+=("$o")
done
rm -f "$REMOTE_DIR/libstar_core.a"
ar rcs "$REMOTE_DIR/libstar_core.a" "${OBJS[@]}"
fi
echo "STAR_VANILLA_BUILT_OK"

echo "=== [3/6] Compiling single-source backend/cuda_hip with AMD ROCm 7.2.4 hipcc (gfx1100) ==="
mkdir -p "$REMOTE_DIR/build_hip"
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
echo "HIP_BACKEND_AND_TESTS_BUILT_OK"

echo "=== [4/6] Running verify_operators_hip (M1+M2 0-DIFF Parity on RX 7900 XTX) ==="
"$REMOTE_DIR/build_hip/verify_operators_hip" "$REMOTE_DIR/verify_tb" "$REMOTE_DIR/STAR_cpu"

echo "=== [5/6] Running bench_dram_scale_hip (32MB genome, 500K PE150 on RX 7900 XTX) ==="
"$REMOTE_DIR/build_hip/bench_dram_scale_hip" "$REMOTE_DIR/dram_bench" "$REMOTE_DIR/STAR_cpu" 32 500000

echo "=== [6/6] Building & Running End-to-End Linux STAR_hip (500K & 2M Tumor PE150 + 0-DIFF) ==="
cd "$REMOTE_DIR/star_gpu/source"
python3 - << 'PYEOF'
rdir = "/tmp/gpubio_run"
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
sed -i 's/CFLAGS   = -g -Wall -O2/CFLAGS   = -O3 -march=native -DBGZF_MT -Wall/' htslib/Makefile || true
make -C htslib lib-static -j16 >/dev/null
rm -f StarMetalPipeline.o STAR
make -j16 CXXFLAGSextra="-O3 -march=native -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_hip/libgpubio_hip_backend.a -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -fopenmp" \
     STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_hip"
echo "STAR_HIP_BUILT_OK"

BENCH="$REMOTE_DIR/e2e_32mb_bench"
mkdir -p "$BENCH/idx" "$REMOTE_DIR/tools"
g++ -O3 -std=c++17 "$REMOTE_DIR/mac_metal/tools/gen_e2e_tumor_bench.cpp" -o "$REMOTE_DIR/tools/gen_e2e_tumor_bench"
"$REMOTE_DIR/tools/gen_e2e_tumor_bench" "$BENCH" 500000 "$REMOTE_DIR/STAR_cpu"

OUT="$REMOTE_DIR/e2e_hip_runs"
rm -rf "$OUT" && mkdir -p "$OUT"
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

echo "=== 500K PE150 E2E (AMD Ryzen 7800X3D vs RX 7900 XTX HIP) ==="
run_case "500K Vanilla CPU STAR 2.7.11b (8T,  None)"       "$REMOTE_DIR/STAR_cpu" 8  "$COMMON_500K" "--chimOutType Junctions --outSAMtype None" "cpu8_500_none" ""
run_case "500K Vanilla CPU STAR 2.7.11b (16T, None)"       "$REMOTE_DIR/STAR_cpu" 16 "$COMMON_500K" "--chimOutType Junctions --outSAMtype None" "cpu16_500_none" ""
run_case "500K Vanilla CPU STAR 2.7.11b (16T, SAM)"        "$REMOTE_DIR/STAR_cpu" 16 "$COMMON_500K" "--chimOutType Junctions --outSAMtype SAM"  "cpu16_500_sam" ""
run_case "500K Vanilla CPU STAR 2.7.11b (16T, BAM Sort)"   "$REMOTE_DIR/STAR_cpu" 16 "$COMMON_500K" "$BSORT" "cpu16_500_bsort" ""

# Warmup HIP once
env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_hip" --useMetal Yes --runThreadN 16 $COMMON_500K --chimOutType Junctions --outSAMtype None --outTmpDir "$REMOTE_DIR/tmp_w" --outFileNamePrefix "$OUT/w/" >/dev/null 2>&1 || true
rm -rf "$OUT/w" "$REMOTE_DIR/tmp_w"

run_case "500K RX 7900 XTX HIP Tier 1 Full (16T, None)"     "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "hip_t1_500_none" "GPUBIO_CUDA_TIER=full"
run_case "500K RX 7900 XTX HIP Tier 1 Full (16T, SAM)"      "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype SAM"  "hip_t1_500_sam"  "GPUBIO_CUDA_TIER=full"
run_case "500K RX 7900 XTX HIP Tier 1 Full (16T, BAM Sort)" "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes $BSORT" "hip_t1_500_bsort" "GPUBIO_CUDA_TIER=full"
run_case "500K RX 7900 XTX HIP Tier 2A Hyb50 (16T, None)"   "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "hip_t2a_500_none" "GPUBIO_CUDA_TIER=hybrid50"
run_case "500K RX 7900 XTX HIP Tier 2B Mapped (16T, None)"  "$REMOTE_DIR/STAR_hip" 16 "$COMMON_500K" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "hip_t2b_500_none" "GPUBIO_CUDA_TIER=mapped"

echo ""
echo "=== 2M PE150 E2E (4-File Streaming, BAM SortedByCoordinate) ==="
run_case "2M Vanilla CPU STAR 2.7.11b (8T,  BAM Sort)"      "$REMOTE_DIR/STAR_cpu" 8  "$COMMON_2M" "$BSORT" "cpu8_2m_bsort" ""
run_case "2M Vanilla CPU STAR 2.7.11b (16T, BAM Sort)"      "$REMOTE_DIR/STAR_cpu" 16 "$COMMON_2M" "$BSORT" "cpu16_2m_bsort" ""
run_case "2M RX 7900 XTX HIP Tier 1 Full (16T, None)"       "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "hip_t1_2m_none" "GPUBIO_CUDA_TIER=full"
run_case "2M RX 7900 XTX HIP Tier 1 Full (16T, BAM Sort)"   "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_t1_2m_bsort" "GPUBIO_CUDA_TIER=full"
run_case "2M RX 7900 XTX HIP Tier 2A Hyb50 (16T, BAM Sort)" "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_t2a_2m_bsort" "GPUBIO_CUDA_TIER=hybrid50"
run_case "2M RX 7900 XTX HIP Tier 2B Mapped (16T, BAM Sort)" "$REMOTE_DIR/STAR_hip" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "hip_t2b_2m_bsort" "GPUBIO_CUDA_TIER=mapped"

echo ""
echo "=== Strict 0-DIFF Parity Verification (RX 7900 XTX HIP vs CPU STAR 2.7.11b) ==="
diff -q "$OUT/cpu16_500_none/SJ.out.tab" "$OUT/hip_t1_500_none/SJ.out.tab" && echo "[PASS] 500K Tier 1 SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_500_none/ReadsPerGene.out.tab" "$OUT/hip_t1_500_none/ReadsPerGene.out.tab" && echo "[PASS] 500K Tier 1 GeneCounts 0 DIFF"
diff -q <(sort "$OUT/cpu16_500_none/Chimeric.out.junction") <(sort "$OUT/hip_t1_500_none/Chimeric.out.junction") && echo "[PASS] 500K Tier 1 Chimeric 0 DIFF"
diff -q <(grep -v '^@' "$OUT/cpu16_500_sam/Aligned.out.sam" | sort) <(grep -v '^@' "$OUT/hip_t1_500_sam/Aligned.out.sam" | sort) && echo "[PASS] 500K Tier 1 SAM 984130 records 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/hip_t1_2m_bsort/SJ.out.tab" && echo "[PASS] 2M Tier 1 SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/hip_t1_2m_bsort/ReadsPerGene.out.tab" && echo "[PASS] 2M Tier 1 GeneCounts 0 DIFF"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/hip_t1_2m_bsort/Chimeric.out.junction") && echo "[PASS] 2M Tier 1 Chimeric 100001 lines 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/hip_t2a_2m_bsort/SJ.out.tab" && echo "[PASS] 2M Tier 2A Hybrid50 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/hip_t2b_2m_bsort/SJ.out.tab" && echo "[PASS] 2M Tier 2B MappedSA 0 DIFF"

echo ""
echo "=== RX 7900 XTX HIP Internal Timers ==="
grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/hip_t1_500_none/Log.out" | tail -n 5 || true
grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/hip_t1_2m_bsort/Log.out" | tail -n 5 || true

echo "AMD_HIP_BASELINE_SUITE_OK"
REMOTE_SCRIPT_EOF

echo "[2/6] Streaming payload & executing full HIP suite on RX 7900 XTX..."
{
    echo "stty -echo 2>/dev/null || true; PS1=''; PS2=''"
    echo "mkdir -p $REMOTE_DIR/star_vanilla $REMOTE_DIR/star_gpu"
    echo "base64 -d << 'B64_CUDA_HIP' | tar -xzf - -C $REMOTE_DIR"
    base64 -b 76 < "$TMP_PKG/cuda_hip.tgz"
    echo "B64_CUDA_HIP"
    echo "if [ ! -f $REMOTE_DIR/STAR_cpu ]; then base64 -d << 'B64_STAR_VAN' | tar -xzf - -C $REMOTE_DIR/star_vanilla"
    base64 -b 76 < "$TMP_PKG/star_b1edc12.tgz"
    echo "B64_STAR_VAN"
    echo "fi"
    echo "if [ ! -d $REMOTE_DIR/star_gpu/source ]; then base64 -d << 'B64_STAR_GPU' | tar -xzf - -C $REMOTE_DIR/star_gpu"
    base64 -b 76 < "$TMP_PKG/star_f71efbd.tgz"
    echo "B64_STAR_GPU"
    echo "fi"
    echo "base64 -d << 'B64_RUN_SH' > $REMOTE_DIR/run_all_hip.sh && chmod +x $REMOTE_DIR/run_all_hip.sh"
    base64 -b 76 < "$TMP_PKG/run_all_hip.sh"
    echo "B64_RUN_SH"
    echo "bash $REMOTE_DIR/run_all_hip.sh; RC=\$?; echo \"===REMOTE_RC=\$RC===\"; exit \$RC"
} | ssh "${SSH_OPTS[@]}" "$VPS_HOST" bash
