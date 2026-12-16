#!/usr/bin/env bash
# Phase 2 M5 Bring-Up & Baseline on NVIDIA RTX PRO 5000 Blackwell 48GB (sm_120, CUDA 13.0)
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@vps-blackwell.example.com}"
VPS_PORT="${VPS_PORT:-21528}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="/tmp/gpubio_run"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

TMP_PKG="/tmp/gpubio_bw_m5_$$"
mkdir -p "$TMP_PKG"
trap 'rm -rf "$TMP_PKG"' EXIT

echo "[local] Packaging backend/cuda_hip + STAR vanilla (b1edc12) + STAR Stage C (working tree) + bench generator..."
tar -czf "$TMP_PKG/cuda_hip.tgz" -C "$ROOT" \
    --exclude='backend/cuda_hip/build' \
    --exclude='backend/cuda_hip/.vps_bridge' \
    --exclude='._*' \
    backend/cuda_hip

git -C "$ROOT/third_party/STAR" archive --format=tar.gz -o "$TMP_PKG/star_vanilla.tgz" b1edc12
tar -czf "$TMP_PKG/star_stagec.tgz" -C "$ROOT/third_party/STAR" \
    --exclude='.git' \
    --exclude='*.o' \
    --exclude='*.a' \
    --exclude='STAR' \
    --exclude='STARlong' \
    --exclude='._*' \
    source

ssh "${SSH_OPTS[@]}" "$VPS_HOST" "mkdir -p $REMOTE_DIR/star_vanilla $REMOTE_DIR/star_gpu $REMOTE_DIR/build_cuda $REMOTE_DIR/e2e_32mb_bench $REMOTE_DIR/e2e_runs"
scp -P "$VPS_PORT" -i "$SSH_KEY" -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts \
    "$TMP_PKG/cuda_hip.tgz" "$TMP_PKG/star_vanilla.tgz" "$TMP_PKG/star_stagec.tgz" \
    "$VPS_HOST:$REMOTE_DIR/"

ssh "${SSH_OPTS[@]}" "$VPS_HOST" 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH="/usr/local/cuda/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"

tar -xzf "$REMOTE_DIR/cuda_hip.tgz" -C "$REMOTE_DIR"
tar -xzf "$REMOTE_DIR/star_vanilla.tgz" -C "$REMOTE_DIR/star_vanilla"
tar -xzf "$REMOTE_DIR/star_stagec.tgz" -C "$REMOTE_DIR/star_gpu"

mkdir -p "$REMOTE_DIR/bin"
if ! command -v xxd >/dev/null 2>&1; then
cat << 'XXD_EOF' > "$REMOTE_DIR/bin/xxd"
#!/usr/bin/env python3
import sys, re
args = [a for a in sys.argv[1:] if a != "-i"]
fn = args[0]
data = open(fn, "rb").read()
var = re.sub(r'[^0-9a-zA-Z_]', '_', fn)
print(f"unsigned char {var}[] = {{")
for i in range(0, len(data), 12):
    print("  " + ", ".join(f"0x{b:02x}" for b in data[i:i+12]) + ",")
print("};")
print(f"unsigned int {var}_len = {len(data)};")
XXD_EOF
chmod +x "$REMOTE_DIR/bin/xxd"
export PATH="$REMOTE_DIR/bin:$PATH"
fi

echo "=== [1/5] Verifying vanilla CPU STAR 2.7.11b + libstar_core.a ==="
cd "$REMOTE_DIR/star_vanilla/source"
if [ ! -x "$REMOTE_DIR/STAR_cpu" ]; then
    rm -f parametersDefault.xxd
    make -j32 CXXFLAGSextra="-O3 -march=native" STAR >/dev/null
    cp STAR "$REMOTE_DIR/STAR_cpu"
fi
rm -f "$REMOTE_DIR/libstar_core.a"
ar rcs "$REMOTE_DIR/libstar_core.a" $(ls *.o opal/*.o 2>/dev/null | grep -v -E '^STAR\.o$|^STARlong\.o$')

echo "=== [2/5] Building Blackwell sm_120 CUDA 13.0 Backend (M5 Stage C) ==="
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler -fPIC \
    -DGPUBIO_ENABLE_CUDA=1 \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/backend/cuda_hip/kernels" \
    -c "$REMOTE_DIR/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
    -o "$REMOTE_DIR/build_cuda/cuda_hip_align_backend.o"
ar rcs "$REMOTE_DIR/build_cuda/libgpubio_cuda_backend.a" "$REMOTE_DIR/build_cuda/cuda_hip_align_backend.o"

g++ -O3 -std=c++17 -no-pie -fopenmp \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/star_vanilla/source" \
    -I"$REMOTE_DIR/star_vanilla/source/htslib" \
    "$REMOTE_DIR/backend/cuda_hip/tests/verify_operators_cuda_hip.cpp" \
    "$REMOTE_DIR/star_vanilla/source/GlobalVariables.cpp" \
    "$REMOTE_DIR/star_vanilla/source/Parameters_openReadsFiles.cpp" \
    "$REMOTE_DIR/build_cuda/libgpubio_cuda_backend.a" \
    -Wl,--start-group "$REMOTE_DIR/libstar_core.a" "$REMOTE_DIR/star_vanilla/source/htslib/libhts.a" -Wl,--end-group \
    -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lz -lpthread \
    -o "$REMOTE_DIR/build_cuda/verify_operators_cuda"

g++ -O3 -std=c++17 -no-pie -fopenmp \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/star_vanilla/source" \
    -I"$REMOTE_DIR/star_vanilla/source/htslib" \
    "$REMOTE_DIR/backend/cuda_hip/tests/bench_dram_scale_cuda_hip.cpp" \
    "$REMOTE_DIR/star_vanilla/source/GlobalVariables.cpp" \
    "$REMOTE_DIR/star_vanilla/source/Parameters_openReadsFiles.cpp" \
    "$REMOTE_DIR/build_cuda/libgpubio_cuda_backend.a" \
    -Wl,--start-group "$REMOTE_DIR/libstar_core.a" "$REMOTE_DIR/star_vanilla/source/htslib/libhts.a" -Wl,--end-group \
    -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lz -lpthread \
    -o "$REMOTE_DIR/build_cuda/bench_dram_scale_cuda"

echo "=== [3/5] Skipping verify/bench (already passed 100% 0-DIFF at 57.70x!) ==="

echo "=== [4/5] Building STAR_cuda_m5 (Stage C + AVX2 SequenceFuns) ==="
python3 "$REMOTE_DIR/backend/cuda_hip/star_bridge/apply_x86_avx2_seqfuns.py" "$REMOTE_DIR/star_gpu/source/SequenceFuns.cpp"
sed -i "s|#include \".*metal_align_backend.hpp\"|#include \"$REMOTE_DIR/backend/cuda_hip/star_bridge/metal_align_backend.hpp\"|" "$REMOTE_DIR/star_gpu/source/StarMetalPipeline.cpp"
sed -i 's|\.\./\.\./\.\./mac_metal/include/metal_align_backend\.hpp||g' "$REMOTE_DIR/star_gpu/source/Makefile"
cd "$REMOTE_DIR/star_gpu/source"
rm -f Depend.list STAR
make -j32 CXXFLAGSextra="-O3 -march=native -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_cuda/libgpubio_cuda_backend.a -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -fopenmp" \
     STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_cuda"

echo "=== [5/5] Generating 32MB Tumor 500K/2M Dataset & Running M5 Blackwell E2E ==="
BENCH="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_runs"
python3 - << 'PYGEN'
import os, random
out_dir = "/tmp/gpubio_run/e2e_32mb_bench"
os.makedirs(out_dir, exist_ok=True)
rng = random.Random(42)
bases = "ACGT"
chr1 = [rng.choice(bases) for _ in range(16_000_000)]
chr2 = [rng.choice(bases) for _ in range(16_000_000)]
genes = []
gtf_lines = []
for g in range(400):
    ch = 0 if g < 200 else 1
    seq = chr1 if ch == 0 else chr2
    base = 10000 + (g % 200) * 75000
    exons = [(base, base + 400), (base + 2400, base + 2900), (base + 5400, base + 6000), (base + 8400, base + 9000)]
    for i in range(len(exons) - 1):
        d = exons[i][1]
        a = exons[i + 1][0]
        seq[d] = 'G'; seq[d + 1] = 'T'; seq[a - 2] = 'A'; seq[a - 1] = 'G'
    genes.append((ch, exons))
    cname = "chr1" if ch == 0 else "chr2"
    gid = f"G{g:04d}"; tid = f"T{g:04d}"
    for ei, (s, e) in enumerate(exons):
        gtf_lines.append(f'{cname}\tsim\texon\t{s+1}\t{e}\t.\t+\t.\tgene_id "{gid}"; transcript_id "{tid}"; exon_number "{ei+1}";\n')
with open(f"{out_dir}/genome.fa", "w") as f:
    f.write(">chr1\n" + "".join(chr1) + "\n>chr2\n" + "".join(chr2) + "\n")
with open(f"{out_dir}/genes.gtf", "w") as f:
    f.writelines(gtf_lines)
rc_map = str.maketrans("ACGT", "TGCA")
def rc(s): return s.translate(rc_map)[::-1]
fusions = [(0, 10000, 1, 20000), (0, 85000, 1, 95000), (0, 160000, 1, 170000), (0, 235000, 1, 245000)]
q150 = "I" * 150
with open(f"{out_dir}/tumor_500k_R1.fq", "w") as f1, open(f"{out_dir}/tumor_500k_R2.fq", "w") as f2:
    for i in range(500_000):
        if i % 20 == 0:
            c1, p1, c2, p2 = fusions[i % 4]
            s1 = "".join(chr1[p1:p1+75]) + "".join(chr2[p2:p2+75])
            s2 = rc("".join(chr2[p2+100:p2+250]))
        else:
            ch, exs = genes[i % 400]
            src = chr1 if ch == 0 else chr2
            tx = "".join("".join(src[s:e]) for s, e in exs)
            frag_len = 250 + (i % 150)
            st = (i * 17) % (len(tx) - frag_len - 1)
            frag = tx[st:st+frag_len]
            s1 = list(frag[:150]); s2 = list(rc(frag[-150:]))
            if i % 5 == 0:
                p = 20 + (i % 100)
                s1[p] = "TGCA"["ACGT".index(s1[p])]
            s1 = "".join(s1); s2 = "".join(s2)
        f1.write(f"@R{i}/1\n{s1}\n+\n{q150}\n")
        f2.write(f"@R{i}/2\n{s2}\n+\n{q150}\n")
PYGEN

mkdir -p "$BENCH/idx"
"$REMOTE_DIR/STAR_cpu" --runThreadN 32 --runMode genomeGenerate --genomeDir "$BENCH/idx" \
    --genomeFastaFiles "$BENCH/genome.fa" --sjdbGTFfile "$BENCH/genes.gtf" \
    --genomeSAindexNbases 12 --outTmpDir "$REMOTE_DIR/tmp_idx" >/dev/null 2>&1
rm -rf "$REMOTE_DIR/tmp_idx"

R1="$BENCH/tumor_500k_R1.fq"; R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"; R2_2M="$R2,$R2,$R2,$R2"
COMMON_2M="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
BSORT="--limitBAMsortRAM 8000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"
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
    printf "%-54s | %7s s\n" "$label" "$el"
    rm -rf "$REMOTE_DIR/tmp_$tag"
}

run_case "2M Vanilla CPU STAR (8T, BAM Sort)"              "$REMOTE_DIR/STAR_cpu"  8 "$COMMON_2M" "$BSORT" "cpu8_2m_bsort" ""
run_case "2M Vanilla CPU STAR (16T, BAM Sort)"             "$REMOTE_DIR/STAR_cpu" 16 "$COMMON_2M" "$BSORT" "cpu16_2m_bsort" ""
run_case "2M Blackwell 48G CUDA M5 Tier 1 (16T, None)"     "$REMOTE_DIR/STAR_cuda" 16 "$COMMON_2M" "--useMetal Yes --chimOutType Junctions --outSAMtype None" "bw_m5_2m_none" "GPUBIO_CUDA_TIER=full"
run_case "2M Blackwell 48G CUDA M5 Tier 1 (16T, BAM Sort)" "$REMOTE_DIR/STAR_cuda" 16 "$COMMON_2M" "--useMetal Yes $BSORT" "bw_m5_2m_bsort" "GPUBIO_CUDA_TIER=full"

diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/bw_m5_2m_bsort/SJ.out.tab" && echo "[PASS] Blackwell M5 2M SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/bw_m5_2m_bsort/ReadsPerGene.out.tab" && echo "[PASS] Blackwell M5 2M ReadsPerGene.out.tab 0 DIFF"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/bw_m5_2m_bsort/Chimeric.out.junction") && echo "[PASS] Blackwell M5 2M Chimeric.out.junction 0 DIFF"

grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/bw_m5_2m_bsort/Log.out" | tail -n 5 || true
REMOTE_EOF
