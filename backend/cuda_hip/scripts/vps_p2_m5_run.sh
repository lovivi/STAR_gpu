#!/usr/bin/env bash
set -euo pipefail
VPS_HOST="${VPS_HOST:-root@vps-blackwell.example.com}"
VPS_PORT="${VPS_PORT:-21528}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

ssh "${SSH_OPTS[@]}" "$VPS_HOST" 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
REMOTE_DIR="/tmp/gpubio_run"

echo "=== [1/2] Linking STAR_cuda_m5 (Stage C + AVX2 SequenceFuns) ==="
sed -i 's|\.\./\.\./\.\./mac_metal/include/[^ ]*||g' "$REMOTE_DIR/star_gpu/source/Makefile"
cd "$REMOTE_DIR/star_gpu/source"
rm -f Depend.list STAR
make -j32 CXXFLAGSextra="-O3 -march=native -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_cuda/libgpubio_cuda_backend.a -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -fopenmp" \
     STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_cuda"

echo "=== [2/2] Running Blackwell 48GB 2M E2E Benchmark + 0-DIFF ==="
BENCH="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_runs"
if [ ! -f "$BENCH/tumor_500k_R1.fq" ]; then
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
        d = exons[i][1]; a = exons[i + 1][0]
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
fi

if [ ! -f "$BENCH/idx/SA" ]; then
mkdir -p "$BENCH/idx"
"$REMOTE_DIR/STAR_cpu" --runThreadN 32 --runMode genomeGenerate --genomeDir "$BENCH/idx" \
    --genomeFastaFiles "$BENCH/genome.fa" --sjdbGTFfile "$BENCH/genes.gtf" \
    --genomeSAindexNbases 12 --outTmpDir "$REMOTE_DIR/tmp_idx" >/dev/null 2>&1
rm -rf "$REMOTE_DIR/tmp_idx"
fi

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
run_case "2M Blackwell 48G CUDA M5 Tier 1 (32T, BAM Sort)" "$REMOTE_DIR/STAR_cuda" 32 "$COMMON_2M" "--useMetal Yes $BSORT" "bw_m5_2m_32t" "GPUBIO_CUDA_TIER=full"

diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/bw_m5_2m_bsort/SJ.out.tab" && echo "[PASS] Blackwell M5 2M SJ.out.tab 0 DIFF"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/bw_m5_2m_bsort/ReadsPerGene.out.tab" && echo "[PASS] Blackwell M5 2M ReadsPerGene.out.tab 0 DIFF"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/bw_m5_2m_bsort/Chimeric.out.junction") && echo "[PASS] Blackwell M5 2M Chimeric.out.junction 0 DIFF"

grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/bw_m5_2m_bsort/Log.out" | tail -n 5 || true
grep -E 'Metal|PhaseTimer|MetalTimer' "$OUT/bw_m5_2m_32t/Log.out" | tail -n 5 || true
REMOTE_EOF
