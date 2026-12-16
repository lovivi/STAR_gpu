#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1

HOST="${LAN_HOST:-song@127.0.0.1}"
SSH_KEY="${SSH_KEY:-/Users/user/.ssh/id_ed25519}"

ssh -o StrictHostKeyChecking=no -i "$SSH_KEY" "$HOST" 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/bin:$HOME/work/gpubio_cuda_hip/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/lib64:${LD_LIBRARY_PATH:-}"
RDIR="$HOME/work/gpubio_cuda_hip"

echo "=== [1/2] Network / Mirror Speed Probe (10s) ==="
env | grep -i proxy || true
tail -n 6 /etc/proxychains4.conf 2>/dev/null || true
curl -fL --max-time 12 -o /tmp/test_gtf_direct.gz "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.primary_assembly.annotation.gtf.gz" 2>&1 | tail -n 3 && ls -lh /tmp/test_gtf_direct.gz && rm -f /tmp/test_gtf_direct.gz || echo "DIRECT_EBI_PARTIAL_OR_FAIL"

echo "=== [2/2] 32MB Tumor 2M Benchmark + 0-DIFF on Ryzen 9 9950X + RTX 4090 D 48GB ==="
BENCH="$RDIR/e2e_32mb_bench"
OUT="$RDIR/e2e_runs"
mkdir -p "$BENCH/idx" "$OUT"
if [ ! -f "$BENCH/idx/SA" ]; then
python3 - << 'PYGEN'
import os, random
out_dir = os.path.expanduser("~/work/gpubio_cuda_hip/e2e_32mb_bench")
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
    "$RDIR/STAR_cpu" --runThreadN 16 --runMode genomeGenerate --genomeDir "$BENCH/idx" \
        --genomeFastaFiles "$BENCH/genome.fa" --sjdbGTFfile "$BENCH/genes.gtf" \
        --genomeSAindexNbases 12 --outTmpDir "$RDIR/tmp_idx32" >/dev/null 2>&1
    rm -rf "$RDIR/tmp_idx32"
fi

R1="$BENCH/tumor_500k_R1.fq"; R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"; R2_2M="$R2,$R2,$R2,$R2"
COMMON="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
BSORT="--limitBAMsortRAM 8000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"

rm -rf "$OUT/cpu16_32m" "$RDIR/tmp_c16" && mkdir -p "$OUT/cpu16_32m"
t0=$(date +%s.%N)
"$RDIR/STAR_cpu" --runThreadN 16 $COMMON $BSORT --outTmpDir "$RDIR/tmp_c16" --outFileNamePrefix "$OUT/cpu16_32m/" >/dev/null 2>&1
t1=$(date +%s.%N)
rm -rf "$RDIR/tmp_c16"
python3 -c "print(f'32MB_2M_CPU16_WALL={float($t1)-float($t0):.3f}s')"

rm -rf "$OUT/gpu16_s14_32m" "$RDIR/tmp_g16" && mkdir -p "$OUT/gpu16_s14_32m"
t0=$(date +%s.%N)
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 "$RDIR/STAR_cuda_s14" --runThreadN 16 $COMMON --useMetal Yes $BSORT --outTmpDir "$RDIR/tmp_g16" --outFileNamePrefix "$OUT/gpu16_s14_32m/" >/dev/null 2>&1
t1=$(date +%s.%N)
rm -rf "$RDIR/tmp_g16"
python3 -c "print(f'32MB_2M_GPU16_S14_WALL={float($t1)-float($t0):.3f}s')"
grep -E "Tier-2/3|MetalTimer|PhaseTimer" "$OUT/gpu16_s14_32m/Log.out" | tail -n 6

diff -q "$OUT/cpu16_32m/SJ.out.tab" "$OUT/gpu16_s14_32m/SJ.out.tab" && echo "[0 DIFF] 32MB SJ.out.tab"
diff -q "$OUT/cpu16_32m/ReadsPerGene.out.tab" "$OUT/gpu16_s14_32m/ReadsPerGene.out.tab" && echo "[0 DIFF] 32MB ReadsPerGene.out.tab"
diff -q <(sort "$OUT/cpu16_32m/Chimeric.out.junction") <(sort "$OUT/gpu16_s14_32m/Chimeric.out.junction") && echo "[0 DIFF] 32MB Chimeric.out.junction"
REMOTE_EOF
