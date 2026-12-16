#!/usr/bin/env bash
# One-Shot Bootstrap + Track A (GRCh38 28.6GB Index in BG) + Track B (Strike 5B 32MB 2M 0-DIFF)
# Target: NVIDIA RTX 4090 48GB (sm_89, CUDA 13.0) @ root@vps-nvidia.example.com:22
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VPS_HOST="${VPS_HOST:-root@vps-nvidia.example.com}"
VPS_PORT="${VPS_PORT:-22}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="/tmp/gpubio_run"
SSH_OPTS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

TMP_PKG="/tmp/gpubio_4090_boot_$$"
mkdir -p "$TMP_PKG"
trap 'rm -rf "$TMP_PKG"' EXIT

echo "[local] Packaging backend/cuda_hip + STAR vanilla (b1edc12) + STAR Stage C..."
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

ssh "${SSH_OPTS[@]}" "$VPS_HOST" "mkdir -p $REMOTE_DIR/star_vanilla $REMOTE_DIR/star_gpu $REMOTE_DIR/build_cuda $REMOTE_DIR/e2e_32mb_bench $REMOTE_DIR/e2e_runs $REMOTE_DIR/grch38/idx $REMOTE_DIR/grch38/reads"
scp -P "$VPS_PORT" -i "$SSH_KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/tmp/gpubio_known_hosts \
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
fi
export PATH="$REMOTE_DIR/bin:$PATH"

echo "=== [1/4] Building vanilla STAR_cpu (32T) ==="
cd "$REMOTE_DIR/star_vanilla/source"
rm -f parametersDefault.xxd
make -j32 CXXFLAGSextra="-O3 -march=native" STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_cpu"

echo "=== [2/4] Launching Track A in Background: GRCh38.p14 + GENCODE v47 Download + 28.6GB Index + 500K Reads ==="
cat << 'BG_EOF' > "$REMOTE_DIR/grch38/run_prep.sh"
#!/usr/bin/env bash
set -euo pipefail
export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
GDIR="/tmp/gpubio_run/grch38"
cd "$GDIR"
echo "[Track A $(date +%H:%M:%S)] Downloading GRCh38.p14 primary assembly + GENCODE v47 GTF..."
curl -fL --retry 3 -o GRCh38.primary_assembly.genome.fa.gz \
  "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/GRCh38.primary_assembly.genome.fa.gz" &
PID1=$!
curl -fL --retry 3 -o gencode.v47.primary_assembly.annotation.gtf.gz \
  "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.primary_assembly.annotation.gtf.gz" &
PID2=$!
wait $PID1 $PID2
echo "[Track A $(date +%H:%M:%S)] Decompressing FASTA & GTF..."
gzip -df GRCh38.primary_assembly.genome.fa.gz &
PID1=$!
gzip -df gencode.v47.primary_assembly.annotation.gtf.gz &
PID2=$!
wait $PID1 $PID2
echo "[Track A $(date +%H:%M:%S)] Generating realistic 500K GRCh38 PE150 reads..."
python3 /tmp/gpubio_run/backend/cuda_hip/scripts/gen_grch38_2m_reads.py \
  "$GDIR/GRCh38.primary_assembly.genome.fa" \
  "$GDIR/gencode.v47.primary_assembly.annotation.gtf" \
  "$GDIR/reads" 500000 &
PID_READS=$!
echo "[Track A $(date +%H:%M:%S)] Building 28.6 GB GRCh38 STAR 2.7.11b index (32T NUMA1)..."
rm -rf "$GDIR/idx" "$GDIR/tmp_idx" && mkdir -p "$GDIR/idx"
taskset -c 32-63 /tmp/gpubio_run/STAR_cpu \
  --runThreadN 32 --runMode genomeGenerate \
  --genomeDir "$GDIR/idx" \
  --genomeFastaFiles "$GDIR/GRCh38.primary_assembly.genome.fa" \
  --sjdbGTFfile "$GDIR/gencode.v47.primary_assembly.annotation.gtf" \
  --sjdbOverhang 149 \
  --outTmpDir "$GDIR/tmp_idx"
rm -rf "$GDIR/tmp_idx"
wait $PID_READS
rm -f "$GDIR/GRCh38.primary_assembly.genome.fa" "$GDIR/gencode.v47.primary_assembly.annotation.gtf"
echo "GRCH38_INDEX_READY $(date +%H:%M:%S)" > "$GDIR/READY"
echo "[Track A $(date +%H:%M:%S)] GRCH38_INDEX_READY!"
BG_EOF
chmod +x "$REMOTE_DIR/grch38/run_prep.sh"
nohup "$REMOTE_DIR/grch38/run_prep.sh" > "$REMOTE_DIR/grch38/prep.log" 2>&1 < /dev/null &
echo "[OK] Track A launched in background (PID=$!)"

echo "=== [3/4] Building RTX 4090 48GB (sm_89) CUDA Backend + STAR_cuda_s5b (Strike 3 + Strike 5B) ==="
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC \
    -DGPUBIO_ENABLE_CUDA=1 \
    -I"$REMOTE_DIR/backend/cuda_hip/include" \
    -I"$REMOTE_DIR/backend/cuda_hip/kernels" \
    -c "$REMOTE_DIR/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
    -o "$REMOTE_DIR/build_cuda/cuda_hip_align_backend.o"
ar rcs "$REMOTE_DIR/build_cuda/libgpubio_cuda_hip_backend.a" "$REMOTE_DIR/build_cuda/cuda_hip_align_backend.o"

python3 "$REMOTE_DIR/backend/cuda_hip/star_bridge/apply_x86_avx2_seqfuns.py" "$REMOTE_DIR/star_gpu/source/SequenceFuns.cpp"
sed -i "s|#include \".*metal_align_backend.hpp\"|#include \"$REMOTE_DIR/backend/cuda_hip/star_bridge/metal_align_backend.hpp\"|" "$REMOTE_DIR/star_gpu/source/StarMetalPipeline.cpp"
sed -i 's|\.\./\.\./\.\./mac_metal/include/metal_align_backend\.hpp||g' "$REMOTE_DIR/star_gpu/source/Makefile"
python3 "$REMOTE_DIR/backend/cuda_hip/star_bridge/apply_p2_e2e_opts.py" "$REMOTE_DIR/star_gpu/source/StarMetalPipeline.cpp"

cd "$REMOTE_DIR/star_gpu/source"
rm -f Depend.list STAR
make -j32 \
  CXXFLAGSextra="-O3 -march=native -fopenmp -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
  LDFLAGSextra="$REMOTE_DIR/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -fopenmp" \
  STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_cuda_s5b"

echo "=== [4/4] Track B: 32MB Tumor 2M Golden vs Strike 5B (16T NUMA0) + Bit-Exact BAM Check ==="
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
taskset -c 0-31 "$REMOTE_DIR/STAR_cpu" --runThreadN 16 --runMode genomeGenerate --genomeDir "$BENCH/idx" \
    --genomeFastaFiles "$BENCH/genome.fa" --sjdbGTFfile "$BENCH/genes.gtf" \
    --genomeSAindexNbases 12 --outTmpDir "$REMOTE_DIR/tmp_idx32" >/dev/null 2>&1
rm -rf "$REMOTE_DIR/tmp_idx32"

R1="$BENCH/tumor_500k_R1.fq"; R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"; R2_2M="$R2,$R2,$R2,$R2"
COMMON_2M="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
BSORT="--limitBAMsortRAM 8000000000 --chimOutType Junctions WithinBAM --outSAMtype BAM SortedByCoordinate"

rm -rf "$OUT/cpu16_2m_bsort" "$REMOTE_DIR/tmp_c16" && mkdir -p "$OUT/cpu16_2m_bsort"
t0=$(date +%s.%N)
taskset -c 0-31 "$REMOTE_DIR/STAR_cpu" --runThreadN 16 $COMMON_2M $BSORT --outTmpDir "$REMOTE_DIR/tmp_c16" --outFileNamePrefix "$OUT/cpu16_2m_bsort/" >/dev/null 2>&1
t1=$(date +%s.%N)
rm -rf "$REMOTE_DIR/tmp_c16"
python3 -c "print(f'TUMOR32M_CPU16_WALL: {float($t1)-float($t0):.3f}s')"

rm -rf "$OUT/gpu16_s5b_32m" "$REMOTE_DIR/tmp_g16" && mkdir -p "$OUT/gpu16_s5b_32m"
t0=$(date +%s.%N)
taskset -c 0-31 env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda_s5b" --runThreadN 16 $COMMON_2M --useMetal Yes $BSORT --outTmpDir "$REMOTE_DIR/tmp_g16" --outFileNamePrefix "$OUT/gpu16_s5b_32m/" >/dev/null 2>&1
t1=$(date +%s.%N)
rm -rf "$REMOTE_DIR/tmp_g16"
python3 -c "print(f'TUMOR32M_GPU16_S5B_WALL: {float($t1)-float($t0):.3f}s')"
grep -E "Metal|MetalTimer|PhaseTimer" "$OUT/gpu16_s5b_32m/Log.out" | tail -n 5

diff -q "$OUT/cpu16_2m_bsort/SJ.out.tab" "$OUT/gpu16_s5b_32m/SJ.out.tab" && echo "[0 DIFF] 32MB SJ.out.tab"
diff -q "$OUT/cpu16_2m_bsort/ReadsPerGene.out.tab" "$OUT/gpu16_s5b_32m/ReadsPerGene.out.tab" && echo "[0 DIFF] 32MB ReadsPerGene.out.tab"
diff -q <(sort "$OUT/cpu16_2m_bsort/Chimeric.out.junction") <(sort "$OUT/gpu16_s5b_32m/Chimeric.out.junction") && echo "[0 DIFF] 32MB Chimeric.out.junction"
python3 - << 'PY'
import gzip, struct, hashlib
def bam_body_hash_len(path):
    h = hashlib.sha256()
    with gzip.open(path, 'rb') as f:
        assert f.read(4) == b'BAM\x01'
        l_text = struct.unpack('<I', f.read(4))[0]
        f.read(l_text)
        n_ref = struct.unpack('<I', f.read(4))[0]
        for _ in range(n_ref):
            l_name = struct.unpack('<I', f.read(4))[0]
            f.read(l_name + 4)
        tot = 0
        while True:
            buf = f.read(1 << 20)
            if not buf: break
            h.update(buf)
            tot += len(buf)
    return tot, h.hexdigest()
l1, h1 = bam_body_hash_len("/tmp/gpubio_run/e2e_runs/cpu16_2m_bsort/Aligned.sortedByCoord.out.bam")
l2, h2 = bam_body_hash_len("/tmp/gpubio_run/e2e_runs/gpu16_s5b_32m/Aligned.sortedByCoord.out.bam")
print(f"[32MB BAM BODY] ref={l1} ({h1[:16]}) vs s5b={l2} ({h2[:16]}) BIT_EXACT={l1==l2 and h1==h2}")
PY

echo "=== Track A Background Status ==="
tail -n 6 "$REMOTE_DIR/grch38/prep.log" || true
REMOTE_EOF
