#!/usr/bin/env bash
# Dual-track: (1) Launch GRCh38.p14 + GENCODE v47 download & index in background;
#             (2) Profile exact prodWait & cpuConsume sub-stage breakdown on Blackwell 48GB.
set -euo pipefail

VPS_HOST="${VPS_HOST:-root@vps-blackwell.example.com}"
VPS_PORT="${VPS_PORT:-21528}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519}"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/tmp/gpubio_known_hosts -o ConnectTimeout=15 -p "$VPS_PORT" -i "$SSH_KEY")

ssh "${SSH_OPTS[@]}" "$VPS_HOST" 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
REMOTE_DIR="/tmp/gpubio_run"

echo "=== [Track A] Launching Background Human GRCh38.p14 + GENCODE v47 Download & STAR Index ==="
mkdir -p "$REMOTE_DIR/grch38/idx"
cat << 'GRCH_EOF' > "$REMOTE_DIR/grch38/prep_grch38.sh"
#!/usr/bin/env bash
set -euo pipefail
export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
DIR="/tmp/gpubio_run/grch38"
cd "$DIR"
echo "[$(date)] Starting GRCh38.p14 + GENCODE v47 download..."
if [ ! -f GRCh38.primary_assembly.genome.fa ]; then
    curl -L --retry 3 -o GRCh38.primary_assembly.genome.fa.gz \
        https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/GRCh38.primary_assembly.genome.fa.gz
    echo "[$(date)] Decompressing GRCh38 FASTA..."
    gunzip -f GRCh38.primary_assembly.genome.fa.gz
fi
if [ ! -f gencode.v47.primary_assembly.annotation.gtf ]; then
    curl -L --retry 3 -o gencode.v47.primary_assembly.annotation.gtf.gz \
        https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.primary_assembly.annotation.gtf.gz
    echo "[$(date)] Decompressing GENCODE v47 GTF..."
    gunzip -f gencode.v47.primary_assembly.annotation.gtf.gz
fi
if [ ! -f "$DIR/idx/SA" ]; then
    echo "[$(date)] Building full Human GRCh38 STAR 2.7.11b index (48 threads)..."
    rm -rf "$DIR/tmp_idx"
    /tmp/gpubio_run/STAR_cpu --runThreadN 48 --runMode genomeGenerate \
        --genomeDir "$DIR/idx" \
        --genomeFastaFiles "$DIR/GRCh38.primary_assembly.genome.fa" \
        --sjdbGTFfile "$DIR/gencode.v47.primary_assembly.annotation.gtf" \
        --sjdbOverhang 149 \
        --outTmpDir "$DIR/tmp_idx"
    rm -rf "$DIR/tmp_idx"
fi
echo "[$(date)] GRCH38_INDEX_READY"
ls -lh "$DIR/idx/Genome" "$DIR/idx/SA" "$DIR/idx/SAindex"
GRCH_EOF
chmod +x "$REMOTE_DIR/grch38/prep_grch38.sh"

if ! pgrep -f prep_grch38.sh >/dev/null 2>&1; then
    nohup bash "$REMOTE_DIR/grch38/prep_grch38.sh" > "$REMOTE_DIR/grch38/prep.log" 2>&1 < /dev/null &
    sleep 2
    echo "Background GRCh38 prep PID: $(pgrep -f prep_grch38.sh || echo starting)"
    head -n 5 "$REMOTE_DIR/grch38/prep.log" || true
else
    echo "GRCh38 prep already running: $(pgrep -f prep_grch38.sh)"
    tail -n 5 "$REMOTE_DIR/grch38/prep.log" || true
fi

echo ""
echo "=== [Track B] Exact Breakdown of bw_m5_2m_none + GPUBIO_DIAG_FAST=1 on 2M ==="
grep -E 'Metal|PhaseTimer|MetalTimer' "$REMOTE_DIR/e2e_runs/bw_m5_2m_none/Log.out" | tail -n 5 || true

BENCH="$REMOTE_DIR/e2e_32mb_bench"
OUT="$REMOTE_DIR/e2e_runs"
R1="$BENCH/tumor_500k_R1.fq"; R2="$BENCH/tumor_500k_R2.fq"
R1_2M="$R1,$R1,$R1,$R1"; R2_2M="$R2,$R2,$R2,$R2"
COMMON_2M="--genomeDir $BENCH/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"
rm -rf "$OUT/bw_diag" "$REMOTE_DIR/tmp_diag"
mkdir -p "$OUT/bw_diag"
GPUBIO_CUDA_TIER=full GPUBIO_DIAG_FAST=1 "$REMOTE_DIR/STAR_cuda" --runThreadN 16 $COMMON_2M --useMetal Yes --chimOutType Junctions --outSAMtype None \
    --outTmpDir "$REMOTE_DIR/tmp_diag" --outFileNamePrefix "$OUT/bw_diag/" >/dev/null 2>&1
rm -rf "$REMOTE_DIR/tmp_diag"
grep -E 'Metal|PhaseTimer|MetalTimer|FastDiag' "$OUT/bw_diag/Log.out" | tail -n 6 || true

echo ""
echo "=== Checking CPU affinity / NUMA topology on EPYC 9354 ==="
lscpu | grep -E "NUMA|Socket|MHz" || true
REMOTE_EOF
