#!/usr/bin/env bash
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
HOST="${LAN_HOST:-song@127.0.0.1}"
SSH_KEY="${SSH_KEY:-/Users/user/.ssh/id_ed25519}"

ssh -o StrictHostKeyChecking=no -i "$SSH_KEY" "$HOST" "mkdir -p ~/work/gpubio_cuda_hip/backend/cuda_hip/scripts ~/work/gpubio_cuda_hip/grch38/{ref,idx,reads}"
scp -q -o StrictHostKeyChecking=no -i "$SSH_KEY" \
    "$ROOT/backend/cuda_hip/scripts/gen_grch38_2m_reads.py" \
    "$HOST:~/work/gpubio_cuda_hip/backend/cuda_hip/scripts/"

ssh -o StrictHostKeyChecking=no -i "$SSH_KEY" "$HOST" 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
RDIR="$HOME/work/gpubio_cuda_hip"
GDIR="$RDIR/grch38"

cat << 'BG_EOF' > "$GDIR/run_prep.sh"
#!/usr/bin/env bash
set -euo pipefail
export PATH="/usr/lib/wsl/lib:/usr/local/cuda-12.0/bin:$HOME/work/gpubio_cuda_hip/bin:$PATH"
PROXY_URL="$(awk '/^http[[:space:]]+/{print "http://"$2":"$3; exit}' /etc/proxychains4.conf 2>/dev/null || true)"
if [ -n "$PROXY_URL" ]; then
    export http_proxy="$PROXY_URL"
    export https_proxy="$PROXY_URL"
fi
RDIR="$HOME/work/gpubio_cuda_hip"
GDIR="$RDIR/grch38"
cd "$GDIR/ref"

echo "[GRCh38 $(date +%H:%M:%S)] Downloading GENCODE v47 GTF + GRCh38.p14 FASTA..."
if [ ! -f gencode.v47.primary_assembly.annotation.gtf ] && [ ! -f gencode.v47.primary_assembly.annotation.gtf.gz ]; then
    curl -fL --retry 3 -o gencode.v47.primary_assembly.annotation.gtf.gz \
        "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.primary_assembly.annotation.gtf.gz"
fi
echo "[GRCh38 $(date +%H:%M:%S)] GTF ready: $(ls -lh gencode.v47* | tr '\n' ' ')"

if [ ! -f GRCh38.primary_assembly.genome.fa ]; then
    for attempt in $(seq 1 20); do
        if curl -fL -C - --connect-timeout 20 --speed-time 30 --speed-limit 10240 \
            -o GRCh38.primary_assembly.genome.fa.gz \
            "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/GRCh38.primary_assembly.genome.fa.gz"; then
            break
        fi
        echo "[GRCh38 $(date +%H:%M:%S)] Resuming FASTA download (attempt $attempt)..."
        sleep 3
    done
fi
echo "[GRCh38 $(date +%H:%M:%S)] FASTA ready: $(ls -lh GRCh38.primary_assembly* | tr '\n' ' ')"

[ -f gencode.v47.primary_assembly.annotation.gtf.gz ] && pigz -df gencode.v47.primary_assembly.annotation.gtf.gz
[ -f GRCh38.primary_assembly.genome.fa.gz ] && pigz -df GRCh38.primary_assembly.genome.fa.gz

echo "[GRCh38 $(date +%H:%M:%S)] Generating 500K GRCh38 PE150 reads (background)..."
python3 "$RDIR/backend/cuda_hip/scripts/gen_grch38_2m_reads.py" \
    "$GDIR/ref/GRCh38.primary_assembly.genome.fa" \
    "$GDIR/ref/gencode.v47.primary_assembly.annotation.gtf" \
    "$GDIR/reads" 500000 &
PID_R=$!

echo "[GRCh38 $(date +%H:%M:%S)] Building 28.6GB GRCh38 STAR index (16T)..."
rm -rf "$GDIR/idx" "$GDIR/tmp_idx" && mkdir -p "$GDIR/idx"
"$RDIR/STAR_cpu" --runThreadN 16 --runMode genomeGenerate \
    --genomeDir "$GDIR/idx" \
    --genomeFastaFiles "$GDIR/ref/GRCh38.primary_assembly.genome.fa" \
    --sjdbGTFfile "$GDIR/ref/gencode.v47.primary_assembly.annotation.gtf" \
    --sjdbOverhang 149 \
    --outTmpDir "$GDIR/tmp_idx"
rm -rf "$GDIR/tmp_idx"
wait $PID_R
rm -f "$GDIR/ref/GRCh38.primary_assembly.genome.fa" "$GDIR/ref/gencode.v47.primary_assembly.annotation.gtf"
echo "GRCH38_READY $(date +%H:%M:%S)" > "$GDIR/READY"
echo "[GRCh38 $(date +%H:%M:%S)] ALL READY!"
BG_EOF
chmod +x "$GDIR/run_prep.sh"

nohup "$GDIR/run_prep.sh" > "$GDIR/prep.log" 2>&1 < /dev/null &
echo "PREP_PID=$!"
sleep 12
tail -n 20 "$GDIR/prep.log"
REMOTE_EOF
