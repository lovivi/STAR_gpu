#!/usr/bin/env bash
# Fast STARsolo CB_UMI_Simple GPU regression on the 500k 10x 3' v3.1 diagnostic sample.
#
# Compares the GPU run against the archived vanilla STAR_cpu baseline:
#   Solo.out/Gene/{Summary.csv, raw/barcodes.tsv, raw/features.tsv, raw/matrix.mtx}
#   Solo.out/{Barcodes.stats, Gene/Features.stats}, SJ.out.tab
#   Log.final.out (ignoring timestamps / mapping speed)
# and requires the Metal pipeline to be actually active.
#
# Usage: solo500k_check.sh [binary] [tag]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BIN="${1:-$ROOT/STAR_cuda_s15}"
TAG="${2:-$(date +%Y%m%d_%H%M%S)}"
FQ_DIR="${SOLO500K_FQ_DIR:-/path/to/scratch/tmp_diag_solo}"
BASE="${SOLO500K_CPU_BASELINE:-/path/to/scratch/tmp_diag_solo/cpu}"
OUT="${SOLO500K_OUT_ROOT:-$ROOT/runs/solo500k}/$TAG"
IDX="${GRCH38_IDX:-$ROOT/grch38/idx}"
WL="${SOLO_CB_WHITELIST:-/path/to/um_scrna/ref/3M-february-2018.txt}"

export PATH="/usr/lib/wsl/lib:/usr/local/cuda/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

if [ ! -x "$BIN" ]; then echo "binary not executable: $BIN" >&2; exit 2; fi
if [ ! -f "$BASE/Solo.out/Gene/Summary.csv" ]; then echo "missing CPU baseline: $BASE" >&2; exit 2; fi

rm -rf "$OUT"
mkdir -p "$OUT"
cat "$IDX/Genome" "$IDX/SA" "$IDX/SAindex" > /dev/null

t0=$(date +%s.%N)
GPUBIO_CUDA_TIER=full "$BIN" --runThreadN 16 --genomeDir "$IDX" \
  --readFilesIn "$FQ_DIR/R2.fq" "$FQ_DIR/R1.fq" \
  --soloType CB_UMI_Simple --soloCBlen 16 --soloUMIlen 12 --soloBarcodeReadLength 0 \
  --soloCBwhitelist "$WL" --outSAMtype None --useMetal Yes \
  --outFileNamePrefix "$OUT/" --outTmpDir "$OUT/tmp" > "$OUT/stdout.log" 2>&1
t1=$(date +%s.%N)
WALL=$(python3 -c "print(f'{$t1-$t0:.3f}')")

fail=0
if ! grep -aq '\[Metal\] Completed Zero-Bubble' "$OUT/Log.out"; then
  echo "[FAIL] Metal pipeline did not run (check $OUT/Log.out)"; fail=1
else
  grep -a '\[Metal\] Completed Zero-Bubble' "$OUT/Log.out" | sed 's/^/  /'
fi

for rel in \
  Solo.out/Gene/Summary.csv \
  Solo.out/Gene/raw/barcodes.tsv Solo.out/Gene/raw/features.tsv Solo.out/Gene/raw/matrix.mtx \
  Solo.out/Gene/filtered/barcodes.tsv Solo.out/Gene/filtered/features.tsv Solo.out/Gene/filtered/matrix.mtx \
  Solo.out/Gene/Features.stats Solo.out/Barcodes.stats Solo.out/Gene/UMIperCellSorted.txt \
  SJ.out.tab; do
  if [ ! -f "$OUT/$rel" ]; then echo "[FAIL] missing $rel"; fail=1
  elif cmp -s "$BASE/$rel" "$OUT/$rel"; then echo "[ OK ] $rel"
  else echo "[FAIL] $rel differs"; fail=1; fi
done

# Log.final: ignore the timing/speed lines and compare every metric line.
if diff -q <(grep -vE 'Started|Finished|Mapping speed' "$BASE/Log.final.out") \
           <(grep -vE 'Started|Finished|Mapping speed' "$OUT/Log.final.out") >/dev/null; then
  echo "[ OK ] Log.final.out (metrics)"
else
  echo "[FAIL] Log.final.out metrics differ:"
  diff -u <(grep -vE 'Started|Finished|Mapping speed' "$BASE/Log.final.out") \
          <(grep -vE 'Started|Finished|Mapping speed' "$OUT/Log.final.out") | sed -n '1,40p' || true
  fail=1
fi

echo "wall=${WALL}s out=$OUT"
[ "$fail" -eq 0 ] && echo 'RESULT: PASS (500k STARsolo GPU parity)'
exit "$fail"
