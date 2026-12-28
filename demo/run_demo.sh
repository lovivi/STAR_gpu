#!/usr/bin/env bash
# One-command STAR_gpu demo: downloads a tiny reference bundle (~12 MB), builds a small
# genome index (~30 s), generates reproducible synthetic PE reads locally (~45 s), and
# benchmarks CPU mode vs GPU strict default (--fast No) vs GPU --fast Yes.
# Total runtime is typically ~5 minutes on a GPU machine (well under 30 minutes).
set -euo pipefail

RELEASE_TAG="v0.1.6-starsolo-gpu-stargpu"
REF_ARCHIVE="STAR_gpu-0.1.6-demo.tar.gz"
REF_URL="https://github.com/lovivi/STAR_gpu/releases/download/${RELEASE_TAG}/${REF_ARCHIVE}"
PKG_URL="https://github.com/lovivi/STAR_gpu/releases/download/${RELEASE_TAG}/STAR_gpu-0.1.6-linux-x86_64.tar.gz"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CACHE_DIR="${DEMO_CACHE_DIR:-$HERE/.cache}"

THREADS=""
REPEATS="${REPEATS:-3}"
PAIRS="${PAIRS:-6000000}"
STAR_BIN="${STAR_BIN:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    -t|--threads)
      THREADS="$2"; shift 2 ;;
    --repeats)
      REPEATS="$2"; shift 2 ;;
    --pairs)
      PAIRS="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: bash demo/run_demo.sh [path/to/STAR_gpu] [-t threads] [--repeats N] [--pairs N]"
      echo "Env vars: STAR_BIN, DEMO_CACHE_DIR, REPEATS, PAIRS"
      exit 0 ;;
    *)
      if [ -z "$STAR_BIN" ]; then STAR_BIN="$1"; fi
      shift ;;
  esac
done

# 1. Locate STAR binary (arg > PATH > auto-download prebuilt Linux package)
if [ -z "$STAR_BIN" ]; then
  if command -v STAR_gpu >/dev/null 2>&1; then
    STAR_BIN="$(command -v STAR_gpu)"
  elif command -v STAR >/dev/null 2>&1; then
    STAR_BIN="$(command -v STAR)"
  fi
fi

if [ -z "$STAR_BIN" ]; then
  if [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ]; then
    mkdir -p "$CACHE_DIR/pkg"
    PKG_ARCHIVE="$CACHE_DIR/STAR_gpu-0.1.6-linux-x86_64.tar.gz"
    if [ ! -x "$CACHE_DIR/pkg/STAR_gpu-0.1.6-linux-x86_64/bin/STAR_gpu" ]; then
      echo "[demo] Downloading prebuilt Linux STAR_gpu package..."
      curl -fL --retry 3 "$PKG_URL" -o "$PKG_ARCHIVE"
      tar -xzf "$PKG_ARCHIVE" -C "$CACHE_DIR/pkg"
    fi
    STAR_BIN="$CACHE_DIR/pkg/STAR_gpu-0.1.6-linux-x86_64/bin/STAR_gpu"
  else
    echo "Pass the STAR_gpu binary path as the first argument (or set STAR_BIN)." >&2
    echo "Prebuilt packages: https://github.com/lovivi/STAR_gpu/releases/tag/${RELEASE_TAG}" >&2
    exit 1
  fi
fi
STAR_BIN="$(cd "$(dirname "$STAR_BIN")" && pwd)/$(basename "$STAR_BIN")"

if [ -z "$THREADS" ]; then
  NPROC_VAL=$( (command -v nproc >/dev/null 2>&1 && nproc) || sysctl -n hw.ncpu 2>/dev/null || echo 8 )
  THREADS=$(( NPROC_VAL < 16 ? NPROC_VAL : 16 ))
  [ "$THREADS" -lt 1 ] && THREADS=1
fi

# 2. Download tiny reference bundle (~12 MB) and build index locally (~30 s)
REF_DIR="$CACHE_DIR/ref"
IDX_DIR="$CACHE_DIR/idx_32mb_sjdb99"
if [ ! -f "$REF_DIR/genome.fa" ] || [ ! -f "$REF_DIR/genes.gtf" ]; then
  mkdir -p "$REF_DIR"
  echo "[demo] Downloading small reference bundle (~12 MB)..."
  curl -fL --retry 3 "$REF_URL" -o "$CACHE_DIR/$REF_ARCHIVE"
  tar -xzf "$CACHE_DIR/$REF_ARCHIVE" -C "$REF_DIR"
fi

if [ ! -f "$IDX_DIR/SA" ]; then
  echo "[demo] Building 32 MB reference index locally (~30 s)..."
  IDX_TMP="$CACHE_DIR/idx_32mb_tmp_$$"
  rm -rf "$IDX_TMP"
  "$STAR_BIN" --useMetal No --runMode genomeGenerate --runThreadN "$THREADS" \
    --genomeDir "$IDX_DIR" --genomeFastaFiles "$REF_DIR/genome.fa" \
    --sjdbGTFfile "$REF_DIR/genes.gtf" --sjdbOverhang 99 --outTmpDir "$IDX_TMP" \
    > "$CACHE_DIR/genome_generate.log" 2>&1
  rm -rf "$IDX_TMP"
fi

# 3. Generate reproducible synthetic paired-end reads locally
READ_DIR="$CACHE_DIR/reads_${PAIRS}"
if [ ! -f "$READ_DIR/sim_${PAIRS}_R1.fq.gz" ]; then
  echo "[demo] Generating $PAIRS synthetic PE150 read pairs locally..."
  python3 "$HERE/gen_reads.py" "$REF_DIR/genome.fa" "$READ_DIR" --pairs "$PAIRS" > /dev/null
fi
R1="$READ_DIR/sim_${PAIRS}_R1.fq.gz"
R2="$READ_DIR/sim_${PAIRS}_R2.fq.gz"

echo "============================================================"
echo " STAR_gpu demo benchmark"
echo " Binary  : $STAR_BIN"
echo " Threads : $THREADS   Repeats per mode: $REPEATS   Read pairs: $PAIRS"
echo " Profile : --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts"
echo "============================================================"

WORK="$CACHE_DIR/runs_$$"
mkdir -p "$WORK"
trap 'rm -rf "$WORK"' EXIT

run_mode() {
  local label="$1"
  local use_metal="$2"
  local fast="$3"
  local -a walls=()
  local last_dir=""
  for ((i = 1; i <= REPEATS; i++)); do
    local out="$WORK/${label}_$i"
    local tmp="$WORK/${label}_tmp_$i"
    mkdir -p "$out"
    local t0 t1 w
    t0=$(python3 -c 'import time; print(time.monotonic())')
    "$STAR_BIN" --genomeDir "$IDX_DIR" --readFilesIn "$R1" "$R2" --readFilesCommand zcat \
      --runThreadN "$THREADS" --useMetal "$use_metal" --fast "$fast" \
      --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts \
      --outFileNamePrefix "$out/" --outTmpDir "$tmp" > "$out/stdout.log" 2>&1
    t1=$(python3 -c 'import time; print(time.monotonic())')
    w=$(python3 -c "print(round($t1 - $t0, 2))")
    walls+=("$w")
    last_dir="$out"
    rm -rf "$tmp"
  done
  python3 - "${walls[@]}" > "$WORK/${label}_walls.txt" <<'PY'
import sys
vals = [float(x) for x in sys.argv[1:]]
s = sorted(vals)
med = s[len(s)//2] if len(s) % 2 else (s[len(s)//2 - 1] + s[len(s)//2]) / 2
print(",".join(f"{v:g}" for v in vals))
print(f"{med:.2f}")
PY
  echo "$last_dir"
}

echo
echo "[1/3] Running CPU baseline (--useMetal No)..."
CPU_DIR=$(run_mode cpu No No | tail -1)
echo "[2/3] Running GPU default strict mode (--useMetal Yes --fast No)..."
GPU_NO_DIR=$(run_mode gpu_strict Yes No | tail -1)
echo "[3/3] Running GPU --fast Yes mode..."
GPU_YES_DIR=$(run_mode gpu_fast Yes Yes | tail -1)

CPU_MED=$(sed -n '2p' "$WORK/cpu_walls.txt")
CPU_RUNS=$(sed -n '1p' "$WORK/cpu_walls.txt")
GN_MED=$(sed -n '2p' "$WORK/gpu_strict_walls.txt")
GN_RUNS=$(sed -n '1p' "$WORK/gpu_strict_walls.txt")
GY_MED=$(sed -n '2p' "$WORK/gpu_fast_walls.txt")
GY_RUNS=$(sed -n '1p' "$WORK/gpu_fast_walls.txt")

PAR_NO_JSON=$(python3 "$HERE/check_parity.py" "$CPU_DIR" "$GPU_NO_DIR" || true)
PAR_YES_JSON=$(python3 "$HERE/check_parity.py" "$CPU_DIR" "$GPU_YES_DIR" || true)

python3 - "$CPU_MED" "$CPU_RUNS" "$GN_MED" "$GN_RUNS" "$GY_MED" "$GY_RUNS" "$PAR_NO_JSON" "$PAR_YES_JSON" <<'PY'
import json, sys
c_med = float(sys.argv[1]); c_runs = sys.argv[2]
n_med = float(sys.argv[3]); n_runs = sys.argv[4]
y_med = float(sys.argv[5]); y_runs = sys.argv[6]
pn = json.loads(sys.argv[7])
py = json.loads(sys.argv[8])

def sp(x): return f"{c_med/x:.2f}x" if x > 0 else "-"

print()
print("=" * 96)
print("RESULTS (wall-clock seconds, median of runs)")
print("=" * 96)
print(f"{'Mode':<32} | {'Median':>8} | {'Runs':<22} | {'Speedup':>8} | Parity vs CPU")
print("-" * 96)
print(f"{'CPU (--useMetal No)':<32} | {c_med:>7.2f}s | {c_runs:<22} | {'1.00x':>8} | reference")
pstr = "PASS (0-DIFF)" if pn['l1_equal'] else f"DIFF (log={pn['log_diff_lines']}, sj={pn['sj_diff_rows']}, rpg={pn['rpg_diff_genes']})"
print(f"{'GPU default (--fast No)':<32} | {n_med:>7.2f}s | {n_runs:<22} | {sp(n_med):>8} | {pstr}")
print(f"{'GPU --fast Yes':<32} | {y_med:>7.2f}s | {y_runs:<22} | {sp(y_med):>8} | log={py['log_diff_lines']}, sj={py['sj_diff_rows']}, rpg={py['rpg_diff_genes']}")
print("-" * 96)
print("Notes:")
print(" - CPU mode runs the upstream STAR code inside the same binary.")
print(" - GPU default (--fast No) is the strict mode designed to match upstream output.")
print(" - --fast Yes allows small multimapper tie / label differences for higher speed.")
PY
