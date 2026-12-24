#!/usr/bin/env bash
# Build a self-contained STAR_gpu bundle (binary + CUDA runtime + STAR symlink).
# Usage: package_star_gpu.sh [--version TAG]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
VER="0.1.6"
if [ "${1:-}" = "--version" ]; then VER="${2:?missing version}"; shift 2; fi

if [ "${SKIP_BUILD:-0}" != "1" ]; then bash "$ROOT/backend/cuda_hip/scripts/build_star_gpu.sh"; fi

PKG="$ROOT/dist/STAR_gpu-${VER}-linux-x86_64-cuda"
rm -rf "$PKG"
mkdir -p "$PKG/bin" "$PKG/lib"
cp "$ROOT/STAR_gpu" "$PKG/bin/STAR_gpu"
strip --strip-debug "$PKG/bin/STAR_gpu"
chmod +x "$PKG/bin/STAR_gpu"
if strings -a "$PKG/bin/STAR_gpu" | grep -E '/home/|/Users/' >/dev/null; then
  echo "ERROR: bundled binary still embeds local home paths" >&2
  exit 1
fi
ln -sfn STAR_gpu "$PKG/bin/STAR"
cp -L /usr/local/cuda-12.0/lib64/libcudart.so.12 "$PKG/lib/libcudart.so.12"

cat > "$PKG/README.txt" <<'TXT'
STAR_gpu — GPU-accelerated STAR 2.7.11b (CUDA / Linux x86-64)
============================================================

Quick start (drop-in replacement for upstream STAR):
  export PATH="$PWD/bin:$PATH"
  STAR --genomeDir /path/to/idx --readFilesIn R1.fq.gz R2.fq.gz --readFilesCommand zcat \
       --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts

Options added by STAR_gpu (all 407 upstream STAR 2.7.11b parameters unchanged):
  --useMetal Yes|No   Default Yes (GPU on). No forces the exact upstream CPU path.
  --gpuDevice N       Default -1 (auto; honors CUDA_VISIBLE_DEVICES). N>=0 selects GPU N
                      before warmup; invalid/unavailable indices exit cleanly with code 102.

Runtime requirements:
  - x86-64 CPU with AVX2 + FMA (checked at startup).
  - NVIDIA driver supporting CUDA 12 (libcudart.so.12 is bundled in ../lib).
  - No Python, htslib, zcat/pigz, or STAR installation needed.
  - VRAM adapts automatically: FullResident -> HybridPagedSA -> ZeroCopyMappedSA.
    If no GPU is usable or an option is unsupported on GPU (e.g. --var, --wasp,
    2-pass pass1, SuperTranscriptome, PairedKeepInputOrder), STAR_gpu logs the exact
    reason and falls back to the upstream CPU STAR path (strict 0-DIFF).

Diagnostics:
  STAR --version
  STAR --help | grep -A2 -E 'useMetal|gpuDevice'
TXT

(cd "$PKG" && sha256sum bin/STAR_gpu lib/libcudart.so.12 > SHA256SUMS)
tar -czf "$PKG.tar.gz" -C "$ROOT/dist" "$(basename "$PKG")"
echo "[OK] Bundle: $PKG.tar.gz ($(du -sh "$PKG.tar.gz" | cut -f1))"
