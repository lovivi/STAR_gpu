#!/usr/bin/env bash
# Reproducible local rebuild for the gpubio CUDA/HIP STAR on 127.0.0.1 (RTX 4090D / sm_89).
#
# All source modifications live in backend/cuda_hip/; star_gpu/source/*.cpp are regenerated
# from their *.orig/*.orig_* snapshots by the patchers below (never edit star_gpu/source by hand).
# Mirrors the flags of backend/cuda_hip/scripts/lan_rebuild_and_test.sh (CUDA 12.0, zlib-ng if built).
#
# Usage:
#   build_star_gpu.sh [--force-cuda] [--parity-dump] [--output <binary-name>]
#
# --force-cuda      rebuild cuda_hip_align_backend.o even if sources/flags are unchanged
# --parity-dump     add env-gated per-read mapping signature dump (GPUBIO_DIFF_DUMP /
#                   GPUBIO_DIFF_READS); see backend/cuda_hip/include/gpubio_diff_dump.h
# --output NAME     extra binary copy under workspace root (default: STAR_gpu; STAR -> STAR_gpu symlink is always updated)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
OUT_BIN="STAR_gpu"
FORCE_CUDA=0
PARITY_DUMP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --force-cuda) FORCE_CUDA=1 ;;
    --parity-dump) PARITY_DUMP=1 ;;
    --output) OUT_BIN="${2:?missing output name}"; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -d "$CUDA_HOME/bin" ] && [ -d /usr/local/cuda-12.0/bin ]; then CUDA_HOME=/usr/local/cuda-12.0; fi
ARCH="${ARCH:-sm_89}"
export ARCH
export PATH="/usr/lib/wsl/lib:$CUDA_HOME/bin:$ROOT/bin:$PATH"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
cd "$ROOT"

echo "[1/4] Applying source patches (from *.orig snapshots)"
python3 backend/cuda_hip/star_bridge/apply_p2_e2e_opts.py star_gpu/source/StarMetalPipeline.cpp
python3 backend/cuda_hip/star_bridge/apply_stitch_opts.py star_gpu/source
python3 backend/cuda_hip/star_bridge/apply_x86_avx2_seqfuns.py star_gpu/source/SequenceFuns.cpp
python3 backend/cuda_hip/star_bridge/apply_solo_perf.py star_gpu/source
python3 backend/cuda_hip/star_bridge/apply_solo_diag.py star_gpu/source/StarMetalPipeline.cpp
python3 backend/cuda_hip/star_bridge/apply_starcompat.py star_gpu/source
if [ "$PARITY_DUMP" -eq 1 ]; then
  python3 backend/cuda_hip/scripts/apply_parity_dump.py star_gpu/source
else
  python3 backend/cuda_hip/scripts/apply_parity_dump.py star_gpu/source --restore
fi
echo "[1/4] parity_dump=$PARITY_DUMP"

echo "[2/4] Building CUDA backend"
LIB="$ROOT/build_cuda/libgpubio_cuda_hip_backend.a"
if [ "$ARCH" = "multi" ]; then
  GENCODE_ARGS="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_80,code=compute_80 -gencode arch=compute_90,code=compute_90"
  CUDA_FLAGS="-O3 -std=c++17 $GENCODE_ARGS -Xcompiler -fPIC -Xptxas -v -DGPUBIO_ENABLE_CUDA=1 -Ibackend/cuda_hip/include -Ibackend/cuda_hip/kernels"
else
  CUDA_FLAGS="-O3 -std=c++17 -arch=$ARCH -Xcompiler -fPIC -Xptxas -v -DGPUBIO_ENABLE_CUDA=1 -Ibackend/cuda_hip/include -Ibackend/cuda_hip/kernels"
fi
NEED_CUDA=$FORCE_CUDA
if [ "$NEED_CUDA" -eq 0 ]; then
  if [ ! -f "$LIB" ] || [ ! -f "$ROOT/build_cuda/nvcc.flags" ] || [ "$(cat "$ROOT/build_cuda/nvcc.flags" 2>/dev/null)" != "$CUDA_FLAGS" ]; then
    NEED_CUDA=1
  elif [ -n "$(find backend/cuda_hip/src backend/cuda_hip/include backend/cuda_hip/kernels \
        -type f \( -name '*.cu' -o -name '*.cuh' -o -name '*.hpp' -o -name '*.h' \) \
        -newer "$LIB" -print -quit)" ]; then
    NEED_CUDA=1
  fi
fi
if [ "$NEED_CUDA" -eq 1 ]; then
  # shellcheck disable=SC2086
  nvcc $CUDA_FLAGS -c backend/cuda_hip/src/cuda_hip_align_backend.cu \
    -o "$ROOT/build_cuda/cuda_hip_align_backend.o" > "$ROOT/build_cuda/nvcc.log" 2>&1 \
    || { tail -40 "$ROOT/build_cuda/nvcc.log"; exit 1; }
  echo "$CUDA_FLAGS" > "$ROOT/build_cuda/nvcc.flags"
  rm -f "$LIB"
  ar rcs "$LIB" "$ROOT/build_cuda/cuda_hip_align_backend.o"
else
  echo "  (backend sources/flags unchanged; reusing $LIB)"
fi

SPILLS=$(grep 'spill stores' "$ROOT/build_cuda/nvcc.log" 2>/dev/null | grep -v '0 bytes spill stores, 0 bytes spill loads' || true)
if [ -n "$SPILLS" ]; then
  echo "ERROR: ptxas reports register spills:" >&2
  echo "$SPILLS" >&2
  exit 1
fi
echo "  spill check: 0 bytes spill stores/loads"

# Optional AVX2/AVX-512 static zlib-ng (same check as lan_rebuild_and_test.sh)
ZLIB_NG_LIB=""
if [ -s "$ROOT/third_party_opt/zlib-ng-build/libz.a" ]; then
  ZLIB_NG_LIB="$ROOT/third_party_opt/zlib-ng-build/libz.a"
  echo "  linking static zlib-ng: $ZLIB_NG_LIB"
fi

echo "[3/4] Linking STAR (CXX + OpenMP + AVX2)"
cd "$ROOT/star_gpu/source"
sed -i 's/-march=native/-mavx2 -mfma -mtune=generic/g' htslib/Makefile
rm -f ./*.o opal/*.o htslib/*.o STAR
rm -f STAR StarMetalPipeline.o stitchWindowAligns.o ReadAlign_alignBAM.o htslib/bgzf.o extendAlign.o SequenceFuns.o STAR.o \
      ReadAlign_assignAlignToWindow.o stitchAlignToTranscript.o Parameters.o BAMoutput.o bamSortByCoordinate.o \
      ReadAlign_quantTranscriptome.o Transcriptome_quantAlign.o Parameters_openReadsFiles.o \
      SoloFeature_countCBgeneUMI.o SoloReadFeature_inputRecords.o SoloFeature_collapseUMIall.o
if ! make -j16 \
  CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" \
  CXXFLAGSextra="-O3 -mavx2 -mfma -mtune=generic -fopenmp -I$ROOT/backend/cuda_hip/include -I$ROOT/backend/cuda_hip/star_bridge -std=c++17" \
  LDFLAGSextra="$LIB $ZLIB_NG_LIB -L$CUDA_HOME/lib64 '-Wl,-rpath,\$\$ORIGIN/../lib' '-Wl,-rpath,\$\$ORIGIN/lib' -Wl,-rpath,$CUDA_HOME/lib64 -lcudart -ldl -fopenmp" \
  BUILD_PLACE="${STAR_GPU_BUILD_PLACE:-STAR_gpu}" \
  GIT_BRANCH_COMMIT_DIFF="${STAR_GPU_GIT_INFO:--D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-$(git rev-parse --short HEAD 2>/dev/null || echo source)\"'}" \
  STAR > "$ROOT/build_cuda/make.log" 2>&1; then
  tail -60 "$ROOT/build_cuda/make.log"
  exit 1
fi
cp STAR "$ROOT/STAR_gpu"
ln -sfn STAR_gpu "$ROOT/STAR"
if [ "$OUT_BIN" != "STAR" ] && [ "$OUT_BIN" != "STAR_gpu" ]; then
  cp STAR "$ROOT/$OUT_BIN"
fi
echo "[4/4] Built $ROOT/STAR_gpu (STAR -> STAR_gpu; extra=$OUT_BIN; $(stat -c '%s bytes, %y' "$ROOT/STAR_gpu"))"
