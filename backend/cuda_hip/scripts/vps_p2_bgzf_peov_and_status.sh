#!/usr/bin/env bash
set -euo pipefail

echo "=== [1] TRACK A: GRCh38 Background Progress ==="
ps -ef | grep -E "prep_grch38|curl|wget|gunzip|STAR_cpu" | grep -v grep || true
ls -lh /tmp/gpubio_run/grch38/ 2>/dev/null || true
ls -lh /tmp/gpubio_run/grch38/idx/ 2>/dev/null | head -n 20 || true
tr '\r' '\n' < /tmp/gpubio_run/grch38/prep.log 2>/dev/null | tail -n 12 || true

echo "=== [2] TRACK B: Compile & Run M7b GPU BGZF + M9a GPU peOverlap ==="
cd /tmp/gpubio_run/backend/cuda_hip
export PATH="/tmp/gpubio_run/bin:$PATH"

nvcc -O3 -std=c++17 -arch=sm_120 --use_fast_math \
    -Iinclude -Ikernels \
    tests/bench_gpu_bgzf_peov_cuda.cu \
    -lz -o /tmp/gpubio_run/bench_gpu_bgzf_peov_cuda

/tmp/gpubio_run/bench_gpu_bgzf_peov_cuda

echo "=== [3] Rebuild libgpubio_cuda_backend.a (with reverted 12U overhang) ==="
mkdir -p /tmp/gpubio_run/build_cuda
cd /tmp/gpubio_run/build_cuda
cmake /tmp/gpubio_run/backend/cuda_hip \
    -DCMAKE_BUILD_TYPE=Release \
    -DGPUBIO_BACKEND=CUDA \
    -DCMAKE_CUDA_ARCHITECTURES=120 >/dev/null
cmake --build . --target gpubio_cuda_backend -j 16
cp libgpubio_cuda_backend.a /tmp/gpubio_run/star_gpu/source/libgpubio_cuda_backend.a

echo "=== DONE_BGZF_PEOV_CHECK ==="
