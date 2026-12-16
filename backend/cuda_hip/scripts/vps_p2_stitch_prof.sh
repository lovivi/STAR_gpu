#!/usr/bin/env bash
set -euo pipefail
export PATH="/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH"
REMOTE_DIR=/tmp/gpubio_run
SRC="$REMOTE_DIR/star_gpu/source/ReadAlign_stitchPieces.cpp"
cp "${SRC}.orig" "$SRC"

python3 - << 'PY'
from pathlib import Path
p = Path('/tmp/gpubio_run/star_gpu/source/ReadAlign_stitchPieces.cpp')
s = p.read_text()
hdr = """#include <atomic>
#include <chrono>
#include <cstdio>
static std::atomic<uint64_t> g_dp_nw1_ns{0}, g_dp_nw2p_ns{0}, g_dp_nw1_cnt{0}, g_dp_nw2p_cnt{0};
static std::atomic<uint64_t> g_dp_nwa_hi_ns{0}, g_dp_nwa_hi_cnt{0}, g_dp_win_tot{0};
struct DpProfDump {
    ~DpProfDump() {
        if (g_dp_nw1_cnt.load() + g_dp_nw2p_cnt.load() > 0) {
            std::fprintf(stderr, "[DP_PROF] nW==1: cnt=%llu ms=%.1f | nW>=2: cnt=%llu ms=%.1f (tot_wins=%llu) | nWA>=16: wins=%llu ms=%.1f\\n",
                (unsigned long long)g_dp_nw1_cnt.load(), g_dp_nw1_ns.load()*1e-6,
                (unsigned long long)g_dp_nw2p_cnt.load(), g_dp_nw2p_ns.load()*1e-6,
                (unsigned long long)g_dp_win_tot.load(),
                (unsigned long long)g_dp_nwa_hi_cnt.load(), g_dp_nwa_hi_ns.load()*1e-6);
        }
    }
} g_dp_prof_dump;
"""
s = hdr + s
s = s.replace('trBest =trInit; //initialize next/best',
              'uint _orig_nW = nW; auto _tdp0 = std::chrono::steady_clock::now(); trBest =trInit; //initialize next/best', 1)
s = s.replace('stitchWindowAligns(0, nWA[iW], 0, WAincl, 0, 0, trA, Lread, WA[iW], R[trA.roStr==0 ? 0:2], mapGen, P, trAll[iW1], nWinTr+iW1, this);',
              'auto _tw0 = std::chrono::steady_clock::now(); stitchWindowAligns(0, nWA[iW], 0, WAincl, 0, 0, trA, Lread, WA[iW], R[trA.roStr==0 ? 0:2], mapGen, P, trAll[iW1], nWinTr+iW1, this); if (nWA[iW] >= 16) { g_dp_nwa_hi_cnt.fetch_add(1, std::memory_order_relaxed); g_dp_nwa_hi_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-_tw0).count(), std::memory_order_relaxed); }', 1)
s = s.replace('nW=iW1;//only count windows that had alignments',
              'auto _dt = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-_tdp0).count(); if (_orig_nW <= 1) { g_dp_nw1_cnt.fetch_add(1, std::memory_order_relaxed); g_dp_nw1_ns.fetch_add(_dt, std::memory_order_relaxed); } else { g_dp_nw2p_cnt.fetch_add(1, std::memory_order_relaxed); g_dp_nw2p_ns.fetch_add(_dt, std::memory_order_relaxed); g_dp_win_tot.fetch_add(_orig_nW, std::memory_order_relaxed); } nW=iW1;//only count windows that had alignments', 1)
p.write_text(s)
PY

cd "$REMOTE_DIR/star_gpu/source"
rm -f ReadAlign_stitchPieces.o STAR
make -j16 CXXFLAGSextra="-O3 -march=native -fopenmp -I$REMOTE_DIR/backend/cuda_hip/include -I$REMOTE_DIR/backend/cuda_hip/star_bridge -std=c++17" \
     LDFLAGSextra="$REMOTE_DIR/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -fopenmp" \
     STAR >/dev/null
cp STAR "$REMOTE_DIR/STAR_cuda_prof"

OUT="$REMOTE_DIR/e2e_runs"
rm -rf "$OUT/st_prof2" "$REMOTE_DIR/tmp_st_prof2"
mkdir -p "$OUT/st_prof2"
taskset -c 0-31 env GPUBIO_CUDA_TIER=full "$REMOTE_DIR/STAR_cuda_prof" \
    --runThreadN 16 --genomeDir "$REMOTE_DIR/grch38/idx" \
    --readFilesIn "$REMOTE_DIR/grch38/reads/grch38_500k_R1.fq" "$REMOTE_DIR/grch38/reads/grch38_500k_R2.fq" \
    --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --quantMode GeneCounts --useMetal Yes --outSAMtype None \
    --outTmpDir "$REMOTE_DIR/tmp_st_prof2" --outFileNamePrefix "$OUT/st_prof2/"
rm -rf "$REMOTE_DIR/tmp_st_prof2"
cp "${SRC}.orig" "$SRC"
rm -f "$REMOTE_DIR/star_gpu/source/ReadAlign_stitchPieces.o"
