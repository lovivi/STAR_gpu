#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH
cd /tmp/gpubio_run/star_gpu/source

# Instrument Strike 6 stitchWindowAligns.cpp with fast atomic counters + max single-window ms
python3 - << 'PYEOF'
from pathlib import Path
p = Path("stitchWindowAligns.cpp")
s = p.read_text()
s = s.replace('#include <algorithm>', '''#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
namespace {
std::atomic<uint64_t> g_s6_rec{0}, g_s6_memo{0}, g_s6_bb{0}, g_s6_qr{0}, g_s6_ps{0}, g_s6_evict{0}, g_s6_slow10{0}, g_s6_slow100{0}, g_s6_max_us{0}, g_s6_max_na{0};
thread_local std::chrono::steady_clock::time_point tl_win_t0;
bool g_s6_init() {
    if (!std::getenv("GPUBIO_DIAG_S6")) return false;
    std::atexit([]() {
        std::fprintf(stderr,
            "[S6Diag] rec=%llu memo_hit=%llu evict=%llu bb_prune=%llu qreject=%llu pskip=%llu | win>10ms=%llu win>100ms=%llu max_win_ms=%.2f (nA=%llu)\\n",
            (unsigned long long)g_s6_rec.load(),
            (unsigned long long)g_s6_memo.load(),
            (unsigned long long)g_s6_evict.load(),
            (unsigned long long)g_s6_bb.load(),
            (unsigned long long)g_s6_qr.load(),
            (unsigned long long)g_s6_ps.load(),
            (unsigned long long)g_s6_slow10.load(),
            (unsigned long long)g_s6_slow100.load(),
            g_s6_max_us.load() / 1000.0,
            (unsigned long long)g_s6_max_na.load());
    });
    return true;
}
}''', 1)
s = s.replace('if (e.h1 == h1 && e.h2 == h2) return true;', 'if (e.h1 == h1 && e.h2 == h2) { g_s6_memo.fetch_add(1, std::memory_order_relaxed); return true; }', 1)
s = s.replace('SwMemoEntry& e = tl_sw_memo[idx];', 'g_s6_evict.fetch_add(1, std::memory_order_relaxed); SwMemoEntry& e = tl_sw_memo[idx];', 1)
s = s.replace('if (iA == 0 && tR2 == 0) {', 'static const bool s6d = g_s6_init(); g_s6_rec.fetch_add(1, std::memory_order_relaxed);\n    bool is_root = (iA == 0 && tR2 == 0);\n    if (is_root) { if (s6d) tl_win_t0 = std::chrono::steady_clock::now();', 1)
s = s.replace('if (maxPossible < tl_sw_min_score) return;', 'if (maxPossible < tl_sw_min_score) { g_s6_bb.fetch_add(1, std::memory_order_relaxed); return; }', 1)
s = s.replace('quickReject = true;', 'quickReject = true; g_s6_qr.fetch_add(1, std::memory_order_relaxed);')
s = s.replace('pruneSkip = true;', 'pruneSkip = true; g_s6_ps.fetch_add(1, std::memory_order_relaxed);', 1)
s = s.replace('    return;\n};', '''    if (is_root && s6d) {
        uint64_t us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - tl_win_t0).count();
        if (us > 10000) g_s6_slow10.fetch_add(1, std::memory_order_relaxed);
        if (us > 100000) g_s6_slow100.fetch_add(1, std::memory_order_relaxed);
        uint64_t cur = g_s6_max_us.load(std::memory_order_relaxed);
        while (us > cur && !g_s6_max_us.compare_exchange_weak(cur, us, std::memory_order_relaxed)) {}
        if (us >= cur) g_s6_max_na.store(nA, std::memory_order_relaxed);
    }
    return;
};''', 1)
p.write_text(s)
PYEOF

make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/dev/null 2>&1
cp STAR /tmp/gpubio_run/STAR_cuda_s6_diag

OUT="/tmp/gpubio_run/e2e_runs/grch38_s6_diag500k"
TMP="/tmp/gpubio_run/tmp_grch38_s6_diag500k"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"
env GPUBIO_CUDA_TIER=full GPUBIO_DIAG_S6=1 GPUBIO_DIAG_STITCH=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s6_diag \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 2>&1 | grep -E "S6Diag|StitchDiag|PhaseTimer|MetalTimer" || true
grep -E "PhaseTimer|MetalTimer" "${OUT}/Log.out" || true

# Restore clean s6 stitchWindowAligns.cpp
python3 /tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_stitch_opts.py /tmp/gpubio_run/star_gpu/source >/dev/null
REMOTE_EOF
