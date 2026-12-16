#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH
cd /tmp/gpubio_run/star_gpu/source

# Profile Strike 6D stitchWindowAligns.cpp with thread-local counters (zero atomic contention!)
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
std::atomic<uint64_t> g_p6d_rec[6], g_p6d_win[6], g_p6d_ns[6], g_p6d_chim_ns{0}, g_p6d_nochim_ns{0}, g_p6d_leaf{0}, g_p6d_stitch_call{0};
thread_local std::chrono::steady_clock::time_point tl_p6d_t0;
thread_local uint64_t tl_p6d_rec = 0, tl_p6d_leaf = 0, tl_p6d_st = 0;
bool g_p6d_init() {
    if (!std::getenv("GPUBIO_DIAG_6D")) return false;
    std::atexit([]() {
        std::fprintf(stderr,
            "[P6D] leaf=%llu stitchCall=%llu | chim_ms=%.1f nochim_ms=%.1f\\n"
            "[P6D] by_nA(win/rec/16T_ms): <=2:%llu/%llu/%.1f  3-6:%llu/%llu/%.1f  7-12:%llu/%llu/%.1f  13-20:%llu/%llu/%.1f  21-32:%llu/%llu/%.1f  >32:%llu/%llu/%.1f\\n",
            (unsigned long long)g_p6d_leaf.load(), (unsigned long long)g_p6d_stitch_call.load(),
            g_p6d_chim_ns.load()*1e-6, g_p6d_nochim_ns.load()*1e-6,
            (unsigned long long)g_p6d_win[0].load(), (unsigned long long)g_p6d_rec[0].load(), g_p6d_ns[0].load()*1e-6,
            (unsigned long long)g_p6d_win[1].load(), (unsigned long long)g_p6d_rec[1].load(), g_p6d_ns[1].load()*1e-6,
            (unsigned long long)g_p6d_win[2].load(), (unsigned long long)g_p6d_rec[2].load(), g_p6d_ns[2].load()*1e-6,
            (unsigned long long)g_p6d_win[3].load(), (unsigned long long)g_p6d_rec[3].load(), g_p6d_ns[3].load()*1e-6,
            (unsigned long long)g_p6d_win[4].load(), (unsigned long long)g_p6d_rec[4].load(), g_p6d_ns[4].load()*1e-6,
            (unsigned long long)g_p6d_win[5].load(), (unsigned long long)g_p6d_rec[5].load(), g_p6d_ns[5].load()*1e-6);
    });
    return true;
}
}''', 1)
s = s.replace('    if (iA == 0 && tR2 == 0) {', '''    static const bool p6d = g_p6d_init();
    bool is_root = (iA == 0 && tR2 == 0);
    if (is_root && p6d) { tl_p6d_t0 = std::chrono::steady_clock::now(); tl_p6d_rec = 0; tl_p6d_leaf = 0; tl_p6d_st = 0; }
    ++tl_p6d_rec;
    if (is_root) {''', 1)
s = s.replace('    if (iA>=nA) {//no more aligns to add, finalize the transcript', '    if (iA>=nA) {//no more aligns to add, finalize the transcript\n        ++tl_p6d_leaf;', 1)
s = s.replace('dScore=stitchAlignToTranscript(', '++tl_p6d_st; dScore=stitchAlignToTranscript(', 1)
s = s.replace('    return;\n};', '''    if (is_root && p6d) {
        uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tl_p6d_t0).count();
        int b = (nA <= 2) ? 0 : (nA <= 6) ? 1 : (nA <= 12) ? 2 : (nA <= 20) ? 3 : (nA <= 32) ? 4 : 5;
        g_p6d_win[b].fetch_add(1, std::memory_order_relaxed);
        g_p6d_rec[b].fetch_add(tl_p6d_rec, std::memory_order_relaxed);
        g_p6d_ns[b].fetch_add(ns, std::memory_order_relaxed);
        g_p6d_leaf.fetch_add(tl_p6d_leaf, std::memory_order_relaxed);
        g_p6d_stitch_call.fetch_add(tl_p6d_st, std::memory_order_relaxed);
        if (tl_sw_min_score > -900000000) g_p6d_nochim_ns.fetch_add(ns, std::memory_order_relaxed);
        else                              g_p6d_chim_ns.fetch_add(ns, std::memory_order_relaxed);
    }
    return;
};''', 1)
p.write_text(s)
PYEOF

make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/dev/null 2>&1
cp STAR /tmp/gpubio_run/STAR_cuda_s6d_prof

OUT="/tmp/gpubio_run/e2e_runs/grch38_s6d_prof"
TMP="/tmp/gpubio_run/tmp_grch38_s6d_prof"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 GPUBIO_DIAG_6D=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s6d_prof \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 2>&1 | grep -E "P6D" || true

# Restore clean Strike 6D
python3 /tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_stitch_opts.py /tmp/gpubio_run/star_gpu/source >/dev/null
REMOTE_EOF
