#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH
cd /tmp/gpubio_run/star_gpu/source

python3 - << 'PYEOF'
from pathlib import Path
sw_p = Path("stitchWindowAligns.cpp")
sw = sw_p.read_text()

prof_hdr = r'''#include <atomic>
#include <chrono>
#include <cstdio>
namespace {
struct SwProf {
    std::atomic<uint64_t> rec_calls{0}, bb_pruned{0}, memo_pruned{0}, dscore_fail{0}, leaf_evals{0};
    std::atomic<uint64_t> win_cnt_pe[5]{}, win_ns_pe[5]{};
    std::atomic<uint64_t> win_cnt_se[5]{}, win_ns_se[5]{};
    ~SwProf() {
        auto ms = [](uint64_t ns){ return ns * 1e-6; };
        std::fprintf(stderr, "[SwProf] rec=%llu bb=%llu memo=%llu dscore_fail=%llu leaf=%llu\n",
            (unsigned long long)rec_calls.load(), (unsigned long long)bb_pruned.load(),
            (unsigned long long)memo_pruned.load(), (unsigned long long)dscore_fail.load(),
            (unsigned long long)leaf_evals.load());
        const char* bnames[5] = {"nA=1","2..4","5..12","13..32","33+"};
        for (int b=0; b<5; ++b) {
            std::fprintf(stderr, "[SwProf] PE %-6s cnt=%9llu ms=%8.1f | SE %-6s cnt=%9llu ms=%8.1f\n",
                bnames[b], (unsigned long long)win_cnt_pe[b].load(), ms(win_ns_pe[b].load()),
                bnames[b], (unsigned long long)win_cnt_se[b].load(), ms(win_ns_se[b].load()));
        }
    }
};
static SwProf g_sw_prof;
static inline int sw_bkt(uint nA) { return nA<=1?0:(nA<=4?1:(nA<=12?2:(nA<=32?3:4))); }
}
'''
sw = sw.replace('#include "stitchWindowAligns.h"', '#include "stitchWindowAligns.h"\n' + prof_hdr, 1)
sw = sw.replace('if (iA == 0 && tR2 == 0) {',
                'g_sw_prof.rec_calls.fetch_add(1, std::memory_order_relaxed);\n'
                '    const bool prof_root = (iA == 0 && tR2 == 0);\n'
                '    auto prof_t0 = prof_root ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};\n'
                '    struct ProfGuard { bool on; bool pe; int b; std::chrono::steady_clock::time_point t0;\n'
                '      ~ProfGuard() { if (on) { uint64_t dt = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t0).count();\n'
                '        if (pe) { g_sw_prof.win_cnt_pe[b].fetch_add(1, std::memory_order_relaxed); g_sw_prof.win_ns_pe[b].fetch_add(dt, std::memory_order_relaxed); }\n'
                '        else    { g_sw_prof.win_cnt_se[b].fetch_add(1, std::memory_order_relaxed); g_sw_prof.win_ns_se[b].fetch_add(dt, std::memory_order_relaxed); }\n'
                '      } } } prof_g{prof_root, (P.readNmates == 2 && Lread > RA->readLength[0]), sw_bkt(nA), prof_t0};\n'
                '    if (iA == 0 && tR2 == 0) {', 1)
sw = sw.replace('if (maxPossible < tl_sw_min_score) return;',
                'if (maxPossible < tl_sw_min_score) { g_sw_prof.bb_pruned.fetch_add(1, std::memory_order_relaxed); return; }', 1)
sw = sw.replace('if (sw_memo_seen(iA, Score, tR2, tG2, trAIn)) return;',
                'if (sw_memo_seen(iA, Score, tR2, tG2, trAIn)) { g_sw_prof.memo_pruned.fetch_add(1, std::memory_order_relaxed); return; }', 1)
sw = sw.replace('if (iA>=nA) {//reached the end of aligns',
                'if (iA>=nA) { g_sw_prof.leaf_evals.fetch_add(1, std::memory_order_relaxed);', 1)
sw = sw.replace('    } else {\n\n    };',
                '    } else { g_sw_prof.dscore_fail.fetch_add(1, std::memory_order_relaxed); };', 1)
sw_p.write_text(sw)
PYEOF

make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/dev/null
cp STAR /tmp/gpubio_run/STAR_cuda_prof8
python3 /tmp/gpubio_run/backend/cuda_hip/star_bridge/apply_stitch_opts.py /tmp/gpubio_run/star_gpu/source >/dev/null

OUT="/tmp/gpubio_run/e2e_runs/grch38_prof8_500k"
TMP="/tmp/gpubio_run/tmp_grch38_prof8_500k"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_prof8 \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 2>&1 | grep -E "SwProf|PhaseTimer|MetalTimer" || true
REMOTE_EOF
