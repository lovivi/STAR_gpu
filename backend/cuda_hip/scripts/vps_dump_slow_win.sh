#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH
cd /tmp/gpubio_run/star_gpu/source

# Start from clean orig_s6 stitchWindowAligns.cpp and dump first 3 windows with >50ms
cp stitchWindowAligns.cpp.orig_s6 stitchWindowAligns.cpp
python3 - << 'PYEOF'
from pathlib import Path
p = Path("stitchWindowAligns.cpp")
s = p.read_text()
s = s.replace('#include "stitchWindowAligns.h"', '''#include "stitchWindowAligns.h"
#include <atomic>
#include <chrono>
#include <cstdio>
namespace {
std::atomic<int> g_dumped{0};
thread_local std::chrono::steady_clock::time_point tl_t0;
thread_local uint64_t tl_rec = 0;
}''', 1)
s = s.replace('    if (iA>=nA && tR2==0) return; //no aligns in the transcript', '''    bool is_root = (iA == 0 && tR2 == 0);
    if (is_root) { tl_t0 = std::chrono::steady_clock::now(); tl_rec = 0; }
    ++tl_rec;
    if (iA>=nA && tR2==0) return; //no aligns in the transcript''', 1)
s = s.replace('    return;\n};', '''    if (is_root && tl_rec > 200000) {
        int id = g_dumped.fetch_add(1);
        if (id < 3) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl_t0).count();
            std::fprintf(stderr, "=== SLOW_WIN #%d: nA=%llu rec=%llu ms=%.2f Lread=%llu nWinTr=%llu bestSc=%lld trBestSc=%lld ===\\n",
                id, (unsigned long long)nA, (unsigned long long)tl_rec, ms, (unsigned long long)Lread,
                (unsigned long long)*nWinTr, (long long)(*nWinTr > 0 ? wTr[0]->maxScore : -1),
                (long long)(RA->trBest ? RA->trBest->maxScore : -1));
            for (uint ii = 0; ii < nA; ++ii) {
                std::fprintf(stderr, "  [%2llu] f=%llu r=%3llu..%3llu (L=%3llu) g=%10llu diag=%lld sjA=%lld nrep=%llu anc=%llu\\n",
                    (unsigned long long)ii, (unsigned long long)WA[ii][WA_iFrag],
                    (unsigned long long)WA[ii][WA_rStart], (unsigned long long)(WA[ii][WA_rStart]+WA[ii][WA_Length]-1),
                    (unsigned long long)WA[ii][WA_Length], (unsigned long long)WA[ii][WA_gStart],
                    (long long)WA[ii][WA_gStart] - (long long)WA[ii][WA_rStart],
                    (long long)WA[ii][WA_sjA], (unsigned long long)WA[ii][WA_Nrep], (unsigned long long)WA[ii][WA_Anchor]);
            }
        }
    }
    return;
};''', 1)
p.write_text(s)
PYEOF

make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/dev/null 2>&1
cp STAR /tmp/gpubio_run/STAR_cuda_dump

OUT="/tmp/gpubio_run/e2e_runs/grch38_dump"
TMP="/tmp/gpubio_run/tmp_grch38_dump"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"
env GPUBIO_CUDA_TIER=full taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_dump \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 2>&1 | head -n 160

cp stitchWindowAligns.cpp.orig_s6 stitchWindowAligns.cpp
REMOTE_EOF
