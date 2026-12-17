"""Instrument a fresh vanilla STAR copy to time stitchPieces phase split (diagnostic only)."""
from pathlib import Path
import shutil
import sys

src, dst = map(Path, sys.argv[1:])
shutil.copytree(src, dst)
f = dst / 'ReadAlign_stitchPieces.cpp'
s = f.read_text()
s = s.replace('#include <time.h>\n', '''#include <time.h>
#include <atomic>
#include <chrono>
static std::atomic<unsigned long long> g_stitch_prep_ns{0}, g_stitch_after_ns{0}, g_stitch_calls{0}, g_stitch_early{0};
struct StitchPhaseTimer {
    std::chrono::steady_clock::time_point t0, t1;
    bool marked = false;
    StitchPhaseTimer() : t0(std::chrono::steady_clock::now()) {}
    void mark() { t1 = std::chrono::steady_clock::now(); marked = true; }
    ~StitchPhaseTimer() {
        auto t2 = std::chrono::steady_clock::now();
        if (marked) {
            g_stitch_prep_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(), std::memory_order_relaxed);
            g_stitch_after_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count(), std::memory_order_relaxed);
        } else {
            g_stitch_prep_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t0).count(), std::memory_order_relaxed);
            g_stitch_early.fetch_add(1, std::memory_order_relaxed);
        }
        g_stitch_calls.fetch_add(1, std::memory_order_relaxed);
    }
};
struct StitchPhaseReport {
    ~StitchPhaseReport() {
        fprintf(stderr, "STITCH_PHASES calls=%llu early=%llu prep_ms=%.3f after_ms=%.3f\\n",
                g_stitch_calls.load(), g_stitch_early.load(),
                g_stitch_prep_ns.load() * 1e-6, g_stitch_after_ns.load() * 1e-6);
    }
};
static StitchPhaseReport g_stitch_report;
''', 1)
s = s.replace('void ReadAlign::stitchPieces(char **R, uint Lread) {\n',
              'void ReadAlign::stitchPieces(char **R, uint Lread) {\n    StitchPhaseTimer __stitch_timer;\n', 1)
s = s.replace('    //TODO remove windows that have too many alignments\n',
              '    __stitch_timer.mark();\n    //TODO remove windows that have too many alignments\n', 1)
f.write_text(s)
