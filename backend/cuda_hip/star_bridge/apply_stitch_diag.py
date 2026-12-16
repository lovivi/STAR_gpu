#!/usr/bin/env python3
"""
Diagnostic-only patcher for remote stitchWindowAligns.cpp to profile nWA histogram,
recursive call counts, and per-window time on GRCh38.
"""
import sys
from pathlib import Path

def main():
    src_dir = Path(sys.argv[1])
    sw_p = src_dir / "stitchWindowAligns.cpp"

    orig = sw_p.with_suffix(".cpp.orig_s6")
    if not orig.exists():
        orig.write_text(sw_p.read_text())

    sw = orig.read_text()

    # Report what opts exist in remote stitchWindowAligns.cpp
    print(f"[INFO] has copyCoreFrom: {'copyCoreFrom' in sw}, has pruneSkip: {'pruneSkip' in sw}")
    sp_txt = (src_dir / "ReadAlign_stitchPieces.cpp").read_text()
    print(f"[INFO] stitchPieces has useTwoPassPE: {'useTwoPassPE' in sp_txt}, has nWA[iW] == 1: {'nWA[iW] == 1' in sp_txt}")

    sw_hdr = '''#include "stitchWindowAligns.h"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
namespace {
std::atomic<uint64_t> g_sw_calls{0};
std::atomic<uint64_t> g_sw_leaf{0};
std::atomic<uint64_t> g_sw_rec_by_nwa[6]; // 0:nA<=2, 1:3..6, 2:7..12, 3:13..20, 4:21..32, 5:>32
std::atomic<uint64_t> g_sw_win_by_nwa[6];
std::atomic<uint64_t> g_sw_dscore_fail{0};
std::atomic<uint64_t> g_sw_prune_skip{0};
bool g_sw_init() {
    if (!std::getenv("GPUBIO_DIAG_STITCH")) return false;
    std::atexit([]() {
        std::fprintf(stderr,
            "[SwDeep] rec_calls=%llu leaf=%llu dscore_fail=%llu prune_skip=%llu\\n"
            "[SwDeep] by_nWA(win/rec): <=2:%llu/%llu  3-6:%llu/%llu  7-12:%llu/%llu  13-20:%llu/%llu  21-32:%llu/%llu  >32:%llu/%llu\\n",
            (unsigned long long)g_sw_calls.load(),
            (unsigned long long)g_sw_leaf.load(),
            (unsigned long long)g_sw_dscore_fail.load(),
            (unsigned long long)g_sw_prune_skip.load(),
            (unsigned long long)g_sw_win_by_nwa[0].load(), (unsigned long long)g_sw_rec_by_nwa[0].load(),
            (unsigned long long)g_sw_win_by_nwa[1].load(), (unsigned long long)g_sw_rec_by_nwa[1].load(),
            (unsigned long long)g_sw_win_by_nwa[2].load(), (unsigned long long)g_sw_rec_by_nwa[2].load(),
            (unsigned long long)g_sw_win_by_nwa[3].load(), (unsigned long long)g_sw_rec_by_nwa[3].load(),
            (unsigned long long)g_sw_win_by_nwa[4].load(), (unsigned long long)g_sw_rec_by_nwa[4].load(),
            (unsigned long long)g_sw_win_by_nwa[5].load(), (unsigned long long)g_sw_rec_by_nwa[5].load());
    });
    return true;
}
}
'''
    sw = sw.replace('#include "stitchWindowAligns.h"', sw_hdr, 1)

    entry_anchor = "    if (iA>=nA && tR2==0) return; //no aligns in the transcript"
    entry_code = '''    static const bool sw_diag = g_sw_init();
    if (sw_diag) {
        int b = (nA <= 2) ? 0 : (nA <= 6) ? 1 : (nA <= 12) ? 2 : (nA <= 20) ? 3 : (nA <= 32) ? 4 : 5;
        g_sw_calls.fetch_add(1, std::memory_order_relaxed);
        g_sw_rec_by_nwa[b].fetch_add(1, std::memory_order_relaxed);
        if (iA == 0 && tR2 == 0) g_sw_win_by_nwa[b].fetch_add(1, std::memory_order_relaxed);
    }
    if (iA>=nA && tR2==0) return; //no aligns in the transcript'''
    assert entry_anchor in sw
    sw = sw.replace(entry_anchor, entry_code, 1)

    leaf_anchor = "    if (iA>=nA) {//no more aligns to add, finalize the transcript"
    leaf_code = leaf_anchor + "\n        if (sw_diag) g_sw_leaf.fetch_add(1, std::memory_order_relaxed);"
    assert leaf_anchor in sw
    sw = sw.replace(leaf_anchor, leaf_code, 1)

    prune_anchor = "pruneSkip = true;"
    if prune_anchor in sw:
        sw = sw.replace(prune_anchor, "pruneSkip = true; if (sw_diag) g_sw_prune_skip.fetch_add(1, std::memory_order_relaxed);", 1)

    fail_anchor = "    } else {\n\n    };"
    if fail_anchor in sw:
        sw = sw.replace(fail_anchor, "    } else {\n        if (sw_diag) g_sw_dscore_fail.fetch_add(1, std::memory_order_relaxed);\n    };", 1)

    sw_p.write_text(sw)
    print(f"[OK] Patched {sw_p} with SwDeep diagnostics")

if __name__ == "__main__":
    main()
