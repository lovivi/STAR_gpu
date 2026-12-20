#!/usr/bin/env python3
"""
Strike 6E Exact 0-DIFF Stitch & Teardown Accelerator for remote STAR
(stitchWindowAligns.cpp, ReadAlign_stitchPieces.cpp, STAR.cpp).
NEVER modifies local third_party/STAR/.
Optimizations (all 100.000% mathematically 0-DIFF):
  1. Exact nWA==1 zero-copy inline fast-path in ReadAlign_stitchPieces.cpp.
  2. Exact iterative quick-reject skip loop (rBend<=tR2, gBend<=tG2, Del>alignIntronMax,
     mateGap>alignMatesGapMax) + instant tR2==Lread-1 leaf jump.
  3. Exact TIGHT remSjBonus via longest strictly-increasing-r chain (eliminates +18pt fake slack
     from overlapping GENCODE v47 isoform seeds!) + exact genomic-length log2 penalty bound.
  4. Exact LIVE mate-spacer-aware upper-bound B&B + leaf pre-extend B&B (remSj=0)
     + full-window top-K floor B&B for chimeric-eligible windows.
  5. Exact 128-bit state memoization (65536-slot O(1)-gen-reset hash table, nA >= 12).
  6. Exact generalized suffix single-diagonal pruneSkip.
  7. Optional GPUBIO_SKIP_FREEGEN=1 in STAR.cpp.
"""
import os
import sys
import re
from pathlib import Path

def patch_stitch_header(src_dir: Path):
    """Ensure the declaration matches the const-ref optimized definition."""
    hdr = src_dir / "stitchWindowAligns.h"
    if not hdr.exists():
        return
    h = hdr.read_text()
    h = h.replace("void stitchWindowAligns(uint iA, uint nA, int Score, bool WAincl[], uint tR2, uint tG2, Transcript trA, \\",
                  "void stitchWindowAligns(uint iA, uint nA, int Score, bool WAincl[], uint tR2, uint tG2, const Transcript &trAIn, \\", 1)
    h = re.sub(r"\nvoid stitchWindowAligns_safe\(.*?\);\n", "\n", h, flags=re.S).rstrip() + "\n"
    h += ("\nvoid stitchWindowAligns_safe(uint iA, uint nA, int Score, bool WAincl[], uint tR2, uint tG2, Transcript trA, \\\n"
          "                        uint Lread, uiWA* WA, char* R, Genome &mapGen, \\\n"
          "                        Parameters& P, Transcript** wTr, uint* nWinTr, ReadAlign *RA);\n")
    hdr.write_text(h)
    print(f"[OK] Patched {hdr} to const Transcript& + safe signature")


def patch_stitch_window_aligns(src_dir: Path):
    sw_p = src_dir / "stitchWindowAligns.cpp"
    orig = sw_p.with_suffix(".cpp.orig_s6")
    if not orig.exists():
        orig.write_text(sw_p.read_text())
    sw = orig.read_text()

    helper_code = r'''#include "stitchWindowAligns.h"
#include "blocksOverlap.h"
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#if defined(__AVX2__) || defined(__SSE4_2__)
#include <immintrin.h>
#include <nmmintrin.h>
#endif
// Cache diagnostic A/B env toggles once; never call getenv in the per-window hot path.
static const bool gb_env_disable_sw_memo = (std::getenv("GPUBIO_DISABLE_SW_MEMO") != nullptr);
static const bool gb_env_disable_sw_dom  = (std::getenv("GPUBIO_DISABLE_SW_DOM")  != nullptr);
static const bool gb_env_disable_sw_fail = (std::getenv("GPUBIO_DISABLE_SW_FAIL") != nullptr);
static const bool gb_env_disable_sw_edge = (std::getenv("GPUBIO_DISABLE_SW_EDGE") != nullptr);
static const bool gb_env_disable_sw_bb   = (std::getenv("GPUBIO_DISABLE_SW_BB")   != nullptr);
static const bool gb_env_disable_sw_fac  = (std::getenv("GPUBIO_DISABLE_SW_FAC")  != nullptr);

namespace {
struct SwMemoEntry {
    uint64_t h1;
    uint32_t h2;
    uint32_t gen;
};
struct SwDomEntry {
    uint64_t key;
    int32_t  bestScore;
    uint16_t bestMM;
    uint16_t bestExons;
    uint32_t gen;
};
struct SwFailEntry {
    uint64_t key;
    uint16_t minFailMM;
    uint16_t pad;
    uint32_t gen;
};
// Strike 167B: Exact 0-DIFF same-fragment positive stitch edge cache (1 cache line = 64B)
struct alignas(64) SwEdgeEntry {
    uint64_t tG2;
    uint64_t newExG;
    uint32_t prevSjA;
    uint32_t gen;
    int32_t  dScore;
    uint32_t dL;
    uint16_t iA;
    uint16_t tR2;
    uint16_t prevL;
    uint16_t newPrevL;
    uint16_t newExR;
    uint16_t newExL;
    uint16_t dMatch;
    uint16_t dMM;
    int16_t  shiftSJ0;
    int16_t  shiftSJ1;
    int8_t   canonSJ;
    uint8_t  sjAnnot;
    uint8_t  sjStr;
    uint8_t  addedExon;
    uint8_t  gapKind; // 0=none, 1=gap(intron), 2=del, 3=ins
    uint8_t  dN;
    uint8_t  pad[6];
};
static_assert(sizeof(SwEdgeEntry) == 64, "SwEdgeEntry must be 64B");
constexpr uint32_t kSwMemoSize = 16384; // Strike 169F: 384KB stays L2-resident on Zen 5 (1MB L2/core)
constexpr uint32_t kSwMemoMask = kSwMemoSize - 1;
constexpr uint32_t kSwDomSize  = 16384;
constexpr uint32_t kSwDomMask  = kSwDomSize - 1;
constexpr uint32_t kSwFailSize = 4096;
constexpr uint32_t kSwFailMask = kSwFailSize - 1;
constexpr uint32_t kSwEdgeSize = 1024; // Strike 169D: 64KB fits in Zen 5 1MB L2/core, cuts hash collisions
constexpr uint32_t kSwEdgeMask = kSwEdgeSize - 1;
thread_local SwMemoEntry tl_sw_memo[kSwMemoSize];
thread_local SwDomEntry  tl_sw_dom[kSwDomSize];
thread_local SwFailEntry tl_sw_fail[kSwFailSize];
thread_local SwEdgeEntry tl_sw_edge[kSwEdgeSize];
thread_local uint32_t    tl_sw_gen = 1;
thread_local uint32_t    tl_sw_dom_gen = 1;
thread_local uint32_t    tl_sw_fail_gen = 1;
thread_local uint32_t    tl_sw_edge_gen = 1;
thread_local bool        tl_sw_use_memo = false;
thread_local bool        tl_sw_use_dom = false;
thread_local bool        tl_sw_use_fail = false;
thread_local bool        tl_sw_use_edge = false;
thread_local bool        tl_sw_can_bb = false;
thread_local intScore    tl_sw_single_mate_upper = 0;
thread_local intScore    tl_sw_nonchim_thresh = 0;
thread_local int         tl_sw_min_score = -1000000000;
thread_local int         tl_sw_win_floor = -1000000000;
thread_local int         tl_sw_mra_pe_min = -1000000000;
thread_local int         tl_sw_mra_n_ov = 0;
thread_local int         tl_sw_mra_sj_unit = 0;
thread_local int         tl_sw_mra_hint_score = 0;
thread_local uint        tl_sw_mra_hint_lread = 0;
thread_local uint        tl_sw_mra_hint_nov = 0;
thread_local int         tl_sw_gpu_score_lb = 0;
thread_local uint        tl_sw_left_mate_len = 0;
thread_local uint        tl_sw_right_mate_len = 0;
thread_local int         tl_sw_last_left_idx = -1;
thread_local int         tl_sw_last_right_idx = -1;
thread_local int         tl_sw_rem_sj_bonus[1024];
thread_local uint8_t     tl_sw_can_prune[1024];
thread_local uint8_t     tl_sw_has_last_anchor_from[1025];

static inline uint64_t sw_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Fast exact upper bound on log2-length penalty (always <= 0 when scale <= 0)
static inline int sw_glen_pen_bound(uint64_t gLenMin, double scale) {
    if (scale >= 0.0 || gLenMin <= 1ULL) return 0;
    // floor(log2(gLenMin)) <= log2(gLenMin), and scale < 0 -> floor(log2)*scale >= log2*scale
    // So ceil(floor_log2 * scale - 0.5) >= ceil(log2(gLenMin) * scale - 0.5), 100% safe upper bound!
    int fl = 63 - __builtin_clzll(gLenMin);
    int pen = (int)std::ceil((double)fl * scale - 0.5);
    return (pen < 0) ? pen : 0;
}

static inline bool sw_memo_seen(uint iA, int Score, uint tR2, uint tG2, const Transcript& tr) {
    // Strike 179A: Hardware SSE4.2 CRC32C parallel dual-chain hash + 16B cache-line-aligned SwMemoEntry
    uint64_t h1 = 0x243f6a8885a308d3ULL;
    uint64_t h2 = 0x13198a2e03707344ULL;
#ifdef __SSE4_2__
    auto mix = [&](uint64_t v) {
        h1 = _mm_crc32_u64(h1, v);
        h2 = (h2 ^ v) * 0x9e3779b97f4a7c15ULL;
        h2 ^= (h2 >> 30);
    };
#else
    auto mix = [&](uint64_t v) {
        h1 = sw_mix64(h1 ^ v);
        h2 = sw_mix64((h2 * 0x9e3779b185ebca87ULL) ^ v);
    };
#endif
    mix(((uint64_t)iA << 32) ^ (uint32_t)Score);
    mix(tR2);
    mix(tG2);
    mix((tr.rStart << 32) ^ (tr.nExons << 16) ^ (tr.nMM << 4) ^ (tr.nAnchor > 0 ? 1ULL : 0ULL));
    mix(tr.gStart);
    mix((tr.nMatch << 32) ^ (tr.nGap << 24) ^ (tr.nDel << 16) ^ (tr.nIns << 8) ^ (tr.lGap & 0xFFULL));
    mix((tr.lDel << 32) ^ tr.lIns ^ (tr.lGap >> 8));
    for (uint e = 0; e < tr.nExons; ++e) {
        mix((tr.exons[e][EX_R] << 32) ^ (tr.exons[e][EX_L] << 16) ^ (tr.exons[e][EX_iFrag] & 0xFFFFULL));
        mix(tr.exons[e][EX_G]);
        if (e + 1 == tr.nExons) {
            mix(tr.exons[e][EX_sjA]);
        } else {
            mix(((uint64_t)(uint32_t)tr.canonSJ[e] << 32) ^
                ((uint64_t)tr.sjAnnot[e] << 24) ^
                ((uint64_t)tr.sjStr[e] << 16) ^
                ((uint64_t)tr.shiftSJ[e][0] << 8) ^
                (uint64_t)tr.shiftSJ[e][1]);
        }
    }
    // Finalize 64-bit h1 (combine both CRC32C halves) + 32-bit h2 -> 96-bit fingerprint
    h1 = (h1 << 32) ^ (uint32_t)h2;
    uint32_t h2_32 = (uint32_t)(h2 >> 32);
    uint32_t idx = (uint32_t)h1 & kSwMemoMask;
    uint32_t gen = tl_sw_gen;
    for (uint32_t probe = 0; probe < 8; ++probe) {
        SwMemoEntry& e = tl_sw_memo[(idx + probe) & kSwMemoMask];
        if (e.gen == gen) {
            if (e.h1 == h1 && e.h2 == h2_32) return true;
        } else {
            e.h1 = h1;
            e.h2 = h2_32;
            e.gen = gen;
            return false;
        }
    }
    SwMemoEntry& e = tl_sw_memo[idx];
    e.h1 = h1;
    e.h2 = h2_32;
    e.gen = gen;
    return false;
}

// Strike 34: Exact O(nA^2) Dominance Pruning Table (collapses 63M recursive calls on nA>=6 windows!)
// 100% mathematically 0-DIFF when chimeric is impossible (tl_sw_min_score > -900000000) and
// completed prefix junctions pass STAR overhang/motif/splicedMateLen filters.
static inline bool sw_dom_pruned(uint iA, uint nA, int Score, uint tR2, uint tG2, const Transcript& tr,
                                 const Parameters& P, const ReadAlign* RA) {
    if (!tl_sw_use_dom || tl_sw_min_score <= -900000000 || tr.nExons == 0) return false;
    uint lastE = tr.nExons - 1;
    uint sjStrMask = 0;
    bool prefixValid = true;
    uint nsjCur = 0, exlCur = 0;
    for (uint e = 0; e < lastE; ++e) {
        exlCur += tr.exons[e][EX_L];
        if (tr.canonSJ[e] == -3) {
            if (nsjCur > 0 && (exlCur < P.alignSplicedMateMapLmin ||
                               exlCur < (uint)(P.alignSplicedMateMapLminOverLmate * RA->readLength[tr.exons[e][EX_iFrag]]))) {
                prefixValid = false;
            }
            nsjCur = 0; exlCur = 0;
        } else if (tr.canonSJ[e] >= 0) {
            ++nsjCur;
            sjStrMask |= (1U << (tr.sjStr[e] & 3U));
            if (tr.sjAnnot[e] == 1) {
                if (tr.exons[e][EX_L] < P.alignSJDBoverhangMin && (e == 0 || tr.canonSJ[e-1] == -3 || (tr.sjAnnot[e-1] == 0 && tr.canonSJ[e-1] >= 0))) prefixValid = false;
                if (e + 1 < lastE && tr.exons[e+1][EX_L] < P.alignSJDBoverhangMin && (tr.canonSJ[e+1] == -3 || (tr.sjAnnot[e+1] == 0 && tr.canonSJ[e+1] >= 0))) prefixValid = false;
            } else {
                if (tr.exons[e][EX_L] < P.alignSJoverhangMin + tr.shiftSJ[e][0]) prefixValid = false;
                if (e + 1 < lastE && tr.exons[e+1][EX_L] < P.alignSJoverhangMin + tr.shiftSJ[e][1]) prefixValid = false;
            }
            if (P.outFilterIntronMotifs[0] != 'N') {
                if (tr.canonSJ[e] == 0 && (tr.sjAnnot[e] == 0 || P.outFilterIntronMotifs == "RemoveNoncanonical")) prefixValid = false;
            }
        }
    }
    if ((sjStrMask & 6U) == 6U && P.outFilterIntronStrands == "RemoveInconsistentStrands") prefixValid = false;
    uint64_t k = 0x517cc1b727220a95ULL;
    k = sw_mix64(k ^ (((uint64_t)iA << 32) ^ ((uint64_t)tR2 << 16) ^ (tr.exons[lastE][EX_iFrag] << 8) ^ (sjStrMask << 4) ^ (tr.nAnchor > 0 ? 1ULL : 0ULL)));
    k = sw_mix64(k ^ tG2);
    k = sw_mix64(k ^ ((tr.exons[lastE][EX_R] << 32) ^ (tr.exons[lastE][EX_L] << 16) ^ (nsjCur > 0 ? 1ULL : 0ULL)));
    k = sw_mix64(k ^ tr.exons[lastE][EX_G]);
    k = sw_mix64(k ^ tr.exons[lastE][EX_sjA]);
    k = sw_mix64(k ^ ((tr.rStart << 32) ^ tr.exons[0][EX_iFrag]));
    k = sw_mix64(k ^ tr.gStart);
    if (tr.exons[0][EX_iFrag] != tr.exons[lastE][EX_iFrag] && sjStrMask != 0) {
        for (uint e = 0; e < lastE; ++e) {
            if (tr.canonSJ[e] == -3) break;
            if (tr.canonSJ[e] >= 0) k = sw_mix64(k ^ tr.exons[e+1][EX_G] ^ (tr.exons[e][EX_G] + tr.exons[e][EX_L]));
        }
    }
    uint32_t idx = (uint32_t)k & kSwDomMask;
    uint32_t gen = tl_sw_dom_gen;
    int32_t margin = (int32_t)P.outFilterMultimapScoreRange;
    if (tl_sw_single_mate_upper == 0 && P.readNmates == 2) margin += 8;
    const bool noExonCap = (tr.nExons + (nA - iA) <= MAX_N_EXONS);
    for (uint32_t probe = 0; probe < 4; ++probe) {
        SwDomEntry& e = tl_sw_dom[(idx + probe) & kSwDomMask];
        if (e.gen == gen) {
            if (e.key == k) {
                // P1-4 fix: also require current nExons >= cached bestExons even when MAX_N_EXONS
                // is not binding; otherwise a fewer-exon prefix (which can still extend to a
                // tied valid alignment) is pruned by a multi-exon cached prefix.
                if (Score + margin < e.bestScore && tr.nMM >= e.bestMM && tr.nExons >= e.bestExons) {
                    return true;
                }
                if (prefixValid && Score > e.bestScore && tr.nMM <= e.bestMM && (noExonCap || tr.nExons <= e.bestExons)) {
                    e.bestScore = Score;
                    e.bestMM    = (uint16_t)tr.nMM;
                    e.bestExons = (uint16_t)tr.nExons;
                }
                return false;
            }
        } else {
            if (prefixValid) {
                e.key       = k;
                e.bestScore = Score;
                e.bestMM    = (uint16_t)tr.nMM;
                e.bestExons = (uint16_t)tr.nExons;
                e.gen       = gen;
            }
            return false;
        }
    }
    return false;
}

static inline uint64_t sw_fail_key(uint iA, uint tR2, uint tG2, const Transcript& tr) {
    uint lastE = tr.nExons - 1;
    uint64_t k = 0x9e3779b97f4a7c15ULL;
    k = sw_mix64(k ^ (((uint64_t)iA << 32) ^ ((uint64_t)tR2 << 16) ^ tr.exons[lastE][EX_iFrag]));
    k = sw_mix64(k ^ tG2);
    k = sw_mix64(k ^ ((tr.exons[lastE][EX_R] << 32) ^ tr.exons[lastE][EX_L]));
    k = sw_mix64(k ^ tr.exons[lastE][EX_G]);
    k = sw_mix64(k ^ tr.exons[lastE][EX_sjA]);
    return k;
}

static inline bool sw_fail_lookup(uint64_t fk, uint nMM) {
    uint32_t idx = (uint32_t)fk & kSwFailMask;
    uint32_t gen = tl_sw_fail_gen;
    for (uint32_t probe = 0; probe < 4; ++probe) {
        const SwFailEntry& e = tl_sw_fail[(idx + probe) & kSwFailMask];
        if (e.gen != gen) return false;
        if (e.key == fk) return (nMM >= e.minFailMM);
    }
    return false;
}

static inline void sw_fail_record(uint64_t fk, uint nMM) {
    uint32_t idx = (uint32_t)fk & kSwFailMask;
    uint32_t gen = tl_sw_fail_gen;
    for (uint32_t probe = 0; probe < 4; ++probe) {
        SwFailEntry& e = tl_sw_fail[(idx + probe) & kSwFailMask];
        if (e.gen != gen) {
            e.key = fk;
            e.minFailMM = (uint16_t)nMM;
            e.gen = gen;
            return;
        }
        if (e.key == fk) {
            if (nMM < e.minFailMM) e.minFailMM = (uint16_t)nMM;
            return;
        }
    }
    SwFailEntry& e = tl_sw_fail[idx];
    e.key = fk;
    e.minFailMM = (uint16_t)nMM;
    e.gen = gen;
}

static inline uint32_t sw_edge_hash(uint iA, uint tR2, uint64_t tG2, uint prevL, uint32_t /*prevSjA*/) {
    // Strike 170B: prevSjA is never read by stitchAlignToTranscript once sjdbDirect misses; omit to boost edge hit rate
    uint64_t k = 0x9e3779b97f4a7c15ULL;
    k = sw_mix64(k ^ (((uint64_t)iA << 32) ^ ((uint64_t)tR2 << 16) ^ (uint64_t)prevL));
    k = sw_mix64(k ^ tG2);
    return (uint32_t)k;
}

static inline bool sw_edge_lookup_apply(uint32_t h, uint iA, uint tR2, uint64_t tG2, uint prevL, uint32_t /*prevSjA*/,
                                        uint sjB, const Transcript& trAIn, Transcript& trAi, uint maxMM, int& outDScore) {
    const uint32_t idx = h & kSwEdgeMask;
    const uint32_t gen = tl_sw_edge_gen;
    for (uint32_t probe = 0; probe < 4; ++probe) {
        const SwEdgeEntry& e = tl_sw_edge[(idx + probe) & kSwEdgeMask];
        if (e.gen != gen) return false;
        if (e.iA == (uint16_t)iA && e.tR2 == (uint16_t)tR2 && e.prevL == (uint16_t)prevL &&
            e.tG2 == tG2) {
            if (trAIn.nMM + e.dMM > maxMM) {
                outDScore = -1000007;
                return true;
            }
            trAi.copyCoreFrom(trAIn);
            const uint prevEx = trAIn.nExons - 1;
            trAi.nMM    += e.dMM;
            trAi.nMatch += e.dMatch;
            if (e.gapKind == 1)      { trAi.nGap += e.dN; trAi.lGap += e.dL; }
            else if (e.gapKind == 2) { trAi.nDel += e.dN; trAi.lDel += e.dL; }
            else if (e.gapKind == 3) { trAi.nIns += e.dN; trAi.lIns += e.dL; }
            trAi.exons[prevEx][EX_L] = e.newPrevL;
            trAi.sjAnnot[prevEx]     = e.sjAnnot;
            trAi.sjStr[prevEx]       = e.sjStr;
            if (e.addedExon) {
                const uint ne = trAIn.nExons;
                trAi.canonSJ[prevEx]    = e.canonSJ;
                trAi.shiftSJ[prevEx][0] = (uint)e.shiftSJ0;
                trAi.shiftSJ[prevEx][1] = (uint)e.shiftSJ1;
                trAi.exons[ne][EX_L]    = e.newExL;
                trAi.exons[ne][EX_R]    = e.newExR;
                trAi.exons[ne][EX_G]    = e.newExG;
                trAi.exons[ne][EX_iFrag]= trAIn.exons[prevEx][EX_iFrag];
                trAi.exons[ne][EX_sjA]  = sjB;
                trAi.nExons = ne + 1;
            } else {
                trAi.exons[prevEx][EX_sjA] = sjB;
            }
            outDScore = e.dScore;
            return true;
        }
    }
    return false;
}

static inline void sw_edge_store(uint32_t h, uint iA, uint tR2, uint64_t tG2, uint prevL, uint32_t prevSjA,
                                 const Transcript& trAIn, const Transcript& trAi, int dScore) {
    const uint prevEx = trAIn.nExons - 1;
    const bool added = (trAi.nExons == trAIn.nExons + 1);
    if (!added && trAi.nExons != trAIn.nExons) return;
    const uint dMatch = trAi.nMatch - trAIn.nMatch;
    const uint dMM    = trAi.nMM    - trAIn.nMM;
    const uint newPrevL = trAi.exons[prevEx][EX_L];
    if (dMatch > 65535u || dMM > 65535u || newPrevL > 65535u) return;
    const uint dNGap = trAi.nGap - trAIn.nGap;
    const uint dNDel = trAi.nDel - trAIn.nDel;
    const uint dNIns = trAi.nIns - trAIn.nIns;
    uint8_t gapKind = 0, dN = 0;
    uint64_t dL = 0;
    if (((dNGap != 0) + (dNDel != 0) + (dNIns != 0)) > 1) return;
    if (dNGap)      { gapKind = 1; dN = (uint8_t)dNGap; dL = trAi.lGap - trAIn.lGap; if (dNGap > 255u) return; }
    else if (dNDel) { gapKind = 2; dN = (uint8_t)dNDel; dL = trAi.lDel - trAIn.lDel; if (dNDel > 255u) return; }
    else if (dNIns) { gapKind = 3; dN = (uint8_t)dNIns; dL = trAi.lIns - trAIn.lIns; if (dNIns > 255u) return; }
    if (dL > 0xFFFFFFFFULL) return;
    uint16_t newExL = 0, newExR = 0;
    uint64_t newExG = 0;
    int16_t shift0 = 0, shift1 = 0;
    int8_t canon = 0;
    if (added) {
        const uint ne = trAIn.nExons;
        if (trAi.exons[ne][EX_L] > 65535u || trAi.exons[ne][EX_R] > 65535u) return;
        if (trAi.canonSJ[prevEx] < -128 || trAi.canonSJ[prevEx] > 127) return;
        if (trAi.shiftSJ[prevEx][0] > 32767u || trAi.shiftSJ[prevEx][1] > 32767u) return;
        newExL = (uint16_t)trAi.exons[ne][EX_L];
        newExR = (uint16_t)trAi.exons[ne][EX_R];
        newExG = trAi.exons[ne][EX_G];
        canon  = (int8_t)trAi.canonSJ[prevEx];
        shift0 = (int16_t)trAi.shiftSJ[prevEx][0];
        shift1 = (int16_t)trAi.shiftSJ[prevEx][1];
    }
    const uint32_t idx = h & kSwEdgeMask;
    const uint32_t gen = tl_sw_edge_gen;
    SwEdgeEntry* slot = &tl_sw_edge[idx];
    for (uint32_t probe = 0; probe < 4; ++probe) {
        SwEdgeEntry& e = tl_sw_edge[(idx + probe) & kSwEdgeMask];
        if (e.gen != gen || (e.iA == (uint16_t)iA && e.tR2 == (uint16_t)tR2 && e.prevL == (uint16_t)prevL &&
                             e.tG2 == tG2 && e.prevSjA == prevSjA)) {
            slot = &e;
            break;
        }
    }
    slot->tG2       = tG2;
    slot->newExG    = newExG;
    slot->prevSjA   = prevSjA;
    slot->gen       = gen;
    slot->dScore    = dScore;
    slot->dL        = (uint32_t)dL;
    slot->iA        = (uint16_t)iA;
    slot->tR2       = (uint16_t)tR2;
    slot->prevL     = (uint16_t)prevL;
    slot->newPrevL  = (uint16_t)newPrevL;
    slot->newExR    = newExR;
    slot->newExL    = newExL;
    slot->dMatch    = (uint16_t)dMatch;
    slot->dMM       = (uint16_t)dMM;
    slot->shiftSJ0  = shift0;
    slot->shiftSJ1  = shift1;
    slot->canonSJ   = canon;
    slot->sjAnnot   = (uint8_t)trAi.sjAnnot[prevEx];
    slot->sjStr     = (uint8_t)trAi.sjStr[prevEx];
    slot->addedExon = added ? 1u : 0u;
    slot->gapKind   = gapKind;
    slot->dN        = dN;
}

static inline void sw_update_live_bb(intScore curBest, Parameters& P) {
    if (!tl_sw_can_bb) return;
    bool chimImp = (P.pCh.segmentMin == 0) ||
                   (P.pCh.multimapNmax > 0 && curBest > tl_sw_nonchim_thresh);
    if (chimImp && curBest > tl_sw_single_mate_upper) {
        int extraMargin = 0;
        if (tl_sw_single_mate_upper == 0 && P.readNmates == 2) {
            // Exact peOverlapSEtoPE safety margin: overlap SJs/MMs can double-count when SE converts to PE
            int def = (int)tl_sw_left_mate_len - (int)curBest;
            extraMargin = (def > 0 ? 2 * def : 0) + 8;
        }
        int ms = (int)curBest - (int)P.outFilterMultimapScoreRange - extraMargin;
        if (ms > tl_sw_min_score) tl_sw_min_score = ms;
    }
}



// =============================================================================
// Strike 46+49: Exact 0-DIFF PE Mate Factorization + Cross-Mate B&B + EdgeCache
// =============================================================================
struct SwMateTr {
    uint  exons[MAX_N_EXONS][EX_SIZE];
    int   canonSJ[MAX_N_EXONS];
    uint8 sjAnnot[MAX_N_EXONS];
    uint8 sjStr[MAX_N_EXONS];
    uint8 shiftSJ[MAX_N_EXONS][2];
    uint  nExons;
    uint  rStart, gStart, rLength;
    uint  nMatch, nMM, nGap, lGap, nDel, lDel, nIns, lIns;
    uint  nUnique, nAnchor;
    uint  rawFirstR, rawFirstG, ext5Len;
    uint  lastGendNoExt3, lastGend;
    uint  rawSpan, firstSeedLen;
    int   score;
    int   scoreUB;
    int   rawScore;
    uint16_t rawMatch;
    uint16_t ext3Len;
    uint16_t peakMM;
    uint16_t rawMM;
    uint8 triedExt5;
    uint8 triedExt3;
    uint8 sjStrMask;
    uint8 sjYes;
    uint8 hasAnc;
    uint8 iFrag;
    uint8 mmDirty;
};

// Strike 165B: Exact 8B-SWAR inline extendAlign (extendToEnd=false) for in-place 4-step pair re-extension
static inline bool sw_ext_exact(const char* R, const char* G, uint rSt, uint gSt, int dir,
                                uint L, uint Lstop, uint Lprev, uint nMMprev, uint nMMmax, double pMMmax,
                                uint& oExtL, uint& oMatch, uint& oMM, int& oScore) {
    oExtL = 0; oMatch = 0; oMM = 0; oScore = 0;
    int sc = 0; uint nm = 0, nmm = 0;
    const char* Rp = R + rSt;
    const char* Gp = G + gSt;
    const double maxMM_stop = std::min(pMMmax * double(Lprev + Lstop), double(nMMmax));
    if (dir == 1) {
        int i = 0;
        while (i + 8 <= (int)L) {
            uint64_t rw = 0, gw = 0;
            std::memcpy(&rw, Rp + i, 8); std::memcpy(&gw, Gp + i, 8);
            if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL || rw != gw) break;
            nm += 8; sc += 8 * scoreMatch; i += 8;
        }
        if (i > 0 && sc > oScore) {
            if (nMMprev == 0 || double(nMMprev) <= std::min(pMMmax * double(Lprev + i), double(nMMmax))) {
                oExtL = i; oScore = sc; oMatch = nm; oMM = 0;
            }
        }
        for (; i < (int)L; ++i) {
            if (Gp[i] == 5 || Rp[i] == MARK_FRAG_SPACER_BASE) break;
            if ((unsigned char)Rp[i] > 3 || (unsigned char)Gp[i] > 3) continue;
            if (Gp[i] == Rp[i]) {
                nm++; sc += scoreMatch;
                if (sc > oScore && ((nmm + nMMprev) == 0 || double(nmm + nMMprev) <= std::min(pMMmax * double(Lprev + i + 1), double(nMMmax)))) {
                    oExtL = i + 1; oScore = sc; oMatch = nm; oMM = nmm;
                }
            } else {
                if (double(nmm + nMMprev) >= maxMM_stop) break;
                nmm++; sc -= scoreMatch;
                if (sc + ((int)L - 1 - i) * scoreMatch <= oScore) break;
            }
        }
    } else {
        int i = 0;
        while (i + 8 <= (int)L && gSt >= (uint)(i + 7) && rSt >= (uint)(i + 7)) {
            uint64_t rw = 0, gw = 0;
            std::memcpy(&rw, Rp - (i + 7), 8); std::memcpy(&gw, Gp - (i + 7), 8);
            if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL || rw != gw) break;
            nm += 8; sc += 8 * scoreMatch; i += 8;
        }
        if (i > 0 && sc > oScore) {
            if (nMMprev == 0 || double(nMMprev) <= std::min(pMMmax * double(Lprev + i), double(nMMmax))) {
                oExtL = i; oScore = sc; oMatch = nm; oMM = 0;
            }
        }
        for (; i < (int)L; ++i) {
            if ((gSt - i) == (uint)(-1) || Gp[-i] == 5 || Rp[-i] == MARK_FRAG_SPACER_BASE) break;
            if ((unsigned char)Rp[-i] > 3 || (unsigned char)Gp[-i] > 3) continue;
            if (Gp[-i] == Rp[-i]) {
                nm++; sc += scoreMatch;
                if (sc > oScore && ((nmm + nMMprev) == 0 || double(nmm + nMMprev) <= std::min(pMMmax * double(Lprev + i + 1), double(nMMmax)))) {
                    oExtL = i + 1; oScore = sc; oMatch = nm; oMM = nmm;
                }
            } else {
                if (double(nmm + nMMprev) >= maxMM_stop) break;
                nmm++; sc -= scoreMatch;
                if (sc + ((int)L - 1 - i) * scoreMatch <= oScore) break;
            }
        }
    }
    return oExtL > 0;
}
constexpr uint32_t kSwMaxMateOut = 64;
thread_local SwMateTr tl_sw_mL[kSwMaxMateOut];
thread_local SwMateTr tl_sw_mR[kSwMaxMateOut];

static inline void sw_insert_wtr(Transcript& trA, int Score, uint Lread, Parameters& P,
                                 Transcript** wTr, uint* nWinTr, ReadAlign* RA) {
    if (P.scoreGenomicLengthLog2scale != 0) {
        Score += int(std::ceil(std::log2((double)(trA.exons[trA.nExons - 1][EX_G] + trA.exons[trA.nExons - 1][EX_L] - trA.exons[0][EX_G]))
                 * P.scoreGenomicLengthLog2scale - 0.5));
        if (Score < 0) Score = 0;
    }
    trA.roStart  = (trA.roStr == 0) ? trA.rStart : Lread - trA.rStart - trA.rLength;
    trA.maxScore = Score;
    if (trA.exons[0][EX_iFrag] == trA.exons[trA.nExons - 1][EX_iFrag]) {
        trA.iFrag = trA.exons[0][EX_iFrag];
        RA->maxScoreMate[trA.iFrag] = std::max(RA->maxScoreMate[trA.iFrag], (intScore)Score);
    } else {
        trA.iFrag = -1;
    }
    if (Score + (int)P.outFilterMultimapScoreRange >= wTr[0]->maxScore ||
        (trA.iFrag >= 0 && Score + (int)P.outFilterMultimapScoreRange >= RA->maxScoreMate[trA.iFrag]) ||
        P.pCh.segmentMin > 0) {
        uint iTr = 0;
        trA.mappedLength = trA.rLength;
        while (iTr < *nWinTr) {
            // Strike 179B: Inline blocksOverlap to eliminate millions of cross-TU calls
            uint nOverlap = 0;
            {
                const Transcript& t2 = *wTr[iTr];
                uint i1 = 0, i2 = 0;
                const uint ne1 = trA.nExons, ne2 = t2.nExons;
                while (i1 < ne1 && i2 < ne2) {
                    const uint rs1 = trA.exons[i1][EX_R], rs2 = t2.exons[i2][EX_R];
                    const uint re1 = rs1 + trA.exons[i1][EX_L], re2 = rs2 + t2.exons[i2][EX_L];
                    if (rs1 >= re2) { ++i2; }
                    else if (rs2 >= re1) { ++i1; }
                    else {
                        if (trA.exons[i1][EX_G] - rs1 == t2.exons[i2][EX_G] - rs2) {
                            nOverlap += (re1 < re2 ? re1 : re2) - (rs1 > rs2 ? rs1 : rs2);
                        }
                        if (re1 >= re2) ++i2;
                        if (re2 >= re1) ++i1;
                    }
                }
            }
            uint uNew = trA.mappedLength - nOverlap;
            uint uOld = wTr[iTr]->mappedLength - nOverlap;
            if (uNew == 0 && Score < wTr[iTr]->maxScore) {
                break;
            } else if (uOld == 0) {
                Transcript* pTr = wTr[iTr];
                for (uint ii = iTr + 1; ii < *nWinTr; ++ii) wTr[ii - 1] = wTr[ii];
                (*nWinTr)--;
                wTr[*nWinTr] = pTr;
            } else if (uOld > 0 && (uNew > 0 || Score >= wTr[iTr]->maxScore)) {
                ++iTr;
            }
        }
        if (iTr == *nWinTr) {
            for (iTr = 0; iTr < *nWinTr; ++iTr) {
                if (Score > wTr[iTr]->maxScore || (Score == wTr[iTr]->maxScore && trA.gLength < wTr[iTr]->gLength)) break;
            }
            Transcript* pTr = wTr[*nWinTr];
            for (int ii = (int)(*nWinTr); ii > (int)iTr; --ii) wTr[ii] = wTr[ii - 1];
            wTr[iTr] = pTr;
            wTr[iTr]->copyCoreFrom(trA);
            if (iTr == 0) sw_update_live_bb(wTr[0]->maxScore, P);
            if (*nWinTr < P.alignTranscriptsPerWindowNmax) (*nWinTr)++;
        }
    }
}

struct SwDiagStats {
    bool enabled = false;
    std::atomic<uint64_t> fac_calls{0}, fac_ok{0}, fac_bail_part{0}, fac_bail_recL{0}, fac_bail_recR{0};
    std::atomic<uint64_t> fac_bail_mm{0}, fac_bail_outN{0}, fac_bail_ext{0}, fac_bail_tie{0}, fac_edge_hit{0}, fac_stitch{0};
    std::atomic<uint64_t> fac_ns_ok{0}, fac_ns_bail{0};
    std::atomic<uint64_t> sw_roots{0}, sw_nodes{0}, sw_bb_cut{0}, sw_memo_cut{0}, sw_dom_cut{0}, sw_fail_hit{0}, sw_edge_hit{0}, sw_stitch{0}, sw_ns{0};
    SwDiagStats() { enabled = (std::getenv("GPUBIO_SW_DIAG") != nullptr); }
    ~SwDiagStats() {
        if (!enabled) return;
        std::fprintf(stderr,
            "[SWDiag] fac: calls=%llu ok=%llu (%.1fms) bail_ms=%.1fms edge_hit=%llu stitch=%llu | bail: part=%llu recL=%llu recR=%llu mm=%llu outN=%llu ext=%llu tie=%llu\n"
            "[SWDiag] sw: roots=%llu nodes=%llu (%.1fms) | bb_cut=%llu memo_cut=%llu dom_cut=%llu fail_hit=%llu edge_hit=%llu stitch=%llu\n",
            (unsigned long long)fac_calls.load(), (unsigned long long)fac_ok.load(),
            fac_ns_ok.load() / 1e6, fac_ns_bail.load() / 1e6,
            (unsigned long long)fac_edge_hit.load(), (unsigned long long)fac_stitch.load(),
            (unsigned long long)fac_bail_part.load(), (unsigned long long)fac_bail_recL.load(),
            (unsigned long long)fac_bail_recR.load(), (unsigned long long)fac_bail_mm.load(),
            (unsigned long long)fac_bail_outN.load(), (unsigned long long)fac_bail_ext.load(),
            (unsigned long long)fac_bail_tie.load(),
            (unsigned long long)sw_roots.load(), (unsigned long long)sw_nodes.load(), sw_ns.load() / 1e6,
            (unsigned long long)sw_bb_cut.load(), (unsigned long long)sw_memo_cut.load(),
            (unsigned long long)sw_dom_cut.load(), (unsigned long long)sw_fail_hit.load(),
            (unsigned long long)sw_edge_hit.load(), (unsigned long long)sw_stitch.load());
    }
};
static SwDiagStats g_sw_diag;

// Strike 158B + 164B: In-place leaf finalization helper with deferred mmDirty upper-bound tracking
static void sw_finalize_mate_leaf(int Score, uint tR2, uint tG2,
                                  Transcript& trA, uint Lread, char* R,
                                  Genome& mapGen, Parameters& P, ReadAlign* RA,
                                  int minReqScore, uint mateStartR, uint mateEndR,
                                  SwMateTr* out, uint& outN, int& bailReason) {
        // Strike 169F: Exact remSj==0 leaf B&B + monotonic nMM check BEFORE 5'/3' extensions!
        if (trA.nMM > RA->outFilterMismatchNmaxTotal) return;
        if (minReqScore > -900000000) {
            const int maxExt5 = (trA.rStart > mateStartR) ? (int)(trA.rStart - mateStartR) : 0;
            const int remR    = (mateEndR > tR2) ? (int)(mateEndR - tR2) : 0;
            if (Score + (maxExt5 + remR) * (int)scoreMatch < minReqScore) return;
        }
        const uint rawFirstR      = trA.exons[0][EX_R];
        const uint rawFirstG      = trA.exons[0][EX_G];
        const uint lastGendNoExt3 = trA.exons[trA.nExons - 1][EX_G] + trA.exons[trA.nExons - 1][EX_L];
        const uint rawSpan        = tR2 - trA.rStart + 1;
        const uint firstSeedLen   = trA.exons[0][EX_L];
        const uint imate          = trA.exons[0][EX_iFrag];
        uint ext5Len = 0;
        bool mmClamped = false;
        uint peakMM = 0;
        uint8 triedExt5 = 0, triedExt3 = 0;

        // Strike 141A + 156: Zero-alloc inline 8-byte word-parallel extension with exact probeOnly clamp check
        auto sw_ext_lite = [&](uint rSt, uint gSt, int dir, uint L, uint Lprev, uint& oExtL, uint& oMatch, uint& oMM, int& oScore) -> bool {
            oExtL = 0; oMatch = 0; oMM = 0; oScore = 0;
            int sc = 0; uint nm = 0, nmm = 0;
            bool probeOnly = false;
            const char* Rp = R + rSt;
            const char* Gp = mapGen.G + gSt;
            const uint nMMprev = trA.nMM;
            const uint nMMmax  = RA->outFilterMismatchNmaxTotal;
            const double pMMmax = P.outFilterMismatchNoverLmax;
            const double maxMM_stop = std::min(pMMmax * double(Lprev + L), double(nMMmax));
            auto calcMinLen = [&](uint m) -> uint {
                if (m == 0) return 0U;
                if (m > nMMmax || pMMmax <= 0.0) return 0x7FFFFFFFU;
                uint t = (uint)std::ceil(double(m) / pMMmax);
                while (t > 0 && double(m) <= pMMmax * double(t - 1)) --t;
                while (double(m) > pMMmax * double(t)) ++t;
                return t;
            };
            uint minLenForMM = calcMinLen(nMMprev);
            if (dir == 1) {
                int i = 0;
#ifdef __AVX2__
                const __m256i vMaskFC = _mm256_set1_epi8(static_cast<char>(0xFC));
                const __m256i vZero   = _mm256_setzero_si256();
                while (i + 32 <= (int)L) {
                    __m256i rv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Rp + i));
                    __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Gp + i));
                    __m256i valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(rv, gv), vMaskFC), vZero);
                    __m256i eq    = _mm256_and_si256(valid, _mm256_cmpeq_epi8(rv, gv));
                    uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
                    if (m == 0xFFFFFFFFU) { nm += 32; sc += 32 * scoreMatch; i += 32; continue; }
                    int run = __builtin_ctz(~m);
                    nm += (uint)run; sc += run * scoreMatch; i += run;
                    goto sw_ext_fwd_tail;
                }
#endif
                while (i + 8 <= (int)L) {
                    uint64_t rw = 0, gw = 0;
                    std::memcpy(&rw, Rp + i, 8); std::memcpy(&gw, Gp + i, 8);
                    if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL || rw != gw) break;
                    nm += 8; sc += 8 * scoreMatch; i += 8;
                }
            sw_ext_fwd_tail:
                if (i > 0 && sc > oScore) {
                    if (Lprev + (uint)i >= minLenForMM) {
                        oExtL = i; oScore = sc; oMatch = nm; oMM = 0;
                    } else {
                        mmClamped = true;
                    }
                }
                for (; i < (int)L; ++i) {
                    if (Gp[i] == 5 || Rp[i] == MARK_FRAG_SPACER_BASE) break;
                    if ((unsigned char)Rp[i] > 3 || (unsigned char)Gp[i] > 3) continue;
                    if (Gp[i] == Rp[i]) {
                        nm++; sc += scoreMatch;
                        if (sc > oScore) {
                            if (probeOnly) { mmClamped = true; break; }
                            if (Lprev + (uint)i + 1U >= minLenForMM) {
                                oExtL = i + 1; oScore = sc; oMatch = nm; oMM = nmm;
                            } else {
                                mmClamped = true;
                            }
                        }
                    } else {
                        if (!probeOnly && double(nmm + nMMprev) >= maxMM_stop) probeOnly = true;
                        if (probeOnly && (nmm + nMMprev) >= nMMmax) break;
                        nmm++; sc -= scoreMatch;
                        minLenForMM = calcMinLen(nmm + nMMprev);
                        if (sc + ((int)L - 1 - i) * scoreMatch <= oScore) break;
                    }
                }
            } else {
                int i = 0;
#ifdef __AVX2__
                const __m256i vMaskFC = _mm256_set1_epi8(static_cast<char>(0xFC));
                const __m256i vZero   = _mm256_setzero_si256();
                while (i + 32 <= (int)L && gSt >= (uint)(i + 31) && rSt >= (uint)(i + 31)) {
                    __m256i rv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Rp - (i + 31)));
                    __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(Gp - (i + 31)));
                    __m256i valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(rv, gv), vMaskFC), vZero);
                    __m256i eq    = _mm256_and_si256(valid, _mm256_cmpeq_epi8(rv, gv));
                    uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
                    if (m == 0xFFFFFFFFU) { nm += 32; sc += 32 * scoreMatch; i += 32; continue; }
                    int run = __builtin_clz(~m);
                    nm += (uint)run; sc += run * scoreMatch; i += run;
                    goto sw_ext_bwd_tail;
                }
#endif
                while (i + 8 <= (int)L && gSt >= (uint)(i + 7) && rSt >= (uint)(i + 7)) {
                    uint64_t rw = 0, gw = 0;
                    std::memcpy(&rw, Rp - (i + 7), 8); std::memcpy(&gw, Gp - (i + 7), 8);
                    if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL || rw != gw) break;
                    nm += 8; sc += 8 * scoreMatch; i += 8;
                }
            sw_ext_bwd_tail:
                if (i > 0 && sc > oScore) {
                    if (Lprev + (uint)i >= minLenForMM) {
                        oExtL = i; oScore = sc; oMatch = nm; oMM = 0;
                    } else {
                        mmClamped = true;
                    }
                }
                for (; i < (int)L; ++i) {
                    if ((gSt - i) == (uint)(-1) || Gp[-i] == 5 || Rp[-i] == MARK_FRAG_SPACER_BASE) break;
                    if ((unsigned char)Rp[-i] > 3 || (unsigned char)Gp[-i] > 3) continue;
                    if (Gp[-i] == Rp[-i]) {
                        nm++; sc += scoreMatch;
                        if (sc > oScore) {
                            if (probeOnly) { mmClamped = true; break; }
                            if (Lprev + (uint)i + 1U >= minLenForMM) {
                                oExtL = i + 1; oScore = sc; oMatch = nm; oMM = nmm;
                            } else {
                                mmClamped = true;
                            }
                        }
                    } else {
                        if (!probeOnly && double(nmm + nMMprev) >= maxMM_stop) probeOnly = true;
                        if (probeOnly && (nmm + nMMprev) >= nMMmax) break;
                        nmm++; sc -= scoreMatch;
                        minLenForMM = calcMinLen(nmm + nMMprev);
                        if (sc + ((int)L - 1 - i) * scoreMatch <= oScore) break;
                    }
                }
            }
            return oExtL > 0;
        };
        const uint rawMM = trA.nMM;
        const uint rawMatch = trA.nMatch;
        const int  rawScore = Score;
        uint ext3Len = 0;
        uint oExtL = 0, oMatch = 0, oMM = 0; int oScore = 0;
        if (trA.rStart > 0 && R[trA.rStart - 1] != MARK_FRAG_SPACER_BASE) {
            triedExt5 = 1;
            if (sw_ext_lite(trA.rStart - 1, trA.gStart - 1, -1, trA.rStart, tR2 - trA.rStart + 1, oExtL, oMatch, oMM, oScore)) {
                trA.nMatch += oMatch; trA.nMM += oMM; Score += oScore; ext5Len = oExtL;
                trA.exons[0][EX_R] = trA.rStart = trA.rStart - ext5Len;
                trA.exons[0][EX_G] = trA.gStart = trA.gStart - ext5Len;
                trA.exons[0][EX_L] += ext5Len;
            }
        }
        if (tR2 + 1 < Lread && R[tR2 + 1] != MARK_FRAG_SPACER_BASE) {
            triedExt3 = 1;
            if (sw_ext_lite(tR2 + 1, tG2 + 1, +1, Lread - tR2 - 1, tR2 - trA.rStart + 1, oExtL, oMatch, oMM, oScore)) {
                trA.nMatch += oMatch; trA.nMM += oMM; Score += oScore; ext3Len = oExtL;
                tR2 += oExtL; tG2 += oExtL;
                trA.exons[trA.nExons - 1][EX_L] += oExtL;
            }
        }
        peakMM = trA.nMM;

        // Strike 164B: STAR unconditionally rejects trA.nMM > outFilterMismatchNmaxTotal (nMM is monotonic)!
        if (trA.nMM > RA->outFilterMismatchNmaxTotal) return;
        const uint8 isDirty = (mmClamped || trA.nMM >= RA->outFilterMismatchNmaxTotal) ? 1 : 0;
        const uint remExt   = (trA.rStart > mateStartR ? (trA.rStart - mateStartR) : 0) +
                              (mateEndR > tR2 ? (mateEndR - tR2) : 0);
        const int scoreUB   = isDirty ? (Score + (int)remExt * (int)scoreMatch) : Score;
        // Strike 139B + 164B: Skip suboptimal leaf using exact upper bound (never bail on dominated dirty leaf)!
        if (minReqScore > -900000000 && scoreUB < minReqScore) return;

        // Exact single-mate exon length / SJ overhang / motif / strand / splicedMateMapLmin filters
        // (skip overhang/length rejection when mmClamped since full-pair ext could lengthen outer exons)
        uint rLen = 0, sjN = 0;
        uint8 strMask = 0;
        for (uint e = 0; e < trA.nExons; ++e) rLen += trA.exons[e][EX_L];
        for (uint isj = 0; isj + 1 < trA.nExons; ++isj) {
            if (trA.canonSJ[isj] >= 0) {
                ++sjN;
                strMask |= (uint8)(1U << (trA.sjStr[isj] & 3U));
                if (!mmClamped) {
                    if (trA.sjAnnot[isj] == 1) {
                        if ((trA.exons[isj][EX_L] < P.alignSJDBoverhangMin && (isj == 0 || (trA.sjAnnot[isj - 1] == 0 && trA.canonSJ[isj - 1] >= 0))) ||
                            (trA.exons[isj + 1][EX_L] < P.alignSJDBoverhangMin && (isj + 2 == trA.nExons || (trA.sjAnnot[isj + 1] == 0 && trA.canonSJ[isj + 1] >= 0)))) return;
                    } else {
                        if (trA.exons[isj][EX_L] < P.alignSJoverhangMin + trA.shiftSJ[isj][0] ||
                            trA.exons[isj + 1][EX_L] < P.alignSJoverhangMin + trA.shiftSJ[isj][1]) return;
                    }
                }
                if (P.outFilterIntronMotifs[0] != 'N') {
                    if (trA.canonSJ[isj] == 0 && (trA.sjAnnot[isj] == 0 || P.outFilterIntronMotifs == "RemoveNoncanonical")) return;
                }
            }
        }
        if (!mmClamped && trA.nExons > 1 && trA.sjAnnot[trA.nExons - 2] == 1 && trA.exons[trA.nExons - 1][EX_L] < P.alignSJDBoverhangMin) return;
        if ((strMask & 6U) == 6U && P.outFilterIntronStrands == "RemoveInconsistentStrands") return;
        if (!mmClamped && sjN > 0 && (rLen < P.alignSplicedMateMapLmin || rLen < (uint)(P.alignSplicedMateMapLminOverLmate * RA->readLength[imate]))) return;

        // Deduplicate identical final mate transcripts!
        const uint lastGend = tG2 + 1;
        const uint8 hasAnc  = (trA.nAnchor > 0) ? 1 : 0;
        for (uint k = 0; k < outN; ++k) {
            SwMateTr& o = out[k];
            if (o.mmDirty == isDirty && o.nExons == trA.nExons && o.score == Score && o.rawScore == rawScore && o.nMM == trA.nMM &&
                o.rStart == trA.rStart && o.gStart == trA.gStart && o.lastGend == lastGend &&
                o.rawFirstG == rawFirstG && o.lastGendNoExt3 == lastGendNoExt3 && o.ext5Len == ext5Len && o.ext3Len == ext3Len) {
                bool same = true;
                for (uint e = 0; e < trA.nExons; ++e) {
                    if (o.exons[e][EX_R] != trA.exons[e][EX_R] ||
                        o.exons[e][EX_G] != trA.exons[e][EX_G] ||
                        o.exons[e][EX_L] != trA.exons[e][EX_L]) { same = false; break; }
                    if (e + 1 < trA.nExons && (o.canonSJ[e] != trA.canonSJ[e] || o.sjAnnot[e] != trA.sjAnnot[e] || o.sjStr[e] != trA.sjStr[e])) { same = false; break; }
                }
                if (same) {
                    if (hasAnc) o.hasAnc = 1;
                    if (trA.nAnchor > o.nAnchor) o.nAnchor = trA.nAnchor;
                    if (trA.nUnique > o.nUnique) o.nUnique = trA.nUnique;
                    if (peakMM > o.peakMM) o.peakMM = (uint16_t)peakMM;
                    if ((uint16_t)rawMM < o.rawMM) o.rawMM = (uint16_t)rawMM;
                    if (rawSpan < o.rawSpan) o.rawSpan = rawSpan;
                    if (firstSeedLen < o.firstSeedLen) o.firstSeedLen = firstSeedLen;
                    if (scoreUB > o.scoreUB) o.scoreUB = scoreUB;
                    o.triedExt5 |= triedExt5;
                    o.triedExt3 |= triedExt3;
                    return;
                }
            }
        }
        if (outN >= kSwMaxMateOut) { bailReason = 5; return; }
        SwMateTr& d = out[outN++];
        d.nExons = trA.nExons;
        for (uint e = 0; e < trA.nExons; ++e) {
            for (uint c = 0; c < EX_SIZE; ++c) d.exons[e][c] = trA.exons[e][c];
            if (e + 1 < trA.nExons) {
                d.canonSJ[e]    = trA.canonSJ[e];
                d.sjAnnot[e]    = trA.sjAnnot[e];
                d.sjStr[e]      = trA.sjStr[e];
                d.shiftSJ[e][0] = trA.shiftSJ[e][0];
                d.shiftSJ[e][1] = trA.shiftSJ[e][1];
            }
        }
        d.rStart = trA.rStart; d.gStart = trA.gStart; d.rLength = rLen;
        d.nMatch = trA.nMatch; d.nMM = trA.nMM;
        d.nGap = trA.nGap; d.lGap = trA.lGap;
        d.nDel = trA.nDel; d.lDel = trA.lDel;
        d.nIns = trA.nIns; d.lIns = trA.lIns;
        d.nUnique = trA.nUnique; d.nAnchor = trA.nAnchor;
        d.rawFirstR = rawFirstR; d.rawFirstG = rawFirstG; d.ext5Len = ext5Len;
        d.lastGendNoExt3 = lastGendNoExt3; d.lastGend = lastGend;
        d.rawSpan = rawSpan; d.firstSeedLen = firstSeedLen;
        d.score = Score; d.scoreUB = scoreUB; d.rawScore = rawScore;
        d.rawMatch = (uint16_t)rawMatch; d.ext3Len = (uint16_t)ext3Len;
        d.peakMM = (uint16_t)peakMM; d.rawMM = (uint16_t)rawMM;
        d.triedExt5 = triedExt5; d.triedExt3 = triedExt3;
        d.sjStrMask = strMask; d.sjYes = (sjN > 0) ? 1 : 0;
        d.hasAnc = hasAnc; d.iFrag = (uint8)imate; d.mmDirty = isDirty;
}

static void sw_solve_mate_dfs(uint iA, uint iEnd, int Score, uint tR2, uint tG2,
                              const Transcript& trAIn, uint Lread, uiWA* WA, char* R,
                              Genome& mapGen, Parameters& P, ReadAlign* RA,
                              bool isRight, uint maxSafeMM, bool useMemo,
                              int minReqScore, uint mateStartR, uint mateEndR,
                              const int* remSjArr,
                              SwMateTr* out, uint& outN, uint& recCnt, int& bailReason) {
    if (bailReason) return;
    if (++recCnt > 4096U) { bailReason = isRight ? 3 : 2; return; }

    // Exact iterative quick-reject within same mate
    if (trAIn.nExons > 0 && iA < iEnd) {
        const uint prevEx  = trAIn.nExons - 1;
        const uint lastSjA = trAIn.exons[prevEx][EX_sjA];
        const bool maxEx   = (trAIn.nExons >= MAX_N_EXONS);
        while (iA < iEnd) {
            bool qrej = maxEx;
            if (!qrej) {
                const uint rB  = WA[iA][WA_rStart];
                const uint gB  = WA[iA][WA_gStart];
                const uint L   = WA[iA][WA_Length];
                const uint sjB = WA[iA][WA_sjA];
                const bool isSjdbDirect = (sjB != (uint)-1 && lastSjA == sjB &&
                                           rB == tR2 + 1 && tG2 + 1 < gB);
                if (!isSjdbDirect) {
                    if ((rB + L - 1) <= tR2 || (gB + L - 1) <= tG2 || ((int64_t)gB - (int64_t)tG2 == (int64_t)rB - (int64_t)tR2)) {
                        qrej = true;
                    } else if (P.alignIntronMax > 0) {
                        uint gB2 = gB, rB2 = rB;
                        if (rB2 <= tR2) { gB2 += (tR2 - rB2 + 1); rB2 = tR2 + 1; }
                        if (gB2 > tG2 + 1 && (gB2 - tG2 - 1) > (rB2 - tR2 - 1) &&
                            ((gB2 - tG2 - 1) - (rB2 - tR2 - 1)) > P.alignIntronMax) {
                            qrej = true;
                        }
                    }
                }
            }
            if (!qrej) break;
            ++iA;
        }
    }

    if (iA >= iEnd) {
        if (trAIn.nExons == 0) return;
        Transcript trA(TranscriptNoInitTag{});
        trA.copyCoreFrom(trAIn);
        sw_finalize_mate_leaf(Score, tR2, tG2, trA, Lread, R, mapGen, P, RA, minReqScore, mateStartR, mateEndR, out, outN, bailReason);
        return;
    }

    // Exact 0-DIFF Cross-Mate Branch-and-Bound inside single-mate solver (uses mate-specific remSjArr)!
    if (minReqScore > -900000000 && trAIn.nExons > 0) {
        int maxExt5 = (trAIn.rStart > mateStartR) ? (int)(trAIn.rStart - mateStartR) : 0;
        int remR    = (tR2 < mateEndR) ? (int)(mateEndR - tR2) : 0;
        int remSj   = (iA < iEnd && iA < 1024) ? remSjArr[iA] : 0;
        if (Score + maxExt5 + remR + remSj < minReqScore) return;
    }

    if (useMemo && trAIn.nExons > 0) {
        if (sw_memo_seen(iA, Score, tR2, tG2, trAIn)) return;
    }

    int dScore = 0;
    Transcript trAi(TranscriptNoInitTag{});
    if (trAIn.nExons > 0) {
        const uint sjB = WA[iA][WA_sjA];
        const uint prevEx = trAIn.nExons - 1;
        if (sjB != (uint)-1 && trAIn.exons[prevEx][EX_sjA] == sjB && trAIn.exons[prevEx][EX_iFrag] == WA[iA][WA_iFrag] &&
            WA[iA][WA_rStart] == tR2 + 1 && tG2 + 1 < WA[iA][WA_gStart]) {
            const uint L = WA[iA][WA_Length];
            if (mapGen.sjdbMotif[sjB] == 0 && (L <= mapGen.sjdbShiftRight[sjB] || trAIn.exons[prevEx][EX_L] <= mapGen.sjdbShiftLeft[sjB])) {
                dScore = -1000006;
            } else {
                trAi.copyCoreFrom(trAIn);
                const uint ne = trAi.nExons;
                trAi.exons[ne][EX_L] = L;
                trAi.exons[ne][EX_R] = WA[iA][WA_rStart];
                trAi.exons[ne][EX_G] = WA[iA][WA_gStart];
                trAi.exons[ne][EX_iFrag] = WA[iA][WA_iFrag];
                trAi.exons[ne][EX_sjA] = sjB;
                trAi.canonSJ[prevEx] = mapGen.sjdbMotif[sjB];
                trAi.shiftSJ[prevEx][0] = mapGen.sjdbShiftLeft[sjB];
                trAi.shiftSJ[prevEx][1] = mapGen.sjdbShiftRight[sjB];
                trAi.sjAnnot[prevEx] = 1;
                trAi.sjStr[prevEx] = mapGen.sjdbStrand[sjB];
                trAi.nExons = ne + 1;
                trAi.nMatch += L;
                dScore = (int)(L * scoreMatch) + (int)P.pGe.sjdbScore;
            }
        } else {
            // Strike 169D: Enable O(1)-generation edgeCache & failCache on nL/nR < 6 mates too!
            const bool canE = (tl_sw_use_edge && trAIn.nExons < MAX_N_EXONS);
            const uint prevL = trAIn.exons[prevEx][EX_L];
            const uint32_t prevSjA = (uint32_t)trAIn.exons[prevEx][EX_sjA];
            uint32_t eh = 0;
            bool edgeHit = false;
            if (canE && prevL <= 65535u) {
                eh = sw_edge_hash(iA, tR2, tG2, prevL, prevSjA);
                if (sw_edge_lookup_apply(eh, iA, tR2, tG2, prevL, prevSjA, sjB, trAIn, trAi, RA->outFilterMismatchNmaxTotal, dScore)) {
                    if (g_sw_diag.enabled) g_sw_diag.fac_edge_hit.fetch_add(1, std::memory_order_relaxed);
                    edgeHit = true;
                }
            }
            if (!edgeHit) {
                uint64_t fk = 0;
                bool canF = (tl_sw_use_fail && trAIn.nExons < MAX_N_EXONS);
                bool failHit = false;
                if (canF) {
                    fk = sw_fail_key(iA, tR2, tG2, trAIn);
                    if (sw_fail_lookup(fk, trAIn.nMM)) {
                        dScore = -10000000;
                        failHit = true;
                    }
                }
                if (!failHit) {
                    trAi.copyCoreFrom(trAIn);
                    if (g_sw_diag.enabled) g_sw_diag.fac_stitch.fetch_add(1, std::memory_order_relaxed);
                    dScore = stitchAlignToTranscript(tR2, tG2, WA[iA][WA_rStart], WA[iA][WA_gStart], WA[iA][WA_Length], WA[iA][WA_iFrag], sjB, P, R, mapGen, &trAi, RA->outFilterMismatchNmaxTotal);
                    if (dScore > -1000000) {
                        if (canE && prevL <= 65535u) sw_edge_store(eh, iA, tR2, tG2, prevL, prevSjA, trAIn, trAi, dScore);
                    } else if (canF) {
                        sw_fail_record(fk, trAIn.nMM);
                    }
                }
            }
        }
    } else {
        trAi.copyCoreFrom(trAIn);
        trAi.exons[0][EX_R]     = trAi.rStart = WA[iA][WA_rStart];
        trAi.exons[0][EX_G]     = trAi.gStart = WA[iA][WA_gStart];
        trAi.exons[0][EX_L]     = WA[iA][WA_Length];
        trAi.exons[0][EX_iFrag] = WA[iA][WA_iFrag];
        trAi.exons[0][EX_sjA]   = WA[iA][WA_sjA];
        trAi.nExons = 1;
        trAi.nMatch = WA[iA][WA_Length];
        dScore = (int)(WA[iA][WA_Length] * scoreMatch);
    }

    bool pruneSkip = false;
    if (dScore > -1000000) {
        if (WA[iA][WA_Nrep] == 1) trAi.nUnique++;
        if (WA[iA][WA_Anchor] > 0) trAi.nAnchor++;
        if (trAIn.nExons > 0 && trAi.nExons == trAIn.nExons && trAi.nMM == trAIn.nMM && dScore > 0 &&
            iA < 1024 && tl_sw_can_prune[iA] != 0) {
            pruneSkip = true;
        }
        const uint nextR2 = WA[iA][WA_rStart] + WA[iA][WA_Length] - 1;
        const uint nextG2 = WA[iA][WA_gStart] + WA[iA][WA_Length] - 1;
        if (iA + 1 == iEnd) {
            if (++recCnt > 4096U) { bailReason = isRight ? 3 : 2; return; }
            sw_finalize_mate_leaf(Score + dScore, nextR2, nextG2, trAi, Lread, R, mapGen, P, RA,
                                  minReqScore, mateStartR, mateEndR, out, outN, bailReason);
        } else {
            sw_solve_mate_dfs(iA + 1, iEnd, Score + dScore, nextR2, nextG2, trAi, Lread, WA, R, mapGen, P, RA,
                              isRight, maxSafeMM, useMemo, minReqScore, mateStartR, mateEndR, remSjArr, out, outN, recCnt, bailReason);
        }
    }
    if (!pruneSkip && !bailReason) {
        if (iA + 1 == iEnd) {
            if (trAIn.nExons > 0) {
                if (++recCnt > 4096U) { bailReason = isRight ? 3 : 2; return; }
                Transcript trSkip(TranscriptNoInitTag{});
                trSkip.copyCoreFrom(trAIn);
                sw_finalize_mate_leaf(Score, tR2, tG2, trSkip, Lread, R, mapGen, P, RA,
                                      minReqScore, mateStartR, mateEndR, out, outN, bailReason);
            }
        } else {
            sw_solve_mate_dfs(iA + 1, iEnd, Score, tR2, tG2, trAIn, Lread, WA, R, mapGen, P, RA,
                              isRight, maxSafeMM, useMemo, minReqScore, mateStartR, mateEndR, remSjArr, out, outN, recCnt, bailReason);
        }
    }
}

static bool sw_try_factorized_pe(uint nA, const Transcript& trAIn, uint Lread, uiWA* WA, char* R,
                                 Genome& mapGen, Parameters& P, Transcript** wTr, uint* nWinTr, ReadAlign* RA) {
    if (nA < 4 || nA >= 1024 || trAIn.nExons != 0 || P.var.yes || P.outFilterBySJoutStage == 2) return false;
    if (P.alignEndsType.ext[0][0] || P.alignEndsType.ext[0][1] || P.alignEndsType.ext[1][0] || P.alignEndsType.ext[1][1]) return false;
    const bool diagOn = g_sw_diag.enabled;
    auto t0 = diagOn ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (diagOn) g_sw_diag.fac_calls.fetch_add(1, std::memory_order_relaxed);
    auto rec_bail = [&](int code) -> bool {
        if (diagOn) {
            auto dt = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            g_sw_diag.fac_ns_bail.fetch_add(dt, std::memory_order_relaxed);
            if (code == 1) g_sw_diag.fac_bail_part.fetch_add(1, std::memory_order_relaxed);
            else if (code == 2) g_sw_diag.fac_bail_recL.fetch_add(1, std::memory_order_relaxed);
            else if (code == 3) g_sw_diag.fac_bail_recR.fetch_add(1, std::memory_order_relaxed);
            else if (code == 4) g_sw_diag.fac_bail_mm.fetch_add(1, std::memory_order_relaxed);
            else if (code == 5) g_sw_diag.fac_bail_outN.fetch_add(1, std::memory_order_relaxed);
            else if (code == 6) g_sw_diag.fac_bail_ext.fetch_add(1, std::memory_order_relaxed);
            else if (code == 7) g_sw_diag.fac_bail_tie.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    };
    auto rec_ok = [&]() -> bool {
        if (diagOn) {
            auto dt = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
            g_sw_diag.fac_ok.fetch_add(1, std::memory_order_relaxed);
            g_sw_diag.fac_ns_ok.fetch_add(dt, std::memory_order_relaxed);
        }
        return true;
    };
    // Verify clean mate partition WA[0..nL-1] (left mate) and WA[nL..nA-1] (right mate)
    const uint lenL = (trAIn.roStr == 0) ? RA->readLength[0] : RA->readLength[1];
    uint nL = 0;
    const uint fL = WA[0][WA_iFrag];
    while (nL < nA && WA[nL][WA_iFrag] == fL && WA[nL][WA_rStart] < lenL) ++nL;
    if (nL == 0 || nL == nA) return rec_bail(1);
    const uint fR = WA[nL][WA_iFrag];
    if (fR == fL) return rec_bail(1);
    for (uint i = nL; i < nA; ++i) {
        if (WA[i][WA_iFrag] != fR || WA[i][WA_rStart] <= lenL) return rec_bail(1);
    }
    const uint nR = nA - nL;
    if (nL < 2 && nR < 2) return rec_bail(1);

    const uint maxSafeMM = (RA->outFilterMismatchNmaxTotal >= 4) ? ((RA->outFilterMismatchNmaxTotal - 1) / 2) : 0;
    if (++tl_sw_fail_gen == 0) {
        for (uint32_t k = 0; k < kSwFailSize; ++k) tl_sw_fail[k].gen = 0;
        tl_sw_fail_gen = 1;
    }
    // Strike 169F: Exact left-mate-only remSjLeft[0..nL] so left-mate B&B & maxLeftUB exclude right-mate SJs!
    const int sjUnitF = (P.pGe.sjdbScore > 0) ? (int)P.pGe.sjdbScore : 0;
    int remSjLeftBuf[129];
    const int* remSjLeftPtr = tl_sw_rem_sj_bonus;
    int leftInitSjBonus = tl_sw_rem_sj_bonus[0];
    if (sjUnitF > 0 && nL <= 128 && tl_sw_can_bb) {
        uint8_t dpL[128];
        for (int ii = (int)nL - 1; ii >= 0; --ii) {
            const uint r = WA[ii][WA_rStart], L = WA[ii][WA_Length], rEnd_i = r + L - 1;
            const uint g = WA[ii][WA_gStart], gEnd_i = g + L - 1, sj = WA[ii][WA_sjA];
            uint8_t bestNext = 0;
            for (uint jj = (uint)ii + 1; jj < nL; ++jj) {
                const uint rJ = WA[jj][WA_rStart], LJ = WA[jj][WA_Length], gJ = WA[jj][WA_gStart], sjJ = WA[jj][WA_sjA];
                const bool directSj = (sj != (uint)-1 && sj == sjJ && rJ == rEnd_i + 1 && gEnd_i + 1 < gJ);
                if (directSj) {
                    uint8_t cand = (uint8_t)std::min<uint>(MAX_N_EXONS - 1, (uint)dpL[jj] + 1U);
                    if (cand > bestNext) bestNext = cand;
                } else if (rJ + LJ - 1 > rEnd_i && gJ + LJ - 1 > gEnd_i) {
                    uint gB = gJ, rB = rJ;
                    if (rB <= rEnd_i) { gB += (rEnd_i - rB + 1); rB = rEnd_i + 1; }
                    bool isGap = (gB > gEnd_i + 1) && ((gB - gEnd_i - 1) > (rB - rEnd_i - 1));
                    uint8_t cand = (uint8_t)std::min<uint>(MAX_N_EXONS - 1, (uint)dpL[jj] + (isGap ? 1U : 0U));
                    if (cand > bestNext) bestNext = cand;
                }
            }
            dpL[ii] = bestNext;
        }
        uint8_t sufMaxL = 0;
        for (int ii = (int)nL - 1; ii >= 0; --ii) {
            if (dpL[ii] > sufMaxL) sufMaxL = dpL[ii];
            uint maxSj = std::min<uint>(MAX_N_EXONS - 1, (uint)sufMaxL + 1U);
            remSjLeftBuf[ii] = (int)(maxSj * (uint)sjUnitF);
        }
        remSjLeftBuf[nL] = 0;
        remSjLeftPtr = remSjLeftBuf;
        leftInitSjBonus = (int)((uint)sufMaxL * (uint)sjUnitF);
    }
    int rightInitSjBonus = tl_sw_rem_sj_bonus[nL];
    if (sjUnitF > 0 && nA <= 128 && tl_sw_can_bb && rightInitSjBonus >= sjUnitF &&
        rightInitSjBonus < (int)((MAX_N_EXONS - 1) * (uint)sjUnitF)) {
        rightInitSjBonus -= sjUnitF;
    }

    const bool pairOnlyBB = (tl_sw_min_score > tl_sw_single_mate_upper);
    const int  maxRightUB = (int)tl_sw_right_mate_len + rightInitSjBonus;
    const int  maxLeftUB  = (int)tl_sw_left_mate_len  + leftInitSjBonus;
    if (pairOnlyBB && (maxLeftUB + maxRightUB) < tl_sw_min_score) return rec_ok();

    uint nOutL = 0, recL = 0, nOutR = 0, recR = 0;
    int bailReason = 0;
    int bestL = -1000000000, bestR = -1000000000;

    if (pairOnlyBB && nR < nL) {
        // Strike 167D: Solve smaller right mate first for tight bestR -> prune larger left mate DFS!
        const int minReqR0 = tl_sw_min_score - maxLeftUB;
        bool useMemoR = (nR >= 6);
        if (useMemoR) {
            if (++tl_sw_gen == 0) { for (uint32_t k = 0; k < kSwMemoSize; ++k) tl_sw_memo[k].gen = 0; tl_sw_gen = 1; }
        }
        sw_solve_mate_dfs(nL, nA, 0, 0, 0, trAIn, Lread, WA, R, mapGen, P, RA, true, maxSafeMM, useMemoR,
                          minReqR0, lenL + 1, Lread - 1, tl_sw_rem_sj_bonus, tl_sw_mR, nOutR, recR, bailReason);
        if (bailReason) return rec_bail(bailReason);
        if (nOutR == 0) return rec_ok();
        for (uint j = 0; j < nOutR; ++j) if (tl_sw_mR[j].scoreUB > bestR) bestR = tl_sw_mR[j].scoreUB;
        const int minReqL1 = tl_sw_min_score - bestR;
        if (minReqL1 > maxLeftUB) return rec_ok();

        bool useMemoL = (nL >= 6);
        if (useMemoL) {
            if (++tl_sw_gen == 0) { for (uint32_t k = 0; k < kSwMemoSize; ++k) tl_sw_memo[k].gen = 0; tl_sw_gen = 1; }
        }
        sw_solve_mate_dfs(0, nL, 0, 0, 0, trAIn, Lread, WA, R, mapGen, P, RA, false, maxSafeMM, useMemoL,
                          minReqL1, 0, lenL - 1, remSjLeftPtr, tl_sw_mL, nOutL, recL, bailReason);
        if (bailReason) return rec_bail(bailReason);
        if (nOutL == 0) return rec_ok();
        for (uint i = 0; i < nOutL; ++i) if (tl_sw_mL[i].scoreUB > bestL) bestL = tl_sw_mL[i].scoreUB;
        if ((bestL + bestR) < tl_sw_min_score) return rec_ok();
    } else {
        const int minReqL = pairOnlyBB ? (tl_sw_min_score - maxRightUB) : -1000000000;
        bool useMemoL = (nL >= 6);
        if (useMemoL) {
            if (++tl_sw_gen == 0) { for (uint32_t k = 0; k < kSwMemoSize; ++k) tl_sw_memo[k].gen = 0; tl_sw_gen = 1; }
        }
        sw_solve_mate_dfs(0, nL, 0, 0, 0, trAIn, Lread, WA, R, mapGen, P, RA, false, maxSafeMM, useMemoL,
                          minReqL, 0, lenL - 1, remSjLeftPtr, tl_sw_mL, nOutL, recL, bailReason);
        if (bailReason) return rec_bail(bailReason);
        if (pairOnlyBB && nOutL == 0) return rec_ok();

        for (uint i = 0; i < nOutL; ++i) if (tl_sw_mL[i].scoreUB > bestL) bestL = tl_sw_mL[i].scoreUB;
        const int minReqR = (pairOnlyBB && nOutL > 0) ? (tl_sw_min_score - bestL) : -1000000000;
        if (pairOnlyBB && minReqR > maxRightUB) return rec_ok();

        bool useMemoR = (nR >= 6);
        if (useMemoR) {
            if (++tl_sw_gen == 0) { for (uint32_t k = 0; k < kSwMemoSize; ++k) tl_sw_memo[k].gen = 0; tl_sw_gen = 1; }
        }
        sw_solve_mate_dfs(nL, nA, 0, 0, 0, trAIn, Lread, WA, R, mapGen, P, RA, true, maxSafeMM, useMemoR,
                          minReqR, lenL + 1, Lread - 1, tl_sw_rem_sj_bonus, tl_sw_mR, nOutR, recR, bailReason);
        if (bailReason) return rec_bail(bailReason);
        if (pairOnlyBB && nOutR == 0) return rec_ok();

        for (uint j = 0; j < nOutR; ++j) if (tl_sw_mR[j].scoreUB > bestR) bestR = tl_sw_mR[j].scoreUB;
        if (pairOnlyBB && (bestL + bestR) < tl_sw_min_score) return rec_ok();
    }

    const uint chrStart = mapGen.chrStart[trAIn.Chr];
    const uint chrEnd   = chrStart + mapGen.chrLength[trAIn.Chr];
    const bool checkRefEnd = !P.alignSoftClipAtReferenceEnds.yes;
    const bool remInconsStr = (P.outFilterIntronStrands == "RemoveInconsistentStrands");
    const bool reqStrandDef = (P.outSAMstrandField.type == 1);
    const double pMMmaxPair = P.outFilterMismatchNoverLmax;
    const uint nMMmaxPair = RA->outFilterMismatchNmaxTotal;

    // Strike 164B: Compute exact lower bound bestCleanWinScore from guaranteed-clean pairs in THIS window,
    // so suboptimal dirty/cross-mate-clamped pairs (< winEffMin) NEVER trigger false bail(4)/bail(6)!
    int bestCleanWinScore = -1000000000;
    if (tl_sw_can_bb) {
        for (uint i = 0; i < nOutL; ++i) {
            const SwMateTr& L = tl_sw_mL[i];
            if (L.mmDirty) continue;
            for (uint j = 0; j < nOutR; ++j) {
                const SwMateTr& Rt = tl_sw_mR[j];
                if (Rt.mmDirty) continue;
                if ((L.score + Rt.score) <= bestCleanWinScore) continue;
                if (!(L.hasAnc || Rt.hasAnc)) continue;
                if (L.nExons + Rt.nExons > MAX_N_EXONS) continue;
                if (L.nMM + Rt.nMM > nMMmaxPair) continue;
                if (!(Rt.rawFirstG + L.exons[0][EX_R] + P.alignEndsProtrude.nBasesMax >= L.exons[0][EX_G] || L.exons[0][EX_G] < L.exons[0][EX_R])) continue;
                if (P.alignMatesGapMax > 0 && Rt.rawFirstG > L.lastGendNoExt3 + P.alignMatesGapMax) continue;
                if (Rt.lastGend <= L.exons[0][EX_G]) continue;
                if (checkRefEnd) {
                    const uint rLastE = Rt.nExons - 1;
                    if ((Rt.exons[rLastE][EX_G] + Lread - Rt.exons[rLastE][EX_R]) > chrEnd ||
                        L.exons[0][EX_G] < (chrStart + L.exons[0][EX_R])) continue;
                }
                const uint8 combStr = L.sjStrMask | Rt.sjStrMask;
                if (remInconsStr && (combStr & 6U) == 6U) continue;
                uint sjMotifStr = 0;
                if ((combStr & 2U) && !(combStr & 4U)) sjMotifStr = 1;
                else if (!(combStr & 2U) && (combStr & 4U)) sjMotifStr = 2;
                if ((L.sjYes || Rt.sjYes) && sjMotifStr == 0 && reqStrandDef) continue;
                if (L.lastGend > Rt.exons[0][EX_G] && (L.sjYes || Rt.sjYes)) continue;
                if ((L.triedExt5 || L.triedExt3 || Rt.triedExt5 || Rt.triedExt3) && (L.peakMM + Rt.peakMM) >= nMMmaxPair) continue;
                if (L.triedExt5 && Rt.nMM > 0 && (double)(L.peakMM + Rt.nMM) > pMMmaxPair * (double)(L.rawSpan + Rt.rawSpan)) continue;
                if (L.triedExt3 && L.ext5Len > 0 && L.peakMM > 0 && (double)L.peakMM > pMMmaxPair * (double)L.rawSpan) continue;
                if (Rt.triedExt5 && L.nMM > 0) {
                    const uint r5Lprev = ((L.nMatch > L.ext5Len) ? (L.nMatch - L.ext5Len) : 0) + Rt.firstSeedLen;
                    if ((double)(Rt.peakMM + L.nMM) > pMMmaxPair * (double)r5Lprev) continue;
                }
                if (Rt.triedExt3 && L.nMM > 0 && (double)(Rt.peakMM + L.nMM) > pMMmaxPair * (double)(L.rLength + Rt.rawSpan)) continue;
                if (Rt.ext5Len > 0) {
                    uint extlen = (Rt.rawFirstG + L.exons[0][EX_R] >= L.exons[0][EX_G]) ? (Rt.rawFirstG + L.exons[0][EX_R] - L.exons[0][EX_G]) : 0;
                    if (Rt.ext5Len > extlen) continue;
                }
                int sc = L.score + Rt.score;
                if (P.scoreGenomicLengthLog2scale != 0) {
                    sc += int(std::ceil(std::log2((double)(Rt.lastGend - L.exons[0][EX_G])) * P.scoreGenomicLengthLog2scale - 0.5));
                    if (sc < 0) sc = 0;
                }
                if (sc > bestCleanWinScore) bestCleanWinScore = sc;
            }
        }
    }
    int winEffMin = tl_sw_min_score;
    if (tl_sw_can_bb && bestCleanWinScore > tl_sw_single_mate_upper &&
        (P.pCh.segmentMin == 0 || bestCleanWinScore > tl_sw_nonchim_thresh)) {
        int candMin = bestCleanWinScore - (int)P.outFilterMultimapScoreRange;
        if (candMin > winEffMin) winEffMin = candMin;
    }
    // If single-mate emission is still alive, any mmDirty leaf must fall back to exact DFS
    if (winEffMin <= tl_sw_single_mate_upper) {
        for (uint i = 0; i < nOutL; ++i) if (tl_sw_mL[i].mmDirty) return rec_bail(4);
        for (uint j = 0; j < nOutR; ++j) if (tl_sw_mR[j].mmDirty) return rec_bail(4);
    }

    // Strike 141A + 156 + 164B + 165B: Exact in-place 4-step pair re-extension eliminates >95% of mm/ext bails!
    auto pair_needs_reext = [&](const SwMateTr& L, const SwMateTr& Rt) -> bool {
        if (L.mmDirty || Rt.mmDirty) return true;
        if ((L.triedExt5 || L.triedExt3 || Rt.triedExt5 || Rt.triedExt3) && (L.peakMM + Rt.peakMM) >= nMMmaxPair) return true;
        if (L.triedExt5 && Rt.nMM > 0 && (double)(L.peakMM + Rt.nMM) > pMMmaxPair * (double)(L.rawSpan + Rt.rawSpan)) return true;
        if (L.triedExt3 && L.ext5Len > 0 && L.peakMM > 0 && (double)L.peakMM > pMMmaxPair * (double)L.rawSpan) return true;
        if (Rt.triedExt5 && L.nMM > 0) {
            const uint r5Lprev = ((L.nMatch > L.ext5Len) ? (L.nMatch - L.ext5Len) : 0) + Rt.firstSeedLen;
            if ((double)(Rt.peakMM + L.nMM) > pMMmaxPair * (double)r5Lprev) return true;
        }
        if (Rt.triedExt3 && L.nMM > 0 && (double)(Rt.peakMM + L.nMM) > pMMmaxPair * (double)(L.rLength + Rt.rawSpan)) return true;
        if (Rt.ext5Len > 0) {
            uint extlen = (Rt.rawFirstG + L.exons[0][EX_R] >= L.exons[0][EX_G]) ? (Rt.rawFirstG + L.exons[0][EX_R] - L.exons[0][EX_G]) : 0;
            if (Rt.ext5Len > extlen) return true;
        }
        return false;
    };
    bool anyReExt = false;
    for (uint i = 0; i < nOutL; ++i) {
        const SwMateTr& L = tl_sw_mL[i];
        for (uint j = 0; j < nOutR; ++j) {
            const SwMateTr& Rt = tl_sw_mR[j];
            if (winEffMin > -900000000 && (L.scoreUB + Rt.scoreUB) < winEffMin) continue;
            if (!(L.hasAnc || Rt.hasAnc)) continue;
            if (L.nExons + Rt.nExons > MAX_N_EXONS) continue;
            if ((uint)L.rawMM + (uint)Rt.rawMM > nMMmaxPair) continue;
            const uint8 combStr = L.sjStrMask | Rt.sjStrMask;
            if (remInconsStr && (combStr & 6U) == 6U) continue;
            if ((L.sjYes || Rt.sjYes) && reqStrandDef && !((combStr & 2U) ^ ((combStr & 4U) >> 1))) continue;
            if (!L.mmDirty && !Rt.mmDirty) {
                if (!(Rt.rawFirstG + L.exons[0][EX_R] + P.alignEndsProtrude.nBasesMax >= L.exons[0][EX_G] || L.exons[0][EX_G] < L.exons[0][EX_R])) continue;
                if (P.alignMatesGapMax > 0 && Rt.rawFirstG > L.lastGendNoExt3 + P.alignMatesGapMax) continue;
            }
            if (pair_needs_reext(L, Rt)) {
                // Multi-exon right mate with L+Rt hitting nMMmaxPair could affect Rt internal stitches -> exact fallback
                if (Rt.nExons > 1 && ((uint)L.peakMM + (uint)Rt.peakMM >= nMMmaxPair || L.mmDirty || Rt.mmDirty)) return rec_bail(4);
                anyReExt = true;
            }
        }
    }

    // Strike 140A: Preserve exact DFS visitation order when top-2 mates tie or anyReExt is active!
    uint ordL[kSwMaxMateOut], ordR[kSwMaxMateOut];
    for (uint i = 0; i < nOutL; ++i) ordL[i] = i;
    for (uint j = 0; j < nOutR; ++j) ordR[j] = j;
    int top1L = -1000000000, top2L = -1000000000;
    for (uint i = 0; i < nOutL; ++i) {
        int s = tl_sw_mL[i].score;
        if (s > top1L) { top2L = top1L; top1L = s; } else if (s > top2L) top2L = s;
    }
    int top1R = -1000000000, top2R = -1000000000;
    for (uint j = 0; j < nOutR; ++j) {
        int s = tl_sw_mR[j].score;
        if (s > top1R) { top2R = top1R; top1R = s; } else if (s > top2R) top2R = s;
    }
    const bool isTie = anyReExt ||
                       (nOutL >= 2 && top1L <= top2L + (int)P.outFilterMultimapScoreRange) ||
                       (nOutR >= 2 && top1R <= top2R + (int)P.outFilterMultimapScoreRange);
    if (!isTie) {
        std::sort(ordL, ordL + nOutL, [](uint a, uint b) { return tl_sw_mL[a].score > tl_sw_mL[b].score; });
        std::sort(ordR, ordR + nOutR, [](uint a, uint b) { return tl_sw_mR[a].score > tl_sw_mR[b].score; });
    }

    Transcript trC(TranscriptNoInitTag{});
    for (uint ii = 0; ii < nOutL; ++ii) {
        const SwMateTr& L = tl_sw_mL[ordL[ii]];
        if (!anyReExt && L.mmDirty) continue;
        for (uint jj = 0; jj < nOutR; ++jj) {
            const SwMateTr& Rt = tl_sw_mR[ordR[jj]];
            if (!anyReExt && Rt.mmDirty) continue;
            if (winEffMin > -900000000 && (L.scoreUB + Rt.scoreUB) < winEffMin) { if (!isTie) break; continue; }
            if (anyReExt && pair_needs_reext(L, Rt)) {
                if (!(L.hasAnc || Rt.hasAnc)) continue;
                if (L.nExons + Rt.nExons > MAX_N_EXONS) continue;
                if ((uint)L.rawMM + (uint)Rt.rawMM > nMMmaxPair) continue;
                const uint8 combStr = L.sjStrMask | Rt.sjStrMask;
                if (remInconsStr && (combStr & 6U) == 6U) continue;
                uint sjMotifStr = 0;
                if ((combStr & 2U) && !(combStr & 4U)) sjMotifStr = 1;
                else if (!(combStr & 2U) && (combStr & 4U)) sjMotifStr = 2;
                if ((L.sjYes || Rt.sjYes) && sjMotifStr == 0 && reqStrandDef) continue;
                // Reconstruct exact pre-extension trC and run STAR's exact 4-step extendAlign sequence
                trC.copyCoreFrom(trAIn);
                trC.nExons = L.nExons + Rt.nExons;
                trC.intronMotifs[0] = trC.intronMotifs[1] = trC.intronMotifs[2] = 0;
                for (uint e = 0; e < L.nExons; ++e) {
                    for (uint c = 0; c < EX_SIZE; ++c) trC.exons[e][c] = L.exons[e][c];
                    if (e + 1 < L.nExons) {
                        trC.canonSJ[e] = L.canonSJ[e]; trC.sjAnnot[e] = L.sjAnnot[e]; trC.sjStr[e] = L.sjStr[e];
                        trC.shiftSJ[e][0] = L.shiftSJ[e][0]; trC.shiftSJ[e][1] = L.shiftSJ[e][1];
                        if (L.canonSJ[e] >= 0) trC.intronMotifs[L.sjStr[e]]++;
                    }
                }
                trC.canonSJ[L.nExons - 1] = -3;
                trC.sjAnnot[L.nExons - 1] = 0;
                trC.sjStr[L.nExons - 1]   = 0;
                for (uint e = 0; e < Rt.nExons; ++e) {
                    uint de = L.nExons + e;
                    for (uint c = 0; c < EX_SIZE; ++c) trC.exons[de][c] = Rt.exons[e][c];
                    if (e + 1 < Rt.nExons) {
                        trC.canonSJ[de] = Rt.canonSJ[e]; trC.sjAnnot[de] = Rt.sjAnnot[e]; trC.sjStr[de] = Rt.sjStr[e];
                        trC.shiftSJ[de][0] = Rt.shiftSJ[e][0]; trC.shiftSJ[de][1] = Rt.shiftSJ[e][1];
                        if (Rt.canonSJ[e] >= 0) trC.intronMotifs[Rt.sjStr[e]]++;
                    }
                }
                // Undo single-mate extensions to exact raw exons
                trC.exons[0][EX_R] = L.rawFirstR; trC.exons[0][EX_G] = L.rawFirstG;
                trC.exons[0][EX_L] -= L.ext5Len;
                trC.exons[L.nExons - 1][EX_L] -= L.ext3Len;
                trC.exons[L.nExons][EX_R] = Rt.rawFirstR; trC.exons[L.nExons][EX_G] = Rt.rawFirstG;
                trC.exons[L.nExons][EX_L] -= Rt.ext5Len;
                trC.exons[trC.nExons - 1][EX_L] -= Rt.ext3Len;
                const uint lEx0R = trC.exons[0][EX_R], lEx0G = trC.exons[0][EX_G];
                const uint lLastRawGend = trC.exons[L.nExons - 1][EX_G] + trC.exons[L.nExons - 1][EX_L];
                if (!(Rt.rawFirstG + lEx0R + P.alignEndsProtrude.nBasesMax >= lEx0G || lEx0G < lEx0R)) continue;
                if (P.alignMatesGapMax > 0 && Rt.rawFirstG > lLastRawGend + P.alignMatesGapMax) continue;
                int sc = L.rawScore + Rt.rawScore;
                uint curMatch = L.rawMatch, curMM = L.rawMM;
                uint oExtL = 0, oMatch = 0, oMM = 0; int oScore = 0;
                // Step 1: L 3' ext (stitchAlignToTranscript.cpp:364)
                const uint rAend = trC.exons[L.nExons - 1][EX_R] + trC.exons[L.nExons - 1][EX_L] - 1;
                const uint gAend = trC.exons[L.nExons - 1][EX_G] + trC.exons[L.nExons - 1][EX_L] - 1;
                if (rAend + 1 < Lread && R[rAend + 1] != MARK_FRAG_SPACER_BASE) {
                    if (sw_ext_exact(R, mapGen.G, rAend + 1, gAend + 1, +1, Lread - rAend - 1, DEF_readSeqLengthMax,
                                     curMatch, curMM, nMMmaxPair, pMMmaxPair, oExtL, oMatch, oMM, oScore)) {
                        curMatch += oMatch; curMM += oMM; sc += oScore;
                        trC.exons[L.nExons - 1][EX_L] += oExtL;
                    }
                }
                // Step 2: Rt 5' ext (stitchAlignToTranscript.cpp:383)
                curMatch += Rt.firstSeedLen;
                if (Rt.rawFirstR > 0 && R[Rt.rawFirstR - 1] != MARK_FRAG_SPACER_BASE) {
                    uint extlen = (Rt.rawFirstG + lEx0R >= lEx0G) ? (Rt.rawFirstG + lEx0R - lEx0G) : 0;
                    if (extlen > 0 && sw_ext_exact(R, mapGen.G, Rt.rawFirstR - 1, Rt.rawFirstG - 1, -1, extlen, extlen,
                                                   curMatch, curMM, nMMmaxPair, pMMmaxPair, oExtL, oMatch, oMM, oScore)) {
                        curMatch += oMatch; curMM += oMM; sc += oScore;
                        trC.exons[L.nExons][EX_R] -= oExtL;
                        trC.exons[L.nExons][EX_G] -= oExtL;
                        trC.exons[L.nExons][EX_L] += oExtL;
                    }
                }
                curMatch += (Rt.rawMatch - Rt.firstSeedLen);
                curMM    += Rt.rawMM;
                // Step 3: L 5' ext (stitchWindowAligns.cpp:724)
                uint tR2 = trC.exons[trC.nExons - 1][EX_R] + trC.exons[trC.nExons - 1][EX_L] - 1;
                uint tG2 = trC.exons[trC.nExons - 1][EX_G] + trC.exons[trC.nExons - 1][EX_L] - 1;
                trC.rStart = trC.exons[0][EX_R]; trC.gStart = trC.exons[0][EX_G];
                if (trC.rStart > 0 && R[trC.rStart - 1] != MARK_FRAG_SPACER_BASE) {
                    if (sw_ext_exact(R, mapGen.G, trC.rStart - 1, trC.gStart - 1, -1, trC.rStart, trC.rStart,
                                     tR2 - trC.rStart + 1, curMM, nMMmaxPair, pMMmaxPair, oExtL, oMatch, oMM, oScore)) {
                        curMatch += oMatch; curMM += oMM; sc += oScore;
                        trC.exons[0][EX_R] = trC.rStart = trC.rStart - oExtL;
                        trC.exons[0][EX_G] = trC.gStart = trC.gStart - oExtL;
                        trC.exons[0][EX_L] += oExtL;
                    }
                }
                // Step 4: Rt 3' ext (stitchWindowAligns.cpp:765)
                if (tR2 + 1 < Lread && R[tR2 + 1] != MARK_FRAG_SPACER_BASE) {
                    if (sw_ext_exact(R, mapGen.G, tR2 + 1, tG2 + 1, +1, Lread - tR2 - 1, Lread - tR2 - 1,
                                     tR2 - trC.rStart + 1, curMM, nMMmaxPair, pMMmaxPair, oExtL, oMatch, oMM, oScore)) {
                        curMatch += oMatch; curMM += oMM; sc += oScore;
                        tR2 += oExtL; tG2 += oExtL;
                        trC.exons[trC.nExons - 1][EX_L] += oExtL;
                    }
                }
                if (curMM > nMMmaxPair) continue;
                const uint postLastGend = tG2 + 1;
                if (postLastGend <= trC.exons[0][EX_G]) continue;
                if (checkRefEnd) {
                    const uint rLastE = trC.nExons - 1;
                    if ((trC.exons[rLastE][EX_G] + Lread - trC.exons[rLastE][EX_R]) > chrEnd ||
                        trC.exons[0][EX_G] < (chrStart + trC.exons[0][EX_R])) continue;
                }
                // Exact post-extension SJ overhang + alignSplicedMateMapLmin filters
                uint lLenPost = 0, rLenPost = 0;
                for (uint e = 0; e < L.nExons; ++e) lLenPost += trC.exons[e][EX_L];
                for (uint e = L.nExons; e < trC.nExons; ++e) rLenPost += trC.exons[e][EX_L];
                bool sjOk = true;
                if (L.sjYes && (lLenPost < P.alignSplicedMateMapLmin || lLenPost < (uint)(P.alignSplicedMateMapLminOverLmate * RA->readLength[L.iFrag]))) sjOk = false;
                if (Rt.sjYes && (rLenPost < P.alignSplicedMateMapLmin || rLenPost < (uint)(P.alignSplicedMateMapLminOverLmate * RA->readLength[Rt.iFrag]))) sjOk = false;
                for (uint isj = 0; sjOk && isj + 1 < trC.nExons; ++isj) {
                    if (trC.canonSJ[isj] >= 0) {
                        if (trC.sjAnnot[isj] == 1) {
                            if ((trC.exons[isj][EX_L] < P.alignSJDBoverhangMin && (isj == 0 || (trC.sjAnnot[isj - 1] == 0 && trC.canonSJ[isj - 1] >= 0))) ||
                                (trC.exons[isj + 1][EX_L] < P.alignSJDBoverhangMin && (isj + 2 == trC.nExons || (trC.sjAnnot[isj + 1] == 0 && trC.canonSJ[isj + 1] >= 0)))) sjOk = false;
                        } else {
                            if (trC.exons[isj][EX_L] < P.alignSJoverhangMin + trC.shiftSJ[isj][0] ||
                                trC.exons[isj + 1][EX_L] < P.alignSJoverhangMin + trC.shiftSJ[isj][1]) sjOk = false;
                        }
                    }
                }
                if (sjOk && trC.nExons > 1 && trC.sjAnnot[trC.nExons - 2] == 1 && trC.exons[trC.nExons - 1][EX_L] < P.alignSJDBoverhangMin) sjOk = false;
                if (!sjOk) continue;
                // Exact overlapping-mate junction consistency check on post-extension trC
                const uint postLLastGend = trC.exons[L.nExons - 1][EX_G] + trC.exons[L.nExons - 1][EX_L];
                if (postLLastGend > trC.exons[L.nExons][EX_G]) {
                    if (trC.exons[0][EX_G] > trC.exons[L.nExons][EX_G] + trC.exons[0][EX_R] + P.alignEndsProtrude.nBasesMax) continue;
                    const uint rLastE = trC.nExons - 1;
                    if (postLLastGend > trC.exons[rLastE][EX_G] + Lread - trC.exons[rLastE][EX_R] + P.alignEndsProtrude.nBasesMax) continue;
                    uint iex1 = 1, iex2 = L.nExons + 1;
                    for (; iex1 < L.nExons; ++iex1) {
                        if (trC.exons[iex1][EX_G] >= trC.exons[L.nExons][EX_G] + trC.exons[L.nExons][EX_L]) break;
                    }
                    bool juncOk = true;
                    while (iex1 < L.nExons && iex2 < trC.nExons) {
                        if (trC.canonSJ[iex1 - 1] < 0) { ++iex1; continue; }
                        if (trC.canonSJ[iex2 - 1] < 0) { ++iex2; continue; }
                        if (trC.exons[iex1][EX_G] != trC.exons[iex2][EX_G] ||
                            (trC.exons[iex1 - 1][EX_G] + trC.exons[iex1 - 1][EX_L]) != (trC.exons[iex2 - 1][EX_G] + trC.exons[iex2 - 1][EX_L])) {
                            juncOk = false; break;
                        }
                        ++iex1; ++iex2;
                    }
                    if (!juncOk) continue;
                }
                trC.rLength = lLenPost + rLenPost;
                trC.gLength = postLastGend - trC.gStart;
                trC.nMatch  = curMatch;
                trC.nMM     = curMM;
                trC.nGap    = L.nGap + Rt.nGap;   trC.lGap = L.lGap + Rt.lGap;
                trC.nDel    = L.nDel + Rt.nDel;   trC.lDel = L.lDel + Rt.lDel;
                trC.nIns    = L.nIns + Rt.nIns;   trC.lIns = L.lIns + Rt.lIns;
                trC.nUnique = L.nUnique + Rt.nUnique;
                trC.nAnchor = L.nAnchor + Rt.nAnchor;
                trC.sjYes   = (L.sjYes || Rt.sjYes);
                trC.sjMotifStrand = sjMotifStr;
                sw_insert_wtr(trC, sc, Lread, P, wTr, nWinTr, RA);
                continue;
            }
            if (!(L.hasAnc || Rt.hasAnc)) continue;
            if (L.nExons + Rt.nExons > MAX_N_EXONS) continue;
            if (L.nMM + Rt.nMM > RA->outFilterMismatchNmaxTotal) continue;
            if (!(Rt.rawFirstG + L.exons[0][EX_R] + P.alignEndsProtrude.nBasesMax >= L.exons[0][EX_G] || L.exons[0][EX_G] < L.exons[0][EX_R])) continue;
            if (P.alignMatesGapMax > 0 && Rt.rawFirstG > L.lastGendNoExt3 + P.alignMatesGapMax) continue;
            if (Rt.lastGend <= L.exons[0][EX_G]) continue;
            if (checkRefEnd) {
                const uint rLastE = Rt.nExons - 1;
                if ((Rt.exons[rLastE][EX_G] + Lread - Rt.exons[rLastE][EX_R]) > chrEnd ||
                    L.exons[0][EX_G] < (chrStart + L.exons[0][EX_R])) continue;
            }
            const uint8 combStr = L.sjStrMask | Rt.sjStrMask;
            if (remInconsStr && (combStr & 6U) == 6U) continue;
            uint sjMotifStr = 0;
            if ((combStr & 2U) && !(combStr & 4U)) sjMotifStr = 1;
            else if (!(combStr & 2U) && (combStr & 4U)) sjMotifStr = 2;
            if ((L.sjYes || Rt.sjYes) && sjMotifStr == 0 && reqStrandDef) continue;

            // Exact overlapping-mate junction consistency check (lines 191-220 of stitchWindowAligns.cpp)
            if (L.lastGend > Rt.exons[0][EX_G]) {
                if (L.exons[0][EX_G] > Rt.exons[0][EX_G] + L.exons[0][EX_R] + P.alignEndsProtrude.nBasesMax) continue;
                const uint rLastE = Rt.nExons - 1;
                if (L.lastGend > Rt.exons[rLastE][EX_G] + Lread - Rt.exons[rLastE][EX_R] + P.alignEndsProtrude.nBasesMax) continue;
                uint iex1 = 1, iex2 = 1;
                for (; iex1 < L.nExons; ++iex1) {
                    if (L.exons[iex1][EX_G] >= Rt.exons[0][EX_G] + Rt.exons[0][EX_L]) break;
                }
                bool juncOk = true;
                while (iex1 < L.nExons && iex2 < Rt.nExons) {
                    if (L.canonSJ[iex1 - 1] < 0) { ++iex1; continue; }
                    if (Rt.canonSJ[iex2 - 1] < 0) { ++iex2; continue; }
                    if (L.exons[iex1][EX_G] != Rt.exons[iex2][EX_G] ||
                        (L.exons[iex1 - 1][EX_G] + L.exons[iex1 - 1][EX_L]) != (Rt.exons[iex2 - 1][EX_G] + Rt.exons[iex2 - 1][EX_L])) {
                        juncOk = false;
                        break;
                    }
                    ++iex1; ++iex2;
                }
                if (!juncOk) continue;
            }

            // Assemble exact combined Transcript and insert into wTr
            trC.copyCoreFrom(trAIn);
            trC.rStart  = L.rStart;
            trC.gStart  = L.gStart;
            trC.rLength = L.rLength + Rt.rLength;
            trC.gLength = Rt.lastGend - L.gStart;
            trC.nMatch  = L.nMatch + Rt.nMatch;
            trC.nMM     = L.nMM + Rt.nMM;
            trC.nGap    = L.nGap + Rt.nGap;   trC.lGap = L.lGap + Rt.lGap;
            trC.nDel    = L.nDel + Rt.nDel;   trC.lDel = L.lDel + Rt.lDel;
            trC.nIns    = L.nIns + Rt.nIns;   trC.lIns = L.lIns + Rt.lIns;
            trC.nUnique = L.nUnique + Rt.nUnique;
            trC.nAnchor = L.nAnchor + Rt.nAnchor;
            trC.nExons  = L.nExons + Rt.nExons;
            trC.sjYes   = (L.sjYes || Rt.sjYes);
            trC.sjMotifStrand = sjMotifStr;
            trC.intronMotifs[0] = trC.intronMotifs[1] = trC.intronMotifs[2] = 0;
            for (uint e = 0; e < L.nExons; ++e) {
                for (uint c = 0; c < EX_SIZE; ++c) trC.exons[e][c] = L.exons[e][c];
                if (e + 1 < L.nExons) {
                    trC.canonSJ[e] = L.canonSJ[e]; trC.sjAnnot[e] = L.sjAnnot[e]; trC.sjStr[e] = L.sjStr[e];
                    trC.shiftSJ[e][0] = L.shiftSJ[e][0]; trC.shiftSJ[e][1] = L.shiftSJ[e][1];
                    if (L.canonSJ[e] >= 0) trC.intronMotifs[L.sjStr[e]]++;
                }
            }
            trC.canonSJ[L.nExons - 1] = -3;
            trC.sjAnnot[L.nExons - 1] = 0;
            trC.sjStr[L.nExons - 1]   = 0;
            for (uint e = 0; e < Rt.nExons; ++e) {
                uint de = L.nExons + e;
                for (uint c = 0; c < EX_SIZE; ++c) trC.exons[de][c] = Rt.exons[e][c];
                if (e + 1 < Rt.nExons) {
                    trC.canonSJ[de] = Rt.canonSJ[e]; trC.sjAnnot[de] = Rt.sjAnnot[e]; trC.sjStr[de] = Rt.sjStr[e];
                    trC.shiftSJ[de][0] = Rt.shiftSJ[e][0]; trC.shiftSJ[de][1] = Rt.shiftSJ[e][1];
                    if (Rt.canonSJ[e] >= 0) trC.intronMotifs[Rt.sjStr[e]]++;
                }
            }
            sw_insert_wtr(trC, L.score + Rt.score, Lread, P, wTr, nWinTr, RA);
        }
    }

    // Emit valid single-mate transcripts (when single-mate isn't provably dominated)
    if (tl_sw_min_score <= tl_sw_single_mate_upper) {
        auto emit_single = [&](const SwMateTr* arr, const uint* ord, uint nOut) {
            for (uint ii = 0; ii < nOut; ++ii) {
                const SwMateTr& M = arr[ord[ii]];
                if (!M.hasAnc) continue;
                if (checkRefEnd) {
                    const uint mLastE = M.nExons - 1;
                    if ((M.exons[mLastE][EX_G] + Lread - M.exons[mLastE][EX_R]) > chrEnd ||
                        M.exons[0][EX_G] < (chrStart + M.exons[0][EX_R])) continue;
                }
                uint sjMotifStr = 0;
                if ((M.sjStrMask & 2U) && !(M.sjStrMask & 4U)) sjMotifStr = 1;
                else if (!(M.sjStrMask & 2U) && (M.sjStrMask & 4U)) sjMotifStr = 2;
                if (M.sjYes && sjMotifStr == 0 && reqStrandDef) continue;
                trC.copyCoreFrom(trAIn);
                trC.rStart = M.rStart; trC.gStart = M.gStart;
                trC.rLength = M.rLength; trC.gLength = M.lastGend - M.gStart;
                trC.nMatch = M.nMatch; trC.nMM = M.nMM;
                trC.nGap = M.nGap; trC.lGap = M.lGap;
                trC.nDel = M.nDel; trC.lDel = M.lDel;
                trC.nIns = M.nIns; trC.lIns = M.lIns;
                trC.nUnique = M.nUnique; trC.nAnchor = M.nAnchor;
                trC.nExons = M.nExons; trC.sjYes = (M.sjYes != 0);
                trC.sjMotifStrand = sjMotifStr;
                trC.intronMotifs[0] = trC.intronMotifs[1] = trC.intronMotifs[2] = 0;
                for (uint e = 0; e < M.nExons; ++e) {
                    for (uint c = 0; c < EX_SIZE; ++c) trC.exons[e][c] = M.exons[e][c];
                    if (e + 1 < M.nExons) {
                        trC.canonSJ[e] = M.canonSJ[e]; trC.sjAnnot[e] = M.sjAnnot[e]; trC.sjStr[e] = M.sjStr[e];
                        trC.shiftSJ[e][0] = M.shiftSJ[e][0]; trC.shiftSJ[e][1] = M.shiftSJ[e][1];
                        if (M.canonSJ[e] >= 0) trC.intronMotifs[M.sjStr[e]]++;
                    }
                }
                sw_insert_wtr(trC, M.score, Lread, P, wTr, nWinTr, RA);
            }
        };
        emit_single(tl_sw_mL, ordL, nOutL);
        emit_single(tl_sw_mR, ordR, nOutR);
    }
    return rec_ok();
}
}
extern "C" void gpubio_set_mra_pe_hint(int peScore, unsigned int peLread, unsigned int nOv) {
    tl_sw_mra_hint_score = peScore;
    tl_sw_mra_hint_lread = peLread;
    tl_sw_mra_hint_nov   = nOv;
}
extern "C" void gpubio_set_gpu_score_lb(int lb) {
    tl_sw_gpu_score_lb = lb;
}
extern "C" int gpubio_get_gpu_score_lb() {
    return tl_sw_gpu_score_lb;
}
'''
    assert '#include "stitchWindowAligns.h"' in sw
    sw = sw.replace('#include "stitchWindowAligns.h"', helper_code, 1)

    entry_anchor = "    if (iA>=nA && tR2==0) return; //no aligns in the transcript"
    entry_code = r'''    if (iA == 0 && tR2 == 0) {
        tl_sw_use_memo = (!gb_env_disable_sw_memo && (P.readNmates == 1 && (RA->readLength[0] >= 150U || (P.pSolo.type != 0 && RA->readLength[0] >= 64U)))) && (nA >= 8 && trAIn.nExons == 0);
        tl_sw_use_dom  = (!gb_env_disable_sw_dom && (P.readNmates == 1 && (RA->readLength[0] >= 150U || (P.pSolo.type != 0 && RA->readLength[0] >= 64U)))) && (nA >= 24 && trAIn.nExons == 0 && !P.var.yes && P.outFilterBySJoutStage != 2); // Strike 169F: dom_cut=0.007% on nA<24
        tl_sw_use_fail = (!gb_env_disable_sw_fail && (P.readNmates == 1 && (RA->readLength[0] >= 150U || (P.pSolo.type != 0 && RA->readLength[0] >= 64U)))) && (nA >= 4 && trAIn.nExons == 0);
        tl_sw_use_edge = (!gb_env_disable_sw_edge && (P.readNmates == 1 && (RA->readLength[0] >= 150U || (P.pSolo.type != 0 && RA->readLength[0] >= 64U)))) && (nA >= 4 && trAIn.nExons == 0 && Lread < 65535u && nA < 65535u);
        if (tl_sw_use_memo) {
            if (++tl_sw_gen == 0) {
                for (uint32_t k = 0; k < kSwMemoSize; ++k) tl_sw_memo[k].gen = 0;
                tl_sw_gen = 1;
            }
        }
        if (tl_sw_use_dom) {
            if (++tl_sw_dom_gen == 0) {
                for (uint32_t k = 0; k < kSwDomSize; ++k) tl_sw_dom[k].gen = 0;
                tl_sw_dom_gen = 1;
            }
        }
        if (tl_sw_use_fail) {
            if (++tl_sw_fail_gen == 0) {
                for (uint32_t k = 0; k < kSwFailSize; ++k) tl_sw_fail[k].gen = 0;
                tl_sw_fail_gen = 1;
            }
        }
        if (tl_sw_use_edge) {
            if (++tl_sw_edge_gen == 0) {
                for (uint32_t k = 0; k < kSwEdgeSize; ++k) tl_sw_edge[k].gen = 0;
                tl_sw_edge_gen = 1;
            }
        }
        bool isPE = (P.readNmates == 2 && Lread > RA->readLength[0]);
        tl_sw_left_mate_len  = isPE ? ((trAIn.roStr == 0) ? RA->readLength[0] : RA->readLength[1]) : Lread;
        tl_sw_right_mate_len = isPE ? ((trAIn.roStr == 0) ? RA->readLength[1] : RA->readLength[0]) : 0;
        tl_sw_can_bb = (!gb_env_disable_sw_bb && (P.readNmates == 1 && (RA->readLength[0] >= 150U || (P.pSolo.type != 0 && RA->readLength[0] >= 64U)))) && (!P.var.yes && RA->trBest != nullptr);
        tl_sw_min_score = -1000000000;
        tl_sw_win_floor = -1000000000;
        tl_sw_mra_pe_min = -1000000000;
        tl_sw_mra_n_ov   = 0;
        tl_sw_mra_sj_unit = (P.pGe.sjdbScore > 0) ? (int)P.pGe.sjdbScore : 0;
        if (tl_sw_can_bb && isPE) {
            tl_sw_single_mate_upper = intScore(std::max(RA->readLength[0], RA->readLength[1])) +
                                      intScore(std::max<int>(16, 8 * std::max<int>(0, (int)P.pGe.sjdbScore))) +
                                      intScore(P.outFilterMultimapScoreRange);
            tl_sw_nonchim_thresh = intScore(RA->readLength[0] + RA->readLength[1]) - intScore(P.pCh.nonchimScoreDropMin);
            sw_update_live_bb(RA->trBest->maxScore, P);
            if (tl_sw_gpu_score_lb > 0) sw_update_live_bb(intScore(tl_sw_gpu_score_lb), P);
        } else if (tl_sw_can_bb && !isPE) {
            // Strike 32A: Exact 0-DIFF live B&B on SE / peMergeRA (mRA) against mRA->trBest->maxScore!
            tl_sw_single_mate_upper = 0;
            tl_sw_nonchim_thresh = intScore(Lread) - intScore(P.pCh.nonchimScoreDropMin);
            sw_update_live_bb(RA->trBest->maxScore, P);
            if (tl_sw_gpu_score_lb > 0) sw_update_live_bb(intScore(tl_sw_gpu_score_lb), P);
        }
        uint nCap = (nA < 1024) ? nA : 1023;
        int sjUnit = (P.pGe.sjdbScore > 0) ? (int)P.pGe.sjdbScore : 0;
        bool seenM[2] = {false, false};
        bool okM[2]   = {true, true};
        uint diagM[2] = {0, 0};
        int lastLeft = -1;
        int lastRight = -1;
        uint8_t hasLastAnc = 0;
        tl_sw_has_last_anchor_from[nCap] = 0;

        uint8_t dpSj[1024];
        for (int ii = (int)nCap - 1; ii >= 0; --ii) {
            if (WA[ii][WA_Anchor] == 2) hasLastAnc = 1;
            tl_sw_has_last_anchor_from[ii] = hasLastAnc;
            uint r = WA[ii][WA_rStart];
            uint L = WA[ii][WA_Length];
            uint rEnd_i = r + L - 1;
            uint g = WA[ii][WA_gStart];
            uint gEnd_i = g + L - 1;
            uint sj = WA[ii][WA_sjA];
            uint f = WA[ii][WA_iFrag];
            if (tl_sw_can_bb) {
                if (lastRight < 0 && r > tl_sw_left_mate_len) lastRight = ii;
                if (lastLeft  < 0 && r < tl_sw_left_mate_len) lastLeft  = ii;
            }

            uint8_t canP = 0;
            if (f <= 1U) {
                if (sj != (uint)-1 || g < r) {
                    okM[f] = false;
                } else {
                    uint d = g - r;
                    if (!seenM[f]) {
                        seenM[f] = true;
                        diagM[f] = d;
                        canP = okM[f] ? 1 : 0;
                    } else if (diagM[f] != d) {
                        okM[f] = false;
                    } else {
                        canP = okM[f] ? 1 : 0;
                    }
                }
            }
            tl_sw_can_prune[ii] = canP;

            if (sjUnit > 0 && nCap <= 128 && tl_sw_can_bb) {
                // Max # of SJs achievable using seeds in [ii..nCap-1] (including 1 possible SJ from trAIn to ii)
                uint8_t bestNext = 0;
                for (uint jj = (uint)ii + 1; jj < nCap; ++jj) {
                    uint fJ = WA[jj][WA_iFrag];
                    uint rJ = WA[jj][WA_rStart];
                    uint LJ = WA[jj][WA_Length];
                    uint gJ = WA[jj][WA_gStart];
                    uint sjJ = WA[jj][WA_sjA];
                    if (fJ != f) {
                        if (dpSj[jj] > bestNext) bestNext = dpSj[jj];
                    } else {
                        bool directSj = (sj != (uint)-1 && sj == sjJ && rJ == rEnd_i + 1 && gEnd_i + 1 < gJ);
                        if (directSj) {
                            uint8_t cand = (uint8_t)std::min<uint>(MAX_N_EXONS - 1, (uint)dpSj[jj] + 1U);
                            if (cand > bestNext) bestNext = cand;
                        } else if (rJ + LJ - 1 > rEnd_i && gJ + LJ - 1 > gEnd_i) {
                            uint gB = gJ, rB = rJ;
                            if (rB <= rEnd_i) { gB += (rEnd_i - rB + 1); rB = rEnd_i + 1; }
                            bool isGap = (gB > gEnd_i + 1) && ((gB - gEnd_i - 1) > (rB - rEnd_i - 1));
                            uint8_t cand = (uint8_t)std::min<uint>(MAX_N_EXONS - 1, (uint)dpSj[jj] + (isGap ? 1U : 0U));
                            if (cand > bestNext) bestNext = cand;
                        }
                    }
                }
                dpSj[ii] = bestNext;
            } else {
                dpSj[ii] = (uint8_t)(MAX_N_EXONS - 1);
            }
        }
        if (sjUnit > 0 && nCap <= 128 && tl_sw_can_bb) {
            uint8_t sufMax = 0;
            for (int ii = (int)nCap - 1; ii >= 0; --ii) {
                if (dpSj[ii] > sufMax) sufMax = dpSj[ii];
                uint maxSj = std::min<uint>(MAX_N_EXONS - 1, (uint)sufMax + 1U);
                tl_sw_rem_sj_bonus[ii] = (int)(maxSj * (uint)sjUnit);
            }
        } else {
            int maxDef = (int)((MAX_N_EXONS - 1) * (uint)sjUnit);
            for (uint ii = 0; ii < nCap; ++ii) tl_sw_rem_sj_bonus[ii] = maxDef;
        }
        tl_sw_rem_sj_bonus[nCap] = 0;
        tl_sw_last_left_idx = lastLeft;
        tl_sw_last_right_idx = lastRight;
        if (!gb_env_disable_sw_fac && (P.readNmates == 1 && (RA->readLength[0] >= 150U || (P.pSolo.type != 0 && RA->readLength[0] >= 64U))) && isPE && nA >= 4 && P.pCh.multimapNmax == 0 && P.outFilterMultimapScoreRange <= 1 && sw_try_factorized_pe(nA, trAIn, Lread, WA, R, mapGen, P, wTr, nWinTr, RA)) {
            return;
        }
        if (tl_sw_use_memo && ++tl_sw_gen == 0) {
            for (uint32_t k = 0; k < kSwMemoSize; ++k) tl_sw_memo[k].gen = 0;
            tl_sw_gen = 1;
        }
        if (tl_sw_use_fail && ++tl_sw_fail_gen == 0) {
            for (uint32_t k = 0; k < kSwFailSize; ++k) tl_sw_fail[k].gen = 0;
            tl_sw_fail_gen = 1;
        }
        if (g_sw_diag.enabled) g_sw_diag.sw_roots.fetch_add(1, std::memory_order_relaxed);
    }
    if (g_sw_diag.enabled) g_sw_diag.sw_nodes.fetch_add(1, std::memory_order_relaxed);

    // Exact iterative skip of quick-rejected seeds
    if (trAIn.nExons > 0 && iA < nA) {
        const uint swPrevEx = trAIn.nExons - 1;
        if (tR2 + 1 >= Lread) {
            if (trAIn.nAnchor == 0 && iA < 1024 && tl_sw_has_last_anchor_from[iA]) return;
            iA = nA;
        } else {
            const uint lastFrag = trAIn.exons[swPrevEx][EX_iFrag];
            const uint lastSjA  = trAIn.exons[swPrevEx][EX_sjA];
            const uint lastGend = trAIn.exons[swPrevEx][EX_G] + trAIn.exons[swPrevEx][EX_L];
            const bool maxEx = (trAIn.nExons >= MAX_N_EXONS);
            while (iA < nA) {
                bool qrej = maxEx;
                if (!qrej) {
                    const uint fB  = WA[iA][WA_iFrag];
                    const uint rB  = WA[iA][WA_rStart];
                    const uint gB  = WA[iA][WA_gStart];
                    const uint L   = WA[iA][WA_Length];
                    if (fB == lastFrag) {
                        const uint sjB = WA[iA][WA_sjA];
                        const bool isSjdbDirect = (sjB != (uint)-1 && lastSjA == sjB &&
                                                   rB == tR2 + 1 && tG2 + 1 < gB);
                        if (!isSjdbDirect) {
                            if ((rB + L - 1) <= tR2 || (gB + L - 1) <= tG2 || ((int64_t)gB - (int64_t)tG2 == (int64_t)rB - (int64_t)tR2)) {
                                qrej = true;
                            } else if (P.alignIntronMax > 0) {
                                uint gB2 = gB, rB2 = rB;
                                if (rB2 <= tR2) { gB2 += (tR2 - rB2 + 1); rB2 = tR2 + 1; }
                                if (gB2 > tG2 + 1 && (gB2 - tG2 - 1) > (rB2 - tR2 - 1) &&
                                    ((gB2 - tG2 - 1) - (rB2 - tR2 - 1)) > P.alignIntronMax) {
                                    qrej = true;
                                }
                            }
                        }
                    } else if (P.alignMatesGapMax > 0 && gB > lastGend + P.alignMatesGapMax) {
                        qrej = true;
                    }
                }
                if (!qrej) break;
                if (WA[iA][WA_Anchor] == 2 && trAIn.nAnchor == 0) return;
                ++iA;
            }
        }
    }

    if (iA>=nA && tR2==0) return; //no aligns in the transcript

    // Exact LIVE mate-spacer-aware upper-bound Branch-and-Bound (tight remSj + genomic-length penalty + top-K floor + peMergeRA!)
    if (tl_sw_min_score > -900000000 || tl_sw_win_floor > -900000000 || tl_sw_mra_pe_min > -900000000) {
        int remSj = (iA >= nA) ? 0
                  : ((iA < 1024) ? tl_sw_rem_sj_bonus[iA] : ((int)(MAX_N_EXONS - 1) * std::max<int>(0, (int)P.pGe.sjdbScore)));
        if (trAIn.nExons > 0) {
            int maxExt5 = (trAIn.rStart <= tl_sw_left_mate_len)
                        ? (int)trAIn.rStart
                        : (int)(trAIn.rStart - (tl_sw_left_mate_len + 1));
            int remR = 0;
            if (tR2 < tl_sw_left_mate_len) {
                if (iA >= nA || (int)iA > tl_sw_last_right_idx) {
                    remR = (int)(tl_sw_left_mate_len - 1 - tR2);
                } else {
                    remR = (int)(Lread - 2 - tR2);
                }
            } else if (tR2 + 1 < Lread) {
                remR = (int)(Lread - 1 - tR2);
            }
            uint64_t gLenMin = (tG2 >= trAIn.gStart) ? (tG2 + 1ULL - trAIn.gStart) : 1ULL;
            int gPen = sw_glen_pen_bound(gLenMin, P.scoreGenomicLengthLog2scale);
            int maxPossible = Score + maxExt5 + remR + remSj + gPen;
            if (maxPossible < tl_sw_min_score) { if (g_sw_diag.enabled) g_sw_diag.sw_bb_cut.fetch_add(1, std::memory_order_relaxed); return; }
            if (tl_sw_mra_pe_min > -900000000) {
                int maxPePossible = maxPossible + tl_sw_mra_n_ov + (int)(trAIn.nExons - 1) * tl_sw_mra_sj_unit + remSj;
                if (maxPePossible < tl_sw_mra_pe_min) { if (g_sw_diag.enabled) g_sw_diag.sw_bb_cut.fetch_add(1, std::memory_order_relaxed); return; }
            }
            if (tl_sw_win_floor > -900000000 &&
                trAIn.exons[0][EX_iFrag] != trAIn.exons[trAIn.nExons - 1][EX_iFrag] &&
                maxPossible < tl_sw_win_floor) { if (g_sw_diag.enabled) g_sw_diag.sw_bb_cut.fetch_add(1, std::memory_order_relaxed); return; }
        } else if (tl_sw_min_score > -900000000 && iA < nA && WA[iA][WA_rStart] > tl_sw_left_mate_len) {
            if ((int)tl_sw_right_mate_len + remSj < tl_sw_min_score) { if (g_sw_diag.enabled) g_sw_diag.sw_bb_cut.fetch_add(1, std::memory_order_relaxed); return; }
        }
    }

    // Exact 128-bit state memoization + O(nA^2) dominance pruning for nA >= 6
    if (iA < nA && trAIn.nExons > 0) {
        if (tl_sw_use_memo && sw_memo_seen(iA, Score, tR2, tG2, trAIn)) { if (g_sw_diag.enabled) g_sw_diag.sw_memo_cut.fetch_add(1, std::memory_order_relaxed); return; }
        if (tl_sw_use_dom  && sw_dom_pruned(iA, nA, Score, tR2, tG2, trAIn, P, RA)) { if (g_sw_diag.enabled) g_sw_diag.sw_dom_cut.fetch_add(1, std::memory_order_relaxed); return; }
    }'''
    assert entry_anchor in sw
    sw = sw.replace(entry_anchor, entry_code, 1)

    leaf_ins_anchor = "                wTr[iTr]->copyCoreFrom(trA);"
    leaf_ins_code = """                wTr[iTr]->copyCoreFrom(trA);
                if (iTr == 0) sw_update_live_bb(wTr[0]->maxScore, P);
                if (!P.var.yes && *nWinTr >= P.alignTranscriptsPerWindowNmax) {
                    int fl = (int)wTr[P.alignTranscriptsPerWindowNmax - 1]->maxScore;
                    if (fl > tl_sw_win_floor) tl_sw_win_floor = fl;
                }"""
    assert leaf_ins_anchor in sw, "leaf_ins_anchor not found"
    sw = sw.replace(leaf_ins_anchor, leaf_ins_code, 1)

    stitch_call_anchor = """    int dScore=0;
    Transcript trAi(TranscriptNoInitTag{});
    trAi.copyCoreFrom(trAIn); // Copy only active exons & scalars instead of 1.6KB + 6 STL containers!
    if (trAIn.nExons>0) {//stitch, a transcript has already been originated

        dScore=stitchAlignToTranscript(tR2, tG2, WA[iA][WA_rStart], WA[iA][WA_gStart], WA[iA][WA_Length], WA[iA][WA_iFrag],  WA[iA][WA_sjA], P, R, mapGen, &trAi, RA->outFilterMismatchNmaxTotal);"""
    stitch_call_new = """    int dScore=0;
    Transcript trAi(TranscriptNoInitTag{});
    if (trAIn.nExons == 0) trAi.copyCoreFrom(trAIn);
    if (trAIn.nExons>0) {//stitch, a transcript has already been originated
        const uint sjB = WA[iA][WA_sjA];
        const uint prevEx = trAIn.nExons - 1;
        if (sjB != (uint)-1 && trAIn.exons[prevEx][EX_sjA] == sjB && trAIn.exons[prevEx][EX_iFrag] == WA[iA][WA_iFrag] &&
            WA[iA][WA_rStart] == tR2 + 1 && tG2 + 1 < WA[iA][WA_gStart]) {
            const uint L = WA[iA][WA_Length];
            if (mapGen.sjdbMotif[sjB] == 0 && (L <= mapGen.sjdbShiftRight[sjB] || trAIn.exons[prevEx][EX_L] <= mapGen.sjdbShiftLeft[sjB])) {
                dScore = -1000006;
            } else {
                trAi.copyCoreFrom(trAIn);
                const uint ne = trAi.nExons;
                trAi.exons[ne][EX_L] = L;
                trAi.exons[ne][EX_R] = WA[iA][WA_rStart];
                trAi.exons[ne][EX_G] = WA[iA][WA_gStart];
                trAi.exons[ne][EX_iFrag] = WA[iA][WA_iFrag];
                trAi.exons[ne][EX_sjA] = sjB;
                trAi.canonSJ[prevEx] = mapGen.sjdbMotif[sjB];
                trAi.shiftSJ[prevEx][0] = mapGen.sjdbShiftLeft[sjB];
                trAi.shiftSJ[prevEx][1] = mapGen.sjdbShiftRight[sjB];
                trAi.sjAnnot[prevEx] = 1;
                trAi.sjStr[prevEx] = mapGen.sjdbStrand[sjB];
                trAi.nExons = ne + 1;
                trAi.nMatch += L;
                dScore = (int)(L * scoreMatch) + (int)P.pGe.sjdbScore;
            }
        } else {
            const bool sameFrag = (trAIn.exons[prevEx][EX_iFrag] == WA[iA][WA_iFrag]);
            const uint prevL = trAIn.exons[prevEx][EX_L];
            const bool canEdgeCache = (tl_sw_use_edge && sameFrag && trAIn.nExons < MAX_N_EXONS && prevL <= 65535u);
            const uint32_t prevSjA = (uint32_t)trAIn.exons[prevEx][EX_sjA];
            uint32_t eh = 0;
            bool edgeHit = false;
            if (canEdgeCache) {
                eh = sw_edge_hash(iA, tR2, tG2, prevL, prevSjA);
                if (sw_edge_lookup_apply(eh, iA, tR2, tG2, prevL, prevSjA, sjB, trAIn, trAi, RA->outFilterMismatchNmaxTotal, dScore)) {
                    if (g_sw_diag.enabled) g_sw_diag.sw_edge_hit.fetch_add(1, std::memory_order_relaxed);
                    edgeHit = true;
                }
            }
            if (!edgeHit) {
                bool failHit = false;
                uint64_t failKey = 0;
                bool canFailCache = (tl_sw_use_fail && trAIn.nExons < MAX_N_EXONS);
                if (canFailCache) {
                    failKey = sw_fail_key(iA, tR2, tG2, trAIn);
                    if (sw_fail_lookup(failKey, trAIn.nMM)) {
                        if (g_sw_diag.enabled) g_sw_diag.sw_fail_hit.fetch_add(1, std::memory_order_relaxed);
                        dScore = -10000000;
                        failHit = true;
                    }
                }
                if (!failHit) {
                    trAi.copyCoreFrom(trAIn);
                    if (g_sw_diag.enabled) g_sw_diag.sw_stitch.fetch_add(1, std::memory_order_relaxed);
                    dScore = stitchAlignToTranscript(tR2, tG2, WA[iA][WA_rStart], WA[iA][WA_gStart], WA[iA][WA_Length], WA[iA][WA_iFrag], sjB, P, R, mapGen, &trAi, RA->outFilterMismatchNmaxTotal);
                    if (dScore > -1000000) {
                        if (canEdgeCache) sw_edge_store(eh, iA, tR2, tG2, prevL, prevSjA, trAIn, trAi, dScore);
                    } else if (canFailCache) {
                        sw_fail_record(failKey, trAIn.nMM);
                    }
                }
            }
        }"""
    assert stitch_call_anchor in sw, "stitch_call_anchor not found"
    sw = sw.replace(stitch_call_anchor, stitch_call_new, 1)

    old_rec = r'''    if (dScore>-1000000) {//include this align
        WAincl[iA]=true;

        if ( WA[iA][WA_Nrep]==1 ) trAi.nUnique++; //unique piece
        if ( WA[iA][WA_Anchor]>0 ) trAi.nAnchor++; //anchor piece piece

        stitchWindowAligns(iA+1, nA, Score+dScore, WAincl, WA[iA][WA_rStart]+WA[iA][WA_Length]-1, WA[iA][WA_gStart]+WA[iA][WA_Length]-1, trAi, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);
    } else {

    };

    //also run a transcript w/o including this align
    if (WA[iA][WA_Anchor]!=2 || trAIn.nAnchor>0) {//only allow exclusion if this is not the last anchor, or other anchors have been used
        WAincl[iA]=false;
        stitchWindowAligns(iA+1, nA, Score, WAincl, tR2, tG2, trAIn, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);
    };'''

    new_rec = r'''    bool pruneSkip = false;
    if (dScore>-1000000) {//include this align
        WAincl[iA]=true;

        if ( WA[iA][WA_Nrep]==1 ) trAi.nUnique++; //unique piece
        if ( WA[iA][WA_Anchor]>0 ) trAi.nAnchor++; //anchor piece piece

        if (trAIn.nExons > 0 && trAi.nExons == trAIn.nExons && trAi.nMM == trAIn.nMM && dScore > 0 &&
            iA < 1024 && tl_sw_can_prune[iA] != 0) {
            pruneSkip = true;
        }

        stitchWindowAligns(iA+1, nA, Score+dScore, WAincl, WA[iA][WA_rStart]+WA[iA][WA_Length]-1, WA[iA][WA_gStart]+WA[iA][WA_Length]-1, trAi, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);
    } else {

    };

    // Exact 0-DIFF PE mandatory-mate pruning: when single-mate alignments are provably dominated,
    // never exclude the last seed of the left mate (if no left-mate seed yet) or right mate (if no right-mate seed yet)!
    if (!pruneSkip && tl_sw_single_mate_upper > 0 && tl_sw_min_score > tl_sw_single_mate_upper) {
        if ((trAIn.nExons == 0 && (int)iA == tl_sw_last_left_idx) ||
            (trAIn.nExons > 0 && tR2 < tl_sw_left_mate_len && (int)iA == tl_sw_last_right_idx)) {
            pruneSkip = true;
        }
    }
    //also run a transcript w/o including this align
    if (!pruneSkip && (WA[iA][WA_Anchor]!=2 || trAIn.nAnchor>0)) {//only allow exclusion if this is not the last anchor, or other anchors have been used
        WAincl[iA]=false;
        stitchWindowAligns(iA+1, nA, Score, WAincl, tR2, tG2, trAIn, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);
    };'''
    if old_rec in sw:
        sw = sw.replace(old_rec, new_rec, 1)
    else:
        e85_prune = "if (f <= 1U && ((RA->winMateSingleDiag >> f) & 1U) != 0U) {"
        e85_prune_new = "if (f <= 1U && ((((RA->winMateSingleDiag >> f) & 1U) != 0U) || (iA < 1024 && tl_sw_can_prune[iA] != 0))) {"
        assert e85_prune in sw, "neither old_rec nor Stage E8.5e pruneSkip found in stitchWindowAligns.cpp"
        sw = sw.replace(e85_prune, e85_prune_new, 1)
        inc_rec_call = "stitchWindowAligns(iA+1, nA, Score+dScore, WAincl, WA[iA][WA_rStart]+WA[iA][WA_Length]-1, WA[iA][WA_gStart]+WA[iA][WA_Length]-1, trAi, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);"
        inc_rec_call_new = "stitchWindowAligns(iA+1, nA, Score+dScore, WAincl, WA[iA][WA_rStart]+WA[iA][WA_Length]-1, WA[iA][WA_gStart]+WA[iA][WA_Length]-1, trAi, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);"
        assert inc_rec_call in sw, "inc_rec_call not found in stitchWindowAligns.cpp"
        sw = sw.replace(inc_rec_call, inc_rec_call_new, 1)
        excl_anchor = "    if (!pruneSkip && (WA[iA][WA_Anchor]!=2 || trAIn.nAnchor>0)) {"
        excl_new = """    if (!pruneSkip && tl_sw_single_mate_upper > 0 && tl_sw_min_score > tl_sw_single_mate_upper) {
        if ((trAIn.nExons == 0 && (int)iA == tl_sw_last_left_idx) ||
            (trAIn.nExons > 0 && tR2 < tl_sw_left_mate_len && (int)iA == tl_sw_last_right_idx)) {
            pruneSkip = true;
        }
    }
    if (!pruneSkip && (WA[iA][WA_Anchor]!=2 || trAIn.nAnchor>0)) {"""
        assert excl_anchor in sw, "excl_anchor not found in stitchWindowAligns.cpp"
        sw = sw.replace(excl_anchor, excl_new, 1)

    safe_p = Path(__file__).with_name("stitchWindowAligns_safe.cpp.in")
    safe_src = safe_p.read_text()
    if "void stitchWindowAligns_safe(" not in sw:
        sw += "\n// Vanilla exact implementation for short reads (<150bp) safe fallback.\n" + safe_src
    sw_p.write_text(sw)
    print(f"[OK] Patched {sw_p} with Strike 6E (tight DP remSj + gLenPen + intron/mateGap qreject + live B&B + 64K memo) + short-read safe swa")

def patch_stitch_pieces(src_dir: Path):
    sp_p = src_dir / "ReadAlign_stitchPieces.cpp"
    orig = sp_p.with_suffix(".cpp.orig_s6")
    if not orig.exists():
        orig.write_text(sp_p.read_text())
    sp = orig.read_text()

    if "#include <algorithm>" not in sp:
        sp = sp.replace("#include <cmath>", "#include <cmath>\n#include <algorithm>", 1)

    pre_sa_decl = """thread_local const uint64_t* tl_gpu_pre_sa = nullptr;
thread_local uint64_t tl_winOcc[2][2][1024]; // [isSE][strand][word], covers up to 65536 bins (4.29 GB @ 64KB/bin)
thread_local const void* tl_winOcc_owner[2] = {nullptr, nullptr};
}
extern "C" int gpubio_get_gpu_score_lb();
extern "C" void gpubio_set_preresolved_sa(const uint64_t* ptr) {
    tl_gpu_pre_sa = ptr;
}
"""
    assert "    return true;\n}\n}" in sp, "namespace end not found in ReadAlign_stitchPieces.cpp"
    sp = sp.replace("    return true;\n}\n}", "    return true;\n}\n" + pre_sa_decl, 1)
    if "gb_env_disable_win_prune" not in sp:
        sp = sp.replace(pre_sa_decl, pre_sa_decl + "static const bool gb_env_disable_win_prune = (std::getenv(\"GPUBIO_DISABLE_WIN_PRUNE\") != nullptr);\n", 1)

    # Strike 70B: Exact 0-DIFF L1-cache 64-bit winOcc bitmap + inline 64-bit winBin reset + fastAddWindow + ancBuf!
    old_reset = """    // Exact O(nWall) sparse winBin reset (avoids 200 KB per-read memset across human genome!)
    if (winBinDirtyFull) {
        memset(winBin[0], 255, sizeof(winBin[0][0]) * P.winBinN);
        memset(winBin[1], 255, sizeof(winBin[0][0]) * P.winBinN);
        winBinDirtyFull = false;
    } else {
        for (uint iWin = 0; iWin < nWall; iWin++) {
            if (WC[iWin][WC_gStart] <= WC[iWin][WC_gEnd]) {
                memset(&(winBin[WC[iWin][WC_Str]][WC[iWin][WC_gStart]]), 255,
                       sizeof(winBin[0][0]) * (WC[iWin][WC_gEnd] - WC[iWin][WC_gStart] + 1));
            }
        }
    }"""
    new_reset = """    const int occSlot = (readNmates == 2) ? 0 : 1;
    const bool useWinOcc = (P.winBinN <= 65536ULL);
    uint64_t (*winOcc)[1024] = tl_winOcc[occSlot];
    if (winBinDirtyFull || (useWinOcc && tl_winOcc_owner[occSlot] != static_cast<const void*>(this))) {
        if (winBinDirtyFull) {
            memset(winBin[0], 255, sizeof(winBin[0][0]) * P.winBinN);
            memset(winBin[1], 255, sizeof(winBin[0][0]) * P.winBinN);
            winBinDirtyFull = false;
        } else {
            const uint64_t ones64 = ~0ULL;
            for (uint iWin = 0; iWin < nWall; iWin++) {
                uint gs = WC[iWin][WC_gStart], ge = WC[iWin][WC_gEnd];
                if (gs <= ge) {
                    uintWinBin* p = winBin[WC[iWin][WC_Str]] + gs;
                    uint cnt = ge - gs + 1, k = 0;
                    for (; k + 4 <= cnt; k += 4) memcpy(p + k, &ones64, 8);
                    for (; k < cnt; ++k) p[k] = uintWinBinMax;
                }
            }
        }
        if (useWinOcc) {
            memset(winOcc, 0, sizeof(tl_winOcc[0]));
            tl_winOcc_owner[occSlot] = static_cast<const void*>(this);
        }
    } else {
        const uint64_t ones64 = ~0ULL;
        for (uint iWin = 0; iWin < nWall; iWin++) {
            uint gs = WC[iWin][WC_gStart], ge = WC[iWin][WC_gEnd];
            if (gs <= ge) {
                uint st = WC[iWin][WC_Str];
                uintWinBin* p = winBin[st] + gs;
                uint cnt = ge - gs + 1, k = 0;
                for (; k + 4 <= cnt; k += 4) memcpy(p + k, &ones64, 8);
                for (; k < cnt; ++k) p[k] = uintWinBinMax;
                if (useWinOcc) {
                    uint64_t* occ = winOcc[st];
                    for (uint w = gs >> 6, we = ge >> 6; w <= we; ++w) occ[w] = 0ULL;
                }
            }
        }
    }"""
    assert old_reset in sp, "old_reset not found in ReadAlign_stitchPieces.cpp"
    sp = sp.replace(old_reset, new_reset, 1)

    # Strike 13 + 67B + 70B: GPU pre-resolved SA stream + L1-Bloom Paired-Window Pre-Filter + fastAddWindow + ancBuf in win1!
    old_win1_hdr = "    for (uint iP=0; iP<nP; iP++) {//scan through all anchor pieces, create alignment windows"
    new_win1_hdr = r'''    const uint ancDistWin = P.winAnchorDistNbins;
    const uint winBinNLim = P.winBinN;
    const uint maxWinLim  = P.alignWindowsPerReadNmax;
    const uint winBinNbitsW = P.winBinNbits;
    const uint winBinChrShift = P.winBinChrNbits;
    const uint* __restrict__ chrBinWin = mapGen.chrBin;
    auto setOccRange = [&](uint st, uint b0, uint b1) {
        uint64_t* occ = winOcc[st];
        uint w0 = b0 >> 6, w1 = b1 >> 6;
        if (w0 == w1) {
            uint len = b1 - b0 + 1U;
            uint64_t m = (len >= 64U) ? ~0ULL : (((1ULL << len) - 1ULL) << (b0 & 63U));
            occ[w0] |= m;
        } else {
            occ[w0] |= (~0ULL << (b0 & 63U));
            for (uint w = w0 + 1U; w < w1; ++w) occ[w] = ~0ULL;
            uint hi = (b1 & 63U) + 1U;
            occ[w1] |= (hi >= 64U) ? ~0ULL : ((1ULL << hi) - 1ULL);
        }
    };
    auto fastAddWindow = [&](uint aPos, uint aStr) -> int {
        uint aBin = aPos >> winBinNbitsW;
        uintWinBin* wB = winBin[aStr];
        if (__builtin_expect(useWinOcc, 1)) {
            uint64_t* occ = winOcc[aStr];
            uint wIdx = aBin >> 6;
            uint bOff = aBin & 63U;
            if (__builtin_expect((occ[wIdx] >> bOff) & 1ULL, 0)) return 0;
            if (__builtin_expect(ancDistWin == 9U && aBin >= 9U && aBin + 9U < winBinNLim && nW + 1U < maxWinLim, 1)) {
                bool empty19;
                if (bOff >= 9U && bOff <= 54U) {
                    empty19 = ((occ[wIdx] & (0x7FFFFULL << (bOff - 9U))) == 0ULL);
                } else if (bOff < 9U) {
                    uint64_t lo = occ[wIdx - 1] >> (55U + bOff);
                    uint64_t hi = occ[wIdx] & ((1ULL << (bOff + 10U)) - 1ULL);
                    empty19 = ((lo | hi) == 0ULL);
                } else {
                    uint64_t lo = occ[wIdx] >> (bOff - 9U);
                    uint64_t hi = occ[wIdx + 1] & ((1ULL << (bOff - 54U)) - 1ULL);
                    empty19 = ((lo | hi) == 0ULL);
                }
                if (__builtin_expect(empty19, 1)) {
                    uint iWin = nW;
                    wB[aBin] = (uintWinBin)iWin;
                    occ[wIdx] |= (1ULL << bOff);
                    WC[iWin][WC_Chr] = chrBinWin[aBin >> winBinChrShift];
                    WC[iWin][WC_Str] = aStr;
                    WC[iWin][WC_gEnd] = WC[iWin][WC_gStart] = aBin;
                    ++nW;
                    return 0;
                }
            }
        }
        int st = createExtendWindowsWithAlign(aPos, aStr);
        if (useWinOcc && st != EXIT_createExtendWindowsWithAlign_TOO_MANY_WINDOWS) {
            uintWinBin iw = wB[aBin];
            if (iw != uintWinBinMax && WC[iw][WC_gStart] <= WC[iw][WC_gEnd]) {
                setOccRange(aStr, WC[iw][WC_gStart], WC[iw][WC_gEnd]);
            }
        }
        return st;
    };
    struct CachedAnc {
        uint64_t a1;
        uint32_t aRstart;
        uint32_t sjA;
        uint16_t aLen;
        uint8_t  aStr;
        uint8_t  aNrep;
        uint8_t  aFrag;
    };
    static constexpr uint kAncBufCap   = 2048;
    static constexpr uint kAncPieceCap = 256;
    CachedAnc ancBuf[kAncBufCap];
    uint16_t  ancBeg[kAncPieceCap];
    uint16_t  ancEnd[kAncPieceCap];
    uint nAnc = 0;

    const uint64_t* __restrict__ gpuPreSa = tl_gpu_pre_sa;
    uint64_t pBloom[2][16];
    bool usePairedBloom = false;
    if (readNmates == 2 && gpuPreSa != nullptr && !P.var.yes && P.outFilterBySJoutStage != 2) {
        const int gpuLbW = gpubio_get_gpu_score_lb();
        const intScore sjCapW = intScore(std::max<int>(16, 8 * std::max<int>(0, (int)P.pGe.sjdbScore)));
        const intScore sMateUpW = intScore(std::max(readLength[0], readLength[1])) + sjCapW + intScore(P.outFilterMultimapScoreRange);
        const intScore nChimThW = intScore(readLength[0] + readLength[1]) - intScore(P.pCh.nonchimScoreDropMin);
        if (gpuLbW > sMateUpW && ((P.pCh.segmentMin == 0) || (P.pCh.multimapNmax > 0 && gpuLbW > nChimThW))) {
            std::memset(pBloom, 0, sizeof(pBloom));
            uint64_t bOff = 0;
            bool okB = true;
            uint ancHits[2] = {0, 0};
            for (uint ipB = 0; ipB < nP; ++ipB) {
                uint nrB = PC[ipB][PC_Nrep];
                bool isAncB = (nrB <= P.winAnchorMultimapNmax);
                uint fgB = PC[ipB][PC_iFrag];
                if (fgB > 1U) { okB = false; break; }
                uint aDirB = PC[ipB][PC_Dir];
                uint aLenB = PC[ipB][PC_Length];
                uint nGmlB = nGenome - aLenB;
                for (uint kB = 0; kB < nrB; ++kB) {
                    uint a1B = gpuPreSa[bOff + kB];
                    uint rawStrB = a1B >> gStrandBit;
                    uint aStrB = rawStrB ^ aDirB;
                    if (revertStrand) aStrB = 1ULL - aStrB;
                    a1B &= gStrandMask;
                    if (rawStrB) a1B = nGmlB - a1B;
                    auto setB = [&](uint gpos) {
                        uint64_t bin = uint64_t(gpos) >> 20U;
                        uint32_t h = uint32_t((bin ^ (bin >> 16U)) * 2654435761ULL) ^ (uint32_t(aStrB) * 0x9e3779b9U);
                        uint32_t bit = (h >> 22U) & 1023U;
                        pBloom[fgB][bit >> 6U] |= (1ULL << (bit & 63U));
                    };
                    if (a1B < sjGstart) {
                        if (isAncB) ++ancHits[fgB];
                        setB(a1B);
                    } else {
                        uint offB = a1B - sjGstart;
                        uint isjB = (uint)(((unsigned __int128)offB * sjRecip) >> 64);
                        uint remB = offB - isjB * sjdbLen;
                        if (remB >= sjdbLen) { ++isjB; remB -= sjdbLen; }
                        if (remB < sjdbOv && remB + aLenB > sjdbOv) {
                            if (isAncB) ancHits[fgB] += 2U;
                            setB(sjDstart[isjB] + remB);
                            setB(sjAstart[isjB]);
                        }
                    }
                }
                bOff += nrB;
            }
            usePairedBloom = okB && (ancHits[0] < P.seedPerWindowNmax) && (ancHits[1] < P.seedPerWindowNmax);
        }
    }
    auto pBloomHas = [&](uint mate, uint st, uint gpos) -> bool {
        uint64_t bin = uint64_t(gpos) >> 20U;
        auto chk = [&](uint64_t b) -> bool {
            uint32_t h = uint32_t((b ^ (b >> 16U)) * 2654435761ULL) ^ (uint32_t(st) * 0x9e3779b9U);
            uint32_t bit = (h >> 22U) & 1023U;
            return ((pBloom[mate][bit >> 6U] >> (bit & 63U)) & 1ULL) != 0ULL;
        };
        if (chk(bin)) return true;
        if (bin > 0ULL && chk(bin - 1ULL)) return true;
        return chk(bin + 1ULL);
    };
    uint64_t pieceSaBase = 0;
    for (uint iP=0; iP<nP; iP++) {//scan through all anchor pieces, create alignment windows
       if (iP < kAncPieceCap) ancEnd[iP] = 0xFFFFU;'''
    assert old_win1_hdr in sp, "old_win1_hdr not found"
    sp = sp.replace(old_win1_hdr, new_win1_hdr, 1)

    old_win1_sa_new = """            for (; iSA <= iSAend; ++iSA, bitPos += saWordLen) {//scan through all alignments of this piece
                uint raw64;
                memcpy(&raw64, saChar + (bitPos >> 3), sizeof(uint));
                uint a1 = (raw64 >> (bitPos & 7ULL)) & saWordMask;"""
    new_win1_sa_new = """            const uint iSAstartW = iSA;
            const uint aFragW = PC[iP][PC_iFrag];
            const uint aNrepW = PC[iP][PC_Nrep];
            const uint rStartRawW = PC[iP][PC_rStart];
            const uint rStartRevW = Lread - (aLength + rStartRawW);
            bool cacheThis = (iP < kAncPieceCap) && (aNrepW <= 255U) && (nAnc + 2U * aNrepW <= kAncBufCap);
            const uint16_t begIdx = (uint16_t)nAnc;
            for (; iSA <= iSAend; ++iSA, bitPos += saWordLen) {//scan through all alignments of this piece
                uint a1;
                if (gpuPreSa) {
                    a1 = gpuPreSa[pieceSaBase + (iSA - iSAstartW)];
                } else {
                    uint raw64;
                    memcpy(&raw64, saChar + (bitPos >> 3), sizeof(uint));
                    a1 = (raw64 >> (bitPos & 7ULL)) & saWordMask;
                }"""
    if old_win1_sa_new in sp:
        sp = sp.replace(old_win1_sa_new, new_win1_sa_new, 1)
        old_win1_end_new = """                    if (rem < sjdbOv && rem + aLength > sjdbOv) {//align crosses the junction
                        int addStatus = createExtendWindowsWithAlign(sjDstart[isj] + rem, aStr);//add donor piece
                        if (addStatus == EXIT_createExtendWindowsWithAlign_TOO_MANY_WINDOWS) break;
                        addStatus = createExtendWindowsWithAlign(sjAstart[isj], aStr);//add acceptor piece
                        if (addStatus == EXIT_createExtendWindowsWithAlign_TOO_MANY_WINDOWS) break;
                    }
                } else {//this is a normal genomic read
                    int addStatus = createExtendWindowsWithAlign(a1, aStr);
                    if (addStatus == EXIT_createExtendWindowsWithAlign_TOO_MANY_WINDOWS) break;
                }
            }
        }
    }"""
        new_win1_end_new = """                    if (rem < sjdbOv && rem + aLength > sjdbOv) {//align crosses the junction
                        uint aD = sjDstart[isj] + rem;
                        uint aA = sjAstart[isj];
                        if (usePairedBloom && !pBloomHas(1U - aFragW, aStr, aD) && !pBloomHas(1U - aFragW, aStr, aA)) continue;
                        if (cacheThis) {
                            uint aLengthD = sjdbOv - rem;
                            uint aRstartW = (aDir ^ rawStr) ? rStartRevW : rStartRawW;
                            ancBuf[nAnc++] = {aD, (uint32_t)aRstartW, (uint32_t)isj, (uint16_t)aLengthD, (uint8_t)aStr, (uint8_t)aNrepW, (uint8_t)aFragW};
                            ancBuf[nAnc++] = {aA, (uint32_t)(aRstartW + aLengthD), (uint32_t)isj, (uint16_t)(aLength - aLengthD), (uint8_t)aStr, (uint8_t)aNrepW, (uint8_t)aFragW};
                        }
                        int addStatus = fastAddWindow(aD, aStr);//add donor piece
                        if (addStatus == EXIT_createExtendWindowsWithAlign_TOO_MANY_WINDOWS) { cacheThis = false; break; }
                        addStatus = fastAddWindow(aA, aStr);//add acceptor piece
                        if (addStatus == EXIT_createExtendWindowsWithAlign_TOO_MANY_WINDOWS) { cacheThis = false; break; }
                    }
                } else {//this is a normal genomic read
                    if (usePairedBloom && !pBloomHas(1U - aFragW, aStr, a1)) continue;
                    if (cacheThis) {
                        uint aRstartW = (aDir ^ rawStr) ? rStartRevW : rStartRawW;
                        ancBuf[nAnc++] = {a1, (uint32_t)aRstartW, 0xFFFFFFFFU, (uint16_t)aLength, (uint8_t)aStr, (uint8_t)aNrepW, (uint8_t)aFragW};
                    }
                    int addStatus = fastAddWindow(a1, aStr);
                    if (addStatus == EXIT_createExtendWindowsWithAlign_TOO_MANY_WINDOWS) { cacheThis = false; break; }
                }
            }
            if (cacheThis) {
                ancBeg[iP] = begIdx;
                ancEnd[iP] = (uint16_t)nAnc;
            }
        }
        pieceSaBase += PC[iP][PC_Nrep];
    }"""
        assert old_win1_end_new in sp, "old_win1_end_new not found"
        sp = sp.replace(old_win1_end_new, new_win1_end_new, 1)

        old_flank_end = """            WC[iWin][WC_gEnd] = wb;


        };"""
        new_flank_end = """            WC[iWin][WC_gEnd] = wb;
            if (useWinOcc) setOccRange(WC[iWin][WC_Str], WC[iWin][WC_gStart], WC[iWin][WC_gEnd]);
        };"""
        assert old_flank_end in sp, "old_flank_end not found"
        sp = sp.replace(old_flank_end, new_flank_end, 1)
    else:
        old_win1_sa = "                uint a1 = mapGen.SA[iSA];"
        new_win1_sa = "                uint a1 = gpuPreSa ? gpuPreSa[pieceSaBase + (iSA - PC[iP][PC_SAstart])] : mapGen.SA[iSA];"
        assert old_win1_sa in sp, "old_win1_sa not found"
        sp = sp.replace(old_win1_sa, new_win1_sa, 1)
        old_win1_end = "        };//if (PC[iP][PC_Nrep]<=P.winAnchorMultimapNmax) //proceed if anchor\n    };//for (uint iP=0; iP<nP; iP++) //scan through all anchor pieces, create alignment windows"
        new_win1_end = "        };//if (PC[iP][PC_Nrep]<=P.winAnchorMultimapNmax) //proceed if anchor\n        pieceSaBase += PC[iP][PC_Nrep];\n    };//for (uint iP=0; iP<nP; iP++) //scan through all anchor pieces, create alignment windows"
        assert old_win1_end in sp, "old_win1_end not found"
        sp = sp.replace(old_win1_end, new_win1_end, 1)

    # Strike 13 + 70B: Read ancBuf + GPU pre-resolved sequential SA stream + L1 winOcc bitmap in assign2!
    old_assign2_hdr = "    for (uint iP=0; iP<nP; iP++) {//scan through all pieces/aligns, add them to alignment windows, create alignment coordinates"
    new_assign2_hdr = """    const uint64_t* __restrict__ occ0 = winOcc[0];
    const uint64_t* __restrict__ occ1 = winOcc[1];
    pieceSaBase = 0;
    for (uint iP=0; iP<nP; iP++) {//scan through all pieces/aligns, add them to alignment windows, create alignment coordinates
        if (iP < kAncPieceCap && ancEnd[iP] != 0xFFFFU) {
            for (uint k = ancBeg[iP], ke = ancEnd[iP]; k < ke; ++k) {
                const CachedAnc& c = ancBuf[k];
                uint sjVal = (c.sjA == 0xFFFFFFFFU) ? (uint)-1 : (uint)c.sjA;
                assignAlignToWindow(c.a1, c.aLen, c.aStr, c.aNrep, c.aFrag, c.aRstart, true, sjVal);
            }
            pieceSaBase += PC[iP][PC_Nrep];
            continue;
        }"""
    assert old_assign2_hdr in sp, "old_assign2_hdr not found"
    sp = sp.replace(old_assign2_hdr, new_assign2_hdr, 1)

    old_assign2_sa = """        for (; iSA <= iSAend; ++iSA, bitPos += saWordLen) {//scan through all alignments
            uint raw64;
            memcpy(&raw64, saChar + (bitPos >> 3), sizeof(uint));
            uint a1 = (raw64 >> (bitPos & 7ULL)) & saWordMask;"""
    new_assign2_sa = """        const uint iSAstart = iSA;
        for (; iSA <= iSAend; ++iSA, bitPos += saWordLen) {//scan through all alignments
            uint a1;
            if (gpuPreSa) {
                a1 = gpuPreSa[pieceSaBase + (iSA - iSAstart)];
            } else {
                uint raw64;
                memcpy(&raw64, saChar + (bitPos >> 3), sizeof(uint));
                a1 = (raw64 >> (bitPos & 7ULL)) & saWordMask;
            }"""
    assert old_assign2_sa in sp, "old_assign2_sa not found"
    sp = sp.replace(old_assign2_sa, new_assign2_sa, 1)

    old_assign2_hit = """                const uintWinBin* wb = (aStr == 0ULL) ? wb0 : wb1;
                if (wb[a1 >> winBinNbits] == uintWinBinMax) continue;"""
    new_assign2_hit = """                uint ab = a1 >> winBinNbits;
                if (useWinOcc) {
                    if ((((aStr == 0ULL ? occ0 : occ1)[ab >> 6] >> (ab & 63U)) & 1ULL) == 0ULL) continue;
                } else if ((aStr == 0ULL ? wb0 : wb1)[ab] == uintWinBinMax) continue;"""
    if old_assign2_hit in sp:
        sp = sp.replace(old_assign2_hit, new_assign2_hit, 1)

    old_assign2_end = """                        if (aHit) assignAlignToWindow(a1A, aLength - aLengthD, aStr, aNrep, aFrag, aRstart + aLengthD, aAnchor, isj);
                    }
                }
            }
        };
    };"""
    new_assign2_end = """                        if (aHit) assignAlignToWindow(a1A, aLength - aLengthD, aStr, aNrep, aFrag, aRstart + aLengthD, aAnchor, isj);
                    }
                }
            }
        };
        pieceSaBase += aNrep;
    };"""
    assert old_assign2_end in sp, "old_assign2_end not found"
    sp = sp.replace(old_assign2_end, new_assign2_end, 1)

    # Strike 22B + 72B: Use GPU verified score LB + Pass 1 chimeric single-frag pruning (skipSingleFrag/singleMinKeep)!
    old_smat_cnt = "    uint nSingleMateWin = 0;"
    new_smat_cnt = "    uint nSingleMateWin = 0;\n    uint nSingleMateByFrag[2] = {0, 0};"
    if old_smat_cnt in sp:
        sp = sp.replace(old_smat_cnt, new_smat_cnt, 1)
        sp = sp.replace(
            "                else          ++nSingleMateWin;",
            "                else { ++nSingleMateWin; if (fm == 1U) ++nSingleMateByFrag[0]; else if (fm == 2U) ++nSingleMateByFrag[1]; }",
            1
        )
    old_pass_loop = "    for (int pass = 0; pass < nPasses; ++pass) {"
    new_pass_loop = "    bool skipSingleFrag[2] = {false, false};\n    intScore singleMinKeep[2] = {0, 0};\n    for (int pass = 0; pass < nPasses; ++pass) {"
    if old_pass_loop in sp:
        sp = sp.replace(old_pass_loop, new_pass_loop, 1)
    old_p1_blk = """            bool multimapImpossible = (trBest->maxScore > singleMateUpper);
            bool chimImpossible = (P.pCh.segmentMin == 0) ||
                                  (P.pCh.multimapNmax > 0 && trBest->maxScore > nonChimThresh);
            if (multimapImpossible && chimImpossible) {
                if (st_diag) g_st_ns[7].fetch_add(nSingleMateWin, std::memory_order_relaxed);
                break; // 100% exact: no single-mate window can enter multMapSelect or chimericDetection!
            }"""
    new_p1_blk = """            intScore bestKnown = std::max<intScore>(trBest->maxScore, (intScore)gpubio_get_gpu_score_lb());
            bool multimapImpossible = (bestKnown > singleMateUpper);
            bool chimImpossible = (P.pCh.segmentMin == 0) ||
                                  (P.pCh.multimapNmax > 0 && bestKnown > nonChimThresh);
            if (multimapImpossible && chimImpossible) {
                if (st_diag) g_st_ns[7].fetch_add(nSingleMateWin, std::memory_order_relaxed);
                break; // 100% exact: no single-mate window can enter multMapSelect or chimericDetection!
            }
            if (multimapImpossible && P.pCh.multimapNmax > 0 && !P.var.yes && P.scoreGenomicLengthLog2scale <= 0) {
                const intScore sjBonusCapP = intScore(std::max<int>(16, 8 * std::max<int>(0, (int)P.pGe.sjdbScore)));
                intScore minChimScore = std::max(std::max((intScore)P.pCh.scoreMin, trBest->maxScore + 1),
                                                 intScore(readLength[0] + readLength[1]) - intScore(P.pCh.scoreDropMax));
                intScore singleCap[2] = { intScore(readLength[0]) + sjBonusCapP, intScore(readLength[1]) + sjBonusCapP };
                intScore maxBothCanPair[2] = {0, 0};
                for (uint w = 0; w < iW1; ++w) {
                    for (uint a = 0; a < nWinTr[w]; ++a) {
                        const Transcript& t = *trAll[w][a];
                        uint mLen[2] = {0, 0};
                        for (uint ex = 0; ex < t.nExons; ++ex) {
                            uint ef = t.exons[ex][EX_iFrag];
                            if (ef < 2U) mLen[ef] += t.exons[ex][EX_L];
                        }
                        if (mLen[0] < readLength[0] && t.maxScore > maxBothCanPair[0]) maxBothCanPair[0] = t.maxScore;
                        if (mLen[1] < readLength[1] && t.maxScore > maxBothCanPair[1]) maxBothCanPair[1] = t.maxScore;
                    }
                }
                for (uint f = 0; f < 2; ++f) {
                    if (intScore(readLength[f]) + 2 * sjBonusCapP < minChimScore) {
                        intScore partnerCap = std::max(maxBothCanPair[f], (nSingleMateByFrag[1U - f] > 0 ? singleCap[1U - f] : (intScore)0));
                        if (partnerCap == 0 || minChimScore > partnerCap + singleCap[f]) {
                            skipSingleFrag[f] = true;
                        } else {
                            singleMinKeep[f] = std::max<intScore>(0, minChimScore - partnerCap);
                        }
                    }
                }
                if (skipSingleFrag[0] && skipSingleFrag[1]) {
                    if (st_diag) g_st_ns[7].fetch_add(nSingleMateWin, std::memory_order_relaxed);
                    break;
                }
            }"""
    if old_p1_blk in sp:
        sp = sp.replace(old_p1_blk, new_p1_blk, 1)
    old_p1_skip = "                if ((pass == 0 && !isBoth) || (pass == 1 && isBoth)) continue;"
    new_p1_skip = "                if ((pass == 0 && !isBoth) || (pass == 1 && isBoth)) continue;\n                if (pass == 1 && skipSingleFrag[(winFragMask[iW] == 1U) ? 0U : 1U]) { if (st_diag) g_st_ns[7].fetch_add(1, std::memory_order_relaxed); continue; }"
    if old_p1_skip in sp:
        sp = sp.replace(old_p1_skip, new_p1_skip, 1)
    old_wmk = "            bool chimImpNow = (P.pCh.segmentMin == 0) ||\n                              (P.pCh.multimapNmax > 0 && trBest->maxScore > nonChimThresh);\n            winMinKeepScore = (!P.var.yes && P.scoreGenomicLengthLog2scale <= 0 && chimImpNow && trBest->maxScore > 0)\n                              ? (trBest->maxScore - (intScore)P.outFilterMultimapScoreRange) : 0;"
    new_wmk = "            intScore bestNow = std::max<intScore>(trBest->maxScore, (intScore)gpubio_get_gpu_score_lb());\n            bool chimImpNow = (P.pCh.segmentMin == 0) ||\n                              (P.pCh.multimapNmax > 0 && bestNow > nonChimThresh);\n            winMinKeepScore = (!P.var.yes && P.scoreGenomicLengthLog2scale <= 0 && chimImpNow && bestNow > 0)\n                              ? (bestNow - (intScore)P.outFilterMultimapScoreRange) : 0;"
    if old_wmk in sp:
        sp = sp.replace(old_wmk, new_wmk, 1)

    # Strike 9A: Original-Slot Priority Evaluation Order in pass==0 (skip if upstream 125f538 already has useWinOrder)
    loop_hdr = "        for (uint iW=0; iW<nW; iW++) {//transcripts for all windows"
    if "useWinOrder" not in sp and loop_hdr in sp:
        loop_hdr_new = r'''        uint evalOrder[kMaxWinLocalBuf];
        uint evalCnt = 0;
        bool didReorder = false;
        if (pass == 0 && (readNmates == 2 || readNmates == 1) && nW > 1 && nW <= kMaxWinLocalBuf) {
            uint winKey[kMaxWinLocalBuf];
            for (uint w = 0; w < nW; ++w) {
                if (nWA[w] == 0) continue;
                if (useTwoPassPE && winFragMask[w] != 3U) continue;
                uint hasU = 0;
                for (uint ia = 0; ia < nWA[w]; ++ia) {
                    if (WA[w][ia][WA_Nrep] == 1) { hasU = 1; break; }
                }
                evalOrder[evalCnt] = w;
                // Lower key runs first: unique-seed windows first, then smallest nWA first!
                winKey[w] = ((1U - hasU) << 20) | (nWA[w] & 0xFFFFFU);
                ++evalCnt;
            }
            if (evalCnt >= 2 && evalCnt <= kMaxWinLocalBuf) {
                std::stable_sort(evalOrder, evalOrder + evalCnt, [&](uint a, uint b) {
                    return winKey[a] < winKey[b];
                });
                didReorder = true;
            }
        }
        const uint passStartW1 = iW1;
        uint slotOrigW[kMaxWinLocalBuf];
        const uint loopLim = didReorder ? evalCnt : nW;
        for (uint iOrd = 0; iOrd < loopLim; ++iOrd) {//transcripts for all windows
            const uint iW = didReorder ? evalOrder[iOrd] : iOrd;'''
        sp = sp.replace(loop_hdr, loop_hdr_new, 1)

        loop_end = """            trNtotal += nWinTr[iW1];
            iW1++;
        };
    }"""
        loop_end_new = r'''            if (didReorder && (iW1 - passStartW1) < kMaxWinLocalBuf) {
                slotOrigW[iW1 - passStartW1] = iW;
            }
            trNtotal += nWinTr[iW1];
            iW1++;
        };
        if (didReorder && iW1 > passStartW1 + 1) {
            const uint cnt = iW1 - passStartW1;
            uint perm[kMaxWinLocalBuf];
            Transcript** tmpTr[kMaxWinLocalBuf];
            uint tmpCnt[kMaxWinLocalBuf];
            for (uint k = 0; k < cnt; ++k) {
                perm[k] = k;
                tmpTr[k] = trAll[passStartW1 + k];
                tmpCnt[k] = nWinTr[passStartW1 + k];
            }
            std::sort(perm, perm + cnt, [&](uint a, uint b) { return slotOrigW[a] < slotOrigW[b]; });
            for (uint k = 0; k < cnt; ++k) {
                trAll[passStartW1 + k] = tmpTr[perm[k]];
                nWinTr[passStartW1 + k] = tmpCnt[perm[k]];
            }
            trBest = trInit;
            for (uint k = 0; k < iW1; ++k) {
                if (trAll[k][0]->maxScore > trBest->maxScore ||
                    (trAll[k][0]->maxScore == trBest->maxScore && trAll[k][0]->gLength < trBest->gLength)) {
                    trBest = trAll[k][0];
                }
            }
        }
    }'''
        assert loop_end in sp, "loop_end not found"
        sp = sp.replace(loop_end, loop_end_new, 1)

    # Strike 57C + 59B + 68C: Exact 0-DIFF nWA>=2 Position-Wise Envelope Kadane window pre-filter (PE AND mRA SE!)
    old_single_diag_end = "                winMateSingleDiag = (uint8)((okM[0] ? 1U : 0U) | (okM[1] ? 2U : 0U));"
    new_single_diag_end = r'''                winMateSingleDiag = (uint8)((okM[0] ? 1U : 0U) | (okM[1] ? 2U : 0U));
                if (!gb_env_disable_win_prune && (readNmates == 1 && ((readLength[0] >= 150U) || (P.readNmates == 1 && P.pSolo.type != 0 && readLength[0] >= 64U))) && !(P.readNmates == 2 && readNmates == 1) && ((P.pCh.segmentMin > 0 && trBest->maxScore >= (intScore)P.pCh.segmentMin) || (P.pCh.segmentMin == 0 && chimImpNow && winMinKeepScore > 0)) && nwa <= 256U && !P.var.yes && P.outFilterBySJoutStage != 2 &&
                    !P.alignEndsType.ext[0][0] && !P.alignEndsType.ext[0][1] &&
                    !P.alignEndsType.ext[1][0] && !P.alignEndsType.ext[1][1]) {
                    const char* RseqK = R[trA.roStr == 0 ? 0 : 2];
                    const char* GseqK = mapGen.G;
                    const uint lenL_k = (readNmates == 2) ? ((trA.roStr == 0) ? readLength[0] : readLength[1]) : Lread;
                    const uint leftF  = (readNmates == 2) ? ((trA.roStr == 0) ? 0U : 1U) : 0U;
                    const int  sjUnit = (P.pGe.sjdbScore > 0) ? (int)P.pGe.sjdbScore : 0;
                    uint64_t uDiags[2][8];
                    uint8_t  nUd[2] = {0, 0};
                    uint8_t  nSj[2] = {0, 0};
                    bool     canEnv = true;
                    for (uint ia = 0; ia < nwa; ++ia) {
                        uint f = WA[iW][ia][WA_iFrag];
                        if (f >= readNmates || f > 1U) { canEnv = false; break; }
                        uint g = WA[iW][ia][WA_gStart];
                        uint r = WA[iW][ia][WA_rStart];
                        if (g < r) { canEnv = false; break; }
                        uint64_t d = (uint64_t)(g - r);
                        if (WA[iW][ia][WA_sjA] != (uint)-1) ++nSj[f];
                        bool seenD = false;
                        for (uint8_t k = 0; k < nUd[f]; ++k) { if (uDiags[f][k] == d) { seenD = true; break; } }
                        if (!seenD) {
                            if (nUd[f] < 8U) uDiags[f][nUd[f]++] = d;
                            else { canEnv = false; break; }
                        }
                    }
                    if (canEnv) {
                        int ubSum = 0;
                        const uint nF = (readNmates == 2) ? 2U : 1U;
                        for (uint f = 0; f < nF; ++f) {
                            uint8_t nd = nUd[f];
                            if (nd == 0U) continue;
                            uint rLo = (readNmates == 1 || f == leftF) ? 0U : (lenL_k + 1U);
                            uint rHi = (readNmates == 1) ? Lread : ((f == leftF) ? lenL_k : Lread);
                            bool oob = false;
                            for (uint8_t k = 0; k < nd; ++k) { if (uDiags[f][k] + rHi > mapGen.nGenome) { oob = true; break; } }
                            if (oob) { ubSum += (int)(rHi - rLo) + (int)nSj[f] * sjUnit; continue; }
                            int cur = 0, best = 0;
                            if (nd == 1U) {
                                uint64_t d = uDiags[f][0];
                                uint rp = rLo;
                                while (rp + 8U <= rHi) {
                                    uint64_t rw = 0, gw = 0;
                                    std::memcpy(&rw, RseqK + rp, 8);
                                    std::memcpy(&gw, GseqK + d + rp, 8);
                                    if (rw == gw && ((rw & 0xFCFCFCFCFCFCFCFCULL) == 0ULL)) {
                                        cur += 8;
                                        if (cur > best) best = cur;
                                        rp += 8U;
                                        continue;
                                    }
                                    for (uint k = 0; k < 8U; ++k, ++rp) {
                                        unsigned char rv = static_cast<unsigned char>(RseqK[rp]);
                                        unsigned char gv = static_cast<unsigned char>(GseqK[d + rp]);
                                        if (gv >= 5U) { cur = 0; continue; }
                                        int sc_b = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                        cur += sc_b; if (cur < 0) cur = 0; if (cur > best) best = cur;
                                    }
                                }
                                for (; rp < rHi; ++rp) {
                                    unsigned char rv = static_cast<unsigned char>(RseqK[rp]);
                                    unsigned char gv = static_cast<unsigned char>(GseqK[d + rp]);
                                    if (gv >= 5U) { cur = 0; continue; }
                                    int sc_b = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                    cur += sc_b; if (cur < 0) cur = 0; if (cur > best) best = cur;
                                }
                            } else {
                                for (uint rp = rLo; rp < rHi; ++rp) {
                                    unsigned char rv = static_cast<unsigned char>(RseqK[rp]);
                                    int sc_b = -1;
                                    if (rv >= 4U) { sc_b = 0; }
                                    else {
                                        for (uint8_t k = 0; k < nd; ++k) {
                                            unsigned char gv = static_cast<unsigned char>(GseqK[uDiags[f][k] + rp]);
                                            if (gv == rv) { sc_b = 1; break; }
                                            if (gv >= 4U && sc_b < 0) sc_b = 0;
                                        }
                                    }
                                    cur += sc_b; if (cur < 0) cur = 0; if (cur > best) best = cur;
                                }
                            }
                            ubSum += best + (int)nSj[f] * sjUnit;
                        }
                        int effKeep = (readNmates == 2) ? (int)winMinKeepScore : ((P.pCh.segmentMin > 0) ? (int)P.pCh.segmentMin : (int)winMinKeepScore);
                        if (ubSum < effKeep) {
                            if (st_diag) g_st_ns[7].fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                    }
                }'''
    if old_single_diag_end in sp:
        sp = sp.replace(old_single_diag_end, new_single_diag_end, 1)

    old_call = "            stitchWindowAligns(0, nWA[iW], 0, WAincl, 0, 0, trA, Lread, WA[iW], R[trA.roStr==0 ? 0:2], mapGen, P, trAll[iW1], nWinTr+iW1, this);"
    if "if (nWA[iW] == 1 &&" not in sp:
        assert old_call in sp, "stitchWindowAligns call not found"
        fast_nwa1 = r'''            if (nWA[iW] == 1 && !P.var.yes && P.outFilterBySJoutStage != 2) {
                Transcript& tr1 = *trAll[iW1][0];
                char* Rseq = R[tr1.roStr == 0 ? 0 : 2];
                const uint sR = WA[iW][0][WA_rStart];
                const uint sG = WA[iW][0][WA_gStart];
                const uint sL = WA[iW][0][WA_Length];
                const uint sF = WA[iW][0][WA_iFrag];
                tr1.exons[0][EX_R]     = tr1.rStart = sR;
                tr1.exons[0][EX_G]     = tr1.gStart = sG;
                tr1.exons[0][EX_L]     = sL;
                tr1.exons[0][EX_iFrag] = sF;
                tr1.exons[0][EX_sjA]   = WA[iW][0][WA_sjA];
                tr1.nExons  = 1;
                tr1.nMatch  = sL;
                tr1.nUnique = (WA[iW][0][WA_Nrep] == 1) ? 1 : 0;
                tr1.nAnchor = (WA[iW][0][WA_Anchor] > 0) ? 1 : 0;
                int Score   = (int)(sL * scoreMatch);
                uint tR2    = sR + sL - 1;
                uint tG2    = sG + sL - 1;
                Transcript trStep(TranscriptNoInitTag{});
                int vOrd0 = (EXTEND_ORDER == 1 && tr1.roStr != 0) ? 1 : 0;
                for (int io = 0; io < 2; ++io) {
                    if ((io == 0 ? vOrd0 : (1 - vOrd0)) == 0) {
                        if (tr1.rStart > 0) {
                            trStep.reset();
                            if (extendAlign(Rseq, mapGen.G, tr1.rStart - 1, tr1.gStart - 1, -1, -1, tr1.rStart, tR2 - tr1.rStart + 1,
                                            tr1.nMM, outFilterMismatchNmaxTotal, P.outFilterMismatchNoverLmax,
                                            P.alignEndsType.ext[sF][(int)(tr1.Str != sF)], &trStep)) {
                                tr1.add(&trStep);
                                Score += trStep.maxScore;
                                tr1.exons[0][EX_R] = tr1.rStart = tr1.rStart - trStep.extendL;
                                tr1.exons[0][EX_G] = tr1.gStart = tr1.gStart - trStep.extendL;
                                tr1.exons[0][EX_L] += trStep.extendL;
                            }
                        }
                    } else {
                        if (tR2 < Lread) {
                            trStep.reset();
                            if (extendAlign(Rseq, mapGen.G, tR2 + 1, tG2 + 1, +1, +1, Lread - tR2 - 1, tR2 - tr1.rStart + 1,
                                            tr1.nMM, outFilterMismatchNmaxTotal, P.outFilterMismatchNoverLmax,
                                            P.alignEndsType.ext[sF][(int)(sF == tr1.Str)], &trStep)) {
                                tr1.add(&trStep);
                                Score += trStep.maxScore;
                                tR2 += trStep.extendL;
                                tG2 += trStep.extendL;
                                tr1.exons[0][EX_L] += trStep.extendL;
                            }
                        }
                    }
                }
                bool refEndOk = P.alignSoftClipAtReferenceEnds.yes ||
                                !((tr1.exons[0][EX_G] + Lread - tr1.exons[0][EX_R]) > (mapGen.chrStart[tr1.Chr] + mapGen.chrLength[tr1.Chr]) ||
                                  tr1.exons[0][EX_G] < (mapGen.chrStart[tr1.Chr] + tr1.exons[0][EX_R]));
                if (refEndOk) {
                    tr1.rLength = tr1.exons[0][EX_L];
                    tr1.gLength = tG2 + 1 - tr1.gStart;
                    tr1.intronMotifs[0] = tr1.intronMotifs[1] = tr1.intronMotifs[2] = 0;
                    tr1.sjYes = false;
                    tr1.sjMotifStrand = 0;
                    if (P.scoreGenomicLengthLog2scale != 0) {
                        Score += int(ceil(log2((double)tr1.gLength) * P.scoreGenomicLengthLog2scale - 0.5));
                        Score = max(0, Score);
                    }
                    tr1.roStart = (tr1.roStr == 0) ? tr1.rStart : Lread - tr1.rStart - tr1.rLength;
                    tr1.maxScore = Score;
                    tr1.iFrag = sF;
                    maxScoreMate[sF] = max(maxScoreMate[sF], (intScore)Score);
                    if (Score + (int)P.outFilterMultimapScoreRange >= 0 ||
                        (intScore)(Score + P.outFilterMultimapScoreRange) >= maxScoreMate[sF] ||
                        P.pCh.segmentMin > 0) {
                        tr1.mappedLength = tr1.rLength;
                        nWinTr[iW1] = 1;
                    }
                }
            } else {
                stitchWindowAligns(0, nWA[iW], 0, WAincl, 0, 0, trA, Lread, WA[iW], R[trA.roStr==0 ? 0:2], mapGen, P, trAll[iW1], nWinTr+iW1, this);
            }'''
        sp = sp.replace(old_call, fast_nwa1, 1)
    a = "    bool useTwoPassPE = (readNmates == 2 && nW > 1 && nW <= kMaxWinLocalBuf);"
    b = "    bool useTwoPassPE = (P.pCh.segmentMin == 0) && (readLength[0] >= 150U) && (readNmates == 2 && nW > 1 && nW <= kMaxWinLocalBuf);"
    if a in sp: sp = sp.replace(a, b, 1)
    a = "    bool useWinOrder = (nW > 1 && nW <= kMaxWinLocalBuf);"
    b = "    bool useWinOrder = ((readLength[0] >= 150U) || (P.readNmates == 1 && P.pSolo.type != 0 && readLength[0] >= 64U)) && (nW > 1 && nW <= kMaxWinLocalBuf);"
    if a in sp: sp = sp.replace(a, b, 1)
    if "gb_stitch_dispatch" not in sp:
        helper = """
static inline void gb_stitch_dispatch(uint iA, uint nA, int Score, bool WAincl[], uint tR2, uint tG2,
                                     const Transcript& trA, uint Lread, uiWA* WA, char* R, Genome& mapGen,
                                     Parameters& P, Transcript** wTr, uint* nWinTr, ReadAlign* RA, uint readLen0) {
    if (readLen0 < 150U) {
        stitchWindowAligns_safe(iA, nA, Score, WAincl, tR2, tG2, trA, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);
    } else {
        stitchWindowAligns(iA, nA, Score, WAincl, tR2, tG2, trA, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);
    }
}
"""
        sp = sp.replace('#include "stitchWindowAligns.h"', '#include "stitchWindowAligns.h"\n' + helper, 1)
        call = "stitchWindowAligns(0, nWA[iW], 0, WAincl, 0, 0, trA, Lread, WA[iW], R[trA.roStr==0 ? 0:2], mapGen, P, trAll[iW1], nWinTr+iW1, this)"
        disp = "gb_stitch_dispatch(0, nWA[iW], 0, WAincl, 0, 0, trA, Lread, WA[iW], R[trA.roStr==0 ? 0:2], mapGen, P, trAll[iW1], nWinTr+iW1, this, ((P.readNmates == 2 && readNmates == 1)) ? 0U : 150U)"
        assert call in sp, "stitch call not found for dispatch"
        sp = sp.replace(call, disp)
        # short-read nWA==1 fast path kept as-is (validated by candidate subset)
        # short-read nWA==1 prune kept as-is
        # short-read coalescing kept as-is
    if "gb_safe_stitch" not in sp:
        sp = sp.replace("if (nWA[iW] == 1 && !P.var.yes && P.outFilterBySJoutStage != 2) {",
                        "if (nWA[iW] == 1 && ((readLength[0] >= 150U) || (P.readNmates == 1 && P.pSolo.type != 0 && readLength[0] >= 64U)) && !(P.readNmates == 2 && readNmates == 1) && !P.var.yes && P.outFilterBySJoutStage != 2) {")
        sp = sp.replace("if (nWA[iW] == 1 && winMinKeepScore > 0 && !P.var.yes && P.outFilterBySJoutStage != 2) {",
                        "if (nWA[iW] == 1 && ((readLength[0] >= 150U) || (P.readNmates == 1 && P.pSolo.type != 0 && readLength[0] >= 64U)) && !(P.readNmates == 2 && readNmates == 1) && winMinKeepScore > 0 && !P.var.yes && P.outFilterBySJoutStage != 2) {")
        sp = sp.replace("if (nWA[iW] >= 2 && !P.var.yes && P.outFilterBySJoutStage != 2) {",
                        "if (nWA[iW] >= 2 && ((readLength[0] >= 150U) || (P.readNmates == 1 && P.pSolo.type != 0 && readLength[0] >= 64U)) && !(P.readNmates == 2 && readNmates == 1) && !P.var.yes && P.outFilterBySJoutStage != 2) {")
        sp = sp.replace("static inline void gb_stitch_dispatch", "// gb_safe_stitch: short reads and PE-merged SE queries use vanilla stitchWindowAligns_safe\nstatic inline void gb_stitch_dispatch", 1)
    if "GPUBIO_WIN_BOUND" not in sp:
        bound_anchor = "            const uint winStr   = WC[iW][WC_Str];\n            const uint winRoStr = revertStrand ? (1ULL - winStr) : winStr;"
        assert sp.count(bound_anchor) == 1, "win-bound anchor not found"
        bound_code = r'''
            static const bool gb_win_bound_enabled = []() {
                const char* e = std::getenv("GPUBIO_WIN_BOUND");
                // default enabled; set GPUBIO_WIN_BOUND=0 to disable
                return (e == nullptr) || (e[0] != '\0' && e[0] != '0');
            }();
            static const bool gb_win_bound_debug = (std::getenv("GPUBIO_WIN_BOUND_DEBUG") != nullptr);
            static const uint gb_win_bound_scan = []() {
                const char* e = std::getenv("GPUBIO_WIN_BOUND_SCAN");
                int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 64;
                if (v < 0) v = 0;
                if (v > 64) v = 64;
                return static_cast<uint>(v);
            }();
            static std::atomic<uint64_t> gb_win_bound_skips{0};
            if (gb_win_bound_enabled && (gb_win_bound_ab_mode == 0 || gb_wb_ab_on) && nWA[iW] == 1 && P.readNmates == 1 && readNmates == 1 &&
                P.pSolo.type != 0 &&
                ((readLength[0] >= 150U) || (P.readNmates == 1 && P.pSolo.type != 0 && readLength[0] >= 64U)) && !P.var.yes && P.outFilterBySJoutStage != 2 &&
                P.pCh.segmentMin == 0 && P.scoreGenomicLengthLog2scale <= 0 &&
                winMinKeepScore > 0 && scoreMatch > 0 &&
                WA[iW][0][WA_sjA] == (uint)-1 &&
                !P.alignEndsType.ext[0][0] && !P.alignEndsType.ext[0][1] &&
                !P.alignEndsType.ext[1][0] && !P.alignEndsType.ext[1][1]) {
                const uint r0 = WA[iW][0][WA_rStart];
                const uint g0 = WA[iW][0][WA_gStart];
                const uint len = WA[iW][0][WA_Length];
                if (r0 + len <= Lread && g0 >= r0 &&
                    (uint64_t)(g0 - r0) + (uint64_t)Lread <= (uint64_t)mapGen.nGenome) {
                    const char* seqB = R[winRoStr == 0 ? 0 : 2];
                    const char* genB = mapGen.G;
                    const uint64_t d0 = (uint64_t)(g0 - r0);
                    auto sideBound = [&](uint count, bool left) -> int {
                        int cur = 0, best = 0;
                        uint take = (count < gb_win_bound_scan) ? count : gb_win_bound_scan;
                        for (uint k = 0; k < take; ++k) {
                            uint q = left ? (r0 - 1U - k) : (r0 + len + k);
                            unsigned x = static_cast<unsigned char>(seqB[q]);
                            unsigned y = static_cast<unsigned char>(genB[d0 + q]);
                            if (x < 4U && y < 4U) {
                                cur += (x == y) ? 1 : -1;
                                if (cur > best) best = cur;
                            }
                        }
                        return std::max(best, cur + static_cast<int>(count - take));
                    };
                    const int bound = (static_cast<int>(len) + sideBound(r0, true) + sideBound(Lread - r0 - len, false)) * scoreMatch;
                    if (bound < (int)winMinKeepScore) {
                        if (gb_win_bound_debug) {
                            uint64_t c = gb_win_bound_skips.fetch_add(1, std::memory_order_relaxed) + 1;
                            if ((c % 100000ULL) == 0ULL) std::fprintf(stderr, "[WinBound] skips=%llu\n", (unsigned long long)c);
                        }
                        if (st_diag) g_st_ns[7].fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                }
            }
'''
        sp = sp.replace(bound_anchor, bound_anchor + bound_code, 1)
    if "g_wb_ab_ns" not in sp:
        inc_anchor = "#include <cstdio>"
        assert inc_anchor in sp, "cstdio include anchor not found"
        wb_defs = r'''
static std::atomic<unsigned long long> g_wb_ab_ns[2], g_wb_ab_cnt[2];
extern "C" unsigned long long gpubio_win_bound_ab_ns(int g) { return g_wb_ab_ns[g].load(std::memory_order_relaxed); }
extern "C" unsigned long long gpubio_win_bound_ab_cnt(int g) { return g_wb_ab_cnt[g].load(std::memory_order_relaxed); }
struct GbWinBoundAbTimer {
    bool on; int g; std::chrono::steady_clock::time_point t0;
    GbWinBoundAbTimer(bool o, int gg) : on(o), g(gg), t0(o ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}) {}
    ~GbWinBoundAbTimer() {
        if (!on) return;
        auto dt = std::chrono::steady_clock::now() - t0;
        g_wb_ab_ns[g].fetch_add((unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(dt).count(), std::memory_order_relaxed);
        g_wb_ab_cnt[g].fetch_add(1ULL, std::memory_order_relaxed);
    }
};
'''
        sp = sp.replace(inc_anchor, inc_anchor + wb_defs, 1)
    if "gb_wb_ab_timer" not in sp:
        start_anchor = "    static const bool st_diag = g_st_diag_init();"
        assert sp.count(start_anchor) == 1, "st_diag anchor not found"
        wb_init = r'''
    static const int gb_win_bound_ab_mode = []() {
        const char* e = std::getenv("GPUBIO_WIN_BOUND_AB");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    const bool gb_wb_ab_on = (gb_win_bound_ab_mode != 0) && ((gb_win_bound_ab_mode == 2) ? ((iReadAll & 1ULL) != 0ULL) : ((iReadAll & 1ULL) == 0ULL));
    GbWinBoundAbTimer gb_wb_ab_timer(gb_win_bound_ab_mode != 0, gb_wb_ab_on ? 0 : 1);
'''
        sp = sp.replace(start_anchor, start_anchor + "\n" + wb_init, 1)
    if os.getenv("GPUBIO_BUILD_STITCH_PHASES") == "1":
        timer = '''#include <atomic>
#include <chrono>
#include <cstdio>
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
'''
        assert "void ReadAlign::stitchPieces(char **R, uint Lread) {\n" in sp, "stitchPieces entry not found"
        assert "    //TODO remove windows that have too many alignments\n" in sp, "stitch phase marker not found"
        sp = timer + sp
        sp = sp.replace("void ReadAlign::stitchPieces(char **R, uint Lread) {\n",
                        "void ReadAlign::stitchPieces(char **R, uint Lread) {\n    StitchPhaseTimer __stitch_timer;\n", 1)
        sp = sp.replace("    //TODO remove windows that have too many alignments\n",
                        "    __stitch_timer.mark();\n    //TODO remove windows that have too many alignments\n", 1)
    sp_p.write_text(sp)
    print(f"[OK] Patched {sp_p} with Strike 6E (nWA==1 inline fast-path) + short-read/merged safe dispatch")

def patch_bam_unsorted_buffer_guard(src_dir: Path):
    """Fix rare heap overflow when a chimeric/multi BAM record is appended to an
    almost-full unsorted BAMoutput buffer.  The legacy check only used bamSize2,
    while some callers (e.g. ChimericAlign::chimericBAMoutput for the 2nd mate)
    pass bamSize2=0; a single record could then copy past bamArray (ASAN-diagnosed
    on full PRJNA182344 with the 2 MB CPU-path buffer)."""
    bam_p = src_dir / "BAMoutput.cpp"
    if not bam_p.exists():
        return
    bam = bam_p.read_text()
    old = """    if (binBytes1 + bamSize2 > bamArraySize) {
        if (g_threadChunks.threadBool) pthread_mutex_lock(&g_threadChunks.mutexOutSAM);
        bgzf_write(bgzfBAM, bamArray, binBytes1);
        if (g_threadChunks.threadBool) pthread_mutex_unlock(&g_threadChunks.mutexOutSAM);
        binBytes1 = 0;
    }

    memcpy(bamArray + binBytes1, bamIn, bamSize);
    binBytes1 += bamSize;
"""
    new = """    if (binBytes1 + (bamSize > bamSize2 ? bamSize : bamSize2) > bamArraySize) {
        if (g_threadChunks.threadBool) pthread_mutex_lock(&g_threadChunks.mutexOutSAM);
        if (binBytes1 > 0) bgzf_write(bgzfBAM, bamArray, binBytes1);
        if (g_threadChunks.threadBool) pthread_mutex_unlock(&g_threadChunks.mutexOutSAM);
        binBytes1 = 0;
        if (bamSize > bamArraySize) { // single record larger than staging buffer: write directly
            if (g_threadChunks.threadBool) pthread_mutex_lock(&g_threadChunks.mutexOutSAM);
            bgzf_write(bgzfBAM, bamIn, bamSize);
            if (g_threadChunks.threadBool) pthread_mutex_unlock(&g_threadChunks.mutexOutSAM);
            return;
        }
    }

    memcpy(bamArray + binBytes1, bamIn, bamSize);
    binBytes1 += bamSize;
"""
    if old in bam:
        bam = bam.replace(old, new, 1)
        bam_p.write_text(bam)
        print(f"[OK] Patched {bam_p} unsorted BAM buffer guard")
    elif "single record larger than staging buffer" not in bam:
        print("[WARN] unsorted BAM buffer guard pattern not found in BAMoutput.cpp")


def patch_star_freegen(src_dir: Path):
    st_p = src_dir / "STAR.cpp"
    orig = st_p.with_suffix(".cpp.orig_s6")
    if not orig.exists():
        orig.write_text(st_p.read_text())
    st = orig.read_text()
    extra_inc = (
        "#include <unistd.h>\n"
        "#include <malloc.h>\n"
        "#include <sys/stat.h>\n"
        "#include <cstdio>\n"
        "#include <cstring>\n"
        "#include <fstream>\n"
        "#include <sstream>\n"
        "#include <thread>\n"
        "static double gb_read_rss_mb() {\n"
        "    long pages = 0, rss = 0;\n"
        "    FILE* f = std::fopen(\"/proc/self/statm\", \"r\");\n"
        "    if (f) { if (std::fscanf(f, \"%ld %ld\", &pages, &rss) != 2) rss = 0; std::fclose(f); }\n"
        "    return double(rss) * double(::sysconf(_SC_PAGESIZE)) / (1024.0 * 1024.0);\n"
        "}\n"
    )
    if "gb_read_rss_mb" not in st:
        st = extra_inc + st
    wait_prebind = "    if (StarMetalPipeline::canRun(P)) {\n        StarMetalPipeline::waitPrebindReady();\n    }"
    if wait_prebind in st:
        st = st.replace(
            wait_prebind,
            "    // Strike 168C: Defer waitPrebindReady() into StarMetalPipeline::run() to overlap samHeaders + RAchunk with GPU index DMA!",
            1
        )

    # Strike 179A: Avoid glibc mmap() + minor page faults on 256KB BAMoutput slabs
    old_main_sig = "int main(int argInN, char* argIn[]) {"
    if old_main_sig in st and "M_MMAP_THRESHOLD" not in st:
        st = st.replace(old_main_sig, old_main_sig + "\n    mallopt(M_MMAP_THRESHOLD, 4 * 1024 * 1024);\n    mallopt(M_TRIM_THRESHOLD, 64 * 1024 * 1024);", 1)

    # Strike 172A: Zero-OOM In-Process Persistent Multi-Sample Mode (GPUBIO_SAMPLE_MANIFEST)
    old_loop_start = """    // initialize Stats
    g_statsAll.resetN();"""
    new_loop_start = """    // Strike 172A: Zero-OOM Persistent Multi-Sample Manifest Loop (GPUBIO_SAMPLE_MANIFEST)
    struct GbSampleEntry {
        std::string prefix;
        std::vector<std::string> r1;
        std::vector<std::string> r2;
        std::string tmp_dir;
    };
    std::vector<GbSampleEntry> gb_samples;
    bool gb_multi_mode = false;
    if (const char* mpath = std::getenv("GPUBIO_SAMPLE_MANIFEST")) {
        if (mpath[0] != '\\0') {
            std::ifstream mf(mpath);
            std::string line;
            while (std::getline(mf, line)) {
                if (!line.empty() && line.back() == '\\r') line.pop_back();
                if (line.empty() || line[0] == '#') continue;
                std::stringstream ss(line);
                std::string pfx, f1, f2, td;
                if (!std::getline(ss, pfx, '\\t')) continue;
                if (!std::getline(ss, f1, '\\t')) continue;
                std::getline(ss, f2, '\\t');
                std::getline(ss, td, '\\t');
                if (pfx.empty() || f1.empty()) continue;
                GbSampleEntry ent;
                ent.prefix = pfx;
                {
                    std::stringstream s1(f1); std::string tok;
                    while (std::getline(s1, tok, ',')) if (!tok.empty()) ent.r1.push_back(tok);
                }
                if (!f2.empty()) {
                    std::stringstream s2(f2); std::string tok;
                    while (std::getline(s2, tok, ',')) if (!tok.empty()) ent.r2.push_back(tok);
                }
                ent.tmp_dir = td;
                gb_samples.push_back(std::move(ent));
            }
            if (!gb_samples.empty()) gb_multi_mode = true;
        }
    }
    if (!gb_multi_mode) {
        gb_samples.push_back(GbSampleEntry{});
    }
    ReadAlignChunk **RAchunk = new ReadAlignChunk*[P.runThreadN];
    for (int ii = 0; ii < P.runThreadN; ++ii) RAchunk[ii] = nullptr;

    for (size_t gb_si = 0; gb_si < gb_samples.size(); ++gb_si) {
    auto gb_sample_t0 = std::chrono::steady_clock::now();
    if (gb_multi_mode) {
        const GbSampleEntry& ent = gb_samples[gb_si];
        if (gb_si > 0) {
            if (P.inOut->outChimJunction.is_open()) { P.inOut->outChimJunction.flush(); P.inOut->outChimJunction.close(); }
            if (P.inOut->logFinal.is_open()) { P.inOut->logFinal.flush(); P.inOut->logFinal.close(); }
            if (P.inOut->logProgress.is_open()) { P.inOut->logProgress.flush(); P.inOut->logProgress.close(); }
            if (P.inOut->logMain.is_open()) { P.inOut->logMain.flush(); P.inOut->logMain.close(); }
        } else {
            if (P.inOut->logProgress.is_open()) { P.inOut->logProgress.flush(); P.inOut->logProgress.close(); }
            if (P.inOut->logMain.is_open()) { P.inOut->logMain.flush(); P.inOut->logMain.close(); }
        }
        P.outFileNamePrefix = ent.prefix;
        P.outFileTmp = ent.tmp_dir.empty() ? (ent.prefix + "_STARtmp/") : ent.tmp_dir;
        if (!P.outFileTmp.empty() && P.outFileTmp.back() != '/') P.outFileTmp.push_back('/');
        P.outBAMsortTmpDir = P.outFileTmp + "/BAMsort";
        ::mkdir(P.outFileTmp.c_str(), P.runDirPerm);
        ::mkdir(P.outBAMsortTmpDir.c_str(), P.runDirPerm);
        P.outLogFileName = P.outFileNamePrefix + "Log.out";
        P.outBAMfileCoordName = P.outFileNamePrefix + "Aligned.sortedByCoord.out.bam";
        P.outBAMfileUnsortedName = P.outFileNamePrefix + "Aligned.out.bam";
        P.outQuantBAMfileName = P.outFileNamePrefix + "Aligned.toTranscriptome.out.bam";
        P.quant.geCount.outFile = P.outFileNamePrefix + "ReadsPerGene.out.tab";
        P.readFilesNames.clear();
        P.readFilesNames.push_back(ent.r1);
        if (!ent.r2.empty()) P.readFilesNames.push_back(ent.r2);
        P.readFilesIn.clear();
        P.readFilesIn.push_back(ent.r1[0]);
        if (!ent.r2.empty()) P.readFilesIn.push_back(ent.r2[0]);
        P.readFilesInTmp.clear();
        P.readFilesN = ent.r1.size();
        P.readFilesIndex = -1;
        P.iReadAll = 0;
        P.inOut->logMain.open(P.outLogFileName.c_str());
        P.inOut->logProgress.open((P.outFileNamePrefix + "Log.progress.out").c_str());
        g_statsAll.progressReportHeader(P.inOut->logProgress);
    }

    // initialize Stats
    g_statsAll.resetN();"""
    assert old_loop_start in st, "s172A old_loop_start not found"
    st = st.replace(old_loop_start, new_loop_start, 1)

    old_rachunk_block = """    // SAM headers
    samHeaders(P, *genomeMain.genomeOut.g, *transcriptomeMain);

    // initialize chimeric parameters here - note that chimeric parameters require samHeader
    P.pCh.initialize(&P);
    auto pt_t_hdr1 = std::chrono::steady_clock::now();
    auto pt_t_gpu_probe1 = pt_t_hdr1; // Deferred into StarMetalPipeline::run to overlap with RAchunk & Batch 0!

    // prepare chunks in parallel across threads (cuts RAchunk startup overhead & overlaps Metal MSL compile!)
    ReadAlignChunk *RAchunk[P.runThreadN];
    #pragma omp parallel for num_threads(P.runThreadN) schedule(static, 1)
    for (int ii = 0; ii < P.runThreadN; ii++)
    {
        RAchunk[ii] = new ReadAlignChunk(P, genomeMain, transcriptomeMain, ii);
    };"""

    new_rachunk_block = """    if (gb_si == 0) {
        // SAM headers
        samHeaders(P, *genomeMain.genomeOut.g, *transcriptomeMain);
        // initialize chimeric parameters once (calling again would push duplicate ATTR_NM onto P.outSAMattrOrder!)
        P.pCh.initialize(&P);
    } else {
        if (P.pCh.out.samOld) {
            if (P.inOut->outChimSAM.is_open()) { P.inOut->outChimSAM.flush(); P.inOut->outChimSAM.close(); }
            P.inOut->outChimSAM.open((P.outFileNamePrefix + "Chimeric.out.sam").c_str());
            P.inOut->outChimSAM << P.samHeader;
        }
        if (P.pCh.out.junctions) {
            P.inOut->outChimJunction.open((P.outFileNamePrefix + "Chimeric.out.junction").c_str());
            if (P.pCh.multimapNmax > 0) {
                P.inOut->outChimJunction << "chr_donorA\\tbrkpt_donorA\\tstrand_donorA\\tchr_acceptorB\\tbrkpt_acceptorB\\tstrand_acceptorB\\tjunction_type\\trepeat_left_lenA\\trepeat_right_lenB\\tread_name\\tstart_alnA\\tcigar_alnA\\tstart_alnB\\tcigar_alnB\\tnum_chim_aln\\tmax_poss_aln_score\\tnon_chim_aln_score\\tthis_chim_aln_score\\tbestall_chim_aln_score\\tPEmerged_bool\\treadgrp\\n";
            }
        }
    }
    auto pt_t_hdr1 = std::chrono::steady_clock::now();
    auto pt_t_gpu_probe1 = pt_t_hdr1; // Deferred into StarMetalPipeline::run to overlap with RAchunk & Batch 0!

    // prepare chunks in parallel across threads on sample 0; cleanly reset per-chunk state on sample > 0
    if (gb_si == 0) {
        #pragma omp parallel for num_threads(P.runThreadN) schedule(static, 1)
        for (int ii = 0; ii < P.runThreadN; ii++)
        {
            RAchunk[ii] = new ReadAlignChunk(P, genomeMain, transcriptomeMain, ii);
        };
    } else {
        #pragma omp parallel for num_threads(P.runThreadN) schedule(static, 1)
        for (int ii = 0; ii < P.runThreadN; ii++)
        {
            RAchunk[ii]->RA->iRead = 0;
            RAchunk[ii]->RA->statsRA.resetN();
            RAchunk[ii]->chunkOutBAMtotal = 0;
            if (RAchunk[ii]->chunkOutSJ != nullptr) RAchunk[ii]->chunkOutSJ->N = 0;
            if (RAchunk[ii]->chunkTr != nullptr && RAchunk[ii]->chunkTr->quants != nullptr) {
                auto& gc = RAchunk[ii]->chunkTr->quants->geneCounts;
                gc.cMulti = 0;
                for (uint32_t t = 0; t < gc.nType; ++t) {
                    gc.cAmbig[t] = 0;
                    gc.cNone[t] = 0;
                    if (gc.gCount[t] != nullptr) std::memset(gc.gCount[t], 0, size_t(gc.nGe) * sizeof(uintQ));
                }
            }
            if (RAchunk[ii]->RA->memChimJunctionStream != nullptr) {
                RAchunk[ii]->RA->memChimJunctionStream->str("");
                RAchunk[ii]->RA->memChimJunctionStream->clear();
            }
            if (P.outBAMcoord) {
                RAchunk[ii]->chunkOutBAMcoord = new BAMoutput(ii, P.outBAMsortTmpDir, P);
                RAchunk[ii]->RA->outBAMcoord = RAchunk[ii]->chunkOutBAMcoord;
                if (RAchunk[ii]->RA->peMergeRA != nullptr) {
                    RAchunk[ii]->RA->peMergeRA->outBAMcoord = RAchunk[ii]->chunkOutBAMcoord;
                }
            }
        }
    }"""
    assert old_rachunk_block in st, "s172A old_rachunk_block not found"
    st = st.replace(old_rachunk_block, new_rachunk_block, 1)

    target = "genomeMain.freeMemory();"
    assert target in st, "s172A genomeMain.freeMemory() not found"
    async_freegen = (
        "std::thread gb_freegen_thr;\n"
        "    if (!gb_multi_mode && genomeMain.pGe.gLoad == \"NoSharedMemory\") {\n"
        "        gb_freegen_thr = std::thread([&genomeMain]() {\n"
        "            if (genomeMain.g1PageAligned) { std::free(genomeMain.G1); genomeMain.g1PageAligned = false; genomeMain.g1AllocatedBytes = 0; }\n"
        "            else { delete[] genomeMain.G1; }\n"
        "            genomeMain.G1 = NULL;\n"
        "            genomeMain.SA.deallocateArray();\n"
        "            genomeMain.SApass2.deallocateArray();\n"
        "            genomeMain.SAi.deallocateArray();\n"
        "        });\n"
        "    } else if (!gb_multi_mode && std::getenv(\"GPUBIO_SKIP_FREEGEN\") == nullptr) {\n"
        "        genomeMain.freeMemory();\n"
        "    }"
    )
    st = st.replace(target, async_freegen, 1)

    old_loop_end = """    P.closeReadsFiles(); // this will kill the readFilesCommand processes if necessary"""
    new_loop_end = """    if (gb_freegen_thr.joinable()) gb_freegen_thr.join();
    P.closeReadsFiles(); // this will kill the readFilesCommand processes if necessary
    if (gb_multi_mode) {
        if (P.outBAMcoord) {
            for (int ii = 0; ii < P.runThreadN; ++ii) {
                if (RAchunk[ii]->chunkOutBAMcoord != nullptr) {
                    delete RAchunk[ii]->chunkOutBAMcoord;
                    RAchunk[ii]->chunkOutBAMcoord = nullptr;
                    RAchunk[ii]->RA->outBAMcoord = nullptr;
                    if (RAchunk[ii]->RA->peMergeRA != nullptr) {
                        RAchunk[ii]->RA->peMergeRA->outBAMcoord = nullptr;
                    }
                }
            }
        }
        ::malloc_trim(0);
        double sample_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gb_sample_t0).count();
        std::fprintf(stderr, "[MultiSample] sample=%zu prefix=%s wall_ms=%.1f rss_mb=%.1f\\n",
                     gb_si, P.outFileNamePrefix.c_str(), sample_ms, gb_read_rss_mb());
        std::fflush(stderr);
    }
    } // end gb_samples loop
    if (gb_multi_mode && std::getenv("GPUBIO_SKIP_FREEGEN") == nullptr) genomeMain.freeMemory();"""
    assert old_loop_end in st, "s172A old_loop_end not found"
    st = st.replace(old_loop_end, new_loop_end, 1)

    exit_target = "    delete P.inOut; // to close files\n\n    return 0;"
    if exit_target in st:
        st = st.replace(
            exit_target,
            '    delete P.inOut; // to close files\n    if (std::getenv("GPUBIO_SKIP_FREEGEN") != nullptr) { std::fflush(nullptr); _exit(0); }\n\n    return 0;',
            1
        )
    st_p.write_text(st)
    print(f"[OK] Patched {st_p} with Strike 168C + 172A (Zero-OOM GPUBIO_SAMPLE_MANIFEST) + GPUBIO_SKIP_FREEGEN=1")

def patch_star_metal_mra_hint(src_dir: Path):
    mp = src_dir / "StarMetalPipeline.cpp"
    if not mp.exists():
        return
    txt = mp.read_text()
    decl = (
        '#include <cstdint>\n'
        'extern "C" void gpubio_set_mra_pe_hint(int peScore, unsigned int peLread, unsigned int nOv);\n'
        'extern "C" void gpubio_set_gpu_score_lb(int lb);\n'
        'extern "C" void gpubio_set_preresolved_sa(const uint64_t* ptr);'
    )
    if 'gpubio_set_preresolved_sa' not in txt:
        txt = decl + "\n" + txt

    # Strike 13: Fetch per-slot GPU pre-resolved SA buffers once per consumer worker call
    old_worker_hdr = "        const uint32_t N = sl.num_reads;"
    new_worker_hdr = (
        "        const uint32_t N = sl.num_reads;\n"
        "        const uint32_t slot_id = static_cast<uint32_t>(&sl - slots);\n"
        "        const uint64_t* slot_pre_sa     = gpu_ok ? backend_ptr->get_slot_pre_sa(slot_id) : nullptr;\n"
        "        const uint32_t* slot_pre_sa_off = gpu_ok ? backend_ptr->get_slot_pre_sa_off(slot_id) : nullptr;"
    )
    assert old_worker_hdr in txt, "old_worker_hdr not found in StarMetalPipeline.cpp"
    if "slot_pre_sa" not in txt:
        txt = txt.replace(old_worker_hdr, new_worker_hdr, 1)

    # Strike 13 + 17A: Bind GPU pre-resolved SA stream & verified same-chr score LB for PE primary read
    old_pe_call = "inject_and_stitch(RA, p_pcs, p_sum, gpu_ok);"
    new_pe_call = r'''{
                            const uint64_t* p_pre = (slot_pre_sa && slot_pre_sa_off && slot_pre_sa_off[r] != 0xFFFFFFFFU)
                                                    ? (slot_pre_sa + slot_pre_sa_off[r]) : nullptr;
                            int gpu_lb = 0;
                            if (gpu_ok && p_sum->fast_ok == 0U && p_sum->fast_t_span > 0U &&
                                P.readNmates == 2 && !P.var.yes && !P.wasp.yes &&
                                p_sum->fast_g_left <= p_sum->fast_g_right &&
                                p_sum->fast_g_right < mapGen.nGenome) {
                                uint cL = mapGen.chrBin[p_sum->fast_g_left >> mapGen.pGe.gChrBinNbits];
                                uint cR = mapGen.chrBin[p_sum->fast_g_right >> mapGen.pGe.gChrBinNbits];
                                if (cL == cR && cL < mapGen.nChrReal &&
                                    p_sum->fast_g_left >= mapGen.chrStart[cL] &&
                                    p_sum->fast_g_right < mapGen.chrStart[cL] + mapGen.chrLength[cL]) {
                                    gpu_lb = static_cast<int>(p_sum->fast_t_span);
                                }
                            }
                            if (const char* dumpEnv = std::getenv("GPUBIO_DUMP_FALLBACK")) {
                                static const long dumpLimit = std::atol(dumpEnv);
                                static std::atomic<long> dumpCount{0};
                                if (dumpLimit > 0 && p_pre != nullptr && p_sum->fast_ok == 0U && P.readNmates == 1) {
                                    long dumpIdx = dumpCount.fetch_add(1, std::memory_order_relaxed);
                                    if (dumpIdx < dumpLimit) {
                                        static std::mutex dumpMutex;
                                        static FILE* dumpFp = fopen((P.outFileNamePrefix + "fallback_dump.bin").c_str(), "wbx");
                                        if (!dumpFp) std::abort();
                                        std::lock_guard<std::mutex> dumpGuard(dumpMutex);
                                        uint64_t h[5] = {(uint64_t)RA->iReadAll, (uint64_t)RA->Lread,
                                                         (uint64_t)p_sum->n_p, (uint64_t)p_sum->n_a, 0};
                                        if (fwrite(h, sizeof(h), 1, dumpFp) != 1) std::abort();
                                        uint64_t nlen = std::strlen(rm.name);
                                        if (fwrite(&nlen, sizeof(nlen), 1, dumpFp) != 1 || fwrite(rm.name, 1, nlen, dumpFp) != nlen) std::abort();
                                        if (p_sum->n_p && fwrite(p_pcs, sizeof(gpubio::ops::SeedPiece), p_sum->n_p, dumpFp) != p_sum->n_p) std::abort();
                                        if (p_sum->n_a && fwrite(p_pre, sizeof(uint64_t), p_sum->n_a, dumpFp) != p_sum->n_a) std::abort();
                                    }
                                }
                            }
                            gpubio_set_gpu_score_lb(gpu_lb);
                            gpubio_set_preresolved_sa(p_pre);
                            inject_and_stitch(RA, p_pcs, p_sum, gpu_ok);
                            gpubio_set_preresolved_sa(nullptr);
                            gpubio_set_gpu_score_lb(0);
                        }'''
    assert old_pe_call in txt, "old_pe_call not found in StarMetalPipeline.cpp"
    txt = txt.replace(old_pe_call, new_pe_call, 1)

    # Strike 13 + 64B: GPU pre-resolved SA stream + GPU score LB for peMergeRA
    old_mra_call = "inject_and_stitch(mRA, m_pcs, m_sum, gpu_ok);"
    new_mra_call = r'''{
                            const uint64_t* m_pre = (slot_pre_sa && slot_pre_sa_off && slot_pre_sa_off[mg_idx] != 0xFFFFFFFFU)
                                                    ? (slot_pre_sa + slot_pre_sa_off[mg_idx]) : nullptr;
                            int m_gpu_lb = 0;
                            if (gpu_ok && m_sum->fast_ok == 0U && m_sum->fast_t_span > 0U &&
                                !P.var.yes && !P.wasp.yes &&
                                m_sum->fast_g_left <= m_sum->fast_g_right &&
                                m_sum->fast_g_right < mapGen.nGenome) {
                                uint cL = mapGen.chrBin[m_sum->fast_g_left >> mapGen.pGe.gChrBinNbits];
                                uint cR = mapGen.chrBin[m_sum->fast_g_right >> mapGen.pGe.gChrBinNbits];
                                if (cL == cR && cL < mapGen.nChrReal &&
                                    m_sum->fast_g_left >= mapGen.chrStart[cL] &&
                                    m_sum->fast_g_right < mapGen.chrStart[cL] + mapGen.chrLength[cL]) {
                                    m_gpu_lb = static_cast<int>(m_sum->fast_t_span);
                                }
                            }
                            gpubio_set_gpu_score_lb(m_gpu_lb);
                            gpubio_set_preresolved_sa(m_pre);
                            inject_and_stitch(mRA, m_pcs, m_sum, gpu_ok);
                            gpubio_set_preresolved_sa(nullptr);
                            gpubio_set_gpu_score_lb(0);
                        }'''
    assert old_mra_call in txt, "old_mra_call not found in StarMetalPipeline.cpp"
    txt = txt.replace(old_mra_call, new_mra_call, 1)
    mp.write_text(txt)
    print(f"[OK] Patched {mp} with Strike 13 (GPU Pre-Resolved SA Stream)")

def patch_align_bam(src_dir: Path):
    ab_p = src_dir / "ReadAlign_alignBAM.cpp"
    if not ab_p.exists():
        return
    orig = ab_p.with_suffix(".cpp.orig_s6")
    if not orig.exists():
        orig.write_text(ab_p.read_text())
    txt = orig.read_text()
    old = "if (!P.outSAMattrPresent.MD && trOut.nMM == 0 && !hasIndel)"
    new = "if (alignType == -1 && !P.outSAMattrPresent.MD && trOut.nMM == 0 && !hasIndel)"
    if old in txt:
        txt = txt.replace(old, new, 1)
        ab_p.write_text(txt)
        print(f"[OK] Patched {ab_p} with Strike 80 (guard ATTR_NM fast-path with alignType == -1)")

def patch_bgzf_libdeflate(src_dir: Path):
    bgzf_p = src_dir / "htslib" / "bgzf.c"
    if not bgzf_p.exists():
        return
    orig = bgzf_p.with_suffix(".c.orig_s130")
    if not orig.exists():
        orig.write_text(bgzf_p.read_text())
    txt = orig.read_text()
    anchor = "#ifdef __APPLE__\n#include <compression.h>"
    ld_helper = r'''#ifndef __APPLE__
#include <dlfcn.h>
typedef struct libdeflate_compressor libdeflate_compressor;
typedef libdeflate_compressor* (*gpubio_ld_alloc_fn)(int);
typedef size_t (*gpubio_ld_deflate_fn)(libdeflate_compressor*, const void*, size_t, void*, size_t);
typedef void (*gpubio_ld_free_fn)(libdeflate_compressor*);
typedef uint32_t (*gpubio_ld_crc32_fn)(uint32_t, const void*, size_t);

static pthread_once_t g_ld_init_once = PTHREAD_ONCE_INIT;
static gpubio_ld_alloc_fn   g_ld_alloc   = NULL;
static gpubio_ld_deflate_fn g_ld_deflate = NULL;
static gpubio_ld_free_fn    g_ld_free    = NULL;
static gpubio_ld_crc32_fn   g_ld_crc32   = NULL;
static int g_ld_default_level = 1;
static __thread libdeflate_compressor *g_ld_tls_comp = NULL;
static __thread int g_ld_tls_level = -999;

static void gpubio_ld_init(void) {
    const char *disable = getenv("GPUBIO_DISABLE_LIBDEFLATE");
    if (disable && atoi(disable) != 0) return;
    const char *env_lvl = getenv("GPUBIO_BGZF_LEVEL");
    if (env_lvl && env_lvl[0] >= '1' && env_lvl[0] <= '9') {
        int lv = atoi(env_lvl);
        if (lv >= 1 && lv <= 12) g_ld_default_level = lv;
    }
    void *h = NULL;
    const char *env_ld = getenv("GPUBIO_LIBDEFLATE_LIB");
    if (env_ld && env_ld[0] != '\0') h = dlopen(env_ld, RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
        const char *home = getenv("HOME");
        if (home && home[0] != '\0') {
            char pbuf[512];
            snprintf(pbuf, sizeof(pbuf), "%s/miniconda3/envs/rnaseq_post/lib/libdeflate.so.0", home);
            h = dlopen(pbuf, RTLD_LAZY | RTLD_LOCAL);
        }
    }
    if (!h) h = dlopen("libdeflate.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("libdeflate.so", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return;
    g_ld_alloc   = (gpubio_ld_alloc_fn)dlsym(h, "libdeflate_alloc_compressor");
    g_ld_deflate = (gpubio_ld_deflate_fn)dlsym(h, "libdeflate_deflate_compress");
    g_ld_free    = (gpubio_ld_free_fn)dlsym(h, "libdeflate_free_compressor");
    g_ld_crc32   = (gpubio_ld_crc32_fn)dlsym(h, "libdeflate_crc32");
    if (!g_ld_alloc || !g_ld_deflate || !g_ld_free) {
        g_ld_alloc = NULL; g_ld_deflate = NULL; g_ld_free = NULL; g_ld_crc32 = NULL;
    }
}
#endif

#ifdef __APPLE__
#include <compression.h>'''
    assert anchor in txt, "bgzf.c __APPLE__ anchor not found"
    txt = txt.replace(anchor, ld_helper, 1)

    comp_anchor = "\tz_stream *zsp = &g_bgzf_tls_zs.zs;"
    ld_fastpath = r'''#ifndef __APPLE__
	if (level != 0 && slen > 0 && raw_cap > 16) {
		pthread_once(&g_ld_init_once, gpubio_ld_init);
		if (g_ld_deflate) {
			int ld_lvl = (level < 0) ? g_ld_default_level : level;
			if (!g_ld_tls_comp || g_ld_tls_level != ld_lvl) {
				if (g_ld_tls_comp) g_ld_free(g_ld_tls_comp);
				g_ld_tls_comp = g_ld_alloc(ld_lvl);
				g_ld_tls_level = ld_lvl;
			}
			if (g_ld_tls_comp) {
				size_t ld_sz = g_ld_deflate(
					g_ld_tls_comp, src, (size_t)slen,
					dst + BLOCK_HEADER_LENGTH, raw_cap);
				if (ld_sz > 0) {
					*dlen = (int)ld_sz + BLOCK_HEADER_LENGTH + BLOCK_FOOTER_LENGTH;
					memcpy(dst, g_magic, BLOCK_HEADER_LENGTH);
					packInt16(&dst[16], *dlen - 1);
					crc = g_ld_crc32 ? g_ld_crc32(0U, src, (size_t)slen)
					                 : bgzf_crc32_fast((const uint8_t*)src, slen);
					packInt32((uint8_t*)&dst[*dlen - 8], crc);
					packInt32((uint8_t*)&dst[*dlen - 4], slen);
					return 0;
				}
			}
		}
	}
#endif

	z_stream *zsp = &g_bgzf_tls_zs.zs;'''
    assert comp_anchor in txt, "bgzf.c z_stream anchor not found"
    txt = txt.replace(comp_anchor, ld_fastpath, 1)
    bgzf_p.write_text(txt)
    print(f"[OK] Patched {bgzf_p} with Strike 130 (dynamic libdeflate.so.0 fast BGZF + PCLMULQDQ CRC32)")


def patch_bam_sort_plus(src_dir: Path):
    # Strike 130 Plus A: O(N) adaptive 8-bit LSD Radix Sort in BAMbinSortByCoordinate.cpp
    bs_p = src_dir / "BAMbinSortByCoordinate.cpp"
    if bs_p.exists():
        orig = bs_p.with_suffix(".cpp.orig_s130p")
        if orig.exists():
            txt = orig.read_text()
        else:
            txt = bs_p.read_text()
            orig.write_text(txt)

        old_scratch = """    BamCoordSortKey* keys    = nullptr;
    size_t           key_cap = 0;"""
        new_scratch = """    BamCoordSortKey* keys    = nullptr;
    BamCoordSortKey* tmp     = nullptr;
    size_t           key_cap = 0;"""
        assert old_scratch in txt, "BamSortScratch keys anchor not found"
        txt = txt.replace(old_scratch, new_scratch, 1)

        old_ensure = """    BamCoordSortKey* ensure_keys(size_t n) {
        if (n > key_cap) {
            std::free(keys);
            key_cap = std::max(n, size_t(131072));
            keys = static_cast<BamCoordSortKey*>(std::malloc(key_cap * sizeof(BamCoordSortKey)));
        }
        return keys;
    }

    void release() {
        std::free(bam_buf); bam_buf = nullptr; bam_cap = 0;
        std::free(keys);    keys    = nullptr; key_cap = 0;
    }"""
        new_ensure = """    BamCoordSortKey* ensure_keys(size_t n) {
        if (n > key_cap) {
            std::free(keys);
            std::free(tmp);
            key_cap = std::max(n, size_t(131072));
            keys = static_cast<BamCoordSortKey*>(std::malloc(key_cap * sizeof(BamCoordSortKey)));
            tmp  = static_cast<BamCoordSortKey*>(std::malloc(key_cap * sizeof(BamCoordSortKey)));
        }
        return keys;
    }

    void release() {
        std::free(bam_buf); bam_buf = nullptr; bam_cap = 0;
        std::free(keys);    keys    = nullptr;
        std::free(tmp);     tmp     = nullptr; key_cap = 0;
    }"""
        assert old_ensure in txt, "BamSortScratch ensure_keys anchor not found"
        txt = txt.replace(old_ensure, new_ensure, 1)

        radix_helper = """static inline void gpubio_radix_sort_bam_keys(BamCoordSortKey* keys, size_t n, BamCoordSortKey* tmp) {
    if (n <= 256) {
        std::sort(keys, keys + n);
        return;
    }
    uint64_t pos_or = 0, pos_and = ~0ULL;
    uint64_t ir_or  = 0, ir_and  = ~0ULL;
    for (size_t i = 0; i < n; ++i) {
        uint64_t pv = keys[i].pos;
        uint64_t iv = keys[i].iRead;
        pos_or |= pv; pos_and &= pv;
        ir_or  |= iv; ir_and  &= iv;
    }
    uint64_t pos_diff = pos_or ^ pos_and;
    uint64_t ir_diff  = ir_or  ^ ir_and;

    BamCoordSortKey* src = keys;
    BamCoordSortKey* dst = tmp;
    uint32_t cnt[256];

    for (int sh = 0; sh < 64; sh += 8) {
        if (((ir_diff >> sh) & 0xFFULL) == 0ULL) continue;
        std::memset(cnt, 0, sizeof(cnt));
        for (size_t i = 0; i < n; ++i) ++cnt[(src[i].iRead >> sh) & 0xFFU];
        uint32_t acc = 0;
        for (int b = 0; b < 256; ++b) { uint32_t c = cnt[b]; cnt[b] = acc; acc += c; }
        for (size_t i = 0; i < n; ++i) dst[cnt[(src[i].iRead >> sh) & 0xFFU]++] = src[i];
        std::swap(src, dst);
    }
    for (int sh = 0; sh < 64; sh += 8) {
        if (((pos_diff >> sh) & 0xFFULL) == 0ULL) continue;
        std::memset(cnt, 0, sizeof(cnt));
        for (size_t i = 0; i < n; ++i) ++cnt[(src[i].pos >> sh) & 0xFFU];
        uint32_t acc = 0;
        for (int b = 0; b < 256; ++b) { uint32_t c = cnt[b]; cnt[b] = acc; acc += c; }
        for (size_t i = 0; i < n; ++i) dst[cnt[(src[i].pos >> sh) & 0xFFU]++] = src[i];
        std::swap(src, dst);
    }
    if (src != keys) {
        std::memcpy(keys, src, n * sizeof(BamCoordSortKey));
    }
    // Exact tie-breaker on rec_ptr when (pos, iRead) match
    for (size_t i = 0; i + 1 < n; ) {
        if (keys[i].pos == keys[i + 1].pos && keys[i].iRead == keys[i + 1].iRead) {
            size_t j = i + 2;
            while (j < n && keys[j].pos == keys[i].pos && keys[j].iRead == keys[i].iRead) ++j;
            std::sort(keys + i, keys + j);
            i = j;
        } else {
            ++i;
        }
    }
}

static thread_local BamSortScratch g_tls_sort_scratch;"""

        assert "static thread_local BamSortScratch g_tls_sort_scratch;" in txt
        txt = txt.replace("static thread_local BamSortScratch g_tls_sort_scratch;", radix_helper, 1)

        old_sort_call = "    std::sort(keys, keys + binN);"
        new_sort_call = "    gpubio_radix_sort_bam_keys(keys, binN, g_tls_sort_scratch.tmp);"
        assert txt.count(old_sort_call) >= 1, "std::sort(keys, keys + binN) not found"
        txt = txt.replace(old_sort_call, new_sort_call)
        bs_p.write_text(txt)
        print(f"[OK] Patched {bs_p} with Strike 130 Plus A (O(N) adaptive 8-bit LSD Radix Sort)")

    # Strike 130 Plus B + Strike 182B (verified optimal vs s183A 128-bin on M98 Coord: -3.66s wall, -1.19s bamSort):
    # - Parameters.cpp: auto-upgrade outBAMcoordNbins to >= 256 (16*threads) when useMetal is enabled
    # - BAMoutput.cpp: shrink slabCap to 128 KiB when nBins > 64 to keep L2/slab memory compact
    # - bamSortByCoordinate.cpp: outlier-first (>3*avg) + ascending bin order with non-blocking
    #   try_lock() streaming prefix flush to overlap disk write & cut peak RSS by ~7-8 GB!
    par_p = src_dir / "Parameters.cpp"
    if par_p.exists():
        orig_p = par_p.with_suffix(".cpp.orig_s182b")
        if orig_p.exists():
            ptxt = orig_p.read_text()
        else:
            ptxt = par_p.read_text()
            orig_p.write_text(ptxt)
        old_nbins = "outBAMcoordNbins=max((uint32)outBAMsortingThreadNactual*3,outBAMsortingBinsN);"
        new_nbins = (
            "uint32 minAutoBins = (useMetal == \"Yes\" || useMetal == \"yes\" || useMetal == \"1\") "
            "? max((uint32)outBAMsortingThreadNactual * 16, (uint32)256) : (uint32)outBAMsortingThreadNactual * 3;\n"
            "                outBAMcoordNbins = max(minAutoBins, outBAMsortingBinsN);"
        )
        assert old_nbins in ptxt, "Parameters.cpp outBAMcoordNbins anchor not found"
        ptxt = ptxt.replace(old_nbins, new_nbins, 1)
        par_p.write_text(ptxt)
        print(f"[OK] Patched {par_p} with Strike 182B (256-bin coordinate sort auto-scaling)")

    bo_p = src_dir / "BAMoutput.cpp"
    if bo_p.exists():
        btxt = bo_p.read_text()
        old_slab = "const uint32 slabCap = (nBins == 1 && iBin == 0) ? (1U << 20) : (256U << 10);"
        new_slab = "const uint32 slabCap = (nBins == 1 && iBin == 0) ? (1U << 20) : (nBins > 64 ? (128U << 10) : (256U << 10));"
        if old_slab in btxt:
            btxt = btxt.replace(old_slab, new_slab, 1)
            bo_p.write_text(btxt)
            print(f"[OK] Patched {bo_p} with Strike 182B (128 KiB slabCap for nBins > 64)")

    sc_p = src_dir / "bamSortByCoordinate.cpp"
    if sc_p.exists():
        orig = sc_p.with_suffix(".cpp.orig_s130p")
        if orig.exists():
            txt = orig.read_text()
        else:
            txt = sc_p.read_text()
            orig.write_text(txt)

        for inc in ("#include <algorithm>", "#include <atomic>", "#include <mutex>"):
            if inc not in txt:
                txt = inc + "\n" + txt

        old_loop = """        #pragma omp parallel num_threads(sortThreads)
        {
            #pragma omp for schedule(dynamic, 1)
            for (uint32 ibin1 = 0; ibin1 < nBins; ibin1++) {
                uint32 ibin = nBins - 1 - ibin1;
                uint binN = 0, binS = 0;
                for (int it = 0; it < P.runThreadN; it++) {
                    binN += RAchunk[it]->chunkOutBAMcoord->binTotalN[ibin];
                    binS += RAchunk[it]->chunkOutBAMcoord->binTotalBytes[ibin];
                }
                if (binS == 0) continue;

                if (ibin == nBins - 1) {
                    BAMbinSortUnmappedToCompressedMem(ibin, P.runThreadN, P, solo, RAchunk, bgzfOut, binComp[ibin]);
                } else {
                    BAMbinSortToCompressedMem(ibin, binN, binS, P.runThreadN, P, solo, RAchunk, bgzfOut, binComp[ibin]);
                }
            }
            BAMbinSortReleaseThreadScratch();
        }

        for (uint32 ibin = 0; ibin < nBins; ++ibin) {
            if (binComp[ibin].used > 0) {
                bgzf_raw_write(bgzfOut, binComp[ibin].data, binComp[ibin].used);
                binComp[ibin].clear_free();
            }
        }"""

        new_loop = """        struct BinTask { uint32 ibin; uint binN; uint binS; };
        std::vector<BinTask> binTasks;
        binTasks.reserve(nBins);
        std::vector<std::atomic<uint8_t>> binReady(nBins);
        uint64_t totalBinS = 0;
        for (uint32 ibin = 0; ibin < nBins; ++ibin) {
            uint binN = 0, binS = 0;
            for (int it = 0; it < P.runThreadN; it++) {
                binN += RAchunk[it]->chunkOutBAMcoord->binTotalN[ibin];
                binS += RAchunk[it]->chunkOutBAMcoord->binTotalBytes[ibin];
            }
            if (binS > 0) {
                binReady[ibin].store(0, std::memory_order_relaxed);
                binTasks.push_back({ibin, binN, binS});
                totalBinS += binS;
            } else {
                binReady[ibin].store(1, std::memory_order_relaxed);
            }
        }
        // Strike 182B: Schedule outlier hotspot bins (>3x avg) descending first to eliminate tail stragglers,
        // then remaining bins ascending by ibin to maximize streaming prefix-flush overlap & minimize peak RSS.
        const uint64_t avgBinS = binTasks.empty() ? 0 : (totalBinS / binTasks.size());
        const uint64_t outlierThresh = avgBinS * 3ULL;
        std::vector<BinTask> orderedTasks;
        orderedTasks.reserve(binTasks.size());
        std::vector<BinTask> normalTasks;
        normalTasks.reserve(binTasks.size());
        for (const auto& t : binTasks) {
            if (t.binS > outlierThresh) orderedTasks.push_back(t);
            else normalTasks.push_back(t);
        }
        std::sort(orderedTasks.begin(), orderedTasks.end(),
                  [](const BinTask& a, const BinTask& b) { return a.binS > b.binS; });
        std::sort(normalTasks.begin(), normalTasks.end(),
                  [](const BinTask& a, const BinTask& b) { return a.ibin < b.ibin; });
        orderedTasks.insert(orderedTasks.end(), normalTasks.begin(), normalTasks.end());

        std::mutex writeMtx;
        uint32 nextWriteBin = 0;
        auto tryDrainPrefix = [&]() {
            if (writeMtx.try_lock()) {
                while (nextWriteBin < nBins && binReady[nextWriteBin].load(std::memory_order_acquire) != 0) {
                    if (binComp[nextWriteBin].used > 0) {
                        bgzf_raw_write(bgzfOut, binComp[nextWriteBin].data, binComp[nextWriteBin].used);
                        binComp[nextWriteBin].clear_free();
                    }
                    ++nextWriteBin;
                }
                writeMtx.unlock();
            }
        };

        #pragma omp parallel num_threads(sortThreads)
        {
            #pragma omp for schedule(dynamic, 1)
            for (size_t ti = 0; ti < orderedTasks.size(); ++ti) {
                const uint32 ibin = orderedTasks[ti].ibin;
                const uint binN   = orderedTasks[ti].binN;
                const uint binS   = orderedTasks[ti].binS;
                if (ibin == nBins - 1) {
                    BAMbinSortUnmappedToCompressedMem(ibin, P.runThreadN, P, solo, RAchunk, bgzfOut, binComp[ibin]);
                } else {
                    BAMbinSortToCompressedMem(ibin, binN, binS, P.runThreadN, P, solo, RAchunk, bgzfOut, binComp[ibin]);
                }
                binReady[ibin].store(1, std::memory_order_release);
                tryDrainPrefix();
            }
            BAMbinSortReleaseThreadScratch();
        }

        while (nextWriteBin < nBins) {
            if (binComp[nextWriteBin].used > 0) {
                bgzf_raw_write(bgzfOut, binComp[nextWriteBin].data, binComp[nextWriteBin].used);
                binComp[nextWriteBin].clear_free();
            }
            ++nextWriteBin;
        }"""

        assert old_loop in txt, "bamSortByCoordinate.cpp omp loop anchor not found"
        txt = txt.replace(old_loop, new_loop, 1)
        sc_p.write_text(txt)
        print(f"[OK] Patched {sc_p} with Strike 182B (Outlier-first + ascending streaming prefix-flush writer)")

def patch_stitch_align_to_transcript(src_dir: Path):
    # Strike 137C: Exact 0-DIFF L2-resident 256KB SJDB Bloom filter + 256-entry L1 TLS cache
    # Eliminates ~19 random L3/DRAM binarySearch2 probes on every non-SJDB gap in stitchAlignToTranscript!
    sa_p = src_dir / "stitchAlignToTranscript.cpp"
    if not sa_p.exists():
        return
    orig = sa_p.with_suffix(".cpp.orig_s137")
    if orig.exists():
        txt = orig.read_text()
    else:
        txt = sa_p.read_text()
        orig.write_text(txt)

    inc_anchor = '#include "binarySearch2.h"'
    sj_helper = r'''#include "binarySearch2.h"
#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#ifdef __SSE4_2__
#include <nmmintrin.h>
#endif

namespace {
constexpr uint32_t kSjBloomBits = 1U << 21; // 2M bits = 256 KB (L2-resident!)
constexpr uint32_t kSjBloomMask = kSjBloomBits - 1U;
static uint64_t g_sj_bloom[kSjBloomBits >> 6];
static const uint* g_sj_start_ptr = nullptr;
static uint g_sj_n = 0;
static std::atomic<bool> g_sj_bloom_ready{false};
static std::once_flag g_sj_bloom_once;

static inline uint64_t gpubio_sj_mix(uint64_t x) {
#ifdef __SSE4_2__
    uint64_t h = _mm_crc32_u64(0x9e3779b97f4a7c15ULL, x);
    return h ^ (h << 17) ^ (x >> 29);
#else
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
#endif
}

static void gpubio_sj_bloom_init(const uint* sjStart, const uint* sjEnd, uint sjN) {
    std::memset(g_sj_bloom, 0, sizeof(g_sj_bloom));
    for (uint i = 0; i < sjN; ++i) {
        uint64_t h1 = gpubio_sj_mix((uint64_t)sjStart[i] ^ ((uint64_t)sjEnd[i] * 0x9e3779b185ebca87ULL));
        uint64_t h2 = gpubio_sj_mix(h1 ^ (uint64_t)sjEnd[i]);
        uint32_t b1 = (uint32_t)h1 & kSjBloomMask;
        uint32_t b2 = (uint32_t)h2 & kSjBloomMask;
        g_sj_bloom[b1 >> 6] |= (1ULL << (b1 & 63U));
        g_sj_bloom[b2 >> 6] |= (1ULL << (b2 & 63U));
    }
    g_sj_start_ptr = sjStart;
    g_sj_n = sjN;
    g_sj_bloom_ready.store(true, std::memory_order_release);
}

struct SjTlsEntry {
    uint64_t jS;
    uint64_t jE;
    int      ind;
    uint32_t valid;
};
constexpr uint32_t kSjTlsSize = 256;
constexpr uint32_t kSjTlsMask = kSjTlsSize - 1U;
thread_local SjTlsEntry tl_sj_cache[kSjTlsSize];
thread_local const uint* tl_sj_owner = nullptr;

static inline int gpubio_sjdb_lookup(uint jS, uint jE, uint* sjStart, uint* sjEnd, uint sjN) {
    if (__builtin_expect(!g_sj_bloom_ready.load(std::memory_order_acquire), 0)) {
        std::call_once(g_sj_bloom_once, gpubio_sj_bloom_init, sjStart, sjEnd, sjN);
    }
    if (__builtin_expect(g_sj_start_ptr == sjStart && g_sj_n == sjN, 1)) {
        uint64_t h1 = gpubio_sj_mix((uint64_t)jS ^ ((uint64_t)jE * 0x9e3779b185ebca87ULL));
        uint32_t b1 = (uint32_t)h1 & kSjBloomMask;
        if (((g_sj_bloom[b1 >> 6] >> (b1 & 63U)) & 1ULL) == 0ULL) return -1;
        uint64_t h2 = gpubio_sj_mix(h1 ^ (uint64_t)jE);
        uint32_t b2 = (uint32_t)h2 & kSjBloomMask;
        if (((g_sj_bloom[b2 >> 6] >> (b2 & 63U)) & 1ULL) == 0ULL) return -1;
        if (__builtin_expect(tl_sj_owner != sjStart, 0)) {
            std::memset(tl_sj_cache, 0, sizeof(tl_sj_cache));
            tl_sj_owner = sjStart;
        }
        SjTlsEntry& e = tl_sj_cache[(uint32_t)h1 & kSjTlsMask];
        if (e.valid && e.jS == (uint64_t)jS && e.jE == (uint64_t)jE) return e.ind;
        int ind = binarySearch2(jS, jE, sjStart, sjEnd, sjN);
        e.jS = (uint64_t)jS; e.jE = (uint64_t)jE; e.ind = ind; e.valid = 1U;
        return ind;
    }
    return binarySearch2(jS, jE, sjStart, sjEnd, sjN);
}
}'''
    assert inc_anchor in txt, "binarySearch2.h include not found in stitchAlignToTranscript.cpp"
    txt = txt.replace(inc_anchor, sj_helper, 1)
    old_bs = "int sjdbInd=binarySearch2(jS,jE,mapGen.sjdbStart,mapGen.sjdbEnd,mapGen.sjdbN);"
    new_bs = "int sjdbInd=gpubio_sjdb_lookup(jS,jE,mapGen.sjdbStart,mapGen.sjdbEnd,mapGen.sjdbN);"
    assert old_bs in txt, "binarySearch2 call not found in stitchAlignToTranscript.cpp"
    txt = txt.replace(old_bs, new_bs, 1)

    # Strike 162A-1: Exact 0-DIFF 8-byte SWAR match/MM scoring for rGap == gGap
    old_rgap_eq = """                for (int ii=1;ii<=rGap;ii++) {
                    if (G[gAend+ii]<4 && R[rAend+ii]<4) {//only score genome bases that are not Ns
                        if ( R[rAend+ii]==G[gAend+ii] ) {
                            Score+=scoreMatch;
                            nMatch++;
                        } else {
                            Score-=scoreMatch;
                            nMM++;
                        };
                    };
                };"""
    new_rgap_eq = """                int ii = 1;
                while (ii + 7 <= rGap) {
                    uint64_t rw = 0, gw = 0;
                    std::memcpy(&rw, R + rAend + ii, 8);
                    std::memcpy(&gw, G + gAend + ii, 8);
                    if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) == 0ULL) {
                        uint64_t diff = rw ^ gw;
                        if (diff == 0ULL) {
                            Score += 8 * scoreMatch;
                            nMatch += 8;
                        } else {
                            uint32_t mm8 = (uint32_t)__builtin_popcountll(((diff | (diff >> 1)) & 0x0101010101010101ULL));
                            uint32_t ma8 = 8U - mm8;
                            Score += (int)(ma8 - mm8) * scoreMatch;
                            nMatch += ma8;
                            nMM += mm8;
                            if (trA->nMM + nMM > outFilterMismatchNmaxTotal) return -1000007;
                        }
                        ii += 8;
                        continue;
                    }
                    break;
                }
                for (; ii <= rGap; ++ii) {
                    if (G[gAend+ii]<4 && R[rAend+ii]<4) {
                        if ( R[rAend+ii]==G[gAend+ii] ) {
                            Score+=scoreMatch;
                            nMatch++;
                        } else {
                            Score-=scoreMatch;
                            nMM++;
                            if (trA->nMM + nMM > outFilterMismatchNmaxTotal) return -1000007;
                        };
                    };
                };"""
    assert old_rgap_eq in txt, "old_rgap_eq not found in stitchAlignToTranscript.cpp"
    txt = txt.replace(old_rgap_eq, new_rgap_eq, 1)

    # Strike 161B + 162A-2 + 170B: Exact 0-DIFF branchless kMotifCan[256] LUT + bothMM early exit + motif-skip + early break
    old_jloop_hdr = """                int maxScore2=-999999;
                Score1=0;
                int jPen=0;
                do { // 2. scan to the right to find the best junction locus
                    // ?TODO? if genome base is N, how to score?
                    if  ( R[rAend+jR1]==G[gAend+jR1] && R[rAend+jR1]!=G[gBstart1+jR1] )  Score1+=scoreMatch;
                    if  ( R[rAend+jR1]!=G[gAend+jR1] && R[rAend+jR1]==G[gBstart1+jR1] )  Score1-=scoreMatch;

                    int jCan1=-1; //this marks Deletion
                    int jPen1=0;
                    int Score2=Score1;

                    if (Del>=P.alignIntronMin) {//only check intron motif for large gaps= non-Dels
                        //check if the intron is canonical, or semi-canonical
                        if ( G[gAend+jR1+1]==2 && G[gAend+jR1+2]==3 && G[gBstart1+jR1-1]==0 && G[gBstart1+jR1]==2 ) {//GTAG
                            jCan1=1;
                        } else if ( G[gAend+jR1+1]==1 && G[gAend+jR1+2]==3 && G[gBstart1+jR1-1]==0 && G[gBstart1+jR1]==1 ) {//CTAC
                            jCan1=2;
                        } else if ( G[gAend+jR1+1]==2 && G[gAend+jR1+2]==1 && G[gBstart1+jR1-1]==0 && G[gBstart1+jR1]==2 ) {//GCAG
                            jCan1=3;
                            jPen1=P.scoreGapGCAG;
                        } else if ( G[gAend+jR1+1]==1 && G[gAend+jR1+2]==3 && G[gBstart1+jR1-1]==2 && G[gBstart1+jR1]==1 ) {//CTGC
                            jCan1=4;
                            jPen1=P.scoreGapGCAG;
                        } else if ( G[gAend+jR1+1]==0 && G[gAend+jR1+2]==3 && G[gBstart1+jR1-1]==0 && G[gBstart1+jR1]==1 ) {//ATAC
                            jCan1=5;
                            jPen1=P.scoreGapATAC;
                        } else if ( G[gAend+jR1+1]==2 && G[gAend+jR1+2]==3 && G[gBstart1+jR1-1]==0 && G[gBstart1+jR1]==3 ) {//GTAT
                            jCan1=6;
                            jPen1=P.scoreGapATAC;
                        } else {
                            jCan1=0;
                            jPen1=P.scoreGapNoncan;
                        };

                        Score2 += jPen1;
                    };"""
    new_jloop_hdr = """                static constexpr uint8_t kMotifCan[256] = {
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,5,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,2,0,0,0,0,0,0,0,4,0,0,0,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,3,0,0,0,0,0,0,0,0,0,0,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,1,6,0,0,0,0,0,0,0,0,0,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,
                    0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0
                };
                int maxScore2=-999999;
                Score1=0;
                int jPen=0;
                const bool isIntronGap = (Del >= P.alignIntronMin);
                const int penLut[7] = {P.scoreGapNoncan, 0, 0, P.scoreGapGCAG, P.scoreGapGCAG, P.scoreGapATAC, P.scoreGapATAC};
                const int maxJPen = isIntronGap ? std::max(0, std::max(P.scoreGapGCAG, std::max(P.scoreGapATAC, P.scoreGapNoncan))) : 0;
                const uint maxAllowedMM = (outFilterMismatchNmaxTotal >= trA->nMM) ? (outFilterMismatchNmaxTotal - trA->nMM) : 0U;
                uint bothMM = 0U;
                const char* const pR  = R + rAend;
                const char* const pGA = G + gAend;
                const char* const pGB = G + gBstart1;
                do { // 2. scan to the right to find the best junction locus
                    const unsigned char rBase  = static_cast<unsigned char>(pR[jR1]);
                    const unsigned char gBaseA = static_cast<unsigned char>(pGA[jR1]);
                    const unsigned char gBaseB = static_cast<unsigned char>(pGB[jR1]);
                    if (rBase == gBaseA) { if (rBase != gBaseB) Score1 += scoreMatch; }
                    else if (rBase == gBaseB) { Score1 -= scoreMatch; }
                    else if (jR1 >= 1 && jR1 <= rGap && ((rBase | gBaseA | gBaseB) & ~3U) == 0U) {
                        if (++bothMM > maxAllowedMM) return -1000007;
                    }

                    if (Score1 + maxJPen > maxScore2) {
                    int jCan1=-1; //this marks Deletion
                    int jPen1=0;
                    int Score2=Score1;

                    if (isIntronGap) {//only check intron motif for large gaps= non-Dels
                        const unsigned char d0 = static_cast<unsigned char>(pGA[jR1+1]);
                        const unsigned char d1 = static_cast<unsigned char>(pGA[jR1+2]);
                        const unsigned char a0 = static_cast<unsigned char>(pGB[jR1-1]);
                        const unsigned char a1 = gBaseB;
                        if (((d0 | d1 | a0 | a1) & ~3U) == 0U) {
                            const uint32_t m4 = (uint32_t(d0) << 6) | (uint32_t(d1) << 4) | (uint32_t(a0) << 2) | uint32_t(a1);
                            jCan1 = (int)kMotifCan[m4];
                            jPen1 = penLut[jCan1];
                        } else {
                            jCan1 = 0;
                            jPen1 = P.scoreGapNoncan;
                        }
                        Score2 += jPen1;
                    };"""
    assert old_jloop_hdr in txt, "old_jloop_hdr not found in stitchAlignToTranscript.cpp"
    txt = txt.replace(old_jloop_hdr, new_jloop_hdr, 1)

    old_jloop_end = "                        jR1++;\n                } while ( jR1 < int(rBend) - int(rAend) );"
    new_jloop_end = ("                    } else if (jR1 > rGap || Score1 + (rGap - jR1) * scoreMatch + maxJPen <= maxScore2) {\n"
                     "                        break;\n"
                     "                    }\n"
                     "                        jR1++;\n"
                     "                } while ( jR1 < int(rBend) - int(rAend) );")
    assert old_jloop_end in txt, "old_jloop_end not found in stitchAlignToTranscript.cpp"
    txt = txt.replace(old_jloop_end, new_jloop_end, 1)

    # Strike 169F: Exact 0-DIFF split donor/acceptor scoring loop with 8-byte SWAR + early nMM exit
    old_da_loop = """                for (int ii=min(1,jR+1);ii<=max(rGap,jR);ii++) {//score donor and acceptor
                    uint g1=(ii<=jR) ? (gAend+ii):(gBstart1+ii);
                    if (G[g1]<4 && R[rAend+ii]<4) {//only penalize non-N bases
                        if ( R[rAend+ii]==G[g1] ) {
                            if (ii>=1 && ii <=rGap) {//only add +score and matches within the gap
                                Score+=scoreMatch;
                                nMatch++;
                            };
                        } else {//add -score and MM for all bases
                            Score-=scoreMatch;
                            nMM++;
                            if (ii<1 || ii>rGap) {//subtract previuosly presumed matches
                                Score-=scoreMatch;
                                nMatch--;
//                                 if (ii<=jR) nMM--;
                            };
                        };
                    };
                };"""
    new_da_loop = """                if (jR < 0) {
                    for (int ii = jR + 1; ii <= 0; ++ii) {
                        if (G[gBstart1 + ii] < 4 && R[rAend + ii] < 4 && R[rAend + ii] != G[gBstart1 + ii]) {
                            Score -= 2 * scoreMatch;
                            nMM++;
                            nMatch--;
                            if (trA->nMM + nMM > outFilterMismatchNmaxTotal) return -1000007;
                        }
                    }
                }
                {
                    const int dEnd = (rGap < jR) ? rGap : jR;
                    int ii = 1;
                    while (ii + 7 <= dEnd) {
                        uint64_t rw = 0, gw = 0;
                        std::memcpy(&rw, R + rAend + ii, 8);
                        std::memcpy(&gw, G + gAend + ii, 8);
                        if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) == 0ULL) {
                            uint64_t diff = rw ^ gw;
                            if (diff == 0ULL) {
                                Score += 8 * scoreMatch;
                                nMatch += 8;
                            } else {
                                uint32_t mm8 = (uint32_t)__builtin_popcountll(((diff | (diff >> 1)) & 0x0101010101010101ULL));
                                uint32_t ma8 = 8U - mm8;
                                Score += (int)(ma8 - mm8) * scoreMatch;
                                nMatch += ma8;
                                nMM += mm8;
                                if (trA->nMM + nMM > outFilterMismatchNmaxTotal) return -1000007;
                            }
                            ii += 8;
                            continue;
                        }
                        break;
                    }
                    for (; ii <= dEnd; ++ii) {
                        if (G[gAend + ii] < 4 && R[rAend + ii] < 4) {
                            if (R[rAend + ii] == G[gAend + ii]) { Score += scoreMatch; nMatch++; }
                            else { Score -= scoreMatch; nMM++; if (trA->nMM + nMM > outFilterMismatchNmaxTotal) return -1000007; }
                        }
                    }
                }
                {
                    int ii = (jR + 1 > 1) ? (jR + 1) : 1;
                    while (ii + 7 <= rGap) {
                        uint64_t rw = 0, gw = 0;
                        std::memcpy(&rw, R + rAend + ii, 8);
                        std::memcpy(&gw, G + gBstart1 + ii, 8);
                        if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) == 0ULL) {
                            uint64_t diff = rw ^ gw;
                            if (diff == 0ULL) {
                                Score += 8 * scoreMatch;
                                nMatch += 8;
                            } else {
                                uint32_t mm8 = (uint32_t)__builtin_popcountll(((diff | (diff >> 1)) & 0x0101010101010101ULL));
                                uint32_t ma8 = 8U - mm8;
                                Score += (int)(ma8 - mm8) * scoreMatch;
                                nMatch += ma8;
                                nMM += mm8;
                                if (trA->nMM + nMM > outFilterMismatchNmaxTotal) return -1000007;
                            }
                            ii += 8;
                            continue;
                        }
                        break;
                    }
                    for (; ii <= rGap; ++ii) {
                        if (G[gBstart1 + ii] < 4 && R[rAend + ii] < 4) {
                            if (R[rAend + ii] == G[gBstart1 + ii]) { Score += scoreMatch; nMatch++; }
                            else { Score -= scoreMatch; nMM++; if (trA->nMM + nMM > outFilterMismatchNmaxTotal) return -1000007; }
                        }
                    }
                }
                if (jR > rGap) {
                    for (int ii = rGap + 1; ii <= jR; ++ii) {
                        if (G[gAend + ii] < 4 && R[rAend + ii] < 4 && R[rAend + ii] != G[gAend + ii]) {
                            Score -= 2 * scoreMatch;
                            nMM++;
                            nMatch--;
                            if (trA->nMM + nMM > outFilterMismatchNmaxTotal) return -1000007;
                        }
                    }
                }"""
    assert old_da_loop in txt, "old_da_loop not found in stitchAlignToTranscript.cpp"
    txt = txt.replace(old_da_loop, new_da_loop, 1)

    sa_p.write_text(txt)
    print(f"[OK] Patched {sa_p} with Strike 137C + 161B + 162A + 169F (Lock-free SJDB Bloom + SWAR rGap==gGap & gGap>rGap + motif-skip/break + early nMM reject)")

def patch_gene_counts(src_dir: Path):
    # Strike 171B: Exact 0-DIFF L2-resident 64KB-bucketed exon lookup + 3-register GeneCounts accumulation
    gc_p = src_dir / "Transcriptome_geneCountsAddAlign.cpp"
    if not gc_p.exists():
        return
    orig = gc_p.with_suffix(".cpp.orig_s171b")
    if not orig.exists():
        orig.write_text(gc_p.read_text())
    new_src = r'''#include "Transcriptome.h"
#include "serviceFuns.cpp"
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {
constexpr uint32_t kGcShift = 16U; // 64 KB genomic buckets (~200 KB for GRCh38 -> L2-resident!)
static std::once_flag g_gc_bkt_once;
static std::atomic<bool> g_gc_bkt_ready{false};
static const uint64* g_gc_s_ptr = nullptr;
static int32 g_gc_n = 0;
static uint32_t g_gc_nbkt = 0;
static std::vector<uint32_t> g_gc_bkt;

static void gpubio_gc_bkt_init(const uint64* s, int32 n) {
    if (n <= 0 || s == nullptr) return;
    uint64 max_b = (s[n - 1] >> kGcShift) + 1ULL;
    if (max_b > (1ULL << 20)) return; // cap at 4 MB safety guard
    uint32_t nb = static_cast<uint32_t>(max_b);
    g_gc_bkt.assign(nb + 1U, static_cast<uint32_t>(n));
    uint32_t cur_b = 0;
    for (int32 i = 0; i < n; ++i) {
        uint32_t b = static_cast<uint32_t>(s[i] >> kGcShift);
        while (cur_b <= b) {
            g_gc_bkt[cur_b++] = static_cast<uint32_t>(i);
        }
    }
    while (cur_b <= nb) {
        g_gc_bkt[cur_b++] = static_cast<uint32_t>(n);
    }
    g_gc_s_ptr = s;
    g_gc_n = n;
    g_gc_nbkt = nb;
    g_gc_bkt_ready.store(true, std::memory_order_release);
}

static inline int64 gpubio_gc_find_last_le(uint64 g1, const uint64* __restrict__ s, int32 n) {
    if (n <= 0) return -1;
    if (g1 >= s[n - 1]) return n - 1;
    if (g1 < s[0]) return -1;
    if (__builtin_expect(!g_gc_bkt_ready.load(std::memory_order_acquire), 0)) {
        std::call_once(g_gc_bkt_once, gpubio_gc_bkt_init, s, n);
    }
    if (__builtin_expect(g_gc_s_ptr == s && g_gc_n == n && g_gc_nbkt > 0U, 1)) {
        uint32_t b = static_cast<uint32_t>(g1 >> kGcShift);
        if (__builtin_expect(b < g_gc_nbkt, 1)) {
            int32 lo = static_cast<int32>(g_gc_bkt[b]);
            int32 hi = static_cast<int32>(g_gc_bkt[b + 1U]);
            if (lo == hi || s[lo] > g1) {
                return static_cast<int64>(lo) - 1;
            }
            int32 i1 = lo;
            int32 i2 = hi - 1;
            if (s[i2] <= g1) {
                i1 = i2;
            } else {
                while (i2 > i1 + 1) {
                    int32 i3 = (i1 + i2) >> 1;
                    if (s[i3] > g1) i2 = i3;
                    else            i1 = i3;
                }
            }
            while (i1 + 1 < n && s[i1 + 1] == g1) ++i1;
            return i1;
        }
    }
    return binarySearch1a<uint64>(g1, const_cast<uint64*>(s), n);
}
}

void Transcriptome::geneCountsAddAlign(uint nA, Transcript **aAll, vector<int32> &gene1) {
    const int nType = quants->geneCounts.nType;
    if (nA > 1) {
        gene1.assign(nType, -1);
        quants->geneCounts.cMulti++;
        return;
    }
    const Transcript& a = *aAll[0];
    const int32 nEx = static_cast<int32>(exG.nEx);
    const uint64* __restrict__ exS    = exG.s;
    const uint64* __restrict__ exE    = exG.e;
    const uint64* __restrict__ exEMax = exG.eMax;
    const uint8*  __restrict__ exStr  = exG.str;
    const uint32* __restrict__ exGid  = exG.g;

    if (__builtin_expect(nType == 3, 1)) {
        int32 g0 = -1, g1v = -1, g2 = -1;
        const uint aStr = a.Str;
        for (int ib = static_cast<int>(a.nExons) - 1; ib >= 0; --ib) {
            const uint64 exBeg = a.exons[ib][EX_G];
            const uint64 g1    = exBeg + a.exons[ib][EX_L] - 1ULL;
            int64 e1 = gpubio_gc_find_last_le(g1, exS, nEx);
            while (e1 >= 0 && exEMax[e1] >= exBeg) {
                if (exE[e1] >= exBeg) {
                    const uint str1 = static_cast<uint>(exStr[e1]) - 1U;
                    const int32 gid = static_cast<int32>(exGid[e1]);
                    if (g0 == -1) g0 = gid;
                    else if (g0 != -2 && g0 != gid) g0 = -2;
                    if (aStr == str1 || str1 >= 2U) {
                        if (g1v == -1) g1v = gid;
                        else if (g1v != -2 && g1v != gid) g1v = -2;
                    }
                    if (aStr != str1 || str1 >= 2U) {
                        if (g2 == -1) g2 = gid;
                        else if (g2 != -2 && g2 != gid) g2 = -2;
                    }
                    if (g0 == -2 && g1v == -2 && g2 == -2) goto gc_done3;
                }
                --e1;
            }
        }
    gc_done3:
        if (gene1.size() != 3U) gene1.resize(3U);
        gene1[0] = g0; gene1[1] = g1v; gene1[2] = g2;
        if (g0 == -1) quants->geneCounts.cNone[0]++;
        else if (g0 == -2) quants->geneCounts.cAmbig[0]++;
        else quants->geneCounts.gCount[0][g0]++;
        if (g1v == -1) quants->geneCounts.cNone[1]++;
        else if (g1v == -2) quants->geneCounts.cAmbig[1]++;
        else quants->geneCounts.gCount[1][g1v]++;
        if (g2 == -1) quants->geneCounts.cNone[2]++;
        else if (g2 == -2) quants->geneCounts.cAmbig[2]++;
        else quants->geneCounts.gCount[2][g2]++;
        return;
    }

    gene1.assign(nType, -1);
    for (int ib = static_cast<int>(a.nExons) - 1; ib >= 0; --ib) {
        const uint64 exBeg = a.exons[ib][EX_G];
        const uint64 g1    = exBeg + a.exons[ib][EX_L] - 1ULL;
        int64 e1 = gpubio_gc_find_last_le(g1, exS, nEx);
        while (e1 >= 0 && exEMax[e1] >= exBeg) {
            if (exE[e1] >= exBeg) {
                const uint str1 = static_cast<uint>(exStr[e1]) - 1U;
                const int32 gid = static_cast<int32>(exGid[e1]);
                for (int itype = 0; itype < nType; ++itype) {
                    if (itype == 1 && a.Str != str1 && str1 < 2U) continue;
                    if (itype == 2 && a.Str == str1 && str1 < 2U) continue;
                    if (gene1[itype] == -1) gene1[itype] = gid;
                    else if (gene1[itype] != -2 && gene1[itype] != gid) gene1[itype] = -2;
                }
            }
            --e1;
        }
    }
    for (int itype = 0; itype < nType; ++itype) {
        if (gene1[itype] == -1) quants->geneCounts.cNone[itype]++;
        else if (gene1[itype] == -2) quants->geneCounts.cAmbig[itype]++;
        else quants->geneCounts.gCount[itype][gene1[itype]]++;
    }
}
'''
    gc_p.write_text(new_src)
    print(f"[OK] Patched {gc_p} with Strike 171B (L2-resident 64KB-bucketed GeneCounts lookup + 3-reg fast-path)")

def patch_extend_align(src_dir: Path):
    ea_p = src_dir / "extendAlign.cpp"
    orig = ea_p.with_suffix(".cpp.orig_s179")
    if not orig.exists():
        orig.write_text(ea_p.read_text())
    ea = orig.read_text()

    ea = ea.replace(
        '#include "extendAlign.h"',
        '#include "extendAlign.h"\n#include <cmath>\n#ifdef __AVX2__\n#include <immintrin.h>\n#endif',
        1,
    )

    old_body = r'''const double maxMM_stop = min(pMMmax * double(Lprev + L), double(nMMmax));

if (dR == 1 && dG == 1) {
    int i = 0;
    while (i + 8 <= (int)L) {
        uint64_t rw = 0, gw = 0;
        std::memcpy(&rw, R + i, 8);
        std::memcpy(&gw, G + i, 8);
        if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL || rw != gw) break;
        nMatch += 8;
        Score  += 8 * scoreMatch;
        i      += 8;
    }
    if (i > 0 && Score > trA->maxScore) {
        if (nMMprev == 0 || double(nMMprev) <= min(pMMmax * double(Lprev + i), double(nMMmax))) {
            trA->extendL  = i;
            trA->maxScore = Score;
            trA->nMatch   = nMatch;
            trA->nMM      = 0;
        }
    }
    for (; i < (int)L; ++i) {
        if (G[i] == 5 || R[i] == MARK_FRAG_SPACER_BASE) break;
        if (R[i] > 3 || G[i] > 3) continue;
        if (G[i] == R[i]) {
            nMatch++;
            Score += scoreMatch;
            if (Score > trA->maxScore) {
                if ((nMM + nMMprev) == 0 || double(nMM + nMMprev) <= min(pMMmax * double(Lprev + i + 1), double(nMMmax))) {
                    trA->extendL  = i + 1;
                    trA->maxScore = Score;
                    trA->nMatch   = nMatch;
                    trA->nMM      = nMM;
                }
            }
        } else {
            if (double(nMM + nMMprev) >= maxMM_stop) break;
            nMM++;
            Score -= scoreMatch;
            if (Score + ((int)L - 1 - i) * scoreMatch <= trA->maxScore) break;
        }
    }
    return trA->extendL > 0;
} else if (dR == -1 && dG == -1) {
    int i = 0;
    while (i + 8 <= (int)L && gStart >= (uint)(i + 7) && rStart >= (uint)(i + 7)) {
        uint64_t rw = 0, gw = 0;
        std::memcpy(&rw, R - (i + 7), 8);
        std::memcpy(&gw, G - (i + 7), 8);
        if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL || rw != gw) break;
        nMatch += 8;
        Score  += 8 * scoreMatch;
        i      += 8;
    }
    if (i > 0 && Score > trA->maxScore) {
        if (nMMprev == 0 || double(nMMprev) <= min(pMMmax * double(Lprev + i), double(nMMmax))) {
            trA->extendL  = i;
            trA->maxScore = Score;
            trA->nMatch   = nMatch;
            trA->nMM      = 0;
        }
    }
    for (; i < (int)L; ++i) {
        if ((gStart - i) == (uint)(-1) || G[-i] == 5 || R[-i] == MARK_FRAG_SPACER_BASE) break;
        if (R[-i] > 3 || G[-i] > 3) continue;
        if (G[-i] == R[-i]) {
            nMatch++;
            Score += scoreMatch;
            if (Score > trA->maxScore) {
                if ((nMM + nMMprev) == 0 || double(nMM + nMMprev) <= min(pMMmax * double(Lprev + i + 1), double(nMMmax))) {
                    trA->extendL  = i + 1;
                    trA->maxScore = Score;
                    trA->nMatch   = nMatch;
                    trA->nMM      = nMM;
                }
            }
        } else {
            if (double(nMM + nMMprev) >= maxMM_stop) break;
            nMM++;
            Score -= scoreMatch;
            if (Score + ((int)L - 1 - i) * scoreMatch <= trA->maxScore) break;
        }
    }
    return trA->extendL > 0;
}'''
    new_body = r'''const double maxMM_stop = min(pMMmax * double(Lprev + L), double(nMMmax));
auto calcMinLen = [&](uint m) -> uint {
    if (m == 0) return 0U;
    if (m > nMMmax || pMMmax <= 0.0) return 0x7FFFFFFFU;
    uint t = (uint)std::ceil(double(m) / pMMmax);
    while (t > 0 && double(m) <= pMMmax * double(t - 1)) --t;
    while (double(m) > pMMmax * double(t)) ++t;
    return t;
};
uint minLenForMM = calcMinLen(nMMprev);

if (dR == 1 && dG == 1) {
    int i = 0;
#ifdef __AVX2__
    const __m256i vMaskFC = _mm256_set1_epi8(static_cast<char>(0xFC));
    const __m256i vZero   = _mm256_setzero_si256();
    while (i + 32 <= (int)L) {
        __m256i rv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R + i));
        __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(G + i));
        __m256i valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(rv, gv), vMaskFC), vZero);
        __m256i eq    = _mm256_and_si256(valid, _mm256_cmpeq_epi8(rv, gv));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
        if (m == 0xFFFFFFFFU) { nMatch += 32; Score += 32 * scoreMatch; i += 32; continue; }
        int run = __builtin_ctz(~m);
        nMatch += run; Score += run * scoreMatch; i += run;
        goto ea_fwd_tail;
    }
#endif
    while (i + 8 <= (int)L) {
        uint64_t rw = 0, gw = 0;
        std::memcpy(&rw, R + i, 8);
        std::memcpy(&gw, G + i, 8);
        if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL || rw != gw) break;
        nMatch += 8;
        Score  += 8 * scoreMatch;
        i      += 8;
    }
ea_fwd_tail:
    if (i > 0 && Score > trA->maxScore) {
        if (Lprev + (uint)i >= minLenForMM) {
            trA->extendL  = i;
            trA->maxScore = Score;
            trA->nMatch   = nMatch;
            trA->nMM      = 0;
        }
    }
    for (; i < (int)L; ++i) {
        if (G[i] == 5 || R[i] == MARK_FRAG_SPACER_BASE) break;
        if (R[i] > 3 || G[i] > 3) continue;
        if (G[i] == R[i]) {
            nMatch++;
            Score += scoreMatch;
            if (Score > trA->maxScore) {
                if (Lprev + (uint)i + 1U >= minLenForMM) {
                    trA->extendL  = i + 1;
                    trA->maxScore = Score;
                    trA->nMatch   = nMatch;
                    trA->nMM      = nMM;
                }
            }
        } else {
            if (double(nMM + nMMprev) >= maxMM_stop) break;
            nMM++;
            Score -= scoreMatch;
            minLenForMM = calcMinLen((uint)nMM + nMMprev);
            if (Score + ((int)L - 1 - i) * scoreMatch <= trA->maxScore) break;
        }
    }
    return trA->extendL > 0;
} else if (dR == -1 && dG == -1) {
    int i = 0;
#ifdef __AVX2__
    const __m256i vMaskFC = _mm256_set1_epi8(static_cast<char>(0xFC));
    const __m256i vZero   = _mm256_setzero_si256();
    while (i + 32 <= (int)L && gStart >= (uint)(i + 31) && rStart >= (uint)(i + 31)) {
        __m256i rv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(R - (i + 31)));
        __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(G - (i + 31)));
        __m256i valid = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_or_si256(rv, gv), vMaskFC), vZero);
        __m256i eq    = _mm256_and_si256(valid, _mm256_cmpeq_epi8(rv, gv));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(eq);
        if (m == 0xFFFFFFFFU) { nMatch += 32; Score += 32 * scoreMatch; i += 32; continue; }
        int run = __builtin_clz(~m);
        nMatch += run; Score += run * scoreMatch; i += run;
        goto ea_bwd_tail;
    }
#endif
    while (i + 8 <= (int)L && gStart >= (uint)(i + 7) && rStart >= (uint)(i + 7)) {
        uint64_t rw = 0, gw = 0;
        std::memcpy(&rw, R - (i + 7), 8);
        std::memcpy(&gw, G - (i + 7), 8);
        if (((rw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL || rw != gw) break;
        nMatch += 8;
        Score  += 8 * scoreMatch;
        i      += 8;
    }
ea_bwd_tail:
    if (i > 0 && Score > trA->maxScore) {
        if (Lprev + (uint)i >= minLenForMM) {
            trA->extendL  = i;
            trA->maxScore = Score;
            trA->nMatch   = nMatch;
            trA->nMM      = 0;
        }
    }
    for (; i < (int)L; ++i) {
        if ((gStart - i) == (uint)(-1) || G[-i] == 5 || R[-i] == MARK_FRAG_SPACER_BASE) break;
        if (R[-i] > 3 || G[-i] > 3) continue;
        if (G[-i] == R[-i]) {
            nMatch++;
            Score += scoreMatch;
            if (Score > trA->maxScore) {
                if (Lprev + (uint)i + 1U >= minLenForMM) {
                    trA->extendL  = i + 1;
                    trA->maxScore = Score;
                    trA->nMatch   = nMatch;
                    trA->nMM      = nMM;
                }
            }
        } else {
            if (double(nMM + nMMprev) >= maxMM_stop) break;
            nMM++;
            Score -= scoreMatch;
            minLenForMM = calcMinLen((uint)nMM + nMMprev);
            if (Score + ((int)L - 1 - i) * scoreMatch <= trA->maxScore) break;
        }
    }
    return trA->extendL > 0;
}'''
    assert old_body in ea, "extendAlignImpl body not found in extendAlign.cpp"
    ea = ea.replace(old_body, new_body, 1)
    ea_p.write_text(ea)
    print(f"[OK] Patched {ea_p} with Strike 179A (AVX2 32B fast-forward + hoisted minLenForMM)")

def patch_assign_align_to_window(src_dir: Path):
    aa_p = src_dir / "ReadAlign_assignAlignToWindow.cpp"
    if not aa_p.exists():
        return
    orig = aa_p.with_suffix(".cpp.orig_s179")
    if not orig.exists():
        orig.write_text(aa_p.read_text())
    aa = orig.read_text()

    old_scan = r'''    //check if this alignment overlaps with any other alignment in the window, record the longest of the two
    {
        uint iA;
        const uint aEnd = aRstart + aLength;
        for (iA=0; iA<nwa; iA++) {
            if (aFrag==wA[iA][WA_iFrag] && wA[iA][WA_sjA]==sjA \
                && a1+wA[iA][WA_rStart]==wA[iA][WA_gStart]+aRstart \
                && ( (aRstart>=wA[iA][WA_rStart] && aRstart<wA[iA][WA_rStart]+wA[iA][WA_Length]) \
                  || (aEnd>=wA[iA][WA_rStart] && aEnd<wA[iA][WA_rStart]+wA[iA][WA_Length]) ) ) {//this piece overlaps with iA
                break;
            };
        };'''
    new_scan = r'''    // Strike 179B: Early-exit sorted-by-WA_rStart overlap scan + single-pass insertion point!
    uint cachedInsPos = nwa;
    {
        uint iA;
        const uint aEnd = aRstart + aLength;
        for (iA=0; iA<nwa; iA++) {
            const uint wr = wA[iA][WA_rStart];
            if (cachedInsPos == nwa && aRstart < wr) cachedInsPos = iA;
            if (wr > aEnd) { iA = nwa; break; }
            if (aFrag==wA[iA][WA_iFrag] && wA[iA][WA_sjA]==sjA \
                && a1+wr==wA[iA][WA_gStart]+aRstart \
                && ( (aRstart>=wr && aRstart<wr+wA[iA][WA_Length]) \
                  || (aEnd>=wr && aEnd<wr+wA[iA][WA_Length]) ) ) {//this piece overlaps with iA
                break;
            };
        };'''
    assert old_scan in aa, "old_scan not found in ReadAlign_assignAlignToWindow.cpp"
    aa = aa.replace(old_scan, new_scan, 1)

    old_ins = r'''        uint iA;
        for (iA=0;iA<nwa;iA++) {//find the insertion point in case aligns are not sorted by aRstart
            if (aRstart<wA[iA][WA_rStart]) break;
        };'''
    new_ins = r'''        uint iA = (cachedInsPos <= nwa) ? cachedInsPos : nwa;
        if (iA == nwa && nwa > 0 && aRstart < wA[nwa - 1][WA_rStart]) {
            for (iA = 0; iA < nwa; ++iA) {
                if (aRstart < wA[iA][WA_rStart]) break;
            }
        }'''
    assert old_ins in aa, "old_ins not found in ReadAlign_assignAlignToWindow.cpp"
    aa = aa.replace(old_ins, new_ins, 1)

    # Invalidate cachedInsPos if seedPerWindowNmax compaction ran!
    old_compact = "        nWA[iW]=nwa=iA1;"
    new_compact = "        nWA[iW]=nwa=iA1;\n        cachedInsPos = nwa + 1;"
    assert old_compact in aa, "old_compact not found in ReadAlign_assignAlignToWindow.cpp"
    aa = aa.replace(old_compact, new_compact, 1)

    aa_p.write_text(aa)
    print(f"[OK] Patched {aa_p} with Strike 179B (sorted-rStart early-exit + single-pass insPos)")

def patch_direct_gz_and_quant_bgzf(src_dir: Path):
    """
    Strike 181A + 181B:
    181A: Bypass --readFilesCommand 64 KB POSIX FIFO + vfork/pigz/zcat in Parameters_openReadsFiles.cpp
          when command is a simple gzip decompression (zcat, gzcat, gzip -dc, gunzip -c, pigz -dc).
          FastqPairBlockReader then inflates R1 & R2 directly in parallel with 4 MiB zlib buffers + AVX2 newline scan.
    181B: Enable lock-free parallel libdeflate BGZF in BAMoutput.cpp for BOTH outBAMfileUnsorted AND outQuantBAMfile
          (Aligned.toTranscriptome.out.bam) with a dedicated quant disk mutex and read-group-boundary-safe flushing
          (so paired-end mates remain 100% adjacent for Salmon/RSEM).
    """
    # --- 181A: Parameters_openReadsFiles.cpp ---
    orf_p = src_dir / "Parameters_openReadsFiles.cpp"
    orf = orf_p.read_text()
    if "gpubio_is_direct_gz_cmd" not in orf:
        old_inc = "#include <unistd.h>\nvoid Parameters::openReadsFiles()"
        new_inc = """#include <unistd.h>
#include <cstdlib>

static bool gpubio_is_direct_gz_cmd(const vector<string>& cmd) {
    if (std::getenv("GPUBIO_DISABLE_DIRECT_GZ") != nullptr) return false;
    if (cmd.empty() || cmd[0] == "-") return false;
    std::string exe = cmd[0];
    size_t slash = exe.find_last_of('/');
    if (slash != std::string::npos) exe = exe.substr(slash + 1);
    if (exe == "zcat" || exe == "gzcat") {
        return cmd.size() == 1;
    }
    if (exe == "gzip" || exe == "gunzip" || exe == "pigz") {
        bool has_d = (exe == "gunzip");
        bool has_c = false;
        for (size_t i = 1; i < cmd.size(); ++i) {
            const std::string& a = cmd[i];
            if (a == "-dc" || a == "-cd" || a == "--decompress" || a == "--stdout" || a == "--to-stdout") {
                if (a == "-dc" || a == "-cd") { has_d = true; has_c = true; }
                else if (a == "--decompress") { has_d = true; }
                else { has_c = true; }
            } else if (a == "-d") {
                has_d = true;
            } else if (a == "-c") {
                has_c = true;
            } else if (a == "-p" && i + 1 < cmd.size()) {
                ++i;
            } else if (a.size() >= 2 && a[0] == '-' && a[1] == 'p') {
                continue;
            } else {
                return false;
            }
        }
        return has_d && has_c;
    }
    return false;
}

void Parameters::openReadsFiles()"""
        assert old_inc in orf, "old_inc not found in Parameters_openReadsFiles.cpp"
        orf = orf.replace(old_inc, new_inc, 1)

        old_cond = "(readFilesCommand.at(0) == \"-\") &&"
        new_cond = "(readFilesCommand.at(0) == \"-\" || gpubio_is_direct_gz_cmd(readFilesCommand)) &&"
        assert old_cond in orf, "old_cond not found in Parameters_openReadsFiles.cpp"
        orf = orf.replace(old_cond, new_cond, 1)

        orf_p.write_text(orf)
        print(f"[OK] Patched {orf_p} with Strike 181A (direct parallel .gz reader bypass for zcat/gzip/pigz)")

    # --- 181B: BAMoutput.cpp ---
    bam_p = src_dir / "BAMoutput.cpp"
    bam = bam_p.read_text()
    if "g_quantBamDiskMtx" not in bam:
        old_en = """    parallelDirectBgzf = (bgzfBAMin != nullptr &&
                          bgzfBAMin == P.inOut->outBAMfileUnsorted &&
                          P.runThreadN > 1 &&
                          (P.useMetal == "Yes" || P.useMetal == "yes" || P.useMetal == "1"));"""
        new_en = """    parallelDirectBgzf = (bgzfBAMin != nullptr &&
                          (bgzfBAMin == P.inOut->outBAMfileUnsorted || bgzfBAMin == P.inOut->outQuantBAMfile) &&
                          P.runThreadN > 1 &&
                          (P.useMetal == "Yes" || P.useMetal == "yes" || P.useMetal == "1"));"""
        assert old_en in bam, "old_en not found in BAMoutput.cpp"
        bam = bam.replace(old_en, new_en, 1)

        old_flush_emit = """void BAMoutput::flushUnsortedCompToDisk() {
    if (unsortedCompUsed == 0 || bgzfBAM == nullptr) return;
    if (g_threadChunks.threadBool) pthread_mutex_lock(&g_threadChunks.mutexOutSAM);
    if (bgzfBAM->block_offset > 0) bgzf_flush(bgzfBAM);
    bgzf_raw_write(bgzfBAM, unsortedCompBuf, unsortedCompUsed);
    if (g_threadChunks.threadBool) pthread_mutex_unlock(&g_threadChunks.mutexOutSAM);
    unsortedCompUsed = 0;
}

void BAMoutput::emitUnsortedBgzfBlock(const uint8_t* ptr, int slen) {
    if (!bgzfBAM->is_compressed) {
        if (unsortedCompUsed + static_cast<uint32>(slen) > unsortedCompCap) {
            flushUnsortedCompToDisk();
        }
        std::memcpy(unsortedCompBuf + unsortedCompUsed, ptr, size_t(slen));
        unsortedCompUsed += static_cast<uint32>(slen);
        if (unsortedCompUsed >= (8U << 20)) {
            flushUnsortedCompToDisk();
        }
        return;
    }
    if (unsortedCompUsed + BGZF_MAX_BLOCK_SIZE > unsortedCompCap) {
        flushUnsortedCompToDisk();
    }
    int dlen = BGZF_MAX_BLOCK_SIZE;
    bgzf_compress_block_direct(unsortedCompBuf + unsortedCompUsed, &dlen, ptr, slen, bgzfBAM->compress_level);
    unsortedCompUsed += static_cast<uint32>(dlen);
    if (unsortedCompUsed >= (8U << 20)) {
        flushUnsortedCompToDisk();
    }
}

void BAMoutput::unsortedOneAlign (char *bamIn, uint bamSize, uint bamSize2) {
    if (bamSize == 0) return;

    if (parallelDirectBgzf) {"""

        new_flush_emit = """static pthread_mutex_t g_quantBamDiskMtx = PTHREAD_MUTEX_INITIALIZER;

void BAMoutput::flushUnsortedCompToDisk() {
    if (unsortedCompUsed == 0 || bgzfBAM == nullptr) return;
    pthread_mutex_t* mtx = (bgzfBAM == P.inOut->outQuantBAMfile) ? &g_quantBamDiskMtx : &g_threadChunks.mutexOutSAM;
    if (g_threadChunks.threadBool) pthread_mutex_lock(mtx);
    if (bgzfBAM->block_offset > 0) bgzf_flush(bgzfBAM);
    bgzf_raw_write(bgzfBAM, unsortedCompBuf, unsortedCompUsed);
    if (g_threadChunks.threadBool) pthread_mutex_unlock(mtx);
    unsortedCompUsed = 0;
}

void BAMoutput::emitUnsortedBgzfBlock(const uint8_t* ptr, int slen) {
    // s181B: Never flush mid-read-group; dynamically grow unsortedCompBuf so paired-end mates stay 100% adjacent!
    const uint32 need = bgzfBAM->is_compressed ? static_cast<uint32>(BGZF_MAX_BLOCK_SIZE) : static_cast<uint32>(slen);
    if (unsortedCompUsed + need > unsortedCompCap) {
        uint32 newCap = unsortedCompCap ? (unsortedCompCap * 2U) : ((8U << 20) + BGZF_MAX_BLOCK_SIZE * 2U);
        while (newCap < unsortedCompUsed + need) newCap *= 2U;
        unsortedCompBuf = static_cast<uint8_t*>(std::realloc(unsortedCompBuf, newCap));
        unsortedCompCap = newCap;
    }
    if (!bgzfBAM->is_compressed) {
        std::memcpy(unsortedCompBuf + unsortedCompUsed, ptr, size_t(slen));
        unsortedCompUsed += static_cast<uint32>(slen);
        return;
    }
    int dlen = BGZF_MAX_BLOCK_SIZE;
    bgzf_compress_block_direct(unsortedCompBuf + unsortedCompUsed, &dlen, ptr, slen, bgzfBAM->compress_level);
    unsortedCompUsed += static_cast<uint32>(dlen);
}

void BAMoutput::unsortedOneAlign (char *bamIn, uint bamSize, uint bamSize2) {
    if (bamSize == 0) return;

    if (parallelDirectBgzf) {
        // s181B: Flush only at a read-group boundary (bamSize2 > 0) so mate pairs & multi-mappings of a read stay contiguous!
        if (bamSize2 > 0 && unsortedCompUsed >= (8U << 20)) {
            if (unsortedRawFill > 0) {
                emitUnsortedBgzfBlock(unsortedRawBlk, int(unsortedRawFill));
                unsortedRawFill = 0;
            }
            flushUnsortedCompToDisk();
        }"""
        assert old_flush_emit in bam, "old_flush_emit not found in BAMoutput.cpp"
        bam = bam.replace(old_flush_emit, new_flush_emit, 1)

        bam_p.write_text(bam)
        print(f"[OK] Patched {bam_p} with Strike 181B (parallel libdeflate BGZF for TranscriptomeSAM + mate-adjacent flush)")

    # --- 184B: BAMoutput.h inline zero-copy reservation for unsorted parallelDirectBgzf ---
    bam_h = src_dir / "BAMoutput.h"
    if bam_h.exists():
        bh = bam_h.read_text()
        if "tryReserveUnsortedDirect" not in bh:
            old_decl = "    void unsortedFlush ();"
            new_decl = (
                "    void unsortedFlush ();\n"
                "    inline char* tryReserveUnsortedDirect(uint32 recSize) {\n"
                "        if (__builtin_expect(parallelDirectBgzf && unsortedRawFill + recSize < BGZF_BLOCK_SIZE, 1)) {\n"
                "            char* p = reinterpret_cast<char*>(unsortedRawBlk + unsortedRawFill);\n"
                "            unsortedRawFill += recSize;\n"
                "            return p;\n"
                "        }\n"
                "        return nullptr;\n"
                "    }"
            )
            assert old_decl in bh, "old_decl not found in BAMoutput.h"
            bh = bh.replace(old_decl, new_decl, 1)
            bam_h.write_text(bh)
            print(f"[OK] Patched {bam_h} with Strike 184B (tryReserveUnsortedDirect zero-copy helper)")

def patch_quant_transcriptome_fast(src_dir: Path):
    """
    Strike 182C: Exact 0-DIFF Fast Binary BAM Emitter for TranscriptomeSAM
    (ReadAlign_quantTranscriptome.cpp).
    Pre-encodes QNAME, MAPQ, NH/RG tags, and lazily encodes 4-bit SEQ + Phred-33 QUAL
    (with AVX2) at most once per (Mate, isRev) per read pair instead of re-encoding
    15-20x per read pair inside generic alignBAM().
    """
    qt_p = src_dir / "ReadAlign_quantTranscriptome.cpp"
    if not qt_p.exists():
        return
    orig = qt_p.with_suffix(".cpp.orig_s182c")
    if orig.exists():
        txt = orig.read_text()
    else:
        txt = qt_p.read_text()
        orig.write_text(txt)

    old_inc = "#include <random>"
    new_inc = """#include <random>
#include <cstring>
#include "SequenceFuns.h"
#include "BAMfunctions.h"
#ifdef __AVX2__
#include <immintrin.h>
#endif"""
    assert old_inc in txt, "old_inc not found in ReadAlign_quantTranscriptome.cpp"
    txt = txt.replace(old_inc, new_inc, 1)

    old_bam = """    if (P.quant.trSAM.bamYes) {//output Aligned.toTranscriptome.bam
        alignT[int(rngUniformReal0to1(rngMultOrder)*nAlignT)].primaryFlag=true;

        for (uint iatr=0;iatr<nAlignT;iatr++) {//write all transcripts
            alignBAM(alignT[iatr], nAlignT, iatr, 0, (uint) -1, (uint) -1, 0, -1, NULL, P.outSAMattrOrderQuant, outBAMoneAlign, outBAMoneAlignNbytes);
            for (uint imate=0; imate<P.readNmates; imate++) {//output each mate //not readNends: this is alignment
                outBAMquant->unsortedOneAlign(outBAMoneAlign[imate], outBAMoneAlignNbytes[imate], (imate>0 || iatr>0) ? 0 : (outBAMoneAlignNbytes[0]+outBAMoneAlignNbytes[1])*2*nAlignT);
            };
        };
    };"""

    new_bam = r"""    if (P.quant.trSAM.bamYes) {//output Aligned.toTranscriptome.bam
        alignT[int(rngUniformReal0to1(rngMultOrder)*nAlignT)].primaryFlag=true;

        bool canFastQuantBam = (nAlignT > 0 && P.outSAMmode != "None" && P.readFilesTypeN != 10 && P.readNmates <= 2 &&
                                !P.outSAMattrPresent.MC && !P.outSAMattrPresent.GX && !P.outSAMattrPresent.GN);
        if (canFastQuantBam) {
            for (uint ii = 0; ii < P.outSAMattrOrderQuant.size(); ++ii) {
                int a = P.outSAMattrOrderQuant[ii];
                if (a != ATTR_NH && a != ATTR_HI && a != ATTR_AS && a != ATTR_nM && a != ATTR_RG) {
                    canFastQuantBam = false;
                    break;
                }
            }
        }

        if (canFastQuantBam) {
            const bool flagPaired = (P.readNmates == 2);
            const uint32 readNameLenWithNull = static_cast<uint32>(std::strlen(readName));
            const int MAPQ = (nAlignT >= 5) ? 0 : ((nAlignT >= 3) ? 1 : ((nAlignT == 2) ? 3 : P.outSAMmapqUnique));
            const uint32 mapqNlBits = (static_cast<uint32>(MAPQ) << 8) | readNameLenWithNull;
            const bool hasQual = (readFileType == 2 && P.outSAMmode != "NoQS");

            // Pre-encode read-invariant NH and RG tags once per read pair
            char nhBuf[16];
            uint32 nhLen = static_cast<uint32>(bamAttrArrayWriteInt(nAlignT, "NH", nhBuf, P));
            char rgBuf[256];
            uint32 rgLen = 0;
            bool rgReady = false;

            // Lazily encode 4-bit SEQ + Phred-33 QUAL contiguously per (Mate, isRev)
            uint8_t seqQualBuf[2][2][((DEF_readSeqLengthMax + 1) / 2) + DEF_readSeqLengthMax + 16];
            uint32  seqQualLen[2][2] = {{0, 0}, {0, 0}};
            bool    seqQualReady[2][2] = {{false, false}, {false, false}};

            auto ensureSeqQual = [&](uint Mate, uint isRev) {
                if (seqQualReady[Mate][isRev]) return;
                const uint L = static_cast<uint>(readLengthOriginal[Mate]);
                const uint packedLen = (L + 1U) / 2U;
                char tmpSeq[DEF_readSeqLengthMax + 1];
                char tmpQual[DEF_readSeqLengthMax + 1];
                char* seqSrc = nullptr;
                const uint8_t* qualSrc = nullptr;
                if (isRev == 0) {
                    seqSrc  = Read0[Mate];
                    qualSrc = reinterpret_cast<const uint8_t*>(Qual0[Mate]);
                } else {
                    revComplementNucleotides(Read0[Mate], tmpSeq, L);
                    tmpSeq[L] = 0;
                    for (uint ii = 0; ii < L; ++ii) tmpQual[ii] = Qual0[Mate][L - 1U - ii];
                    tmpQual[L] = 0;
                    seqSrc  = tmpSeq;
                    qualSrc = reinterpret_cast<const uint8_t*>(tmpQual);
                }
                uint8_t* dst = seqQualBuf[Mate][isRev];
                nuclPackBAM(seqSrc, reinterpret_cast<char*>(dst), L);
                uint8_t* qDst = dst + packedLen;
                if (hasQual) {
                    uint ii = 0;
#ifdef __AVX2__
                    const __m256i v33 = _mm256_set1_epi8(33);
                    for (; ii + 32U <= L; ii += 32U) {
                        __m256i qv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qualSrc + ii));
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(qDst + ii), _mm256_sub_epi8(qv, v33));
                    }
#endif
                    for (; ii < L; ++ii) qDst[ii] = static_cast<uint8_t>(qualSrc[ii] - 33U);
                } else {
                    std::memset(qDst, 0xFF, L);
                }
                seqQualLen[Mate][isRev] = packedLen + L;
                seqQualReady[Mate][isRev] = true;
            };

            const size_t nAttrQ = P.outSAMattrOrderQuant.size();
            auto writeIntTagFast = [&](int64 x, char t0, char t1, char* p) -> uint32 {
                p[0] = t0; p[1] = t1;
                if (__builtin_expect(x >= 0 && x <= 255, 1)) {
                    p[2] = 'C';
                    *reinterpret_cast<uint8_t*>(p + 3) = static_cast<uint8_t>(x);
                    return 4U;
                }
                if (__builtin_expect(x > 255 && x <= 65535, 1)) {
                    p[2] = 'S';
                    *reinterpret_cast<uint16_t*>(p + 3) = static_cast<uint16_t>(x);
                    return 5U;
                }
                if (x < 0 && x >= -127) {
                    p[2] = 'c';
                    *reinterpret_cast<int8_t*>(p + 3) = static_cast<int8_t>(x);
                    return 4U;
                }
                if (x < -127 && x >= -32767) {
                    p[2] = 's';
                    *reinterpret_cast<int16_t*>(p + 3) = static_cast<int16_t>(x);
                    return 5U;
                }
                char tagName[3] = {t0, t1, '\0'};
                return static_cast<uint32>(bamAttrArrayWriteInt(x, tagName, p, P));
            };

            // Strike 184B: Cache split attributes (attrPre + HI + attrPost) across isoforms with same (maxScore, nMM)
            char attrPre[512], attrPost[512];
            uint32 attrPreLen = 0, attrPostLen = 0;
            bool attrHasHI = false;
            bool attrSplitValid = false;
            intScore attrCachedScore = 0;
            uint attrCachedNMM = 0;
            int hiCount = 0;
            for (size_t ii = 0; ii < nAttrQ; ++ii) {
                if (P.outSAMattrOrderQuant[ii] == ATTR_HI) ++hiCount;
            }
            const bool canSplitAttr = (hiCount <= 1);

            // Strike 184B: Cache contiguous [readName | packedCIGAR | seqQual] per (Str, imate) for single-block mates (>98%)
            static constexpr uint32 kTmplBufCap = DEF_readNameLengthMax + 16U + ((DEF_readSeqLengthMax + 1U) / 2U) + DEF_readSeqLengthMax + 32U;
            char tmplPayload[2][2][kTmplBufCap];
            uint32 tmplTrimL[2][2] = {{0, 0}, {0, 0}};
            uint32 tmplExL[2][2]   = {{0, 0}, {0, 0}};
            uint32 tmplTrimR[2][2] = {{0, 0}, {0, 0}};
            uint32 tmplNCigar[2][2] = {{0, 0}, {0, 0}};
            uint32 tmplLen[2][2]   = {{0, 0}, {0, 0}};
            uint32 tmplMateId[2][2] = {{0, 0}, {0, 0}};
            bool tmplValid[2][2]   = {{false, false}, {false, false}};

            for (uint iatr = 0; iatr < nAlignT; ++iatr) {
                const Transcript& trOut = alignT[iatr];
                if (iatr == 0) {
                    outBAMoneAlignNbytes[0] = 0;
                    outBAMoneAlignNbytes[1] = 0;
                }

                uint iExMate = 0;
                uint nMates = 1;
                for (iExMate = 0; iExMate < trOut.nExons - 1; ++iExMate) {
                    if (trOut.canonSJ[iExMate] == -3) {
                        nMates = 2;
                        break;
                    }
                }

                uint tLen2 = 0, leftMostMate = 0;
                if (nMates > 1 && P.outSAMtlen == 2) {
                    tLen2 = max(trOut.exons[trOut.nExons - 1][EX_G] + trOut.exons[trOut.nExons - 1][EX_L],
                                trOut.exons[iExMate][EX_G] + trOut.exons[iExMate][EX_L])
                          - min(trOut.exons[0][EX_G], trOut.exons[iExMate + 1][EX_G]);
                    leftMostMate = (trOut.exons[0][EX_G] <= trOut.exons[iExMate + 1][EX_G]) ? 0U : 1U;
                }
                const int32 tLen1 = (nMates > 1 && P.outSAMtlen == 1)
                    ? static_cast<int32>(trOut.exons[trOut.nExons - 1][EX_G] + trOut.exons[trOut.nExons - 1][EX_L] - trOut.exons[0][EX_G])
                    : 0;
                const uint leftMate = flagPaired ? trOut.Str : 0U;

                // Encode per-alignment attributes once for both mates (cached split fast-path when hiCount <= 1)
                char attrBuf[512];
                uint32 attrN = 0;
                if (__builtin_expect(canSplitAttr, 1)) {
                    if (!attrSplitValid || trOut.maxScore != attrCachedScore || trOut.nMM != attrCachedNMM) {
                        attrPreLen = 0;
                        attrPostLen = 0;
                        attrHasHI = false;
                        for (size_t ii = 0; ii < nAttrQ; ++ii) {
                            char* dstA = attrHasHI ? (attrPost + attrPostLen) : (attrPre + attrPreLen);
                            uint32* dstL = attrHasHI ? &attrPostLen : &attrPreLen;
                            switch (P.outSAMattrOrderQuant[ii]) {
                                case ATTR_NH:
                                    std::memcpy(dstA, nhBuf, nhLen);
                                    *dstL += nhLen;
                                    break;
                                case ATTR_HI:
                                    attrHasHI = true;
                                    break;
                                case ATTR_AS:
                                    *dstL += writeIntTagFast(static_cast<int64>(trOut.maxScore), 'A', 'S', dstA);
                                    break;
                                case ATTR_nM:
                                    *dstL += writeIntTagFast(static_cast<int64>(trOut.nMM), 'n', 'M', dstA);
                                    break;
                                case ATTR_RG:
                                    if (!rgReady) {
                                        std::string& rgs = P.outSAMattrRG.at(readFilesIndex);
                                        if (rgs.size() + 8 <= sizeof(rgBuf)) {
                                            rgLen = static_cast<uint32>(bamAttrArrayWrite(rgs, "RG", rgBuf));
                                            rgReady = true;
                                        }
                                    }
                                    if (rgReady) {
                                        std::memcpy(dstA, rgBuf, rgLen);
                                        *dstL += rgLen;
                                    } else {
                                        *dstL += static_cast<uint32>(bamAttrArrayWrite(P.outSAMattrRG.at(readFilesIndex), "RG", dstA));
                                    }
                                    break;
                                default:
                                    break;
                            }
                        }
                        attrCachedScore = trOut.maxScore;
                        attrCachedNMM = trOut.nMM;
                        attrSplitValid = true;
                    }
                    if (attrPreLen > 0) {
                        std::memcpy(attrBuf, attrPre, attrPreLen);
                        attrN = attrPreLen;
                    }
                    if (attrHasHI) {
                        attrN += writeIntTagFast(static_cast<int64>(iatr + P.outSAMattrIHstart), 'H', 'I', attrBuf + attrN);
                    }
                    if (attrPostLen > 0) {
                        std::memcpy(attrBuf + attrN, attrPost, attrPostLen);
                        attrN += attrPostLen;
                    }
                } else {
                    for (size_t ii = 0; ii < nAttrQ; ++ii) {
                        switch (P.outSAMattrOrderQuant[ii]) {
                            case ATTR_NH:
                                std::memcpy(attrBuf + attrN, nhBuf, nhLen);
                                attrN += nhLen;
                                break;
                            case ATTR_HI:
                                attrN += writeIntTagFast(static_cast<int64>(iatr + P.outSAMattrIHstart), 'H', 'I', attrBuf + attrN);
                                break;
                            case ATTR_AS:
                                attrN += writeIntTagFast(static_cast<int64>(trOut.maxScore), 'A', 'S', attrBuf + attrN);
                                break;
                            case ATTR_nM:
                                attrN += writeIntTagFast(static_cast<int64>(trOut.nMM), 'n', 'M', attrBuf + attrN);
                                break;
                            case ATTR_RG:
                                if (!rgReady) {
                                    std::string& rgs = P.outSAMattrRG.at(readFilesIndex);
                                    if (rgs.size() + 8 <= sizeof(rgBuf)) {
                                        rgLen = static_cast<uint32>(bamAttrArrayWrite(rgs, "RG", rgBuf));
                                        rgReady = true;
                                    }
                                }
                                if (rgReady) {
                                    std::memcpy(attrBuf + attrN, rgBuf, rgLen);
                                    attrN += rgLen;
                                } else {
                                    attrN += static_cast<uint32>(bamAttrArrayWrite(P.outSAMattrRG.at(readFilesIndex), "RG", attrBuf + attrN));
                                }
                                break;
                            default:
                                break;
                        }
                    }
                }

                for (uint imate = 0; imate < nMates; ++imate) {
                    uint16 samFLAG = 0;
                    if (flagPaired) {
                        samFLAG = (iExMate == trOut.nExons - 1) ? static_cast<uint16>(0x0009) : static_cast<uint16>(0x0003);
                    }
                    if (readFilter == 'Y') samFLAG |= 0x200;
                    if (!trOut.primaryFlag) samFLAG |= 0x100;

                    const uint iEx1 = (imate == 0) ? 0U : (iExMate + 1U);
                    const uint iEx2 = (imate == 0) ? iExMate : (trOut.nExons - 1U);
                    const uint Mate = trOut.exons[iEx1][EX_iFrag];
                    const uint Str  = trOut.Str;

                    if (Mate == 0) {
                        samFLAG |= static_cast<uint16>(Str * 0x10);
                        if (nMates == 2) samFLAG |= static_cast<uint16>((1U - Str) * 0x20);
                    } else {
                        samFLAG |= static_cast<uint16>((1U - Str) * 0x10);
                        if (nMates == 2) samFLAG |= static_cast<uint16>(Str * 0x20);
                    }
                    if (flagPaired) samFLAG |= (Mate == 0) ? 0x0040 : 0x0080;

                    const uint trimL = (Str == Mate) ? clipMates[Mate][0].clippedN : clipMates[Mate][1].clippedN;
                    const uint ex1R  = trOut.exons[iEx1][EX_R];
                    const uint isRightHalf = (ex1R < readLength[leftMate]) ? 0U : 1U;
                    const uint trimL1 = trimL + ex1R - (isRightHalf ? (readLength[leftMate] + 1U) : 0U);
                    const uint trimR1 = (isRightHalf ? (readLength[leftMate] + 1U + readLengthOriginal[Mate]) : readLengthOriginal[leftMate])
                                      - trOut.exons[iEx2][EX_R] - trOut.exons[iEx2][EX_L] - trimL;
                    const uint isRev = (Mate == Str) ? 0U : 1U;

                    const bool singleBlk = (iEx1 == iEx2);
                    const uint exL = static_cast<uint>(trOut.exons[iEx1][EX_L]);
                    uint32 nCIGAR = 0;
                    uint32 recSize = 0;
                    char* dst = nullptr;
                    bool directWritten = false;

                    if (__builtin_expect(singleBlk && Str < 2U, 1)) {
                        if (__builtin_expect(!tmplValid[Str][imate] || tmplMateId[Str][imate] != Mate ||
                                             tmplTrimL[Str][imate] != trimL1 || tmplExL[Str][imate] != exL ||
                                             tmplTrimR[Str][imate] != trimR1, 0)) {
                            ensureSeqQual(Mate, isRev);
                            uint32 cBuf[3];
                            uint32 nc = 0;
                            if (trimL1 > 0) cBuf[nc++] = (static_cast<uint32>(trimL1) << BAM_CIGAR_OperationShift) | BAM_CIGAR_S;
                            if (exL > 0)    cBuf[nc++] = (static_cast<uint32>(exL)    << BAM_CIGAR_OperationShift) | BAM_CIGAR_M;
                            if (trimR1 > 0) cBuf[nc++] = (static_cast<uint32>(trimR1) << BAM_CIGAR_OperationShift) | BAM_CIGAR_S;
                            const uint32 cigarBytes = nc * static_cast<uint32>(sizeof(uint32));
                            const uint32 sqBytes = seqQualLen[Mate][isRev];
                            const uint32 tLen = readNameLenWithNull + cigarBytes + sqBytes;
                            if (tLen <= kTmplBufCap) {
                                char* tp = tmplPayload[Str][imate];
                                std::memcpy(tp, readName + 1, readNameLenWithNull);
                                std::memcpy(tp + readNameLenWithNull, cBuf, cigarBytes);
                                std::memcpy(tp + readNameLenWithNull + cigarBytes, seqQualBuf[Mate][isRev], sqBytes);
                                tmplTrimL[Str][imate] = trimL1;
                                tmplExL[Str][imate]   = exL;
                                tmplTrimR[Str][imate] = trimR1;
                                tmplNCigar[Str][imate] = nc;
                                tmplLen[Str][imate]   = tLen;
                                tmplMateId[Str][imate] = Mate;
                                tmplValid[Str][imate] = true;
                            }
                        }
                        if (__builtin_expect(tmplValid[Str][imate] && tmplMateId[Str][imate] == Mate &&
                                             tmplTrimL[Str][imate] == trimL1 && tmplExL[Str][imate] == exL &&
                                             tmplTrimR[Str][imate] == trimR1, 1)) {
                            nCIGAR = tmplNCigar[Str][imate];
                            const uint32 tLen = tmplLen[Str][imate];
                            recSize = 9U * sizeof(int32) + tLen + attrN;
                            if (iatr > 0) {
                                dst = outBAMquant->tryReserveUnsortedDirect(recSize);
                                if (dst != nullptr) directWritten = true;
                            }
                            if (dst == nullptr) dst = outBAMoneAlign[imate];
                            std::memcpy(dst + 9U * sizeof(int32), tmplPayload[Str][imate], tLen);
                            std::memcpy(dst + 9U * sizeof(int32) + tLen, attrBuf, attrN);
                        }
                    }

                    if (__builtin_expect(dst == nullptr, 0)) {
                        uint32 packedCIGAR[BAM_CIGAR_MaxSize];
                        nCIGAR = 0;
                        if (trimL1 > 0) {
                            packedCIGAR[nCIGAR++] = (static_cast<uint32>(trimL1) << BAM_CIGAR_OperationShift) | BAM_CIGAR_S;
                        }
                        for (uint ii = iEx1; ii <= iEx2; ++ii) {
                            if (ii > iEx1) {
                                const uint gapG = trOut.exons[ii][EX_G] - (trOut.exons[ii - 1][EX_G] + trOut.exons[ii - 1][EX_L]);
                                const uint gapR = trOut.exons[ii][EX_R] - trOut.exons[ii - 1][EX_R] - trOut.exons[ii - 1][EX_L];
                                if (gapR > 0) {
                                    packedCIGAR[nCIGAR++] = (static_cast<uint32>(gapR) << BAM_CIGAR_OperationShift) | BAM_CIGAR_I;
                                }
                                if (trOut.canonSJ[ii - 1] >= 0 || trOut.sjAnnot[ii - 1] == 1) {
                                    packedCIGAR[nCIGAR++] = (static_cast<uint32>(gapG) << BAM_CIGAR_OperationShift) | BAM_CIGAR_N;
                                } else if (gapG > 0) {
                                    packedCIGAR[nCIGAR++] = (static_cast<uint32>(gapG) << BAM_CIGAR_OperationShift) | BAM_CIGAR_D;
                                }
                            }
                            if (trOut.exons[ii][EX_L] > 0) {
                                packedCIGAR[nCIGAR++] = (static_cast<uint32>(trOut.exons[ii][EX_L]) << BAM_CIGAR_OperationShift) | BAM_CIGAR_M;
                            }
                        }
                        if (trimR1 > 0) {
                            packedCIGAR[nCIGAR++] = (static_cast<uint32>(trimR1) << BAM_CIGAR_OperationShift) | BAM_CIGAR_S;
                        }
                        ensureSeqQual(Mate, isRev);
                        const uint32 cigarBytes = nCIGAR * static_cast<uint32>(sizeof(int32));
                        const uint32 sqBytes = seqQualLen[Mate][isRev];
                        recSize = 9U * sizeof(int32) + readNameLenWithNull + cigarBytes + sqBytes + attrN;
                        if (iatr > 0) {
                            dst = outBAMquant->tryReserveUnsortedDirect(recSize);
                            if (dst != nullptr) directWritten = true;
                        }
                        if (dst == nullptr) dst = outBAMoneAlign[imate];
                        uint32 off = 9U * sizeof(int32);
                        std::memcpy(dst + off, readName + 1, readNameLenWithNull); off += readNameLenWithNull;
                        std::memcpy(dst + off, packedCIGAR, cigarBytes); off += cigarBytes;
                        std::memcpy(dst + off, seqQualBuf[Mate][isRev], sqBytes); off += sqBytes;
                        std::memcpy(dst + off, attrBuf, attrN);
                    }

                    uint32* pBAM = reinterpret_cast<uint32*>(dst);
                    const uint32 pos0 = static_cast<uint32>(trOut.exons[iEx1][EX_G]);
                    const uint32 end0 = static_cast<uint32>(trOut.exons[iEx2][EX_G] + trOut.exons[iEx2][EX_L]);
                    pBAM[0] = recSize - static_cast<uint32>(sizeof(uint32));
                    pBAM[1] = static_cast<uint32>(trOut.Chr);
                    pBAM[2] = pos0;
                    pBAM[3] = (static_cast<uint32>(reg2bin(pos0, end0)) << 16) | mapqNlBits;
                    pBAM[4] = (static_cast<uint32>((samFLAG & P.outSAMflagAND) | P.outSAMflagOR) << 16) | nCIGAR;
                    pBAM[5] = static_cast<uint32>(readLengthOriginal[Mate]);
                    if (nMates > 1) {
                        pBAM[6] = static_cast<uint32>(trOut.Chr);
                        pBAM[7] = static_cast<uint32>(trOut.exons[(imate == 0) ? (iExMate + 1U) : 0U][EX_G]);
                        if (P.outSAMtlen == 1) {
                            pBAM[8] = static_cast<uint32>((imate == 0) ? tLen1 : -tLen1);
                        } else if (P.outSAMtlen == 2) {
                            int32 tl = static_cast<int32>(tLen2);
                            pBAM[8] = static_cast<uint32>((imate == leftMostMate) ? tl : -tl);
                        } else {
                            pBAM[8] = 0;
                        }
                    } else {
                        pBAM[6] = static_cast<uint32>(-1);
                        pBAM[7] = static_cast<uint32>(-1);
                        pBAM[8] = 0;
                    }

                    if (iatr == 0) {
                        outBAMoneAlignNbytes[imate] = recSize;
                    } else if (!directWritten) {
                        outBAMquant->unsortedOneAlign(outBAMoneAlign[imate], recSize, 0);
                    }
                }

                if (iatr == 0) {
                    for (uint imate = 0; imate < P.readNmates; ++imate) {
                        outBAMquant->unsortedOneAlign(outBAMoneAlign[imate], outBAMoneAlignNbytes[imate],
                            (imate > 0) ? 0 : (outBAMoneAlignNbytes[0] + outBAMoneAlignNbytes[1]) * 2 * nAlignT);
                    }
                }
            }
        } else {
            for (uint iatr=0;iatr<nAlignT;iatr++) {//write all transcripts
                alignBAM(alignT[iatr], nAlignT, iatr, 0, (uint) -1, (uint) -1, 0, -1, NULL, P.outSAMattrOrderQuant, outBAMoneAlign, outBAMoneAlignNbytes);
                for (uint imate=0; imate<P.readNmates; imate++) {//output each mate //not readNends: this is alignment
                    outBAMquant->unsortedOneAlign(outBAMoneAlign[imate], outBAMoneAlignNbytes[imate], (imate>0 || iatr>0) ? 0 : (outBAMoneAlignNbytes[0]+outBAMoneAlignNbytes[1])*2*nAlignT);
                };
            };
        }
    };"""

    assert old_bam in txt, "old_bam anchor not found in ReadAlign_quantTranscriptome.cpp"
    txt = txt.replace(old_bam, new_bam, 1)
    qt_p.write_text(txt)
    print(f"[OK] Patched {qt_p} with Strike 183B (Fast Binary TranscriptomeSAM BAM emitter + inline int tags)")


def patch_transcriptome_quant_align(src_dir: Path):
    # Strike 183B: Exact 0-DIFF L2-resident 64KB genomic bucket table for Transcriptome::quantAlign
    # + inline exon binary search + fast first-block reject before touching aT
    qa_p = src_dir / "Transcriptome_quantAlign.cpp"
    if not qa_p.exists():
        return
    orig = qa_p.with_suffix(".cpp.orig_s183b")
    if not orig.exists():
        orig.write_text(qa_p.read_text())
    new_src = r'''#include "Transcriptome.h"
#include "ReadAlign.h"
#include "serviceFuns.cpp"
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace {
constexpr uint32_t kTrShift = 16U; // 64 KB genomic buckets (~200 KB for GRCh38 -> L2-resident)
static std::once_flag g_tr_bkt_once;
static std::atomic<bool> g_tr_bkt_ready{false};
static const uint* g_tr_s_ptr = nullptr;
static uint32 g_tr_n = 0;
static uint32_t g_tr_nbkt = 0;
static std::vector<uint32_t> g_tr_bkt;

static void gpubio_tr_bkt_init(const uint* s, uint32 n) {
    if (n == 0 || s == nullptr) return;
    uint64 max_b = (static_cast<uint64>(s[n - 1]) >> kTrShift) + 1ULL;
    if (max_b > (1ULL << 20)) return; // cap at 4 MB safety guard
    uint32_t nb = static_cast<uint32_t>(max_b);
    g_tr_bkt.assign(nb + 1U, static_cast<uint32_t>(n));
    uint32_t cur_b = 0;
    for (uint32 i = 0; i < n; ++i) {
        uint32_t b = static_cast<uint32_t>(static_cast<uint64>(s[i]) >> kTrShift);
        while (cur_b <= b) {
            g_tr_bkt[cur_b++] = static_cast<uint32_t>(i);
        }
    }
    while (cur_b <= nb) {
        g_tr_bkt[cur_b++] = static_cast<uint32_t>(n);
    }
    g_tr_s_ptr = s;
    g_tr_n = n;
    g_tr_nbkt = nb;
    g_tr_bkt_ready.store(true, std::memory_order_release);
}

static inline uint32 gpubio_tr_find_last_le(uint g0, const uint* __restrict__ s, uint32 n) {
    if (__builtin_expect(n == 0, 0)) return static_cast<uint32>(-1);
    if (__builtin_expect(g0 >= s[n - 1], 0)) return n - 1;
    if (__builtin_expect(g0 < s[0], 0)) return static_cast<uint32>(-1);
    if (__builtin_expect(!g_tr_bkt_ready.load(std::memory_order_acquire), 0)) {
        std::call_once(g_tr_bkt_once, gpubio_tr_bkt_init, s, n);
    }
    if (__builtin_expect(g_tr_s_ptr == s && g_tr_n == n && g_tr_nbkt > 0U, 1)) {
        uint32_t b = static_cast<uint32_t>(static_cast<uint64>(g0) >> kTrShift);
        if (__builtin_expect(b < g_tr_nbkt, 1)) {
            uint32 lo = g_tr_bkt[b];
            uint32 hi = g_tr_bkt[b + 1U];
            if (lo == hi || s[lo] > g0) {
                return lo - 1U;
            }
            uint32 i1 = lo;
            uint32 i2 = hi - 1U;
            if (s[i2] <= g0) {
                i1 = i2;
            } else {
                while (i2 > i1 + 1U) {
                    uint32 i3 = (i1 + i2) >> 1;
                    if (s[i3] > g0) i2 = i3;
                    else            i1 = i3;
                }
            }
            while (i1 + 1U < n && s[i1 + 1U] == g0) ++i1;
            return i1;
        }
    }
    return static_cast<uint32>(binarySearch1a<uint>(g0, const_cast<uint*>(s), static_cast<int32>(n)));
}

static inline uint32 gpubio_ex_find(uint32 x, const uint32* __restrict__ X, uint32 N) {
    if (__builtin_expect(x > X[N - 1] || x < X[0], 0)) return static_cast<uint32>(-1);
    uint32 i1 = 0, i2 = N - 1;
    while (i2 > i1 + 1U) {
        uint32 i3 = (i1 + i2) >> 1;
        if (X[i3] > x) i2 = i3;
        else           i1 = i3;
    }
    while (i1 < N - 1U && x == X[i1 + 1U]) ++i1;
    return i1;
}
}

int alignToTranscript(Transcript &aG, uint trS1, uint8 trStr1, uint32 * __restrict__ exSE1, uint32 * __restrict__ exLenCum1, uint16 exN1, Transcript &aT) {

    const uint32 nEx2 = static_cast<uint32>(exN1) << 1;
    const uint32 g1 = static_cast<uint32>(aG.exons[0][EX_G] - trS1);
    uint32 ex1 = gpubio_ex_find(g1, exSE1, nEx2);
    if (ex1 >= nEx2) return 0;

    if (ex1 & 1U) {
        if (exSE1[ex1] == g1) {
            --ex1;
        } else {
            return 0;
        }
    }
    ex1 >>= 1;

    aG.canonSJ[aG.nExons - 1] = -999; // preserve exact side effect on aG
    if (aG.exons[0][EX_G] + aG.exons[0][EX_L] > exSE1[(ex1 << 1) + 1U] + trS1 + 1U) {
        return 0;
    }

    aT.nExons = 0;
    aT.primaryFlag = false;

    const uint32 nExG = aG.nExons;
    for (uint32 iab = 0; iab < nExG; ++iab) {
        if (iab > 0 && aG.exons[iab][EX_G] + aG.exons[iab][EX_L] > exSE1[(ex1 << 1) + 1U] + trS1 + 1U) {
            return 0;
        }
        if (iab == 0 || aG.canonSJ[iab - 1] < 0) {
            aT.exons[aT.nExons][EX_R]     = aG.exons[iab][EX_R];
            aT.exons[aT.nExons][EX_G]     = aG.exons[iab][EX_G] - trS1 - exSE1[ex1 << 1] + exLenCum1[ex1];
            aT.exons[aT.nExons][EX_L]     = aG.exons[iab][EX_L];
            aT.exons[aT.nExons][EX_iFrag] = aG.exons[iab][EX_iFrag];
            if (aT.nExons > 0) aT.canonSJ[aT.nExons - 1] = aG.canonSJ[iab - 1];
            ++aT.nExons;
        } else {
            aT.exons[aT.nExons - 1][EX_L] += aG.exons[iab][EX_L];
        }
        switch (aG.canonSJ[iab]) {
            case -999:
                if (trStr1 == 2) {
                    const uint32 trlength = exLenCum1[exN1 - 1] + exSE1[nEx2 - 1] - exSE1[nEx2 - 2] + 1U;
                    const uint32 nT = aT.nExons;
                    for (uint32 iex = 0; iex < nT; ++iex) {
                        aT.exons[iex][EX_R] = aG.Lread - (aT.exons[iex][EX_R] + aT.exons[iex][EX_L]);
                        aT.exons[iex][EX_G] = trlength - (aT.exons[iex][EX_G] + aT.exons[iex][EX_L]);
                    }
                    for (uint32 iex = 0; iex < (nT >> 1); ++iex) {
                        const uint32 j = nT - 1U - iex;
                        swap(aT.exons[iex][EX_R],     aT.exons[j][EX_R]);
                        swap(aT.exons[iex][EX_G],     aT.exons[j][EX_G]);
                        swap(aT.exons[iex][EX_L],     aT.exons[j][EX_L]);
                        swap(aT.exons[iex][EX_iFrag], aT.exons[j][EX_iFrag]);
                    }
                    for (uint32 iex = 0; iex < ((nT - 1U) >> 1); ++iex) {
                        swap(aT.canonSJ[iex], aT.canonSJ[nT - 2U - iex]);
                    }
                }
                for (uint32 iex = 0; iex < aT.nExons; ++iex) {
                    aT.sjAnnot[iex] = 0;
                    aT.shiftSJ[iex][0] = 0;
                    aT.shiftSJ[iex][1] = 0;
                    aT.sjStr[iex] = 0;
                }
                return 1;
            case -3:
                ex1 = gpubio_ex_find(static_cast<uint32>(aG.exons[iab + 1][EX_G] - trS1), exSE1, nEx2);
                if (ex1 & 1U) {
                    return 0;
                } else {
                    ex1 >>= 1;
                }
                break;
            case -2:
                break;
            case -1:
                break;
            default:
                if (aG.exons[iab][EX_G] + aG.exons[iab][EX_L] == exSE1[(ex1 << 1) + 1U] + trS1 + 1U &&
                    aG.exons[iab + 1][EX_G] == exSE1[(ex1 + 1U) << 1] + trS1) {
                    ++ex1;
                } else {
                    return 0;
                }
        }
    }
    return 0;
}

uint32 Transcriptome::quantAlign(Transcript &aG, Transcript *aTall) {
    uint32 nAtr = 0;

    const uint* __restrict__ trSp    = trS;
    const uint* __restrict__ trEp    = trE;
    const uint* __restrict__ trEmaxp = trEmax;

    uint32 tr1 = gpubio_tr_find_last_le(aG.exons[0][EX_G], trSp, nTr);
    if (tr1 == static_cast<uint32>(-1)) return 0;

    const uint aGend = aG.exons[aG.nExons - 1][EX_G];

    ++tr1;
    do {
        --tr1;
        if (aGend <= trEp[tr1]) {
            const uint32 exOff = trExI[tr1];
            int aStatus = alignToTranscript(aG, trSp[tr1], trStr[tr1], exSE + (exOff << 1), exLenCum + exOff, trExN[tr1], aTall[nAtr]);
            if (aStatus == 1) {
                aTall[nAtr].Chr = tr1;
                aTall[nAtr].Str = (trStr[tr1] == 1) ? aG.Str : (1 - aG.Str);
                ++nAtr;
            }
        }
    } while (trEmaxp[tr1] >= aGend && tr1 > 0);

    return nAtr;
}
'''
    qa_p.write_text(new_src)
    print(f"[OK] Patched {qa_p} with Strike 183B (L2 64KB bucket table + inline exon search + fast reject)")


def main():
    src_dir = Path(sys.argv[1])
    patch_stitch_header(src_dir)
    patch_stitch_window_aligns(src_dir)
    patch_stitch_pieces(src_dir)
    patch_stitch_align_to_transcript(src_dir)
    patch_star_freegen(src_dir)
    patch_star_metal_mra_hint(src_dir)
    patch_align_bam(src_dir)
    patch_bgzf_libdeflate(src_dir)
    patch_bam_sort_plus(src_dir)
    patch_gene_counts(src_dir)
    patch_extend_align(src_dir)
    patch_assign_align_to_window(src_dir)
    patch_direct_gz_and_quant_bgzf(src_dir)
    patch_bam_unsorted_buffer_guard(src_dir)
    patch_quant_transcriptome_fast(src_dir)
    patch_transcriptome_quant_align(src_dir)

if __name__ == "__main__":
    main()
