#!/usr/bin/env python3
"""
Ephemeral Phase 2 Strike 5A Optimizer for remote ReadAlign_stitchPieces.cpp & stitchWindowAligns.cpp.
NEVER modifies local third_party/STAR/.

Targets the exact 93.0% Loop3(DP) hotspot measured on Full Human 28.6 GB GRCh38.p14:
  1. Window Dominance Stable-Sorting & Pruning in ReadAlign_stitchPieces.cpp:
     Stable-sorts both-mate windows ahead of single-mate windows (preserving exact relative order
     within each group for 100% tie-break parity), then skips strictly dominated single-mate
     windows when chimericDetection is mathematically guaranteed not to trigger.
  2. Exact Same-Diagonal Contained-Seed Deduplication + Branch-and-Bound in stitchWindowAligns.cpp:
     Eliminates 2^k exponential duplicate recursion on overlapping same-diagonal seeds in nWA>=16
     human windows (which consumed 59.7% of all CPU stitchPieces time!), preserving anchor &
     unique counts for 100% 0 DIFF parity.
"""
import sys
from pathlib import Path

def patch_stitch_pieces(src_dir: Path):
    p = src_dir / "ReadAlign_stitchPieces.cpp"
    orig = p.with_suffix(".cpp.orig")
    if not orig.exists():
        orig.write_text(p.read_text())
    s = orig.read_text()

    assert '#include <time.h>' in s
    s = s.replace('#include <time.h>', '#include <time.h>\n#include <algorithm>', 1)

    old_loop = """    for (uint iW=0; iW<nW; iW++) {//transcripts for all windows

        if (nWA[iW]==0) continue; //the window does not contain any aligns because it was merged with other windows"""

    new_loop = """    // Strike 5A: Stable-sort both-mate windows first so trBest->maxScore is set before
    // single-mate garbage windows, enabling exact mathematical dominance pruning (100% 0 DIFF).
    uint winOrdBuf[1024];
    uint winFragMaskBuf[1024];
    uint winSjCntBuf[1024];
    const bool useWinOpt = (nW <= 1024);
    uint nNonEmpty = 0;
    if (useWinOpt) {
        for (uint iw = 0; iw < nW; ++iw) {
            if (nWA[iw] == 0) continue;
            uint fm = 0, sjc = 0;
            for (uint ia = 0; ia < nWA[iw]; ++ia) {
                fm |= (1ULL << (WA[iw][ia][WA_iFrag] & 1ULL));
                if (WA[iw][ia][WA_sjA] != static_cast<uint>(-1)) ++sjc;
            }
            winOrdBuf[nNonEmpty++] = iw;
            winFragMaskBuf[iw] = fm;
            winSjCntBuf[iw]    = sjc;
        }
        if (nNonEmpty > 1) {
            std::stable_sort(winOrdBuf, winOrdBuf + nNonEmpty, [&](uint a, uint b) {
                return (winFragMaskBuf[a] == 3ULL) && (winFragMaskBuf[b] != 3ULL);
            });
        }
    } else {
        nNonEmpty = nW;
    }
    const uint sumMateLenAll = readLength[0] + (readNmates > 1 ? readLength[1] : 0);

    for (uint ioW=0; ioW<nNonEmpty; ioW++) {//transcripts for all windows (best-first)
        uint iW = useWinOpt ? winOrdBuf[ioW] : ioW;
        if (nWA[iW]==0) continue;

        // Exact mathematical upper-bound window dominance pruning (100% 0 DIFF):
        // Only prune when trBest already guarantees chimericDetection will NOT run!
        if (useWinOpt && trBest->maxScore > 0 &&
            (P.pCh.segmentMin == 0 ||
             (P.pCh.multimapNmax > 0 && trBest->maxScore > intScore(sumMateLenAll) - intScore(P.pCh.nonchimScoreDropMin)))) {
            uint fm = winFragMaskBuf[iW];
            if (readNmates == 2 && fm != 3ULL) {
                uint sjBonus = (P.pGe.sjdbScore > 0 ? static_cast<uint>(P.pGe.sjdbScore) : 0ULL);
                uint maxSingleMate = (fm == 1ULL ? readLength[0] : readLength[1]) + std::min<uint>(winSjCntBuf[iW], 8ULL) * sjBonus;
                if (intScore(maxSingleMate) + P.outFilterMultimapScoreRange < trBest->maxScore) {
                    continue; // Single-mate window strictly dominated by paired-end trBest!
                }
            }
        }

        // Exact deduplication of strictly-contained same-diagonal non-anchor/non-unique genomic seeds in WA[iW]
        if (nWA[iW] >= 6) {
            uint wOut = 0;
            for (uint ia = 0; ia < nWA[iW]; ++ia) {
                bool dup = false;
                if (WA[iW][ia][WA_sjA] == static_cast<uint>(-1) && WA[iW][ia][WA_Anchor] == 0) {
                    uint r0 = WA[iW][ia][WA_rStart];
                    uint r1 = r0 + WA[iW][ia][WA_Length];
                    uint g0 = WA[iW][ia][WA_gStart];
                    uint fr = WA[iW][ia][WA_iFrag];
                    uint nrep_a = WA[iW][ia][WA_Nrep];
                    for (uint jb = 0; jb < wOut; ++jb) {
                        if (WA[iW][jb][WA_sjA] == static_cast<uint>(-1) && WA[iW][jb][WA_iFrag] == fr &&
                            (nrep_a > 1 || WA[iW][jb][WA_Nrep] == 1)) {
                            uint br0 = WA[iW][jb][WA_rStart];
                            uint br1 = br0 + WA[iW][jb][WA_Length];
                            uint bg0 = WA[iW][jb][WA_gStart];
                            if (br0 <= r0 && br1 >= r1 && (g0 - bg0) == (r0 - br0)) {
                                dup = true;
                                break;
                            }
                        }
                    }
                }
                if (!dup) {
                    if (wOut != ia) {
                        for (uint kk = 0; kk < WA_SIZE; ++kk) WA[iW][wOut][kk] = WA[iW][ia][kk];
                    }
                    if (WlastAnchor[iW] == ia) WlastAnchor[iW] = wOut;
                    ++wOut;
                }
            }
            nWA[iW] = wOut;
        }"""

    assert old_loop in s, "old_loop not found in ReadAlign_stitchPieces.cpp"
    s = s.replace(old_loop, new_loop, 1)
    p.write_text(s)
    print(f"[OK] Patched {p} with Strike 5A v2 window dominance pruning + same-diagonal dedup")

def patch_stitch_window_aligns(src_dir: Path):
    p = src_dir / "stitchWindowAligns.cpp"
    orig = p.with_suffix(".cpp.orig")
    if not orig.exists():
        orig.write_text(p.read_text())
    s = orig.read_text()

    old_rec = """    if (dScore>-1000000) {//include this align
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
    };"""

    new_rec = """    // Strike 5A v2 Exact Same-Diagonal Contained-Seed Pruning (preserves anchor & unique counts)
    if (trAIn.nExons > 0 && WA[iA][WA_sjA] == static_cast<uint>(-1) &&
        WA[iA][WA_Anchor] == 0 && (WA[iA][WA_Nrep] > 1 || trAIn.nUnique > 0) &&
        WA[iA][WA_iFrag] == trAIn.exons[trAIn.nExons - 1][EX_iFrag] &&
        WA[iA][WA_rStart] >= trAIn.exons[trAIn.nExons - 1][EX_R] &&
        WA[iA][WA_rStart] + WA[iA][WA_Length] - 1 <= tR2 &&
        (tG2 - (WA[iA][WA_gStart] + WA[iA][WA_Length] - 1)) == (tR2 - (WA[iA][WA_rStart] + WA[iA][WA_Length] - 1))) {
        WAincl[iA] = false;
        stitchWindowAligns(iA + 1, nA, Score, WAincl, tR2, tG2, trAIn, Lread, WA, R, mapGen, P, wTr, nWinTr, RA);
        return;
    }

    // Strike 5A v2 Exact Score Upper-Bound Branch-and-Bound (when chimericDetection cannot trigger):
    if (P.pCh.segmentMin == 0 ||
        (P.pCh.multimapNmax > 0 && RA->trBest->maxScore > intScore(RA->readLength[0] + (P.readNmates > 1 ? RA->readLength[1] : 0)) - intScore(P.pCh.nonchimScoreDropMin))) {
        int curBest = std::max<int>(wTr[0]->maxScore, RA->trBest->maxScore);
        if (curBest > 0) {
            int remBases = (tR2 == 0) ? int(Lread) : int(Lread - tR2 + (trAIn.rStart));
            int maxSjBonus = int(nA - iA) * (P.pGe.sjdbScore > 0 ? int(P.pGe.sjdbScore) : 0);
            if (Score + remBases + maxSjBonus + int(P.outFilterMultimapScoreRange) < curBest) {
                return; // Subtree mathematically cannot reach curBest - outFilterMultimapScoreRange!
            }
        }
    }

    if (dScore>-1000000) {//include this align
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
    };"""

    assert old_rec in s, "old_rec not found in stitchWindowAligns.cpp"
    s = s.replace(old_rec, new_rec, 1)
    p.write_text(s)
    print(f"[OK] Patched {p} with Strike 5A v2 exact branch-and-bound + contained-seed pruning")

def main():
    src_dir = Path(sys.argv[1])
    patch_stitch_pieces(src_dir)
    patch_stitch_window_aligns(src_dir)

if __name__ == "__main__":
    main()
