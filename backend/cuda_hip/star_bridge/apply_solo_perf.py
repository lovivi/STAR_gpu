#!/usr/bin/env python3
"""Deterministic x86 perf patches for STARsolo post-map counting.

Current patch (P0-3, first step):
  * Parallelize the Solo "inputRecords" text-temp-file ingestion for the common
    CB_UMI_Simple / Gene (and Gene-family) setup where readInfo/readStats/
    readIndex are all disabled. In that setup each per-thread temp stream is
    independent, and the final CB-grouped record layout must exactly match the
    serial thread0..threadN order. We parse every stream in parallel into a
    compact per-thread list, count per-(thread,CB), compute the exact global
    offsets, and scatter into rGeneUMI in thread order.
  * All other configurations still use the original single-thread
    SoloReadFeature::inputRecords path.
  * Set GPUBIO_SOLO_SERIAL=1 to force the original serial path for A/B tests.

The snapshots are generated from the pristine official STAR 2.7.11b sources
(star_vanilla/source) the first time this patcher sees a build tree. Never edit
star_gpu/source/SoloFeature_countCBgeneUMI.cpp or SoloReadFeature_inputRecords.cpp
by hand; edit this patcher + delete the corresponding *.orig_solo_perf snapshot
(or copy pristine sources) so builds are reproducible.
"""
from pathlib import Path
import argparse


def load_snapshot(path: Path) -> str:
    orig = Path(str(path) + ".orig_solo_perf")
    if not orig.exists():
        orig.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    return orig.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 1) SoloReadFeature.h: compact record + parallel-ingest method
# ---------------------------------------------------------------------------
HEADER_ANCHOR = """    void inputRecords(uint32 **cbP, uint32 cbPstride, vector<uint32> &cbReadCountTotal, vector<readInfoStruct> &readInfo, SoloReadFlagClass &readFlagCounts,
                      vector<uint32> &nReadPerCBunique1, vector<uint32> &nReadPerCBmulti1);
"""
HEADER_ADD = """    // Compact per-thread record used by the P0-3 parallel Gene ingestion fast path.
    struct CompactInputRecord {
        uint64 umi;
        uint32 feature;
        uint32 cb;
    };
    void inputRecordsCompact(vector<CompactInputRecord> &records,
                             vector<uint32> &nReadPerCBunique,
                             vector<uint32> &nReadPerCBmulti,
                             const vector<uint32> &cbReadCountTotal);
"""


def patch_header(src: str) -> str:
    assert HEADER_ANCHOR in src, "SoloReadFeature.h anchor not found"
    if "CompactInputRecord" not in src:
        src = src.replace(HEADER_ANCHOR, HEADER_ANCHOR + HEADER_ADD, 1)
    return src


# ---------------------------------------------------------------------------
# 2) SoloReadFeature_inputRecords.cpp: implement inputRecordsCompact
# ---------------------------------------------------------------------------
INPUT_FUNC = r"""
// ---------------------------------------------------------------------------
// P0-3 parallel-capable ingest for the default CB_UMI_Simple/Gene setup.
// Preconditions (enforced by SoloFeature::countCBgeneUMI):
//   readInfoYes == false, readIndexYes == false, readStatsYes == false,
//   pSolo.cbWLyes == true, rguStride == 2, non-multimapper feature stream.
// The parsing/CB-match/stat semantics below deliberately mirror inputRecords()
// for these settings. The only change is that counted records are appended to
// a per-thread compact vector instead of directly advancing cbP[cb].
// ---------------------------------------------------------------------------
void SoloReadFeature::inputRecordsCompact(vector<CompactInputRecord> &records,
                                          vector<uint32> &nReadPerCBunique,
                                          vector<uint32> &nReadPerCBmulti,
                                          const vector<uint32> &cbReadCountTotal)
{
    streamReads->flush();
    streamReads->seekg(0, std::ios::beg);

    uint32 feature;
    uint64 umi, iread = 0;
    int32 cbmatch;
    vector<uint32> trIdDist;
    SoloReadFlagClass unusedFlags;
    records.clear();

    while (soloInputFeatureUMI(streamReads, featureType, false, P.sjAll, iread, cbmatch,
                               feature, umi, trIdDist, unusedFlags)) {
        if (feature == (uint32)(-1)) {
            streamReads->ignore((uint32)-1, '\n');
            continue;
        };

        bool readIsCounted = false;
        bool noMMtoWLwithoutExact = false;
        bool noTooManyWLmatches = false;
        int64 cb = 0;

        if (cbmatch <= 1) {
            *streamReads >> cb;
            if (pSolo.CBmatchWL.oneExact && cbmatch == 1 && cbReadCountTotal[cb] == 0) {
                noMMtoWLwithoutExact = true;
            } else {
                if (!pSolo.cbWLyes) {
                    cb = binarySearchExact<uintCB>(cb, pSolo.cbWL.data(), pSolo.cbWLsize);
                    if (cb + 1 == 0)
                        continue;
                };
                readIsCounted = true;
            };
        } else {
            #ifdef MATCH_CellRanger
            double ptot = 0.0, pmax = 0.0, pin;
            #else
            float ptot = 0.0, pmax = 0.0, pin;
            #endif
            for (uint32 ii = 0; ii < (uint32)cbmatch; ii++) {
                uint32 cbin;
                char qin;
                *streamReads >> cbin >> qin;
                if (cbReadCountTotal[cbin] > 0) {
                    qin -= pSolo.QSbase;
                    qin = qin < pSolo.QSmax ? qin : pSolo.QSmax;
                    pin = cbReadCountTotal[cbin] * std::pow(10.0, -qin / 10.0);
                    ptot += pin;
                    if (pin > pmax) {
                        cb = cbin;
                        pmax = pin;
                    };
                };
            };
            if (ptot > 0.0 && pmax >= pSolo.cbMinP * ptot) {
                readIsCounted = true;
            } else {
                noTooManyWLmatches = true;
            };
        };

        // readIndexYes is false on this path: every record enters this block,
        // matching inputRecords() exactly.
        if (cbmatch == 0) {
            stats.V[stats.yessubWLmatchExact]++;
        } else if (noMMtoWLwithoutExact) {
            stats.V[stats.noMMtoWLwithoutExact]++;
        } else if (noTooManyWLmatches) {
            stats.V[stats.noTooManyWLmatches]++;
        };

        if (readIsCounted) {
            uint32 cb32 = (uint32)cb;
            records.push_back({umi, feature, cb32});
            if (feature < geneMultMark)
                nReadPerCBunique[cb32]++;
            else
                nReadPerCBmulti[cb32]++;
        };
    };
};
"""


def patch_input(src: str) -> str:
    if "inputRecordsCompact" in src:
        return src
    # Match the end of the existing inputRecords function (including final };
    marker = "        };\n    };\n};\n"
    assert marker in src, "inputRecords tail marker not found"
    return src + INPUT_FUNC


# ---------------------------------------------------------------------------
# 3) SoloFeature_countCBgeneUMI.cpp: parallel parse + deterministic regroup
# ---------------------------------------------------------------------------
COUNT_INCLUDE_ANCHOR = '#include "systemFunctions.h"\n'
COUNT_INCLUDE_ADD = '#include <cstdlib>\n#include "SoloFeatureTypes.h"\n'

COUNT_HELPER = r"""
// P0-3 eligibility guard: only the default Gene-family configuration whose
// temp streams are fully independent of readInfo/readStats is parallelized.
static bool soloParallelInputEligible(const Parameters &P, const ParametersSolo &pSolo,
                                      int32 featureType, uint32 rguStride, uint64 nReadsMapped)
{
    if (std::getenv("GPUBIO_SOLO_SERIAL") != nullptr) return false;
    if (P.runThreadN <= 1 || rguStride != 2U) return false;
    if (!pSolo.cbWLyes || pSolo.multiMap.yes.multi) return false;
    if (pSolo.readInfoYes[featureType] || pSolo.readIndexYes[featureType] || pSolo.readStatsYes[featureType]) return false;
    if (nReadsMapped * (uint64)rguStride >= 4294967290ULL) return false;
    switch (featureType) {
        case SoloFeatureTypes::Gene:
        case SoloFeatureTypes::GeneFull:
        case SoloFeatureTypes::GeneFull_Ex50pAS:
        case SoloFeatureTypes::GeneFull_ExonOverIntron:
            return true;
        default:
            return false;
    };
};
"""

COUNT_OLD = """    vector<uint32> nReadPerCBunique1(pSolo.cbWLsize), nReadPerCBmulti1(pSolo.cbWLsize); //temp arrays to record # of reads for all cells in the WL
    for (int ii=0; ii<P.runThreadN; ii++) {//TODO: this can be parallelized
        readFeatAll[ii]->inputRecords(rCBpa, rguStride, readBarSum->cbReadCountExact, readInfo, readFlagCounts, nReadPerCBunique1, nReadPerCBmulti1);
        readFeatSum->addStats(*readFeatAll[ii]);//sum stats: has to be done after inputRecords, since the stats values are updated there
    };
    readFlagCounts.countsAddNoCBarray(readFeatSum->readFlag.flagCountsNoCB);//add no-CB counts calculated in SoloReadFeature_record.cpp and not recorded to temp Solo files
"""

COUNT_NEW = """    vector<uint32> nReadPerCBunique1(pSolo.cbWLsize), nReadPerCBmulti1(pSolo.cbWLsize); //temp arrays to record # of reads for all cells in the WL
    if (soloParallelInputEligible(P, pSolo, featureType, rguStride, nReadsMapped)) {
        P.inOut->logMain << timeMonthDayTime() << " ... Solo P0-3 parallel input ingestion (" << P.runThreadN << " threads)" << endl;
        const int N = P.runThreadN;
        const uint32 W = pSolo.cbWLsize;
        vector<vector<SoloReadFeature::CompactInputRecord>> recs(N);
        vector<vector<uint32>> thrUnique(N), thrMulti(N);
        for (int ii = 0; ii < N; ++ii) {
            uint64 reserveN = 0;
            for (uint32 cb = 0; cb < W; ++cb) reserveN += readFeatAll[ii]->cbReadCount[cb];
            recs[ii].reserve((size_t)reserveN);
            thrUnique[ii].assign(W, 0);
            thrMulti[ii].assign(W, 0);
        };

        #pragma omp parallel for num_threads(N) schedule(static)
        for (int ii = 0; ii < N; ++ii) {
            readFeatAll[ii]->inputRecordsCompact(recs[ii], thrUnique[ii], thrMulti[ii], readBarSum->cbReadCountExact);
        };
        for (int ii = 0; ii < N; ++ii) {
            readFeatSum->addStats(*readFeatAll[ii]);
        };

        // Exact layout: for each CB, records from thread 0 in stream order, then
        // thread 1, ... This is identical to the serial inputRecords order.
        vector<uint32> baseIdx(W);
        vector<uint32> cursor((size_t)N * W, 0);
        for (uint32 cb = 0; cb < W; ++cb) baseIdx[cb] = (uint32)(rCBpa[cb] - rGeneUMI);
        for (int ii = 0; ii < N; ++ii) {
            for (const auto &rec : recs[ii]) ++cursor[(size_t)ii * W + rec.cb];
        };
        #pragma omp parallel for num_threads(N) schedule(static)
        for (uint32 cb = 0; cb < W; ++cb) {
            uint64 off = baseIdx[cb];
            uint64 nU = 0, nM = 0;
            for (int ii = 0; ii < N; ++ii) {
                uint32 &c = cursor[(size_t)ii * W + cb];
                uint32 cnt = c;
                c = (uint32)off;
                off += (uint64)cnt * rguStride;
                nU += thrUnique[ii][cb];
                nM += thrMulti[ii][cb];
            };
            rCBpa[cb] = rGeneUMI + off;
            nReadPerCBunique1[cb] = (uint32)nU;
            nReadPerCBmulti1[cb] = (uint32)nM;
        };
        #pragma omp parallel for num_threads(N) schedule(static)
        for (int ii = 0; ii < N; ++ii) {
            uint32 *cur = cursor.data() + (size_t)ii * W;
            for (const auto &rec : recs[ii]) {
                uint32 &pos = cur[rec.cb];
                rGeneUMI[pos] = rec.feature;
                rGeneUMI[pos + 1] = (uint32)rec.umi;
                pos += rguStride;
            };
        };
        recs.clear();
    } else {
        for (int ii=0; ii<P.runThreadN; ii++) {//TODO: this can be parallelized
            readFeatAll[ii]->inputRecords(rCBpa, rguStride, readBarSum->cbReadCountExact, readInfo, readFlagCounts, nReadPerCBunique1, nReadPerCBmulti1);
            readFeatSum->addStats(*readFeatAll[ii]);//sum stats: has to be done after inputRecords, since the stats values are updated there
        };
    };
    readFlagCounts.countsAddNoCBarray(readFeatSum->readFlag.flagCountsNoCB);//add no-CB counts calculated in SoloReadFeature_record.cpp and not recorded to temp Solo files
"""


def patch_count(src: str) -> str:
    if COUNT_INCLUDE_ANCHOR not in src:
        raise AssertionError("countCB include anchor missing")
    if "soloParallelInputEligible" not in src:
        src = src.replace(COUNT_INCLUDE_ANCHOR, COUNT_INCLUDE_ANCHOR + COUNT_INCLUDE_ADD, 1)
        src = src.replace("void SoloFeature::countCBgeneUMI()\n", COUNT_HELPER + "\nvoid SoloFeature::countCBgeneUMI()\n", 1)
    assert COUNT_OLD in src, "countCB input loop anchor not found"
    src = src.replace(COUNT_OLD, COUNT_NEW, 1)
    return src


# ---------------------------------------------------------------------------
# 4) SoloFeature_collapseUMIall.cpp: parallel per-CB UMI collapse for the
#    default CB_UMI_Simple/Gene configuration (multiMap Unique, no
#    MultiGeneUMI filtering, 1MM_All dedup, no readInfo correction output).
# ---------------------------------------------------------------------------
COLLAPSE_ANCHOR = """void SoloFeature::collapseUMIall() 
{
    vector<uint32> umiArray(nReadPerCBmax*umiArrayStride);//temp array for collapsing UMI
"""

COLLAPSE_BRANCH = r"""void SoloFeature::collapseUMIall() 
{
    const bool parCollapse = std::getenv("GPUBIO_SOLO_SERIAL") == nullptr
        && std::getenv("GPUBIO_SOLO_COLLAPSE_SERIAL") == nullptr
        && P.runThreadN > 1 && nCB > 0 && readInfo.empty()
        && !pSolo.multiMap.yes.multi && !pSolo.umiFiltering.yes
        && pSolo.umiDedup.yes.N == 1 && pSolo.umiDedup.yes.All
        && pSolo.umiDedup.types.size() == 1
        && countMatStride == 2 && pSolo.umiDedup.countInd.All == 1;
    if (parCollapse) {
        P.inOut->logMain << timeMonthDayTime() << " ... Solo P0-3 parallel UMI collapse (" << P.runThreadN << " threads)" << endl;
        const int N = P.runThreadN;
        const int M = N * 4;
        struct SoloCollapseChunk { uint64 c0 = 0, c1 = 0; vector<uint32> data; };
        vector<SoloCollapseChunk> chunks(M);
        for (int t = 0; t < M; ++t) {
            chunks[t].c0 = (uint64)nCB * (uint64)t / (uint64)M;
            chunks[t].c1 = (uint64)nCB * (uint64)(t + 1) / (uint64)M;
        };
        #pragma omp parallel num_threads(N)
        {
            vector<uint32> umiArr((size_t)nReadPerCBmax * umiArrayStride);
            unordered_map<uintUMI, uintUMI> dummyCorr;
            #pragma omp for schedule(dynamic, 1)
            for (int t = 0; t < M; ++t) {
                vector<uint32> out;
                for (uint64 icb = chunks[t].c0; icb < chunks[t].c1; ++icb) {
                    uint32 cb = (uint32)icb;
                    uint32 rN = nReadPerCB[cb];
                    nGenePerCB[cb] = 0;
                    nUMIperCB[cb] = 0;
                    if (rN == 0) continue;
                    uint32 *rGU = rCBp[cb];
                    qsort(rGU, rN, rguStride * sizeof(uint32), funCompareNumbers<uint32>);
                    uint32 nRecTotal = rN * rguStride;
                    uint32 iR = 0;
                    while (iR < nRecTotal) {
                        uint32 gid = rGU[iR + rguG];
                        uint32 eR = iR + rguStride;
                        while (eR < nRecTotal && rGU[eR + rguG] == gid) eR += rguStride;
                        uint32 nR0 = (eR - iR) / rguStride;
                        qsort(rGU + iR, nR0, rguStride * sizeof(uint32), funCompareTypeShift<uint32, rguU>);
                        uint32 iSlot = (uint32)-umiArrayStride;
                        uint32 uPrev = (uint32)-1;
                        for (uint32 rr = 0; rr < nR0; ++rr) {
                            uint32 u = rGU[iR + rr * rguStride + rguU];
                            if (u != uPrev) {
                                iSlot += umiArrayStride;
                                uPrev = u;
                                umiArr[iSlot] = u;
                                umiArr[iSlot + 1] = 0;
                            };
                            umiArr[iSlot + 1]++;
                        };
                        uint32 nU0 = (iSlot + umiArrayStride) / umiArrayStride;
                        uint32 cnt = 0;
                        if (nU0 > 0)
                            cnt = umiArrayCorrect_Graph(nU0, umiArr.data(), false, true, dummyCorr);
                        if (cnt > 0) {
                            out.push_back(gid);
                            out.push_back(cnt);
                            nGenePerCB[cb]++;
                            nUMIperCB[cb] += cnt;
                        };
                        iR = eR;
                    };
                };
                chunks[t].data.swap(out);
            };
        };
        size_t totalEntries = 0;
        for (auto &ch : chunks) totalEntries += ch.data.size();
        countCellGeneUMI.clear();
        countCellGeneUMI.resize(totalEntries);
        size_t pos = 0;
        uint64 idx = 0;
        for (uint32 cb = 0; cb < nCB; ++cb) {
            countCellGeneUMIindex[cb] = (uint32)idx;
            idx += (uint64)nGenePerCB[cb] * countMatStride;
        };
        countCellGeneUMIindex[nCB] = (uint32)idx;
        for (int t = 0; t < M; ++t) {
            std::copy(chunks[t].data.begin(), chunks[t].data.end(), countCellGeneUMI.begin() + pos);
            pos += chunks[t].data.size();
        };
        for (uint32 cb = 0; cb < nCB; ++cb) {
            readFeatSum->stats.V[readFeatSum->stats.yesUMIs] += nUMIperCB[cb];
            if (nGenePerCB[cb] > 0)
                ++readFeatSum->stats.V[readFeatSum->stats.yesCellBarcodes];
            readFeatSum->stats.V[readFeatSum->stats.yesWLmatch] += nReadPerCBtotal[cb];
            readFeatSum->stats.V[readFeatSum->stats.yessubWLmatch_UniqueFeature] += nReadPerCBunique[cb];
        };
        return;
    };
    vector<uint32> umiArray(nReadPerCBmax*umiArrayStride);//temp array for collapsing UMI
"""


def patch_collapse(src: str) -> str:
    if "GPUBIO_SOLO_COLLAPSE_SERIAL" in src:
        return src
    if "#include <cstdlib>" not in src:
        src = src.replace('#include "SoloCommon.h"\n', '#include "SoloCommon.h"\n#include <cstdlib>\n#include <algorithm>\n', 1)
    assert COLLAPSE_ANCHOR in src, "collapseUMIall anchor not found"
    src = src.replace(COLLAPSE_ANCHOR, COLLAPSE_BRANCH, 1)
    return src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source_dir", nargs="?", default="star_gpu/source")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = Path(args.source_dir)
    if not root.is_dir():
        raise SystemExit(f"source dir not found: {root}")

    targets = {
        "SoloReadFeature.h": patch_header,
        "SoloReadFeature_inputRecords.cpp": patch_input,
        "SoloFeature_countCBgeneUMI.cpp": patch_count,
        "SoloFeature_collapseUMIall.cpp": patch_collapse,
    }
    for name, fn in targets.items():
        p = root / name
        if not p.exists():
            raise SystemExit(f"missing {p}")
        src = fn(load_snapshot(p))
        if not args.dry_run:
            p.write_text(src, encoding="utf-8")
        print(f"[solo_perf] patched {p} ({len(src)} bytes)")


if __name__ == "__main__":
    main()
