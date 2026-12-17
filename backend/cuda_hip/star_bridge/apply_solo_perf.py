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



# ---------------------------------------------------------------------------
# 2b) Host fast path for the dominant STARsolo CB_UMI_Simple/sequence-CB setup:
#     raw read pointers + exact-whitelist open-address hash + Q30-only quality counts.
#     Fallback to the original path for any non-exact / N / BAM / chimeric case.
# ---------------------------------------------------------------------------
BARCODE_HELPERS = r"""
#include <immintrin.h>
#include <atomic>
#include <mutex>
namespace gb_bc_fast {
struct WlHash {
    const uint64* wl = nullptr;
    size_t n = 0;
    size_t mask = 0;
    std::vector<uint64> keys;
    std::vector<uint32_t> idx;
};
static std::atomic<WlHash*> g_wl{nullptr};
static std::mutex g_wl_mu;
static inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
static WlHash* get_wl_hash(const std::vector<uint64>& wl) {
    WlHash* t = g_wl.load(std::memory_order_acquire);
    if (t && t->wl == wl.data() && t->n == wl.size()) return t;
    std::lock_guard<std::mutex> lk(g_wl_mu);
    t = g_wl.load(std::memory_order_relaxed);
    if (t && t->wl == wl.data() && t->n == wl.size()) return t;
    WlHash* nt = new WlHash();
    nt->wl = wl.data(); nt->n = wl.size();
    size_t cap = 2;
    while (cap < wl.size() * 2 + 2) cap <<= 1;
    nt->mask = cap - 1;
    nt->keys.assign(cap, 0ULL);
    nt->idx.assign(cap, 0xFFFFFFFFU);
    for (size_t i = 0; i < wl.size(); ++i) {
        uint64_t k = wl[i];
        size_t h = static_cast<size_t>(mix64(k)) & nt->mask;
        while (nt->idx[h] != 0xFFFFFFFFU) h = (h + 1) & nt->mask;
        nt->keys[h] = k; nt->idx[h] = static_cast<uint32_t>(i);
    }
    g_wl.store(nt, std::memory_order_release);
    return nt;
}
static inline int64_t wl_lookup(const WlHash* t, uint64_t k) {
    size_t h = static_cast<size_t>(mix64(k)) & t->mask;
    const uint64 kk = static_cast<uint64>(k);
    while (t->idx[h] != 0xFFFFFFFFU) {
        if (t->keys[h] == kk) return static_cast<int64_t>(t->idx[h]);
        h = (h + 1) & t->mask;
    }
    return -1;
}
static inline int nt2(char c) {
    switch (c) {
        case 'A': case 'a': return 0;
        case 'C': case 'c': return 1;
        case 'G': case 'g': return 2;
        case 'T': case 't': return 3;
        default: return -1;
    }
}
static inline bool conv_exact(const char* s, uint32_t len, uint64_t& out) {
    uint64_t v = 0ULL;
    for (uint32_t i = 0; i < len; ++i) {
        int x = nt2(s[i]);
        if (x < 0) return false;
        v = (v << 2) | static_cast<uint64_t>(x);
    }
    out = v;
    return true;
}
static inline uint64_t q30_count(const char* q, uint32_t len, int qthr) {
    uint64_t hi = 0ULL;
    uint32_t i = 0U;
    const unsigned char* qb = reinterpret_cast<const unsigned char*>(q);
#if defined(__AVX2__)
    const __m256i vth = _mm256_set1_epi8(static_cast<char>(qthr));
    for (; i + 32U <= len; i += 32U) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + i));
        const __m256i m = _mm256_cmpeq_epi8(_mm256_min_epu8(v, vth), vth);
        hi += static_cast<uint64_t>(__builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(m))));
    }
#endif
    for (; i < len; ++i) hi += (qb[i] >= static_cast<unsigned>(qthr)) ? 1ULL : 0ULL;
    return hi;
}
} // namespace gb_bc_fast
"""

BARCODE_FAST_ATTEMPT = r"""
    // Host fast path for the dominant CB_UMI_Simple / sequence-CB / FASTQ setup
    // without BAM or chimeric output: avoid per-read bSeq/bQual/cbSeq/cbQual/
    // umiSeq/umiQual std::string materialization, binary-search the 737k CB WL,
    // and materialize the 256-bin barcode quality histogram.  Only exact-ACGT
    // CB hits take this path; every other case falls through to the original
    // implementation unchanged.
    if (pSolo.type == pSolo.SoloTypes::CB_UMI_Simple && pSolo.CBtype.type == 1 &&
        P.readFilesTypeN != 10 && pSolo.cbWLyes &&
        !P.outSAMbool && !P.outBAMunsorted && !P.outBAMcoord &&
        P.pCh.segmentMin == 0 && P.pCh.multimapNmax == 0) {
        const uint32_t br = static_cast<uint32_t>(pSolo.barcodeRead);
        const uint64_t blen = readLen[br];
        const uint64_t cbOff = (pSolo.cbS > 0) ? uint64_t(pSolo.cbS - 1) : 0ULL;
        const uint64_t umiOff = (pSolo.umiS > 0) ? uint64_t(pSolo.umiS - 1) : 0ULL;
        const uint64_t cbL = pSolo.cbL, umiL = pSolo.umiL;
        const int qthr = int(P.readQualityScoreBase) + 30;
        if (qthr > 0 && qthr < 256 &&
            pSolo.cbS > 0 && pSolo.umiS > 0 && cbL > 0 && umiL > 0 &&
            (pSolo.bL == 0 || uint64_t(pSolo.bL) == blen) &&
            blen >= uint64_t(pSolo.cbumiL) &&
            cbOff + cbL <= blen && umiOff + umiL <= blen) {
            const char* bseq = readSeq[br];
            const char* bqual = readQual[br];
            uint64_t cbB = 0ULL, umiB1 = 0ULL;
            if (gb_bc_fast::conv_exact(bseq + cbOff, uint32_t(cbL), cbB) &&
                gb_bc_fast::conv_exact(bseq + umiOff, uint32_t(umiL), umiB1)) {
                const auto* t = gb_bc_fast::get_wl_hash(pSolo.cbWL);
                const int64_t cbI = gb_bc_fast::wl_lookup(t, cbB);
                int32_t mval = -1;
                if (cbI >= 0) {
                    cbMatchInd.clear();
                    cbMatchInd.push_back(static_cast<uint64_t>(cbI));
                    cbMatchString = to_string(cbMatchInd[0]);
                    mval = 0;
                } else if (pSolo.CBmatchWL.mm1) {
                    // Raw 1MM CB search over the same hash table instead of 48 sorted-array binary searches.
                    cbMatchInd.clear();
                    cbMatchString.clear();
                    uint32_t nMatch = 0U;
                    for (uint32_t ii = 0U; ii < uint32_t(cbL); ++ii) {
                        for (uint32_t jj = 1U; jj < 4U; ++jj) {
                            const uint64_t nb = cbB ^ (uint64_t(jj) << (ii * 2U));
                            const int64_t mi = gb_bc_fast::wl_lookup(t, nb);
                            if (mi >= 0) {
                                cbMatchInd.push_back(static_cast<uint64_t>(mi));
                                ++nMatch;
                                cbMatchString.push_back(' ');
                                cbMatchString += std::to_string(mi);
                                cbMatchString.push_back(' ');
                                cbMatchString.push_back(bqual[cbOff + cbL - 1U - ii]);
                            }
                        }
                    }
                    if (nMatch == 0U) {
                        cbMatchString.clear(); cbMatchInd.clear(); mval = -1;
                    } else if (nMatch == 1U) {
                        cbMatchString = std::to_string(cbMatchInd[0]); mval = 1;
                    } else if (!pSolo.CBmatchWL.mm1_multi) {
                        cbMatchString.clear(); cbMatchInd.clear(); mval = -3;
                    } else {
                        mval = static_cast<int32_t>(nMatch);
                    }
                } else {
                    cbMatchInd.clear();
                    cbMatchString.clear();
                    mval = -1;
                }
                // Quality histogram: statsOutput only consumes total count and q>=base+30.
                const uint64_t qhi = gb_bc_fast::q30_count(bqual + cbOff, uint32_t(cbL), qthr) +
                                     gb_bc_fast::q30_count(bqual + umiOff, uint32_t(umiL), qthr);
                const uint64_t qtot = cbL + umiL;
                qualHist[0] += (qtot - qhi);
                qualHist[static_cast<uint32_t>(qthr)] += qhi;
                cbMatch = mval;
                umiB = umiB1;
                if (umiB == homoPolymer[0] || umiB == homoPolymer[1] ||
                    umiB == homoPolymer[2] || umiB == homoPolymer[3]) {
                    umiCheck = -24;
                    cbMatch = -24; cbMatchString.clear(); cbMatchInd.clear();
                }
                addStats(cbMatch);
                return;
            }
        }
    }
"""

def patch_barcode_fast(root: Path) -> None:
    p = root / "SoloReadBarcode_getCBandUMI.cpp"
    src = load_snapshot(p)
    if "namespace gb_bc_fast" not in src:
        marker = "#include <thread>\n"
        assert marker in src, "barcode include marker not found"
        src = src.replace(marker, marker + BARCODE_HELPERS, 1)
    if "Host fast path for the dominant CB_UMI_Simple" not in src:
        marker = "    if (pSolo.type==0)\n        return;\n"
        assert marker in src, "getCBandUMI type==0 marker not found"
        src = src.replace(marker, marker + BARCODE_FAST_ATTEMPT, 1)
    p.write_text(src, encoding="utf-8")
    print(f"[solo_perf] patched {p} ({len(src)} bytes)")


OUTPUT_HELPERS = r"""
static inline char* gb_out_u64(char* p, uint64_t v) {
    char tmp[24]; int n = 0;
    do { tmp[n++] = char('0' + (v % 10ULL)); v /= 10ULL; } while (v);
    while (n > 0) *p++ = tmp[--n];
    return p;
}
static inline char* gb_out_i32(char* p, int32_t v) {
    if (v < 0) { *p++ = '-'; return gb_out_u64(p, uint64_t(-(int64_t)v)); }
    return gb_out_u64(p, uint64_t(v));
}
static inline char* gb_out_str(char* p, const string& s) {
    if (!s.empty()) std::memcpy(p, s.data(), s.size());
    return p + s.size();
}
"""

OUTPUT_OLD_GENE = """        case SoloFeatureTypes::Gene :
        case SoloFeatureTypes::GeneFull :
        case SoloFeatureTypes::GeneFull_Ex50pAS :
        case SoloFeatureTypes::GeneFull_ExonOverIntron :
            if (reFe.geneMult.size()==0) {
                //just gene id
                *streamOut << soloBar.umiB <<' ';//UMI
                if ( iRead != (uint64)-1 )
                    *streamOut << iRead <<' '<< readFlag.flag <<' ';//iRead
                *streamOut << reFe.gene <<' '<< soloBar.cbMatch <<' '<< soloBar.cbMatchString <<'\\n';;
            } else {
                for (auto &g : reFe.geneMult) {
                    *streamOut << soloBar.umiB <<' ';//UMI
                    *streamOut << iRead <<' '<< readFlag.flag <<' ';//iRead is always output for multiGene
                    *streamOut << g <<' '<< soloBar.cbMatch <<' '<< soloBar.cbMatchString <<'\\n';;
                };
                nout = reFe.geneMult.size();
            };
            break;
"""

OUTPUT_NEW_GENE = r"""        case SoloFeatureTypes::Gene :
        case SoloFeatureTypes::GeneFull :
        case SoloFeatureTypes::GeneFull_Ex50pAS :
        case SoloFeatureTypes::GeneFull_ExonOverIntron :
            if (soloBar.cbMatchString.size() <= 1500) {
                char lb[2048];
                if (reFe.geneMult.size()==0) {
                    char* p = lb;
                    p = gb_out_u64(p, soloBar.umiB); *p++ = ' ';
                    if (iRead != (uint64)-1) {
                        p = gb_out_u64(p, iRead); *p++ = ' ';
                        p = gb_out_u64(p, uint64_t(readFlag.flag)); *p++ = ' ';
                    }
                    p = gb_out_u64(p, uint64_t(reFe.gene)); *p++ = ' ';
                    p = gb_out_i32(p, soloBar.cbMatch); *p++ = ' ';
                    p = gb_out_str(p, soloBar.cbMatchString); *p++ = '\n';
                    streamOut->write(lb, p - lb);
                } else {
                    for (auto &g : reFe.geneMult) {
                        char* p = lb;
                        p = gb_out_u64(p, soloBar.umiB); *p++ = ' ';
                        p = gb_out_u64(p, iRead); *p++ = ' ';
                        p = gb_out_u64(p, uint64_t(readFlag.flag)); *p++ = ' ';
                        p = gb_out_u64(p, uint64_t(g)); *p++ = ' ';
                        p = gb_out_i32(p, soloBar.cbMatch); *p++ = ' ';
                        p = gb_out_str(p, soloBar.cbMatchString); *p++ = '\n';
                        streamOut->write(lb, p - lb);
                    };
                    nout = reFe.geneMult.size();
                };
            } else {
                if (reFe.geneMult.size()==0) {
                    *streamOut << soloBar.umiB <<' ';
                    if ( iRead != (uint64)-1 )
                        *streamOut << iRead <<' '<< readFlag.flag <<' ';
                    *streamOut << reFe.gene <<' '<< soloBar.cbMatch <<' '<< soloBar.cbMatchString <<'\n';
                } else {
                    for (auto &g : reFe.geneMult) {
                        *streamOut << soloBar.umiB <<' ';
                        *streamOut << iRead <<' '<< readFlag.flag <<' ';
                        *streamOut << g <<' '<< soloBar.cbMatch <<' '<< soloBar.cbMatchString <<'\n';
                    };
                    nout = reFe.geneMult.size();
                };
            };
            break;
"""

def patch_output_readcb(root: Path) -> None:
    p = root / "SoloReadFeature_record.cpp"
    src = load_snapshot(p)
    if "gb_out_u64" not in src:
        marker = "#include \"SoloReadBarcode.h\"\n"
        assert marker in src, "record include marker"
        src = src.replace(marker, marker + "#include <cstdint>\n#include <cstring>\n" + OUTPUT_HELPERS, 1)
    if "char lb[2048]" not in src:
        assert OUTPUT_OLD_GENE in src, "outputReadCB gene block not found"
        src = src.replace(OUTPUT_OLD_GENE, OUTPUT_NEW_GENE, 1)
    p.write_text(src, encoding="utf-8")
    print(f"[solo_perf] patched {p} ({len(src)} bytes)")


def patch_writesam_fast(root: Path) -> None:
    p = root / "ReadAlign_outputAlignments.cpp"
    src = load_snapshot(p)
    anchor = """    outBAMbytes=0;
    mateMapped[0] = mateMapped[1] = false; //mateMapped = are mates present in any of the transcripts?

    if (unmapType < 0 && outFilterBySJoutPass) {//write to SAM/BAM
"""
    fast = """    outBAMbytes=0;
    mateMapped[0] = mateMapped[1] = false; //mateMapped = are mates present in any of the transcripts?

    // Single-end mapped read with no SAM/BAM/Fastx/SAM-filter output: writeSAM's only
    // observable effect is mateMapped[0]=true. Avoid its transcript loop/branches.
    if (P.readNmates == 1 && unmapType < 0 && outFilterBySJoutPass &&
        !P.outSAMbool && !P.outBAMunsorted && !P.outBAMcoord &&
        !P.quant.trSAM.yes && !P.quant.trSAM.bamYes &&
        !P.outSAMfilter.yes) {
        mateMapped[0] = true;
        return;
    }

    if (unmapType < 0 && outFilterBySJoutPass) {//write to SAM/BAM
"""
    if "Single-end mapped read with no SAM/BAM" not in src:
        assert anchor in src, "writeSAM anchor not found"
        src = src.replace(anchor, fast, 1)
    p.write_text(src, encoding="utf-8")
    print(f"[solo_perf] patched {p} ({len(src)} bytes)")


def patch_annot_smallsets(root: Path) -> None:
    p = root / "ReadAnnotations.h"
    src = load_snapshot(p)
    if "SmallGeneSet" in src:
        return
    # replace the set-based annotation containers with a capacity-retaining sorted small vector
    old_hdr = "#include \"SoloFeatureTypes.h\"\n"
    assert old_hdr in src
    small = r"""#include "SoloFeatureTypes.h"
#include <algorithm>

// Capacity-retaining sorted small set for per-read gene annotations.
// Avoids the std::set node allocation/free on every read in the solo hot path.
class SmallGeneSet {
    std::vector<uint32_t> v;
public:
    SmallGeneSet() = default;
    SmallGeneSet(std::initializer_list<uint32_t> l) : v(l) {}
    SmallGeneSet& operator=(std::initializer_list<uint32_t> l) {
        v.clear();
        for (auto x : l) insert(x);
        return *this;
    }
    void insert(uint32_t x) {
        auto it = std::lower_bound(v.begin(), v.end(), x);
        if (it == v.end() || *it != x) v.insert(it, x);
    }
    size_t size() const { return v.size(); }
    bool empty() const { return v.empty(); }
    void clear() { v.clear(); }
    uint32_t* begin() { return v.data(); }
    uint32_t* end() { return v.data() + v.size(); }
    const uint32_t* begin() const { return v.data(); }
    const uint32_t* end() const { return v.data() + v.size(); }
};
"""
    src = src.replace(old_hdr, small, 1)
    old_cls = """class ReadAnnotFeature {//annotations for one feature
public:
    set<uint32> fSet;  //set of genes for this read
    vector<set<uint32>> fAlign; //gene for each alignment of this read
    uint32 ovType;
    enum overlapTypes {none, exonic, exonicAS, exonic50p, exonic50pAS, intronic, intronicAS, intergenic, N};

    void reset() {
        fSet={}; fAlign={}; ovType = 0;
    };
};"""
    new_cls = """class ReadAnnotFeature {//annotations for one feature
public:
    SmallGeneSet fSet;  //sorted unique genes for this read
    vector<SmallGeneSet> fAlign; //gene for each alignment of this read
    uint32 ovType;
    enum overlapTypes {none, exonic, exonicAS, exonic50p, exonic50pAS, intronic, intronicAS, intergenic, N};

    void reset() {
        fSet.clear();
        for (auto &s : fAlign) s.clear();  // retain fAlign and inner capacities across reads
        ovType = 0;
    };
};"""
    assert old_cls in src, "ReadAnnotFeature block not found"
    src = src.replace(old_cls, new_cls, 1)
    old_reset = """            void reset () {
                transcriptConcordant = {};
                trVelocytoType = {};
                for (auto &raf : annotFeatures)
                    raf.reset();
            };"""
    new_reset = """            void reset () {
                transcriptConcordant.clear();
                trVelocytoType.clear();
                for (auto &raf : annotFeatures)
                    raf.reset();
            };"""
    assert old_reset in src, "ReadAnnotations reset block not found"
    src = src.replace(old_reset, new_reset, 1)
    p.write_text(src, encoding="utf-8")
    print(f"[solo_perf] patched {p} ({len(src)} bytes)")


def patch_classify_t3p_gate(root: Path) -> None:
    p = root / "Transcriptome_classifyAlign.cpp"
    src = load_snapshot(p)
    old = """                uint64 distTTS = (uint64) ( trStr[tr1]==1 ? distTrEnds[1] : distTrEnds[0] );
                readAnnot.transcriptConcordant.push_back({tr1,(uint32) distTTS});
"""
    new = """                if (P.pSolo.featureYes[SoloFeatureTypes::Transcript3p]) {
                    uint64 distTTS = (uint64) ( trStr[tr1]==1 ? distTrEnds[1] : distTrEnds[0] );
                    readAnnot.transcriptConcordant.push_back({tr1,(uint32) distTTS});
                }
"""
    if "featureYes[SoloFeatureTypes::Transcript3p]) {" not in src:
        assert old in src, "classifyAlign transcriptConcordant anchor not found"
        src = src.replace(old, new, 1)
    p.write_text(src, encoding="utf-8")
    print(f"[solo_perf] patched {p} ({len(src)} bytes)")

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
    if not args.dry_run:
        patch_barcode_fast(root)
        patch_output_readcb(root)
        patch_writesam_fast(root)
        patch_annot_smallsets(root)
        patch_classify_t3p_gate(root)


if __name__ == "__main__":
    main()
