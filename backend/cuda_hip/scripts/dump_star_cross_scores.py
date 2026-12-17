"""Instrument a fresh vanilla STAR copy to dump cross-diagonal multi-candidate window scores."""
from pathlib import Path
import shutil
import sys

src, dst = map(Path, sys.argv[1:])
shutil.copytree(src, dst)
f = dst / 'ReadAlign_stitchPieces.cpp'
s = f.read_text()
call = '        stitchWindowAligns(0, nWA[iW], 0, WAincl, 0, 0, trA, Lread, WA[iW], R[trA.roStr==0 ? 0:2], mapGen, P, trAll[iW1], nWinTr+iW1, this);'
assert s.count(call) == 1
dump = r'''        if (nWinTr[iW1] > 0 && nWA[iW] >= 2 && readLength[0] >= 150U &&
            !(P.readNmates == 2 && readNmates == 1) && !P.var.yes && P.outFilterBySJoutStage != 2) {
            uint nwa = nWA[iW];
            bool sameFrag = true, nonSj = true, sameDiag = true;
            uint frag0 = WA[iW][0][WA_iFrag];
            if (WA[iW][0][WA_sjA] != (uint)-1) nonSj = false;
            uint d0 = (WA[iW][0][WA_gStart] >= WA[iW][0][WA_rStart]) ? (uint)(WA[iW][0][WA_gStart] - WA[iW][0][WA_rStart]) : 0U;
            for (uint ia = 1; ia < nwa; ++ia) {
                if (WA[iW][ia][WA_sjA] != (uint)-1) nonSj = false;
                if (WA[iW][ia][WA_iFrag] != frag0) sameFrag = false;
                if (WA[iW][ia][WA_gStart] < WA[iW][ia][WA_rStart] ||
                    (uint)(WA[iW][ia][WA_gStart] - WA[iW][ia][WA_rStart]) != d0) sameDiag = false;
            }
            if (sameFrag && nonSj && !sameDiag) {
                static std::mutex dumpLock;
                static FILE* dumpFp = fopen((P.outFileNamePrefix + "cross_scores.bin").c_str(), "wbx");
                static FILE* nameFp = fopen((P.outFileNamePrefix + "cross_names.bin").c_str(), "wbx");
                uint64_t h[19] = {
                    (uint64_t)iRead, (uint64_t)iW, (uint64_t)nwa,
                    (uint64_t)WC[iW][WC_Str], (uint64_t)readLength[0],
                    (uint64_t)(long long)trAll[iW1][0]->maxScore,
                    trAll[iW1][0]->rStart, trAll[iW1][0]->gStart,
                    trAll[iW1][0]->rLength, trAll[iW1][0]->gLength,
                    trAll[iW1][0]->nMatch, trAll[iW1][0]->nMM, trAll[iW1][0]->nExons,
                    trAll[iW1][0]->roStr, trAll[iW1][0]->roStart,
                    (uint64_t)trAll[iW1][0]->iFrag, trAll[iW1][0]->Str,
                    (uint64_t)trAll[iW1][0]->nUnique, (uint64_t)nWinTr[iW1]
                };
                std::lock_guard<std::mutex> guard(dumpLock);
                if (!dumpFp || !nameFp || fwrite(h, sizeof(h), 1, dumpFp) != 1) std::abort();
                uint64_t nlen = std::strlen(readName);
                if (fwrite(&nlen, sizeof(nlen), 1, nameFp) != 1 || fwrite(readName, 1, nlen, nameFp) != nlen) std::abort();
                for (uint ia = 0; ia < nwa; ++ia) {
                    uint64_t e[7] = {WA[iW][ia][WA_rStart], WA[iW][ia][WA_Length], WA[iW][ia][WA_gStart],
                                     WA[iW][ia][WA_Nrep], WA[iW][ia][WA_Anchor], WA[iW][ia][WA_iFrag], WA[iW][ia][WA_sjA]};
                    if (fwrite(e, sizeof(e), 1, dumpFp) != 1) std::abort();
                }
            }
        }
'''
s = s.replace(call, call + '\n' + dump, 1)
s = '#include <cstdio>\n#include <cstring>\n#include <cstdint>\n#include <mutex>\n' + s
f.write_text(s)
