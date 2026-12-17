"""Instrument a fresh vanilla STAR copy to dump single-candidate non-SJ window scores."""
from pathlib import Path
import shutil
import sys

src, dst = map(Path, sys.argv[1:])
shutil.copytree(src, dst)
f = dst / 'ReadAlign_stitchPieces.cpp'
s = f.read_text()
call = '        stitchWindowAligns(0, nWA[iW], 0, WAincl, 0, 0, trA, Lread, WA[iW], R[trA.roStr==0 ? 0:2], mapGen, P, trAll[iW1], nWinTr+iW1, this);'
assert s.count(call) == 1
dump = r'''        if (nWinTr[iW1] > 0 && nWA[iW] == 1 && WA[iW][0][WA_sjA] == (uint)-1 &&
            readLength[0] >= 150U && !(P.readNmates == 2 && readNmates == 1) &&
            !P.var.yes && P.outFilterBySJoutStage != 2) {
            static std::mutex dumpLock;
            static FILE* dumpFp = fopen((P.outFileNamePrefix + "single_scores.bin").c_str(), "wbx");
            static FILE* nameFp = fopen((P.outFileNamePrefix + "single_names.bin").c_str(), "wbx");
            uint64_t rec[26] = {
                (uint64_t)iRead, (uint64_t)iW,
                WA[iW][0][WA_rStart], WA[iW][0][WA_Length], WA[iW][0][WA_gStart],
                WA[iW][0][WA_Nrep], WA[iW][0][WA_Anchor], WA[iW][0][WA_iFrag], WA[iW][0][WA_sjA],
                (uint64_t)(long long)trAll[iW1][0]->maxScore,
                trAll[iW1][0]->rStart, trAll[iW1][0]->gStart,
                trAll[iW1][0]->rLength, trAll[iW1][0]->gLength,
                trAll[iW1][0]->nMatch, trAll[iW1][0]->nMM, trAll[iW1][0]->nExons,
                trAll[iW1][0]->roStr, trAll[iW1][0]->roStart,
                (uint64_t)trAll[iW1][0]->iFrag, trAll[iW1][0]->Str,
                trAll[iW1][0]->extendL, (uint64_t)nWinTr[iW1], (uint64_t)trAll[iW1][0]->nUnique, (uint64_t)WC[iW][WC_Str], (uint64_t)readLength[0]
            };
            std::lock_guard<std::mutex> guard(dumpLock);
            if (!dumpFp || !nameFp || fwrite(rec, sizeof(rec), 1, dumpFp) != 1) std::abort();
            uint64_t nlen = std::strlen(readName);
            if (fwrite(&nlen, sizeof(nlen), 1, nameFp) != 1 || fwrite(readName, 1, nlen, nameFp) != nlen) std::abort();
        }
'''
s = s.replace(call, call + '\n' + dump, 1)
s = '#include <cstdio>\n#include <cstring>\n#include <cstdint>\n#include <mutex>\n' + s
f.write_text(s)
