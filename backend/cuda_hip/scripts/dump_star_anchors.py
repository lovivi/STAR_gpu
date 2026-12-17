"""Instrument a fresh vanilla STAR source copy for anchor replay (diagnostics only)."""
from pathlib import Path
import shutil
import sys

src, dst = map(Path, sys.argv[1:])
shutil.copytree(src, dst)
f = dst / 'ReadAlign_stitchPieces.cpp'
s = f.read_text()
start = s.index('    nW=0; //number of windows')
end = s.index('    for (uint iWin=0;iWin<nW;iWin++) {//extend windows with flanks', start)
s = s[:start] + r'''    std::ostringstream replay;
    replay << "A " << P.winAnchorDistNbins << ' ' << P.alignWindowsPerReadNmax;
    auto recordAnchor = [&](uint g, uint strand) {
        uint b=g>>P.winBinNbits;
        replay << ' ' << b << ' ' << strand << ' ' << mapGen.chrBin[b>>P.winBinChrNbits];
        return createExtendWindowsWithAlign(g,strand);
    };
''' + s[start:end].replace('createExtendWindowsWithAlign(', 'recordAnchor(') + r'''    replay << " W";
    for(uint j=0;j<nW;++j) replay << ' ' << WC[j][WC_gStart] << ' ' << WC[j][WC_gEnd] << ' ' << WC[j][WC_Str] << ' ' << WC[j][WC_Chr];
    static std::mutex dumpLock;
    static FILE* dump = fopen((P.outFileNamePrefix+"anchors.txt").c_str(),"wx");
    {
        std::lock_guard<std::mutex> lock(dumpLock);
        if (!dump || fprintf(dump,"%s\n",replay.str().c_str())<0) std::abort();
    }
''' + s[end:]
assert s.count('recordAnchor(')==3
f.write_text('#include <mutex>\n#include <sstream>\n'+s)
