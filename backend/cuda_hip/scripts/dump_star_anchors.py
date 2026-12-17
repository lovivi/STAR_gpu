"""Instrument a fresh vanilla STAR source copy for anchor replay (diagnostics only)."""
from pathlib import Path
import shutil
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('src', type=Path)
parser.add_argument('dst', type=Path)
parser.add_argument('--flanks', action='store_true', help='compare post-flank window endpoints')
parser.add_argument('--owners', action='store_true', help='also record non-anchor lookups (implies --flanks)')
args = parser.parse_args()
args.flanks |= args.owners
src, dst = args.src, args.dst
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
if args.flanks:
    first = s.index('    replay << " W";')
    last = s.index('    for (uint iWin=0;iWin<nW;iWin++) {//extend windows with flanks', first)
    after = s.index('    nWall=nW;', last)
    dump = s[first:last].replace('        if (!dump || fprintf', r'''        static bool header = false;
        if (!header) {
            if (!dump) std::abort();
            std::ostringstream bins;
            bins << "F " << P.winFlankNbins << ' ' << P.winBinN;
            for(uint b=0;b<P.winBinN;++b) bins << ' ' << mapGen.chrBin[b>>P.winBinChrNbits];
            if (fprintf(dump,"%s\n",bins.str().c_str())<0) std::abort();
            header=true;
        }
        if (!dump || fprintf''')
    s = s[:first] + s[last:after] + dump + s[after:]
if args.owners:
    first = s.index('    static std::mutex dumpLock;')
    last = s.index('    nWall=nW;', first)
    after = s.index('    //TODO remove windows that have too many alignments', last)
    section = s[last:after]
    for kind, coord in enumerate(('a1', 'a1D', 'a1A')):
        marker = 'assignAlignToWindow(' + coord + ','
        assert section.count(marker) == 1
        section = section.replace(marker, f'if (!aAnchor) recordLookup({coord}, aStr, {kind});\n                    ' + marker)
    dump = s[first:last].replace('        static bool header', r'''        static FILE* owners = fopen((P.outFileNamePrefix+"owners.bin").c_str(),"wbx");
        lookups[0]=(lookups.size()-1)/2;
        if (!owners || fwrite(lookups.data(),sizeof(uint32_t),lookups.size(),owners)!=lookups.size()) std::abort();
        static bool header''')
    s = s[:first] + r'''    std::vector<uint32_t> lookups(1);
    auto recordLookup = [&](uint g,uint strand,uint kind){
        uint b=g>>P.winBinNbits;
        if (b>=P.winBinN || b>0x1fffffff || strand>1) std::abort();
        lookups.push_back((kind<<30)|(strand<<29)|b);
        lookups.push_back(winBin[strand][b]);
    };
''' + section + dump + s[after:]
f.write_text('#include <mutex>\n#include <sstream>\n#include <vector>\n#include <cstdint>\n'+s)
