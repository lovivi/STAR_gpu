"""Create an isolated vanilla STAR copy with ordered window insertion traces."""
from pathlib import Path
import shutil
import sys

src, dst = map(Path, sys.argv[1:])
shutil.copytree(src, dst)
f = dst / 'ReadAlign_stitchPieces.cpp'
s = f.read_text()
start = s.index('    nWall=nW;')
end = s.index('    //TODO remove windows that have too many alignments', start)
body = s[start:end]
assert body.count('assignAlignToWindow(') == 3
s = s[:start] + r'''    using Entry = std::array<uint64_t,7>;
    std::vector<std::vector<Entry>> events(nW);
    std::vector<unsigned char> reset(nW,0);
    auto traceInsert = [&](uint g,uint len,uint st,uint rep,uint frag,uint r,bool anchor,uint sj){
        uint w=winBin[st][g>>P.winBinNbits];
        if(w!=uintWinBinMax) events.at(w).push_back({r,len,g,rep,anchor,frag,sj});
        insertReset=false;
        assignAlignToWindow(g,len,st,rep,frag,r,anchor,sj);
        if(insertReset) reset.at(w)=1;
    };
''' + body.replace('assignAlignToWindow(', 'traceInsert(') + r'''    static FILE* fp=fopen((P.outFileNamePrefix+"insert.bin").c_str(),"wbx");
    static std::mutex lock;
    {
        std::lock_guard<std::mutex> guard(lock);
        if(!fp) { perror("insert.bin"); std::abort(); }
        static FILE* reads=fopen((P.outFileNamePrefix+"reads.bin").c_str(),"wbx");
        const uint64_t bounds[]={events.size(),nW};
        if(!reads || fwrite(bounds,sizeof(bounds),1,reads)!=1) std::abort();
        if(nW!=events.size()) {
            fprintf(stderr,"WINDOW_RESET read=%llu before=%zu after=%llu marker=%d\n",(unsigned long long)iRead,events.size(),(unsigned long long)nW,(int)mapMarker);
            if(nW!=0 || mapMarker!=MARKER_TOO_MANY_ANCHORS_PER_WINDOW) std::abort();
        }
        for(uint w=0;w<events.size();++w){
            uint64_t header[]={events[w].size(),P.seedPerWindowNmax,Lread,nWA[w],WALrec[w],WlastAnchor[w]};
            if(fwrite(header,sizeof(header),1,fp)!=1) std::abort();
            for(auto &e:events[w]) if(fwrite(e.data(),8,7,fp)!=7) std::abort();
            for(uint k=0;k<nWA[w];++k){
                auto &x=WA[w][k];
                Entry e={x[WA_rStart],x[WA_Length],x[WA_gStart],x[WA_Nrep],x[WA_Anchor],x[WA_iFrag],x[WA_sjA]};
                if(fwrite(e.data(),8,7,fp)!=7) std::abort();
            }
        }
    }
''' + s[end:]
f.write_text('#include <array>\n#include <mutex>\n#include <cstdint>\n#include <vector>\nextern thread_local bool insertReset;\n'+s.replace('WALrec[w],WlastAnchor[w]};','WALrec[w],WlastAnchor[w],reset[w]};'))
g = dst / 'ReadAlign_assignAlignToWindow.cpp'
t = g.read_text()
marker = 'mapMarker=MARKER_TOO_MANY_ANCHORS_PER_WINDOW;'
assert t.count(marker)==1
g.write_text('thread_local bool insertReset=false;\n'+t.replace(marker,'insertReset=true; '+marker))
