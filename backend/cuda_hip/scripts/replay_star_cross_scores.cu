// Offline GPU check: can cross-diagonal window first transcripts be explained by a single candidate?
#include "star_window_score_common.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
struct MCand { U r,len,g,rep,anchor,frag,sj; };
struct MRec { U read,nwa,candStart,winStr,readLen; };
GPUBIO_GLOBAL void score_cross(const MRec* recs, U n, const MCand* cands,
    const uint8_t* readFwd, const uint8_t* readRev, const uint8_t* genome,
    long long nGenome, const int* penTable, int penMax, Res* outCand)
{
    U id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n) return;
    MRec rec=recs[id];
    const MCand* c=cands+rec.candStart;
    const uint8_t* R=(rec.winStr ? readRev : readFwd)+(size_t)rec.read*kStride;
    for(U k=0;k<rec.nwa;++k){
        Cand s{rec.read,c[k].r,c[k].len,c[k].g,c[k].rep,c[k].frag,rec.winStr,rec.readLen};
        outCand[rec.candStart+k]=score_candidate(s,R,genome,nGenome,penTable,penMax,(int)c[k].len,0,(c[k].rep==1)?1:0);
    }
}
#define CHECK(x) do{if((x)!=0) throw std::runtime_error(#x);}while(0)
template<class T> T* alloc(size_t n){T* p=nullptr;CHECK(gpuMalloc(&p,(n+1)*sizeof(T)));return p;}
static uint32_t parseReadNumber(const std::string& name){
    size_t pos=name.find_last_of('.');
    if(pos==std::string::npos) return 0;
    uint32_t v=0; bool any=false;
    for(size_t i=pos+1;i<name.size() && name[i]>='0' && name[i]<='9';++i){v=v*10+(name[i]-'0'); any=true;}
    return any?v:0;
}
static uint8_t encBase(char c){
    switch(c){case 'A':case 'a':return 0;case 'C':case 'c':return 1;case 'G':case 'g':return 2;case 'T':case 't':return 3;default:return 4;}
}
static uint8_t compBase(uint8_t b){return b<4?uint8_t(3-b):4;}
int main(int argc,char** argv){
    if(argc<4 || argc>5) return 2;
    const char* scoresPath=argv[1]; const char* namesPath=argv[2]; const char* fqPath=argv[3];
    U batchSize = argc>4 ? std::stoull(argv[4]) : 50000;
    if(!batchSize || batchSize>500000) return 2;
    std::ifstream gf("grch38/idx/Genome",std::ios::binary|std::ios::ate);
    if(!gf) return 2;
    long long nGenome=(long long)gf.tellg();
    if(nGenome<=0) return 2;
    gf.seekg(0,std::ios::beg);
    std::vector<uint8_t> genome((size_t)nGenome);
    if(!gf.read(reinterpret_cast<char*>(genome.data()),nGenome)) return 2;
    std::ifstream fq(fqPath);
    if(!fq) return 2;
    std::vector<std::pair<uint32_t,std::string>> reads;
    std::string line,name,seq,plus,qual;
    while(std::getline(fq,line)){
        if(line.empty() || line[0]!='@') return 2;
        name=line; if(!std::getline(fq,seq) || !std::getline(fq,plus) || !std::getline(fq,qual)) return 2;
        size_t sp=name.find_first_of(" \t");
        std::string tok=name.substr(1,sp==std::string::npos?std::string::npos:sp-1);
        uint32_t idx=parseReadNumber(tok);
        if(!idx) return 2;
        reads.emplace_back(idx,seq);
    }
    if(fq.bad() || reads.empty()) return 2;
    uint32_t maxIdx=0;
    for(auto& r:reads) maxIdx=std::max(maxIdx,r.first);
    size_t nReads=(size_t)maxIdx+1;
    std::vector<uint8_t> fwd(nReads*kStride,4),rev(nReads*kStride,4);
    std::vector<uint32_t> readLen(nReads,0);
    for(auto& r:reads){
        size_t idx=r.first-1;
        if(idx>=nReads || readLen[idx]!=0 || r.second.size()>kStride) return 2;
        readLen[idx]=(uint32_t)r.second.size();
        for(size_t p=0;p<r.second.size();++p){
            fwd[idx*kStride+p]=encBase(r.second[p]);
            rev[idx*kStride+(r.second.size()-1-p)]=compBase(fwd[idx*kStride+p]);
        }
    }
    auto dGenome=alloc<uint8_t>((size_t)nGenome);
    CHECK(gpuMemcpy(dGenome,genome.data(),(size_t)nGenome,gpuMemcpyHostToDevice));
    auto dFwd=alloc<uint8_t>(fwd.size()); auto dRev=alloc<uint8_t>(rev.size());
    CHECK(gpuMemcpy(dFwd,fwd.data(),fwd.size(),gpuMemcpyHostToDevice));
    CHECK(gpuMemcpy(dRev,rev.data(),rev.size(),gpuMemcpyHostToDevice));
    const int kPenMax=1024;
    std::vector<int> penTable(kPenMax);
    for(int g=1;g<kPenMax;++g) penTable[g]=(int)std::ceil(std::log2((double)g)*(-0.25)-0.5);
    auto dPen=alloc<int>(kPenMax);
    CHECK(gpuMemcpy(dPen,penTable.data(),kPenMax*sizeof(int),gpuMemcpyHostToDevice));
    std::ifstream sf(scoresPath,std::ios::binary), nf(namesPath,std::ios::binary);
    if(!sf || !nf) return 2;
    std::ofstream stats;
    if (const char* sp = std::getenv("CROSS_STATS")) {
        stats.open(sp);
        stats << "read\tnwa\texpScore\tbestSingle\tsecondSingle\tnAbove\tanyMatch\tbestMatch\tnWinTr\tnUnique\n";
    }
    std::vector<MRec> recs; std::vector<MCand> cands; std::vector<Res> expected;
    U total=0, singleMatch=0, needsMulti=0, bestMatch=0, bestMismatch=0, roMismatch=0, lenMismatch=0;
    auto compareBatch=[&](){
        if(recs.empty()) return;
        U n=(U)recs.size();
        auto dRec=alloc<MRec>(n); auto dCand=alloc<MCand>(cands.size()); auto dOut=alloc<Res>(cands.size());
        CHECK(gpuMemcpy(dRec,recs.data(),n*sizeof(MRec),gpuMemcpyHostToDevice));
        if(!cands.empty()) CHECK(gpuMemcpy(dCand,cands.data(),cands.size()*sizeof(MCand),gpuMemcpyHostToDevice));
        score_cross<<<(n+127)/128,128>>>(dRec,n,dCand,dFwd,dRev,dGenome,nGenome,dPen,kPenMax,dOut);
        CHECK(gpuGetLastError());
        std::vector<Res> got(cands.size());
        if(!got.empty()) CHECK(gpuMemcpy(got.data(),dOut,got.size()*sizeof(Res),gpuMemcpyDeviceToHost));
        CHECK(gpuFree(dRec)); CHECK(gpuFree(dCand)); CHECK(gpuFree(dOut));
        for(U i=0;i<n;++i){
            const Res& b=expected[i];
            bool any=false;
            long long bestScore=-9223372036854775807LL; Res best{};
            long long secondScore=-9223372036854775807LL;
            for(U k=0;k<recs[i].nwa;++k){
                const Res& a=got[recs[i].candStart+k];
                if(a.maxScore>bestScore || (a.maxScore==bestScore && a.gLength<best.gLength)){bestScore=a.maxScore; best=a;}
                if(a.maxScore==b.maxScore && a.rStart==b.rStart && a.gStart==b.gStart &&
                   a.rLength==b.rLength && a.gLength==b.gLength && a.nMatch==b.nMatch &&
                   a.nMM==b.nMM && a.nExons==b.nExons && a.roStr==b.roStr &&
                   a.roStart==b.roStart && a.iFrag==b.iFrag && a.Str==b.Str &&
                   a.nUnique==b.nUnique){any=true;}
            }
            U nAbove=0U;
            for(U k=0;k<recs[i].nwa;++k){
                const Res& a=got[recs[i].candStart+k];
                if(a.maxScore < bestScore) { if(a.maxScore>secondScore) secondScore=a.maxScore; }
                if(a.maxScore >= bestScore-1LL) ++nAbove;
            }
            if(any) ++singleMatch; else ++needsMulti;
            bool bestMatchBool = (best.maxScore==b.maxScore && best.rStart==b.rStart && best.gStart==b.gStart &&
               best.rLength==b.rLength && best.gLength==b.gLength && best.nMatch==b.nMatch &&
               best.nMM==b.nMM && best.nExons==b.nExons && best.roStr==b.roStr &&
               best.roStart==b.roStart && best.iFrag==b.iFrag && best.Str==b.Str &&
               best.nUnique==b.nUnique);
            if(bestMatchBool) ++bestMatch; else ++bestMismatch;
            if(stats.is_open()) {
                stats << (recs[i].read + 1) << '\t' << recs[i].nwa << '\t' << b.maxScore << '\t'
                      << best.maxScore << '\t' << secondScore << '\t' << nAbove << '\t'
                      << (any ? 1 : 0) << '\t' << (bestMatchBool ? 1 : 0)
                      << '\t' << b.nWinTr << '\t' << b.nUnique << '\n';
            }
        }
        total+=n; recs.clear(); cands.clear(); expected.clear();
    };
    while(true){
        U h[19];
        if(!sf.read(reinterpret_cast<char*>(h),sizeof(h))) break;
        uint64_t nlen=0;
        if(!nf.read(reinterpret_cast<char*>(&nlen),sizeof(nlen)) || nlen==0 || nlen>1024) return 2;
        std::string rname(nlen,'\0');
        if(!nf.read(rname.data(),nlen)) return 2;
        uint32_t idx=parseReadNumber(rname);
        if(!idx || idx-1>=nReads) return 2;
        uint32_t rl=readLen[idx-1];
        if(rl!=h[4]) ++lenMismatch;
        if(h[13]!=h[3]) ++roMismatch;
        U nwa=h[2];
        if(!nwa || nwa>64) return 2;
        recs.push_back(MRec{idx-1,nwa,(U)cands.size(),h[3],rl});
        for(U k=0;k<nwa;++k){
            U e[7];
            if(!sf.read(reinterpret_cast<char*>(e),sizeof(e))) return 2;
            cands.push_back(MCand{e[0],e[1],e[2],e[3],e[4],e[5],e[6]});
        }
        Res r{};
        r.maxScore=(long long)h[5]; r.rStart=h[6]; r.gStart=h[7]; r.rLength=h[8]; r.gLength=h[9];
        r.nMatch=h[10]; r.nMM=h[11]; r.nExons=h[12]; r.roStr=h[13]; r.roStart=h[14];
        r.iFrag=h[15]; r.Str=h[16]; r.nUnique=h[17]; r.nWinTr=h[18];
        expected.push_back(r);
        if(recs.size()>=batchSize) compareBatch();
    }
    if(sf.bad() || nf.bad() || sf.peek()!=EOF) return 2;
    compareBatch();
    CHECK(gpuFree(dGenome)); CHECK(gpuFree(dFwd)); CHECK(gpuFree(dRev)); CHECK(gpuFree(dPen));
    std::cout<<"records="<<total<<" single_candidate_match="<<singleMatch<<" needs_multi_stitch="<<needsMulti<<" best_single_match="<<bestMatch<<" best_single_mismatch="<<bestMismatch
             <<" ro_str_mismatch="<<roMismatch<<" readlen_mismatch="<<lenMismatch<<'\n';
    return roMismatch || lenMismatch;
}
