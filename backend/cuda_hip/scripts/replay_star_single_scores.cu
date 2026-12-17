// Offline GPU scoring replay for STAR single-candidate non-SJ windows.
// Device computes the inline nWA==1 extension/score path from candidate fields,
// read sequences and genome sequence; expected transcript fields are host-only.
#include "cuda_hip_compat.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using U = unsigned long long;
struct Cand { U read,r,len,g,rep,frag,winStr,readLen; };
struct Res { long long maxScore; U rStart,gStart,rLength,gLength,nMatch,nMM,nExons,roStr,roStart,iFrag,Str,nUnique,nWinTr; };
static constexpr U kStride = 256;
GPUBIO_DEVICE bool extend_align(const uint8_t* R, const uint8_t* G, long long nGenome,
    long long rStart, long long gStart, int dR, int dG, int L, int Lprev, int nMMprev,
    int nMMmax, double pMMmax, int& outExtendL, int& outMaxScore, int& outNMatch, int& outNMM)
{
    int score=0, nMatch=0, nMM=0, maxScore=0, extendL=0, bestNMatch=0, bestNMM=0;
    for(int i=0;i<L;++i){
        long long rp=rStart+(long long)dR*i;
        long long gp=gStart+(long long)dG*i;
        if(gp<0 || gp>=nGenome || G[gp]==5 || R[rp]==11) break;
        uint8_t rv=R[rp], gv=G[gp];
        if(rv>3 || gv>3) continue;
        if(gv==rv){
            ++nMatch; ++score;
            if(score>maxScore){
                double lim=pMMmax*(double)(Lprev+i+1);
                if(lim>(double)nMMmax) lim=(double)nMMmax;
                if((double)(nMM+nMMprev)<=lim){maxScore=score; extendL=i+1; bestNMatch=nMatch; bestNMM=nMM;}
            }
        } else {
            double lim=pMMmax*(double)(Lprev+L);
            if(lim>(double)nMMmax) lim=(double)nMMmax;
            if((double)(nMM+nMMprev)>=lim) break;
            ++nMM; --score;
        }
    }
    outExtendL=extendL; outMaxScore=maxScore; outNMatch=bestNMatch; outNMM=bestNMM;
    return extendL>0;
}
GPUBIO_GLOBAL void score_single(const Cand* cands, U n, const uint8_t* readFwd,
    const uint8_t* readRev, const uint8_t* genome, long long nGenome, const int* penTable, int penMax, Res* out)
{
    U id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n) return;
    Cand c=cands[id];
    const uint8_t* R=(c.winStr ? readRev : readFwd)+(size_t)c.read*kStride;
    int sR=(int)c.r, sL=(int)c.len, Lread=(int)c.readLen;
    long long sG=(long long)c.g;
    int tR2=sR+sL-1; long long tG2=sG+sL-1;
    int score=sL, nMatch=sL, nMM=0;
    const bool rev=(c.winStr!=0);
    for(int io=0;io<2;++io){
        bool doRight = rev ? (io==0) : (io==1);
        if(!doRight){
            if(sR>0){
                int eL=0,eMax=0,eNMatch=0,eNMM=0;
                if(extend_align(R,genome,nGenome,sR-1,sG-1,-1,-1,sR,tR2-sR+1,nMM,10,0.3,eL,eMax,eNMatch,eNMM)){
                    score+=eMax; nMatch+=eNMatch; nMM+=eNMM; sR-=eL; sG-=(long long)eL;
                }
            }
        } else {
            if(tR2<Lread){
                int eL=0,eMax=0,eNMatch=0,eNMM=0;
                if(extend_align(R,genome,nGenome,tR2+1,tG2+1,+1,+1,Lread-tR2-1,tR2-sR+1,nMM,10,0.3,eL,eMax,eNMatch,eNMM)){
                    score+=eMax; nMatch+=eNMatch; nMM+=eNMM; tR2+=eL; tG2+=(long long)eL;
                }
            }
        }
    }
    int rLength=tR2-sR+1;
    long long gLength=tG2+1-sG;
    if(gLength<(long long)penMax){
        score+=penTable[(int)gLength];
        if(score<0) score=0;
    }
    Res r{};
    r.maxScore=score;
    r.rStart=(U)sR; r.gStart=(U)sG;
    r.rLength=(U)rLength; r.gLength=(U)gLength;
    r.nMatch=(U)nMatch; r.nMM=(U)nMM; r.nExons=1;
    r.roStr=c.winStr;
    r.roStart=(c.winStr==0)?(U)sR:(U)(Lread-sR-rLength);
    r.iFrag=c.frag; r.Str=c.winStr;
    r.nUnique=(c.rep==1)?1:0;
    r.nWinTr=1;
    out[id]=r;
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
    U batchSize = argc>4 ? std::stoull(argv[4]) : 100000;
    if(!batchSize || batchSize>1000000) return 2;
    // Load genome sequence as STAR stores it in the Genome file.
    std::ifstream gf("grch38/idx/Genome",std::ios::binary|std::ios::ate);
    if(!gf) return 2;
    long long nGenome=(long long)gf.tellg();
    if(nGenome<=0) return 2;
    gf.seekg(0,std::ios::beg);
    std::vector<uint8_t> genome((size_t)nGenome);
    if(!gf.read(reinterpret_cast<char*>(genome.data()),nGenome)) return 2;
    // Load cDNA reads from the FASTQ used as read 1 in the 500k run.
    std::ifstream fq(fqPath);
    if(!fq) return 2;
    std::vector<std::pair<uint32_t,std::string>> reads;
    std::string line, name, seq, plus, qual;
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
    std::vector<uint8_t> fwd(nReads*kStride,4), rev(nReads*kStride,4);
    std::vector<uint32_t> readLen(nReads,0);
    for(auto& r:reads){
        size_t idx=r.first-1;
        if(idx>=nReads || readLen[idx]!=0) return 2;
        if(r.second.size()>kStride) return 2;
        readLen[idx]=(uint32_t)r.second.size();
        for(size_t p=0;p<r.second.size();++p){
            fwd[idx*kStride+p]=encBase(r.second[p]);
            rev[idx*kStride+(r.second.size()-1-p)]=compBase(fwd[idx*kStride+p]);
        }
    }
    // Upload fixed inputs.
    auto dGenome=alloc<uint8_t>((size_t)nGenome);
    CHECK(gpuMemcpy(dGenome,genome.data(),(size_t)nGenome,gpuMemcpyHostToDevice));
    auto dFwd=alloc<uint8_t>(fwd.size());
    auto dRev=alloc<uint8_t>(rev.size());
    CHECK(gpuMemcpy(dFwd,fwd.data(),fwd.size(),gpuMemcpyHostToDevice));
    CHECK(gpuMemcpy(dRev,rev.data(),rev.size(),gpuMemcpyHostToDevice));
    const int kPenMax=1024;
    std::vector<int> penTable(kPenMax);
    for(int g=1;g<kPenMax;++g) penTable[g]=(int)std::ceil(std::log2((double)g)*(-0.25)-0.5);
    auto dPen=alloc<int>(kPenMax);
    CHECK(gpuMemcpy(dPen,penTable.data(),kPenMax*sizeof(int),gpuMemcpyHostToDevice));
    std::ifstream sf(scoresPath,std::ios::binary), nf(namesPath,std::ios::binary);
    if(!sf || !nf) return 2;
    std::vector<Cand> cands; cands.reserve(batchSize);
    std::vector<Res> expected; expected.reserve(batchSize);
    U total=0, mismatches=0, roMismatch=0, lenMismatch=0;
    U fieldMismatch[14]={0};
    auto compareBatch=[&](){
        if(cands.empty()) return;
        U n=(U)cands.size();
        auto dC=alloc<Cand>(n); auto dR=alloc<Res>(n);
        CHECK(gpuMemcpy(dC,cands.data(),n*sizeof(Cand),gpuMemcpyHostToDevice));
        score_single<<<(n+127)/128,128>>>(dC,n,dFwd,dRev,dGenome,nGenome,dPen,kPenMax,dR);
        CHECK(gpuGetLastError());
        std::vector<Res> got(n);
        CHECK(gpuMemcpy(got.data(),dR,n*sizeof(Res),gpuMemcpyDeviceToHost));
        CHECK(gpuFree(dC)); CHECK(gpuFree(dR));
        for(U i=0;i<n;++i){
            const Res& a=got[i]; const Res& b=expected[i];
            bool bad=false;
            auto check=[&](int k,long long x,long long y){ if(x!=y){++fieldMismatch[k]; bad=true;} };
            check(0,a.maxScore,b.maxScore);
            check(1,(long long)a.rStart,(long long)b.rStart);
            check(2,(long long)a.gStart,(long long)b.gStart);
            check(3,(long long)a.rLength,(long long)b.rLength);
            check(4,(long long)a.gLength,(long long)b.gLength);
            check(5,(long long)a.nMatch,(long long)b.nMatch);
            check(6,(long long)a.nMM,(long long)b.nMM);
            check(7,(long long)a.nExons,(long long)b.nExons);
            check(8,(long long)a.roStr,(long long)b.roStr);
            check(9,(long long)a.roStart,(long long)b.roStart);
            check(10,(long long)a.iFrag,(long long)b.iFrag);
            check(11,(long long)a.Str,(long long)b.Str);
            check(12,(long long)a.nUnique,(long long)b.nUnique);
            check(13,(long long)a.nWinTr,(long long)b.nWinTr);
            if(bad){
                ++mismatches;
                if(mismatches<=3){
                    std::cerr<<"record="<<(total+i)<<" maxScore="<<a.maxScore<<"/"<<b.maxScore
                        <<" r="<<a.rStart<<"/"<<b.rStart<<" g="<<a.gStart<<"/"<<b.gStart
                        <<" rlen="<<a.rLength<<"/"<<b.rLength<<" glen="<<a.gLength<<"/"<<b.gLength
                        <<" nm="<<a.nMatch<<"/"<<b.nMatch<<" nmm="<<a.nMM<<"/"<<b.nMM
                        <<" ro="<<a.roStr<<"/"<<b.roStr<<" roStart="<<a.roStart<<"/"<<b.roStart<<'\n';
                }
            }
        }
        total+=n; cands.clear(); expected.clear();
    };
    while(true){
        U f[26];
        if(!sf.read(reinterpret_cast<char*>(f),sizeof(f))) break;
        uint64_t nlen=0;
        if(!nf.read(reinterpret_cast<char*>(&nlen),sizeof(nlen)) || nlen==0 || nlen>1024) return 2;
        std::string rname(nlen,'\0');
        if(!nf.read(rname.data(),nlen)) return 2;
        uint32_t idx=parseReadNumber(rname);
        if(!idx || idx-1>=nReads) return 2;
        uint32_t rl=readLen[idx-1];
        if(rl!=f[25]) ++lenMismatch;
        if(f[17]!=f[24]) ++roMismatch;
        Cand c{idx-1,f[2],f[3],f[4],f[5],f[7],f[24],rl};
        Res e{};
        e.maxScore=(long long)f[9]; e.rStart=f[10]; e.gStart=f[11]; e.rLength=f[12]; e.gLength=f[13];
        e.nMatch=f[14]; e.nMM=f[15]; e.nExons=f[16]; e.roStr=f[17]; e.roStart=f[18];
        e.iFrag=f[19]; e.Str=f[20]; e.nUnique=f[23]; e.nWinTr=f[22];
        cands.push_back(c); expected.push_back(e);
        if(cands.size()==batchSize) compareBatch();
    }
    if(sf.bad() || nf.bad() || sf.peek()!=EOF) return 2;
    compareBatch();
    CHECK(gpuFree(dGenome)); CHECK(gpuFree(dFwd)); CHECK(gpuFree(dRev)); CHECK(gpuFree(dPen));
    std::cout<<"records="<<total<<" mismatches="<<mismatches<<" ro_str_mismatch="<<roMismatch<<" readlen_mismatch="<<lenMismatch;
    for(int k=0;k<14;++k) std::cout<<" f"<<k<<"="<<fieldMismatch[k];
    std::cout<<'\n';
    return mismatches || roMismatch || lenMismatch;
}
