// Offline GPU scoring replay for same-diagonal multi-candidate STAR windows.
// Device coalesces candidates exactly as the validated STAR fast path, then scores
// the resulting single candidate with the shared extension helper.
#include "star_window_score_common.cuh"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
struct MCand { U r,len,g,rep,anchor,frag,sj; };
struct MRec { U read,nwa,candStart,winStr,readLen; };
static_assert(sizeof(MCand)==56,"multi candidate must be seven 64-bit words");
GPUBIO_GLOBAL void score_multi(const MRec* recs, U n, const MCand* cands,
    const uint8_t* readFwd, const uint8_t* readRev, const uint8_t* genome,
    long long nGenome, const int* penTable, int penMax, Res* out, U* mergedOut)
{
    U id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=n) return;
    MRec rec=recs[id];
    const MCand* c=cands+rec.candStart;
    if(rec.nwa==0 || rec.nwa>64){mergedOut[id]=0; return;}
    const uint8_t* R=(rec.winStr ? readRev : readFwd)+(size_t)rec.read*kStride;
    long long bestScore=-9223372036854775807LL;
    Res best{};
    for(U i=0;i<rec.nwa;++i){
        MCand a0=c[i];
        if(a0.sj!=~0ULL || a0.g<a0.r) continue;
        U rStart=a0.r, gStart=a0.g, len=a0.len, nMatch=a0.len, nMM=0, rep=a0.rep, frag=a0.frag, nUnique=(a0.rep==1)?1U:0U;
        for(U j=i;j<rec.nwa;++j){
            if(j>i){
                MCand a=c[j];
                if(a.frag!=frag || a.sj!=~0ULL || a.g<a.r || (a.g-a.r)!=(gStart-rStart)) break;
                U end=rStart+len;
                if(a.r<=end){
                    U newEnd=a.r+a.len;
                    if(newEnd>end){nMatch+=newEnd-end; len=newEnd-rStart;}
                } else {
                    for(U k=end;k<a.r;++k){
                        uint8_t rv=R[k];
                        uint8_t gv=genome[gStart+(k-rStart)];
                        if(rv<4U && gv<4U){ if(rv==gv) ++nMatch; else ++nMM; }
                    }
                    nMatch+=a.len;
                    len=a.r+a.len-rStart;
                }
                if(a.rep<rep) rep=a.rep;
                if(a.rep==1) ++nUnique;
            }
            if(nMM>10U) break;
            Cand s{rec.read,rStart,len,gStart,rep,frag,rec.winStr,rec.readLen};
            Res r=score_candidate(s,R,genome,nGenome,penTable,penMax,(int)nMatch,(int)nMM,(int)nUnique);
            if(r.maxScore>bestScore || (r.maxScore==bestScore && r.gLength<best.gLength)){
                bestScore=r.maxScore; best=r;
            }
        }
    }
    mergedOut[id]=1;
    out[id]=best;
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
    std::vector<MRec> recs; std::vector<MCand> cands; std::vector<Res> expected;
    U total=0, coalesced=0, skipped=0, mismatches=0, scoreMismatches=0, roMismatch=0, lenMismatch=0, multiTr=0, nUniqueMismatch=0, multiTrUnique=0;
    U fieldMismatch[14]={0};
    auto compareBatch=[&](){
        if(recs.empty()) return;
        U n=(U)recs.size();
        auto dRec=alloc<MRec>(n); auto dCand=alloc<MCand>(cands.size());
        auto dOut=alloc<Res>(n); auto dMerged=alloc<U>(n);
        CHECK(gpuMemcpy(dRec,recs.data(),n*sizeof(MRec),gpuMemcpyHostToDevice));
        if(!cands.empty()) CHECK(gpuMemcpy(dCand,cands.data(),cands.size()*sizeof(MCand),gpuMemcpyHostToDevice));
        score_multi<<<(n+127)/128,128>>>(dRec,n,dCand,dFwd,dRev,dGenome,nGenome,dPen,kPenMax,dOut,dMerged);
        CHECK(gpuGetLastError());
        std::vector<Res> got(n); std::vector<U> merged(n);
        CHECK(gpuMemcpy(got.data(),dOut,n*sizeof(Res),gpuMemcpyDeviceToHost));
        CHECK(gpuMemcpy(merged.data(),dMerged,n*sizeof(U),gpuMemcpyDeviceToHost));
        CHECK(gpuFree(dRec)); CHECK(gpuFree(dCand)); CHECK(gpuFree(dOut)); CHECK(gpuFree(dMerged));
        for(U i=0;i<n;++i){
            if(merged[i]!=1){++skipped; continue;}
            ++coalesced;
            const Res& a=got[i]; const Res& b=expected[i];
            bool bad=false, badScore=false;
            auto check=[&](int k,long long x,long long y){ if(x!=y){++fieldMismatch[k]; bad=true; if(k<12) badScore=true;} };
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
            if(b.nWinTr>1U) ++multiTr;
            if(a.nUnique!=b.nUnique){
                ++nUniqueMismatch;
                if(b.nWinTr>1U) ++multiTrUnique;
                if(nUniqueMismatch<=8){
                    U postUnique=0;
                    for(U k=0;k<recs[i].nwa;++k){
                        const MCand& c=cands[recs[i].candStart+k];
                        if(c.rep==1 && c.r>=a.rStart && c.r+c.len<=a.rStart+a.rLength) ++postUnique;
                    }
                    std::cerr<<"NUNIQ record="<<(total+i)<<" nwa="<<recs[i].nwa
                        <<" gpu="<<a.nUnique<<" ref="<<b.nUnique<<" postUnique="<<postUnique
                        <<" nWinTr="<<b.nWinTr<<" r="<<a.rStart<<"/"<<a.rLength
                        <<" g="<<a.gStart<<"/"<<a.gLength<<" cands=";
                    for(U k=0;k<recs[i].nwa && k<16;++k){
                        const MCand& c=cands[recs[i].candStart+k];
                        std::cerr<<"["<<c.r<<","<<c.len<<","<<c.rep<<","<<c.anchor<<","<<c.g<<"]";
                    }
                    std::cerr<<"\n";
                }
            }
            if(bad){
                ++mismatches;
                if(badScore) ++scoreMismatches;
                if(badScore && scoreMismatches<=3){
                    std::cerr<<"record="<<(total+i)<<" maxScore="<<a.maxScore<<"/"<<b.maxScore
                        <<" r="<<a.rStart<<"/"<<b.rStart<<" g="<<a.gStart<<"/"<<b.gStart
                        <<" rlen="<<a.rLength<<"/"<<b.rLength<<" glen="<<a.gLength<<"/"<<b.gLength
                        <<" nm="<<a.nMatch<<"/"<<b.nMatch<<" nmm="<<a.nMM<<"/"<<b.nMM
                        <<" roStart="<<a.roStart<<"/"<<b.roStart<<" nUnique="<<a.nUnique<<"/"<<b.nUnique
                        <<" nWinTr="<<a.nWinTr<<"/"<<b.nWinTr<<'\n';
                }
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
        MRec rec{idx-1,nwa,(U)cands.size(),h[3],rl};
        recs.push_back(rec);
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
    std::cout<<"records="<<total<<" coalesced_single="<<coalesced<<" skipped_multi="<<skipped
             <<" mismatches="<<mismatches<<" score_mismatches="<<scoreMismatches<<" nUnique_mismatches="<<nUniqueMismatch<<" multiTr="<<multiTr<<" multiTr_nUnique_mismatch="<<multiTrUnique<<" ro_str_mismatch="<<roMismatch<<" readlen_mismatch="<<lenMismatch;
    for(int k=0;k<14;++k) std::cout<<" f"<<k<<"="<<fieldMismatch[k];
    std::cout<<'\n';
    return mismatches || roMismatch || lenMismatch;
}
