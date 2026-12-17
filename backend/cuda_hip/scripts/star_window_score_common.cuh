// Shared device scoring helper for offline STAR window replay tools.
#pragma once
#include "cuda_hip_compat.cuh"
#include <cstdint>
using U = unsigned long long;
static constexpr U kStride = 256;
struct Cand { U read,r,len,g,rep,frag,winStr,readLen; };
struct Res { long long maxScore; U rStart,gStart,rLength,gLength,nMatch,nMM,nExons,roStr,roStart,iFrag,Str,nUnique,nWinTr; };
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
GPUBIO_DEVICE Res score_candidate(const Cand& c, const uint8_t* R, const uint8_t* G,
    long long nGenome, const int* penTable, int penMax, int initNMatch, int initNMM, int initNUnique)
{
    int sR=(int)c.r, sL=(int)c.len, Lread=(int)c.readLen;
    long long sG=(long long)c.g;
    int tR2=sR+sL-1; long long tG2=sG+sL-1;
    int score=initNMatch-initNMM, nMatch=initNMatch, nMM=initNMM;
    const bool rev=(c.winStr!=0);
    for(int io=0;io<2;++io){
        bool doRight = rev ? (io==0) : (io==1);
        if(!doRight){
            if(sR>0){
                int eL=0,eMax=0,eNMatch=0,eNMM=0;
                if(extend_align(R,G,nGenome,sR-1,sG-1,-1,-1,sR,tR2-sR+1,nMM,10,0.3,eL,eMax,eNMatch,eNMM)){
                    score+=eMax; nMatch+=eNMatch; nMM+=eNMM; sR-=eL; sG-=(long long)eL;
                }
            }
        } else {
            if(tR2<Lread){
                int eL=0,eMax=0,eNMatch=0,eNMM=0;
                if(extend_align(R,G,nGenome,tR2+1,tG2+1,+1,+1,Lread-tR2-1,tR2-sR+1,nMM,10,0.3,eL,eMax,eNMatch,eNMM)){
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
    r.nUnique=(U)initNUnique;
    r.nWinTr=1;
    return r;
}
