// Offline joint STAR window replay from ordered raw candidates.
// Device performs window creation, flank extension, ownership lookup, insertion,
// capacity eviction and read-level anchor overflow propagation.
#include "cuda_hip_compat.cuh"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
using U = unsigned long long;
struct Raw { U r,len,g,rep,anchor,frag,sj,strand; };
struct Entry { U r,len,g,rep,anchor,frag,sj; };
struct Window { U lo,hi,coreLo,coreHi,strand,chr; };
struct State { U size,threshold,last,replaced,evictions,overflow; };
static_assert(sizeof(Raw)==64,"raw record must be eight 64-bit words");
static_assert(sizeof(Entry)==56,"entry must be seven 64-bit words");
GPUBIO_DEVICE void insert_entry(Entry* w, State& s, const Entry& a, U cap, U Lread){
    if(!a.anchor && a.len<s.threshold) return;
    U hit=0;
    for(;hit<s.size;++hit){
        Entry b=w[hit];
        if(a.frag!=b.frag || a.sj!=b.sj || a.g+b.r!=b.g+a.r) continue;
        if((a.r>=b.r && a.r<b.r+b.len) || (a.r+a.len>=b.r && a.r+a.len<b.r+b.len)) break;
    }
    bool replace=hit<s.size;
    if(replace){
        if(a.len<=w[hit].len) return;
        ++s.replaced;
        for(U i=hit+1;i<s.size;++i) w[i-1]=w[i];
        --s.size;
    } else {
        if(s.size==cap){
            s.threshold=Lread+1;
            for(U i=0;i<s.size;++i) if(!w[i].anchor && w[i].len<s.threshold) s.threshold=w[i].len;
            if(s.threshold==Lread+1){s.overflow=1;return;}
            if(!a.anchor && a.len<s.threshold) return;
            U kept=0;
            for(U i=0;i<s.size;++i) if(w[i].anchor || w[i].len>s.threshold) w[kept++]=w[i];
            s.evictions+=s.size-kept; s.size=kept;
        }
        if(!a.anchor && a.len<=s.threshold) return;
    }
    U pos=s.size;
    while(pos && w[pos-1].r>a.r){w[pos]=w[pos-1];--pos;}
    w[pos]=a; ++s.size;
    if(!replace && a.anchor && s.last<pos) s.last=pos;
}
GPUBIO_GLOBAL void joint_batch(
    const Raw* raw, const U* rawOff, const U* rawCnt, const U* lread,
    const U* winStart, const U* winCap, const U* chr, U bins,
    U dist, U flank, U seedCap, U maxWindows, U nReads, U winBinNbits,
    Window* winOut, State* stateOut, Entry* candOut, U* winCounts, U* finalCounts)
{
    U id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=nReads) return;
    U ws=winStart[id], cap=winCap[id];
    Window* w=winOut+ws; State* st=stateOut+ws;
    Entry* cand=candOut+ws*seedCap;
    const Raw* ev=raw+rawOff[id]; U cnt=rawCnt[id], L=lread[id];
    U n=0; bool buildOverflow=false;
    // Build core windows from anchors in original order.
    for(U k=0;k<cnt;++k){
        const Raw& a=ev[k];
        if(!a.anchor) continue;
        U bin=a.g>>winBinNbits, strand=a.strand, ch=chr[bin];
        U left=n,right=n; bool owned=false;
        for(U i=0;i<n;++i){
            Window x=w[i];
            if(x.coreLo>x.coreHi || x.strand!=strand) continue;
            if(bin>=x.coreLo && bin<=x.coreHi){owned=true;break;}
            if(x.coreHi<bin && bin-x.coreHi<=dist && (left==n || x.coreHi>w[left].coreHi)) left=i;
            if(x.coreLo>bin && x.coreLo-bin<=dist && (right==n || x.coreLo<w[right].coreLo)) right=i;
        }
        if(owned) continue;
        if(left<n && w[left].chr!=ch) left=n;
        if(right<n && w[right].chr!=ch) right=n;
        if(left<n){
            w[left].coreHi = right<n ? w[right].coreHi : bin;
            w[left].hi = right<n ? w[right].hi : bin;
            if(right<n){w[right].lo=1;w[right].hi=0;w[right].coreLo=1;w[right].coreHi=0;}
        } else if(right<n){
            w[right].coreLo=bin; w[right].lo=bin;
        } else {
            if(n>=cap){buildOverflow=true;break;}
            w[n]={bin,bin,bin,bin,strand,ch};
            st[n]={0,0,~0ULL,0,0,0};
            ++n;
        }
    }
    // Extend flanks in original window order.
    for(U i=0;i<n;++i){
        Window x=w[i];
        if(x.coreLo>x.coreHi){x.lo=1;x.hi=0;w[i]=x;continue;}
        x.lo=x.coreLo; x.hi=x.coreHi;
        for(U k=0;k<flank && x.lo && chr[x.lo-1]==x.chr;++k) --x.lo;
        for(U k=0;k<flank && x.hi+1<bins && chr[x.hi+1]==x.chr;++k) ++x.hi;
        w[i]=x;
    }
    // Assign and insert all raw events in original order.
    for(U k=0;k<cnt;++k){
        const Raw& a=ev[k];
        U bin=a.g>>winBinNbits, strand=a.strand;
        U coreOwner=~0ULL, edgeOwner=~0ULL;
        for(U i=0;i<n;++i){
            Window x=w[i];
            if(x.coreLo>x.coreHi || x.strand!=strand) continue;
            if(coreOwner==~0ULL && bin>=x.coreLo && bin<=x.coreHi) coreOwner=i;
            if(bin>=x.lo && bin<=x.hi && (bin<x.coreLo || bin>x.coreHi)) edgeOwner=i;
        }
        U owner = edgeOwner!=~0ULL ? edgeOwner : coreOwner;
        if(owner==~0ULL) continue;
        Entry e{a.r,a.len,a.g,a.rep,a.anchor,a.frag,a.sj};
        insert_entry(cand+owner*seedCap, st[owner], e, seedCap, L);
    }
    bool anyOverflow=false;
    for(U i=0;i<n;++i) if(st[i].overflow) anyOverflow=true;
    winCounts[id]=n;
    finalCounts[id]=anyOverflow ? 0ULL : (buildOverflow ? n : n);
}
#define CHECK(x) do{if((x)!=0) throw std::runtime_error(#x);}while(0)
template<class T> T* alloc(size_t n){T* p=nullptr;CHECK(gpuMalloc(&p,(n+1)*sizeof(T)));return p;}
struct RefWin { U size,threshold,last,reset; std::vector<Entry> entries; };
int main(int argc,char** argv){
    if(argc<4 || argc>6) return 2;
    const char* rawPath=argv[1]; const char* insertPath=argv[2]; const char* readsPath=argv[3];
    U limit = argc>4 ? std::stoull(argv[4]) : ~0ULL;
    U batchSize = argc>5 ? std::stoull(argv[5]) : 4096;
    if(!batchSize || batchSize>65536) return 2;
    std::ifstream rf(rawPath,std::ios::binary), inf(insertPath,std::ios::binary), rdf(readsPath,std::ios::binary);
    if(!rf || !inf || !rdf) return 2;
    U cfg[6];
    if(!rf.read(reinterpret_cast<char*>(cfg),sizeof(cfg))) return 2;
    U bins=cfg[0], nbits=cfg[1], dist=cfg[2], flank=cfg[3], maxWindows=cfg[4], seedCap=cfg[5];
    if(!bins || !seedCap || bins>1000000 || seedCap>10000) return 2;
    std::vector<U> chr(bins);
    if(!rf.read(reinterpret_cast<char*>(chr.data()),bins*sizeof(U))) return 2;
    std::vector<std::pair<U,U>> meta;
    while(rdf.peek()!=EOF){
        U pair[2];
        if(!rdf.read(reinterpret_cast<char*>(pair),sizeof(pair)) || pair[0]>65535 || meta.size()>=100000000) return 2;
        meta.emplace_back(pair[0],pair[1]);
    }
    if(rdf.bad() || meta.empty()) return 2;
    if(limit<meta.size()) meta.resize(limit);
    U* dChr=alloc<U>(bins);
    CHECK(gpuMemcpy(dChr,chr.data(),bins*sizeof(U),gpuMemcpyHostToDevice));
    U totalReads=0,totalWindows=0,totalExpected=0,totalRaw=0,totalRefEvents=0;
    U windowDiff=0,readDiff=0,stateDiff=0,candDiff=0;
    for(size_t base=0; base<meta.size(); base+=batchSize){
        U B=(U)std::min<size_t>(batchSize,meta.size()-base);
        std::vector<Raw> raw;
        std::vector<U> rawOff(B),rawCnt(B),lread(B),winStart(B),winCap(B);
        std::vector<RefWin> refs;
        std::vector<U> refStart(B+1);
        for(U i=0;i<B;++i){
            U rec[2];
            if(!rf.read(reinterpret_cast<char*>(rec),sizeof(rec))) return 2;
            rawOff[i]=(U)raw.size(); rawCnt[i]=rec[0]; lread[i]=rec[1];
            size_t old=raw.size(); raw.resize(old+rec[0]);
            if(rec[0] && !rf.read(reinterpret_cast<char*>(raw.data()+old),rec[0]*sizeof(Raw))) return 2;
            totalRaw+=rec[0];
            refStart[i]=(U)refs.size();
            U before=meta[base+i].first;
            for(U k=0;k<before;++k){
                U h[7];
                if(!inf.read(reinterpret_cast<char*>(h),sizeof(h))) return 2;
                if(h[1]!=seedCap || h[2]!=lread[i] || h[3]>seedCap) return 2;
                totalRefEvents+=h[0];
                if(h[0]){
                    if(!inf.seekg((std::streamoff)h[0]*sizeof(Entry),std::ios::cur)) return 2;
                }
                RefWin rw; rw.size=h[3]; rw.threshold=h[4]; rw.last=h[5]; rw.reset=h[6];
                rw.entries.resize(h[3]);
                if(h[3] && !inf.read(reinterpret_cast<char*>(rw.entries.data()),h[3]*sizeof(Entry))) return 2;
                refs.push_back(std::move(rw));
            }
            refStart[i+1]=(U)refs.size();
        }
        U sumCaps=0;
        for(U i=0;i<B;++i){
            U anchors=0;
            for(U k=0;k<rawCnt[i];++k) if(raw[rawOff[i]+k].anchor) ++anchors;
            winStart[i]=sumCaps;
            winCap[i]=std::min(anchors,maxWindows?maxWindows-1:0ULL);
            sumCaps+=winCap[i];
        }
        auto dRaw=alloc<Raw>(raw.size());
        if(!raw.empty()) CHECK(gpuMemcpy(dRaw,raw.data(),raw.size()*sizeof(Raw),gpuMemcpyHostToDevice));
        auto dRawOff=alloc<U>(B), dRawCnt=alloc<U>(B), dLread=alloc<U>(B), dWinStart=alloc<U>(B), dWinCap=alloc<U>(B);
        CHECK(gpuMemcpy(dRawOff,rawOff.data(),B*sizeof(U),gpuMemcpyHostToDevice));
        CHECK(gpuMemcpy(dRawCnt,rawCnt.data(),B*sizeof(U),gpuMemcpyHostToDevice));
        CHECK(gpuMemcpy(dLread,lread.data(),B*sizeof(U),gpuMemcpyHostToDevice));
        CHECK(gpuMemcpy(dWinStart,winStart.data(),B*sizeof(U),gpuMemcpyHostToDevice));
        CHECK(gpuMemcpy(dWinCap,winCap.data(),B*sizeof(U),gpuMemcpyHostToDevice));
        auto dWin=alloc<Window>(sumCaps);
        auto dState=alloc<State>(sumCaps);
        auto dCand=alloc<Entry>((size_t)sumCaps*seedCap);
        auto dWinCounts=alloc<U>(B), dFinal=alloc<U>(B);
        joint_batch<<<(B+127)/128,128>>>(dRaw,dRawOff,dRawCnt,dLread,dWinStart,dWinCap,dChr,bins,dist,flank,seedCap,maxWindows,B,nbits,dWin,dState,dCand,dWinCounts,dFinal);
        CHECK(gpuGetLastError());
        std::vector<State> states(sumCaps); std::vector<Entry> cand((size_t)sumCaps*seedCap);
        std::vector<U> winCounts(B), finalCounts(B);
        if(sumCaps){
            CHECK(gpuMemcpy(states.data(),dState,sumCaps*sizeof(State),gpuMemcpyDeviceToHost));
            CHECK(gpuMemcpy(cand.data(),dCand,(size_t)sumCaps*seedCap*sizeof(Entry),gpuMemcpyDeviceToHost));
        }
        CHECK(gpuMemcpy(winCounts.data(),dWinCounts,B*sizeof(U),gpuMemcpyDeviceToHost));
        CHECK(gpuMemcpy(finalCounts.data(),dFinal,B*sizeof(U),gpuMemcpyDeviceToHost));
        CHECK(gpuFree(dRaw));CHECK(gpuFree(dRawOff));CHECK(gpuFree(dRawCnt));CHECK(gpuFree(dLread));
        CHECK(gpuFree(dWinStart));CHECK(gpuFree(dWinCap));CHECK(gpuFree(dWin));CHECK(gpuFree(dState));
        CHECK(gpuFree(dCand));CHECK(gpuFree(dWinCounts));CHECK(gpuFree(dFinal));
        for(U i=0;i<B;++i){
            ++totalReads;
            U expectedBefore=meta[base+i].first, expectedFinal=meta[base+i].second;
            totalWindows+=winCounts[i]; totalExpected+=expectedBefore;
            if(winCounts[i]!=expectedBefore){
                if(++windowDiff<=3) std::cerr<<"read="<<(base+i)<<" windows="<<winCounts[i]<<"/"<<expectedBefore<<'\n';
            }
            if(finalCounts[i]!=expectedFinal){
                if(++readDiff<=3) std::cerr<<"read="<<(base+i)<<" final="<<finalCounts[i]<<"/"<<expectedFinal<<'\n';
            }
            U common=std::min<U>(winCounts[i],expectedBefore);
            for(U k=0;k<common;++k){
                const RefWin& rw=refs[refStart[i]+k];
                U slot=winStart[i]+k;
                const State& s=states[slot];
                if(s.size!=rw.size || s.threshold!=rw.threshold || s.last!=rw.last || s.overflow!=rw.reset){
                    if(++stateDiff<=3) std::cerr<<"read="<<(base+i)<<" win="<<k<<" state size="<<s.size<<"/"<<rw.size<<" threshold="<<s.threshold<<"/"<<rw.threshold<<" last="<<s.last<<"/"<<rw.last<<" overflow="<<s.overflow<<"/"<<rw.reset<<'\n';
                }
                if(s.size!=rw.size) continue;
                const Entry* c=&cand[(size_t)slot*seedCap];
                for(U j=0;j<s.size;++j){
                    const Entry& x=c[j]; const Entry& y=rw.entries[j];
                    if(x.r!=y.r||x.len!=y.len||x.g!=y.g||x.rep!=y.rep||x.anchor!=y.anchor||x.frag!=y.frag||x.sj!=y.sj){
                        if(++candDiff<=3) std::cerr<<"read="<<(base+i)<<" win="<<k<<" entry="<<j<<'\n';
                        break;
                    }
                }
            }
        }
        if((totalReads%50000)==0) std::cout<<"progress="<<totalReads<<'\n';
    }
    CHECK(gpuFree(dChr));
    std::cout<<"reads="<<totalReads<<" raw_events="<<totalRaw<<" gpu_windows="<<totalWindows<<" reference_windows="<<totalExpected<<" reference_window_events="<<totalRefEvents<<" window_diff="<<windowDiff<<" read_diff="<<readDiff<<" state_diff="<<stateDiff<<" cand_diff="<<candDiff<<'\n';
    return windowDiff || readDiff || stateDiff || candDiff;
}
