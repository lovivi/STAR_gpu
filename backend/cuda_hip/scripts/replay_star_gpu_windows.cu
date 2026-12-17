// Offline GPU resolver + exact STAR window preprocessing from production pieces/pre_sa.
#include "star_mmp_ops_gpu.cuh"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <chrono>
using U = unsigned long long;
using gpubio::ops::IndexMeta;
using gpubio::ops::SeedPiece;
using gpubio::ops::SjdbEntry;
struct Rec { U read,Lread,np,na,pieceOff,preOff; };
struct Window { U lo,hi,coreLo,coreHi,strand,chr; };
struct State { U size,threshold,last,replaced,evictions,overflow; };
struct Entry { U r,len,g,rep,anchor,frag,sj; };
static_assert(sizeof(IndexMeta)==120,"meta layout");
static_assert(sizeof(SeedPiece)==16,"piece layout");
static_assert(sizeof(SjdbEntry)==24,"sjdb layout");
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
GPUBIO_DEVICE bool create_window(Window* w, State* st, U& n, U cap, U bin, U strand, U chr, U dist, bool& overflow){
    if(n>=cap){overflow=true;return false;}
    U left=n,right=n; bool owned=false;
    for(U i=0;i<n;++i){
        Window x=w[i];
        if(x.coreLo>x.coreHi || x.strand!=strand) continue;
        if(bin>=x.coreLo && bin<=x.coreHi){owned=true;break;}
        if(x.coreHi<bin && bin-x.coreHi<=dist && (left==n || x.coreHi>w[left].coreHi)) left=i;
        if(x.coreLo>bin && x.coreLo-bin<=dist && (right==n || x.coreLo<w[right].coreLo)) right=i;
    }
    if(owned) return true;
    if(left<n && w[left].chr!=chr) left=n;
    if(right<n && w[right].chr!=chr) right=n;
    if(left<n){
        w[left].coreHi = right<n ? w[right].coreHi : bin;
        w[left].hi = right<n ? w[right].hi : bin;
        if(right<n){w[right].lo=1;w[right].hi=0;w[right].coreLo=1;w[right].coreHi=0;}
    } else if(right<n){
        w[right].coreLo=bin; w[right].lo=bin;
    } else {
        w[n]={bin,bin,bin,bin,strand,chr};
        st[n]={0,0,~0ULL,0,0,0};
        ++n;
    }
    return true;
}
GPUBIO_GLOBAL void resolve_batch(
    IndexMeta meta, const SjdbEntry* sjdb, const U* chr, U bins,
    U dist, U flank, U maxWindows, U seedCap, U winBinNbits, U nRecs,
    const Rec* recs, const SeedPiece* pieces, const U* preSa,
    const U* winStart, const U* winCap,
    Window* winOut, State* stateOut, Entry* candOut, U* winCounts, U* finalCounts)
{
    U id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=nRecs) return;
    Rec rec=recs[id];
    const SeedPiece* pcs=pieces+rec.pieceOff;
    const U* pre=preSa+rec.preOff;
    U ws=winStart[id], cap=winCap[id];
    Window* w=winOut+ws; State* st=stateOut+ws; Entry* cand=candOut+ws*seedCap;
    U n=0; bool buildOverflow=false;
    U sa_idx=0;
    // Build windows from anchor pieces in original order.
    for(U p=0;p<rec.np && !buildOverflow;++p){
        SeedPiece sp=pcs[p];
        U nrep=sp.n_rep(), dir=sp.dir(), frag=sp.i_frag(), len=sp.length, rstart=sp.r_start;
        bool anchor=(nrep<=50ULL);
        for(U k=0;k<nrep && !buildOverflow;++k){
            if(!anchor) continue;
            U raw=pre[sa_idx+k]; gpubio::ops::gb_u32 pst=0; gpubio::ops::gb_u64 pr=0,pg=0;
            if(!gpubio::ops::resolve_raw_sa_locus(meta, (uint32_t)rec.Lread, raw, (uint32_t)dir, len, rstart, pst, pr, pg)) continue;
            if(pg < meta.sj_g_start){
                U bin=pg>>winBinNbits;
                if(bin>=bins) continue;
                create_window(w,st,n,cap,bin,pst,chr[bin],dist,buildOverflow);
            } else if(meta.sjdb_length>0U && meta.sjdb_n>0U){
                U off=pg-meta.sj_g_start;
                U sj1=off % meta.sjdb_length;
                if(sj1<meta.sjdb_overhang && sj1+len>meta.sjdb_overhang){
                    U isj=off/meta.sjdb_length;
                    if(isj<meta.sjdb_n){
                        U lenD=meta.sjdb_overhang-sj1, lenA=len-lenD;
                        U gD=sjdb[isj].d_start+sj1, gA=sjdb[isj].a_start;
                        U bD=gD>>winBinNbits, bA=gA>>winBinNbits;
                        if(bD<bins) create_window(w,st,n,cap,bD,pst,chr[bD],dist,buildOverflow);
                        if(!buildOverflow && bA<bins) create_window(w,st,n,cap,bA,pst,chr[bA],dist,buildOverflow);
                    }
                }
            }
        }
        sa_idx+=nrep;
    }
    // Extend flanks.
    for(U i=0;i<n;++i){
        Window x=w[i];
        if(x.coreLo>x.coreHi){x.lo=1;x.hi=0;w[i]=x;continue;}
        x.lo=x.coreLo; x.hi=x.coreHi;
        for(U k=0;k<flank && x.lo && chr[x.lo-1]==x.chr;++k) --x.lo;
        for(U k=0;k<flank && x.hi+1<bins && chr[x.hi+1]==x.chr;++k) ++x.hi;
        w[i]=x;
    }
    // Insert all resolved events in original order.
    sa_idx=0;
    for(U p=0;p<rec.np;++p){
        SeedPiece sp=pcs[p];
        U nrep=sp.n_rep(), dir=sp.dir(), frag=sp.i_frag(), len=sp.length, rstart=sp.r_start;
        bool anchor=(nrep<=50ULL);
        for(U k=0;k<nrep;++k){
            U raw=pre[sa_idx+k]; gpubio::ops::gb_u32 pst=0; gpubio::ops::gb_u64 pr=0,pg=0;
            if(!gpubio::ops::resolve_raw_sa_locus(meta, (uint32_t)rec.Lread, raw, (uint32_t)dir, len, rstart, pst, pr, pg)) continue;
            auto process=[&](U g, U elen, U er, U esj){
                U bin=g>>winBinNbits;
                if(bin>=bins) return;
                U coreOwner=~0ULL, edgeOwner=~0ULL;
                for(U i=0;i<n;++i){
                    Window x=w[i];
                    if(x.coreLo>x.coreHi || x.strand!=pst) continue;
                    if(coreOwner==~0ULL && bin>=x.coreLo && bin<=x.coreHi) coreOwner=i;
                    if(bin>=x.lo && bin<=x.hi && (bin<x.coreLo || bin>x.coreHi)) edgeOwner=i;
                }
                U owner=edgeOwner!=~0ULL?edgeOwner:coreOwner;
                if(owner==~0ULL) return;
                Entry e{er,elen,g,nrep,anchor?1ULL:0ULL,frag,esj};
                insert_entry(cand+owner*seedCap,st[owner],e,seedCap,rec.Lread);
            };
            if(pg < meta.sj_g_start){
                process(pg,len,pr,~0ULL);
            } else if(meta.sjdb_length>0U && meta.sjdb_n>0U){
                U off=pg-meta.sj_g_start;
                U sj1=off % meta.sjdb_length;
                if(sj1<meta.sjdb_overhang && sj1+len>meta.sjdb_overhang){
                    U isj=off/meta.sjdb_length;
                    if(isj<meta.sjdb_n){
                        U lenD=meta.sjdb_overhang-sj1, lenA=len-lenD;
                        process(sjdb[isj].d_start+sj1,lenD,pr,isj);
                        process(sjdb[isj].a_start,lenA,pr+lenD,isj);
                    }
                }
            }
        }
        sa_idx+=nrep;
    }
    bool anyOverflow=false;
    for(U i=0;i<n;++i) if(st[i].overflow) anyOverflow=true;
    winCounts[id]=n;
    finalCounts[id]=anyOverflow?0ULL:n;
}
#define CHECK(x) do{if((x)!=0) throw std::runtime_error(#x);}while(0)
template<class T> T* alloc(size_t n){T* p=nullptr;CHECK(gpuMalloc(&p,(n+1)*sizeof(T)));return p;}
struct RefWin { U size,threshold,last,reset; std::vector<Entry> entries; };
int main(int argc,char** argv){
    auto t_start=std::chrono::steady_clock::now();
    if(argc<6) return 2;
    bool bench=(argc>=7 && std::string(argv[6])=="bench");
    const char* metaPath=argv[1]; const char* sjPath=argv[2]; const char* chrPath=argv[3];
    const char* dumpPath=argv[4]; const char* refPath=argv[5];
    IndexMeta meta{};
    { std::ifstream f(metaPath,std::ios::binary); if(!f || !f.read(reinterpret_cast<char*>(&meta),sizeof(meta))) return 2; }
    std::vector<SjdbEntry> sjdb;
    { std::ifstream f(sjPath,std::ios::binary|std::ios::ate); if(!f) return 2; size_t sz=(size_t)f.tellg(); if(sz%sizeof(SjdbEntry)) return 2; f.seekg(0); sjdb.resize(sz/sizeof(SjdbEntry)); if(!f.read(reinterpret_cast<char*>(sjdb.data()),sz)) return 2; }
    U cfg[8];
    std::vector<U> chr;
    { std::ifstream f(chrPath,std::ios::binary); if(!f.read(reinterpret_cast<char*>(cfg),sizeof(cfg))) return 2; chr.resize(cfg[0]); if(!f.read(reinterpret_cast<char*>(chr.data()),cfg[0]*sizeof(U))) return 2; }
    U winN=cfg[0], winBits=(U)cfg[1], dist=cfg[2], flank=cfg[3], maxWindows=cfg[4], seedCap=cfg[5];
    // Load fallback dump records.
    std::vector<Rec> recs; std::vector<SeedPiece> pieces; std::vector<U> preSa;
    std::vector<std::string> dumpNames;
    {
        std::ifstream f(dumpPath,std::ios::binary);
        if(!f) return 2;
        while(true){
            U h[5];
            if(!f.read(reinterpret_cast<char*>(h),sizeof(h))) break;
            U nlen=0;
            if(!f.read(reinterpret_cast<char*>(&nlen),sizeof(nlen)) || nlen==0 || nlen>1024) return 2;
            std::string nm(nlen,'\0');
            if(!f.read(nm.data(),nlen)) return 2;
            dumpNames.push_back(nm);
            Rec r{h[0],h[1],h[2],h[3],(U)pieces.size(),(U)preSa.size()};
            size_t po=pieces.size(), qo=preSa.size();
            pieces.resize(po+r.np); preSa.resize(qo+r.na);
            if(r.np && !f.read(reinterpret_cast<char*>(pieces.data()+po),r.np*sizeof(SeedPiece))) return 2;
            if(r.na && !f.read(reinterpret_cast<char*>(preSa.data()+qo),r.na*sizeof(U))) return 2;
            recs.push_back(r);
        }
    }
    // Load reference records in the same order.
    std::vector<U> refFinal, refBefore; std::vector<std::vector<RefWin>> refWins(recs.size());
    if(!bench){
        std::ifstream f(refPath,std::ios::binary);
        if(!f) return 2;
        for(size_t i=0;i<recs.size();++i){
            U h[4];
            if(!f.read(reinterpret_cast<char*>(h),sizeof(h))) return 2;
            if(h[0]!=recs[i].read || h[1]!=recs[i].Lread) return 2;
            refBefore.push_back(h[2]); refFinal.push_back(h[3]);
            refWins[i].resize(h[2]);
            for(U k=0;k<h[2];++k){
                U w[5];
                if(!f.read(reinterpret_cast<char*>(w),sizeof(w))) return 2;
                RefWin rw; rw.size=w[0]; rw.threshold=w[1]; rw.last=w[2]; rw.reset=w[3];
                rw.entries.resize(w[4]);
                if(w[4] && !f.read(reinterpret_cast<char*>(rw.entries.data()),w[4]*sizeof(Entry))) return 2;
                refWins[i][k]=std::move(rw);
            }
        }
    }
    auto t_loaded=std::chrono::steady_clock::now();
    U nRecs=(U)recs.size();
    std::vector<U> winStart(nRecs), winCap(nRecs);
    U sumCaps=0;
    for(U i=0;i<nRecs;++i){
        U anchors=0;
        for(U p=0;p<recs[i].np;++p) anchors+=pieces[recs[i].pieceOff+p].n_rep();
        winStart[i]=sumCaps;
        winCap[i]=std::min(anchors, maxWindows?maxWindows-1:0ULL);
        sumCaps+=winCap[i];
    }
    auto dMeta=alloc<IndexMeta>(1);
    CHECK(gpuMemcpy(dMeta,&meta,sizeof(meta),gpuMemcpyHostToDevice));
    auto dSj=alloc<SjdbEntry>(sjdb.size()); if(!sjdb.empty()) CHECK(gpuMemcpy(dSj,sjdb.data(),sjdb.size()*sizeof(SjdbEntry),gpuMemcpyHostToDevice));
    auto dChr=alloc<U>(chr.size()); CHECK(gpuMemcpy(dChr,chr.data(),chr.size()*sizeof(U),gpuMemcpyHostToDevice));
    auto dRec=alloc<Rec>(nRecs); CHECK(gpuMemcpy(dRec,recs.data(),nRecs*sizeof(Rec),gpuMemcpyHostToDevice));
    auto dPieces=alloc<SeedPiece>(pieces.size()); if(!pieces.empty()) CHECK(gpuMemcpy(dPieces,pieces.data(),pieces.size()*sizeof(SeedPiece),gpuMemcpyHostToDevice));
    auto dPre=alloc<U>(preSa.size()); if(!preSa.empty()) CHECK(gpuMemcpy(dPre,preSa.data(),preSa.size()*sizeof(U),gpuMemcpyHostToDevice));
    auto dWinStart=alloc<U>(nRecs); auto dWinCap=alloc<U>(nRecs);
    CHECK(gpuMemcpy(dWinStart,winStart.data(),nRecs*sizeof(U),gpuMemcpyHostToDevice));
    CHECK(gpuMemcpy(dWinCap,winCap.data(),nRecs*sizeof(U),gpuMemcpyHostToDevice));
    auto dWin=alloc<Window>(sumCaps); auto dState=alloc<State>(sumCaps); auto dCand=alloc<Entry>((size_t)sumCaps*seedCap);
    auto dWC=alloc<U>(nRecs); auto dFC=alloc<U>(nRecs);
    auto t_alloc=std::chrono::steady_clock::now();
    resolve_batch<<<(nRecs+127)/128,128>>>(meta,dSj,dChr,winN,dist,flank,maxWindows,seedCap,winBits,nRecs,dRec,dPieces,dPre,dWinStart,dWinCap,dWin,dState,dCand,dWC,dFC);
    CHECK(gpuGetLastError());
    CHECK(gpuDeviceSynchronize());
    auto t_kernel=std::chrono::steady_clock::now();
    if(bench){
        auto ms=[&](auto a,auto b){return std::chrono::duration_cast<std::chrono::microseconds>(b-a).count()/1000.0;};
        std::cerr<<"BENCH records="<<nRecs<<" windows_cap="<<sumCaps<<" load="<<ms(t_start,t_loaded)
                 <<" alloc="<<ms(t_loaded,t_alloc)<<" kernel="<<ms(t_alloc,t_kernel)<<"\n";
        return 0;
    }
    std::vector<State> states(sumCaps); std::vector<Entry> cand((size_t)sumCaps*seedCap);
    std::vector<U> wc(nRecs), fc(nRecs);
    if(sumCaps){ CHECK(gpuMemcpy(states.data(),dState,sumCaps*sizeof(State),gpuMemcpyDeviceToHost)); CHECK(gpuMemcpy(cand.data(),dCand,(size_t)sumCaps*seedCap*sizeof(Entry),gpuMemcpyDeviceToHost)); }
    CHECK(gpuMemcpy(wc.data(),dWC,nRecs*sizeof(U),gpuMemcpyDeviceToHost));
    CHECK(gpuMemcpy(fc.data(),dFC,nRecs*sizeof(U),gpuMemcpyDeviceToHost));
    auto t_copy=std::chrono::steady_clock::now();
    CHECK(gpuFree(dMeta)); CHECK(gpuFree(dSj)); CHECK(gpuFree(dChr)); CHECK(gpuFree(dRec)); CHECK(gpuFree(dPieces)); CHECK(gpuFree(dPre));
    CHECK(gpuFree(dWinStart)); CHECK(gpuFree(dWinCap)); CHECK(gpuFree(dWin)); CHECK(gpuFree(dState)); CHECK(gpuFree(dCand)); CHECK(gpuFree(dWC)); CHECK(gpuFree(dFC));
    U winDiff=0, readDiff=0, stateDiff=0, candDiff=0, totalWins=0;
    for(U i=0;i<nRecs;++i){
        if(wc[i]!=refBefore[i]){ if(++winDiff<=5) std::cerr<<"read="<<recs[i].read<<" windows="<<wc[i]<<"/"<<refBefore[i]<<'\n'; }
        if(fc[i]!=refFinal[i]){ if(++readDiff<=5) std::cerr<<"read="<<recs[i].read<<" final="<<fc[i]<<"/"<<refFinal[i]<<'\n'; }
        U common=std::min<U>(wc[i],refBefore[i]); totalWins+=common;
        for(U k=0;k<common;++k){
            U slot=winStart[i]+k;
            const State& s=states[slot]; const RefWin& rw=refWins[i][k];
            if(s.size!=rw.size || s.threshold!=rw.threshold || s.last!=rw.last || s.overflow!=rw.reset){
                if(++stateDiff<=5) std::cerr<<"read="<<recs[i].read<<" win="<<k<<" state="<<s.size<<"/"<<rw.size<<" thr="<<s.threshold<<"/"<<rw.threshold<<" last="<<s.last<<"/"<<rw.last<<" ov="<<s.overflow<<"/"<<rw.reset<<'\n';
            }
            if(s.size!=rw.size) continue;
            const Entry* c=&cand[(size_t)slot*seedCap];
            for(U j=0;j<s.size;++j){
                const Entry& x=c[j]; const Entry& y=rw.entries[j];
                if(x.r!=y.r||x.len!=y.len||x.g!=y.g||x.rep!=y.rep||x.anchor!=y.anchor||x.frag!=y.frag||x.sj!=y.sj){
                    if(++candDiff<=8) std::cerr<<"read="<<recs[i].read<<" win="<<k<<" entry="<<j
                        <<" gpu="<<x.r<<","<<x.len<<","<<x.g<<","<<x.rep<<","<<x.anchor<<","<<x.frag<<","<<x.sj
                        <<" ref="<<y.r<<","<<y.len<<","<<y.g<<","<<y.rep<<","<<y.anchor<<","<<y.frag<<","<<y.sj<<'\n';
                    break;
                }
            }
        }
    }
    auto t_cmp=std::chrono::steady_clock::now();
    auto ms=[&](auto a,auto b){return std::chrono::duration_cast<std::chrono::microseconds>(b-a).count()/1000.0;};
    std::cerr<<"TIMING load="<<ms(t_start,t_loaded)<<" alloc="<<ms(t_loaded,t_alloc)<<" kernel="<<ms(t_alloc,t_kernel)<<" copy="<<ms(t_kernel,t_copy)<<" compare="<<ms(t_copy,t_cmp)<<"\n";
    std::cout<<"records="<<nRecs<<" windows="<<totalWins<<" window_diff="<<winDiff<<" read_diff="<<readDiff<<" state_diff="<<stateDiff<<" cand_diff="<<candDiff<<'\n';
    return winDiff || readDiff || stateDiff || candDiff;
}
