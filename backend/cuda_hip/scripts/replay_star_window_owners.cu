// Offline oracle check: CPU supplies pre-flank windows, NOT final owners.
#include "cuda_hip_compat.cuh"
#include <fstream>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <string>
using U=unsigned long long;
struct Window { U strand,lo,hi,chr; };
// Baseline for checking semantics only, not a throughput kernel.
GPUBIO_GLOBAL void replay(const Window* wins,U nw,const U* chr,U bins,U flank,U none,U* result){
    U tid=blockIdx.x*blockDim.x+threadIdx.x;
    if(tid>=2*bins) return;
    U b=tid%bins, strand=tid/bins, core=none, edge=none;
    for(U i=0;i<nw;++i){
        Window w=wins[i];
        if(w.strand!=strand || w.lo>w.hi) continue;
        if(b>=w.lo && b<=w.hi){ core=i; continue; }
        U dist=b<w.lo?w.lo-b:b-w.hi;
        if(dist>flank) continue;
        // All flank writes follow core construction. Last flank writer wins.
        bool ok=true;
        for(U k=0;k<dist;++k) if(chr[b<w.lo?b+k:b-k]!=w.chr){ok=false;break;}
        if(ok) edge=i;
    }
    result[tid]=edge==none?core:edge;
}
#define CHECK(call) do { if((call)!=0) throw std::runtime_error(#call); } while(0)
template<class T> T* upload(const std::vector<T>& v){
    T* p=nullptr; size_t bytes=v.size()*sizeof(T);
    CHECK(gpuMalloc(&p,bytes)); CHECK(gpuMemcpy(p,v.data(),bytes,gpuMemcpyHostToDevice)); return p;
}
int main(int argc,char** argv){
    if(argc<2) return 2;
    for(int arg=1;arg<argc;++arg){
        std::ifstream f(argv[arg]); U bins,flank,none; std::string tag;
        if(!(f>>tag>>bins>>flank>>none)||tag!="META"||!bins||bins>1000000) return 2;
        std::vector<U> chr(bins),ref(2*bins),out(2*bins); std::vector<Window> wins;
        for(auto& x:chr) if(!(f>>tag>>x)||tag!="CHR") return 2;
        while(f>>tag && tag=="WIN"){
            U id; Window w;
            if(!(f>>id>>w.strand>>w.lo>>w.hi>>w.chr)||id!=wins.size()||w.strand>1||(w.lo<=w.hi && w.hi>=bins)) return 2;
            wins.push_back(w);
        }
        if(wins.empty()||tag!="OWNER"||!(f>>ref[0])) return 2;
        for(U i=1;i<ref.size();++i) if(!(f>>tag>>ref[i])||tag!="OWNER") return 2;
        auto dw=upload(wins); auto dc=upload(chr); U* dout=nullptr;
        CHECK(gpuMalloc(&dout,out.size()*sizeof(U)));
        replay<<<(2*bins+127)/128,128>>>(dw,wins.size(),dc,bins,flank,none,dout);
        CHECK(gpuGetLastError()); CHECK(gpuMemcpy(out.data(),dout,out.size()*sizeof(U),gpuMemcpyDeviceToHost));
        CHECK(gpuFree(dw)); CHECK(gpuFree(dc)); CHECK(gpuFree(dout));
        U diff=0,assigned=0;
        for(U i=0;i<ref.size();++i){
            assigned+=ref[i]!=none;
            if(out[i]!=ref[i] && ++diff<5) std::cerr<<i<<" expected "<<ref[i]<<" got "<<out[i]<<'\n';
        }
        std::cout<<"flank="<<flank<<" windows="<<wins.size()<<" bins="<<out.size()<<" assigned="<<assigned<<" diff="<<diff<<'\n';
        if(diff||!assigned) return 1;
    }
}
