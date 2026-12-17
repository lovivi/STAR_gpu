// Offline STAR window insertion replay. No reference output is copied to device.
#include "cuda_hip_compat.cuh"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
using U=unsigned long long;
struct Entry { U r,len,g,rep,anchor,frag,sj; };
struct Job { U start,count,cap,length; };
struct State { U size,threshold,last,replaced,evictions,overflow; };
static_assert(sizeof(Entry)==56,"expected seven 64-bit fields");
GPUBIO_GLOBAL void insert_windows(const Job* jobs, U count, const Entry* input, Entry* output, State* states){
    U id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count) return;
    Job j=jobs[id]; Entry* w=output+j.start;
    State s{0,0,~0ULL,0,0,0};
    for(U k=0;k<j.count;++k){
        Entry a=input[j.start+k];
        if(!a.anchor && a.len<s.threshold) continue;
        U hit=0;
        for(;hit<s.size;++hit){
            Entry b=w[hit];
            if(a.frag!=b.frag || a.sj!=b.sj || a.g+b.r!=b.g+a.r) continue;
            // Preserve STAR's asymmetric endpoint test, including touching intervals.
            if((a.r>=b.r && a.r<b.r+b.len) || (a.r+a.len>=b.r && a.r+a.len<b.r+b.len)) break;
        }
        bool replace=hit<s.size;
        if(replace){
            if(a.len<=w[hit].len) continue;
            ++s.replaced;
            for(U i=hit+1;i<s.size;++i) w[i-1]=w[i];
            --s.size;
        } else {
            if(s.size==j.cap){
                s.threshold=j.length+1;
                for(U i=0;i<s.size;++i) if(!w[i].anchor && w[i].len<s.threshold) s.threshold=w[i].len;
                if(s.threshold==j.length+1){s.overflow=1;continue;}
                if(!a.anchor && a.len<s.threshold) continue;
                U kept=0;
                for(U i=0;i<s.size;++i) if(w[i].anchor || w[i].len>s.threshold) w[kept++]=w[i];
                s.evictions+=s.size-kept; s.size=kept;
            }
            if(!a.anchor && a.len<=s.threshold) continue;
        }
        U pos=s.size;
        while(pos && w[pos-1].r>a.r){w[pos]=w[pos-1];--pos;}
        w[pos]=a; ++s.size;
        // Keep the original unsigned sentinel and update semantics, not a recomputed index.
        if(!replace && a.anchor && s.last<pos) s.last=pos;
    }
    states[id]=s;
}
#define CHECK(x) do{if((x)!=0) throw std::runtime_error(#x);}while(0)
template<class T> T* alloc(size_t n){T* p=nullptr;CHECK(gpuMalloc(&p,(n+1)*sizeof(T)));return p;}
GPUBIO_GLOBAL void save_reset(const State* states, U n, unsigned char* flags){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) flags[i]=states[i].overflow!=0;
}
GPUBIO_GLOBAL void finish_reads(const U* offsets,U n,const unsigned char* flags,U* result){
    U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    U first=offsets[i], end=offsets[i+1];
    for(U w=first;w<end;++w) if(flags[w]){result[i]=0;return;}
    result[i]=end-first;
}
int main(int argc,char** argv){
    if(argc!=2 && argc!=3) return 2;
    std::vector<U> offsets{0}, expectedReads;
    unsigned char* flags=nullptr;
    if(argc==3){
        std::ifstream reads(argv[2],std::ios::binary);
        if(!reads) return 2;
        while(reads.peek()!=EOF){
            U pair[2];
            if(!reads.read(reinterpret_cast<char*>(pair),sizeof(pair)) || pair[0]>65535 ||
               offsets.back()+pair[0]>0xffffffffULL || expectedReads.size()>=100000000) return 2;
            offsets.push_back(offsets.back()+pair[0]);
            expectedReads.push_back(pair[1]);
        }
        if(reads.bad() || expectedReads.empty()) return 2;
        flags=alloc<unsigned char>(offsets.back());
    }
    std::ifstream f(argv[1],std::ios::binary);
    if(!f) return 2;
    U windows=0,events=0,kept=0,replaced=0,evicted=0,overflow=0,diff=0;
    while(f.peek()!=EOF){
        std::vector<Job> jobs;
        std::vector<Entry> input,expected;
        std::vector<State> ref;
        while(jobs.size()<131072 && input.size()<2000000 && f.peek()!=EOF){
            U h[7];
            if(!f.read(reinterpret_cast<char*>(h),sizeof(h)) || h[6]>1 || !h[1] || h[0]>10000000 || h[3]>std::min(h[0],h[1])) return 2;
            jobs.push_back({input.size(),h[0],h[1],h[2]});
            ref.push_back({h[3],h[4],h[5],0,0,h[6]});
            auto read=[&](std::vector<Entry>& v,U n){
                size_t base=v.size();v.resize(base+n);
                return !n || bool(f.read(reinterpret_cast<char*>(v.data()+base),n*sizeof(Entry)));
            };
            if(!read(input,h[0]) || !read(expected,h[3])) return 2;
        }
        auto dj=alloc<Job>(jobs.size()); auto di=alloc<Entry>(input.size());
        auto dw=alloc<Entry>(input.size()); auto ds=alloc<State>(jobs.size());
        CHECK(gpuMemcpy(dj,jobs.data(),jobs.size()*sizeof(Job),gpuMemcpyHostToDevice));
        if(!input.empty()) CHECK(gpuMemcpy(di,input.data(),input.size()*sizeof(Entry),gpuMemcpyHostToDevice));
        insert_windows<<<(jobs.size()+127)/128,128>>>(dj,jobs.size(),di,dw,ds);
        CHECK(gpuGetLastError());
        if(flags){
            if(windows+jobs.size()>offsets.back()) return 2;
            save_reset<<<(jobs.size()+127)/128,128>>>(ds,jobs.size(),flags+windows);
            CHECK(gpuGetLastError());
        }
        std::vector<Entry> out(input.size());std::vector<State> states(jobs.size());
        if(!out.empty()) CHECK(gpuMemcpy(out.data(),dw,out.size()*sizeof(Entry),gpuMemcpyDeviceToHost));
        CHECK(gpuMemcpy(states.data(),ds,states.size()*sizeof(State),gpuMemcpyDeviceToHost));
        CHECK(gpuFree(dj));CHECK(gpuFree(di));CHECK(gpuFree(dw));CHECK(gpuFree(ds));
        U off=0;
        for(size_t i=0;i<jobs.size();++i){
            State a=states[i],b=ref[i];
            replaced+=a.replaced;evicted+=a.evictions;overflow+=a.overflow;
            bool bad=a.overflow!=b.overflow || a.size!=b.size || a.threshold!=b.threshold || a.last!=b.last;
            for(U k=0;!bad && k<a.size;++k){
                Entry x=out[jobs[i].start+k],y=expected[off+k];
                bad=x.r!=y.r||x.len!=y.len||x.g!=y.g||x.rep!=y.rep||x.anchor!=y.anchor||x.frag!=y.frag||x.sj!=y.sj;
            }
            if(bad && ++diff<=3) std::cerr<<"window="<<windows+i<<" size="<<a.size<<'/'<<b.size<<" threshold="<<a.threshold<<'/'<<b.threshold<<" last="<<a.last<<'/'<<b.last<<'\n';
            off+=b.size;
        }
        windows+=jobs.size();events+=input.size();kept+=expected.size();
    }
    std::cout<<"windows="<<windows<<" events="<<events<<" reference_kept="<<kept<<" replaced="<<replaced<<" evicted="<<evicted<<" overflow="<<overflow<<" diff="<<diff<<'\n';
    U readDiff=0;
    if(flags){
        if(windows!=offsets.back()) return 2;
        auto dOffsets=alloc<U>(offsets.size());
        auto dResult=alloc<U>(expectedReads.size());
        CHECK(gpuMemcpy(dOffsets,offsets.data(),offsets.size()*sizeof(U),gpuMemcpyHostToDevice));
        finish_reads<<<(expectedReads.size()+127)/128,128>>>(dOffsets,expectedReads.size(),flags,dResult);
        CHECK(gpuGetLastError());
        std::vector<U> result(expectedReads.size());
        CHECK(gpuMemcpy(result.data(),dResult,result.size()*sizeof(U),gpuMemcpyDeviceToHost));
        CHECK(gpuFree(dOffsets)); CHECK(gpuFree(dResult)); CHECK(gpuFree(flags));
        U empty=0,resets=0,discarded=0;
        for(size_t i=0;i<result.size();++i){
            U before=offsets[i+1]-offsets[i];
            if(!before) ++empty;
            else if(!result[i]){++resets; discarded+=before;}
            if(result[i]!=expectedReads[i] && ++readDiff<=3)
                std::cerr<<"record="<<i<<" before="<<before<<" got="<<result[i]<<" expected="<<expectedReads[i]<<'\n';
        }
        std::cout<<"records="<<result.size()<<" empty="<<empty<<" resets="<<resets<<" reset_slots="<<discarded<<" read_diff="<<readDiff<<'\n';
    }
    return !windows || f.bad() || diff || readDiff;
}
