// Offline replay: ordered resolved anchors and optional chromosome bins.
#include "cuda_hip_compat.cuh"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>
#include <stdexcept>
using U = unsigned long long;
struct Anchor { U bin, strand, chr; };
struct Window { U lo, hi, strand, chr; };
struct Job { U start, end, distance, cap; };
GPUBIO_GLOBAL void build_windows(const Job* jobs, U count, const Anchor* anchors,
                                 Window* output, U* sizes, const U* chr, U bins, U flank, Window* cores) {
    U id = blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=count) return;
    Job j=jobs[id]; Window* w=output+j.start; U n=0;
    for(U k=j.start;k<j.end;++k){
        Anchor a=anchors[k]; U left=n,right=n; bool owned=false;
        for(U i=0;i<n;++i){
            Window x=w[i];
            if(x.lo>x.hi || x.strand!=a.strand) continue;
            if(x.lo<=a.bin && a.bin<=x.hi){owned=true; break;}
            if(x.hi<a.bin && a.bin-x.hi<=j.distance && (left==n || x.hi>w[left].hi)) left=i;
            if(x.lo>a.bin && x.lo-a.bin<=j.distance && (right==n || x.lo<w[right].lo)) right=i;
        }
        if(owned) continue;
        if(left<n && w[left].chr!=a.chr) left=n;
        if(right<n && w[right].chr!=a.chr) right=n;
        if(left<n){
            w[left].hi=right<n ? w[right].hi : a.bin;
            if(right<n){w[right].lo=1; w[right].hi=0;}
        } else if(right<n) w[right].lo=a.bin;
        else {
            if(n+1>=j.cap){sizes[id]=~0ULL; return;}
            w[n++]={a.bin,a.bin,a.strand,a.chr};
        }
    }
    if (bins) for(U i=0;i<n;++i){
        Window x=w[i];
        if(cores) cores[j.start+i]=x;
        if(x.lo>x.hi) continue;
        for(U k=0;k<flank && x.lo && chr[x.lo-1]==x.chr;++k) --x.lo;
        for(U k=0;k<flank && x.hi+1<bins && chr[x.hi+1]==x.chr;++k) ++x.hi;
        w[i]=x;
    }
    sizes[id]=n;
}
#define CHECK(x) do{if((x)!=0) throw std::runtime_error(#x);}while(0)
template<class T> T* alloc(size_t n){T* p=nullptr; CHECK(gpuMalloc(&p,(n+1)*sizeof(T))); return p;}
struct Query { unsigned job, key; };
GPUBIO_GLOBAL void lookup(const Job* jobs,const U* sizes,const Window* cores,
                          const Window* windows,const Query* queries,unsigned count,unsigned* owners){
    unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count) return;
    Query q=queries[id]; U n=sizes[q.job], base=jobs[q.job].start;
    unsigned b=q.key&0x1fffffffU, strand=(q.key>>29)&1U;
    unsigned owner=65535, edge=65535;
    if(n!=~0ULL) for(U i=0;i<n;++i){
        Window w=windows[base+i];
        if(w.strand!=strand || b<w.lo || b>w.hi) continue;
        Window c=cores[base+i];
        if(b<c.lo || b>c.hi) edge=i;
        else owner=i;
    }
    owners[id]=edge==65535 ? owner : edge;
}
int check_owners(const char* path,size_t records,size_t bins,Job* jobs,U* sizes,Window* cores,Window* windows){
    static_assert(sizeof(unsigned)==4,"32-bit dump words required");
    std::ifstream f(path,std::ios::binary);
    if(!f || !bins || records>0xffffffffULL) return 2;
    constexpr unsigned cap=1U<<21;
    auto dq=alloc<Query>(cap); auto dr=alloc<unsigned>(cap);
    std::vector<Query> q; q.reserve(cap);
    std::vector<unsigned> ref,got(cap),input;
    U counts[3]={},assigned[3]={},errors[3]={};
    auto flush=[&](){
        if(q.empty()) return;
        CHECK(gpuMemcpy(dq,q.data(),q.size()*sizeof(Query),gpuMemcpyHostToDevice));
        lookup<<<(q.size()+255)/256,256>>>(jobs,sizes,cores,windows,dq,q.size(),dr);
        CHECK(gpuGetLastError());
        CHECK(gpuMemcpy(got.data(),dr,q.size()*sizeof(unsigned),gpuMemcpyDeviceToHost));
        for(size_t k=0;k<q.size();++k){
            unsigned kind=q[k].key>>30;
            ++counts[kind]; assigned[kind]+=ref[k]!=65535;
            if(got[k]!=ref[k] && ++errors[kind]<=3)
                std::cerr<<"record="<<q[k].job<<" key="<<q[k].key<<" expected="<<ref[k]<<" got="<<got[k]<<'\n';
        }
        q.clear(); ref.clear();
    };
    for(unsigned i=0;i<records;++i){
        unsigned n;
        if(!f.read(reinterpret_cast<char*>(&n),4) || n>cap) return 2;
        input.resize(2*n);
        if(n && !f.read(reinterpret_cast<char*>(input.data()),8ULL*n)) return 2;
        if(q.size()+n>cap) flush();
        for(unsigned k=0;k<n;++k){
            unsigned key=input[2*k];
            if((key>>30)>2 || (key&0x1fffffffU)>=bins) return 2;
            q.push_back({i,key}); ref.push_back(input[2*k+1]);
        }
    }
    if(f.peek()!=EOF || f.bad()) return 2;
    flush(); CHECK(gpuFree(dq)); CHECK(gpuFree(dr));
    for(int k=0;k<3;++k) std::cout<<"kind="<<k<<" queries="<<counts[k]<<" assigned="<<assigned[k]<<" diff="<<errors[k]<<'\n';
    return errors[0] || errors[1] || errors[2];
}
int main(int argc,char** argv){
    if(argc!=2 && argc!=3) return 2;
    std::ifstream f(argv[1]); std::string line;
    std::vector<Job> jobs; std::vector<Anchor> anchors;
    std::vector<Window> expected; std::vector<size_t> off{0};
    std::vector<U> chr;
    U flank=0;
    size_t row=0;
    auto fail=[&](const char* field){std::cerr<<"bad "<<field<<" at row "<<row<<'\n';return 2;};
    while(std::getline(f,line)){
        ++row;
        if(row==1 && line.rfind("F ",0)==0){
            std::istringstream header(line.substr(2)); U bins;
            if(!(header>>flank>>bins) || !bins || bins>1000000) return fail("flank header");
            chr.resize(bins);
            for(auto& c:chr) if(!(header>>c)) return fail("chromosome bins");
            header>>std::ws;
            if(!header.eof()) return fail("extra chromosome bins");
            continue;
        }
        if(line.rfind("A ",0)!=0) return fail("record");
        auto split=line.find(" W"); if(split==std::string::npos) return fail("delimiter");
        std::istringstream in(line.substr(2,split-2)), ref(line.substr(split+2));
        Job j{}; j.start=anchors.size(); if(!(in>>j.distance>>j.cap)) return fail("header");
        Anchor a; Window w;
        while(in>>a.bin){
            if(!(in>>a.strand>>a.chr) || a.strand>1) return fail("anchor");
            if(!chr.empty() && (a.bin>=chr.size() || chr[a.bin]!=a.chr)) return fail("anchor chromosome");
            anchors.push_back(a);
        }
        if(!in.eof()) return fail("anchor tail");
        j.end=anchors.size(); jobs.push_back(j);
        while(ref>>w.lo){if(!(ref>>w.hi>>w.strand>>w.chr)) {
            ref.clear(); auto pos=ref.tellg();
            std::cerr<<"window index="<<expected.size()-off.back()<<" byte="<<pos<<" remaining="<<ref.rdbuf()->in_avail()<<" next="<<ref.peek()<<'\n';
            return fail("window");
        } expected.push_back(w);}
        if(!ref.eof()) return fail("window tail");
        off.push_back(expected.size());
    }
    if(jobs.empty() || anchors.empty() || f.bad()) return 2;
    auto dj=alloc<Job>(jobs.size()); auto da=alloc<Anchor>(anchors.size());
    auto dw=alloc<Window>(anchors.size()); auto dn=alloc<U>(jobs.size());
    CHECK(gpuMemcpy(dj,jobs.data(),jobs.size()*sizeof(Job),gpuMemcpyHostToDevice));
    CHECK(gpuMemcpy(da,anchors.data(),anchors.size()*sizeof(Anchor),gpuMemcpyHostToDevice));
    U* dc=nullptr;
    if(!chr.empty()){
        dc=alloc<U>(chr.size());
        CHECK(gpuMemcpy(dc,chr.data(),chr.size()*sizeof(U),gpuMemcpyHostToDevice));
    }
    Window* cores=argc==3 ? alloc<Window>(anchors.size()) : nullptr;
    build_windows<<<(jobs.size()+127)/128,128>>>(dj,jobs.size(),da,dw,dn,dc,chr.size(),flank,cores);
    CHECK(gpuGetLastError());
    std::vector<Window> out(anchors.size()); std::vector<U> sizes(jobs.size());
    CHECK(gpuMemcpy(out.data(),dw,out.size()*sizeof(Window),gpuMemcpyDeviceToHost));
    CHECK(gpuMemcpy(sizes.data(),dn,sizes.size()*sizeof(U),gpuMemcpyDeviceToHost));
    int owner_status=cores ? check_owners(argv[2],jobs.size(),chr.size(),dj,dn,cores,dw) : 0;
    if(cores) CHECK(gpuFree(cores));
    CHECK(gpuFree(dj)); CHECK(gpuFree(da)); CHECK(gpuFree(dw)); CHECK(gpuFree(dn));
    if(dc) CHECK(gpuFree(dc));
    U diff=0,overflow=0,dead=0,checked=0,overlap=0;
    for(size_t i=0;i<jobs.size();++i){
        if(sizes[i]==~0ULL){++overflow;continue;}
        bool bad=sizes[i]!=off[i+1]-off[i], shared=false;
        for(U k=0;!bad && k<sizes[i];++k){
            Window x=out[jobs[i].start+k], y=expected[off[i]+k];
            bad=x.lo!=y.lo || x.hi!=y.hi || x.chr!=y.chr || x.strand!=y.strand;
            dead+=x.lo>x.hi; ++checked;
            if(x.lo<=x.hi) for(U h=0;h<k && !shared;++h){
                Window other=out[jobs[i].start+h];
                shared=other.lo<=other.hi && other.strand==x.strand &&
                       x.lo<=other.hi && other.lo<=x.hi;
            }
        }
        overlap+=shared;
        if(bad && ++diff<5) std::cerr<<"mismatch record "<<i<<'\n';
    }
    std::cout<<"records="<<jobs.size()<<" anchors="<<anchors.size()<<" checked_windows="<<checked<<" merged_slots="<<dead<<" overlap_records="<<overlap<<" overflow="<<overflow<<" diff_records="<<diff<<'\n';
    return owner_status ? owner_status : (diff || overflow);
}
