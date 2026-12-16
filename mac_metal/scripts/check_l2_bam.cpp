#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include "htslib/sam.h"

struct AlnRec {
    int32_t tid;
    int32_t pos;
    uint16_t mate_bits; // 0x10 (rev) | 0x40 (R1) | 0x80 (R2) — excludes 0x100 secondary!
    int32_t as_tag;
    int32_t nh_tag;
    int32_t nm_tag;
    std::string cigar;

    bool operator<(const AlnRec& o) const {
        if (tid != o.tid) return tid < o.tid;
        if (pos != o.pos) return pos < o.pos;
        if (mate_bits != o.mate_bits) return mate_bits < o.mate_bits;
        if (as_tag != o.as_tag) return as_tag < o.as_tag;
        if (nh_tag != o.nh_tag) return nh_tag < o.nh_tag;
        if (nm_tag != o.nm_tag) return nm_tag < o.nm_tag;
        return cigar < o.cigar;
    }
    bool operator==(const AlnRec& o) const {
        return tid == o.tid && pos == o.pos && mate_bits == o.mate_bits &&
               as_tag == o.as_tag && nh_tag == o.nh_tag && nm_tag == o.nm_tag &&
               cigar == o.cigar;
    }
};

static std::string format_cigar(const bam1_t* b) {
    static const char kOps[] = "MIDNSHP=X";
    std::string s;
    const uint32_t* cig = bam_get_cigar(b);
    for (uint32_t i = 0; i < b->core.n_cigar; ++i) {
        s += std::to_string(bam_cigar_oplen(cig[i]));
        s.push_back(kOps[bam_cigar_op(cig[i]) & 0xF]);
    }
    return s;
}

static int32_t get_int_tag(const bam1_t* b, const char tag[2], int32_t defv) {
    uint8_t* p = bam_aux_get(b, tag);
    if (!p) return defv;
    return static_cast<int32_t>(bam_aux2i(p));
}

static std::string fmt_rec(const AlnRec& r, const bam_hdr_t* hdr) {
    const char* rn = (r.tid >= 0 && r.tid < hdr->n_targets) ? hdr->target_name[r.tid] : "*";
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s:%d(m%u,%s,NH=%d,AS=%d,nM=%d)",
                  rn, r.pos + 1, (unsigned)r.mate_bits, r.cigar.c_str(), r.nh_tag, r.as_tag, r.nm_tag);
    return std::string(buf);
}

// Fast FNV-1a 64-bit hash over sorted alignment set for a qname (low RAM! 10M qnames ~ 400 MB)
// When hash/count mismatches, or in --dump mode, do a targeted second pass to print exact diffs.
static uint64_t hash_rec(const AlnRec& r) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint64_t>(r.tid));
    mix(static_cast<uint64_t>(r.pos));
    mix(static_cast<uint64_t>(r.mate_bits));
    mix(static_cast<uint64_t>(r.as_tag));
    mix(static_cast<uint64_t>(r.nh_tag));
    mix(static_cast<uint64_t>(r.nm_tag));
    for (unsigned char c : r.cigar) mix(c);
    // Finalize avalanche so order-independent XOR/SUM across records has zero collision risk
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

struct QSummary {
    uint64_t h_sum = 0;
    uint64_t h_xor = 0;
    uint32_t cnt = 0;
};

static bool load_bam_summary(const char* path, std::unordered_map<std::string, QSummary>& out,
                             uint64_t& total_recs, std::vector<std::string>& ref_names) {
    samFile* fp = sam_open(path, "r");
    if (!fp) { std::fprintf(stderr, "ERROR: cannot open %s\n", path); return false; }
    bam_hdr_t* hdr = sam_hdr_read(fp);
    if (!hdr) { sam_close(fp); return false; }
    ref_names.clear();
    for (int i = 0; i < hdr->n_targets; ++i) ref_names.emplace_back(hdr->target_name[i]);
    bam1_t* b = bam_init1();
    total_recs = 0;
    while (sam_read1(fp, hdr, b) >= 0) {
        ++total_recs;
        AlnRec r;
        r.tid       = b->core.tid;
        r.pos       = b->core.pos;
        r.mate_bits = b->core.flag & (0x10 | 0x40 | 0x80 | 0x4);
        r.as_tag    = get_int_tag(b, "AS", -999999);
        r.nh_tag    = get_int_tag(b, "NH", -1);
        r.nm_tag    = get_int_tag(b, "nM", get_int_tag(b, "NM", -1));
        r.cigar     = format_cigar(b);
        uint64_t h  = hash_rec(r);
        auto& qs    = out[bam_get_qname(b)];
        qs.h_sum   += h;
        qs.h_xor   ^= h;
        qs.cnt     += 1;
    }
    bam_destroy1(b);
    bam_hdr_destroy(hdr);
    sam_close(fp);
    return true;
}

static void collect_targets(const char* path,
                            const std::unordered_map<std::string, int>& targets,
                            std::unordered_map<std::string, std::vector<AlnRec>>& recs,
                            bam_hdr_t** out_hdr) {
    samFile* fp = sam_open(path, "r");
    bam_hdr_t* hdr = sam_hdr_read(fp);
    bam1_t* b = bam_init1();
    while (sam_read1(fp, hdr, b) >= 0) {
        const char* qn = bam_get_qname(b);
        if (targets.find(qn) != targets.end()) {
            AlnRec r;
            r.tid       = b->core.tid;
            r.pos       = b->core.pos;
            r.mate_bits = b->core.flag & (0x10 | 0x40 | 0x80 | 0x4);
            r.as_tag    = get_int_tag(b, "AS", -999999);
            r.nh_tag    = get_int_tag(b, "NH", -1);
            r.nm_tag    = get_int_tag(b, "nM", get_int_tag(b, "NM", -1));
            r.cigar     = format_cigar(b);
            recs[qn].push_back(std::move(r));
        }
    }
    bam_destroy1(b);
    sam_close(fp);
    *out_hdr = hdr;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <vanilla.bam> <metal.bam> [max_print=25]\n", argv[0]);
        return 2;
    }
    int max_print = (argc >= 4) ? std::atoi(argv[3]) : 25;
    std::unordered_map<std::string, QSummary> mv, mm;
    mv.reserve(12000000);
    mm.reserve(12000000);
    uint64_t rv_cnt = 0, rm_cnt = 0;
    std::vector<std::string> ref_v, ref_m;
    if (!load_bam_summary(argv[1], mv, rv_cnt, ref_v)) return 1;
    if (!load_bam_summary(argv[2], mm, rm_cnt, ref_m)) return 1;
    if (ref_v != ref_m) {
        std::fprintf(stderr, "ERROR: BAM reference headers differ!\n");
        return 1;
    }
    std::vector<std::string> diff_q;
    for (const auto& kv : mv) {
        auto it = mm.find(kv.first);
        if (it == mm.end() || it->second.cnt != kv.second.cnt ||
            it->second.h_sum != kv.second.h_sum || it->second.h_xor != kv.second.h_xor) {
            diff_q.push_back(kv.first);
        }
    }
    for (const auto& kv : mm) {
        if (mv.find(kv.first) == mv.end()) diff_q.push_back(kv.first);
    }
    std::sort(diff_q.begin(), diff_q.end());
    std::printf("[L2_BAM] Vanilla: %llu recs (%zu qnames) | Metal: %llu recs (%zu qnames) | L2_diff_qnames=%zu\n",
                (unsigned long long)rv_cnt, mv.size(),
                (unsigned long long)rm_cnt, mm.size(),
                diff_q.size());
    if (!diff_q.empty() && max_print > 0) {
        std::unordered_map<std::string, int> tset;
        int lim = std::min<int>((int)diff_q.size(), max_print);
        for (int i = 0; i < lim; ++i) tset[diff_q[i]] = 1;
        std::unordered_map<std::string, std::vector<AlnRec>> tv, tm;
        bam_hdr_t *hv = nullptr, *hm = nullptr;
        collect_targets(argv[1], tset, tv, &hv);
        collect_targets(argv[2], tset, tm, &hm);
        for (int i = 0; i < lim; ++i) {
            const auto& q = diff_q[i];
            auto& av = tv[q]; std::sort(av.begin(), av.end());
            auto& am = tm[q]; std::sort(am.begin(), am.end());
            std::printf("  DIFF %s:\n    V:", q.c_str());
            for (const auto& r : av) std::printf(" %s", fmt_rec(r, hv).c_str());
            std::printf("\n    M:");
            for (const auto& r : am) std::printf(" %s", fmt_rec(r, hm).c_str());
            std::printf("\n");
        }
        bam_hdr_destroy(hv);
        bam_hdr_destroy(hm);
    }
    return diff_q.empty() ? 0 : 1;
}
