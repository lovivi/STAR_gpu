#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_align_backend.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <pthread.h>
#include <sstream>
#include <unistd.h>
#include <vector>
#include <sys/sysctl.h>
#include <omp.h>

namespace gpubio {

void* alloc_mac_page_aligned(size_t raw_bytes, size_t& out_aligned_bytes) {
    size_t needed = raw_bytes + 64;
    out_aligned_bytes = ((needed + MetalAlignBackend::kMacPageSize - 1) / MetalAlignBackend::kMacPageSize)
                        * MetalAlignBackend::kMacPageSize;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, MetalAlignBackend::kMacPageSize, out_aligned_bytes) != 0) {
        return nullptr;
    }
    std::memset(ptr, 0, out_aligned_bytes);
    return ptr;
}

void* alloc_mac_page_aligned_nozero(size_t raw_bytes, size_t& out_aligned_bytes) {
    size_t needed = raw_bytes + 64;
    out_aligned_bytes = ((needed + MetalAlignBackend::kMacPageSize - 1) / MetalAlignBackend::kMacPageSize)
                        * MetalAlignBackend::kMacPageSize;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, MetalAlignBackend::kMacPageSize, out_aligned_bytes) != 0) {
        return nullptr;
    }
    if (out_aligned_bytes >= 128) {
        std::memset(static_cast<char*>(ptr) + out_aligned_bytes - 128, 0, 128);
    }
    return ptr;
}

struct KernelDispatchFlags {
    uint32_t batch_read_offset;
    uint32_t batch_read_count;
    uint32_t use_vec64;
    uint32_t use_perm;
};

// Fast Primary MSL Library (High-Occupancy Dense Indirect Architecture):
// - star_mmp_direct_kernel: Minimal-VGPR high-occupancy MMP seed search on primary reads [0..N)
// - star_mmp_certify_contig_kernel: Single-pass Contig + Annotated SJDB Spliced Verifier on [0..N)
// - star_mmp_compact_merged_kernel: Skips certified 0-MM peOverlap reads & compacts active merged IDs for indirect dispatch
// - star_mmp_merged_dense_kernel: 100%-dense SIMD-occupied MMP seed search on compacted active merged queries
// - star_mmp_certify_dense_kernel: Certifies compacted active merged queries
static std::string read_stripped_header(const std::string& path) {
    std::ifstream ifs(path);
    std::string out;
    out.reserve(36000);
    std::string line;
    while (std::getline(ifs, line)) {
        size_t p = 0;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
        if (p == line.size() || (p + 1 < line.size() && line[p] == '/' && line[p + 1] == '/')) continue;
        out.append(line);
        out.push_back('\n');
    }
    return out;
}

static std::string build_msl_primary_source(const std::string& ops_header_path) {
    std::ostringstream ss;
    ss << read_stripped_header(ops_header_path) << "\n";
    ss << R"(
using namespace gpubio::ops;

struct KernelDispatchFlags {
    gb_u32 batch_read_offset;
    gb_u32 batch_read_count;
    gb_u32 use_vec64;
    gb_u32 use_perm;
};

struct MergedIndirectHeader {
    atomic_uint tg_x;
    gb_u32      tg_y;
    gb_u32      tg_z;
    atomic_uint active_count;
};

constant constexpr gb_u32 kHiNaMaxStates = 16384U;
constant int kSeMode [[function_constant(0)]];

struct HiNaState {
    gb_u32 r_idx;
    gb_u32 s0_str;
    gb_u64 anchor_g;
    gb_u32 n_in;
    gb_u32 n_ow;
    gb_u32 flags;
    gb_u32 pad0;
    gb_u32 min_ow0;
    gb_u32 max_ow0;
    gb_u32 min_ow1;
    gb_u32 max_ow1;
    gb_u64 ow_mask0;
    gb_u64 ow_mask1;
    gb_u32 out_cov[10];
    gb_u32 in_g[48];
    gb_u32 in_pack[48];
    gb_u32 ow_g[64];
    gb_u8  ow_meta[64];
    gb_u8  ow_cnt[64][2];
    atomic_uint ow_hitg[64][8];
    gb_u64 pad_end;
};

kernel void star_mmp_stage1_fwd_kernel(
    constant IndexMeta& meta               [[buffer(0)]],
    constant SeedSearchParams& params      [[buffer(1)]],
    constant gb_u64* sai_start_table       [[buffer(2)]],
    device const gb_u8* g1_base            [[buffer(3)]],
    device const gb_u8* seq_flat           [[buffer(4)]],
    device const gb_u32* read_offsets      [[buffer(5)]],
    device const gb_u32* read_lengths      [[buffer(6)]],
    device SeedPiece* pieces_flat          [[buffer(7)]],
    device ReadSeedSummary* summaries      [[buffer(8)]],
    constant KernelDispatchFlags& kflags   [[buffer(9)]],
    device const gb_u32* read_perm         [[buffer(10)]],
    device const gb_u64* sa_s0             [[buffer(11)]],
    device const gb_u64* sai_s0            [[buffer(12)]],
    device MergedIndirectHeader* miss_hdr  [[buffer(13)]],
    device gb_u32* active_miss_ids         [[buffer(14)]],
    device MergedIndirectHeader* rev_hdr   [[buffer(15)]],
    device gb_u32* active_rev_ids          [[buffer(16)]],
    uint tid [[thread_position_in_grid]],
    uint tid_in_tg [[thread_position_in_threadgroup]])
{
    threadgroup gb_u32 tg_memo_pu0[32][8];
    threadgroup gb_u32 tg_memo_u1[32][8];
    bool need_cert = false;
    bool need_rev  = false;
    gb_u32 r_idx   = 0U;
    if (tid < kflags.batch_read_count) {
        gb_u32 raw_idx = kflags.batch_read_offset + tid;
        r_idx          = (kflags.use_perm != 0U) ? read_perm[raw_idx] : raw_idx;
        DirectArrayView sa_view{sa_s0};
        DirectArrayView sai_view{sai_s0 + meta.sai_u64_offset};
        device SeedPiece* seed_out = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
        bool certified = map_one_read_seeds_stage1_fwd_t(
            meta, params, g1_base, sa_view, sai_view, sai_start_table,
            seq_flat, gb_u64(read_offsets[r_idx]), read_lengths[r_idx],
            (kflags.use_vec64 != 0U), seed_out, &summaries[r_idx],
            tg_memo_pu0[tid_in_tg], tg_memo_u1[tid_in_tg]);
        need_cert = !certified;
        if (need_cert) {
            if (summaries[r_idx].overflow != 0U || (summaries[r_idx].fast_pad & 0x80000000U) != 0U) {
                summaries[r_idx].fast_pad = 0U;
            } else {
                need_rev = true;
            }
        }
    }
    uint lane_val = need_cert ? 1U : 0U;
    uint lane_off = simd_prefix_exclusive_sum(lane_val);
    uint simd_tot = simd_sum(lane_val);
    uint simd_base = 0U;
    if (simd_tot > 0U) {
        if (simd_is_first()) {
            simd_base = atomic_fetch_add_explicit(&miss_hdr->active_count, simd_tot, memory_order_relaxed);
            uint tg_inc = ((simd_base + simd_tot - 1U) >> 5U) - (simd_base >> 5U) + (((simd_base & 31U) == 0U) ? 1U : 0U);
            if (tg_inc > 0U) {
                atomic_fetch_add_explicit(&miss_hdr->tg_x, tg_inc, memory_order_relaxed);
            }
        }
        simd_base = simd_broadcast_first(simd_base);
        if (need_cert) {
            active_miss_ids[simd_base + lane_off] = r_idx;
        }
    }
    uint rev_val = need_rev ? 1U : 0U;
    uint rev_off = simd_prefix_exclusive_sum(rev_val);
    uint rev_tot = simd_sum(rev_val);
    uint rev_base = 0U;
    if (rev_tot > 0U) {
        if (simd_is_first()) {
            rev_base = atomic_fetch_add_explicit(&rev_hdr->active_count, rev_tot, memory_order_relaxed);
            uint tg_inc = ((rev_base + rev_tot - 1U) >> 5U) - (rev_base >> 5U) + (((rev_base & 31U) == 0U) ? 1U : 0U);
            if (tg_inc > 0U) {
                atomic_fetch_add_explicit(&rev_hdr->tg_x, tg_inc, memory_order_relaxed);
            }
        }
        rev_base = simd_broadcast_first(rev_base);
        if (need_rev) {
            active_rev_ids[rev_base + rev_off] = r_idx;
        }
    }
}

kernel void star_mmp_merged_stage1_fwd_kernel(
    constant IndexMeta& meta                   [[buffer(0)]],
    constant SeedSearchParams& params          [[buffer(1)]],
    constant gb_u64* sai_start_table           [[buffer(2)]],
    device const gb_u8* g1_base                [[buffer(3)]],
    device const gb_u8* seq_flat               [[buffer(4)]],
    device const gb_u32* read_offsets          [[buffer(5)]],
    device const gb_u32* read_lengths          [[buffer(6)]],
    device SeedPiece* pieces_flat              [[buffer(7)]],
    device ReadSeedSummary* summaries          [[buffer(8)]],
    constant KernelDispatchFlags& kflags       [[buffer(9)]],
    device const MergedIndirectHeader* ind_hdr [[buffer(10)]],
    device const gb_u32* active_merged_ids     [[buffer(11)]],
    device const gb_u64* sa_s0                 [[buffer(12)]],
    device const gb_u64* sai_s0                [[buffer(13)]],
    device MergedIndirectHeader* miss_hdr      [[buffer(14)]],
    device gb_u32* active_miss_ids             [[buffer(15)]],
    device MergedIndirectHeader* rev_hdr       [[buffer(16)]],
    device gb_u32* active_rev_ids              [[buffer(17)]],
    uint tid [[thread_position_in_grid]],
    uint tid_in_tg [[thread_position_in_threadgroup]])
{
    threadgroup gb_u32 tg_memo_pu0[32][8];
    threadgroup gb_u32 tg_memo_u1[32][8];
    uint active_n  = atomic_load_explicit(&ind_hdr->active_count, memory_order_relaxed);
    bool need_cert = false;
    bool need_rev  = false;
    gb_u32 q_idx   = 0U;
    if (tid < active_n) {
        q_idx = active_merged_ids[tid];
        DirectArrayView sa_view{sa_s0};
        DirectArrayView sai_view{sai_s0 + meta.sai_u64_offset};
        device SeedPiece* seed_out = pieces_flat + gb_u64(q_idx) * gb_u64(params.max_seeds_per_read);
        bool certified = map_one_read_seeds_stage1_fwd_t<true>(
            meta, params, g1_base, sa_view, sai_view, sai_start_table,
            seq_flat, gb_u64(read_offsets[q_idx]), read_lengths[q_idx],
            (kflags.use_vec64 != 0U), seed_out, &summaries[q_idx],
            tg_memo_pu0[tid_in_tg], tg_memo_u1[tid_in_tg]);
        need_cert = !certified;
        if (need_cert) {
            if (summaries[q_idx].overflow != 0U || (summaries[q_idx].fast_pad & 0x80000000U) != 0U) {
                summaries[q_idx].fast_pad = 0U;
            } else {
                need_rev = true;
            }
        }
    }
    uint lane_val = need_cert ? 1U : 0U;
    uint lane_off = simd_prefix_exclusive_sum(lane_val);
    uint simd_tot = simd_sum(lane_val);
    uint simd_base = 0U;
    if (simd_tot > 0U) {
        if (simd_is_first()) {
            simd_base = atomic_fetch_add_explicit(&miss_hdr->active_count, simd_tot, memory_order_relaxed);
            uint tg_inc = ((simd_base + simd_tot - 1U) >> 5U) - (simd_base >> 5U) + (((simd_base & 31U) == 0U) ? 1U : 0U);
            if (tg_inc > 0U) {
                atomic_fetch_add_explicit(&miss_hdr->tg_x, tg_inc, memory_order_relaxed);
            }
        }
        simd_base = simd_broadcast_first(simd_base);
        if (need_cert) {
            active_miss_ids[simd_base + lane_off] = q_idx;
        }
    }
    uint rev_val = need_rev ? 1U : 0U;
    uint rev_off = simd_prefix_exclusive_sum(rev_val);
    uint rev_tot = simd_sum(rev_val);
    uint rev_base = 0U;
    if (rev_tot > 0U) {
        if (simd_is_first()) {
            rev_base = atomic_fetch_add_explicit(&rev_hdr->active_count, rev_tot, memory_order_relaxed);
            uint tg_inc = ((rev_base + rev_tot - 1U) >> 5U) - (rev_base >> 5U) + (((rev_base & 31U) == 0U) ? 1U : 0U);
            if (tg_inc > 0U) {
                atomic_fetch_add_explicit(&rev_hdr->tg_x, tg_inc, memory_order_relaxed);
            }
        }
        rev_base = simd_broadcast_first(rev_base);
        if (need_rev) {
            active_rev_ids[rev_base + rev_off] = q_idx;
        }
    }
}

kernel void star_mmp_stage2_rev_kernel(
    constant IndexMeta& meta                   [[buffer(0)]],
    constant SeedSearchParams& params          [[buffer(1)]],
    constant gb_u64* sai_start_table           [[buffer(2)]],
    device const gb_u8* g1_base                [[buffer(3)]],
    device const gb_u8* seq_flat               [[buffer(4)]],
    device const gb_u32* read_offsets          [[buffer(5)]],
    device const gb_u32* read_lengths          [[buffer(6)]],
    device SeedPiece* pieces_flat              [[buffer(7)]],
    device ReadSeedSummary* summaries          [[buffer(8)]],
    constant KernelDispatchFlags& kflags       [[buffer(9)]],
    device const MergedIndirectHeader* ind_hdr [[buffer(10)]],
    device const gb_u32* active_miss_ids       [[buffer(11)]],
    device const gb_u64* sa_s0                 [[buffer(12)]],
    device const gb_u64* sai_s0                [[buffer(13)]],
    uint tid [[thread_position_in_grid]],
    uint tid_in_tg [[thread_position_in_threadgroup]])
{
    threadgroup gb_u32 tg_memo_pu0[32][8];
    threadgroup gb_u32 tg_memo_u1[32][8];
    uint active_n = atomic_load_explicit(&ind_hdr->active_count, memory_order_relaxed);
    if (tid >= active_n) return;
    gb_u32 r_idx = active_miss_ids[tid];

    DirectArrayView sa_view{sa_s0};
    DirectArrayView sai_view{sai_s0 + meta.sai_u64_offset};
    device SeedPiece* seed_out = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
    if (kSeMode == 2) {
        map_one_read_seeds_stage2_rev_t<true, 8U>(
            meta, params, g1_base, sa_view, sai_view, sai_start_table,
            seq_flat, gb_u64(read_offsets[r_idx]), read_lengths[r_idx],
            (kflags.use_vec64 != 0U), seed_out, &summaries[r_idx],
            tg_memo_pu0[tid_in_tg], tg_memo_u1[tid_in_tg]);
    } else {
        map_one_read_seeds_stage2_rev_t<false, 8U>(
            meta, params, g1_base, sa_view, sai_view, sai_start_table,
            seq_flat, gb_u64(read_offsets[r_idx]), read_lengths[r_idx],
            (kflags.use_vec64 != 0U), seed_out, &summaries[r_idx],
            tg_memo_pu0[tid_in_tg], tg_memo_u1[tid_in_tg]);
    }
}

kernel void star_mmp_direct_kernel(
    constant IndexMeta& meta               [[buffer(0)]],
    constant SeedSearchParams& params      [[buffer(1)]],
    constant gb_u64* sai_start_table       [[buffer(2)]],
    device const gb_u8* g1_base            [[buffer(3)]],
    device const gb_u8* seq_flat           [[buffer(4)]],
    device const gb_u32* read_offsets      [[buffer(5)]],
    device const gb_u32* read_lengths      [[buffer(6)]],
    device SeedPiece* pieces_flat          [[buffer(7)]],
    device ReadSeedSummary* summaries      [[buffer(8)]],
    constant KernelDispatchFlags& kflags   [[buffer(9)]],
    device const gb_u32* read_perm         [[buffer(10)]],
    device const gb_u64* sa_s0             [[buffer(11)]],
    device const gb_u64* sai_s0            [[buffer(12)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= kflags.batch_read_count) return;
    gb_u32 raw_idx = kflags.batch_read_offset + tid;
    gb_u32 r_idx   = (kflags.use_perm != 0U) ? read_perm[raw_idx] : raw_idx;

    DirectArrayView sa_view{sa_s0};
    DirectArrayView sai_view{sai_s0 + meta.sai_u64_offset};
    device SeedPiece* seed_out = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

    ReadSeedSummary sum;
    map_one_read_seeds_ex_t(
        meta, params, g1_base, sa_view, sai_view, sai_start_table,
        seq_flat, gb_u64(read_offsets[r_idx]), read_lengths[r_idx],
        (kflags.use_vec64 != 0U), nullptr, seed_out, sum, false, nullptr);
    summaries[r_idx] = sum;
}

kernel void star_mmp_certify_contig_kernel(
    constant IndexMeta& meta               [[buffer(0)]],
    constant SeedSearchParams& params      [[buffer(1)]],
    device const gb_u8* g1_base            [[buffer(2)]],
    device const gb_u8* seq_flat           [[buffer(3)]],
    device const gb_u32* read_offsets      [[buffer(4)]],
    device const gb_u32* read_lengths      [[buffer(5)]],
    device const SeedPiece* pieces_flat    [[buffer(6)]],
    device ReadSeedSummary* summaries      [[buffer(7)]],
    constant KernelDispatchFlags& kflags   [[buffer(8)]],
    device const gb_u64* sa_s0             [[buffer(9)]],
    device const SjdbEntry* sj_table       [[buffer(10)]],
    uint tid [[thread_position_in_grid]],
    uint tid_in_tg [[thread_position_in_threadgroup]])
{
    threadgroup gb_u64 tg_out_cov[64][5];
    if (tid >= kflags.batch_read_count) return;
    gb_u32 r_idx = kflags.batch_read_offset + tid;
    device ReadSeedSummary& sum = summaries[r_idx];
    if (sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U || sum.fast_ok != 0U) return;

    gb_u32 l_packed = read_lengths[r_idx];
    gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0     = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;

    DirectArrayView sa_view{sa_s0};
    device const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
    try_certify_fast_contig_t_ex(
        meta, sa_view, g1_base, (meta.sjdb_n > 0U ? sj_table : nullptr),
        seq_flat, gb_u64(read_offsets[r_idx]),
        l_read, l_m0, (kflags.use_vec64 != 0U), seed_in, &sum, tg_out_cov[tid_in_tg]);
}

kernel void star_mmp_compact_rescue_kernel(
    device ReadSeedSummary* summaries       [[buffer(0)]],
    constant KernelDispatchFlags& kflags    [[buffer(1)]],
    device MergedIndirectHeader* rescue_hdr [[buffer(2)]],
    device gb_u32* active_rescue_ids        [[buffer(3)]],
    device MergedIndirectHeader* hina_hdr   [[buffer(4)]],
    device gb_u32* active_hina_ids          [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= kflags.batch_read_count) return;
    gb_u32 r_idx = kflags.batch_read_offset + tid;
    ReadSeedSummary sum = summaries[r_idx];
    bool is_zero_ow = (sum.fast_pad == 14U);
    if (sum.fast_ok == 0U && sum.overflow == 0U && sum.n_p > 0U && sum.n_p <= 64U &&
        (is_zero_ow || sum.fast_pad == 2U || sum.fast_pad == 13U)) {
        gb_u64 na_lim   = is_zero_ow ? 2048ULL : 4096ULL;
        gb_u64 hina_lim = 131072ULL;
        if (sum.n_a <= na_lim) {
            uint dst = atomic_fetch_add_explicit(&rescue_hdr->active_count, 1U, memory_order_relaxed);
            active_rescue_ids[dst] = r_idx;
            atomic_fetch_add_explicit(&rescue_hdr->tg_x, 1U, memory_order_relaxed);
        } else {
            summaries[r_idx].fast_pad = is_zero_ow ? 28U : ((sum.fast_pad == 13U) ? 27U : 16U);
            if (sum.n_a <= hina_lim) {
                uint dst = atomic_fetch_add_explicit(&hina_hdr->active_count, 1U, memory_order_relaxed);
                if (dst < kHiNaMaxStates) {
                    active_hina_ids[dst] = r_idx;
                    atomic_fetch_add_explicit(&hina_hdr->tg_x, 1U, memory_order_relaxed);
                }
            }
        }
    }
}

static inline gb_u32 g_pen_u64(gb_u64 span) {
    if (span < 4ULL) return 0U;
    gb_u32 s32 = (span > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : gb_u32(span);
    return (33U - clz(s32)) >> 2U;
}

static inline bool is_sjdb_annotated(device const SjdbEntry* sj_table, gb_u32 sjdb_n, gb_u32 overhang, gb_u64 don_end, gb_u64 acc_start) {
    if (sj_table == nullptr || sjdb_n == 0U || don_end < gb_u64(overhang)) return false;
    gb_u64 d_key = don_end - gb_u64(overhang);
    gb_u32 lo = 0U, hi = sjdb_n;
    while (lo < hi) {
        gb_u32 mid = lo + ((hi - lo) >> 1U);
        gb_u64 dm = sj_table[mid].d_start;
        if (dm < d_key || (dm == d_key && sj_table[mid].a_start < acc_start)) {
            lo = mid + 1U;
        } else {
            hi = mid;
        }
    }
    return (lo < sjdb_n && sj_table[lo].d_start == d_key && sj_table[lo].a_start == acc_start);
}

// Stage-3 32-Lane SIMDgroup-Cooperative Multi-Window Rescue Verifier (100% 0-DIFF):
// Dispatched indirectly ONLY on fast_pad==2|13 reads (zero impact on direct/certify).
// All 32 lanes cooperatively scan 100% of SA entries (up to nrep=10,000) coalesced at 400 GB/s,
// eliminating hi_rep_seen and proving all outside anchor windows (up to 64) are strictly single-mate or absent!
kernel void star_mmp_rescue_simd_kernel(
    constant IndexMeta& meta                     [[buffer(0)]],
    constant SeedSearchParams& params            [[buffer(1)]],
    device const gb_u8* g1_base                  [[buffer(2)]],
    device const gb_u8* seq_flat                 [[buffer(3)]],
    device const gb_u32* read_offsets            [[buffer(4)]],
    device const gb_u32* read_lengths            [[buffer(5)]],
    device const SeedPiece* pieces_flat          [[buffer(6)]],
    device ReadSeedSummary* summaries            [[buffer(7)]],
    constant KernelDispatchFlags& kflags         [[buffer(8)]],
    device const MergedIndirectHeader* res_hdr   [[buffer(9)]],
    device const gb_u32* active_rescue_ids       [[buffer(10)]],
    device const gb_u64* sa_s0                   [[buffer(11)]],
    device const SjdbEntry* sj_table             [[buffer(12)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]])
{
    threadgroup gb_u32      tg_in_g[1][48];
    threadgroup gb_u32      tg_in_pack[1][48];
    threadgroup gb_u32      tg_out_g[1][96];   // Phase 2a: raw[0..95]; Phase 2b: uniq[0..63], [64..71]=se_tail, [72..75]=ow_req; Phase 3a: cand/spur
    threadgroup gb_u32      tg_out_pk[1][96];  // Phase 2a: out_pk(bit20=pst); Phase 2b: [0..63]=ow_m4[2][32]; Phase 4: [0..63]=ow_ub[64]
    threadgroup atomic_uint tg_ow_cnt[1][64];  // bits 0..7=c0, 8..15=c1, bit 16=ws
    threadgroup atomic_uint tg_ow_hitg[1][64][4]; // SE: 4 diags; PE: 2 diags/mate -> tgMem 2496B (12 TGs/core!)
    threadgroup atomic_uint tg_cnts[1][4]; // 0=n_in, 1=raw_ow, 2=flags(bit0=in_ovf,bit1=ow_ovf,bit2=bad), 3=n_ow_uniq
    threadgroup atomic_uint tg_out_cov[1][10]; // 320-bit bitmask of read bases covered by outside-window seeds
    threadgroup atomic_uint tg_ow_ps[40];      // e37p73t: 8-bp binned prefix/suffix OW score upper bound (160B)
    threadgroup gb_u32*     tg_se_tail = &tg_out_g[0][64];
    threadgroup gb_u32*     tg_ow_req  = &tg_out_g[0][72];
    threadgroup gb_u32*     tg_se_out  = &tg_out_g[0][76];

    const uint simd_id  = 0U;
    const uint lane     = lid & 31U;
    const uint rescue_n = atomic_load_explicit(&res_hdr->active_count, memory_order_relaxed);
    const uint r_pos    = tgid;
    if (r_pos >= rescue_n) return;

    const gb_u32 r_idx    = active_rescue_ids[r_pos];
    device ReadSeedSummary& sum = summaries[r_idx];
    const gb_u32 l_packed = read_lengths[r_idx];
    const gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0           = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;
    if (kSeMode == 1 && l_m0 >= l_read) return;
    const bool is_se      = (kSeMode == 2) ? true : ((kSeMode == 1) ? false : (l_m0 >= l_read));
    if (!is_se && (l_read <= l_m0 + 1U || l_m0 < 16U || (l_read - l_m0 - 1U) < 16U)) return;
    if (is_se && l_read < 16U) return;
    const gb_u32 l_m1     = is_se ? 0U : (l_read - l_m0 - 1U);
    const gb_u64 read_off = gb_u64(read_offsets[r_idx]);
    const gb_u64 sj_lim   = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    if (sj_lim >= 0xFFFFFFF0ULL) return;
    const bool vec64_en   = (kflags.use_vec64 != 0U);
    DirectArrayView sa_view{sa_s0};
    device const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

    auto resolve_raw = [&](gb_u64 raw_sa, gb_u32 aDir, gb_u64 aLen, gb_u64 aR,
                           thread gb_u32& out_str, thread gb_u64& out_r, thread gb_u64& out_g) -> bool {
        gb_u64 a1   = raw_sa;
        gb_u32 aStr = gb_u32(a1 >> meta.g_strand_bit);
        a1 &= meta.g_strand_mask;
        if (aLen + aR > gb_u64(l_read)) return false;
        if (aDir == 1U && aStr == 0U) {
            aStr = 1U; aR = gb_u64(l_read) - (aLen + aR);
        } else if (aDir == 0U && aStr == 1U) {
            aR = gb_u64(l_read) - (aLen + aR);
            if (meta.n_genome < aLen + a1) return false;
            a1 = meta.n_genome - (aLen + a1);
        } else if (aDir == 1U && aStr == 1U) {
            aStr = 0U;
            if (meta.n_genome < aLen + a1) return false;
            a1 = meta.n_genome - (aLen + a1);
        }
        out_str = aStr; out_r = aR; out_g = a1;
        return true;
    };

    // Phase 1 (Lane 0): Anchor-first main window discovery + init threadgroup counters
    gb_u32 l0_has_str = 0U;
    gb_u32 l0_s0_str  = 0U;
    gb_u64 l0_anchor  = 0ULL;
    auto mark_ow_cov = [&](gb_u32 r0, gb_u32 r1) {
        if (r0 >= 320U || r1 <= r0) return;
        if (r1 > 320U) r1 = 320U;
        gb_u32 w0 = r0 >> 5U, w1 = (r1 - 1U) >> 5U;
        for (gb_u32 w = w0; w <= w1; ++w) {
            gb_u32 lo = (w == w0) ? (r0 & 31U) : 0U;
            gb_u32 hi = (w == w1) ? (((r1 - 1U) & 31U) + 1U) : 32U;
            gb_u32 len = hi - lo;
            gb_u32 m = (len >= 32U) ? 0xFFFFFFFFU : (((1U << len) - 1U) << lo);
            atomic_fetch_or_explicit(&tg_out_cov[simd_id][w], m, memory_order_relaxed);
        }
    };
    if (lane < 10U) atomic_store_explicit(&tg_out_cov[simd_id][lane], 0U, memory_order_relaxed);
    if (lane == 0U) {
        for (gb_u32 c = 0U; c < 4U; ++c) atomic_store_explicit(&tg_cnts[simd_id][c], 0U, memory_order_relaxed);
        gb_u32 best_u = 0U;
        if (sum.uniq_lmax >= 20ULL && sum.uniq_lmax_ind < gb_u64(sum.n_p)) {
            SeedPiece sp = seed_in[sum.uniq_lmax_ind];
            if (sp.n_rep() == 1ULL && sp.length >= 20U) {
                gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (resolve_raw(raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) {
                    if (pg < sj_lim) {
                        best_u = sp.length; l0_s0_str = pst; l0_anchor = pg; l0_has_str = 1U;
                    } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                        gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                        divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                            best_u = sp.length; l0_s0_str = pst; l0_anchor = sj_table[isj].d_start + sj1; l0_has_str = 1U;
                        }
                    }
                }
            }
        }
        if (l0_has_str == 0U) {
            for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                SeedPiece sp = seed_in[p];
                gb_u64 nrep = sp.n_rep();
                if (nrep == 0ULL || nrep > 256ULL || sp.length < 20U || sp.length <= best_u) continue;
                gb_u32 eff_cnt = 0U, cand_str = 0U; gb_u64 cand_g = 0ULL;
                for (gb_u64 k = 0ULL; k < nrep; ++k) {
                    gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw(raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) { eff_cnt = 2U; break; }
                    if (pg < sj_lim) {
                        if (++eff_cnt > 1U) break;
                        cand_str = pst; cand_g = pg;
                    } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                        gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                        divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                            if (++eff_cnt > 1U) break;
                            cand_str = pst; cand_g = sj_table[isj].d_start + sj1;
                        }
                    }
                }
                if (eff_cnt == 1U) {
                    best_u = sp.length; l0_s0_str = cand_str; l0_anchor = cand_g; l0_has_str = 1U;
                    if (best_u >= 25U) break;
                }
            }
        }
        if (l0_has_str == 0U && !is_se) {
            gb_u32 p0_best = 0xFFFFFFFFU, p1_best = 0xFFFFFFFFU;
            gb_u32 l0_best = 15U, l1_best = 15U;
            for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                SeedPiece sp = seed_in[p];
                gb_u64 nr = sp.n_rep();
                if (nr < 2ULL || nr > 8ULL) continue;
                gb_u32 fg = sp.i_frag();
                if (fg == 0U && sp.length > l0_best) { l0_best = sp.length; p0_best = p; }
                else if (fg == 1U && sp.length > l1_best) { l1_best = sp.length; p1_best = p; }
            }
            if (p0_best != 0xFFFFFFFFU && p1_best != 0xFFFFFFFFU) {
                gb_u32 g0a[8]; gb_u8 s0_mask = 0U;
                gb_u32 c0 = 0U;
                SeedPiece sp0 = seed_in[p0_best];
                for (gb_u64 k = 0ULL; k < sp0.n_rep() && c0 < 8U; ++k) {
                    gb_u64 raw = packed_read_any(sa_view, sp0.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw(raw, sp0.dir(), sp0.length, sp0.r_start, pst, pr, pg)) continue;
                    gb_u64 g_val = 0ULL; bool ok_g = false;
                    if (pg < sj_lim) { g_val = pg; ok_g = true; }
                    else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                        gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                        divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp0.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                            g_val = sj_table[isj].d_start + sj1; ok_g = true;
                        }
                    }
                    if (ok_g && g_val < 0xFFFFFFFFULL) {
                        if (pst != 0U) s0_mask |= gb_u8(1U << c0);
                        g0a[c0++] = gb_u32(g_val);
                    }
                }
                gb_u32 pairs = 0U; gb_u32 bs = 0U; gb_u64 bg = 0ULL;
                SeedPiece sp1 = seed_in[p1_best];
                for (gb_u64 k = 0ULL; k < sp1.n_rep(); ++k) {
                    gb_u64 raw = packed_read_any(sa_view, sp1.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw(raw, sp1.dir(), sp1.length, sp1.r_start, pst, pr, pg)) continue;
                    gb_u64 g1 = 0ULL; bool ok_g = false;
                    if (pg < sj_lim) { g1 = pg; ok_g = true; }
                    else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                        gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                        divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp1.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                            g1 = sj_table[isj].d_start + sj1; ok_g = true;
                        }
                    }
                    if (!ok_g) continue;
                    for (gb_u32 i = 0U; i < c0; ++i) {
                        gb_u32 s0i = gb_u32((s0_mask >> i) & 1U);
                        gb_u64 g0i = gb_u64(g0a[i]);
                        if (s0i == pst && g0i + 580000ULL >= g1 && g1 + 580000ULL >= g0i) {
                            ++pairs; bs = s0i; bg = g0i;
                        }
                    }
                }
                if (pairs == 1U) { l0_s0_str = bs; l0_anchor = bg; l0_has_str = 1U; }
            }
        }
    }
    auto bcast_u64 = [](gb_u64 v) -> gb_u64 {
        gb_u32 lo = simd_broadcast(gb_u32(v & 0xFFFFFFFFULL), 0U);
        gb_u32 hi = simd_broadcast(gb_u32(v >> 32ULL), 0U);
        return gb_u64(lo) | (gb_u64(hi) << 32ULL);
    };
    const gb_u32 has_str  = simd_broadcast(l0_has_str, 0U);
    if (has_str == 0U) return;
    gb_u32 l0_asym_h = 2U;
    if (lane == 0U && !is_se) {
        gb_u64 na_m0 = 0ULL, na_m1 = 0ULL;
        gb_u32 hr_m = 0U;
        for (gb_u32 p = 0U; p < sum.n_p; ++p) {
            SeedPiece sp = seed_in[p];
            gb_u64 nr = sp.n_rep();
            gb_u32 fg = sp.i_frag() & 1U;
            if (fg == 0U) na_m0 += nr; else na_m1 += nr;
            if (nr > 50ULL) hr_m |= (1U << fg);
        }
        if (hr_m == 1U) l0_asym_h = 0U;
        else if (hr_m == 2U) l0_asym_h = 1U;
        else if (hr_m == 0U && sum.n_a > 96ULL) l0_asym_h = (na_m0 >= na_m1) ? 0U : 1U;
    }
    const gb_u32 s0_str   = simd_broadcast(l0_s0_str, 0U);
    const gb_u64 anchor_g = bcast_u64(l0_anchor);
    const gb_u32 asym_h   = simd_broadcast(l0_asym_h, 0U);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2a (All 32 lanes): Cooperative scan of ALL nrep <= 50 anchor seeds
    for (gb_u32 p = 0U; p < sum.n_p; ++p) {
        SeedPiece sp = seed_in[p];
        gb_u64 nrep  = sp.n_rep();
        gb_u32 pfrag = sp.i_frag();
        if (nrep == 0ULL) continue;
        if (nrep > 50ULL) {
            if (lane == 0U) {
                atomic_fetch_or_explicit(&tg_cnts[simd_id][3], 1U << (pfrag & 1U), memory_order_relaxed);
                if (asym_h != 2U && (pfrag & 1U) == asym_h) mark_ow_cov(gb_u32(sp.r_start), gb_u32(sp.r_start + sp.length));
            }
            continue;
        }
        gb_u64 plen  = sp.length;
        gb_u32 pdir  = sp.dir();
        gb_u64 pr0   = sp.r_start;
        if (is_se && pfrag != 0U) {
            if (lane == 0U) atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 4U, memory_order_relaxed);
            continue;
        }
        for (gb_u64 k = gb_u64(lane); k < nrep; k += 32ULL) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw(raw_sa, pdir, plen, pr0, pst, pr, pg)) {
                atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 4U, memory_order_relaxed);
                continue;
            }
            if (pg < sj_lim) {
                bool in_win = (pst == s0_str) && (pg + 917504ULL >= anchor_g) && (pg <= anchor_g + 917504ULL);
                if (in_win) {
                    uint sl = atomic_fetch_add_explicit(&tg_cnts[simd_id][0], 1U, memory_order_relaxed);
                    if (sl < 48U) {
                        tg_in_g[simd_id][sl]    = gb_u32(pg);
                        tg_in_pack[simd_id][sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | ((pfrag & 1U) << 18U);
                    } else {
                        atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 1U, memory_order_relaxed);
                    }
                } else {
                    gb_u32 fg_b = pfrag & 1U;
                    atomic_fetch_or_explicit(&tg_cnts[simd_id][3], 1U << fg_b, memory_order_relaxed);
                    mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
                    if (asym_h == 2U || fg_b != asym_h) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[simd_id][1], 1U, memory_order_relaxed);
                        if (sl < 96U) {
                            tg_out_g[simd_id][sl]    = gb_u32(pg);
                            tg_out_pk[simd_id][sl]   = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | (fg_b << 18U) | ((pst & 1U) << 20U);
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 2U, memory_order_relaxed);
                        }
                    }
                }
            } else {
                if (meta.sjdb_length == 0U || meta.sjdb_n == 0U) {
                    atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 4U, memory_order_relaxed);
                    continue;
                }
                gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) continue;
                if (isj >= meta.sjdb_n) { atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 4U, memory_order_relaxed); continue; }
                SjdbEntry sje = sj_table[isj];
                bool in_win = (pst == s0_str) && (((sje.d_start + 917504ULL >= anchor_g) && (sje.d_start <= anchor_g + 917504ULL)) || ((sje.a_start + 917504ULL >= anchor_g) && (sje.a_start <= anchor_g + 917504ULL)));
                if (in_win) {
                    uint sl = atomic_fetch_add_explicit(&tg_cnts[simd_id][0], 1U, memory_order_relaxed);
                    if (sl < 48U) {
                        tg_in_g[simd_id][sl]    = isj;
                        tg_in_pack[simd_id][sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) |
                                                  ((pfrag & 1U) << 18U) | (1U << 19U) | ((gb_u32(sj1) & 0x3FFU) << 20U);
                    } else {
                        atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 1U, memory_order_relaxed);
                    }
                } else {
                    gb_u32 fg_b = pfrag & 1U;
                    atomic_fetch_or_explicit(&tg_cnts[simd_id][3], 1U << fg_b, memory_order_relaxed);
                    mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
                    if (asym_h == 2U || fg_b != asym_h) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[simd_id][1], 2U, memory_order_relaxed);
                        if (sl + 1U < 96U) {
                            gb_u32 len_d = gb_u32(meta.sjdb_overhang) - gb_u32(sj1);
                            gb_u32 pr_a  = gb_u32(pr) + len_d;
                            gb_u32 sj_pk_d = (gb_u32(pr) & 0x1FFU) | ((len_d & 0x1FFU) << 9U) | (fg_b << 18U) | ((pst & 1U) << 20U);
                            gb_u32 sj_pk_a = (pr_a & 0x1FFU) | (((gb_u32(plen) - len_d) & 0x1FFU) << 9U) | (fg_b << 18U) | ((pst & 1U) << 20U);
                            tg_out_g[simd_id][sl]         = gb_u32(sje.d_start + sj1);
                            tg_out_pk[simd_id][sl]        = sj_pk_d;
                            tg_out_g[simd_id][sl + 1U]    = gb_u32(sje.a_start);
                            tg_out_pk[simd_id][sl + 1U]   = sj_pk_a;
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 2U, memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Lane 0 deduplicates outside anchor windows & initializes per-mate hit counts + 1st hit
    gb_u32 l0_ok2b   = 0U;
    gb_u32 l0_now    = 0U;
    gb_u32 l0_sm_ub  = 0U;
    gb_u64 l0_min0 = ~0ULL, l0_max0 = 0ULL, l0_min1 = ~0ULL, l0_max1 = 0ULL;
    gb_u64 l0_mask0 = 0ULL, l0_mask1 = 0ULL;
    const gb_u32 fl = atomic_load_explicit(&tg_cnts[simd_id][2], memory_order_relaxed);
    const gb_u32 ow_mmask = atomic_load_explicit(&tg_cnts[simd_id][3], memory_order_relaxed);
    const bool single_mate_ow = (!is_se && (ow_mmask == 1U || ow_mmask == 2U));
    const gb_u32 fl_chk = single_mate_ow ? (fl & 5U) : (fl & 7U);
    if (fl_chk != 0U) {
        if (lane == 0U) summaries[r_idx].fast_pad = (fl & 1U) ? 17U : ((fl & 2U) ? 18U : 19U);
    } else if (single_mate_ow) {
        if (lane == 0U) {
            l0_ok2b = 1U; l0_now = 0U;
            l0_sm_ub = ((ow_mmask == 1U) ? l_m0 : l_m1) + 16U;
        }
    } else {
        const gb_u32 raw_ow = atomic_load_explicit(&tg_cnts[simd_id][1], memory_order_relaxed);
        gb_u32 nu = 0U;
        bool ok_ow = true;
        gb_u32 ow_rej = 0U;
        for (gb_u32 i = 0U; i < raw_ow; ++i) {
            gb_u64 wg   = gb_u64(tg_out_g[simd_id][i]);
            gb_u32 wpk  = tg_out_pk[simd_id][i];
            gb_u32 ws   = (wpk >> 20U) & 1U;
            gb_u32 wf   = (wpk >> 18U) & 1U;
            gb_u64 pr_h = gb_u64(wpk & 0x1FFU);
            bool   is_sj_h    = ((wpk >> 19U) & 1U) != 0U;
            bool   valid_diag = (!is_sj_h) && (wg >= pr_h);
            gb_u32 diag_g     = valid_diag ? gb_u32(wg - pr_h) : 0U;
            bool h0 = (lane < nu) &&
                      (((atomic_load_explicit(&tg_ow_cnt[simd_id][lane], memory_order_relaxed) >> 16U) & 1U) == ws) &&
                      (wg + 1000000ULL >= gb_u64(tg_out_g[simd_id][lane])) && (wg <= gb_u64(tg_out_g[simd_id][lane]) + 1000000ULL);
            gb_u32 w1 = lane + 32U;
            bool h1 = (w1 < nu) &&
                      (((atomic_load_explicit(&tg_ow_cnt[simd_id][w1], memory_order_relaxed) >> 16U) & 1U) == ws) &&
                      (wg + 1000000ULL >= gb_u64(tg_out_g[simd_id][w1])) && (wg <= gb_u64(tg_out_g[simd_id][w1]) + 1000000ULL);
            gb_u32 mw = simd_min(min(h0 ? lane : 64U, h1 ? w1 : 64U));
            if (mw < 64U) {
                if (lane == 0U) {
                    gb_u32 cpack = atomic_load_explicit(&tg_ow_cnt[simd_id][mw], memory_order_relaxed);
                    gb_u32 csh   = is_se ? 0U : (wf << 3U);
                    gb_u32 cur_c = (cpack >> csh) & 0xFFU;
                    if (is_se) {
                        gb_u32 ws_hi = cpack & 0x10000U;
                        if (!valid_diag) {
                            atomic_store_explicit(&tg_ow_cnt[simd_id][mw], ws_hi | 5U, memory_order_relaxed);
                        } else if (cur_c < 5U) {
                            bool dup_d = false;
                            for (gb_u32 k = 0U; k < cur_c && k < 4U; ++k) {
                                if (atomic_load_explicit(&tg_ow_hitg[simd_id][mw][k], memory_order_relaxed) == diag_g) { dup_d = true; break; }
                            }
                            if (!dup_d) {
                                if (cur_c < 4U) {
                                    atomic_store_explicit(&tg_ow_hitg[simd_id][mw][cur_c], diag_g, memory_order_relaxed);
                                    atomic_store_explicit(&tg_ow_cnt[simd_id][mw], ws_hi | (cur_c + 1U), memory_order_relaxed);
                                } else {
                                    atomic_store_explicit(&tg_ow_cnt[simd_id][mw], ws_hi | 5U, memory_order_relaxed);
                                }
                            }
                        }
                    } else {
                        gb_u32 base = wf << 1U;
                        gb_u32 other_mask = ~(0xFFU << csh);
                        if (!valid_diag) {
                            atomic_store_explicit(&tg_ow_cnt[simd_id][mw], (cpack & other_mask) | (3U << csh), memory_order_relaxed);
                        } else if (cur_c < 3U) {
                            bool dup_d = false;
                            for (gb_u32 k = 0U; k < cur_c && k < 2U; ++k) {
                                if (atomic_load_explicit(&tg_ow_hitg[simd_id][mw][base + k], memory_order_relaxed) == diag_g) { dup_d = true; break; }
                            }
                            if (!dup_d) {
                                if (cur_c < 2U) {
                                    atomic_store_explicit(&tg_ow_hitg[simd_id][mw][base + cur_c], diag_g, memory_order_relaxed);
                                    atomic_store_explicit(&tg_ow_cnt[simd_id][mw], (cpack & other_mask) | ((cur_c + 1U) << csh), memory_order_relaxed);
                                } else {
                                    atomic_store_explicit(&tg_ow_cnt[simd_id][mw], (cpack & other_mask) | (3U << csh), memory_order_relaxed);
                                }
                            }
                        }
                    }
                }
            } else {
                if (nu < 64U) {
                    if (lane == 0U) {
                        tg_out_g[simd_id][nu] = gb_u32(wg);
                        gb_u32 bad_c = is_se ? 5U : 3U;
                        gb_u32 c0i = (is_se || wf == 0U) ? (valid_diag ? 1U : bad_c) : 0U;
                        gb_u32 c1i = (!is_se && wf == 1U) ? (valid_diag ? 1U : bad_c) : 0U;
                        atomic_store_explicit(&tg_ow_cnt[simd_id][nu], c0i | (c1i << 8U) | (ws << 16U), memory_order_relaxed);
                    }
                    if (lane < 4U) {
                        gb_u32 target_slot = is_se ? 0U : (wf << 1U);
                        atomic_store_explicit(&tg_ow_hitg[simd_id][nu][lane], (valid_diag && lane == target_slot) ? diag_g : ~0U, memory_order_relaxed);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    ++nu;
                } else {
                    ok_ow = false; ow_rej = 20U;
                    break;
                }
            }
        }
        if (lane == 0U) {
            if (ok_ow) {
                for (gb_u32 w = 0U; w < nu; ++w) {
                    gb_u32 cpack = atomic_load_explicit(&tg_ow_cnt[simd_id][w], memory_order_relaxed);
                    gb_u32 c0 = cpack & 0xFFU;
                    gb_u32 c1 = (cpack >> 8U) & 0xFFU;
                    if (!is_se && c0 >= 3U && c1 >= 3U) { ok_ow = false; ow_rej = 21U; break; }
                    if (is_se && c0 >= 5U) { ok_ow = false; ow_rej = 21U; break; }
                    gb_u32 ws_w = (cpack >> 16U) & 1U;
                    gb_u64 wg = tg_out_g[simd_id][w];
                    gb_u32 b_lo = gb_u32(((wg > 1000000ULL) ? (wg - 1000000ULL) : 0ULL) >> 26U);
                    gb_u32 b_hi = gb_u32((wg + 1000000ULL) >> 26U);
                    gb_u64 bbits = ((b_lo < 64U) ? (1ULL << b_lo) : 0ULL) | ((b_hi < 64U) ? (1ULL << b_hi) : 0ULL);
                    if (ws_w == 0U) {
                        if (wg < l0_min0) l0_min0 = wg;
                        if (wg > l0_max0) l0_max0 = wg;
                        l0_mask0 |= bbits;
                    } else {
                        if (wg < l0_min1) l0_min1 = wg;
                        if (wg > l0_max1) l0_max1 = wg;
                        l0_mask1 |= bbits;
                    }
                }
            }
            if (ok_ow && nu <= 64U) {
                l0_ok2b = 1U; l0_now = nu;
                if (asym_h != 2U && ((ow_mmask & (1U << asym_h)) != 0U)) {
                    l0_sm_ub = ((asym_h == 0U) ? l_m0 : l_m1) + 16U;
                }
            }
            else { summaries[r_idx].fast_pad = (ow_rej != 0U) ? ow_rej : 20U; }
        }
    }
    const gb_u32 ok2b    = simd_broadcast(l0_ok2b, 0U);
    if (ok2b == 0U) return;
    const gb_u32 n_ow    = simd_broadcast(l0_now, 0U);
    const gb_u32 sm_ow_ub = simd_broadcast(l0_sm_ub, 0U);
    const gb_u64 min_ow0 = bcast_u64(l0_min0);
    const gb_u64 max_ow0 = bcast_u64(l0_max0);
    const gb_u64 min_ow1 = bcast_u64(l0_min1);
    const gb_u64 max_ow1 = bcast_u64(l0_max1);
    const gb_u64 ow_mask0 = bcast_u64(l0_mask0);
    const gb_u64 ow_mask1 = bcast_u64(l0_mask1);
    if (n_ow > 0U) {
        tg_out_pk[simd_id][lane] = 0U;
        tg_out_pk[simd_id][32U + lane] = 0U;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0U) {
            for (gb_u32 w = 0U; w < n_ow; ++w) {
                gb_u64 wg = tg_out_g[simd_id][w];
                gb_u32 ws_w = (atomic_load_explicit(&tg_ow_cnt[simd_id][w], memory_order_relaxed) >> 16U) & 1U;
                gb_u32 b_lo = gb_u32(((wg > 1000000ULL) ? (wg - 1000000ULL) : 0ULL) >> 22U);
                gb_u32 b_hi = gb_u32((wg + 1000000ULL) >> 22U);
                if (b_lo < 1024U) tg_out_pk[simd_id][(ws_w << 5U) | (b_lo >> 5U)] |= (1U << (b_lo & 31U));
                if (b_hi < 1024U) tg_out_pk[simd_id][(ws_w << 5U) | (b_hi >> 5U)] |= (1U << (b_hi & 31U));
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2b (All 32 lanes): 100% coalesced scan of ALL nrep > 50 seeds with n_ow==0 hoist & dead-window early-exit!
    if (n_ow == 0U) {
        for (gb_u32 p = 0U; p < sum.n_p; ++p) {
            if ((atomic_load_explicit(&tg_cnts[simd_id][2], memory_order_relaxed) & 15U) != 0U) break;
            SeedPiece sp = seed_in[p];
            gb_u64 nrep  = sp.n_rep();
            if (nrep <= 50ULL) continue;
            gb_u64 plen  = sp.length;
            gb_u32 pdir  = sp.dir();
            gb_u32 pfrag = sp.i_frag();
            gb_u64 pr0   = sp.r_start;
            gb_u32 f_idx = pfrag & 1U;
            if (plen + pr0 > gb_u64(l_read) || meta.n_genome < plen) {
                if (lane == 0U) atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 4U, memory_order_relaxed);
                break;
            }
            const gb_u64 pr         = (s0_str != 0U) ? (gb_u64(l_read) - (plen + pr0)) : pr0;
            const gb_u64 ngen_m_len = meta.n_genome - plen;
            const gb_u32 want_raw_s = s0_str ^ pdir;
            auto proc_sa_in = [&](gb_u64 raw_sa) {
                gb_u32 raw_str = gb_u32(raw_sa >> meta.g_strand_bit);
                if (raw_str != want_raw_s) return;
                gb_u64 pg = raw_sa & meta.g_strand_mask;
                if (raw_str != 0U) {
                    if (pg > ngen_m_len) {
                        atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 4U, memory_order_relaxed);
                        return;
                    }
                    pg = ngen_m_len - pg;
                }
                if (pg < sj_lim) {
                    if ((pg + 917504ULL >= anchor_g) && (pg <= anchor_g + 917504ULL)) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[simd_id][0], 1U, memory_order_relaxed);
                        if (sl < 48U) {
                            tg_in_g[simd_id][sl]    = gb_u32(pg);
                            tg_in_pack[simd_id][sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | (f_idx << 18U);
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 1U, memory_order_relaxed);
                        }
                    }
                } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                    gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                    divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                    if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) return;
                    if (isj >= meta.sjdb_n) return;
                    SjdbEntry sje = sj_table[isj];
                    if (((sje.d_start + 917504ULL >= anchor_g) && (sje.d_start <= anchor_g + 917504ULL)) || ((sje.a_start + 917504ULL >= anchor_g) && (sje.a_start <= anchor_g + 917504ULL))) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[simd_id][0], 1U, memory_order_relaxed);
                        if (sl < 48U) {
                            tg_in_g[simd_id][sl]    = isj;
                            tg_in_pack[simd_id][sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) |
                                                      (f_idx << 18U) | (1U << 19U) | ((gb_u32(sj1) & 0x3FFU) << 20U);
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 1U, memory_order_relaxed);
                        }
                    }
                }
            };
            gb_u64 k = gb_u64(lane);
            for (; k + 32ULL < nrep; k += 64ULL) {
                if ((((k >> 6U) & 1U) == 0U) && (atomic_load_explicit(&tg_cnts[simd_id][2], memory_order_relaxed) & 15U) != 0U) break;
                gb_u64 raw_sa0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u64 raw_sa1 = packed_read_any(sa_view, sp.sa_start + k + 32ULL, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                proc_sa_in(raw_sa0);
                proc_sa_in(raw_sa1);
            }
            if (k < nrep && (atomic_load_explicit(&tg_cnts[simd_id][2], memory_order_relaxed) & 15U) == 0U) {
                gb_u64 raw_sa0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                proc_sa_in(raw_sa0);
            }
        }
    } else {
    const gb_u32 active_str_mask = (1U << s0_str) | ((min_ow0 <= max_ow0) ? 1U : 0U) | ((min_ow1 <= max_ow1) ? 2U : 0U);
    for (gb_u32 p = 0U; p < sum.n_p; ++p) {
        if ((atomic_load_explicit(&tg_cnts[simd_id][2], memory_order_relaxed) & 15U) != 0U) break;
        SeedPiece sp = seed_in[p];
        gb_u64 nrep  = sp.n_rep();
        gb_u32 pfrag = sp.i_frag();
        gb_u32 f_idx = pfrag & 1U;
        bool is_asym_le50 = (asym_h != 2U && f_idx == asym_h && nrep > 0ULL && nrep <= 50ULL);
        if (nrep <= 50ULL && !is_asym_le50) continue;
        gb_u64 plen  = sp.length;
        gb_u32 pdir  = sp.dir();
        gb_u64 pr0   = sp.r_start;
        if (plen + pr0 > gb_u64(l_read) || meta.n_genome < plen) {
            if (lane == 0U) atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 4U, memory_order_relaxed);
            break;
        }
        const gb_u64 r_rev      = gb_u64(l_read) - (plen + pr0);
        const gb_u64 ngen_m_len = meta.n_genome - plen;
        auto proc_sa_ow = [&](gb_u64 raw_sa) {
            gb_u32 raw_str = gb_u32(raw_sa >> meta.g_strand_bit);
            gb_u32 pst     = raw_str ^ pdir;
            if (((active_str_mask >> pst) & 1U) == 0U) return;
            gb_u64 pg = raw_sa & meta.g_strand_mask;
            if (raw_str != 0U) {
                if (pg > ngen_m_len) {
                    atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 4U, memory_order_relaxed);
                    return;
                }
                pg = ngen_m_len - pg;
            }
            gb_u64 pr = (pst != 0U) ? r_rev : pr0;
            if (pg < sj_lim) {
                bool in_win = (pst == s0_str) && (pg + 917504ULL >= anchor_g) && (pg <= anchor_g + 917504ULL);
                if (in_win) {
                    if (!is_asym_le50) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[simd_id][0], 1U, memory_order_relaxed);
                        if (sl < 48U) {
                            tg_in_g[simd_id][sl]    = gb_u32(pg);
                            tg_in_pack[simd_id][sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | (f_idx << 18U);
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 1U, memory_order_relaxed);
                        }
                    }
                } else {
                    gb_u64 lo_b = (pst == 0U) ? min_ow0 : min_ow1;
                    gb_u64 hi_b = (pst == 0U) ? max_ow0 : max_ow1;
                    gb_u32 b64  = gb_u32(pg >> 26U);
                    gb_u64 om   = (pst == 0U) ? ow_mask0 : ow_mask1;
                    gb_u32 b4   = gb_u32(pg >> 22U);
                    if (pg + 1000000ULL >= lo_b && pg <= hi_b + 1000000ULL &&
                        (b64 >= 64U || ((om >> b64) & 1ULL) != 0ULL) &&
                        (b4 >= 1024U || ((tg_out_pk[simd_id][(pst << 5U) | (b4 >> 5U)] >> (b4 & 31U)) & 1U) != 0U)) {
                        bool valid_d = (pg >= pr);
                        gb_u32 diag_g = valid_d ? gb_u32(pg - pr) : 0U;
                        bool marked_p2b = false;
                        for (gb_u32 w = 0U; w < n_ow; ++w) {
                            gb_u32 cp_now = atomic_load_explicit(&tg_ow_cnt[simd_id][w], memory_order_relaxed);
                            gb_u64 twg = gb_u64(tg_out_g[simd_id][w]);
                            if (((cp_now >> 16U) & 1U) == pst &&
                                pg + 1000000ULL >= twg && pg <= twg + 1000000ULL) {
                                if (!marked_p2b) { mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen)); marked_p2b = true; }
                                gb_u32 c_cur  = is_se ? (cp_now & 0xFFU) : ((cp_now >> (f_idx << 3U)) & 0xFFU);
                                if (c_cur < (is_se ? 5U : 3U)) {
                                    auto cas_ins_ow = [&](gb_u32 base, gb_u32 cap, gb_u32 cidx, gb_u32 d32) -> bool {
                                        for (gb_u32 di = 0U; di < cap; ++di) {
                                            gb_u32 cur = atomic_load_explicit(&tg_ow_hitg[simd_id][w][base + di], memory_order_relaxed);
                                            if (cur == d32) return true;
                                            while (cur == ~0U) {
                                                if (atomic_compare_exchange_weak_explicit(&tg_ow_hitg[simd_id][w][base + di], &cur, d32,
                                                                                          memory_order_relaxed, memory_order_relaxed)) {
                                                    atomic_fetch_add_explicit(&tg_ow_cnt[simd_id][w], 1U << (cidx << 3U), memory_order_relaxed);
                                                    return true;
                                                }
                                                if (cur == d32) return true;
                                            }
                                        }
                                        return false;
                                    };
                                    if (is_se) {
                                        if (!valid_d || !cas_ins_ow(0U, 4U, 0U, diag_g)) {
                                            atomic_fetch_or_explicit(&tg_ow_cnt[simd_id][w], 8U, memory_order_relaxed);
                                            atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 8U, memory_order_relaxed);
                                        }
                                    } else {
                                        if (!valid_d || !cas_ins_ow(f_idx << 1U, 2U, f_idx, diag_g)) {
                                            gb_u32 prev_p = atomic_fetch_or_explicit(&tg_ow_cnt[simd_id][w], 4U << (f_idx << 3U), memory_order_relaxed);
                                            if (((prev_p >> ((1U - f_idx) << 3U)) & 0xFFU) >= 3U) {
                                                atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 8U, memory_order_relaxed);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) return;
                if (isj >= meta.sjdb_n) return;
                SjdbEntry sje = sj_table[isj];
                bool in_win = (pst == s0_str) && (((sje.d_start + 917504ULL >= anchor_g) && (sje.d_start <= anchor_g + 917504ULL)) || ((sje.a_start + 917504ULL >= anchor_g) && (sje.a_start <= anchor_g + 917504ULL)));
                if (in_win) {
                    if (!is_asym_le50) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[simd_id][0], 1U, memory_order_relaxed);
                        if (sl < 48U) {
                            tg_in_g[simd_id][sl]    = isj;
                            tg_in_pack[simd_id][sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) |
                                                      (f_idx << 18U) | (1U << 19U) | ((gb_u32(sj1) & 0x3FFU) << 20U);
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 1U, memory_order_relaxed);
                        }
                    }
                } else {
                    gb_u32 bd4 = gb_u32(sje.d_start >> 22U);
                    gb_u32 ba4 = gb_u32(sje.a_start >> 22U);
                    bool hit_d4 = (bd4 >= 1024U) || (((tg_out_pk[simd_id][(pst << 5U) | (bd4 >> 5U)] >> (bd4 & 31U)) & 1U) != 0U);
                    bool hit_a4 = (ba4 >= 1024U) || (((tg_out_pk[simd_id][(pst << 5U) | (ba4 >> 5U)] >> (ba4 & 31U)) & 1U) != 0U);
                    if (hit_d4 || hit_a4) {
                    gb_u64 d_g = sje.d_start + sj1;
                    gb_u64 a_r = pr + (gb_u64(meta.sjdb_overhang) - sj1);
                    bool vd_sj = (d_g >= pr) && (sje.a_start >= a_r);
                    gb_u64 d_diag_sj = vd_sj ? (d_g - pr) : 0ULL;
                    gb_u64 a_diag_sj = vd_sj ? (sje.a_start - a_r) : 0ULL;
                    for (gb_u32 w = 0U; w < n_ow; ++w) {
                        gb_u32 cp_now = atomic_load_explicit(&tg_ow_cnt[simd_id][w], memory_order_relaxed);
                        if (((cp_now >> 16U) & 1U) == pst) {
                            gb_u64 wg = tg_out_g[simd_id][w];
                            if ((sje.d_start + 1000000ULL >= wg && sje.d_start <= wg + 1000000ULL) ||
                                (sje.a_start + 1000000ULL >= wg && sje.a_start <= wg + 1000000ULL)) {
                                mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
                                gb_u32 c_cur  = is_se ? (cp_now & 0xFFU) : ((cp_now >> (f_idx << 3U)) & 0xFFU);
                                if (c_cur < (is_se ? 5U : 3U)) {
                                    auto cas_ins_sj = [&](gb_u32 base, gb_u32 cap, gb_u32 cidx, gb_u32 d32) -> bool {
                                        for (gb_u32 di = 0U; di < cap; ++di) {
                                            gb_u32 cur = atomic_load_explicit(&tg_ow_hitg[simd_id][w][base + di], memory_order_relaxed);
                                            if (cur == d32) return true;
                                            while (cur == ~0U) {
                                                if (atomic_compare_exchange_weak_explicit(&tg_ow_hitg[simd_id][w][base + di], &cur, d32,
                                                                                          memory_order_relaxed, memory_order_relaxed)) {
                                                    atomic_fetch_add_explicit(&tg_ow_cnt[simd_id][w], 1U << (cidx << 3U), memory_order_relaxed);
                                                    return true;
                                                }
                                                if (cur == d32) return true;
                                            }
                                        }
                                        return false;
                                    };
                                    if (is_se) {
                                        if (!vd_sj || !cas_ins_sj(0U, 4U, 0U, gb_u32(d_diag_sj)) || !cas_ins_sj(0U, 4U, 0U, gb_u32(a_diag_sj))) {
                                            atomic_fetch_or_explicit(&tg_ow_cnt[simd_id][w], 8U, memory_order_relaxed);
                                            atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 8U, memory_order_relaxed);
                                        }
                                    } else {
                                        gb_u32 base = f_idx << 1U;
                                        if (!vd_sj || !cas_ins_sj(base, 2U, f_idx, gb_u32(d_diag_sj)) || !cas_ins_sj(base, 2U, f_idx, gb_u32(a_diag_sj))) {
                                            gb_u32 prev_p = atomic_fetch_or_explicit(&tg_ow_cnt[simd_id][w], 4U << (f_idx << 3U), memory_order_relaxed);
                                            if (((prev_p >> ((1U - f_idx) << 3U)) & 0xFFU) >= 3U) {
                                                atomic_fetch_or_explicit(&tg_cnts[simd_id][2], 8U, memory_order_relaxed);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    }
                }
            }
        };
        gb_u64 k = gb_u64(lane);
        for (; k + 32ULL < nrep; k += 64ULL) {
            if ((((k >> 6U) & 1U) == 0U) && (atomic_load_explicit(&tg_cnts[simd_id][2], memory_order_relaxed) & 15U) != 0U) break;
            gb_u64 raw_sa0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u64 raw_sa1 = packed_read_any(sa_view, sp.sa_start + k + 32ULL, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            proc_sa_ow(raw_sa0);
            proc_sa_ow(raw_sa1);
        }
        if (k < nrep && (atomic_load_explicit(&tg_cnts[simd_id][2], memory_order_relaxed) & 15U) == 0U) {
            gb_u64 raw_sa0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            proc_sa_ow(raw_sa0);
        }
    }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    {
        gb_u32 fl_pre = atomic_load_explicit(&tg_cnts[simd_id][2], memory_order_relaxed);
        gb_u32 fl_chk = (sm_ow_ub > 0U) ? (fl_pre & 13U) : (fl_pre & 15U);
        if (fl_chk != 0U) {
            if (lane == 0U) summaries[r_idx].fast_pad = (fl_pre & 1U) ? 17U : ((fl_pre & 2U) ? 18U : ((fl_pre & 4U) ? 19U : 21U));
            return;
        }
    }

    // Phase 3a (Lane 0): Main-window assembly + validation BEFORE Phase 2c (e37p48b: skip outside-window DRAM scans on rejected reads!)
    if (lane == 0U) { tg_ow_req[0] = 0U; tg_se_tail[0] = 0U; }
    // e37p72a: SE metadata stored in tg_se_out[0..6] instead of 12 live registers across Phase 2c
    if (lane == 0U) [&]() {
    const bool has_ow_eff = (n_ow > 0U || sm_ow_ub > 0U);
    if (sm_ow_ub >= (is_se ? l_read : (l_m0 + l_m1))) { summaries[r_idx].fast_pad = 22U; return; }

    const gb_u32 left_frag = is_se ? 0U : ((s0_str == 0U) ? 0U : 1U);
    const gb_u32 len_L     = is_se ? l_read : ((s0_str == 0U) ? l_m0 : l_m1);
    const gb_u32 len_R     = is_se ? 0U     : ((s0_str == 0U) ? l_m1 : l_m0);
    const gb_u32 r_off_R   = is_se ? l_read : (len_L + 1U);
    const gb_u32 n_in      = atomic_load_explicit(&tg_cnts[simd_id][0], memory_order_relaxed);
    if (n_in == 0U || n_in > 48U) return;

    gb_u8  cand_cnt[2]  = {0U, 0U};
    bool   cand_ovf[2]  = {false, false};
    // Reuse idle tg_out_g[0][0..15] for cand_gl (u32) and [16..31] for packed (rmin|rmax<<10|maxlen<<20) -> -224B/lane VGPR/spill!
    threadgroup gb_u32* cand_gl_tg = &tg_out_g[simd_id][0];
    threadgroup gb_u32* cand_pk_tg = &tg_out_g[simd_id][16];
    bool   has_sj[2]    = {false, false};
    gb_u8  sj_cnt[2]    = {0U, 0U};
    bool   has_g0[2]    = {false, false};
    gb_u32 sj_id[2]     = {kNoSjId, kNoSjId};
    gb_u16 sj_sp[2]     = {0U, 0U};
    gb_u32 sj2_id[2]    = {kNoSjId, kNoSjId};
    gb_u16 sj2_sp[2]    = {0U, 0U};
    gb_u32 m_g0[2]      = {0U, 0U};
    gb_u32 m_g1[2]      = {0U, 0U};
    gb_u32 m_g2[2]      = {0U, 0U};
    gb_u8  sh_l[2]      = {0U, 0U};
    gb_u8  sh_r[2]      = {0U, 0U};
    gb_u8  sj_mot[2]    = {0U, 0U};
    gb_u8  sh2_l[2]     = {0U, 0U};
    gb_u8  sh2_r[2]     = {0U, 0U};
    gb_u8  sj2_mot[2]   = {0U, 0U};
    gb_u16 mate_rmin[2] = {0xFFFFU, 0xFFFFU};
    gb_u16 mate_rmax[2] = {0U, 0U};
    bool   any_sj       = false;
    bool   has_spur[2]  = {false, false};

    for (gb_u32 i = 0U; i < n_in; ++i) {
        gb_u32 pk    = tg_in_pack[simd_id][i];
        gb_u64 pr    = gb_u64(pk & 0x1FFU);
        gb_u64 plen  = gb_u64((pk >> 9U) & 0x1FFU);
        gb_u32 pfrag = (pk >> 18U) & 1U;
        bool   is_sj = ((pk >> 19U) & 1U) != 0U;

        gb_u32 m = 0U; gb_u64 loc_r = pr; gb_u32 m_len = len_L;
        if (!is_se) {
            if (pfrag == left_frag) {
                if (pr + plen > gb_u64(len_L)) return;
                m = 0U; loc_r = pr; m_len = len_L;
            } else {
                if (pr < gb_u64(r_off_R) || pr + plen > gb_u64(l_read)) return;
                m = 1U; loc_r = pr - gb_u64(r_off_R); m_len = len_R;
            }
        } else if (pr + plen > gb_u64(len_L)) {
            return;
        }

        if (!is_sj) {
            gb_u64 pg = tg_in_g[simd_id][i];
            if (pg < loc_r) { cand_ovf[m] = true; continue; }
            gb_u32 gl32 = gb_u32(pg - loc_r);
            gb_u32 r0 = gb_u32(loc_r), r1 = gb_u32(loc_r + plen), pl32 = gb_u32(plen);
            gb_u8 cc = cand_cnt[m];
            gb_u32 mbase = m << 3U;
            gb_u8 found = 8U;
            for (gb_u8 k = 0U; k < cc; ++k) {
                if (cand_gl_tg[mbase + k] == gl32) { found = k; break; }
            }
            if (found < 8U) {
                gb_u32 cp = cand_pk_tg[mbase + found];
                gb_u32 c_rmin = cp & 0x3FFU;
                gb_u32 c_rmax = (cp >> 10U) & 0x3FFU;
                gb_u32 c_mlen = (cp >> 20U) & 0x3FFU;
                if (pl32 > c_mlen) c_mlen = pl32;
                if (r0 < c_rmin) c_rmin = r0;
                if (r1 > c_rmax) c_rmax = r1;
                cand_pk_tg[mbase + found] = c_rmin | (c_rmax << 10U) | (c_mlen << 20U);
            } else if (cc < 8U) {
                cand_gl_tg[mbase + cc] = gl32;
                cand_pk_tg[mbase + cc] = (r0 & 0x3FFU) | ((r1 & 0x3FFU) << 10U) | ((pl32 & 0x3FFU) << 20U);
                cand_cnt[m] = cc + 1U;
            } else {
                cand_ovf[m] = true;
            }
        } else {
            gb_u32 isj = gb_u32(tg_in_g[simd_id][i]);
            gb_u32 sj1 = (pk >> 20U) & 0x3FFU;
            SjdbEntry sje = sj_table[isj];
            if (sje.motif == 0U) return;
            gb_u32 len_D   = meta.sjdb_overhang - sj1;
            gb_u32 split_k = gb_u32(loc_r) + len_D;
            if (split_k < 3U || split_k + 3U > m_len) return;
            gb_u64 d_end = sje.d_start + gb_u64(meta.sjdb_overhang);
            gb_u64 g1    = sje.a_start;
            if (d_end >= g1 || (g1 - d_end) > 580000ULL || d_end < gb_u64(split_k)) return;
            gb_u64 g0 = d_end - gb_u64(split_k);
            if (sj_cnt[m] == 0U) {
                sj_cnt[m] = 1U; has_sj[m] = true; has_g0[m] = true;
                sj_id[m] = isj; sj_sp[m] = gb_u16(split_k); m_g0[m] = gb_u32(g0); m_g1[m] = gb_u32(g1);
                sh_l[m] = sje.shift_l; sh_r[m] = sje.shift_r; sj_mot[m] = sje.motif;
            } else if (sj_id[m] == isj && sj_sp[m] == split_k) {
            } else if (sj_cnt[m] == 1U) {
                if (split_k == sj_sp[m]) return;
                sj_cnt[m] = 2U;
                if (split_k > sj_sp[m]) {
                    sj2_id[m] = isj; sj2_sp[m] = gb_u16(split_k); m_g2[m] = gb_u32(g1);
                    sh2_l[m] = sje.shift_l; sh2_r[m] = sje.shift_r; sj2_mot[m] = sje.motif;
                } else {
                    sj2_id[m] = sj_id[m]; sj2_sp[m] = sj_sp[m]; m_g2[m] = m_g1[m];
                    sh2_l[m] = sh_l[m]; sh2_r[m] = sh_r[m]; sj2_mot[m] = sj_mot[m];
                    sj_id[m] = isj; sj_sp[m] = gb_u16(split_k); m_g0[m] = gb_u32(g0); m_g1[m] = gb_u32(g1);
                    sh_l[m] = sje.shift_l; sh_r[m] = sje.shift_r; sj_mot[m] = sje.motif;
                }
            } else if (!(sj2_id[m] == isj && sj2_sp[m] == split_k)) {
                return;
            }
            gb_u16 sr0 = gb_u16(loc_r), sr1 = gb_u16(loc_r + plen);
            if (sr0 < mate_rmin[m]) mate_rmin[m] = sr0;
            if (sr1 > mate_rmax[m]) mate_rmax[m] = sr1;
            any_sj = true;
        }
    }

    gb_u32 n_mc = is_se ? 1U : 2U;
    for (gb_u32 m = 0U; m < n_mc; ++m) {
        if (!has_sj[m]) {
            if (cand_ovf[m] || cand_cnt[m] == 0U) return;
            gb_u32 mbase = m << 3U;
            gb_u8 bk = 0U;
            gb_u32 bpk = cand_pk_tg[mbase];
            gb_u32 b_ml = (bpk >> 20U) & 0x3FFU;
            gb_u32 b_sp = ((bpk >> 10U) & 0x3FFU) - (bpk & 0x3FFU);
            for (gb_u8 k = 1U; k < cand_cnt[m]; ++k) {
                gb_u32 kpk = cand_pk_tg[mbase + k];
                gb_u32 k_ml = (kpk >> 20U) & 0x3FFU;
                gb_u32 k_sp = ((kpk >> 10U) & 0x3FFU) - (kpk & 0x3FFU);
                if (k_ml > b_ml || (k_ml == b_ml && k_sp > b_sp)) {
                    bk = k; bpk = kpk; b_ml = k_ml; b_sp = k_sp;
                }
            }
            has_g0[m] = true; m_g0[m] = cand_gl_tg[mbase + bk];
            mate_rmin[m] = gb_u16(bpk & 0x3FFU); mate_rmax[m] = gb_u16((bpk >> 10U) & 0x3FFU);
            if (cand_cnt[m] > 1U) has_spur[m] = true;
        } else {
            if (cand_ovf[m]) return;
            if (sj_cnt[m] == 2U) {
                gb_u64 mid_d_end = sj_table[sj2_id[m]].d_start + gb_u64(meta.sjdb_overhang);
                gb_u32 mid_len   = sj2_sp[m] - sj_sp[m];
                if (mid_len < 3U || mid_d_end <= m_g1[m] || (mid_d_end - m_g1[m]) != gb_u64(mid_len)) return;
            }
        }
    }

    if (any_sj) {
        for (gb_u32 i = 0U; i < n_in; ++i) {
            gb_u32 pk = tg_in_pack[simd_id][i];
            if (((pk >> 19U) & 1U) != 0U) continue;
            gb_u32 pfrag = (pk >> 18U) & 1U;
            gb_u32 m = (is_se || pfrag == left_frag) ? 0U : 1U;
            if (!has_sj[m]) continue;
            gb_u64 pr = gb_u64(pk & 0x1FFU), plen = gb_u64((pk >> 9U) & 0x1FFU);
            gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
            gb_u64 pg = tg_in_g[simd_id][i];
            gb_u64 spk = gb_u64(sj_sp[m]);
            bool ok_donor = (pg >= loc_r) && ((pg - loc_r) == m_g0[m]) && ((loc_r + plen) <= (spk + gb_u64(sh_r[m])));
            bool ok_m = ok_donor;
            if (sj_cnt[m] == 1U) {
                ok_m = ok_m || (((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk));
            } else {
                gb_u64 spk2 = gb_u64(sj2_sp[m]);
                ok_m = ok_m || (((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk) && ((loc_r + plen) <= (spk2 + gb_u64(sh2_r[m])))) ||
                               (((pg + spk2) == (m_g2[m] + loc_r)) && ((loc_r + gb_u64(sh2_l[m])) >= spk2));
            }
            if (ok_m) {
                gb_u16 sr0 = gb_u16(loc_r), sr1 = gb_u16(loc_r + plen);
                if (sr0 < mate_rmin[m]) mate_rmin[m] = sr0;
                if (sr1 > mate_rmax[m]) mate_rmax[m] = sr1;
            } else {
                has_spur[m] = true;
            }
        }
    }

    auto verify_spurious_in_win = [&](gb_u32 m, gb_u32 m_len, gb_u32 r_base, gb_u8 mm_m, gb_u8 c_lm, gb_u8 c_rm) -> bool {
        if (!has_spur[m]) return true;
        device const gb_u8* read_seq = seq_flat + read_off;
        device const gb_u8* G_base   = g1_base + meta.g_pad_offset;
        gb_u32 base_pen = 2U * gb_u32(mm_m) + gb_u32(c_lm) + gb_u32(c_rm);
        gb_u32 pen_thr = base_pen + 12U;
        if (pen_thr < 22U) pen_thr = 22U;
        gb_u32 main_sj_pen = 0U;
        gb_u32 sj_mpen[2] = {0U, 0U};
        gb_u32 ex_g[3];
        gb_u32 n_ex = 1U;
        ex_g[0] = gb_u32(m_g0[m]);
        gb_u64 min_mg = m_g0[m], max_mg = m_g0[m];
        if (has_sj[m]) {
            gb_u8 m0 = sj_mot[m];
            sj_mpen[0] = (m0 == 1U || m0 == 2U) ? 0U : ((m0 == 3U || m0 == 4U) ? 4U : 8U);
            main_sj_pen += sj_mpen[0];
            if (m_g1[m] < gb_u64(sj_sp[m])) return false;
            gb_u64 d1 = m_g1[m] - gb_u64(sj_sp[m]);
            ex_g[n_ex++] = gb_u32(d1);
            if (d1 < min_mg) min_mg = d1;
            if (d1 > max_mg) max_mg = d1;
            if (sj_cnt[m] == 2U) {
                gb_u8 m1 = sj2_mot[m];
                sj_mpen[1] = (m1 == 1U || m1 == 2U) ? 0U : ((m1 == 3U || m1 == 4U) ? 4U : 8U);
                main_sj_pen += sj_mpen[1];
                if (m_g2[m] < gb_u64(sj2_sp[m])) return false;
                gb_u64 d2 = m_g2[m] - gb_u64(sj2_sp[m]);
                ex_g[n_ex++] = gb_u32(d2);
                if (d2 < min_mg) min_mg = d2;
                if (d2 > max_mg) max_mg = d2;
            }
        }
        auto main_g_at = [&](gb_u32 pos) -> gb_u64 {
            if (!has_sj[m] || pos < gb_u32(sj_sp[m])) return gb_u64(ex_g[0]) + gb_u64(pos);
            if (sj_cnt[m] == 1U || pos < gb_u32(sj2_sp[m])) return gb_u64(ex_g[1]) + gb_u64(pos);
            return gb_u64(ex_g[2]) + gb_u64(pos);
        };
        gb_u64 beg0 = m_g0[0];
        gb_u64 len0_u = is_se ? gb_u64(l_read) : gb_u64(len_L);
        gb_u64 end0 = (!has_sj[0]) ? (m_g0[0] + len0_u) : ((sj_cnt[0] == 1U) ? (m_g1[0] + (len0_u - gb_u64(sj_sp[0]))) : (m_g2[0] + (len0_u - gb_u64(sj2_sp[0]))));
        gb_u64 pair_beg = beg0, pair_end = end0;
        if (!is_se) {
            gb_u64 beg1 = m_g0[1];
            gb_u64 end1 = (!has_sj[1]) ? (m_g0[1] + gb_u64(len_R)) : ((sj_cnt[1] == 1U) ? (m_g1[1] + gb_u64(len_R - sj_sp[1])) : (m_g2[1] + gb_u64(len_R - sj2_sp[1])));
            if (beg1 < pair_beg) pair_beg = beg1;
            if (end1 > pair_end) pair_end = end1;
        }
        gb_u64 orig_span = (pair_end > pair_beg) ? (pair_end - pair_beg) : 1ULL;
        gb_u32 orig_gpen = g_pen_u64(orig_span);
        gb_u32 hyb_margin  = has_sj[m] ? 6U : 4U;
        gb_u32 hyb_thr = base_pen + main_sj_pen + hyb_margin;
        threadgroup gb_u32* spur_cov = &tg_out_g[simd_id][32];
        for (gb_u32 w = 0U; w < 10U; ++w) spur_cov[w] = 0U;
        for (gb_u32 i = 0U; i < n_in; ++i) {
            gb_u32 pk = tg_in_pack[simd_id][i];
            if (((pk >> 19U) & 1U) != 0U) continue;
            gb_u32 pfrag = (pk >> 18U) & 1U;
            gb_u32 mi = (is_se || pfrag == left_frag) ? 0U : 1U;
            if (mi != m) continue;
            gb_u64 pr = gb_u64(pk & 0x1FFU), plen = gb_u64((pk >> 9U) & 0x1FFU);
            gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
            gb_u64 pg = tg_in_g[simd_id][i];
            if (!has_sj[m]) {
                if (pg >= loc_r && (pg - loc_r) == m_g0[m]) continue;
            } else {
                gb_u64 spk = gb_u64(sj_sp[m]);
                bool ok_d = (pg >= loc_r) && ((pg - loc_r) == m_g0[m]) && ((loc_r + plen) <= (spk + gb_u64(sh_r[m])));
                if (sj_cnt[m] == 1U) {
                    bool ok_a = ((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk);
                    if (ok_d || ok_a) continue;
                } else {
                    gb_u64 spk2 = gb_u64(sj2_sp[m]);
                    bool ok_mid = ((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk) && ((loc_r + plen) <= (spk2 + gb_u64(sh2_r[m])));
                    bool ok_e2 = ((pg + spk2) == (m_g2[m] + loc_r)) && ((loc_r + gb_u64(sh2_l[m])) >= spk2);
                    if (ok_d || ok_mid || ok_e2) continue;
                }
            }
            if (pg < loc_r) return false;
            gb_u64 gl_sp = pg - loc_r;
            if (gl_sp + gb_u64(m_len) > sj_lim) return false;
            const bool need_left  = (gl_sp <= max_mg + gb_u64(m_len));
            const bool need_right = (gl_sp + gb_u64(m_len) >= min_mg);
            if (need_left) {
                gb_u32 left_pen = gb_u32(loc_r);
                gb_u32 cur_pen = 0U;
                for (int pos = int(loc_r) - 1; pos >= 0; --pos) {
                    gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + gb_u32(pos)] : complement_base(read_seq[l_read - 1U - (r_base + gb_u32(pos))]);
                    gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                    if (gv >= 5U) break;
                    if ((rv | gv) >= 4U) cur_pen += 1U;
                    else if (rv != gv) cur_pen += 2U;
                    gb_u32 cand = gb_u32(pos) + cur_pen;
                    if (cand < left_pen) left_pen = cand;
                    if (cur_pen > left_pen) break;
                }
                if (left_pen <= pen_thr) {
                    for (gb_u32 e = 0U; e < n_ex; ++e) {
                        if (gl_sp == ex_g[e]) return false;
                        if (gl_sp > ex_g[e]) {
                            gb_u64 ins = gl_sp - ex_g[e];
                            if (ins <= gb_u64(hyb_thr) && (left_pen + 2U + 2U * gb_u32(ins)) <= hyb_thr) return false;
                        } else {
                            gb_u64 gap = ex_g[e] - gl_sp;
                            if (gap < 21ULL) {
                                if ((left_pen + 2U + 2U * gb_u32(gap)) <= hyb_thr) return false;
                            } else if (left_pen <= hyb_thr && m_len >= 6U) {
                                gb_u64 acc_g0 = gb_u64(ex_g[e]);
                                gb_u32 sp_start = (loc_r > 3ULL) ? gb_u32(loc_r) : 3U;
                                gb_u32 sp_end = m_len - 3U;
                                gb_u32 seed_end = gb_u32(loc_r + plen);
                                gb_u32 cur_r_pen = 0U;
                                gb_u32 cur_r_mm  = 0U;
                                gb_u32 extra_log2 = 0U;
                                {
                                    gb_u64 pair_end_lb = pair_end;
                                    gb_u64 sp_hi_beg = (gl_sp + gb_u64(sp_end) > 3ULL) ? (gl_sp + gb_u64(sp_end) - 3ULL) : 0ULL;
                                    gb_u64 min_span_lb = (pair_end_lb > sp_hi_beg) ? (pair_end_lb - sp_hi_beg) : 1ULL;
                                    if (min_span_lb > orig_span) extra_log2 = g_pen_u64(min_span_lb) - orig_gpen;
                                }
                                gb_u32 main_l_pen = 0U;
                                for (gb_u32 pos = 0U; pos < sp_start; ++pos) {
                                    if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) main_l_pen += 1U;
                                    else {
                                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                        gb_u8 gv = G_base[main_g_at(pos)];
                                        if ((rv | gv) >= 4U) main_l_pen += 1U;
                                        else if (rv != gv) main_l_pen += 2U;
                                    }
                                }
                                gb_u32 thr_no_r = 2U * gb_u32(mm_m) + gb_u32(c_lm) + main_sj_pen + 6U;
                                gb_u32 thr_max  = base_pen + main_sj_pen + (has_sj[m] ? 6U : 4U);
                                for (gb_u32 sp = sp_start; sp <= sp_end; ++sp) {
                                    if (sp > sp_start) {
                                        gb_u32 pos = sp - 1U;
                                        if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) main_l_pen += 1U;
                                        else {
                                            gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                            gb_u8 gv = G_base[main_g_at(pos)];
                                            if ((rv | gv) >= 4U) main_l_pen += 1U;
                                            else if (rv != gv) main_l_pen += 2U;
                                        }
                                    }
                                    if (sp > seed_end) {
                                        gb_u32 pos = sp - 1U;
                                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                        gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                                        if (gv >= 5U) break;
                                        if ((rv | gv) >= 4U) cur_r_pen += 1U;
                                        else if (rv != gv) { cur_r_pen += 2U; cur_r_mm += 1U; }
                                        if (left_pen + cur_r_pen + extra_log2 > thr_max) break;
                                    }
                                    bool exact_ok = !has_sj[m];
                                    gb_u32 repl_sj_pen = 0U;
                                    gb_u32 n_repl_sjdb = 0U;
                                    if (has_sj[m]) {
                                        if (e == 0U) {
                                            if (sp <= gb_u32(sj_sp[m])) exact_ok = true;
                                        } else if (e == 1U) {
                                            if (sp >= gb_u32(sj_sp[m]) && (sj_cnt[m] == 1U || sp <= gb_u32(sj2_sp[m]))) {
                                                exact_ok = true; repl_sj_pen = sj_mpen[0]; n_repl_sjdb = 1U;
                                            }
                                        } else {
                                            if (sp >= gb_u32(sj2_sp[m])) {
                                                exact_ok = true; repl_sj_pen = main_sj_pen; n_repl_sjdb = 2U;
                                            }
                                        }
                                    }
                                    gb_u32 thr_sp = exact_ok
                                        ? (main_l_pen + ((sp < gb_u32(c_lm)) ? (gb_u32(c_lm) - sp) : 0U) + repl_sj_pen + 4U)
                                        : ((sp <= (m_len - gb_u32(c_rm))) ? thr_no_r : (thr_no_r + (sp - (m_len - gb_u32(c_rm)))));
                                    if (left_pen + cur_r_pen + extra_log2 > thr_sp) continue;
                                    if (gl_sp + gb_u64(sp) + 2ULL > sj_lim || acc_g0 + gb_u64(sp) < 2ULL) return false;
                                    gb_u8 d0 = G_base[gl_sp + gb_u64(sp)];
                                    gb_u8 d1 = G_base[gl_sp + gb_u64(sp) + 1ULL];
                                    gb_u8 a0 = G_base[acc_g0 + gb_u64(sp) - 2ULL];
                                    gb_u8 a1 = G_base[acc_g0 + gb_u64(sp) - 1ULL];
                                    gb_u32 mp = 8U;
                                    if (((d0 | d1 | a0 | a1) & ~3U) == 0U) {
                                        gb_u32 m4 = (gb_u32(d0) << 6U) | (gb_u32(d1) << 4U) | (gb_u32(a0) << 2U) | gb_u32(a1);
                                        if (m4 == ((2U<<6U)|(3U<<4U)|(0U<<2U)|2U) || m4 == ((1U<<6U)|(3U<<4U)|(0U<<2U)|1U)) mp = 0U;
                                        else if (m4 == ((2U<<6U)|(1U<<4U)|(0U<<2U)|2U) || m4 == ((1U<<6U)|(3U<<4U)|(2U<<2U)|1U)) mp = 4U;
                                    }
                                    gb_u32 tot_sp_pen = left_pen + cur_r_pen + mp + extra_log2;
                                    if (tot_sp_pen <= thr_sp) {
                                        bool ovh5 = (sp >= 5U && sp + 5U <= m_len);
                                        gb_u32 req_m = (!exact_ok) ? 2U : ((extra_log2 == 0U && mp != 8U) ? 4U : 3U);
                                        gb_u32 nov_pen = tot_sp_pen + (exact_ok ? (2U * n_repl_sjdb) : 0U);
                                        if ((ovh5 && (mp == 0U || cur_r_mm == 0U) && ((mp == 8U && nov_pen <= thr_sp) || (mp != 8U && nov_pen + req_m <= thr_sp))) ||
                                            is_sjdb_annotated(sj_table, meta.sjdb_n, meta.sjdb_overhang, gl_sp + gb_u64(sp), acc_g0 + gb_u64(sp)))
                                            return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (need_right) {
                gb_u32 r_end = gb_u32(loc_r + plen);
                gb_u32 right_pen = (m_len > r_end) ? (m_len - r_end) : 0U;
                gb_u32 cur_pen = 0U;
                for (gb_u32 pos = r_end; pos < m_len; ++pos) {
                    gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                    gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                    if (gv >= 5U) break;
                    if ((rv | gv) >= 4U) cur_pen += 1U;
                    else if (rv != gv) cur_pen += 2U;
                    gb_u32 cand = (m_len - 1U - pos) + cur_pen;
                    if (cand < right_pen) right_pen = cand;
                    if (cur_pen > right_pen) break;
                }
                if (right_pen <= pen_thr) {
                    for (gb_u32 e = 0U; e < n_ex; ++e) {
                        if (gl_sp == ex_g[e]) return false;
                        if (gl_sp < ex_g[e]) {
                            gb_u64 ins = ex_g[e] - gl_sp;
                            if (ins <= gb_u64(hyb_thr) && (right_pen + 2U + 2U * gb_u32(ins)) <= hyb_thr) return false;
                        } else {
                            gb_u64 gap = gl_sp - ex_g[e];
                            if (gap < 21ULL) {
                                if ((right_pen + 2U + 2U * gb_u32(gap)) <= hyb_thr) return false;
                            } else if (right_pen <= hyb_thr && m_len >= 6U) {
                                gb_u64 don_g0 = gb_u64(ex_g[e]);
                                gb_u32 sp_hi = (gb_u32(loc_r + plen) <= (m_len - 3U)) ? gb_u32(loc_r + plen) : (m_len - 3U);
                                gb_u32 seed_beg = gb_u32(loc_r);
                                gb_u32 cur_l_pen = 0U;
                                gb_u32 cur_l_mm  = 0U;
                                gb_u32 extra_log2 = 0U;
                                {
                                    gb_u64 pair_beg_ub = pair_beg;
                                    gb_u64 sp_lo_end = gl_sp + 6ULL;
                                    gb_u64 min_span_lb = (sp_lo_end > pair_beg_ub) ? (sp_lo_end - pair_beg_ub) : 1ULL;
                                    if (min_span_lb > orig_span) extra_log2 = g_pen_u64(min_span_lb) - orig_gpen;
                                }
                                gb_u32 main_r_pen = 0U;
                                for (gb_u32 pos = sp_hi; pos < m_len; ++pos) {
                                    if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) main_r_pen += 1U;
                                    else {
                                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                        gb_u8 gv = G_base[main_g_at(pos)];
                                        if ((rv | gv) >= 4U) main_r_pen += 1U;
                                        else if (rv != gv) main_r_pen += 2U;
                                    }
                                }
                                gb_u32 thr_no_l = 2U * gb_u32(mm_m) + gb_u32(c_rm) + main_sj_pen + 6U;
                                gb_u32 thr_max  = base_pen + main_sj_pen + (has_sj[m] ? 6U : 4U);
                                for (gb_u32 sp = sp_hi; sp >= 3U; --sp) {
                                    if (sp < sp_hi) {
                                        gb_u32 pos = sp;
                                        if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) main_r_pen += 1U;
                                        else {
                                            gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                            gb_u8 gv = G_base[main_g_at(pos)];
                                            if ((rv | gv) >= 4U) main_r_pen += 1U;
                                            else if (rv != gv) main_r_pen += 2U;
                                        }
                                    }
                                    if (sp < seed_beg) {
                                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + sp] : complement_base(read_seq[l_read - 1U - (r_base + sp)]);
                                        gb_u8 gv = G_base[gl_sp + gb_u64(sp)];
                                        if (gv >= 5U) break;
                                        if ((rv | gv) >= 4U) cur_l_pen += 1U;
                                        else if (rv != gv) { cur_l_pen += 2U; cur_l_mm += 1U; }
                                        if (right_pen + cur_l_pen + extra_log2 > thr_max) break;
                                    }
                                    bool exact_ok = !has_sj[m];
                                    gb_u32 repl_sj_pen = 0U;
                                    gb_u32 n_repl_sjdb = 0U;
                                    if (has_sj[m]) {
                                        if (e == n_ex - 1U) {
                                            gb_u32 last_sp = (sj_cnt[m] == 1U) ? gb_u32(sj_sp[m]) : gb_u32(sj2_sp[m]);
                                            if (sp >= last_sp) exact_ok = true;
                                        } else if (e == 0U) {
                                            if (sp <= gb_u32(sj_sp[m])) {
                                                exact_ok = true; repl_sj_pen = main_sj_pen; n_repl_sjdb = gb_u32(sj_cnt[m]);
                                            }
                                        } else {
                                            if (sp >= gb_u32(sj_sp[m]) && sp <= gb_u32(sj2_sp[m])) {
                                                exact_ok = true; repl_sj_pen = sj_mpen[1]; n_repl_sjdb = 1U;
                                            }
                                        }
                                    }
                                    gb_u32 thr_sp = exact_ok
                                        ? (main_r_pen + ((sp > (m_len - gb_u32(c_rm))) ? (sp - (m_len - gb_u32(c_rm))) : 0U) + repl_sj_pen + 4U)
                                        : ((sp >= gb_u32(c_lm)) ? thr_no_l : (thr_no_l + (gb_u32(c_lm) - sp)));
                                    if (right_pen + cur_l_pen + extra_log2 > thr_sp) continue;
                                    if (don_g0 + gb_u64(sp) + 2ULL > sj_lim || gl_sp + gb_u64(sp) < 2ULL) return false;
                                    gb_u8 d0 = G_base[don_g0 + gb_u64(sp)];
                                    gb_u8 d1 = G_base[don_g0 + gb_u64(sp) + 1ULL];
                                    gb_u8 a0 = G_base[gl_sp + gb_u64(sp) - 2ULL];
                                    gb_u8 a1 = G_base[gl_sp + gb_u64(sp) - 1ULL];
                                    gb_u32 mp = 8U;
                                    if (((d0 | d1 | a0 | a1) & ~3U) == 0U) {
                                        gb_u32 m4 = (gb_u32(d0) << 6U) | (gb_u32(d1) << 4U) | (gb_u32(a0) << 2U) | gb_u32(a1);
                                        if (m4 == ((2U<<6U)|(3U<<4U)|(0U<<2U)|2U) || m4 == ((1U<<6U)|(3U<<4U)|(0U<<2U)|1U)) mp = 0U;
                                        else if (m4 == ((2U<<6U)|(1U<<4U)|(0U<<2U)|2U) || m4 == ((1U<<6U)|(3U<<4U)|(2U<<2U)|1U)) mp = 4U;
                                    }
                                    gb_u32 tot_sp_pen = right_pen + cur_l_pen + mp + extra_log2;
                                    if (tot_sp_pen <= thr_sp) {
                                        bool ovh5 = (sp >= 5U && sp + 5U <= m_len);
                                        gb_u32 req_m = (!exact_ok) ? 2U : ((extra_log2 == 0U && mp != 8U) ? 4U : 3U);
                                        gb_u32 nov_pen = tot_sp_pen + (exact_ok ? (2U * n_repl_sjdb) : 0U);
                                        if ((ovh5 && (mp == 0U || cur_l_mm == 0U) && ((mp == 8U && nov_pen <= thr_sp) || (mp != 8U && nov_pen + req_m <= thr_sp))) ||
                                            is_sjdb_annotated(sj_table, meta.sjdb_n, meta.sjdb_overhang, don_g0 + gb_u64(sp), gl_sp + gb_u64(sp)))
                                            return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            gb_u32 ext_l = gb_u32(loc_r);
            {
                int cur_sc = 0, best_sc = 0;
                for (int pos = int(loc_r) - 1; pos >= 0; --pos) {
                    gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + gb_u32(pos)] : complement_base(read_seq[l_read - 1U - (r_base + gb_u32(pos))]);
                    gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                    if (gv >= 5U) break;
                    cur_sc += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                    if (cur_sc > best_sc) { best_sc = cur_sc; ext_l = gb_u32(pos); }
                    if (cur_sc + pos <= best_sc) break;
                }
            }
            gb_u32 ext_r = gb_u32(loc_r + plen);
            {
                int cur_sc = 0, best_sc = 0;
                for (gb_u32 pos = ext_r; pos < m_len; ++pos) {
                    gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                    gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                    if (gv >= 5U) break;
                    cur_sc += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                    if (cur_sc > best_sc) { best_sc = cur_sc; ext_r = pos + 1U; }
                    if (cur_sc + int(m_len - 1U - pos) <= best_sc) break;
                }
            }
            if (base_pen + main_sj_pen >= 4U) {
                for (gb_u32 e = 0U; e < n_ex; ++e) {
                    if (gl_sp == ex_g[e]) continue;
                    gb_u64 diff = (gl_sp > ex_g[e]) ? (gl_sp - ex_g[e]) : (ex_g[e] - gl_sp);
                    if (diff <= 20ULL && (base_pen + main_sj_pen) >= 4U * gb_u32(diff)) {
                        gb_u32 mid_main_pen = 0U;
                        for (gb_u32 pos = ext_l; pos < ext_r; ++pos) {
                            if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) mid_main_pen += 1U;
                            else {
                                gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                gb_u8 gv = G_base[main_g_at(pos)];
                                if ((rv | gv) >= 4U) mid_main_pen += 1U;
                                else if (rv != gv) mid_main_pen += 2U;
                            }
                        }
                        if (mid_main_pen >= 4U * gb_u32(diff)) return false;
                    }
                }
            }
            gb_u32 hi_c = (ext_r < 320U) ? ext_r : 320U;
            for (gb_u32 p = ext_l; p < hi_c; ++p) spur_cov[p >> 5U] |= (1U << (p & 31U));
        }
        gb_u32 union_kd = 0U;
        for (gb_u32 w = 0U; w < 10U; ++w) union_kd += popcount(spur_cov[w]);
        if (union_kd + 22U + base_pen >= m_len) return false;
        return true;
    };

    auto has_ow_in_range = [&](gb_u32 r0, gb_u32 r1) -> bool {
        if (r0 >= 320U || r1 <= r0) return false;
        if (r1 > 320U) r1 = 320U;
        gb_u32 w0 = r0 >> 5U, w1 = (r1 - 1U) >> 5U;
        for (gb_u32 w = w0; w <= w1; ++w) {
            gb_u32 lo = (w == w0) ? (r0 & 31U) : 0U;
            gb_u32 hi = (w == w1) ? (((r1 - 1U) & 31U) + 1U) : 32U;
            gb_u32 len = hi - lo;
            gb_u32 m = (len >= 32U) ? 0xFFFFFFFFU : (((1U << len) - 1U) << lo);
            if ((atomic_load_explicit(&tg_out_cov[simd_id][w], memory_order_relaxed) & m) != 0U) return true;
        }
        return false;
    };
    if (!any_sj) {
        if (is_se) {
            if (!has_g0[0] || (m_g0[0] + gb_u64(l_read)) > sj_lim) return;
            gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
            if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                         0U, m_g0[0], l_read, mate_rmin[0], mate_rmax[0],
                                         vec64_en, mm_l, c_l0, c_r0)) return;
            if (!verify_spurious_in_win(0U, l_read, 0U, mm_l, c_l0, c_r0)) return;
            gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0);
            gb_u32 kept_tot = (l_read > tot_clip) ? (l_read - tot_clip) : 0U;
            gb_u32 gpen_main = g_pen_u64(gb_u64(kept_tot > 0U ? kept_tot : 1U));
            gb_u32 ow_cap = (kept_tot > 2U * gb_u32(mm_l) + gpen_main + 1U) ? (kept_tot - 2U * gb_u32(mm_l) - gpen_main - 1U) : 0U;
            if (n_ow > 0U && (ow_cap == 0U || sm_ow_ub >= ow_cap)) return;
            gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
            gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
            bool lo_bad = (tail_lo > 0U) && has_ow_in_range(0U, tail_lo);
            bool hi_bad = (tail_hi > 0U) && has_ow_in_range(l_read - tail_hi, l_read);
            bool tails_clean = (!lo_bad && !hi_bad);
            sum.fast_str = gb_u8(s0_str);
            sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[0];
            sum.fast_len_left = gb_u16(l_read); sum.fast_len_right = 0U;
            sum.fast_mm_left = mm_l; sum.fast_mm_right = 0U;
            sum.fast_novel_flags = 0U; sum.fast_sj_id0 = kNoSjId; sum.fast_sj_id1 = kNoSjId;
            sum.fast_sj_split0 = 0U; sum.fast_sj_split1 = 0U; sum.fast_t_span = l_read;
            sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = 0U; sum.fast_clip_r1 = 0U;
            sum.fast_sj2_id0 = kNoSjId; sum.fast_sj2_id1 = kNoSjId;
            sum.fast_sj2_split0 = 0U; sum.fast_sj2_split1 = 0U;
            tg_se_out[0] = 0U; tg_se_out[1] = 0U; tg_se_out[2] = (kept_tot > 0U ? kept_tot : 1U);
            tg_se_out[3] = gb_u32(m_g0[0]); tg_se_out[4] = 0U; tg_se_out[5] = 0U;
            tg_se_out[6] = gb_u32(cand_cnt[0]) | (cand_ovf[0] ? 0x100U : 0U);
            tg_ow_req[1] = 1U;
            tg_ow_req[2] = (tails_clean ? 1U : 0U) | 4U | (gb_u32(mm_l) << 16U);
            tg_ow_req[3] = gb_u32(c_l0) | (gb_u32(c_r0) << 16U);
            tg_ow_req[0] = (n_ow > 0U) ? ow_cap : 0xFFFFFFFFU;
        } else {
            if (!has_g0[0] || !has_g0[1]) return;
            gb_u64 g_left = m_g0[0], g_right = m_g0[1];
            if ((g_left + gb_u64(len_L)) > sj_lim || (g_right + gb_u64(len_R)) > sj_lim) return;
            gb_u64 raw_diff = (g_right >= g_left) ? (g_right - g_left) : (g_left - g_right);
            if (raw_diff > 580000ULL) return;
            gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
            if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                         0U, g_left, len_L, mate_rmin[0], mate_rmax[0],
                                         vec64_en, mm_l, c_l0, c_r0)) { summaries[r_idx].fast_pad = 24U; return; }
            if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                         r_off_R, g_right, len_R, mate_rmin[1], mate_rmax[1],
                                         vec64_en, mm_r, c_l1, c_r1)) { summaries[r_idx].fast_pad = 24U; return; }
            if (!verify_spurious_in_win(0U, len_L, 0U, mm_l, c_l0, c_r0) ||
                !verify_spurious_in_win(1U, len_R, r_off_R, mm_r, c_l1, c_r1)) return;
            gb_u32 tot_mm = gb_u32(mm_l) + gb_u32(mm_r);
            if (tot_mm > 10U) { summaries[r_idx].fast_pad = 26U; return; }
            gb_u64 gL_c = g_left + gb_u64(c_l0), gR_c = g_right + gb_u64(c_l1);
            gb_u64 eL_c = g_left + gb_u64(len_L - c_r0), eR_c = g_right + gb_u64(len_R - c_r1);
            gb_u32 inv_flag = 0U;
            if (gL_c > gR_c || eL_c > eR_c) {
                if (gR_c + 120ULL < gL_c || eR_c + 120ULL < eL_c) return;
                inv_flag = 2U;
            }
            gb_u64 min_g = (gL_c < gR_c) ? gL_c : gR_c;
            gb_u64 max_e = (eL_c > eR_c) ? eL_c : eR_c;
            gb_u64 span  = (inv_flag == 0U && (g_right + gb_u64(len_R)) >= g_left && g_left <= g_right)
                         ? ((g_right + gb_u64(len_R)) - g_left) : (max_e - min_g);
            if (span > 580000ULL) return;
            gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1);
            gb_u32 kept_tot = (len_L + len_R > tot_clip) ? (len_L + len_R - tot_clip) : 0U;
            gb_u32 gpen_main = g_pen_u64(span);
            gb_u32 ow_cap = (kept_tot > 2U * tot_mm + gpen_main + 1U) ? (kept_tot - 2U * tot_mm - gpen_main - 1U) : 0U;
            if (has_ow_eff && (ow_cap == 0U || sm_ow_ub >= ow_cap)) { summaries[r_idx].fast_pad = 25U; return; }
            gb_u32 tail_no_chim = 0U;
            if (tot_mm <= 6U) {
                auto range_bad = [&](gb_u32 aln_lo, gb_u32 aln_hi) -> bool {
                    gb_u32 p0 = (s0_str == 0U) ? aln_lo : (l_read - aln_hi);
                    gb_u32 p1 = (s0_str == 0U) ? aln_hi : (l_read - aln_lo);
                    return has_ow_in_range(p0, p1);
                };
                bool b0 = (c_l0 > 0U) && range_bad(0U, gb_u32(c_l0));
                bool b1 = (c_r0 > 0U) && range_bad(len_L - gb_u32(c_r0), len_L);
                bool b2 = (c_l1 > 0U) && range_bad(r_off_R, r_off_R + gb_u32(c_l1));
                bool b3 = (c_r1 > 0U) && range_bad(l_read - gb_u32(c_r1), l_read);
                if (!b0 && !b1 && !b2 && !b3) tail_no_chim = 4U;
            }
            sum.fast_str = gb_u8(s0_str);
            sum.fast_g_left = g_left; sum.fast_g_right = g_right;
            sum.fast_len_left = gb_u16(len_L); sum.fast_len_right = gb_u16(len_R);
            sum.fast_mm_left = mm_l; sum.fast_mm_right = mm_r;
            sum.fast_novel_flags = 0U; sum.fast_sj_id0 = kNoSjId; sum.fast_sj_id1 = kNoSjId;
            sum.fast_sj_split0 = 0U; sum.fast_sj_split1 = 0U; sum.fast_t_span = gb_u32(span);
            sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = c_l1; sum.fast_clip_r1 = c_r1;
            sum.fast_sj2_id0 = kNoSjId; sum.fast_sj2_id1 = kNoSjId;
            sum.fast_sj2_split0 = 0U; sum.fast_sj2_split1 = 0U;
            if (n_ow == 0U) {
                gb_u32 no_chim_flag = (!has_ow_eff || sm_ow_ub < 12U) ? 1U : 0U;
                sum.fast_ok = 1U;
                sum.fast_pad = 0x80000000U | ((sm_ow_ub & 0x3FFFU) << 16U) | (sm_ow_ub & 0xFFFFU);
                sum.fast_pad2 = no_chim_flag | inv_flag | tail_no_chim;
            } else {
                tg_ow_req[1] = 1U;
                tg_ow_req[2] = inv_flag | tail_no_chim;
                tg_ow_req[0] = ow_cap;
            }
        }
    } else {
        if (is_se) {
            if (!has_sj[0]) return;
            gb_u64 g_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(l_read - sj2_sp[0])) : (m_g1[0] + gb_u64(l_read - sj_sp[0]));
            if (g_end > sj_lim) return;
            gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
            if (sj_cnt[0] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                            0U, l_read, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                            sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                            vec64_en, mm_l, c_l0, c_r0)) return;
            } else {
                if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                           0U, l_read, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], false,
                                           mate_rmin[0], mate_rmax[0], vec64_en, mm_l, c_l0, c_r0)) return;
            }
            if (!verify_spurious_in_win(0U, l_read, 0U, mm_l, c_l0, c_r0)) return;
            gb_u64 sg_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(l_read - sj2_sp[0]) - gb_u64(c_r0)) : (m_g1[0] + gb_u64(l_read - sj_sp[0]) - gb_u64(c_r0));
            gb_u64 sg_beg = m_g0[0] + gb_u64(c_l0);
            gb_u32 sg_len = (sg_end > sg_beg) ? gb_u32(sg_end - sg_beg) : 1U;
            gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0);
            gb_u32 kept_tot = (l_read > tot_clip) ? (l_read - tot_clip) : 0U;
            gb_u32 gpen_main = g_pen_u64(gb_u64(sg_len));
            gb_u32 ow_cap = (kept_tot > 2U * gb_u32(mm_l) + gpen_main + 1U) ? (kept_tot - 2U * gb_u32(mm_l) - gpen_main - 1U) : 0U;
            if (n_ow > 0U && (ow_cap == 0U || sm_ow_ub >= ow_cap)) return;
            gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
            gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
            bool lo_bad = (tail_lo > 0U) && has_ow_in_range(0U, tail_lo);
            bool hi_bad = (tail_hi > 0U) && has_ow_in_range(l_read - tail_hi, l_read);
            bool tails_clean = (!lo_bad && !hi_bad);
            gb_u32 max_sub = 0U;
            if (sj_cnt[0] == 1U) {
                gb_u32 e0 = (sj_sp[0] > gb_u32(c_l0)) ? (sj_sp[0] - gb_u32(c_l0)) : 0U;
                gb_u32 e1 = (l_read > sj_sp[0] + gb_u32(c_r0)) ? (l_read - sj_sp[0] - gb_u32(c_r0)) : 0U;
                max_sub = (e0 > e1) ? e0 : e1;
            } else {
                gb_u32 e0 = (sj2_sp[0] > gb_u32(c_l0)) ? (sj2_sp[0] - gb_u32(c_l0)) : 0U;
                gb_u32 e1 = (l_read > sj_sp[0] + gb_u32(c_r0)) ? (l_read - sj_sp[0] - gb_u32(c_r0)) : 0U;
                max_sub = ((e0 > e1) ? e0 : e1) + 2U;
            }
            sum.fast_str = gb_u8(s0_str);
            sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[0];
            sum.fast_len_left = gb_u16(l_read); sum.fast_len_right = 0U;
            sum.fast_mm_left = mm_l; sum.fast_mm_right = 0U;
            sum.fast_novel_flags = 0U; sum.fast_sj_id0 = sj_id[0]; sum.fast_sj_id1 = kNoSjId;
            sum.fast_sj_split0 = gb_u16(sj_sp[0]); sum.fast_sj_split1 = 0U; sum.fast_t_span = l_read;
            sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = 0U; sum.fast_clip_r1 = 0U;
            sum.fast_sj2_id0 = sj2_id[0]; sum.fast_sj2_id1 = kNoSjId;
            sum.fast_sj2_split0 = gb_u16(sj2_sp[0]); sum.fast_sj2_split1 = 0U;
            tg_se_out[0] = (sj_sp[0] & 0xFFFFU) | ((sj2_sp[0] & 0xFFFFU) << 16U); tg_se_out[1] = max_sub; tg_se_out[2] = sg_len;
            tg_se_out[3] = gb_u32(m_g0[0]); tg_se_out[4] = gb_u32(m_g1[0]); tg_se_out[5] = gb_u32(m_g2[0]);
            tg_se_out[6] = gb_u32(cand_cnt[0]) | (cand_ovf[0] ? 0x100U : 0U);
            tg_ow_req[1] = 2U;
            tg_ow_req[2] = (tails_clean ? 1U : 0U) | (gb_u32(sj_cnt[0]) << 8U) | (gb_u32(mm_l) << 16U);
            tg_ow_req[3] = gb_u32(c_l0) | (gb_u32(c_r0) << 16U);
            tg_ow_req[0] = (n_ow > 0U) ? ow_cap : 0xFFFFFFFFU;
        } else {
            if (!has_g0[0] || !has_g0[1]) return;
            gb_u64 L_beg = m_g0[0];
            gb_u64 L_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(len_L - sj2_sp[0]))
                         : has_sj[0]         ? (m_g1[0] + gb_u64(len_L - sj_sp[0])) : (m_g0[0] + gb_u64(len_L));
            gb_u64 R_beg = m_g0[1];
            gb_u64 R_end = (sj_cnt[1] == 2U) ? (m_g2[1] + gb_u64(len_R - sj2_sp[1]))
                         : has_sj[1]         ? (m_g1[1] + gb_u64(len_R - sj_sp[1])) : (m_g0[1] + gb_u64(len_R));
            if (L_end > sj_lim || R_end > sj_lim) return;
            bool same_intron_1 = (sj_cnt[0] == 1U && sj_cnt[1] == 1U &&
                                  ((m_g0[0] + gb_u64(sj_sp[0])) == (m_g0[1] + gb_u64(sj_sp[1]))) && (m_g1[0] == m_g1[1]));
            bool spl_rt_ok = (L_beg > R_beg || L_end > R_end) &&
                             (R_beg + 120ULL >= L_beg && R_end + 120ULL >= L_end);
            if ((L_beg > R_beg || L_end > R_end) && !same_intron_1 && !spl_rt_ok) return;
            gb_u64 t_span = 0ULL;
            if (spl_rt_ok && !same_intron_1) {
                t_span = 0ULL;
            } else if (sj_cnt[0] == 2U || sj_cnt[1] == 2U) {
                if (L_end <= R_beg) {
                    if ((R_beg - L_end) > 580000ULL) return;
                    t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R);
                } else if (sj_cnt[0] == 2U && sj_cnt[1] == 2U) {
                    if (sj_id[0] == sj_id[1] && sj2_id[0] == sj2_id[1]) {
                        if (sj_sp[0] < sj_sp[1] || (len_R - sj2_sp[1]) < (len_L - sj2_sp[0])) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj2_sp[1]);
                    } else if (sj2_id[0] == sj_id[1]) {
                        if (sj2_sp[0] < sj_sp[1]) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else return;
                } else if (sj_cnt[0] == 2U && sj_cnt[1] == 1U) {
                    if (sj2_id[0] == sj_id[1]) {
                        if (R_beg < m_g1[0] || (sj2_sp[0] - sj_sp[0]) < sj_sp[1] || (len_R - sj_sp[1]) < (len_L - sj2_sp[0])) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else if (R_beg >= m_g2[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                        t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                    } else return;
                } else if (sj_cnt[0] == 1U && sj_cnt[1] == 2U) {
                    if (sj_id[0] == sj_id[1]) {
                        if (sj_sp[0] < sj_sp[1] || (len_L - sj_sp[0]) > (sj2_sp[1] - sj_sp[1])) return;
                        t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else if (R_beg >= m_g1[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                        t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                    } else return;
                } else if (sj_cnt[0] == 2U && !has_sj[1]) {
                    if (R_beg < m_g2[0]) return;
                    t_span = gb_u64(len_L) + (R_end - L_end);
                } else if (!has_sj[0] && sj_cnt[1] == 2U) {
                    if (L_end > m_g0[1] + gb_u64(sj_sp[1])) return;
                    t_span = (R_beg - L_beg) + gb_u64(len_R);
                } else return;
            } else if (has_sj[0] && !has_sj[1]) {
                if (L_end > R_beg) { if (R_beg < m_g1[0]) return; t_span = gb_u64(len_L) + (R_end - L_end); }
                else { if ((R_beg - L_end) > 580000ULL) return; t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R); }
            } else if (!has_sj[0] && has_sj[1]) {
                gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                if (L_end > R_beg) { if (L_end > R_d_end) return; t_span = (R_beg - L_beg) + gb_u64(len_R); }
                else { if ((R_beg - L_end) > 580000ULL) return; t_span = (R_beg - L_beg) + gb_u64(len_R); }
            } else {
                if (same_intron_1) { t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]); }
                else {
                    gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                    if (R_beg < m_g1[0] || L_end > R_d_end) return;
                    if (L_end < R_beg && (R_beg - L_end) > 580000ULL) return;
                    t_span = gb_u64(sj_sp[0]) + (R_d_end - m_g1[0]) + gb_u64(len_R - sj_sp[1]);
                }
            }
            gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
            if (sj_cnt[0] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                            0U, len_L, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                            sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                            vec64_en, mm_l, c_l0, c_r0)) return;
            } else if (has_sj[0]) {
                if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                           0U, len_L, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], false,
                                           mate_rmin[0], mate_rmax[0], vec64_en, mm_l, c_l0, c_r0)) return;
            } else {
                if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                             0U, m_g0[0], len_L, mate_rmin[0], mate_rmax[0],
                                             vec64_en, mm_l, c_l0, c_r0)) return;
            }
            if (sj_cnt[1] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                            r_off_R, len_R, sj_sp[1], sj2_sp[1], m_g0[1], m_g1[1], m_g2[1],
                                            sj_mot[1], sj2_mot[1], mate_rmin[1], mate_rmax[1],
                                            vec64_en, mm_r, c_l1, c_r1)) return;
            } else if (has_sj[1]) {
                if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                           r_off_R, len_R, sj_sp[1], m_g0[1], m_g1[1], sj_mot[1], false,
                                           mate_rmin[1], mate_rmax[1], vec64_en, mm_r, c_l1, c_r1)) return;
            } else {
                if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                             r_off_R, m_g0[1], len_R, mate_rmin[1], mate_rmax[1],
                                             vec64_en, mm_r, c_l1, c_r1)) return;
            }
            if (!verify_spurious_in_win(0U, len_L, 0U, mm_l, c_l0, c_r0) ||
                !verify_spurious_in_win(1U, len_R, r_off_R, mm_r, c_l1, c_r1)) return;
            gb_u32 tot_mm = gb_u32(mm_l) + gb_u32(mm_r);
            if (tot_mm > 10U) return;
            gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1);
            gb_u32 kept_tot = (len_L + len_R > tot_clip) ? (len_L + len_R - tot_clip) : 0U;
            gb_u64 gpen_span = (spl_rt_ok && !same_intron_1)
                ? ((max(L_end, R_end) > min(L_beg, R_beg)) ? (max(L_end, R_end) - min(L_beg, R_beg)) : gb_u64(len_L + len_R))
                : t_span;
            gb_u32 gpen_main = g_pen_u64(gpen_span);
            gb_u32 ow_cap = (kept_tot > 2U * tot_mm + gpen_main + 1U) ? (kept_tot - 2U * tot_mm - gpen_main - 1U) : 0U;
            if (has_ow_eff && (ow_cap == 0U || sm_ow_ub >= ow_cap)) return;
            gb_u64 L_beg_c = m_g0[0] + gb_u64(c_l0), L_end_c = L_end - gb_u64(c_r0);
            gb_u64 R_beg_c = m_g0[1] + gb_u64(c_l1), R_end_c = R_end - gb_u64(c_r1);
            gb_u32 inv_flag = 0U;
            if (L_beg_c > R_beg_c || L_end_c > R_end_c || (spl_rt_ok && !same_intron_1)) {
                if ((!same_intron_1 && !spl_rt_ok) || R_beg_c + 120ULL < L_beg_c || R_end_c + 120ULL < L_end_c) return;
                inv_flag = 2U;
            }
            sum.fast_str = gb_u8(s0_str);
            sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[1];
            sum.fast_len_left = gb_u16(len_L); sum.fast_len_right = gb_u16(len_R);
            sum.fast_mm_left = mm_l; sum.fast_mm_right = mm_r;
            sum.fast_novel_flags = 0U; sum.fast_sj_id0 = sj_id[0]; sum.fast_sj_id1 = sj_id[1];
            sum.fast_sj_split0 = gb_u16(sj_sp[0]); sum.fast_sj_split1 = gb_u16(sj_sp[1]);
            sum.fast_t_span = gb_u32(t_span);
            sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = c_l1; sum.fast_clip_r1 = c_r1;
            sum.fast_sj2_id0 = sj2_id[0]; sum.fast_sj2_id1 = sj2_id[1];
            sum.fast_sj2_split0 = gb_u16(sj2_sp[0]); sum.fast_sj2_split1 = gb_u16(sj2_sp[1]);
            gb_u32 tail_no_chim = 0U;
            if (tot_mm <= 6U) {
                auto range_bad = [&](gb_u32 aln_lo, gb_u32 aln_hi) -> bool {
                    gb_u32 p0 = (s0_str == 0U) ? aln_lo : (l_read - aln_hi);
                    gb_u32 p1 = (s0_str == 0U) ? aln_hi : (l_read - aln_lo);
                    return has_ow_in_range(p0, p1);
                };
                bool b0 = (c_l0 > 0U) && range_bad(0U, gb_u32(c_l0));
                bool b1 = (c_r0 > 0U) && range_bad(len_L - gb_u32(c_r0), len_L);
                bool b2 = (c_l1 > 0U) && range_bad(r_off_R, r_off_R + gb_u32(c_l1));
                bool b3 = (c_r1 > 0U) && range_bad(l_read - gb_u32(c_r1), l_read);
                if (!b0 && !b1 && !b2 && !b3) tail_no_chim = 4U;
            }
            if (n_ow == 0U) {
                gb_u32 no_chim_flag = (!has_ow_eff || sm_ow_ub < 12U) ? 1U : 0U;
                sum.fast_ok = 2U;
                sum.fast_pad = 0x80000000U | ((sm_ow_ub & 0x3FFFU) << 16U) | (sm_ow_ub & 0xFFFFU);
                sum.fast_pad2 = no_chim_flag | inv_flag | tail_no_chim;
            } else {
                tg_ow_req[1] = 2U;
                tg_ow_req[2] = inv_flag | tail_no_chim;
                tg_ow_req[0] = ow_cap;
            }
        }
    }
    }();
    // Phase 2c (All 32 lanes, e37p48b): ONLY runs for valid main windows with n_ow > 0, early-exiting at ow_cap!
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const gb_u32 ow_cap_req = tg_ow_req[0];
    if (ow_cap_req == 0U) return;
    if (n_ow > 0U) {
        device const gb_u8* read_seq = seq_flat + read_off;
        device const gb_u8* G_base   = g1_base + meta.g_pad_offset;
        auto eval_diag_kadane_max = [&](gb_u32 ws, gb_u32 f_idx, gb_u64 diag_g, gb_u32 stop_at) -> gb_u32 {
            gb_u32 m_lo = 0U, m_hi = l_read;
            if (!is_se) {
                gb_u32 ws_lfrag = (ws == 0U) ? 0U : 1U;
                gb_u32 ws_len_L = (ws == 0U) ? l_m0 : l_m1;
                if (f_idx == ws_lfrag) { m_lo = 0U; m_hi = ws_len_L; }
                else                   { m_lo = ws_len_L + 1U; m_hi = l_read; }
            }
            gb_u32 m_len = m_hi - m_lo;
            if (diag_g + gb_u64(m_hi) > sj_lim) return m_len + 32U;
            int cur = 0, best = 0;
            const int stop_i = int(stop_at);
            gb_u32 rpos = m_lo;
            while (rpos + 4U <= m_hi) {
                if (cur + int(m_hi - rpos) <= best) return gb_u32(best);
                uchar4 gv4 = uchar4(*(device const packed_uchar4*)(G_base + diag_g + gb_u64(rpos)));
                uchar4 rv4 = (ws == 0U)
                    ? uchar4(*(device const packed_uchar4*)(read_seq + rpos))
                    : uchar4(*(device const packed_uchar4*)(read_seq + (l_read - 4U - rpos)));
                uchar4 r4 = (ws == 0U) ? rv4 : uchar4(complement_base(rv4[3]), complement_base(rv4[2]), complement_base(rv4[1]), complement_base(rv4[0]));
                gb_u32 rv_u = as_type<gb_u32>(r4);
                gb_u32 gv_u = as_type<gb_u32>(gv4);
                if (((rv_u | gv_u) & 0xFCFCFCFCU) == 0U && rv_u == gv_u) {
                    cur += 4;
                    if (cur > best) best = cur;
                } else {
                    for (int bi = 0; bi < 4; ++bi) {
                        gb_u8 rv = r4[bi];
                        gb_u8 gv = gv4[bi];
                        if (gv >= 5U) { cur = 0; }
                        else {
                            int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                            cur += sc;
                            if (cur < 0) cur = 0;
                            if (cur > best) best = cur;
                        }
                    }
                }
                if (best >= stop_i) return stop_at;
                rpos += 4U;
            }
            for (; rpos < m_hi; ++rpos) {
                if (cur + int(m_hi - rpos) <= best) break;
                gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                gb_u8 gv = G_base[diag_g + gb_u64(rpos)];
                if (gv >= 5U) { cur = 0; continue; }
                int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                cur += sc;
                if (cur < 0) cur = 0;
                if (cur > best) best = cur;
            }
            return gb_u32(best);
        };
        gb_u32 any_hit_cap = 0U;
        for (gb_u32 w_base = 0U; w_base < n_ow; w_base += 32U) {
            gb_u32 w = w_base + lane;
            gb_u32 hit = 0U;
            if (w < n_ow) {
                gb_u32 cp_w = atomic_load_explicit(&tg_ow_cnt[simd_id][w], memory_order_relaxed);
                gb_u32 ws = (cp_w >> 16U) & 1U;
                gb_u32 c0 = cp_w & 0xFFU;
                gb_u32 c1 = is_se ? 0U : ((cp_w >> 8U) & 0xFFU);
                gb_u32 ub0 = 0U, ub1 = 0U;
                if (is_se) {
                    if (c0 == 0U) {
                        ub0 = 0U;
                    } else if (c0 <= 4U) {
                        gb_u32 cap_k = (ow_cap_req < l_read) ? ow_cap_req : l_read;
                        gb_u32 sum_k = 2U * (c0 - 1U);
                        if (sum_k >= cap_k) { sum_k = cap_k; }
                        else {
                            for (gb_u32 k = 0U; k < c0; ++k) {
                                gb_u64 dg = atomic_load_explicit(&tg_ow_hitg[simd_id][w][k], memory_order_relaxed);
                                sum_k += eval_diag_kadane_max(ws, 0U, dg, cap_k - sum_k);
                                if (sum_k >= cap_k) { sum_k = cap_k; break; }
                            }
                        }
                        ub0 = sum_k;
                    } else {
                        ub0 = l_read + 2U * ((c0 - 1U < 8U) ? (c0 - 1U) : 8U);
                    }
                    if (ub0 >= ow_cap_req) hit = 1U;
                } else {
                    if (c0 == 0U) ub0 = 0U;
                    else if (c0 <= 2U) {
                        gb_u32 max_m0 = l_m0 + 2U * (c0 - 1U);
                        gb_u32 cap_k = (ow_cap_req < max_m0) ? ow_cap_req : max_m0;
                        gb_u32 sum_k = 2U * (c0 - 1U);
                        if (sum_k >= cap_k) { sum_k = cap_k; }
                        else {
                            for (gb_u32 k = 0U; k < c0; ++k) {
                                gb_u64 dg = atomic_load_explicit(&tg_ow_hitg[simd_id][w][k], memory_order_relaxed);
                                sum_k += eval_diag_kadane_max(ws, 0U, dg, cap_k - sum_k);
                                if (sum_k >= cap_k) { sum_k = cap_k; break; }
                            }
                        }
                        ub0 = sum_k;
                    } else ub0 = l_m0 + 2U * ((c0 - 1U < 8U) ? (c0 - 1U) : 8U);
                    if (ub0 >= ow_cap_req) {
                        hit = 1U;
                    } else {
                        gb_u32 rem_cap = ow_cap_req - ub0;
                        if (c1 == 0U) ub1 = 0U;
                        else if (c1 <= 2U) {
                            gb_u32 max_m1 = l_m1 + 2U * (c1 - 1U);
                            gb_u32 cap_k = (rem_cap < max_m1) ? rem_cap : max_m1;
                            gb_u32 sum_k = 2U * (c1 - 1U);
                            if (sum_k >= cap_k) { sum_k = cap_k; }
                            else {
                                for (gb_u32 k = 0U; k < c1; ++k) {
                                    gb_u64 dg = atomic_load_explicit(&tg_ow_hitg[simd_id][w][2U + k], memory_order_relaxed);
                                    sum_k += eval_diag_kadane_max(ws, 1U, dg, cap_k - sum_k);
                                    if (sum_k >= cap_k) { sum_k = cap_k; break; }
                                }
                            }
                            ub1 = sum_k;
                        } else ub1 = l_m1 + 2U * ((c1 - 1U < 8U) ? (c1 - 1U) : 8U);
                        if (ub0 + ub1 >= ow_cap_req) hit = 1U;
                    }
                }
                gb_u32 ub_m1 = (ub0 >= ub1) ? ub0 : ub1;
                tg_out_pk[simd_id][w] = ((ub0 + ub1) & 0xFFFFU) | ((ub_m1 & 0x3FFFU) << 16U);
            }
            if (simd_max(hit) != 0U) { any_hit_cap = 1U; break; }
        }
        if (any_hit_cap != 0U) {
            if (lane == 0U && !is_se && tg_ow_req[1] == 1U) summaries[r_idx].fast_pad = 25U;
            return;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Phase 3b (Lane 0): Reduce max_ow_ub / second_max_ow_ub / max_ow_m1 and finalize summary
    if (lane == 0U) {
        const gb_u32 sm_ub_b = sm_ow_ub;
        gb_u32 max_ow_ub = sm_ub_b;
        gb_u32 second_max_ow_ub = sm_ub_b;
        gb_u32 max_ow_m1 = sm_ub_b;
        for (gb_u32 w = 0U; w < n_ow; ++w) {
            gb_u32 wpk = tg_out_pk[simd_id][w];
            gb_u32 wub = wpk & 0xFFFFU;
            gb_u32 wm1 = (wpk >> 16U) & 0x3FFFU;
            if (wub > max_ow_ub) { second_max_ow_ub = max_ow_ub; max_ow_ub = wub; }
            else if (wub > second_max_ow_ub) { second_max_ow_ub = wub; }
            if (wm1 > max_ow_m1) max_ow_m1 = wm1;
        }
        const bool has_ow_eff = (n_ow > 0U || sm_ub_b > 0U);
        const gb_u32 no_chim_flag = (!has_ow_eff || max_ow_ub < 12U) ? 1U : 0U;
        if (!is_se) {
            summaries[r_idx].fast_ok = gb_u8(tg_ow_req[1]);
            summaries[r_idx].fast_pad = 0x80000000U | ((max_ow_m1 & 0x3FFFU) << 16U) | (max_ow_ub & 0xFFFFU);
            summaries[r_idx].fast_pad2 = no_chim_flag | tg_ow_req[2];
        } else {
            const gb_u32 se_fl = tg_ow_req[2];
            const bool tails_clean = (se_fl & 1U) != 0U;
            const bool is_contig = (se_fl & 4U) != 0U;
            const gb_u32 n_sj = (se_fl >> 8U) & 0xFFU;
            const gb_u32 mm_l = (se_fl >> 16U) & 0xFFU;
            const gb_u32 c_l0 = tg_ow_req[3] & 0xFFFFU;
            const gb_u32 c_r0 = tg_ow_req[3] >> 16U;
            const gb_u32 kept_tot = (l_read > c_l0 + c_r0) ? (l_read - c_l0 - c_r0) : 0U;
            gb_u32 se_mnc_why = 0U;
            const gb_u32 se_sj_sp_out    = tg_se_out[0] & 0xFFFFU;
            const gb_u32 se_sj2_sp_out   = tg_se_out[0] >> 16U;
            const gb_u32 se_max_sub_out  = tg_se_out[1];
            const gb_u32 se_sg_len_out   = tg_se_out[2];
            const gb_u64 se_m_g0_out     = gb_u64(tg_se_out[3]);
            const gb_u64 se_m_g1_out     = gb_u64(tg_se_out[4]);
            const gb_u64 se_m_g2_out     = gb_u64(tg_se_out[5]);
            const gb_u8  se_cand_cnt_out = gb_u8(tg_se_out[6] & 0xFFU);
            const bool   se_cand_ovf_out = (tg_se_out[6] & 0x100U) != 0U;
            gb_u32 tail_no_chim = 0U;
            if (mm_l <= 10U) {
                bool all_cand_main = !se_cand_ovf_out;
                if (all_cand_main && !is_contig) {
                    for (gb_u8 k = 0U; k < se_cand_cnt_out; ++k) {
                        gb_u32 gl = tg_out_g[simd_id][k];
                        if (gl == gb_u32(se_m_g0_out)) continue;
                        if (gb_u64(gl) + gb_u64(se_sj_sp_out) == se_m_g1_out) continue;
                        if (n_sj == 2U && gb_u64(gl) + gb_u64(se_sj2_sp_out) == se_m_g2_out) continue;
                        all_cand_main = false;
                        break;
                    }
                }
                bool fast_clean = is_contig
                    ? (tails_clean && mm_l <= 3U && ((c_l0 <= 16U && c_r0 <= 16U) || (!se_cand_ovf_out && se_cand_cnt_out <= 1U)))
                    : (tails_clean && mm_l <= 3U && all_cand_main);
                if (fast_clean) {
                    tail_no_chim = 4U;
                } else if (no_chim_flag == 0U) {
                    bool safe_se = [&]() -> bool {
                        if (n_ow == 0U || n_ow > 64U) { se_mnc_why = 2U; return false; }
                        gb_u32 g_fl = (se_sg_len_out > 1U) ? (31U - clz(se_sg_len_out)) : 0U;
                        gb_u32 log2_pen = (g_fl + 2U) >> 2U;
                        gb_u32 m_sc = (kept_tot + 2U * n_sj > 2U * mm_l + log2_pen) ? (kept_tot + 2U * n_sj - 2U * mm_l - log2_pen) : 0U;
                        gb_u32 drop_thr = (l_read > 20U) ? (l_read - 20U) : 0U;
                        gb_u32 min_chim_lb = (m_sc + 1U > drop_thr) ? (m_sc + 1U) : drop_thr;
                        if (se_cand_ovf_out || se_cand_cnt_out > 0U) {
                            if (se_cand_ovf_out) { se_mnc_why = 1U; return false; }
                            for (gb_u8 k = 0U; k < se_cand_cnt_out; ++k) {
                                gb_u32 gl = tg_out_g[simd_id][k];
                                if (gl == gb_u32(se_m_g0_out)) continue;
                                if (!is_contig && gb_u64(gl) + gb_u64(se_sj_sp_out) == se_m_g1_out) continue;
                                if (n_sj == 2U && gb_u64(gl) + gb_u64(se_sj2_sp_out) == se_m_g2_out) continue;
                                gb_u32 cp = tg_out_g[simd_id][16U + k];
                                gb_u32 cr0 = cp & 0x3FFU, cr1 = (cp >> 10U) & 0x3FFU;
                                if ((c_l0 >= 17U && cr0 < c_l0) || (c_r0 >= 17U && cr1 > l_read - c_r0) ||
                                    (!is_contig && (se_max_sub_out + (cr1 > cr0 ? (cr1 - cr0) : 0U) + 16U >= min_chim_lb))) {
                                    se_mnc_why = 1U; return false;
                                }
                            }
                        }
                        gb_u32 need_fl = 0U;
                        if (max_ow_ub + second_max_ow_ub >= min_chim_lb) {
                            if (l_read > 320U || 2U * sm_ub_b >= min_chim_lb) { se_mnc_why = 3U; return false; }
                            need_fl |= 4U;
                        }
                        gb_u32 need_e0 = 0xFFFFU, need_e1 = 0xFFFFU, need_e01 = 0xFFFFU, need_e12 = 0xFFFFU, sp1_pack = 0U;
                        if (!is_contig && (se_max_sub_out + max_ow_ub >= min_chim_lb)) {
                            if (n_sj != 1U && n_sj != 2U) { se_mnc_why = 4U; return false; }
                            gb_u32 sp0 = se_sj_sp_out;
                            device const gb_u8* rseq0 = seq_flat + read_off;
                            device const gb_u8* G0 = g1_base + meta.g_pad_offset;
                            auto ext_max_sc = [&](gb_u64 dg, gb_u32 s_r, gb_u32 e_r, bool fwd) -> gb_u32 {
                                if (dg + gb_u64(l_read) > sj_lim) return fwd ? (e_r - s_r) : s_r;
                                int cur = 0, best = 0;
                                if (fwd) {
                                    for (gb_u32 r = s_r; r < e_r; ++r) {
                                        gb_u8 rv = (s0_str == 0U) ? rseq0[r] : complement_base(rseq0[l_read - 1U - r]);
                                        gb_u8 gv = G0[dg + gb_u64(r)];
                                        if (gv >= 5U) break;
                                        cur += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                        if (cur > best) best = cur;
                                    }
                                } else {
                                    for (gb_u32 d = 0U; d < s_r; ++d) {
                                        gb_u32 r = s_r - 1U - d;
                                        gb_u8 rv = (s0_str == 0U) ? rseq0[r] : complement_base(rseq0[l_read - 1U - r]);
                                        gb_u8 gv = G0[dg + gb_u64(r)];
                                        if (gv >= 5U) break;
                                        cur += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                        if (cur > best) best = cur;
                                    }
                                }
                                return gb_u32(best);
                            };
                            if (n_sj == 1U) {
                                gb_u32 e0 = (sp0 > c_l0) ? (sp0 - c_l0) : 0U;
                                gb_u32 e1 = (l_read > sp0 + c_r0) ? (l_read - sp0 - c_r0) : 0U;
                                gb_u32 e0_lp = (e0 > 1U) ? (((31U - clz(e0)) + 2U) >> 2U) : 0U;
                                gb_u32 e1_lp = (e1 > 1U) ? (((31U - clz(e1)) + 2U) >> 2U) : 0U;
                                gb_u32 e0_ub = (e0 > e0_lp) ? (e0 - e0_lp) : 0U;
                                gb_u32 e1_ub = (e1 > e1_lp) ? (e1 - e1_lp) : 0U;
                                gb_u32 e0_ext = (sp0 < l_read) ? ext_max_sc(se_m_g0_out, sp0, l_read, true) : 0U;
                                gb_u32 e1_ext = (sp0 > 0U && se_m_g1_out >= gb_u64(sp0)) ? ext_max_sc(se_m_g1_out - gb_u64(sp0), sp0, 0U, false) : sp0;
                                gb_u32 e0_tot = e0_ub + e0_ext;
                                gb_u32 e1_tot = e1_ub + e1_ext;
                                need_e0 = (min_chim_lb + 1U > e0_tot) ? (min_chim_lb + 1U - e0_tot) : 1U;
                                need_e1 = (min_chim_lb + 1U > e1_tot) ? (min_chim_lb + 1U - e1_tot) : 1U;
                            } else {
                                gb_u32 sp1 = se_sj2_sp_out;
                                if (sp1 <= sp0 || sp1 >= l_read) { se_mnc_why = 4U; return false; }
                                sp1_pack = sp1;
                                gb_u32 e0 = (sp0 > c_l0) ? (sp0 - c_l0) : 0U;
                                gb_u32 e1 = sp1 - sp0;
                                gb_u32 e2 = (l_read > sp1 + c_r0) ? (l_read - sp1 - c_r0) : 0U;
                                gb_u32 e0_lp = (e0 > 1U) ? (((31U - clz(e0)) + 2U) >> 2U) : 0U;
                                gb_u32 e1_lp = (e1 > 1U) ? (((31U - clz(e1)) + 2U) >> 2U) : 0U;
                                gb_u32 e2_lp = (e2 > 1U) ? (((31U - clz(e2)) + 2U) >> 2U) : 0U;
                                gb_u32 e01_len = e0 + e1;
                                gb_u32 e12_len = e1 + e2;
                                gb_u32 e01_lp = (e01_len > 1U) ? (((31U - clz(e01_len)) + 2U) >> 2U) : 0U;
                                gb_u32 e12_lp = (e12_len > 1U) ? (((31U - clz(e12_len)) + 2U) >> 2U) : 0U;
                                gb_u32 e0_ub = (e0 > e0_lp) ? (e0 - e0_lp) : 0U;
                                gb_u32 e1_ub = (e1 > e1_lp) ? (e1 - e1_lp) : 0U;
                                gb_u32 e2_ub = (e2 > e2_lp) ? (e2 - e2_lp) : 0U;
                                gb_u32 e01_ub = (e01_len + 2U > e01_lp) ? (e01_len + 2U - e01_lp) : 0U;
                                gb_u32 e12_ub = (e12_len + 2U > e12_lp) ? (e12_len + 2U - e12_lp) : 0U;
                                gb_u32 e0_ext = (sp0 < l_read) ? ext_max_sc(se_m_g0_out, sp0, l_read, true) : 0U;
                                gb_u32 e1_ext_l = (sp0 > 0U && se_m_g1_out >= gb_u64(sp0)) ? ext_max_sc(se_m_g1_out - gb_u64(sp0), sp0, 0U, false) : sp0;
                                gb_u32 e1_ext_r = (sp1 < l_read && se_m_g1_out >= gb_u64(sp0)) ? ext_max_sc(se_m_g1_out - gb_u64(sp0), sp1, l_read, true) : (l_read - sp1);
                                gb_u32 e2_ext = (sp1 > 0U && se_m_g2_out >= gb_u64(sp1)) ? ext_max_sc(se_m_g2_out - gb_u64(sp1), sp1, 0U, false) : sp1;
                                gb_u32 e0_tot = e0_ub + e0_ext;
                                gb_u32 e2_tot = e2_ub + e2_ext;
                                gb_u32 e1_mid = e1_ub + e1_ext_l + e1_ext_r;
                                gb_u32 e01_tot = max(e0_tot, max(e01_ub + e1_ext_r, e1_mid));
                                gb_u32 e12_tot = max(e2_tot, max(e12_ub + e1_ext_l, e1_mid));
                                need_e0  = (min_chim_lb > e0_tot)  ? (min_chim_lb - e0_tot)  : 1U;
                                need_e01 = (min_chim_lb > e01_tot) ? (min_chim_lb - e01_tot) : 1U;
                                need_e1  = (min_chim_lb > e2_tot)  ? (min_chim_lb - e2_tot)  : 1U;
                                need_e12 = (min_chim_lb > e12_tot) ? (min_chim_lb - e12_tot) : 1U;
                            }
                            need_fl |= 2U;
                        }
                        gb_u32 max_allow_k = ((drop_thr > m_sc) ? (drop_thr - m_sc) : 1U) + 1U;
                        if (!(tails_clean || (c_l0 <= 16U && c_r0 <= 16U) || (min(c_l0, c_r0) > 28U + 2U * n_sj))) {
                            need_fl |= 1U;
                        }
                        if (need_fl == 0U) return true;
                        gb_u32 min_need = 0xFFFFU;
                        if (need_fl & 1U) min_need = min(min_need, max_allow_k);
                        if (need_fl & 2U) min_need = min(min_need, min(min(need_e0, need_e01), min(need_e1, need_e12)));
                        tg_se_tail[0] = need_fl;
                        tg_se_tail[1] = c_l0;
                        tg_se_tail[2] = c_r0;
                        tg_se_tail[3] = max_allow_k;
                        tg_se_tail[4] = (se_sj_sp_out & 0xFFFFU) | ((sp1_pack & 0xFFFFU) << 16U);
                        tg_se_tail[5] = (need_e0 & 0xFFFFU) | ((need_e01 & 0xFFFFU) << 16U);
                        tg_se_tail[6] = (need_e1 & 0xFFFFU) | ((need_e12 & 0xFFFFU) << 16U);
                        tg_se_tail[7] = min_need;
                        tg_out_g[0][84] = min_chim_lb;
                        tg_out_g[0][85] = sm_ub_b;
                        tg_out_g[0][86] = (min_chim_lb > max_ow_ub) ? (min_chim_lb - max_ow_ub) : 1U;
                        return false;
                    }();
                    if (safe_se) tail_no_chim = 4U;
                }
            } else { se_mnc_why = 1U; }
            gb_u32 single_ow_flag = (n_ow <= 1U) ? 8U : 0U;
            summaries[r_idx].fast_ok = gb_u8(tg_ow_req[1]);
            summaries[r_idx].fast_pad = 0x80000000U | (se_mnc_why << 20U) | (max_ow_ub & 0xFFFFU);
            summaries[r_idx].fast_pad2 = no_chim_flag | tail_no_chim | single_ow_flag;
        }
    }
    if (is_se) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_se_tail[0] != 0U) {
            const gb_u32 need_fl = tg_se_tail[0];
            const gb_u32 c_l0 = tg_se_tail[1];
            const gb_u32 c_r0 = tg_se_tail[2];
            const gb_u32 max_allow_k = tg_se_tail[3];
            const gb_u32 sp0 = tg_se_tail[4] & 0xFFFFU;
            const gb_u32 sp1 = tg_se_tail[4] >> 16U;
            const gb_u32 need_e0  = tg_se_tail[5] & 0xFFFFU;
            const gb_u32 need_e01 = tg_se_tail[5] >> 16U;
            const gb_u32 need_e1  = tg_se_tail[6] & 0xFFFFU;
            const gb_u32 need_e12 = tg_se_tail[6] >> 16U;
            const gb_u32 min_need = tg_se_tail[7];
            device const gb_u8* read_seq = seq_flat + read_off;
            device const gb_u8* G_base   = g1_base + meta.g_pad_offset;
            auto anchored_tail_ge17 = [&](gb_u32 ws, gb_u64 diag_g, gb_u32 len, bool is_right) -> gb_u32 {
                if (len < 17U) return 0U;
                if (diag_g + gb_u64(l_read) > sj_lim) return len + 32U;
                int cur = 0, best = 0;
                for (gb_u32 d = 0U; d < len; ++d) {
                    gb_u32 rpos = is_right ? (l_read - len + d) : (len - 1U - d);
                    gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                    gb_u8 gv = G_base[diag_g + gb_u64(rpos)];
                    if (gv >= 5U) break;
                    int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                    cur += sc;
                    if (d + 1U >= 17U && cur > best) best = cur;
                }
                return gb_u32(best);
            };
            auto anchored_multi_ge17 = [&](gb_u32 ws, thread const gb_u32 dgs[4], gb_u32 c0, gb_u32 len, bool is_right, gb_u32 thr) -> bool {
                if (len < 17U) return false;
                short dp[4];
                if (is_right) {
                    gb_u32 p = 0U;
                    for (gb_u32 k = 0U; k < c0; ++k) {
                        if (gb_u64(dgs[k]) + gb_u64(l_read) > sj_lim) return true;
                        while (p < k && dgs[p] + 21U <= dgs[k]) ++p;
                        dp[k] = short(2U * p);
                    }
                } else {
                    gb_u32 p = c0;
                    for (gb_u32 kk = 0U; kk < c0; ++kk) {
                        gb_u32 k = c0 - 1U - kk;
                        if (gb_u64(dgs[k]) + gb_u64(l_read) > sj_lim) return true;
                        while (p > k + 1U && dgs[p - 1U] >= dgs[k] + 21U) --p;
                        dp[k] = short(2U * (c0 - p));
                    }
                }
                const short thr_i = short(thr);
                for (gb_u32 d = 0U; d < len; ++d) {
                    gb_u32 rpos = is_right ? (l_read - len + d) : (len - 1U - d);
                    gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                    short ndp[4];
                    short best_all = dp[0];
                    if (d > 0U) { for (gb_u32 k = 1U; k < c0; ++k) if (dp[k] > best_all) best_all = dp[k]; }
                    short pen_tr = short(best_all - 4);
                    if (is_right) {
                        gb_u32 p = 0U;
                        short best_intr = -10000;
                        for (gb_u32 k = 0U; k < c0; ++k) {
                            short bv = dp[k];
                            if (d > 0U) {
                                while (p < k && dgs[p] + 21U <= dgs[k]) { if (dp[p] > best_intr) best_intr = dp[p]; ++p; }
                                if (best_intr + 2 > bv) bv = short(best_intr + 2);
                                if (pen_tr > bv) bv = pen_tr;
                            }
                            gb_u8 gv = G_base[gb_u64(dgs[k]) + gb_u64(rpos)];
                            short sc = (gv >= 5U) ? short(-1000) : (((rv | gv) >= 4U) ? short(0) : ((rv == gv) ? short(1) : short(-1)));
                            ndp[k] = short(bv + sc);
                        }
                    } else {
                        gb_u32 p = c0;
                        short best_intr = -10000;
                        for (gb_u32 kk = 0U; kk < c0; ++kk) {
                            gb_u32 k = c0 - 1U - kk;
                            short bv = dp[k];
                            if (d > 0U) {
                                while (p > k + 1U && dgs[p - 1U] >= dgs[k] + 21U) { --p; if (dp[p] > best_intr) best_intr = dp[p]; }
                                if (best_intr + 2 > bv) bv = short(best_intr + 2);
                                if (pen_tr > bv) bv = pen_tr;
                            }
                            gb_u8 gv = G_base[gb_u64(dgs[k]) + gb_u64(rpos)];
                            short sc = (gv >= 5U) ? short(-1000) : (((rv | gv) >= 4U) ? short(0) : ((rv == gv) ? short(1) : short(-1)));
                            ndp[k] = short(bv + sc);
                        }
                    }
                    for (gb_u32 k = 0U; k < c0; ++k) {
                        dp[k] = ndp[k];
                        if (d + 1U >= 17U && dp[k] >= thr_i) return true;
                    }
                }
                return false;
            };
            gb_u32 local_why = 0U;
            if (need_fl & 4U) {
                const gb_u32 min_chim_lb = tg_out_g[0][84];
                const gb_u32 sm_ub_ow    = tg_out_g[0][85];
                const gb_u32 ow2_w_min   = tg_out_g[0][86];
                const gb_u32 n_bins      = (l_read + 7U) >> 3U;
                for (gb_u32 b = lane; b < n_bins; b += 32U) {
                    atomic_store_explicit(&tg_ow_ps[b], sm_ub_ow, memory_order_relaxed);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                gb_u32 ow2_fail = 0U;
                for (gb_u32 w = lane; w < n_ow; w += 32U) {
                    gb_u32 wub = (tg_out_pk[simd_id][w] & 0xFFFFU);
                    if (wub < ow2_w_min) continue;
                    gb_u32 cp_w = atomic_load_explicit(&tg_ow_cnt[simd_id][w], memory_order_relaxed);
                    gb_u32 ws = (cp_w >> 16U) & 1U;
                    gb_u32 c0 = cp_w & 0xFFU;
                    if (c0 == 0U) continue;
                    if (c0 > 4U) { ow2_fail = 1U; break; }
                    gb_u32 dgs[4];
                    bool oob = false;
                    for (gb_u32 k = 0U; k < c0; ++k) {
                        dgs[k] = atomic_load_explicit(&tg_ow_hitg[simd_id][w][k], memory_order_relaxed);
                        if (gb_u64(dgs[k]) + gb_u64(l_read) > sj_lim) { oob = true; break; }
                    }
                    if (oob) { ow2_fail = 1U; break; }
                    short cur[4] = {0, 0, 0, 0}, best[4] = {0, 0, 0, 0};
                    for (gb_u32 r = 0U; r < l_read; ++r) {
                        gb_u8 rv = (ws == 0U) ? read_seq[r] : complement_base(read_seq[r]);
                        gb_u32 go = (ws == 0U) ? r : (l_read - 1U - r);
                        for (gb_u32 k = 0U; k < c0; ++k) {
                            gb_u8 gv = G_base[gb_u64(dgs[k]) + gb_u64(go)];
                            if (gv >= 5U) { cur[k] = 0; }
                            else {
                                short sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                cur[k] += sc;
                                if (cur[k] < 0) cur[k] = 0;
                                if (cur[k] > best[k]) best[k] = cur[k];
                            }
                        }
                        if ((r & 7U) == 7U || r + 1U == l_read) {
                            gb_u32 sp = 2U * (c0 - 1U);
                            for (gb_u32 k = 0U; k < c0; ++k) sp += gb_u32(best[k]);
                            gb_u32 cap_p = (r + 1U) + 2U * (c0 - 1U);
                            if (sp > cap_p) sp = cap_p;
                            atomic_fetch_max_explicit(&tg_ow_ps[r >> 3U], sp, memory_order_relaxed);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_max(ow2_fail) != 0U) {
                    local_why = 3U;
                } else {
                    for (gb_u32 b = lane; b < n_bins; b += 32U) {
                        tg_in_g[0][b] = atomic_load_explicit(&tg_ow_ps[b], memory_order_relaxed);
                        atomic_store_explicit(&tg_ow_ps[b], sm_ub_ow, memory_order_relaxed);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (gb_u32 w = lane; w < n_ow; w += 32U) {
                        gb_u32 wub = (tg_out_pk[simd_id][w] & 0xFFFFU);
                        if (wub < ow2_w_min) continue;
                        gb_u32 cp_w = atomic_load_explicit(&tg_ow_cnt[simd_id][w], memory_order_relaxed);
                        gb_u32 ws = (cp_w >> 16U) & 1U;
                        gb_u32 c0 = cp_w & 0xFFU;
                        if (c0 == 0U || c0 > 4U) continue;
                        gb_u32 dgs[4];
                        for (gb_u32 k = 0U; k < c0; ++k) dgs[k] = atomic_load_explicit(&tg_ow_hitg[simd_id][w][k], memory_order_relaxed);
                        short cur[4] = {0, 0, 0, 0}, best[4] = {0, 0, 0, 0};
                        for (gb_u32 d = 0U; d < l_read; ++d) {
                            gb_u32 r = l_read - 1U - d;
                            gb_u8 rv = (ws == 0U) ? read_seq[r] : complement_base(read_seq[r]);
                            gb_u32 go = (ws == 0U) ? r : (l_read - 1U - r);
                            for (gb_u32 k = 0U; k < c0; ++k) {
                                gb_u8 gv = G_base[gb_u64(dgs[k]) + gb_u64(go)];
                                if (gv >= 5U) { cur[k] = 0; }
                                else {
                                    short sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                    cur[k] += sc;
                                    if (cur[k] < 0) cur[k] = 0;
                                    if (cur[k] > best[k]) best[k] = cur[k];
                                }
                            }
                            if ((r & 7U) == 0U) {
                                gb_u32 ss = 2U * (c0 - 1U);
                                for (gb_u32 k = 0U; k < c0; ++k) ss += gb_u32(best[k]);
                                gb_u32 cap_s = (l_read - r) + 2U * (c0 - 1U);
                                if (ss > cap_s) ss = cap_s;
                                atomic_fetch_max_explicit(&tg_ow_ps[r >> 3U], ss, memory_order_relaxed);
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (gb_u32 b = lane; b < n_bins; b += 32U) {
                        if ((b + 1U) * 8U > 15U && b * 8U + 15U < l_read) {
                            gb_u32 pv = tg_in_g[0][b];
                            gb_u32 sv = atomic_load_explicit(&tg_ow_ps[b], memory_order_relaxed);
                            if (pv + sv >= min_chim_lb) ow2_fail = 1U;
                        }
                    }
                    if (simd_max(ow2_fail) != 0U) local_why = 3U;
                }
            }
            if (local_why == 0U && (need_fl & 3U) != 0U)
            for (gb_u32 w = lane; w < n_ow; w += 32U) {
                gb_u32 wub = (tg_out_pk[simd_id][w] & 0xFFFFU);
                if (wub < min_need) continue;
                gb_u32 cp_w = atomic_load_explicit(&tg_ow_cnt[simd_id][w], memory_order_relaxed);
                gb_u32 ws = (cp_w >> 16U) & 1U;
                gb_u32 c0 = cp_w & 0xFFU;
                if (c0 == 0U) continue;
                if (c0 > 4U) { local_why = 5U; break; }
                gb_u32 dgs[4];
                if (c0 == 1U) {
                    dgs[0] = atomic_load_explicit(&tg_ow_hitg[simd_id][w][0], memory_order_relaxed);
                } else {
                    for (gb_u32 k = 0U; k < c0; ++k) dgs[k] = atomic_load_explicit(&tg_ow_hitg[simd_id][w][k], memory_order_relaxed);
                    for (gb_u32 i = 1U; i < c0; ++i) {
                        gb_u32 key = dgs[i];
                        gb_u32 j = i;
                        while (j > 0U && dgs[j - 1U] > key) { dgs[j] = dgs[j - 1U]; --j; }
                        dgs[j] = key;
                    }
                }
                auto eval_side = [&](gb_u32 len, bool is_right, gb_u32 thr) -> bool {
                    if (len < 17U) return false;
                    if (c0 == 1U) {
                        if (len < thr) return false;
                        return anchored_tail_ge17(ws, gb_u64(dgs[0]), len, is_right) >= thr;
                    }
                    if (len + 2U * (c0 - 1U) < thr) return false;
                    return anchored_multi_ge17(ws, dgs, c0, len, is_right, thr);
                };
                auto kd_range = [&](gb_u64 dg, gb_u32 r_lo, gb_u32 r_hi, gb_u32 thr) -> bool {
                    if (r_lo >= r_hi || r_hi > l_read || (r_hi - r_lo) < thr) return false;
                    if (dg + gb_u64(l_read) > sj_lim) return true;
                    int cur = 0, best = 0;
                    for (gb_u32 rpos = r_lo; rpos < r_hi; ++rpos) {
                        gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                        gb_u8 gv = G_base[dg + gb_u64(rpos)];
                        if (gv >= 5U) { cur = 0; continue; }
                        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                        cur += sc;
                        if (cur < 0) cur = 0;
                        if (cur > best) { best = cur; if (gb_u32(best) >= thr) return true; }
                    }
                    return false;
                };
                if ((need_fl & 1U) && wub >= max_allow_k) {
                    gb_u32 cl_ow = (s0_str == ws) ? c_l0 : c_r0;
                    gb_u32 cr_ow = (s0_str == ws) ? c_r0 : c_l0;
                    if (eval_side(cl_ow, false, max_allow_k) || eval_side(cr_ow, true, max_allow_k)) {
                        local_why = (c0 == 1U) ? 6U : 7U;
                        break;
                    }
                }
                if (need_fl & 2U) {
                    bool same_s = (s0_str == ws);
                    if (sp1 == 0U) {
                        gb_u32 e0_len = (sp0 > c_l0) ? (sp0 - c_l0) : 0U;
                        gb_u32 e1_len = (l_read > sp0 + c_r0) ? (l_read - sp0 - c_r0) : 0U;
                        if (e0_len >= 17U && wub >= need_e0) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? sp0 : 0U;
                            gb_u32 r0_hi = same_s ? l_read : (l_read - sp0);
                            gb_u32 r1_lo = same_s ? 0U : (l_read - c_l0);
                            gb_u32 r1_hi = same_s ? c_l0 : l_read;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e0) || kd_range(dgs[0], r1_lo, r1_hi, need_e0)) {
                                local_why = 4U;
                                break;
                            }
                        }
                        if (e1_len >= 17U && wub >= need_e1) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? 0U : (l_read - sp0);
                            gb_u32 r0_hi = same_s ? sp0 : l_read;
                            gb_u32 r1_lo = same_s ? (l_read - c_r0) : 0U;
                            gb_u32 r1_hi = same_s ? l_read : c_r0;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e1) || kd_range(dgs[0], r1_lo, r1_hi, need_e1)) {
                                local_why = 4U;
                                break;
                            }
                        }
                    } else {
                        if (wub >= need_e0) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? sp0 : 0U;
                            gb_u32 r0_hi = same_s ? l_read : (l_read - sp0);
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e0)) { local_why = 4U; break; }
                        }
                        if (wub >= need_e01) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? sp1 : 0U;
                            gb_u32 r0_hi = same_s ? l_read : (l_read - sp1);
                            gb_u32 r1_lo = same_s ? 0U : (l_read - c_l0);
                            gb_u32 r1_hi = same_s ? c_l0 : l_read;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e01) || kd_range(dgs[0], r1_lo, r1_hi, need_e01)) { local_why = 4U; break; }
                        }
                        if (wub >= need_e1) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? 0U : (l_read - sp1);
                            gb_u32 r0_hi = same_s ? sp1 : l_read;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e1)) { local_why = 4U; break; }
                        }
                        if (wub >= need_e12) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? 0U : (l_read - sp0);
                            gb_u32 r0_hi = same_s ? sp0 : l_read;
                            gb_u32 r1_lo = same_s ? (l_read - c_r0) : 0U;
                            gb_u32 r1_hi = same_s ? l_read : c_r0;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e12) || kd_range(dgs[0], r1_lo, r1_hi, need_e12)) { local_why = 4U; break; }
                        }
                    }
                }
            }
            gb_u32 max_why = simd_max(local_why);
            if (lane == 0U) {
                if (max_why == 0U) summaries[r_idx].fast_pad2 |= 4U;
                else summaries[r_idx].fast_pad |= (max_why << 20U);
            }
        }
    }
}

kernel void star_mmp_compact_merged_kernel(
    device ReadSeedSummary* summaries      [[buffer(0)]],
    device const gb_u32* merged_parents    [[buffer(1)]],
    constant KernelDispatchFlags& kflags   [[buffer(2)]],
    device MergedIndirectHeader* ind_hdr   [[buffer(3)]],
    device gb_u32* active_merged_ids       [[buffer(4)]],
    device const gb_u32* read_perm         [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    bool need_emit = false;
    gb_u32 q_idx = 0U;
    if (tid < kflags.batch_read_count) {
        gb_u32 raw_q     = kflags.batch_read_offset + tid;
        q_idx            = (kflags.use_perm != 0U) ? read_perm[raw_q] : raw_q;
        gb_u32 p_info    = merged_parents[q_idx];
        gb_u32 parent_r  = p_info & 0xFFFFU;
        gb_u32 m_len_exp   = (p_info >> 16U) & 0x1FFFU;
        bool   can_skip    = (p_info >> 31U) != 0U;
        bool   can_skip_rt = ((p_info >> 30U) & 1U) != 0U;
        bool   can_skip_mm = ((p_info >> 29U) & 1U) != 0U;

        bool skipped = false;
        if (can_skip || can_skip_rt || can_skip_mm) {
            ReadSeedSummary p_sum = summaries[parent_r];
            gb_u32 tot_mm = gb_u32(p_sum.fast_mm_left) + gb_u32(p_sum.fast_mm_right);
            bool no_chim_p = ((p_sum.fast_pad2 & 1U) != 0U);
            bool do_skip = false;
            bool do_skip_nc = false;
            if (can_skip || can_skip_mm) {
                bool inner_clean = ((p_sum.fast_clip_r0 | p_sum.fast_clip_l1) == 0U) && ((p_sum.fast_pad2 & 2U) == 0U) && (p_sum.fast_t_span == m_len_exp);
                bool tail_ok   = ((p_sum.fast_pad2 & 4U) != 0U) && (tot_mm <= 1U) && (p_sum.fast_clip_l0 < 5U && p_sum.fast_clip_r1 < 5U) && (m_len_exp > gb_u32(p_sum.fast_clip_l0) + gb_u32(p_sum.fast_clip_r1) + 20U);
                gb_u32 c_out_sum = gb_u32(p_sum.fast_clip_l0) + gb_u32(p_sum.fast_clip_r1);
                gb_u32 l_min_m   = (p_sum.fast_len_left < p_sum.fast_len_right) ? gb_u32(p_sum.fast_len_left) : gb_u32(p_sum.fast_len_right);
                gb_u32 ow_ub_pe  = (p_sum.fast_pad & 0xFFFFU);
                gb_u32 ow_ub_m1  = (p_sum.fast_pad >> 16U) & 0x3FFFU;
                gb_u32 ow_ub_p   = (ow_ub_m1 > 0U && m_len_exp >= l_min_m) ? min(ow_ub_pe, ow_ub_m1 + (m_len_exp - l_min_m) + 2U) : ow_ub_pe;
                bool res_ow_ok = ((p_sum.fast_pad & 0x80000000U) != 0U) &&
                                 (p_sum.fast_ok == 1U || (p_sum.fast_ok == 2U && (ow_ub_p < 13U || c_out_sum == 0U))) &&
                                 (p_sum.fast_clip_l0 < 5U && p_sum.fast_clip_r1 < 5U) &&
                                 (c_out_sum == 0U || ow_ub_p < 13U || (c_out_sum + 2U * tot_mm < 20U)) &&
                                 (m_len_exp > c_out_sum + ow_ub_p + (p_sum.fast_ok == 2U ? 4U : (g_pen_u64(gb_u64(m_len_exp)) + 1U)) + 2U * tot_mm);
                gb_u32 non_ov_end = (m_len_exp > gb_u32(p_sum.fast_len_left)) ? (m_len_exp - gb_u32(p_sum.fast_len_left)) : 0U;
                bool mm_clip_ok   = (p_sum.fast_clip_l0 < 5U && p_sum.fast_clip_r1 < 5U) &&
                                    (gb_u32(p_sum.fast_clip_l0) <= non_ov_end && gb_u32(p_sum.fast_clip_r1) <= non_ov_end);
                gb_u32 l0_s = gb_u32(p_sum.fast_len_left);
                gb_u32 l1_s = gb_u32(p_sum.fast_len_right);
                gb_u32 m1_s = (m_len_exp > l1_s) ? (m_len_exp - l1_s) : 0U;
                gb_u32 m0_last_sp = (p_sum.fast_sj2_id0 != kNoSjId) ? gb_u32(p_sum.fast_sj2_split0) : gb_u32(p_sum.fast_sj_split0);
                bool ovh0_ok = (p_sum.fast_sj_id0 == kNoSjId) ||
                               (gb_u32(p_sum.fast_sj_split0) >= 15U && (m0_last_sp + 15U <= l0_s) &&
                                (p_sum.fast_sj2_id0 == kNoSjId || gb_u32(p_sum.fast_sj2_split0) >= gb_u32(p_sum.fast_sj_split0) + 35U));
                gb_u32 m1_last_sp = (p_sum.fast_sj2_id1 != kNoSjId) ? gb_u32(p_sum.fast_sj2_split1) : gb_u32(p_sum.fast_sj_split1);
                bool ovh1_ok = (p_sum.fast_sj_id1 == kNoSjId) ||
                               (gb_u32(p_sum.fast_sj_split1) >= 15U && (m1_last_sp + 15U <= l1_s) &&
                                (p_sum.fast_sj2_id1 == kNoSjId || gb_u32(p_sum.fast_sj2_split1) >= gb_u32(p_sum.fast_sj_split1) + 35U));
                bool mm_skip_ok = can_skip
                    ? (tot_mm == 0U || tail_ok || ((no_chim_p || res_ow_ok) && tot_mm <= 1U) ||
                       ((p_sum.fast_ok == 1U || p_sum.fast_ok == 2U) && (no_chim_p || res_ow_ok) && c_out_sum < 5U && tot_mm <= 3U))
                    : (((p_sum.fast_ok == 1U && mm_clip_ok &&
                         (no_chim_p || (res_ow_ok && ow_ub_p <= 45U && l_min_m > c_out_sum + ow_ub_p + 20U + 4U * tot_mm))) ||
                        (p_sum.fast_ok == 2U && c_out_sum == 0U &&
                         (no_chim_p || (res_ow_ok && tot_mm <= 3U && ow_ub_p <= 45U && l_min_m > ow_ub_p + 20U + 4U * tot_mm && ovh0_ok && ovh1_ok)))) &&
                       tot_mm <= 3U);
                bool skip_c = (p_sum.fast_ok == 1U) && inner_clean && mm_skip_ok;
                bool sj_compat = (p_sum.fast_sj_id0 == p_sum.fast_sj_id1 && p_sum.fast_sj2_id0 == p_sum.fast_sj2_id1);
                if (!sj_compat && (can_skip || can_skip_mm) && p_sum.fast_ok == 2U && inner_clean && m_len_exp >= l1_s && (l0_s + l1_s) >= m_len_exp) {
                    gb_u32 ov_beg = m_len_exp - l1_s;
                    gb_u32 ov_len = l0_s + l1_s - m_len_exp;
                    gb_u32 sj_end_m = 30U;
                    gb_u32 sj_ov_m  = no_chim_p ? 8U  : 12U;
                    bool m0_out = (p_sum.fast_sj_id0 == kNoSjId) ||
                                  (gb_u32(p_sum.fast_sj_split0) > sj_end_m && gb_u32(p_sum.fast_sj_split0) + sj_ov_m < ov_beg &&
                                   (p_sum.fast_sj2_id0 == kNoSjId || gb_u32(p_sum.fast_sj2_split0) + sj_ov_m < ov_beg));
                    gb_u32 m1_tail = (p_sum.fast_sj2_id1 != kNoSjId) ? (l1_s - gb_u32(p_sum.fast_sj2_split1)) : (l1_s - gb_u32(p_sum.fast_sj_split1));
                    bool m1_out = (p_sum.fast_sj_id1 == kNoSjId) ||
                                  (m1_tail > sj_end_m && gb_u32(p_sum.fast_sj_split1) > ov_len + sj_ov_m &&
                                   (p_sum.fast_sj2_id1 == kNoSjId || gb_u32(p_sum.fast_sj2_split1) > ov_len + sj_ov_m));
                    bool sh_r = (p_sum.fast_sj_id0 != kNoSjId && p_sum.fast_sj2_id0 == kNoSjId &&
                                 p_sum.fast_sj_id0 == p_sum.fast_sj_id1 && p_sum.fast_sj2_id1 != kNoSjId &&
                                 m1_tail > sj_end_m && gb_u32(p_sum.fast_sj2_split1) > ov_len + sj_ov_m);
                    bool sh_l = (p_sum.fast_sj2_id0 != kNoSjId && p_sum.fast_sj2_id0 == p_sum.fast_sj_id1 &&
                                 p_sum.fast_sj2_id1 == kNoSjId && gb_u32(p_sum.fast_sj_split0) > sj_end_m &&
                                 gb_u32(p_sum.fast_sj_split0) + sj_ov_m < ov_beg);
                    sj_compat = (m0_out && m1_out) || sh_r || sh_l;
                }
                bool spl_len_ok = (m_len_exp > c_out_sum) && ((m_len_exp - c_out_sum) >= 66U) && (((m_len_exp - c_out_sum) * 100U) >= (m_len_exp * 67U));
                bool skip_s = (p_sum.fast_ok == 2U) && inner_clean && sj_compat && mm_skip_ok && spl_len_ok;
                do_skip = (skip_c || skip_s);
            } else if (can_skip_rt && tot_mm <= 3U &&
                       m_len_exp > gb_u32(p_sum.fast_len_left) && p_sum.fast_len_left == p_sum.fast_len_right) {
                gb_u32 s0 = m_len_exp - gb_u32(p_sum.fast_len_left);
                gb_u32 n_ov_rt = (gb_u32(p_sum.fast_len_left) > s0) ? (gb_u32(p_sum.fast_len_left) - s0) : 0U;
                if ((p_sum.fast_pad2 & 2U) == 0U && p_sum.fast_mm_left == p_sum.fast_mm_right) {
                    gb_u32 ow_ub_pe0 = (p_sum.fast_pad & 0xFFFFU);
                    gb_u32 ow_ub_m10 = (p_sum.fast_pad >> 16U) & 0x3FFFU;
                    gb_u32 ow_ub_rt0 = (ow_ub_m10 > 0U) ? min(ow_ub_pe0, ow_ub_m10 + s0 + 2U) : ow_ub_pe0;
                    gb_u32 rt_s_win = (n_ov_rt > 2U * gb_u32(p_sum.fast_mm_left)) ? (n_ov_rt - 2U * gb_u32(p_sum.fast_mm_left)) : 0U;
                    gb_u32 rt_chim_thr = max(m_len_exp > 20U ? (m_len_exp - 20U) : 0U, rt_s_win + 10U);
                    bool rt_chim_drop = ((2U * s0 + 2U * gb_u32(p_sum.fast_mm_left) > ow_ub_rt0 + 20U + (p_sum.fast_ok == 2U ? 2U : 0U)) ||
                                         ((s0 + 2U * gb_u32(p_sum.fast_mm_left)) > 22U + (p_sum.fast_ok == 2U ? 2U : 0U))) &&
                                        (2U * ow_ub_rt0 < rt_chim_thr);
                    bool rt_res_ok = ((p_sum.fast_pad & 0x80000000U) != 0U) &&
                                     (ow_ub_rt0 < 13U || rt_chim_drop || (s0 < 15U && (2U * s0 + 2U * gb_u32(p_sum.fast_mm_left) < 20U))) &&
                                     (n_ov_rt > ow_ub_rt0 + (p_sum.fast_ok == 2U ? 4U : (g_pen_u64(gb_u64(n_ov_rt)) + 1U)) + 2U * gb_u32(p_sum.fast_mm_left));
                    gb_u32 rt_max_ex = max(gb_u32(p_sum.fast_sj_split0), (n_ov_rt > gb_u32(p_sum.fast_sj_split0)) ? (n_ov_rt - gb_u32(p_sum.fast_sj_split0)) : 0U);
                    bool rt_tail_ok = ((p_sum.fast_pad2 & 4U) != 0U) && (p_sum.fast_mm_left <= 3U) && (n_ov_rt > 20U) &&
                                      ((p_sum.fast_pad & 0x80000000U) != 0U) &&
                                      (p_sum.fast_ok == 1U || ow_ub_rt0 < 13U || (rt_max_ex + ow_ub_rt0 + 20U < rt_chim_thr && 2U * ow_ub_rt0 < rt_chim_thr)) &&
                                      (n_ov_rt > ow_ub_rt0 + (p_sum.fast_ok == 2U ? 4U : (g_pen_u64(gb_u64(n_ov_rt)) + 1U)) + 2U * gb_u32(p_sum.fast_mm_left));
                    bool rt_pe_nc = (p_sum.fast_ok == 1U) ? ((s0 + 2U * gb_u32(p_sum.fast_mm_left)) <= 3U)
                                                          : ((s0 + 2U * gb_u32(p_sum.fast_mm_left)) <= 4U);
                    bool rt_geom = (no_chim_p || rt_res_ok || rt_tail_ok || rt_pe_nc) &&
                                   ((p_sum.fast_clip_l0 | p_sum.fast_clip_r1) == 0U) &&
                                   (gb_u32(p_sum.fast_clip_r0) == s0) && (gb_u32(p_sum.fast_clip_l1) == s0) &&
                                   (p_sum.fast_g_left == p_sum.fast_g_right + gb_u64(s0));
                    if (rt_geom) {
                        if (p_sum.fast_ok == 1U) {
                            do_skip = true;
                            do_skip_nc = (rt_res_ok && rt_chim_drop);
                        } else if (p_sum.fast_ok == 2U && p_sum.fast_sj_id0 != kNoSjId &&
                                   p_sum.fast_sj_id0 == p_sum.fast_sj_id1 &&
                                   p_sum.fast_sj2_id0 == kNoSjId && p_sum.fast_sj2_id1 == kNoSjId) {
                            do_skip = true;
                            do_skip_nc = (rt_res_ok && rt_chim_drop);
                        }
                    }
                } else if ((p_sum.fast_pad2 & 2U) != 0U && (p_sum.fast_ok == 1U || p_sum.fast_ok == 2U) && n_ov_rt >= 12U &&
                           ((p_sum.fast_clip_l0 | p_sum.fast_clip_r1) == 0U) &&
                           gb_u32(p_sum.fast_clip_l1) <= s0 && gb_u32(p_sum.fast_clip_r0) <= s0 &&
                           (gb_u32(p_sum.fast_clip_l1) + gb_u32(p_sum.fast_clip_r0) + 20U <= m_len_exp) &&
                           (p_sum.fast_g_left == p_sum.fast_g_right + gb_u64(s0))) {
                    bool inv_mm_ok = (p_sum.fast_clip_l1 < 5U && p_sum.fast_clip_r0 < 5U && (p_sum.fast_mm_left == 0U || p_sum.fast_mm_right == 0U)) ||
                                     (gb_u32(p_sum.fast_clip_l1) == s0 && gb_u32(p_sum.fast_clip_r0) == s0 && p_sum.fast_mm_left == p_sum.fast_mm_right);
                    gb_u32 m_mm = (gb_u32(p_sum.fast_clip_l1) == s0 && gb_u32(p_sum.fast_clip_r0) == s0) ? gb_u32(p_sum.fast_mm_left) : tot_mm;
                    gb_u32 kept_inv = m_len_exp - gb_u32(p_sum.fast_clip_l1) - gb_u32(p_sum.fast_clip_r0);
                    bool inv_spl_ok = (p_sum.fast_ok == 1U) ||
                                      (p_sum.fast_sj_id0 != kNoSjId && p_sum.fast_sj_id0 == p_sum.fast_sj_id1 &&
                                       p_sum.fast_sj2_id0 == kNoSjId && p_sum.fast_sj2_id1 == kNoSjId &&
                                       gb_u32(p_sum.fast_sj_split1) == s0 + gb_u32(p_sum.fast_sj_split0) &&
                                       kept_inv >= 66U && (kept_inv * 100U) >= (m_len_exp * 67U));
                    gb_u32 ow_ub_per = (p_sum.fast_pad & 0xFFFFU);
                    gb_u32 ow_ub_m1r = (p_sum.fast_pad >> 16U) & 0x3FFFU;
                    gb_u32 ow_ub_rt  = (ow_ub_m1r > 0U) ? min(ow_ub_per, ow_ub_m1r + s0 + 2U) : ow_ub_per;
                    gb_u32 min_c_inv = min(gb_u32(p_sum.fast_clip_l1), gb_u32(p_sum.fast_clip_r0));
                    gb_u32 inv_s_win = (kept_inv > 2U * m_mm) ? (kept_inv - 2U * m_mm) : 0U;
                    gb_u32 inv_chim_thr = max(m_len_exp > 20U ? (m_len_exp - 20U) : 0U, inv_s_win + 10U);
                    bool inv_chim_drop = ((gb_u32(p_sum.fast_clip_l1) + gb_u32(p_sum.fast_clip_r0) + 2U * m_mm > ow_ub_rt + 20U + (p_sum.fast_ok == 2U ? 2U : 0U)) ||
                                          ((min_c_inv + 2U * m_mm) > 22U + (p_sum.fast_ok == 2U ? 2U : 0U))) &&
                                         (2U * ow_ub_rt < inv_chim_thr);
                    bool inv_ow_ok = ((p_sum.fast_pad & 0x80000000U) != 0U) &&
                                     (ow_ub_rt < 13U || inv_chim_drop ||
                                      (p_sum.fast_clip_l1 < 15U && p_sum.fast_clip_r0 < 15U &&
                                       (gb_u32(p_sum.fast_clip_l1) + gb_u32(p_sum.fast_clip_r0) + 2U * m_mm) < (p_sum.fast_ok == 2U ? 15U : 20U)) ||
                                      (((p_sum.fast_pad2 & 4U) != 0U) && m_mm <= 3U)) &&
                                     (kept_inv > ow_ub_rt + (p_sum.fast_ok == 2U ? 4U : (g_pen_u64(gb_u64(kept_inv)) + 1U)) + 2U * m_mm);
                    bool inv_pe_nc = (p_sum.fast_ok == 1U) && ((s0 + tot_mm) <= 3U);
                    if (inv_mm_ok && inv_spl_ok && (no_chim_p || inv_ow_ok || inv_pe_nc)) {
                        ReadSeedSummary m_sum;
                        m_sum.n_a = 0; m_sum.n_um0 = 0; m_sum.n_um1 = 0;
                        m_sum.uniq_lmax = 0; m_sum.uniq_lmax_ind = 0;
                        m_sum.mult_lmax = 0; m_sum.mult_lmax_n = 0;
                        m_sum.mult_nmin = 0; m_sum.mult_nmin_l = 0;
                        m_sum.mult_nmax = 0; m_sum.mult_nmax_l = 0;
                        m_sum.fast_g_left = p_sum.fast_g_right;
                        m_sum.fast_g_right = p_sum.fast_g_right;
                        m_sum.n_p = 0;
                        m_sum.fast_len_left = gb_u16(m_len_exp);
                        m_sum.fast_len_right = 0;
                        m_sum.overflow = 0;
                        m_sum.map_marker_code = 0;
                        m_sum.fast_ok = 5U;
                        m_sum.fast_str = p_sum.fast_str;
                        m_sum.fast_mm_left = gb_u8(m_mm);
                        m_sum.fast_mm_right = 0;
                        m_sum.fast_novel_flags = 0;
                        m_sum.fast_sj_id0 = (p_sum.fast_ok == 2U) ? p_sum.fast_sj_id0 : kNoSjId;
                        m_sum.fast_sj_id1 = kNoSjId;
                        m_sum.fast_sj_split0 = (p_sum.fast_ok == 2U) ? p_sum.fast_sj_split1 : 0;
                        m_sum.fast_sj_split1 = 0;
                        m_sum.fast_t_span = m_len_exp;
                        m_sum.fast_clip_l0 = p_sum.fast_clip_l1;
                        m_sum.fast_clip_r0 = p_sum.fast_clip_r0;
                        m_sum.fast_clip_l1 = 0;
                        m_sum.fast_clip_r1 = 0;
                        m_sum.fast_pad = ((p_sum.fast_pad & 0x80000000U) != 0U) ? (0x80000000U | (ow_ub_rt & 0xFFFFU)) : p_sum.fast_pad;
                        m_sum.fast_sj2_id0 = kNoSjId;
                        m_sum.fast_sj2_id1 = kNoSjId;
                        m_sum.fast_sj2_split0 = 0;
                        m_sum.fast_sj2_split1 = 0;
                        m_sum.fast_pad2 = p_sum.fast_pad2 | ((inv_ow_ok && inv_chim_drop) ? 1U : 0U);
                        summaries[q_idx] = m_sum;
                        skipped = true;
                    }
                }
            }
            if (do_skip) {
                ReadSeedSummary m_sum;
                m_sum.n_a = 0; m_sum.n_um0 = 0; m_sum.n_um1 = 0;
                m_sum.uniq_lmax = 0; m_sum.uniq_lmax_ind = 0;
                m_sum.mult_lmax = 0; m_sum.mult_lmax_n = 0;
                m_sum.mult_nmin = 0; m_sum.mult_nmin_l = 0;
                m_sum.mult_nmax = 0; m_sum.mult_nmax_l = 0;
                m_sum.fast_g_left = p_sum.fast_g_left;
                m_sum.fast_g_right = p_sum.fast_g_left;
                m_sum.n_p = 0;
                m_sum.fast_len_left = gb_u16(m_len_exp);
                m_sum.fast_len_right = 0;
                m_sum.overflow = 0;
                m_sum.map_marker_code = 0;
                m_sum.fast_ok = 3U;
                m_sum.fast_str = p_sum.fast_str;
                m_sum.fast_mm_left = 0;
                m_sum.fast_mm_right = 0;
                m_sum.fast_novel_flags = 0;
                m_sum.fast_sj_id0 = kNoSjId;
                m_sum.fast_sj_id1 = kNoSjId;
                m_sum.fast_sj_split0 = 0;
                m_sum.fast_sj_split1 = 0;
                m_sum.fast_t_span = m_len_exp;
                m_sum.fast_clip_l0 = 0;
                m_sum.fast_clip_r0 = 0;
                m_sum.fast_clip_l1 = 0;
                m_sum.fast_clip_r1 = 0;
                m_sum.fast_pad = 0;
                m_sum.fast_sj2_id0 = kNoSjId;
                m_sum.fast_sj2_id1 = kNoSjId;
                m_sum.fast_sj2_split0 = 0;
                m_sum.fast_sj2_split1 = 0;
                m_sum.fast_pad2 = do_skip_nc ? 1U : 0U;
                summaries[q_idx] = m_sum;
                skipped = true;
            }
        }
        need_emit = !skipped;
    }

    uint lane_val = need_emit ? 1U : 0U;
    uint lane_off = simd_prefix_exclusive_sum(lane_val);
    uint simd_tot = simd_sum(lane_val);
    uint simd_base = 0U;
    if (simd_tot > 0U) {
        if (simd_is_first()) {
            simd_base = atomic_fetch_add_explicit(&ind_hdr->active_count, simd_tot, memory_order_relaxed);
            uint tg_inc = ((simd_base + simd_tot - 1U) >> 5U) - (simd_base >> 5U) + (((simd_base & 31U) == 0U) ? 1U : 0U);
            if (tg_inc > 0U) {
                atomic_fetch_add_explicit(&ind_hdr->tg_x, tg_inc, memory_order_relaxed);
            }
        }
        simd_base = simd_broadcast_first(simd_base);
        if (need_emit) {
            active_merged_ids[simd_base + lane_off] = q_idx;
        }
    }
}

kernel void star_mmp_merged_dense_kernel(
    constant IndexMeta& meta                   [[buffer(0)]],
    constant SeedSearchParams& params          [[buffer(1)]],
    constant gb_u64* sai_start_table           [[buffer(2)]],
    device const gb_u8* g1_base                [[buffer(3)]],
    device const gb_u8* seq_flat               [[buffer(4)]],
    device const gb_u32* read_offsets          [[buffer(5)]],
    device const gb_u32* read_lengths          [[buffer(6)]],
    device SeedPiece* pieces_flat              [[buffer(7)]],
    device ReadSeedSummary* summaries          [[buffer(8)]],
    constant KernelDispatchFlags& kflags       [[buffer(9)]],
    device const MergedIndirectHeader* ind_hdr [[buffer(10)]],
    device const gb_u32* active_merged_ids     [[buffer(11)]],
    device const gb_u64* sa_s0                 [[buffer(12)]],
    device const gb_u64* sai_s0                [[buffer(13)]],
    uint tid [[thread_position_in_grid]])
{
    uint active_n = atomic_load_explicit(&ind_hdr->active_count, memory_order_relaxed);
    if (tid >= active_n) return;
    gb_u32 q_idx = active_merged_ids[tid];

    DirectArrayView sa_view{sa_s0};
    DirectArrayView sai_view{sai_s0 + meta.sai_u64_offset};
    device SeedPiece* seed_out = pieces_flat + gb_u64(q_idx) * gb_u64(params.max_seeds_per_read);
    ReadSeedSummary sum;
    map_one_read_seeds_ex_t(
        meta, params, g1_base, sa_view, sai_view, sai_start_table,
        seq_flat, gb_u64(read_offsets[q_idx]), read_lengths[q_idx],
        (kflags.use_vec64 != 0U), nullptr, seed_out, sum, false, nullptr);
    summaries[q_idx] = sum;
}

kernel void star_mmp_certify_dense_kernel(
    constant IndexMeta& meta                   [[buffer(0)]],
    constant SeedSearchParams& params          [[buffer(1)]],
    device const gb_u8* g1_base                [[buffer(2)]],
    device const gb_u8* seq_flat               [[buffer(3)]],
    device const gb_u32* read_offsets          [[buffer(4)]],
    device const gb_u32* read_lengths          [[buffer(5)]],
    device const SeedPiece* pieces_flat        [[buffer(6)]],
    device ReadSeedSummary* summaries          [[buffer(7)]],
    constant KernelDispatchFlags& kflags       [[buffer(8)]],
    device const MergedIndirectHeader* ind_hdr [[buffer(9)]],
    device const gb_u32* active_merged_ids     [[buffer(10)]],
    device const gb_u64* sa_s0                 [[buffer(11)]],
    device const SjdbEntry* sj_table           [[buffer(12)]],
    uint tid [[thread_position_in_grid]],
    uint tid_in_tg [[thread_position_in_threadgroup]])
{
    threadgroup gb_u64 tg_out_cov[32][5];
    uint active_n = atomic_load_explicit(&ind_hdr->active_count, memory_order_relaxed);
    if (tid >= active_n) return;
    gb_u32 r_idx = active_merged_ids[tid];

    device ReadSeedSummary& sum = summaries[r_idx];
    if (sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U || sum.fast_ok != 0U) return;

    gb_u32 l_packed = read_lengths[r_idx];
    gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0     = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;

    DirectArrayView sa_view{sa_s0};
    device const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
    if (kSeMode == 2) {
        try_certify_fast_contig_t_ex<DirectArrayView, device ReadSeedSummary*, threadgroup gb_u64*, 2>(
            meta, sa_view, g1_base, (meta.sjdb_n > 0U ? sj_table : nullptr),
            seq_flat, gb_u64(read_offsets[r_idx]),
            l_read, l_m0, (kflags.use_vec64 != 0U), seed_in, &sum, tg_out_cov[tid_in_tg]);
    } else if (kSeMode == 1) {
        if (l_m0 >= l_read) return;
        try_certify_fast_contig_t_ex<DirectArrayView, device ReadSeedSummary*, threadgroup gb_u64*, 1>(
            meta, sa_view, g1_base, (meta.sjdb_n > 0U ? sj_table : nullptr),
            seq_flat, gb_u64(read_offsets[r_idx]),
            l_read, l_m0, (kflags.use_vec64 != 0U), seed_in, &sum, tg_out_cov[tid_in_tg]);
    } else {
        try_certify_fast_contig_t_ex<DirectArrayView, device ReadSeedSummary*, threadgroup gb_u64*, 0>(
            meta, sa_view, g1_base, (meta.sjdb_n > 0U ? sj_table : nullptr),
            seq_flat, gb_u64(read_offsets[r_idx]),
            l_read, l_m0, (kflags.use_vec64 != 0U), seed_in, &sum, tg_out_cov[tid_in_tg]);
    }
}

kernel void star_mmp_compact_rescue_dense_kernel(
    device ReadSeedSummary* summaries          [[buffer(0)]],
    device const MergedIndirectHeader* ind_hdr [[buffer(1)]],
    device const gb_u32* active_merged_ids     [[buffer(2)]],
    device MergedIndirectHeader* rescue_hdr    [[buffer(3)]],
    device gb_u32* active_rescue_ids           [[buffer(4)]],
    device MergedIndirectHeader* hina_hdr      [[buffer(5)]],
    device gb_u32* active_hina_ids             [[buffer(6)]],
    constant gb_u64& hina_lim_in               [[buffer(7)]],
    device MergedIndirectHeader* owub_hdr      [[buffer(8)]],
    device gb_u32* active_owub_ids             [[buffer(9)]],
    uint tid [[thread_position_in_grid]])
{
    uint active_n = atomic_load_explicit(&ind_hdr->active_count, memory_order_relaxed);
    const bool enable_m_owub = (hina_lim_in >> 63ULL) != 0ULL;
    const gb_u64 hina_lim    = hina_lim_in & 0x7FFFFFFFFFFFFFFFULL;
    bool emit_res  = false;
    bool emit_hina = false;
    bool emit_owub = false;
    gb_u32 r_idx   = 0U;
    if (tid < active_n) {
        r_idx = active_merged_ids[tid];
        ReadSeedSummary sum = summaries[r_idx];
        bool is_zero_ow = (sum.fast_pad == 14U);
        if (sum.fast_ok == 0U && sum.overflow == 0U && sum.n_p > 0U && sum.n_p <= 64U &&
            (is_zero_ow || sum.fast_pad == 2U || sum.fast_pad == 13U)) {
            gb_u64 na_lim = is_zero_ow ? 512ULL : 1024ULL;
            if (sum.n_a <= na_lim) {
                emit_res = true;
            } else {
                summaries[r_idx].fast_pad = is_zero_ow ? 28U : ((sum.fast_pad == 13U) ? 27U : 16U);
                if (sum.n_a <= hina_lim) {
                    emit_hina = true;
                }
            }
        } else if (enable_m_owub && (sum.fast_ok == 1U || sum.fast_ok == 2U) &&
                   (sum.fast_pad2 & 5U) == 0U && (sum.fast_pad & 0x80000000U) == 0U &&
                   sum.overflow == 0U && sum.n_p > 0U && sum.n_p <= 64U) {
            emit_owub = true;
        }
    }
    uint res_val = emit_res ? 1U : 0U;
    uint res_off = simd_prefix_exclusive_sum(res_val);
    uint res_tot = simd_sum(res_val);
    if (res_tot > 0U) {
        uint res_base = 0U;
        if (simd_is_first()) {
            res_base = atomic_fetch_add_explicit(&rescue_hdr->active_count, res_tot, memory_order_relaxed);
            atomic_fetch_add_explicit(&rescue_hdr->tg_x, res_tot, memory_order_relaxed);
        }
        res_base = simd_broadcast_first(res_base);
        if (emit_res) {
            active_rescue_ids[res_base + res_off] = r_idx;
        }
    }
    uint hina_val = emit_hina ? 1U : 0U;
    uint hina_off = simd_prefix_exclusive_sum(hina_val);
    uint hina_tot = simd_sum(hina_val);
    if (hina_tot > 0U) {
        uint hina_base = 0U;
        if (simd_is_first()) {
            hina_base = atomic_fetch_add_explicit(&hina_hdr->active_count, hina_tot, memory_order_relaxed);
            if (hina_base < kHiNaMaxStates) {
                uint add_tg = min(hina_tot, kHiNaMaxStates - hina_base);
                atomic_fetch_add_explicit(&hina_hdr->tg_x, add_tg, memory_order_relaxed);
            }
        }
        hina_base = simd_broadcast_first(hina_base);
        if (emit_hina && (hina_base + hina_off) < kHiNaMaxStates) {
            active_hina_ids[hina_base + hina_off] = r_idx;
        }
    }
    uint ow_val = emit_owub ? 1U : 0U;
    uint ow_off = simd_prefix_exclusive_sum(ow_val);
    uint ow_tot = simd_sum(ow_val);
    if (ow_tot > 0U) {
        uint ow_base = 0U;
        if (simd_is_first()) {
            ow_base = atomic_fetch_add_explicit(&owub_hdr->active_count, ow_tot, memory_order_relaxed);
            atomic_fetch_add_explicit(&owub_hdr->tg_x, ow_tot, memory_order_relaxed);
        }
        ow_base = simd_broadcast_first(ow_base);
        if (emit_owub) {
            active_owub_ids[ow_base + ow_off] = r_idx;
        }
    }
}

// Tightly compacts only primary certified PE reads that actually need ow_ub in compact_merged_kernel.
kernel void star_mmp_compact_owub_kernel(
    device const ReadSeedSummary* summaries [[buffer(0)]],
    device const gb_u32* merged_parents     [[buffer(1)]],
    constant KernelDispatchFlags& kflags    [[buffer(2)]],
    device MergedIndirectHeader* owub_hdr   [[buffer(3)]],
    device gb_u32* active_owub_ids          [[buffer(4)]],
    device const gb_u32* read_perm          [[buffer(5)]],
    uint tid [[thread_position_in_grid]])
{
    bool need_owub  = false;
    gb_u32 parent_r = 0U;
    if (tid < kflags.batch_read_count) {
        gb_u32 raw_q     = kflags.batch_read_offset + tid;
        gb_u32 q_idx     = (kflags.use_perm != 0U) ? read_perm[raw_q] : raw_q;
        gb_u32 p_info    = merged_parents[q_idx];
        bool   can_skip    = (p_info >> 31U) != 0U;
        bool   can_skip_rt = ((p_info >> 30U) & 1U) != 0U;
        bool   can_skip_mm = ((p_info >> 29U) & 1U) != 0U;
        if (can_skip || can_skip_rt || can_skip_mm) {
            parent_r  = p_info & 0xFFFFU;
            gb_u32 m_len_exp = (p_info >> 16U) & 0x1FFFU;
            ReadSeedSummary p_sum = summaries[parent_r];
            gb_u32 tot_mm = gb_u32(p_sum.fast_mm_left) + gb_u32(p_sum.fast_mm_right);
            if ((p_sum.fast_ok == 1U || p_sum.fast_ok == 2U) &&
                (p_sum.fast_pad & 0x80000000U) == 0U &&
                (p_sum.fast_pad2 & 1U) == 0U && tot_mm <= 3U) {
                if (can_skip || can_skip_mm) {
                    bool inner_clean = ((p_sum.fast_clip_r0 | p_sum.fast_clip_l1) == 0U) &&
                                       ((p_sum.fast_pad2 & 2U) == 0U) &&
                                       (p_sum.fast_t_span == m_len_exp);
                    gb_u32 c_out_sum = gb_u32(p_sum.fast_clip_l0) + gb_u32(p_sum.fast_clip_r1);
                    bool tail_ok = ((p_sum.fast_pad2 & 4U) != 0U) && (tot_mm <= 1U) &&
                                   (m_len_exp > c_out_sum + 20U);
                    bool already_skips = can_skip && (tot_mm == 0U || tail_ok);
                    if (inner_clean && !already_skips && p_sum.fast_clip_l0 < 5U && p_sum.fast_clip_r1 < 5U &&
                        (c_out_sum == 0U || (c_out_sum < 5U && (c_out_sum + 2U * tot_mm < 20U)))) {
                        auto check_owub_sj = [&]() -> bool {
                            if (p_sum.fast_sj_id0 == p_sum.fast_sj_id1 && p_sum.fast_sj2_id0 == p_sum.fast_sj2_id1) return true;
                            gb_u32 l0_s = gb_u32(p_sum.fast_len_left), l1_s = gb_u32(p_sum.fast_len_right);
                            if (m_len_exp < l1_s || (l0_s + l1_s) < m_len_exp) return false;
                            gb_u32 ov_beg = m_len_exp - l1_s;
                            gb_u32 ov_len = l0_s + l1_s - m_len_exp;
                            bool m0_out = (p_sum.fast_sj_id0 == kNoSjId) ||
                                          (gb_u32(p_sum.fast_sj_split0) > 30U && gb_u32(p_sum.fast_sj_split0) + 12U < ov_beg &&
                                           (p_sum.fast_sj2_id0 == kNoSjId || gb_u32(p_sum.fast_sj2_split0) + 12U < ov_beg));
                            gb_u32 m1_tail = (p_sum.fast_sj2_id1 != kNoSjId) ? (l1_s - gb_u32(p_sum.fast_sj2_split1)) : (l1_s - gb_u32(p_sum.fast_sj_split1));
                            bool m1_out = (p_sum.fast_sj_id1 == kNoSjId) ||
                                          (m1_tail > 30U && gb_u32(p_sum.fast_sj_split1) > ov_len + 12U &&
                                           (p_sum.fast_sj2_id1 == kNoSjId || gb_u32(p_sum.fast_sj2_split1) > ov_len + 12U));
                            bool sh_r = (p_sum.fast_sj_id0 != kNoSjId && p_sum.fast_sj2_id0 == kNoSjId &&
                                         p_sum.fast_sj_id0 == p_sum.fast_sj_id1 && p_sum.fast_sj2_id1 != kNoSjId &&
                                         m1_tail > 30U && gb_u32(p_sum.fast_sj2_split1) > ov_len + 12U);
                            bool sh_l = (p_sum.fast_sj2_id0 != kNoSjId && p_sum.fast_sj2_id0 == p_sum.fast_sj2_id1 &&
                                         p_sum.fast_sj2_id1 == kNoSjId && gb_u32(p_sum.fast_sj_split0) > 30U &&
                                         gb_u32(p_sum.fast_sj_split0) + 12U < ov_beg);
                            return (m0_out && m1_out) || sh_r || sh_l;
                        };
                        if (can_skip) {
                            if (p_sum.fast_ok == 1U) {
                                need_owub = true;
                            } else {
                                bool spl_len_ok = (m_len_exp > c_out_sum) && ((m_len_exp - c_out_sum) >= 66U) &&
                                                  (((m_len_exp - c_out_sum) * 100U) >= (m_len_exp * 67U));
                                need_owub = (spl_len_ok && check_owub_sj());
                            }
                        } else if (c_out_sum == 0U) {
                            if (p_sum.fast_ok == 1U) {
                                need_owub = true;
                            } else {
                                bool spl_len_ok = (m_len_exp >= 66U);
                                need_owub = (spl_len_ok && check_owub_sj());
                            }
                        }
                    }
                } else if (can_skip_rt && m_len_exp > gb_u32(p_sum.fast_len_left) &&
                           p_sum.fast_len_left == p_sum.fast_len_right &&
                           ((p_sum.fast_clip_l0 | p_sum.fast_clip_r1) == 0U)) {
                    gb_u32 s0 = m_len_exp - gb_u32(p_sum.fast_len_left);
                    gb_u32 n_ov_rt = (gb_u32(p_sum.fast_len_left) > s0) ? (gb_u32(p_sum.fast_len_left) - s0) : 0U;
                    if (p_sum.fast_g_left == p_sum.fast_g_right + gb_u64(s0)) {
                        if ((p_sum.fast_pad2 & 2U) == 0U && p_sum.fast_mm_left == p_sum.fast_mm_right) {
                            bool rt_pe_nc = (p_sum.fast_ok == 1U) ? ((s0 + 2U * gb_u32(p_sum.fast_mm_left)) <= 3U)
                                                                  : ((s0 + 2U * gb_u32(p_sum.fast_mm_left)) <= 4U);
                            if (!rt_pe_nc && gb_u32(p_sum.fast_clip_r0) == s0 && gb_u32(p_sum.fast_clip_l1) == s0) {
                                need_owub = (p_sum.fast_ok == 1U) ||
                                            (p_sum.fast_sj_id0 != kNoSjId && p_sum.fast_sj_id0 == p_sum.fast_sj_id1 &&
                                             p_sum.fast_sj2_id0 == kNoSjId && p_sum.fast_sj2_id1 == kNoSjId);
                            }
                        } else if ((p_sum.fast_pad2 & 2U) != 0U && n_ov_rt >= 12U &&
                                   gb_u32(p_sum.fast_clip_l1) <= s0 && gb_u32(p_sum.fast_clip_r0) <= s0 &&
                                   (gb_u32(p_sum.fast_clip_l1) + gb_u32(p_sum.fast_clip_r0) + 20U <= m_len_exp)) {
                            bool inv_pe_nc = (p_sum.fast_ok == 1U) && ((s0 + tot_mm) <= 3U);
                            bool inv_mm_ok = (p_sum.fast_clip_l1 < 5U && p_sum.fast_clip_r0 < 5U && (p_sum.fast_mm_left == 0U || p_sum.fast_mm_right == 0U)) ||
                                             (gb_u32(p_sum.fast_clip_l1) == s0 && gb_u32(p_sum.fast_clip_r0) == s0 && p_sum.fast_mm_left == p_sum.fast_mm_right);
                            gb_u32 kept_inv = m_len_exp - gb_u32(p_sum.fast_clip_l1) - gb_u32(p_sum.fast_clip_r0);
                            bool inv_spl_ok = (p_sum.fast_ok == 1U) ||
                                              (p_sum.fast_sj_id0 != kNoSjId && p_sum.fast_sj_id0 == p_sum.fast_sj_id1 &&
                                               p_sum.fast_sj2_id0 == kNoSjId && p_sum.fast_sj2_id1 == kNoSjId &&
                                               gb_u32(p_sum.fast_sj_split1) == s0 + gb_u32(p_sum.fast_sj_split0) &&
                                               kept_inv >= 66U && (kept_inv * 100U) >= (m_len_exp * 67U));
                            need_owub = (!inv_pe_nc && inv_mm_ok && inv_spl_ok);
                        }
                    }
                }
            }
        }
    }
    uint ow_val = need_owub ? 1U : 0U;
    uint ow_off = simd_prefix_exclusive_sum(ow_val);
    uint ow_tot = simd_sum(ow_val);
    if (ow_tot > 0U) {
        uint ow_base = 0U;
        if (simd_is_first()) {
            ow_base = atomic_fetch_add_explicit(&owub_hdr->active_count, ow_tot, memory_order_relaxed);
            atomic_fetch_add_explicit(&owub_hdr->tg_x, ow_tot, memory_order_relaxed);
        }
        ow_base = simd_broadcast_first(ow_base);
        if (need_owub) {
            active_owub_ids[ow_base + ow_off] = parent_r;
        }
    }
}

// 32-lane SIMDgroup-cooperative outside-window upper bound for primary certified PE reads.
// Handles up to 256 unique diagonals (64 per strand/frag quadrant) and SJDB donor+acceptor diagonals.
kernel void star_mmp_cert_ow_ub_kernel(
    constant IndexMeta& meta                     [[buffer(0)]],
    constant SeedSearchParams& params            [[buffer(1)]],
    device const gb_u8* g1_base                  [[buffer(2)]],
    device const gb_u8* seq_flat                 [[buffer(3)]],
    device const gb_u32* read_offsets            [[buffer(4)]],
    device const gb_u32* read_lengths            [[buffer(5)]],
    device const SeedPiece* pieces_flat          [[buffer(6)]],
    device ReadSeedSummary* summaries            [[buffer(7)]],
    device const MergedIndirectHeader* owub_hdr  [[buffer(8)]],
    device const gb_u32* active_owub_ids         [[buffer(9)]],
    device const gb_u64* sa_s0                   [[buffer(10)]],
    device const SjdbEntry* sj_table             [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint tg_ht_dg[256];
    threadgroup gb_u32      tg_dg[256];
    threadgroup gb_u16      tg_mt[256];
    threadgroup atomic_uint tg_cnt;

    uint active_n = atomic_load_explicit(&owub_hdr->active_count, memory_order_relaxed);
    if (tgid >= active_n) return;
    gb_u32 r_idx = active_owub_ids[tgid];
    ReadSeedSummary sum = summaries[r_idx];
    const gb_u32 l_packed = read_lengths[r_idx];
    const gb_u32 l_read   = l_packed & 0xFFFFU;
    const gb_u32 l_m0     = l_packed >> 16U;
    const bool   is_se    = (l_m0 == 0U);
    if (!is_se && (l_m0 >= l_read || l_read <= l_m0 + 1U)) return;
    if (is_se && l_read == 0U) return;
    const gb_u32 l_m1     = is_se ? 0U : (l_read - l_m0 - 1U);
    const gb_u32 s0_str   = gb_u32(sum.fast_str & 1U);
    const gb_u64 sj_lim = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    if (sj_lim >= 0xFFFFFFF0ULL) return;
    const gb_u64 g_lo   = is_se ? sum.fast_g_left : ((sum.fast_g_left < sum.fast_g_right) ? sum.fast_g_left : sum.fast_g_right);
    const gb_u64 g_hi   = g_lo + gb_u64(sum.fast_t_span > 0U ? sum.fast_t_span : l_read);

    device const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
    const gb_u32 n_p = sum.n_p;
    bool any_gt50 = false;
    for (gb_u32 ip = lane; ip < n_p; ip += 32U) {
        if ((seed_in[ip].nrep_flags & 0x0FFFFFFFU) > 50U) any_gt50 = true;
    }
    if (simd_any(any_gt50)) return;

    for (gb_u32 s = lane; s < 256U; s += 32U) {
        atomic_store_explicit(&tg_ht_dg[s], 0xFFFFFFFFU, memory_order_relaxed);
    }
    if (lane == 0U) {
        atomic_store_explicit(&tg_cnt, 0U, memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    DirectArrayView sa_view{sa_s0};
    auto resolve_raw = [&](gb_u64 raw_sa, gb_u32 aDir, gb_u64 aLen, gb_u64 aR,
                           thread gb_u32& out_str, thread gb_u64& out_r, thread gb_u64& out_g) -> bool {
        gb_u64 a1   = raw_sa;
        gb_u32 aStr = gb_u32(a1 >> meta.g_strand_bit);
        a1 &= meta.g_strand_mask;
        if (aLen + aR > gb_u64(l_read)) return false;
        if (aDir == 1U && aStr == 0U) {
            aStr = 1U; aR = gb_u64(l_read) - (aLen + aR);
        } else if (aDir == 0U && aStr == 1U) {
            aR = gb_u64(l_read) - (aLen + aR);
            if (meta.n_genome < aLen + a1) return false;
            a1 = meta.n_genome - (aLen + a1);
        } else if (aDir == 1U && aStr == 1U) {
            aStr = 0U;
            if (meta.n_genome < aLen + a1) return false;
            a1 = meta.n_genome - (aLen + a1);
        }
        out_str = aStr; out_r = aR; out_g = a1;
        return true;
    };
    auto ht_insert = [&](gb_u32 q, gb_u32 dg32) -> bool {
        if (dg32 == 0xFFFFFFFFU) return false;
        gb_u32 base = q << 6U;
        gb_u32 h = (dg32 ^ (dg32 >> 16U)) * 0x45D9F3BU;
        gb_u32 start = (h ^ (h >> 16U)) & 63U;
        for (gb_u32 probe = 0U; probe < 64U; ++probe) {
            gb_u32 slot = base + ((start + probe) & 63U);
            gb_u32 cur = atomic_load_explicit(&tg_ht_dg[slot], memory_order_relaxed);
            if (cur == dg32) return true;
            while (cur == 0xFFFFFFFFU) {
                if (atomic_compare_exchange_weak_explicit(&tg_ht_dg[slot], &cur, dg32,
                                                          memory_order_relaxed, memory_order_relaxed)) {
                    return true;
                }
                if (cur == dg32) return true;
            }
        }
        return false;
    };

    for (gb_u32 ip = 0U; ip < n_p; ++ip) {
        SeedPiece sp = seed_in[ip];
        gb_u64 nrep  = sp.n_rep();
        if (nrep == 0ULL) continue;
        gb_u64 plen  = sp.length;
        gb_u32 pdir  = sp.dir();
        gb_u32 f_idx = is_se ? 0U : (sp.i_frag() & 1U);
        gb_u64 pr0   = sp.r_start;
        bool ovf_local = false;
        for (gb_u64 k = gb_u64(lane); k < nrep; k += 32ULL) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw(raw_sa, pdir, plen, pr0, pst, pr, pg)) {
                ovf_local = true;
                break;
            }
            if (pg < sj_lim) {
                bool in_win = (pst == s0_str) && (pg + 500000ULL >= g_lo) && (pg <= g_hi + 500000ULL);
                if (!in_win) {
                    if (pg < pr || !ht_insert((pst & 1U) | (f_idx << 1U), gb_u32(pg - pr))) {
                        ovf_local = true;
                        break;
                    }
                }
            } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) continue;
                if (isj >= meta.sjdb_n) continue;
                SjdbEntry sje = sj_table[isj];
                bool in_win_sj = (pst == s0_str) && (sje.d_start + 500000ULL >= g_lo) && (sje.d_start <= g_hi + 500000ULL);
                if (!in_win_sj) {
                    gb_u64 d_g = sje.d_start + sj1;
                    gb_u64 a_r = pr + (gb_u64(meta.sjdb_overhang) - sj1);
                    gb_u32 q   = (pst & 1U) | (f_idx << 1U);
                    if (d_g < pr || sje.a_start < a_r ||
                        !ht_insert(q, gb_u32(d_g - pr)) || !ht_insert(q, gb_u32(sje.a_start - a_r))) {
                        ovf_local = true;
                        break;
                    }
                }
            }
        }
        if (simd_any(ovf_local)) return;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (gb_u32 s = lane; s < 256U; s += 32U) {
        gb_u32 dg32 = atomic_load_explicit(&tg_ht_dg[s], memory_order_relaxed);
        if (dg32 != 0xFFFFFFFFU) {
            gb_u32 idx = atomic_fetch_add_explicit(&tg_cnt, 1U, memory_order_relaxed);
            tg_dg[idx] = dg32;
            tg_mt[idx] = gb_u16(s >> 6U);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const gb_u32 cnt = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
    if (cnt == 0U) {
        if (lane == 0U) {
            summaries[r_idx].fast_pad  = 0x80000000U;
            summaries[r_idx].fast_pad2 |= 1U;
        }
        return;
    }

    device const gb_u8* read_seq = seq_flat + read_offsets[r_idx];
    device const gb_u8* G_base   = g1_base + meta.g_pad_offset;
    for (gb_u32 i = lane; i < cnt; i += 32U) {
        gb_u16 mt = tg_mt[i];
        gb_u32 ws = gb_u32(mt & 1U);
        gb_u32 fi = gb_u32((mt >> 1U) & 1U);
        gb_u64 dg = gb_u64(tg_dg[i]);
        gb_u32 ws_lfrag = (ws == 0U) ? 0U : 1U;
        gb_u32 ws_len_L = (ws == 0U) ? l_m0 : l_m1;
        gb_u32 m_lo = is_se ? 0U : ((fi == ws_lfrag) ? 0U : (ws_len_L + 1U));
        gb_u32 m_hi = is_se ? l_read : ((fi == ws_lfrag) ? ws_len_L : l_read);
        gb_u32 m_len = m_hi - m_lo;
        gb_u32 kd_v = 0U;
        if (dg + gb_u64(m_hi) > sj_lim) {
            kd_v = m_len + 32U;
        } else {
            int cur = 0, best = 0;
            gb_u32 rpos = m_lo;
            if (ws == 0U) {
                for (; rpos + 4U <= m_hi; rpos += 4U) {
                    if (cur + int(m_hi - rpos) <= best) break;
                    packed_uchar4 rv4 = *(device const packed_uchar4*)(read_seq + rpos);
                    packed_uchar4 gv4 = *(device const packed_uchar4*)(G_base + dg + gb_u64(rpos));
                    gb_u32 rv_u = as_type<gb_u32>(uchar4(rv4));
                    gb_u32 gv_u = as_type<gb_u32>(uchar4(gv4));
                    if (((rv_u | gv_u) & 0xFCFCFCFCU) == 0U) {
                        if (rv_u == gv_u) {
                            cur += 4; if (cur > best) best = cur;
                            continue;
                        }
                        for (gb_u32 u = 0U; u < 4U; ++u) {
                            cur += (rv4[u] == gv4[u]) ? 1 : -1;
                            if (cur < 0) cur = 0; if (cur > best) best = cur;
                        }
                        continue;
                    }
                    for (gb_u32 u = 0U; u < 4U; ++u) {
                        gb_u8 gv = gv4[u];
                        if (gv >= 5U) { cur = 0; continue; }
                        gb_u8 rv = rv4[u];
                        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                        cur += sc; if (cur < 0) cur = 0; if (cur > best) best = cur;
                    }
                }
            } else {
                for (; rpos + 4U <= m_hi; rpos += 4U) {
                    if (cur + int(m_hi - rpos) <= best) break;
                    packed_uchar4 rv4 = *(device const packed_uchar4*)(read_seq + (l_read - 4U - rpos));
                    packed_uchar4 gv4 = *(device const packed_uchar4*)(G_base + dg + gb_u64(rpos));
                    uchar4 rc4 = uchar4(complement_base(rv4[3]), complement_base(rv4[2]), complement_base(rv4[1]), complement_base(rv4[0]));
                    gb_u32 rv_u = as_type<gb_u32>(rc4);
                    gb_u32 gv_u = as_type<gb_u32>(uchar4(gv4));
                    if (((rv_u | gv_u) & 0xFCFCFCFCU) == 0U) {
                        if (rv_u == gv_u) {
                            cur += 4; if (cur > best) best = cur;
                            continue;
                        }
                        for (gb_u32 u = 0U; u < 4U; ++u) {
                            cur += (rc4[u] == gv4[u]) ? 1 : -1;
                            if (cur < 0) cur = 0; if (cur > best) best = cur;
                        }
                        continue;
                    }
                    for (gb_u32 u = 0U; u < 4U; ++u) {
                        gb_u8 gv = gv4[u];
                        if (gv >= 5U) { cur = 0; continue; }
                        gb_u8 rv = rc4[u];
                        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                        cur += sc; if (cur < 0) cur = 0; if (cur > best) best = cur;
                    }
                }
            }
            for (; rpos < m_hi; ++rpos) {
                if (cur + int(m_hi - rpos) <= best) break;
                gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                gb_u8 gv = G_base[dg + gb_u64(rpos)];
                if (gv >= 5U) { cur = 0; continue; }
                int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                cur += sc; if (cur < 0) cur = 0; if (cur > best) best = cur;
            }
            kd_v = gb_u32(best);
        }
        tg_mt[i] = gb_u16((mt & 3U) | ((kd_v & 0x3FFFU) << 2U));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    gb_u32 local_max = 0U;
    gb_u32 local_max1 = 0U;
    for (gb_u32 i = lane; i < cnt; i += 32U) {
        gb_u32 stri = gb_u32(tg_mt[i] & 1U);
        gb_u64 dgi  = gb_u64(tg_dg[i]);
        gb_u32 ub0 = 0U, ub1 = 0U, c0 = 0U, c1 = 0U;
        for (gb_u32 j = 0U; j < cnt; ++j) {
            gb_u16 mtj = tg_mt[j];
            if (gb_u32(mtj & 1U) != stri) continue;
            gb_u64 dgj = gb_u64(tg_dg[j]);
            gb_u64 diff = (dgj >= dgi) ? (dgj - dgi) : (dgi - dgj);
            if (diff < (1ULL << 20)) {
                gb_u32 kdj = gb_u32(mtj >> 2U);
                if (((mtj >> 1U) & 1U) == 0U) {
                    ++c0;
                    if (c0 == 1U) ub0 = kdj;
                    else { ub0 += kdj + 2U; gb_u32 cap0 = (is_se ? l_read : l_m0) + 2U * (c0 - 1U); if (ub0 > cap0) ub0 = cap0; }
                } else {
                    ++c1;
                    if (c1 == 1U) ub1 = kdj;
                    else { ub1 += kdj + 2U; gb_u32 cap1 = l_m1 + 2U * (c1 - 1U); if (ub1 > cap1) ub1 = cap1; }
                }
            }
        }
        gb_u32 tot = ub0 + ub1;
        gb_u32 m1v = (ub0 >= ub1) ? ub0 : ub1;
        if (tot > local_max) local_max = tot;
        if (m1v > local_max1) local_max1 = m1v;
    }
    gb_u32 max_ub = simd_max(local_max);
    gb_u32 max_m1 = simd_max(local_max1);
    if (lane == 0U) {
        gb_u32 prev_pad = sum.fast_pad;
        gb_u32 final_ub = max_ub;
        gb_u32 final_m1 = max_m1;
        if ((prev_pad & 0x80000000U) != 0U) {
            if ((prev_pad & 0xFFFFU) < final_ub) final_ub = prev_pad & 0xFFFFU;
            gb_u32 prev_m1 = (prev_pad >> 16U) & 0x3FFFU;
            if (prev_m1 > 0U && prev_m1 < final_m1) final_m1 = prev_m1;
        }
        summaries[r_idx].fast_pad = 0x80000000U | ((final_m1 & 0x3FFFU) << 16U) | (final_ub & 0xFFFFU);
        if (final_ub < 12U) summaries[r_idx].fast_pad2 |= 1U;
    }
}

// Stage-2A (32-lane TG): Anchor-Only Pre-Filter for na > 4k reads (scans ONLY nrep <= 50 anchors, <= 512 SA entries)
kernel void star_mmp_hina_anchor_kernel(
    constant IndexMeta& meta                     [[buffer(0)]],
    constant SeedSearchParams& params            [[buffer(1)]],
    device const gb_u32* read_lengths            [[buffer(2)]],
    device const SeedPiece* pieces_flat          [[buffer(3)]],
    device ReadSeedSummary* summaries            [[buffer(4)]],
    device const MergedIndirectHeader* in_hdr    [[buffer(5)]],
    device const gb_u32* active_hina_ids         [[buffer(6)]],
    device const gb_u64* sa_s0                   [[buffer(7)]],
    device const SjdbEntry* sj_table             [[buffer(8)]],
    device MergedIndirectHeader* scan_hdr        [[buffer(9)]],
    device HiNaState* hina_states                [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]])
{
    threadgroup gb_u32      tg_in_g[48];
    threadgroup gb_u32      tg_in_pack[48];
    threadgroup gb_u32      tg_out_g[128];
    threadgroup gb_u8       tg_out_meta[128];
    threadgroup gb_u32      tg_out_pk[128];
    threadgroup gb_u8       tg_ow_cnt[64][2];
    threadgroup gb_u32      tg_ow_hitg[64][8];
    threadgroup atomic_uint tg_cnts[4];
    threadgroup atomic_uint tg_out_cov[10];

    const uint lane = lid & 31U;
    const uint in_n = min(atomic_load_explicit(&in_hdr->active_count, memory_order_relaxed), kHiNaMaxStates);
    if (tgid >= in_n) return;

    const gb_u32 r_idx    = active_hina_ids[tgid];
    ReadSeedSummary sum   = summaries[r_idx];
    const gb_u32 l_packed = read_lengths[r_idx];
    const gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0           = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;
    const bool is_se      = (l_m0 >= l_read);
    if (!is_se && (l_read <= l_m0 + 1U || l_m0 < 16U || (l_read - l_m0 - 1U) < 16U)) return;
    if (is_se && l_read < 16U) return;
    const gb_u64 sj_lim   = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    if (sj_lim >= 0xFFFFFFF0ULL) return;
    DirectArrayView sa_view{sa_s0};
    device const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

    auto resolve_raw = [&](gb_u64 raw_sa, gb_u32 aDir, gb_u64 aLen, gb_u64 aR,
                           thread gb_u32& out_str, thread gb_u64& out_r, thread gb_u64& out_g) -> bool {
        gb_u64 a1   = raw_sa;
        gb_u32 aStr = gb_u32(a1 >> meta.g_strand_bit);
        a1 &= meta.g_strand_mask;
        if (aLen + aR > gb_u64(l_read)) return false;
        if (aDir == 1U && aStr == 0U) {
            aStr = 1U; aR = gb_u64(l_read) - (aLen + aR);
        } else if (aDir == 0U && aStr == 1U) {
            aR = gb_u64(l_read) - (aLen + aR);
            if (meta.n_genome < aLen + a1) return false;
            a1 = meta.n_genome - (aLen + a1);
        } else if (aDir == 1U && aStr == 1U) {
            aStr = 0U;
            if (meta.n_genome < aLen + a1) return false;
            a1 = meta.n_genome - (aLen + a1);
        }
        out_str = aStr; out_r = aR; out_g = a1;
        return true;
    };
    auto mark_ow_cov = [&](gb_u32 r0, gb_u32 r1) {
        if (r0 >= 320U || r1 <= r0) return;
        if (r1 > 320U) r1 = 320U;
        gb_u32 w0 = r0 >> 5U, w1 = (r1 - 1U) >> 5U;
        for (gb_u32 w = w0; w <= w1; ++w) {
            gb_u32 lo = (w == w0) ? (r0 & 31U) : 0U;
            gb_u32 hi = (w == w1) ? (((r1 - 1U) & 31U) + 1U) : 32U;
            gb_u32 len = hi - lo;
            gb_u32 m = (len >= 32U) ? 0xFFFFFFFFU : (((1U << len) - 1U) << lo);
            atomic_fetch_or_explicit(&tg_out_cov[w], m, memory_order_relaxed);
        }
    };

    gb_u32 l0_has_str = 0U, l0_s0_str = 0U;
    gb_u64 l0_anchor  = 0ULL;
    if (lane < 10U) atomic_store_explicit(&tg_out_cov[lane], 0U, memory_order_relaxed);
    if (lane == 0U) {
        for (gb_u32 c = 0U; c < 4U; ++c) atomic_store_explicit(&tg_cnts[c], 0U, memory_order_relaxed);
        gb_u32 best_u = 0U;
        if (sum.uniq_lmax >= 20ULL && sum.uniq_lmax_ind < gb_u64(sum.n_p)) {
            SeedPiece sp = seed_in[sum.uniq_lmax_ind];
            if (sp.n_rep() == 1ULL && sp.length >= 20U) {
                gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (resolve_raw(raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) {
                    if (pg < sj_lim) {
                        best_u = sp.length; l0_s0_str = pst; l0_anchor = pg; l0_has_str = 1U;
                    } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                        gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                        divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                            best_u = sp.length; l0_s0_str = pst; l0_anchor = sj_table[isj].d_start + sj1; l0_has_str = 1U;
                        }
                    }
                }
            }
        }
        if (l0_has_str == 0U) {
            for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                SeedPiece sp = seed_in[p];
                gb_u64 nrep = sp.n_rep();
                if (nrep == 0ULL || nrep > 256ULL || sp.length < 20U || sp.length <= best_u) continue;
                gb_u32 eff_cnt = 0U, cand_str = 0U; gb_u64 cand_g = 0ULL;
                auto chk_raw = [&](gb_u64 raw_sa) -> bool {
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw(raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) { eff_cnt = 2U; return false; }
                    if (pg < sj_lim) {
                        if (++eff_cnt > 1U) return false;
                        cand_str = pst; cand_g = pg;
                    } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                        gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                        divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                            if (++eff_cnt > 1U) return false;
                            cand_str = pst; cand_g = sj_table[isj].d_start + sj1;
                        }
                    }
                    return true;
                };
                for (gb_u64 k = 0ULL; k < nrep; k += 2ULL) {
                    gb_u64 raw0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    bool has1 = (k + 1ULL < nrep);
                    gb_u64 raw1 = has1 ? packed_read_any(sa_view, sp.sa_start + k + 1ULL, meta.sa_word_bits, meta.shard_shift, meta.shard_mask) : 0ULL;
                    if (!chk_raw(raw0)) break;
                    if (has1 && !chk_raw(raw1)) break;
                }
                if (eff_cnt == 1U) {
                    best_u = sp.length; l0_s0_str = cand_str; l0_anchor = cand_g; l0_has_str = 1U;
                    if (best_u >= 25U) break;
                }
            }
        }
        if (l0_has_str == 0U && !is_se) {
            gb_u32 p0_best = 0xFFFFFFFFU, p1_best = 0xFFFFFFFFU;
            gb_u32 l0_best = 15U, l1_best = 15U;
            for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                SeedPiece sp = seed_in[p];
                gb_u64 nr = sp.n_rep();
                if (nr < 2ULL || nr > 8ULL) continue;
                gb_u32 fg = sp.i_frag();
                if (fg == 0U && sp.length > l0_best) { l0_best = sp.length; p0_best = p; }
                else if (fg == 1U && sp.length > l1_best) { l1_best = sp.length; p1_best = p; }
            }
            if (p0_best != 0xFFFFFFFFU && p1_best != 0xFFFFFFFFU) {
                gb_u32 g0a[8]; gb_u8 s0m = 0U;
                gb_u32 c0 = 0U, c1 = 0U;
                SeedPiece sp0 = seed_in[p0_best];
                for (gb_u64 k = 0ULL; k < sp0.n_rep() && c0 < 8U; ++k) {
                    gb_u64 raw = packed_read_any(sa_view, sp0.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw(raw, sp0.dir(), sp0.length, sp0.r_start, pst, pr, pg)) continue;
                    if (pg < sj_lim) { if (pst & 1U) s0m |= gb_u8(1U << c0); g0a[c0++] = gb_u32(pg); }
                    else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                        gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                        divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp0.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                            if (pst & 1U) s0m |= gb_u8(1U << c0);
                            g0a[c0++] = gb_u32(sj_table[isj].d_start + sj1);
                        }
                    }
                }
                gb_u32 pairs = 0U; gb_u32 bs = 0U; gb_u64 bg = 0ULL;
                SeedPiece sp1 = seed_in[p1_best];
                for (gb_u64 k = 0ULL; k < sp1.n_rep() && c1 < 8U; ++k) {
                    gb_u64 raw = packed_read_any(sa_view, sp1.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw(raw, sp1.dir(), sp1.length, sp1.r_start, pst, pr, pg)) continue;
                    gb_u64 p1 = 0ULL;
                    if (pg < sj_lim) { p1 = pg; }
                    else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                        gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                        divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp1.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                            p1 = sj_table[isj].d_start + sj1;
                        } else { continue; }
                    } else { continue; }
                    ++c1;
                    gb_u32 s1b = pst & 1U;
                    for (gb_u32 i = 0U; i < c0; ++i) {
                        if (((s0m >> i) & 1U) == s1b) {
                            gb_u64 p0 = gb_u64(g0a[i]);
                            if (p0 + 580000ULL >= p1 && p1 + 580000ULL >= p0) {
                                ++pairs; bs = s1b; bg = p0;
                            }
                        }
                    }
                }
                if (pairs == 1U) { l0_s0_str = bs; l0_anchor = bg; l0_has_str = 1U; }
            }
        }
    }
    auto bcast_u64 = [](gb_u64 v) -> gb_u64 {
        gb_u32 lo = simd_broadcast(gb_u32(v & 0xFFFFFFFFULL), 0U);
        gb_u32 hi = simd_broadcast(gb_u32(v >> 32ULL), 0U);
        return gb_u64(lo) | (gb_u64(hi) << 32ULL);
    };
    const gb_u32 has_str  = simd_broadcast(l0_has_str, 0U);
    if (has_str == 0U) { if (lane == 0U) summaries[r_idx].fast_pad = 29U; return; }
    gb_u32 l0_asym_h = 2U;
    if (lane == 0U && !is_se) {
        gb_u64 na_m0 = 0ULL, na_m1 = 0ULL;
        gb_u32 hr_m = 0U;
        for (gb_u32 p = 0U; p < sum.n_p; ++p) {
            SeedPiece sp = seed_in[p];
            gb_u64 nr = sp.n_rep();
            gb_u32 fg = sp.i_frag() & 1U;
            if (fg == 0U) na_m0 += nr; else na_m1 += nr;
            if (nr > 50ULL) hr_m |= (1U << fg);
        }
        if (hr_m == 1U) l0_asym_h = 0U;
        else if (hr_m == 2U) l0_asym_h = 1U;
        else if (hr_m == 0U && sum.n_a > 96ULL) l0_asym_h = (na_m0 >= na_m1) ? 0U : 1U;
    }
    const gb_u32 s0_str   = simd_broadcast(l0_s0_str, 0U);
    const gb_u64 anchor_g = bcast_u64(l0_anchor);
    const gb_u32 asym_h   = simd_broadcast(l0_asym_h, 0U);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const gb_u32 fl_abort_mask = is_se ? 7U : 5U;
    for (gb_u32 p = 0U; p < sum.n_p; ++p) {
        if (p > 0U && (atomic_load_explicit(&tg_cnts[2], memory_order_relaxed) & fl_abort_mask) != 0U) break;
        SeedPiece sp = seed_in[p];
        gb_u64 nrep  = sp.n_rep();
        gb_u32 pfrag = sp.i_frag();
        if (nrep == 0ULL) continue;
        if (nrep > 50ULL) {
            if (lane == 0U) {
                atomic_fetch_or_explicit(&tg_cnts[3], 1U << (pfrag & 1U), memory_order_relaxed);
                if (asym_h != 2U && (pfrag & 1U) == asym_h) mark_ow_cov(gb_u32(sp.r_start), gb_u32(sp.r_start + sp.length));
            }
            continue;
        }
        gb_u64 plen  = sp.length;
        gb_u32 pdir  = sp.dir();
        gb_u64 pr0   = sp.r_start;
        if (is_se && pfrag != 0U) {
            if (lane == 0U) atomic_fetch_or_explicit(&tg_cnts[2], 4U, memory_order_relaxed);
            continue;
        }
        for (gb_u64 k = gb_u64(lane); k < nrep; k += 32ULL) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw(raw_sa, pdir, plen, pr0, pst, pr, pg)) {
                atomic_fetch_or_explicit(&tg_cnts[2], 4U, memory_order_relaxed);
                continue;
            }
            if (pg < sj_lim) {
                bool in_win = (pst == s0_str) && (pg + 917504ULL >= anchor_g) && (pg <= anchor_g + 917504ULL);
                if (in_win) {
                    uint sl = atomic_fetch_add_explicit(&tg_cnts[0], 1U, memory_order_relaxed);
                    if (sl < 48U) {
                        tg_in_g[sl]    = gb_u32(pg);
                        tg_in_pack[sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | ((pfrag & 1U) << 18U);
                    } else {
                        atomic_fetch_or_explicit(&tg_cnts[2], 1U, memory_order_relaxed);
                    }
                } else {
                    gb_u32 fg_b = pfrag & 1U;
                    atomic_fetch_or_explicit(&tg_cnts[3], 1U << fg_b, memory_order_relaxed);
                    mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
                    if (asym_h == 2U || fg_b != asym_h) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[1], 1U, memory_order_relaxed);
                        if (sl < 128U) {
                            tg_out_g[sl]    = gb_u32(pg);
                            tg_out_meta[sl] = gb_u8((pst << 2U) | (1U << fg_b));
                            tg_out_pk[sl]   = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | (fg_b << 18U);
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[2], 2U, memory_order_relaxed);
                        }
                    }
                }
            } else {
                if (meta.sjdb_length == 0U || meta.sjdb_n == 0U) {
                    atomic_fetch_or_explicit(&tg_cnts[2], 4U, memory_order_relaxed);
                    continue;
                }
                gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) continue;
                if (isj >= meta.sjdb_n) { atomic_fetch_or_explicit(&tg_cnts[2], 4U, memory_order_relaxed); continue; }
                SjdbEntry sje = sj_table[isj];
                bool in_win = (pst == s0_str) && (((sje.d_start + 917504ULL >= anchor_g) && (sje.d_start <= anchor_g + 917504ULL)) || ((sje.a_start + 917504ULL >= anchor_g) && (sje.a_start <= anchor_g + 917504ULL)));
                if (in_win) {
                    uint sl = atomic_fetch_add_explicit(&tg_cnts[0], 1U, memory_order_relaxed);
                    if (sl < 48U) {
                        tg_in_g[sl]    = isj;
                        tg_in_pack[sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) |
                                         ((pfrag & 1U) << 18U) | (1U << 19U) | ((gb_u32(sj1) & 0x3FFU) << 20U);
                    } else {
                        atomic_fetch_or_explicit(&tg_cnts[2], 1U, memory_order_relaxed);
                    }
                } else {
                    gb_u32 fg_b = pfrag & 1U;
                    atomic_fetch_or_explicit(&tg_cnts[3], 1U << fg_b, memory_order_relaxed);
                    mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
                    if (asym_h == 2U || fg_b != asym_h) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[1], 2U, memory_order_relaxed);
                        if (sl + 1U < 128U) {
                            gb_u8 om = gb_u8((pst << 2U) | (1U << fg_b));
                            gb_u32 len_d = gb_u32(meta.sjdb_overhang) - gb_u32(sj1);
                            gb_u32 pr_a  = gb_u32(pr) + len_d;
                            gb_u32 sj_pk_d = (gb_u32(pr) & 0x1FFU) | ((len_d & 0x1FFU) << 9U) | (fg_b << 18U);
                            gb_u32 sj_pk_a = (pr_a & 0x1FFU) | (((gb_u32(plen) - len_d) & 0x1FFU) << 9U) | (fg_b << 18U);
                            tg_out_g[sl]         = gb_u32(sje.d_start + sj1);
                            tg_out_meta[sl]      = om;
                            tg_out_pk[sl]        = sj_pk_d;
                            tg_out_g[sl + 1U]    = gb_u32(sje.a_start);
                            tg_out_meta[sl + 1U] = om;
                            tg_out_pk[sl + 1U]   = sj_pk_a;
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[2], 2U, memory_order_relaxed);
                        }
                    }
                }
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    gb_u32 l0_st_idx = 0xFFFFFFFFU;
    gb_u32 l0_nin    = 0U;
    gb_u32 l0_now    = 0U;
    const gb_u32 fl = atomic_load_explicit(&tg_cnts[2], memory_order_relaxed);
    const gb_u32 ow_mmask = atomic_load_explicit(&tg_cnts[3], memory_order_relaxed);
    const bool single_mate_ow = (!is_se && (ow_mmask == 1U || ow_mmask == 2U));
    const gb_u32 fl_chk = single_mate_ow ? (fl & 5U) : (fl & 7U);
    if (fl_chk != 0U) {
        if (lane == 0U) summaries[r_idx].fast_pad = (fl & 1U) ? 17U : ((fl & 2U) ? 18U : 19U);
    } else if (single_mate_ow) {
        if (lane == 0U) {
            uint dst = atomic_fetch_add_explicit(&scan_hdr->active_count, 1U, memory_order_relaxed);
            if (dst < kHiNaMaxStates) {
                atomic_fetch_add_explicit(&scan_hdr->tg_x, 1U, memory_order_relaxed);
                l0_st_idx = dst;
                l0_nin    = atomic_load_explicit(&tg_cnts[0], memory_order_relaxed);
                l0_now    = 0U;
                device HiNaState& st = hina_states[dst];
                st.r_idx    = r_idx;
                st.s0_str   = s0_str;
                st.anchor_g = anchor_g;
                st.n_in     = l0_nin;
                st.n_ow     = 0U;
                st.flags    = 0U;
                st.pad0     = ((((ow_mmask == 1U) ? l_m0 : (l_read - l_m0 - 1U)) + 16U) & 0xFFFFU) | (2U << 16U);
                st.min_ow0  = 0xFFFFFFFFU; st.max_ow0 = 0U;
                st.min_ow1  = 0xFFFFFFFFU; st.max_ow1 = 0U;
                st.ow_mask0 = 0ULL;  st.ow_mask1 = 0ULL;
            }
        }
    } else {
        const gb_u32 raw_ow = atomic_load_explicit(&tg_cnts[1], memory_order_relaxed);
        gb_u32 nu = 0U;
        bool ok_ow = true;
        gb_u32 ow_rej = 0U;
        for (gb_u32 i = 0U; i < raw_ow; ++i) {
            gb_u64 wg   = gb_u64(tg_out_g[i]);
            gb_u8  wm   = tg_out_meta[i];
            gb_u32 wpk  = tg_out_pk[i];
            gb_u32 ws   = wm >> 2U;
            gb_u32 wf   = (wpk >> 18U) & 1U;
            gb_u64 pr_h = gb_u64(wpk & 0x1FFU);
            bool   is_sj_h    = ((wpk >> 19U) & 1U) != 0U;
            bool   valid_diag = (!is_sj_h) && (wg >= pr_h);
            gb_u32 diag_g     = valid_diag ? gb_u32(wg - pr_h) : 0U;
            bool h0 = (lane < nu) && ((tg_out_meta[lane] >> 2U) == ws) &&
                      (wg + 1000000ULL >= gb_u64(tg_out_g[lane])) && (wg <= gb_u64(tg_out_g[lane]) + 1000000ULL);
            gb_u32 w1 = lane + 32U;
            bool h1 = (w1 < nu) && ((tg_out_meta[w1] >> 2U) == ws) &&
                      (wg + 1000000ULL >= gb_u64(tg_out_g[w1])) && (wg <= gb_u64(tg_out_g[w1]) + 1000000ULL);
            gb_u32 mw = simd_min(min(h0 ? lane : 64U, h1 ? w1 : 64U));
            if (mw < 64U) {
                if (lane == 0U) {
                    gb_u32 cur_c = tg_ow_cnt[mw][is_se ? 0U : wf];
                    if (is_se) {
                        if (!valid_diag) {
                            tg_ow_cnt[mw][0] = 9U;
                        } else if (cur_c < 9U) {
                            bool dup_d = false;
                            for (gb_u32 k = 0U; k < cur_c && k < 8U; ++k) {
                                if (tg_ow_hitg[mw][k] == diag_g) { dup_d = true; break; }
                            }
                            if (!dup_d) {
                                if (cur_c < 8U) {
                                    tg_ow_hitg[mw][cur_c] = diag_g;
                                    tg_ow_cnt[mw][0] = gb_u8(cur_c + 1U);
                                } else {
                                    tg_ow_cnt[mw][0] = 9U;
                                }
                            }
                        }
                    } else {
                        gb_u32 base = wf << 2U;
                        if (!valid_diag) {
                            tg_ow_cnt[mw][wf] = 5U;
                        } else if (cur_c < 5U) {
                            bool dup_d = false;
                            for (gb_u32 k = 0U; k < cur_c && k < 4U; ++k) {
                                if (tg_ow_hitg[mw][base + k] == diag_g) { dup_d = true; break; }
                            }
                            if (!dup_d) {
                                if (cur_c < 4U) {
                                    tg_ow_hitg[mw][base + cur_c] = diag_g;
                                    tg_ow_cnt[mw][wf] = gb_u8(cur_c + 1U);
                                } else {
                                    tg_ow_cnt[mw][wf] = 5U;
                                }
                            }
                        }
                    }
                }
            } else {
                if (nu < 64U) {
                    if (lane == 0U) {
                        tg_out_g[nu]    = gb_u32(wg);
                        tg_out_meta[nu] = wm;
                        gb_u32 bad_c = is_se ? 9U : 5U;
                        tg_ow_cnt[nu][0] = gb_u8((is_se || wf == 0U) ? (valid_diag ? 1U : bad_c) : 0U);
                        tg_ow_cnt[nu][1] = gb_u8((!is_se && wf == 1U) ? (valid_diag ? 1U : bad_c) : 0U);
                    }
                    if (lane < 8U) {
                        gb_u32 target_slot = is_se ? 0U : (wf << 2U);
                        tg_ow_hitg[nu][lane] = (valid_diag && lane == target_slot) ? diag_g : ~0U;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    ++nu;
                } else {
                    ok_ow = false; ow_rej = 20U;
                    break;
                }
            }
        }
        if (lane == 0U) {
            gb_u64 l0_min0 = ~0ULL, l0_max0 = 0ULL, l0_min1 = ~0ULL, l0_max1 = 0ULL;
            gb_u64 l0_mask0 = 0ULL, l0_mask1 = 0ULL;
            if (ok_ow) {
                for (gb_u32 w = 0U; w < nu; ++w) {
                    gb_u32 c0 = tg_ow_cnt[w][0];
                    gb_u32 c1 = tg_ow_cnt[w][1];
                    if (!is_se && c0 >= 5U && c1 >= 5U) { ok_ow = false; ow_rej = 21U; break; }
                    if (is_se && c0 >= 9U) { ok_ow = false; ow_rej = 21U; break; }
                    gb_u32 ws_w = (tg_out_meta[w] >> 2U) & 1U;
                    tg_out_meta[w] = gb_u8(ws_w << 4U);
                    gb_u64 wg = tg_out_g[w];
                    gb_u32 b_lo = gb_u32(((wg > 1000000ULL) ? (wg - 1000000ULL) : 0ULL) >> 26U);
                    gb_u32 b_hi = gb_u32((wg + 1000000ULL) >> 26U);
                    gb_u64 bbits = ((b_lo < 64U) ? (1ULL << b_lo) : 0ULL) | ((b_hi < 64U) ? (1ULL << b_hi) : 0ULL);
                    if (ws_w == 0U) {
                        if (wg < l0_min0) l0_min0 = wg;
                        if (wg > l0_max0) l0_max0 = wg;
                        l0_mask0 |= bbits;
                    } else {
                        if (wg < l0_min1) l0_min1 = wg;
                        if (wg > l0_max1) l0_max1 = wg;
                        l0_mask1 |= bbits;
                    }
                }
            }
            if (ok_ow && nu <= 64U) {
                uint dst = atomic_fetch_add_explicit(&scan_hdr->active_count, 1U, memory_order_relaxed);
                if (dst < kHiNaMaxStates) {
                    atomic_fetch_add_explicit(&scan_hdr->tg_x, 1U, memory_order_relaxed);
                    l0_st_idx = dst;
                    l0_nin    = atomic_load_explicit(&tg_cnts[0], memory_order_relaxed);
                    l0_now    = nu;
                    device HiNaState& st = hina_states[dst];
                    st.r_idx    = r_idx;
                    st.s0_str   = s0_str;
                    st.anchor_g = anchor_g;
                    st.n_in     = l0_nin;
                    st.n_ow     = nu;
                    st.flags    = 0U;
                    gb_u32 sm_ub_a = (asym_h != 2U && ((ow_mmask & (1U << asym_h)) != 0U)) ? (((asym_h == 0U) ? l_m0 : (l_read - l_m0 - 1U)) + 16U) : 0U;
                    st.pad0     = (sm_ub_a & 0xFFFFU) | (asym_h << 16U);
                    st.min_ow0  = (l0_min0 == ~0ULL) ? 0xFFFFFFFFU : gb_u32(l0_min0);
                    st.max_ow0  = gb_u32(l0_max0);
                    st.min_ow1  = (l0_min1 == ~0ULL) ? 0xFFFFFFFFU : gb_u32(l0_min1);
                    st.max_ow1  = gb_u32(l0_max1);
                    st.ow_mask0 = l0_mask0;
                    st.ow_mask1 = l0_mask1;
                }
            } else {
                summaries[r_idx].fast_pad = (ow_rej != 0U) ? ow_rej : 20U;
            }
        }
    }
    const gb_u32 st_idx = simd_broadcast(l0_st_idx, 0U);
    if (st_idx >= kHiNaMaxStates) return;
    const gb_u32 n_in = simd_broadcast(l0_nin, 0U);
    const gb_u32 n_ow = simd_broadcast(l0_now, 0U);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device HiNaState& st = hina_states[st_idx];
    if (lane < 10U) st.out_cov[lane] = atomic_load_explicit(&tg_out_cov[lane], memory_order_relaxed);
    for (gb_u32 i = lane; i < n_in; i += 32U) {
        st.in_g[i]    = tg_in_g[i];
        st.in_pack[i] = tg_in_pack[i];
    }
    for (gb_u32 w = lane; w < n_ow; w += 32U) {
        st.ow_g[w]       = tg_out_g[w];
        st.ow_meta[w]    = tg_out_meta[w];
        st.ow_cnt[w][0]  = gb_u8(min(gb_u32(tg_ow_cnt[w][0]), 255U));
        st.ow_cnt[w][1]  = gb_u8(min(gb_u32(tg_ow_cnt[w][1]), 255U));
        for (gb_u32 k = 0U; k < 8U; ++k) atomic_store_explicit(&st.ow_hitg[w][k], tg_ow_hitg[w][k], memory_order_relaxed);
    }
}

// Stage-2B (256-lane Wide-TG): High-occupancy coalesced scanner for nrep > 50 SA entries!
kernel void star_mmp_hina_scan256_kernel(
    constant IndexMeta& meta                     [[buffer(0)]],
    constant SeedSearchParams& params            [[buffer(1)]],
    device const gb_u32* read_lengths            [[buffer(2)]],
    device const SeedPiece* pieces_flat          [[buffer(3)]],
    device const ReadSeedSummary* summaries      [[buffer(4)]],
    device const MergedIndirectHeader* scan_hdr  [[buffer(5)]],
    device HiNaState* hina_states                [[buffer(6)]],
    device const gb_u64* sa_s0                   [[buffer(7)]],
    device const SjdbEntry* sj_table             [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]],
    uint tgsz [[threads_per_threadgroup]])
{
    threadgroup gb_u32      tg_in_g[48];
    threadgroup gb_u32      tg_in_pack[48];
    threadgroup gb_u32      tg_ow_g[64];
    threadgroup gb_u8       tg_ow_meta[64];
    threadgroup atomic_uint tg_ow_cnt[64][2];
    threadgroup atomic_uint tg_cnts[4];
    threadgroup atomic_uint tg_out_cov[10];
    threadgroup atomic_uint tg_ow_m4_a[2][32]; // 1024-bit 4MB-bin fine mask per strand (256B)
    threadgroup gb_u32      tg_ow_m4[2][32];   // non-atomic read-only snapshot for hot SA scan loop (256B)
    threadgroup gb_u8       tg_hi_p[64];       // compact list of high-repeat pieces (bucket<<6 | p)

    const uint scan_n = min(atomic_load_explicit(&scan_hdr->active_count, memory_order_relaxed), kHiNaMaxStates);
    if (tgid >= scan_n) return;

    device HiNaState& st  = hina_states[tgid];
    const gb_u64 sj_lim_chk = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    if (sj_lim_chk >= 0xFFFFFFF0ULL) { if (lid == 0U) st.flags = 4U; return; }
    const gb_u32 r_idx    = st.r_idx;
    const gb_u32 s0_str   = st.s0_str;
    const gb_u64 anchor_g = st.anchor_g;
    const gb_u32 old_n_in = st.n_in;
    const gb_u32 n_ow     = st.n_ow;
    const gb_u32 asym_h   = (st.pad0 >> 16U) & 3U;
    const gb_u32 min_ow0  = gb_u32(st.min_ow0);
    const gb_u32 max_ow0  = gb_u32(st.max_ow0);
    const gb_u32 min_ow1  = gb_u32(st.min_ow1);
    const gb_u32 max_ow1  = gb_u32(st.max_ow1);

    if (lid == 0U) {
        atomic_store_explicit(&tg_cnts[0], old_n_in, memory_order_relaxed);
        atomic_store_explicit(&tg_cnts[2], 0U, memory_order_relaxed);
    }
    if (n_ow > 0U) {
        if (lid < 10U) {
            atomic_store_explicit(&tg_out_cov[lid], st.out_cov[lid], memory_order_relaxed);
        }
        if (lid < 64U) atomic_store_explicit(&tg_ow_m4_a[lid >> 5U][lid & 31U], 0U, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lid < n_ow) {
            gb_u64 wg = st.ow_g[lid];
            gb_u8  wm = st.ow_meta[lid];
            tg_ow_g[lid]    = gb_u32(wg);
            tg_ow_meta[lid] = wm;
            atomic_store_explicit(&tg_ow_cnt[lid][0], st.ow_cnt[lid][0], memory_order_relaxed);
            atomic_store_explicit(&tg_ow_cnt[lid][1], st.ow_cnt[lid][1], memory_order_relaxed);
            gb_u32 ws = (wm >> 4U) & 1U;
            gb_u32 b_lo = gb_u32(((wg > 1000000ULL) ? (wg - 1000000ULL) : 0ULL) >> 22U);
            gb_u32 b_hi = gb_u32((wg + 1000000ULL) >> 22U);
            if (b_lo < 1024U) atomic_fetch_or_explicit(&tg_ow_m4_a[ws][b_lo >> 5U], 1U << (b_lo & 31U), memory_order_relaxed);
            if (b_hi < 1024U && b_hi != b_lo) atomic_fetch_or_explicit(&tg_ow_m4_a[ws][b_hi >> 5U], 1U << (b_hi & 31U), memory_order_relaxed);
        }
    }
    const gb_u32 n_p      = summaries[r_idx].n_p;
    if (lid == 0U) atomic_store_explicit(&tg_cnts[3], 0U, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n_ow > 0U && lid < 64U) {
        tg_ow_m4[lid >> 5U][lid & 31U] = atomic_load_explicit(&tg_ow_m4_a[lid >> 5U][lid & 31U], memory_order_relaxed);
    }
    const gb_u32 l_packed = read_lengths[r_idx];
    const gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0           = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;
    if (kSeMode == 1 && l_m0 >= l_read) { if (lid == 0U) st.flags = 4U; return; }
    const bool is_se      = (kSeMode == 2) ? true : ((kSeMode == 1) ? false : (l_m0 >= l_read));
    const gb_u64 sj_lim   = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    DirectArrayView sa_view{sa_s0};
    device const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

    auto mark_ow_cov = [&](gb_u32 r0, gb_u32 r1) {
        if (r0 >= 320U || r1 <= r0) return;
        if (r1 > 320U) r1 = 320U;
        gb_u32 w0 = r0 >> 5U, w1 = (r1 - 1U) >> 5U;
        for (gb_u32 w = w0; w <= w1; ++w) {
            gb_u32 lo = (w == w0) ? (r0 & 31U) : 0U;
            gb_u32 hi = (w == w1) ? (((r1 - 1U) & 31U) + 1U) : 32U;
            gb_u32 len = hi - lo;
            gb_u32 m = (len >= 32U) ? 0xFFFFFFFFU : (((1U << len) - 1U) << lo);
            atomic_fetch_or_explicit(&tg_out_cov[w], m, memory_order_relaxed);
        }
    };

    const uint lane = lid & 31U;
    if (lid < n_p) {
        SeedPiece sp0 = seed_in[lid];
        gb_u64 nr0 = sp0.n_rep();
        gb_u32 f0  = sp0.i_frag() & 1U;
        bool is_asym0 = (n_ow > 0U && asym_h != 2U && f0 == asym_h && nr0 > 0ULL && nr0 <= 50ULL);
        if (nr0 > 50ULL || is_asym0) {
            gb_u32 bkt = (nr0 <= 1024ULL) ? 0U : ((nr0 <= 8192ULL) ? 1U : 2U);
            gb_u32 pos = atomic_fetch_add_explicit(&tg_cnts[3], 1U, memory_order_relaxed);
            if (pos < 64U) tg_hi_p[pos] = gb_u8((bkt << 6U) | (lid & 63U));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const gb_u32 n_hi = min(atomic_load_explicit(&tg_cnts[3], memory_order_relaxed), 64U);
    const gb_u64 anc_lo = (anchor_g > 917504ULL) ? (anchor_g - 917504ULL) : 0ULL;
    const gb_u64 anc_hi = anchor_g + 917504ULL;
    if (n_ow == 0U) {
        for (gb_u32 pass = 0U; pass < 3U; ++pass) {
            gb_u32 stop_pass = simd_broadcast((lane == 0U) ? (atomic_load_explicit(&tg_cnts[2], memory_order_relaxed) & 15U) : 0U, 0U);
            if (stop_pass != 0U) break;
        for (gb_u32 hi = 0U; hi < n_hi; ++hi) {
            gb_u8 hp = tg_hi_p[hi];
            if ((gb_u32(hp) >> 6U) != pass) continue;
            gb_u32 stop_p = simd_broadcast((lane == 0U) ? (atomic_load_explicit(&tg_cnts[2], memory_order_relaxed) & 15U) : 0U, 0U);
            if (stop_p != 0U) break;
            gb_u32 p = gb_u32(hp) & 63U;
            SeedPiece sp = seed_in[p];
            gb_u64 nrep  = sp.n_rep();
            gb_u64 plen  = sp.length;
            gb_u32 pdir  = sp.dir();
            gb_u32 pfrag = sp.i_frag();
            gb_u64 pr0   = sp.r_start;
            gb_u32 f_idx = pfrag & 1U;
            if (plen + pr0 > gb_u64(l_read) || meta.n_genome < plen) {
                if (lid == 0U) atomic_fetch_or_explicit(&tg_cnts[2], 4U, memory_order_relaxed);
                break;
            }
            const gb_u64 pr = (s0_str != 0U) ? (gb_u64(l_read) - (plen + pr0)) : pr0;
            const gb_u64 ngen_m_len = meta.n_genome - plen;
            const gb_u32 want_raw_s = s0_str ^ pdir;
            const gb_u32 in_pack_base = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | (f_idx << 18U);
            auto proc_sa_n0 = [&](gb_u64 raw_sa) {
                gb_u32 raw_str = gb_u32(raw_sa >> meta.g_strand_bit);
                if (raw_str != want_raw_s) return;
                gb_u64 pg = raw_sa & meta.g_strand_mask;
                if (raw_str != 0U) {
                    if (pg > ngen_m_len) {
                        atomic_fetch_or_explicit(&tg_cnts[2], 4U, memory_order_relaxed);
                        return;
                    }
                    pg = ngen_m_len - pg;
                }
                if (pg < sj_lim) {
                    if (pg >= anc_lo && pg <= anc_hi) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[0], 1U, memory_order_relaxed);
                        if (sl < 48U) {
                            tg_in_g[sl]    = gb_u32(pg);
                            tg_in_pack[sl] = in_pack_base;
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[2], 1U, memory_order_relaxed);
                        }
                    }
                } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                    gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                    divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                    if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) return;
                    if (isj >= meta.sjdb_n) return;
                    SjdbEntry sje = sj_table[isj];
                    if ((sje.d_start >= anc_lo && sje.d_start <= anc_hi) || (sje.a_start >= anc_lo && sje.a_start <= anc_hi)) {
                        uint sl = atomic_fetch_add_explicit(&tg_cnts[0], 1U, memory_order_relaxed);
                        if (sl < 48U) {
                            tg_in_g[sl]    = isj;
                            tg_in_pack[sl] = in_pack_base | (1U << 19U) | ((gb_u32(sj1) & 0x3FFU) << 20U);
                        } else {
                            atomic_fetch_or_explicit(&tg_cnts[2], 1U, memory_order_relaxed);
                        }
                    }
                }
            };
            const gb_u64 step1 = gb_u64(tgsz);
            const gb_u64 step2 = step1 << 1ULL;
            const gb_u64 step3 = step2 + step1;
            const gb_u64 step4 = step1 << 2ULL;
            for (gb_u64 k = gb_u64(lid); k < nrep; k += step4) {
                if (k >= step4) {
                    gb_u32 stp = simd_broadcast((lane == 0U) ? (atomic_load_explicit(&tg_cnts[2], memory_order_relaxed) & 15U) : 0U, 0U);
                    if (stp != 0U) break;
                }
                gb_u64 raw_sa0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                bool has1 = (k + step1 < nrep);
                bool has2 = (k + step2 < nrep);
                bool has3 = (k + step3 < nrep);
                gb_u64 raw_sa1 = has1 ? packed_read_any(sa_view, sp.sa_start + k + step1, meta.sa_word_bits, meta.shard_shift, meta.shard_mask) : 0ULL;
                gb_u64 raw_sa2 = has2 ? packed_read_any(sa_view, sp.sa_start + k + step2, meta.sa_word_bits, meta.shard_shift, meta.shard_mask) : 0ULL;
                gb_u64 raw_sa3 = has3 ? packed_read_any(sa_view, sp.sa_start + k + step3, meta.sa_word_bits, meta.shard_shift, meta.shard_mask) : 0ULL;
                proc_sa_n0(raw_sa0);
                if (has1) proc_sa_n0(raw_sa1);
                if (has2) proc_sa_n0(raw_sa2);
                if (has3) proc_sa_n0(raw_sa3);
            }
        }
        }
    } else {
        const gb_u32 active_str_mask = (1U << s0_str) | ((min_ow0 <= max_ow0) ? 1U : 0U) | ((min_ow1 <= max_ow1) ? 2U : 0U);
        for (gb_u32 pass = 0U; pass < 3U; ++pass) {
            gb_u32 stop_pass = simd_broadcast((lane == 0U) ? (atomic_load_explicit(&tg_cnts[2], memory_order_relaxed) & 15U) : 0U, 0U);
            if (stop_pass != 0U) break;
        for (gb_u32 hi = 0U; hi < n_hi; ++hi) {
            gb_u8 hp = tg_hi_p[hi];
            if ((gb_u32(hp) >> 6U) != pass) continue;
            gb_u32 stop_p = simd_broadcast((lane == 0U) ? (atomic_load_explicit(&tg_cnts[2], memory_order_relaxed) & 15U) : 0U, 0U);
            if (stop_p != 0U) break;
            gb_u32 p = gb_u32(hp) & 63U;
            SeedPiece sp = seed_in[p];
            gb_u64 nrep  = sp.n_rep();
            gb_u32 pfrag = sp.i_frag();
            gb_u32 f_idx = pfrag & 1U;
            bool is_asym_le50 = (pass == 0U && asym_h != 2U && f_idx == asym_h && nrep > 0ULL && nrep <= 50ULL);
            gb_u64 plen  = sp.length;
            gb_u32 pdir  = sp.dir();
            gb_u64 pr0   = sp.r_start;
            if (plen + pr0 > gb_u64(l_read) || meta.n_genome < plen) {
                if (lid == 0U) atomic_fetch_or_explicit(&tg_cnts[2], 4U, memory_order_relaxed);
                break;
            }
            const gb_u64 r_rev = gb_u64(l_read) - (plen + pr0);
            const gb_u64 ngen_m_len = meta.n_genome - plen;
            const gb_u32 anc32 = gb_u32(anchor_g);
            bool piece_hit_ow = false;
            auto proc_sa_ow = [&](gb_u64 raw_sa) {
                gb_u32 raw_str = gb_u32(raw_sa >> meta.g_strand_bit);
                gb_u32 pst = raw_str ^ pdir;
                if (((active_str_mask >> pst) & 1U) == 0U) return;
                gb_u64 pg = raw_sa & meta.g_strand_mask;
                if (raw_str != 0U) {
                    if (pg > ngen_m_len) {
                        atomic_fetch_or_explicit(&tg_cnts[2], 4U, memory_order_relaxed);
                        return;
                    }
                    pg = ngen_m_len - pg;
                }
                gb_u64 pr  = (pst != 0U) ? r_rev : pr0;
                if (pg < sj_lim) {
                    gb_u32 pg32 = gb_u32(pg);
                    gb_u32 d_anc = (pg32 >= anc32) ? (pg32 - anc32) : (anc32 - pg32);
                    bool in_win = (pst == s0_str) && (d_anc <= 917504U);
                    if (in_win) {
                        if (!is_asym_le50) {
                            uint sl = atomic_fetch_add_explicit(&tg_cnts[0], 1U, memory_order_relaxed);
                            if (sl < 48U) {
                                tg_in_g[sl]    = pg32;
                                tg_in_pack[sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | (f_idx << 18U);
                            } else {
                                atomic_fetch_or_explicit(&tg_cnts[2], 1U, memory_order_relaxed);
                            }
                        }
                    } else {
                        gb_u32 lo_b32 = (pst == 0U) ? min_ow0 : min_ow1;
                        gb_u32 hi_b32 = (pst == 0U) ? max_ow0 : max_ow1;
                        gb_u32 b4   = pg32 >> 22U;
                        if (pg32 + 1000000U >= lo_b32 && (pg32 <= hi_b32 || (pg32 - hi_b32) <= 1000000U) &&
                            (b4 >= 1024U || ((tg_ow_m4[pst][b4 >> 5U] >> (b4 & 31U)) & 1U) != 0U)) {
                            bool valid_d = (pg >= pr);
                            gb_u32 diag_g32 = valid_d ? (pg32 - gb_u32(pr)) : 0U;
                            for (gb_u32 w = 0U; w < n_ow; ++w) {
                                gb_u8 wm = tg_ow_meta[w];
                                gb_u32 wg32 = tg_ow_g[w];
                                gb_u32 dw = (pg32 >= wg32) ? (pg32 - wg32) : (wg32 - pg32);
                                if (((wm >> 4U) & 1U) == pst && dw <= 1000000U) {
                                    piece_hit_ow = true;
                                    if (atomic_load_explicit(&tg_ow_cnt[w][is_se ? 0U : f_idx], memory_order_relaxed) < (is_se ? 9U : 5U)) {
                                        auto cas_ins_h = [&](gb_u32 base, gb_u32 cap, gb_u32 cidx, gb_u32 d32) -> bool {
                                            for (gb_u32 di = 0U; di < cap; ++di) {
                                                gb_u32 cur = atomic_load_explicit(&st.ow_hitg[w][base + di], memory_order_relaxed);
                                                if (cur == d32) return true;
                                                while (cur == ~0U) {
                                                    if (atomic_compare_exchange_weak_explicit(&st.ow_hitg[w][base + di], &cur, d32,
                                                                                              memory_order_relaxed, memory_order_relaxed)) {
                                                        atomic_fetch_add_explicit(&tg_ow_cnt[w][cidx], 1U, memory_order_relaxed);
                                                        return true;
                                                    }
                                                    if (cur == d32) return true;
                                                }
                                            }
                                            return false;
                                        };
                                        if (is_se) {
                                            if (!valid_d || !cas_ins_h(0U, 8U, 0U, diag_g32)) {
                                                atomic_store_explicit(&tg_ow_cnt[w][0], 9U, memory_order_relaxed);
                                                atomic_fetch_or_explicit(&tg_cnts[2], 8U, memory_order_relaxed);
                                            }
                                        } else {
                                            if (!valid_d || !cas_ins_h(f_idx << 2U, 4U, f_idx, diag_g32)) {
                                                atomic_fetch_or_explicit(&tg_ow_cnt[w][f_idx], 8U, memory_order_relaxed);
                                                if (atomic_load_explicit(&tg_ow_cnt[w][1U - f_idx], memory_order_relaxed) >= 5U) {
                                                    atomic_fetch_or_explicit(&tg_cnts[2], 8U, memory_order_relaxed);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (meta.sjdb_length > 0U && meta.sjdb_n > 0U) {
                    gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                    divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                    if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) return;
                    if (isj >= meta.sjdb_n) return;
                    SjdbEntry sje = sj_table[isj];
                    bool in_win = (pst == s0_str) && (((sje.d_start + 917504ULL >= anchor_g) && (sje.d_start <= anchor_g + 917504ULL)) || ((sje.a_start + 917504ULL >= anchor_g) && (sje.a_start <= anchor_g + 917504ULL)));
                    if (in_win) {
                        if (!is_asym_le50) {
                            uint sl = atomic_fetch_add_explicit(&tg_cnts[0], 1U, memory_order_relaxed);
                            if (sl < 48U) {
                                tg_in_g[sl]    = isj;
                                tg_in_pack[sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) |
                                                 (f_idx << 18U) | (1U << 19U) | ((gb_u32(sj1) & 0x3FFU) << 20U);
                            } else {
                                atomic_fetch_or_explicit(&tg_cnts[2], 1U, memory_order_relaxed);
                            }
                        }
                    } else {
                        gb_u32 bd4 = gb_u32(sje.d_start >> 22U);
                        gb_u32 ba4 = gb_u32(sje.a_start >> 22U);
                        bool hit_d4 = (bd4 >= 1024U) || (((tg_ow_m4[pst][bd4 >> 5U] >> (bd4 & 31U)) & 1U) != 0U);
                        bool hit_a4 = (ba4 >= 1024U) || (((tg_ow_m4[pst][ba4 >> 5U] >> (ba4 & 31U)) & 1U) != 0U);
                        if (!(hit_d4 || hit_a4)) return;
                        gb_u64 d_g = sje.d_start + sj1;
                        gb_u64 a_r = pr + (gb_u64(meta.sjdb_overhang) - sj1);
                        bool vd_sj = (d_g >= pr) && (sje.a_start >= a_r);
                        gb_u64 d_diag_sj = vd_sj ? (d_g - pr) : 0ULL;
                        gb_u64 a_diag_sj = vd_sj ? (sje.a_start - a_r) : 0ULL;
                        for (gb_u32 w = 0U; w < n_ow; ++w) {
                            gb_u8 wm = tg_ow_meta[w];
                            if (((wm >> 4U) & 1U) == pst) {
                                gb_u64 wg = gb_u64(tg_ow_g[w]);
                                if ((sje.d_start + 1000000ULL >= wg && sje.d_start <= wg + 1000000ULL) ||
                                    (sje.a_start + 1000000ULL >= wg && sje.a_start <= wg + 1000000ULL)) {
                                    piece_hit_ow = true;
                                    if (atomic_load_explicit(&tg_ow_cnt[w][is_se ? 0U : f_idx], memory_order_relaxed) < (is_se ? 9U : 5U)) {
                                        auto cas_ins_hsj = [&](gb_u32 base, gb_u32 cap, gb_u32 cidx, gb_u32 d32) -> bool {
                                            for (gb_u32 di = 0U; di < cap; ++di) {
                                                gb_u32 cur = atomic_load_explicit(&st.ow_hitg[w][base + di], memory_order_relaxed);
                                                if (cur == d32) return true;
                                                while (cur == ~0U) {
                                                    if (atomic_compare_exchange_weak_explicit(&st.ow_hitg[w][base + di], &cur, d32,
                                                                                              memory_order_relaxed, memory_order_relaxed)) {
                                                        atomic_fetch_add_explicit(&tg_ow_cnt[w][cidx], 1U, memory_order_relaxed);
                                                        return true;
                                                    }
                                                    if (cur == d32) return true;
                                                }
                                            }
                                            return false;
                                        };
                                        if (is_se) {
                                            if (!vd_sj || !cas_ins_hsj(0U, 8U, 0U, gb_u32(d_diag_sj)) || !cas_ins_hsj(0U, 8U, 0U, gb_u32(a_diag_sj))) {
                                                atomic_store_explicit(&tg_ow_cnt[w][0], 9U, memory_order_relaxed);
                                                atomic_fetch_or_explicit(&tg_cnts[2], 8U, memory_order_relaxed);
                                            }
                                        } else {
                                            gb_u32 base = f_idx << 2U;
                                            if (!vd_sj || !cas_ins_hsj(base, 4U, f_idx, gb_u32(d_diag_sj)) || !cas_ins_hsj(base, 4U, f_idx, gb_u32(a_diag_sj))) {
                                                atomic_fetch_or_explicit(&tg_ow_cnt[w][f_idx], 8U, memory_order_relaxed);
                                                if (atomic_load_explicit(&tg_ow_cnt[w][1U - f_idx], memory_order_relaxed) >= 5U) {
                                                    atomic_fetch_or_explicit(&tg_cnts[2], 8U, memory_order_relaxed);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            };
            const gb_u64 step1 = gb_u64(tgsz);
            const gb_u64 step2 = step1 << 1ULL;
            const gb_u64 step3 = step2 + step1;
            const gb_u64 step4 = step1 << 2ULL;
            for (gb_u64 k = gb_u64(lid); k < nrep; k += step4) {
                if (k >= step4) {
                    gb_u32 stp = simd_broadcast((lane == 0U) ? (atomic_load_explicit(&tg_cnts[2], memory_order_relaxed) & 15U) : 0U, 0U);
                    if (stp != 0U) break;
                }
                gb_u64 raw_sa0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                bool has1 = (k + step1 < nrep);
                bool has2 = (k + step2 < nrep);
                bool has3 = (k + step3 < nrep);
                gb_u64 raw_sa1 = has1 ? packed_read_any(sa_view, sp.sa_start + k + step1, meta.sa_word_bits, meta.shard_shift, meta.shard_mask) : 0ULL;
                gb_u64 raw_sa2 = has2 ? packed_read_any(sa_view, sp.sa_start + k + step2, meta.sa_word_bits, meta.shard_shift, meta.shard_mask) : 0ULL;
                gb_u64 raw_sa3 = has3 ? packed_read_any(sa_view, sp.sa_start + k + step3, meta.sa_word_bits, meta.shard_shift, meta.shard_mask) : 0ULL;
                proc_sa_ow(raw_sa0);
                if (has1) proc_sa_ow(raw_sa1);
                if (has2) proc_sa_ow(raw_sa2);
                if (has3) proc_sa_ow(raw_sa3);
            }
            if (simd_any(piece_hit_ow) && lane == 0U) {
                mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
            }
        }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const gb_u32 fl = atomic_load_explicit(&tg_cnts[2], memory_order_relaxed);
    if ((fl & 15U) != 0U) {
        if (lid == 0U) st.flags = fl;
        return;
    }
    const gb_u32 new_n_in = atomic_load_explicit(&tg_cnts[0], memory_order_relaxed);
    if (lid == 0U) {
        st.n_in  = new_n_in;
        st.flags = 0U;
    }
    if (lid >= old_n_in && lid < new_n_in && lid < 48U) {
        st.in_g[lid]    = tg_in_g[lid];
        st.in_pack[lid] = tg_in_pack[lid];
    }
    if (n_ow > 0U) {
        if (lid < 10U) {
            st.out_cov[lid] = atomic_load_explicit(&tg_out_cov[lid], memory_order_relaxed);
        }
        if (lid < n_ow) {
            st.ow_cnt[lid][0] = gb_u8(min(atomic_load_explicit(&tg_ow_cnt[lid][0], memory_order_relaxed), 255U));
            st.ow_cnt[lid][1] = gb_u8(min(atomic_load_explicit(&tg_ow_cnt[lid][1], memory_order_relaxed), 255U));
        }
    }
}

// Stage-2C (32-lane TG): Parallel Kadane UB + Main-Window Certification for surviving na > 4k reads
kernel void star_mmp_hina_finalize_kernel(
    constant IndexMeta& meta                     [[buffer(0)]],
    device const gb_u8* g1_base                  [[buffer(1)]],
    device const gb_u8* seq_flat                 [[buffer(2)]],
    device const gb_u32* read_offsets            [[buffer(3)]],
    device const gb_u32* read_lengths            [[buffer(4)]],
    device ReadSeedSummary* summaries            [[buffer(5)]],
    constant KernelDispatchFlags& kflags         [[buffer(6)]],
    device const MergedIndirectHeader* scan_hdr  [[buffer(7)]],
    device HiNaState* hina_states                [[buffer(8)]],
    device const SjdbEntry* sj_table             [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lid  [[thread_index_in_threadgroup]])
{
    threadgroup gb_u32 tg_ow_ub[64];
    threadgroup gb_u32 tg_cand[64]; // [0..31]=cand_gl(u32), [32..63]=packed(rmin|rmax<<10|maxlen<<20) -> -448B/lane spill!
    threadgroup gb_u32 tg_spur_cov[10];
    threadgroup gb_u32 tg_se_tail[11];
    threadgroup atomic_uint tg_ow_ps[40];
    threadgroup gb_u32 tg_ow_req[4];
    threadgroup gb_u32 tg_se_out[8];
    const uint lane   = lid & 31U;
    const uint scan_n = min(atomic_load_explicit(&scan_hdr->active_count, memory_order_relaxed), kHiNaMaxStates);
    if (tgid >= scan_n) return;

    device HiNaState& st = hina_states[tgid];
    const gb_u32 r_idx  = st.r_idx;
    const gb_u32 fl     = st.flags;
    if ((fl & 15U) != 0U) {
        if (lane == 0U) {
            summaries[r_idx].fast_pad = (fl & 1U) ? 17U : ((fl & 2U) ? 18U : ((fl & 4U) ? 19U : 21U));
        }
        return;
    }

    const gb_u32 s0_str   = st.s0_str;
    const gb_u32 n_in     = st.n_in;
    const gb_u32 n_ow     = st.n_ow;
    const gb_u32 l_packed = read_lengths[r_idx];
    const gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0           = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;
    if (kSeMode == 1 && l_m0 >= l_read) return;
    const bool is_se      = (kSeMode == 2) ? true : ((kSeMode == 1) ? false : (l_m0 >= l_read));
    const gb_u32 l_m1     = is_se ? 0U : (l_read - l_m0 - 1U);
    const gb_u64 read_off = gb_u64(read_offsets[r_idx]);
    const gb_u64 sj_lim   = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    const bool vec64_en   = (kflags.use_vec64 != 0U);

    // Phase 3a (Lane 0): Main-window assembly + validation BEFORE Phase 2c (e37p48b)
    if (lane == 0U) { tg_ow_req[0] = 0U; tg_se_tail[0] = 0U; }
    // e37p72a: SE metadata stored in tg_se_out[0..6] instead of 12 live registers across Phase 2c
    if (lane == 0U) [&]() {
    const gb_u32 sm_ow_ub = st.pad0 & 0xFFFFU;
    const bool has_ow_eff = (n_ow > 0U || sm_ow_ub > 0U);
    if (sm_ow_ub >= (is_se ? l_read : (l_m0 + l_m1))) { summaries[r_idx].fast_pad = 22U; return; }
    if (n_in == 0U || n_in > 48U) { summaries[r_idx].fast_pad |= (1U << 8U); return; }

    device ReadSeedSummary& sum = summaries[r_idx];
    const gb_u32 left_frag = is_se ? 0U : ((s0_str == 0U) ? 0U : 1U);
    const gb_u32 len_L     = is_se ? l_read : ((s0_str == 0U) ? l_m0 : l_m1);
    const gb_u32 len_R     = is_se ? 0U     : ((s0_str == 0U) ? l_m1 : l_m0);
    const gb_u32 r_off_R   = is_se ? l_read : (len_L + 1U);

    gb_u8  cand_cnt[2] = {0U, 0U};
    bool   cand_ovf[2] = {false, false};
    threadgroup gb_u32* cand_gl_tg = &tg_cand[0];
    threadgroup gb_u32* cand_pk_tg = &tg_cand[32];
    bool   has_sj[2]    = {false, false};
    gb_u8  sj_cnt[2]    = {0U, 0U};
    bool   has_g0[2]    = {false, false};
    gb_u32 sj_id[2]     = {kNoSjId, kNoSjId};
    gb_u16 sj_sp[2]     = {0U, 0U};
    gb_u32 sj2_id[2]    = {kNoSjId, kNoSjId};
    gb_u16 sj2_sp[2]    = {0U, 0U};
    gb_u32 m_g0[2]      = {0U, 0U};
    gb_u32 m_g1[2]      = {0U, 0U};
    gb_u32 m_g2[2]      = {0U, 0U};
    gb_u8  sh_l[2]      = {0U, 0U};
    gb_u8  sh_r[2]      = {0U, 0U};
    gb_u8  sj_mot[2]    = {0U, 0U};
    gb_u8  sh2_l[2]     = {0U, 0U};
    gb_u8  sh2_r[2]     = {0U, 0U};
    gb_u8  sj2_mot[2]   = {0U, 0U};
    gb_u16 mate_rmin[2] = {0xFFFFU, 0xFFFFU};
    gb_u16 mate_rmax[2] = {0U, 0U};
    bool   any_sj       = false;
    bool   has_spur[2]  = {false, false};

    for (gb_u32 i = 0U; i < n_in; ++i) {
        gb_u32 pk    = st.in_pack[i];
        gb_u64 pr    = gb_u64(pk & 0x1FFU);
        gb_u64 plen  = gb_u64((pk >> 9U) & 0x1FFU);
        gb_u32 pfrag = (pk >> 18U) & 1U;
        bool   is_sj = ((pk >> 19U) & 1U) != 0U;

        gb_u32 m = 0U; gb_u64 loc_r = pr; gb_u32 m_len = len_L;
        if (!is_se) {
            if (pfrag == left_frag) {
                if (pr + plen > gb_u64(len_L)) return;
                m = 0U; loc_r = pr; m_len = len_L;
            } else {
                if (pr < gb_u64(r_off_R) || pr + plen > gb_u64(l_read)) return;
                m = 1U; loc_r = pr - gb_u64(r_off_R); m_len = len_R;
            }
        } else if (pr + plen > gb_u64(len_L)) {
            return;
        }

        if (!is_sj) {
            gb_u64 pg = st.in_g[i];
            if (pg < loc_r) { cand_ovf[m] = true; continue; }
            gb_u32 gl32 = gb_u32(pg - loc_r);
            gb_u32 r0 = gb_u32(loc_r), r1 = gb_u32(loc_r + plen), pl32 = gb_u32(plen);
            gb_u8 cc = cand_cnt[m];
            gb_u32 mbase = m << 4U;
            gb_u8 found = 16U;
            for (gb_u8 k = 0U; k < cc; ++k) {
                if (cand_gl_tg[mbase + k] == gl32) { found = k; break; }
            }
            if (found < 16U) {
                gb_u32 cp = cand_pk_tg[mbase + found];
                gb_u32 c_rmin = cp & 0x3FFU;
                gb_u32 c_rmax = (cp >> 10U) & 0x3FFU;
                gb_u32 c_mlen = (cp >> 20U) & 0x3FFU;
                if (pl32 > c_mlen) c_mlen = pl32;
                if (r0 < c_rmin) c_rmin = r0;
                if (r1 > c_rmax) c_rmax = r1;
                cand_pk_tg[mbase + found] = c_rmin | (c_rmax << 10U) | (c_mlen << 20U);
            } else if (cc < 16U) {
                cand_gl_tg[mbase + cc] = gl32;
                cand_pk_tg[mbase + cc] = (r0 & 0x3FFU) | ((r1 & 0x3FFU) << 10U) | ((pl32 & 0x3FFU) << 20U);
                cand_cnt[m] = cc + 1U;
            } else {
                cand_ovf[m] = true;
            }
        } else {
            gb_u32 isj = gb_u32(st.in_g[i]);
            gb_u32 sj1 = (pk >> 20U) & 0x3FFU;
            SjdbEntry sje = sj_table[isj];
            if (sje.motif == 0U) return;
            gb_u32 len_D   = meta.sjdb_overhang - sj1;
            gb_u32 split_k = gb_u32(loc_r) + len_D;
            if (split_k < 3U || split_k + 3U > m_len) return;
            gb_u64 d_end = sje.d_start + gb_u64(meta.sjdb_overhang);
            gb_u64 g1    = sje.a_start;
            if (d_end >= g1 || (g1 - d_end) > 580000ULL || d_end < gb_u64(split_k)) return;
            gb_u64 g0 = d_end - gb_u64(split_k);
            if (sj_cnt[m] == 0U) {
                sj_cnt[m] = 1U; has_sj[m] = true; has_g0[m] = true;
                sj_id[m] = isj; sj_sp[m] = gb_u16(split_k); m_g0[m] = gb_u32(g0); m_g1[m] = gb_u32(g1);
                sh_l[m] = sje.shift_l; sh_r[m] = sje.shift_r; sj_mot[m] = sje.motif;
            } else if (sj_id[m] == isj && sj_sp[m] == split_k) {
            } else if (sj_cnt[m] == 1U) {
                if (split_k == sj_sp[m]) return;
                sj_cnt[m] = 2U;
                if (split_k > sj_sp[m]) {
                    sj2_id[m] = isj; sj2_sp[m] = gb_u16(split_k); m_g2[m] = gb_u32(g1);
                    sh2_l[m] = sje.shift_l; sh2_r[m] = sje.shift_r; sj2_mot[m] = sje.motif;
                } else {
                    sj2_id[m] = sj_id[m]; sj2_sp[m] = sj_sp[m]; m_g2[m] = m_g1[m];
                    sh2_l[m] = sh_l[m]; sh2_r[m] = sh_r[m]; sj2_mot[m] = sj_mot[m];
                    sj_id[m] = isj; sj_sp[m] = gb_u16(split_k); m_g0[m] = gb_u32(g0); m_g1[m] = gb_u32(g1);
                    sh_l[m] = sje.shift_l; sh_r[m] = sje.shift_r; sj_mot[m] = sje.motif;
                }
            } else if (!(sj2_id[m] == isj && sj2_sp[m] == split_k)) {
                return;
            }
            gb_u16 sr0 = gb_u16(loc_r), sr1 = gb_u16(loc_r + plen);
            if (sr0 < mate_rmin[m]) mate_rmin[m] = sr0;
            if (sr1 > mate_rmax[m]) mate_rmax[m] = sr1;
            any_sj = true;
        }
    }

    gb_u32 n_mc = is_se ? 1U : 2U;
    for (gb_u32 m = 0U; m < n_mc; ++m) {
        if (!has_sj[m]) {
            if (cand_ovf[m] || cand_cnt[m] == 0U) { summaries[r_idx].fast_pad |= ((cand_ovf[m] ? 2U : 10U) << 8U); return; }
            gb_u32 mbase = m << 4U;
            gb_u8 bk = 0U;
            gb_u32 bpk = cand_pk_tg[mbase];
            gb_u32 b_ml = (bpk >> 20U) & 0x3FFU;
            gb_u32 b_sp = ((bpk >> 10U) & 0x3FFU) - (bpk & 0x3FFU);
            for (gb_u8 k = 1U; k < cand_cnt[m]; ++k) {
                gb_u32 kpk = cand_pk_tg[mbase + k];
                gb_u32 k_ml = (kpk >> 20U) & 0x3FFU;
                gb_u32 k_sp = ((kpk >> 10U) & 0x3FFU) - (kpk & 0x3FFU);
                if (k_ml > b_ml || (k_ml == b_ml && k_sp > b_sp)) {
                    bk = k; bpk = kpk; b_ml = k_ml; b_sp = k_sp;
                }
            }
            has_g0[m] = true; m_g0[m] = cand_gl_tg[mbase + bk];
            mate_rmin[m] = gb_u16(bpk & 0x3FFU); mate_rmax[m] = gb_u16((bpk >> 10U) & 0x3FFU);
            if (cand_cnt[m] > 1U) has_spur[m] = true;
        } else {
            if (cand_ovf[m]) { summaries[r_idx].fast_pad |= (2U << 8U); return; }
            if (sj_cnt[m] == 2U) {
                gb_u64 mid_d_end = sj_table[sj2_id[m]].d_start + gb_u64(meta.sjdb_overhang);
                gb_u32 mid_len   = sj2_sp[m] - sj_sp[m];
                if (mid_len < 3U || mid_d_end <= m_g1[m] || (mid_d_end - m_g1[m]) != gb_u64(mid_len)) return;
            }
        }
    }

    if (any_sj) {
        for (gb_u32 i = 0U; i < n_in; ++i) {
            gb_u32 pk = st.in_pack[i];
            if (((pk >> 19U) & 1U) != 0U) continue;
            gb_u32 pfrag = (pk >> 18U) & 1U;
            gb_u32 m = (is_se || pfrag == left_frag) ? 0U : 1U;
            if (!has_sj[m]) continue;
            gb_u64 pr = gb_u64(pk & 0x1FFU), plen = gb_u64((pk >> 9U) & 0x1FFU);
            gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
            gb_u64 pg = st.in_g[i];
            gb_u64 spk = gb_u64(sj_sp[m]);
            bool ok_donor = (pg >= loc_r) && ((pg - loc_r) == m_g0[m]) && ((loc_r + plen) <= (spk + gb_u64(sh_r[m])));
            bool ok_in_sj = false;
            if (sj_cnt[m] == 1U) {
                bool ok_acc = ((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk);
                ok_in_sj = (ok_donor || ok_acc);
            } else {
                gb_u64 spk2 = gb_u64(sj2_sp[m]);
                bool ok_mid = ((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk) && ((loc_r + plen) <= (spk2 + gb_u64(sh2_r[m])));
                bool ok_ex2 = ((pg + spk2) == (m_g2[m] + loc_r)) && ((loc_r + gb_u64(sh2_l[m])) >= spk2);
                ok_in_sj = (ok_donor || ok_mid || ok_ex2);
            }
            if (ok_in_sj) {
                gb_u16 r0 = gb_u16(loc_r), r1 = gb_u16(loc_r + plen);
                if (r0 < mate_rmin[m]) mate_rmin[m] = r0;
                if (r1 > mate_rmax[m]) mate_rmax[m] = r1;
            } else {
                has_spur[m] = true;
            }
        }
    }

    auto verify_spurious_in_win = [&](gb_u32 m, gb_u32 m_len, gb_u32 r_base, gb_u8 mm_m, gb_u8 c_lm, gb_u8 c_rm) -> bool {
        if (!has_spur[m]) return true;
        device const gb_u8* read_seq = seq_flat + read_off;
        device const gb_u8* G_base   = g1_base + meta.g_pad_offset;
        gb_u32 base_pen = 2U * gb_u32(mm_m) + gb_u32(c_lm) + gb_u32(c_rm);
        gb_u32 pen_thr = base_pen + 12U;
        if (pen_thr < 22U) pen_thr = 22U;
        gb_u32 main_sj_pen = 0U;
        gb_u32 sj_mpen[2] = {0U, 0U};
        gb_u32 ex_g[3];
        gb_u32 n_ex = 1U;
        ex_g[0] = gb_u32(m_g0[m]);
        gb_u64 min_mg = m_g0[m], max_mg = m_g0[m];
        if (has_sj[m]) {
            gb_u8 m0 = sj_mot[m];
            sj_mpen[0] = (m0 == 1U || m0 == 2U) ? 0U : ((m0 == 3U || m0 == 4U) ? 4U : 8U);
            main_sj_pen += sj_mpen[0];
            if (m_g1[m] < gb_u64(sj_sp[m])) return false;
            gb_u64 d1 = m_g1[m] - gb_u64(sj_sp[m]);
            ex_g[n_ex++] = gb_u32(d1);
            if (d1 < min_mg) min_mg = d1;
            if (d1 > max_mg) max_mg = d1;
            if (sj_cnt[m] == 2U) {
                gb_u8 m1 = sj2_mot[m];
                sj_mpen[1] = (m1 == 1U || m1 == 2U) ? 0U : ((m1 == 3U || m1 == 4U) ? 4U : 8U);
                main_sj_pen += sj_mpen[1];
                if (m_g2[m] < gb_u64(sj2_sp[m])) return false;
                gb_u64 d2 = m_g2[m] - gb_u64(sj2_sp[m]);
                ex_g[n_ex++] = gb_u32(d2);
                if (d2 < min_mg) min_mg = d2;
                if (d2 > max_mg) max_mg = d2;
            }
        }
        auto main_g_at = [&](gb_u32 pos) -> gb_u64 {
            if (!has_sj[m] || pos < gb_u32(sj_sp[m])) return gb_u64(ex_g[0]) + gb_u64(pos);
            if (sj_cnt[m] == 1U || pos < gb_u32(sj2_sp[m])) return gb_u64(ex_g[1]) + gb_u64(pos);
            return gb_u64(ex_g[2]) + gb_u64(pos);
        };
        gb_u64 beg0 = m_g0[0];
        gb_u64 len0_u = is_se ? gb_u64(l_read) : gb_u64(len_L);
        gb_u64 end0 = (!has_sj[0]) ? (m_g0[0] + len0_u) : ((sj_cnt[0] == 1U) ? (m_g1[0] + (len0_u - gb_u64(sj_sp[0]))) : (m_g2[0] + (len0_u - gb_u64(sj2_sp[0]))));
        gb_u64 pair_beg = beg0, pair_end = end0;
        if (!is_se) {
            gb_u64 beg1 = m_g0[1];
            gb_u64 end1 = (!has_sj[1]) ? (m_g0[1] + gb_u64(len_R)) : ((sj_cnt[1] == 1U) ? (m_g1[1] + gb_u64(len_R - sj_sp[1])) : (m_g2[1] + gb_u64(len_R - sj2_sp[1])));
            if (beg1 < pair_beg) pair_beg = beg1;
            if (end1 > pair_end) pair_end = end1;
        }
        gb_u64 orig_span = (pair_end > pair_beg) ? (pair_end - pair_beg) : 1ULL;
        gb_u32 orig_gpen = g_pen_u64(orig_span);
        gb_u32 hyb_margin  = has_sj[m] ? 6U : 4U;
        gb_u32 hyb_thr = base_pen + main_sj_pen + hyb_margin;
        threadgroup gb_u32* spur_cov = &tg_spur_cov[0];
        for (gb_u32 w = 0U; w < 10U; ++w) spur_cov[w] = 0U;
        for (gb_u32 i = 0U; i < n_in; ++i) {
            gb_u32 pk = st.in_pack[i];
            if (((pk >> 19U) & 1U) != 0U) continue;
            gb_u32 pfrag = (pk >> 18U) & 1U;
            gb_u32 mi = (is_se || pfrag == left_frag) ? 0U : 1U;
            if (mi != m) continue;
            gb_u64 pr = gb_u64(pk & 0x1FFU), plen = gb_u64((pk >> 9U) & 0x1FFU);
            gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
            gb_u64 pg = st.in_g[i];
            if (!has_sj[m]) {
                if (pg >= loc_r && (pg - loc_r) == m_g0[m]) continue;
            } else {
                gb_u64 spk = gb_u64(sj_sp[m]);
                bool ok_d = (pg >= loc_r) && ((pg - loc_r) == m_g0[m]) && ((loc_r + plen) <= (spk + gb_u64(sh_r[m])));
                if (sj_cnt[m] == 1U) {
                    bool ok_a = ((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk);
                    if (ok_d || ok_a) continue;
                } else {
                    gb_u64 spk2 = gb_u64(sj2_sp[m]);
                    bool ok_mid = ((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk) && ((loc_r + plen) <= (spk2 + gb_u64(sh2_r[m])));
                    bool ok_e2 = ((pg + spk2) == (m_g2[m] + loc_r)) && ((loc_r + gb_u64(sh2_l[m])) >= spk2);
                    if (ok_d || ok_mid || ok_e2) continue;
                }
            }
            if (pg < loc_r) return false;
            gb_u64 gl_sp = pg - loc_r;
            if (gl_sp + gb_u64(m_len) > sj_lim) return false;
            const bool need_left  = (gl_sp <= max_mg + gb_u64(m_len));
            const bool need_right = (gl_sp + gb_u64(m_len) >= min_mg);
            if (need_left) {
                gb_u32 left_pen = gb_u32(loc_r);
                gb_u32 cur_pen = 0U;
                for (int pos = int(loc_r) - 1; pos >= 0; --pos) {
                    gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + gb_u32(pos)] : complement_base(read_seq[l_read - 1U - (r_base + gb_u32(pos))]);
                    gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                    if (gv >= 5U) break;
                    if ((rv | gv) >= 4U) cur_pen += 1U;
                    else if (rv != gv) cur_pen += 2U;
                    gb_u32 cand = gb_u32(pos) + cur_pen;
                    if (cand < left_pen) left_pen = cand;
                    if (cur_pen > left_pen) break;
                }
                if (left_pen <= pen_thr) {
                    for (gb_u32 e = 0U; e < n_ex; ++e) {
                        if (gl_sp == ex_g[e]) return false;
                        if (gl_sp > ex_g[e]) {
                            gb_u64 ins = gl_sp - ex_g[e];
                            if (ins <= gb_u64(hyb_thr) && (left_pen + 2U + 2U * gb_u32(ins)) <= hyb_thr) return false;
                        } else {
                            gb_u64 gap = ex_g[e] - gl_sp;
                            if (gap < 21ULL) {
                                if ((left_pen + 2U + 2U * gb_u32(gap)) <= hyb_thr) return false;
                            } else if (left_pen <= hyb_thr && m_len >= 6U) {
                                gb_u64 acc_g0 = gb_u64(ex_g[e]);
                                gb_u32 sp_start = (loc_r > 3ULL) ? gb_u32(loc_r) : 3U;
                                gb_u32 sp_end = m_len - 3U;
                                gb_u32 seed_end = gb_u32(loc_r + plen);
                                gb_u32 cur_r_pen = 0U;
                                gb_u32 cur_r_mm  = 0U;
                                gb_u32 extra_log2 = 0U;
                                {
                                    gb_u64 pair_end_lb = pair_end;
                                    gb_u64 sp_hi_beg = (gl_sp + gb_u64(sp_end) > 3ULL) ? (gl_sp + gb_u64(sp_end) - 3ULL) : 0ULL;
                                    gb_u64 min_span_lb = (pair_end_lb > sp_hi_beg) ? (pair_end_lb - sp_hi_beg) : 1ULL;
                                    if (min_span_lb > orig_span) extra_log2 = g_pen_u64(min_span_lb) - orig_gpen;
                                }
                                gb_u32 main_l_pen = 0U;
                                for (gb_u32 pos = 0U; pos < sp_start; ++pos) {
                                    if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) main_l_pen += 1U;
                                    else {
                                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                        gb_u8 gv = G_base[main_g_at(pos)];
                                        if ((rv | gv) >= 4U) main_l_pen += 1U;
                                        else if (rv != gv) main_l_pen += 2U;
                                    }
                                }
                                gb_u32 thr_no_r = 2U * gb_u32(mm_m) + gb_u32(c_lm) + main_sj_pen + 6U;
                                gb_u32 thr_max  = base_pen + main_sj_pen + (has_sj[m] ? 6U : 4U);
                                for (gb_u32 sp = sp_start; sp <= sp_end; ++sp) {
                                    if (sp > sp_start) {
                                        gb_u32 pos = sp - 1U;
                                        if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) main_l_pen += 1U;
                                        else {
                                            gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                            gb_u8 gv = G_base[main_g_at(pos)];
                                            if ((rv | gv) >= 4U) main_l_pen += 1U;
                                            else if (rv != gv) main_l_pen += 2U;
                                        }
                                    }
                                    if (sp > seed_end) {
                                        gb_u32 pos = sp - 1U;
                                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                        gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                                        if (gv >= 5U) break;
                                        if ((rv | gv) >= 4U) cur_r_pen += 1U;
                                        else if (rv != gv) { cur_r_pen += 2U; cur_r_mm += 1U; }
                                        if (left_pen + cur_r_pen + extra_log2 > thr_max) break;
                                    }
                                    bool exact_ok = !has_sj[m];
                                    gb_u32 repl_sj_pen = 0U;
                                    gb_u32 n_repl_sjdb = 0U;
                                    if (has_sj[m]) {
                                        if (e == 0U) {
                                            if (sp <= gb_u32(sj_sp[m])) exact_ok = true;
                                        } else if (e == 1U) {
                                            if (sp >= gb_u32(sj_sp[m]) && (sj_cnt[m] == 1U || sp <= gb_u32(sj2_sp[m]))) {
                                                exact_ok = true; repl_sj_pen = sj_mpen[0]; n_repl_sjdb = 1U;
                                            }
                                        } else {
                                            if (sp >= gb_u32(sj2_sp[m])) {
                                                exact_ok = true; repl_sj_pen = main_sj_pen; n_repl_sjdb = 2U;
                                            }
                                        }
                                    }
                                    gb_u32 thr_sp = exact_ok
                                        ? (main_l_pen + ((sp < gb_u32(c_lm)) ? (gb_u32(c_lm) - sp) : 0U) + repl_sj_pen + 4U)
                                        : ((sp <= (m_len - gb_u32(c_rm))) ? thr_no_r : (thr_no_r + (sp - (m_len - gb_u32(c_rm)))));
                                    if (left_pen + cur_r_pen + extra_log2 > thr_sp) continue;
                                    if (gl_sp + gb_u64(sp) + 2ULL > sj_lim || acc_g0 + gb_u64(sp) < 2ULL) return false;
                                    gb_u8 d0 = G_base[gl_sp + gb_u64(sp)];
                                    gb_u8 d1 = G_base[gl_sp + gb_u64(sp) + 1ULL];
                                    gb_u8 a0 = G_base[acc_g0 + gb_u64(sp) - 2ULL];
                                    gb_u8 a1 = G_base[acc_g0 + gb_u64(sp) - 1ULL];
                                    gb_u32 mp = 8U;
                                    if (((d0 | d1 | a0 | a1) & ~3U) == 0U) {
                                        gb_u32 m4 = (gb_u32(d0) << 6U) | (gb_u32(d1) << 4U) | (gb_u32(a0) << 2U) | gb_u32(a1);
                                        if (m4 == ((2U<<6U)|(3U<<4U)|(0U<<2U)|2U) || m4 == ((1U<<6U)|(3U<<4U)|(0U<<2U)|1U)) mp = 0U;
                                        else if (m4 == ((2U<<6U)|(1U<<4U)|(0U<<2U)|2U) || m4 == ((1U<<6U)|(3U<<4U)|(2U<<2U)|1U)) mp = 4U;
                                    }
                                    gb_u32 tot_sp_pen = left_pen + cur_r_pen + mp + extra_log2;
                                    if (tot_sp_pen <= thr_sp) {
                                        bool ovh5 = (sp >= 5U && sp + 5U <= m_len);
                                        gb_u32 req_m = (!exact_ok) ? 2U : ((extra_log2 == 0U && mp != 8U) ? 4U : 3U);
                                        gb_u32 nov_pen = tot_sp_pen + (exact_ok ? (2U * n_repl_sjdb) : 0U);
                                        if ((ovh5 && (mp == 0U || cur_r_mm == 0U) && ((mp == 8U && nov_pen <= thr_sp) || (mp != 8U && nov_pen + req_m <= thr_sp))) ||
                                            is_sjdb_annotated(sj_table, meta.sjdb_n, meta.sjdb_overhang, gl_sp + gb_u64(sp), acc_g0 + gb_u64(sp)))
                                            return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (need_right) {
                gb_u32 r_end = gb_u32(loc_r + plen);
                gb_u32 right_pen = (m_len > r_end) ? (m_len - r_end) : 0U;
                gb_u32 cur_pen = 0U;
                for (gb_u32 pos = r_end; pos < m_len; ++pos) {
                    gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                    gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                    if (gv >= 5U) break;
                    if ((rv | gv) >= 4U) cur_pen += 1U;
                    else if (rv != gv) cur_pen += 2U;
                    gb_u32 cand = (m_len - 1U - pos) + cur_pen;
                    if (cand < right_pen) right_pen = cand;
                    if (cur_pen > right_pen) break;
                }
                if (right_pen <= pen_thr) {
                    for (gb_u32 e = 0U; e < n_ex; ++e) {
                        if (gl_sp == ex_g[e]) return false;
                        if (gl_sp < ex_g[e]) {
                            gb_u64 ins = ex_g[e] - gl_sp;
                            if (ins <= gb_u64(hyb_thr) && (right_pen + 2U + 2U * gb_u32(ins)) <= hyb_thr) return false;
                        } else {
                            gb_u64 gap = gl_sp - ex_g[e];
                            if (gap < 21ULL) {
                                if ((right_pen + 2U + 2U * gb_u32(gap)) <= hyb_thr) return false;
                            } else if (right_pen <= hyb_thr && m_len >= 6U) {
                                gb_u64 don_g0 = gb_u64(ex_g[e]);
                                gb_u32 sp_hi = (gb_u32(loc_r + plen) <= (m_len - 3U)) ? gb_u32(loc_r + plen) : (m_len - 3U);
                                gb_u32 seed_beg = gb_u32(loc_r);
                                gb_u32 cur_l_pen = 0U;
                                gb_u32 cur_l_mm  = 0U;
                                gb_u32 extra_log2 = 0U;
                                {
                                    gb_u64 pair_beg_ub = pair_beg;
                                    gb_u64 sp_lo_end = gl_sp + 6ULL;
                                    gb_u64 min_span_lb = (sp_lo_end > pair_beg_ub) ? (sp_lo_end - pair_beg_ub) : 1ULL;
                                    if (min_span_lb > orig_span) extra_log2 = g_pen_u64(min_span_lb) - orig_gpen;
                                }
                                gb_u32 main_r_pen = 0U;
                                for (gb_u32 pos = sp_hi; pos < m_len; ++pos) {
                                    if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) main_r_pen += 1U;
                                    else {
                                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                        gb_u8 gv = G_base[main_g_at(pos)];
                                        if ((rv | gv) >= 4U) main_r_pen += 1U;
                                        else if (rv != gv) main_r_pen += 2U;
                                    }
                                }
                                gb_u32 thr_no_l = 2U * gb_u32(mm_m) + gb_u32(c_rm) + main_sj_pen + 6U;
                                gb_u32 thr_max  = base_pen + main_sj_pen + (has_sj[m] ? 6U : 4U);
                                for (gb_u32 sp = sp_hi; sp >= 3U; --sp) {
                                    if (sp < sp_hi) {
                                        gb_u32 pos = sp;
                                        if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) main_r_pen += 1U;
                                        else {
                                            gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                            gb_u8 gv = G_base[main_g_at(pos)];
                                            if ((rv | gv) >= 4U) main_r_pen += 1U;
                                            else if (rv != gv) main_r_pen += 2U;
                                        }
                                    }
                                    if (sp < seed_beg) {
                                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + sp] : complement_base(read_seq[l_read - 1U - (r_base + sp)]);
                                        gb_u8 gv = G_base[gl_sp + gb_u64(sp)];
                                        if (gv >= 5U) break;
                                        if ((rv | gv) >= 4U) cur_l_pen += 1U;
                                        else if (rv != gv) { cur_l_pen += 2U; cur_l_mm += 1U; }
                                        if (right_pen + cur_l_pen + extra_log2 > thr_max) break;
                                    }
                                    bool exact_ok = !has_sj[m];
                                    gb_u32 repl_sj_pen = 0U;
                                    gb_u32 n_repl_sjdb = 0U;
                                    if (has_sj[m]) {
                                        if (e == n_ex - 1U) {
                                            gb_u32 last_sp = (sj_cnt[m] == 1U) ? gb_u32(sj_sp[m]) : gb_u32(sj2_sp[m]);
                                            if (sp >= last_sp) exact_ok = true;
                                        } else if (e == 0U) {
                                            if (sp <= gb_u32(sj_sp[m])) {
                                                exact_ok = true; repl_sj_pen = main_sj_pen; n_repl_sjdb = gb_u32(sj_cnt[m]);
                                            }
                                        } else {
                                            if (sp >= gb_u32(sj_sp[m]) && sp <= gb_u32(sj2_sp[m])) {
                                                exact_ok = true; repl_sj_pen = sj_mpen[1]; n_repl_sjdb = 1U;
                                            }
                                        }
                                    }
                                    gb_u32 thr_sp = exact_ok
                                        ? (main_r_pen + ((sp > (m_len - gb_u32(c_rm))) ? (sp - (m_len - gb_u32(c_rm))) : 0U) + repl_sj_pen + 4U)
                                        : ((sp >= gb_u32(c_lm)) ? thr_no_l : (thr_no_l + (gb_u32(c_lm) - sp)));
                                    if (right_pen + cur_l_pen + extra_log2 > thr_sp) continue;
                                    if (don_g0 + gb_u64(sp) + 2ULL > sj_lim || gl_sp + gb_u64(sp) < 2ULL) return false;
                                    gb_u8 d0 = G_base[don_g0 + gb_u64(sp)];
                                    gb_u8 d1 = G_base[don_g0 + gb_u64(sp) + 1ULL];
                                    gb_u8 a0 = G_base[gl_sp + gb_u64(sp) - 2ULL];
                                    gb_u8 a1 = G_base[gl_sp + gb_u64(sp) - 1ULL];
                                    gb_u32 mp = 8U;
                                    if (((d0 | d1 | a0 | a1) & ~3U) == 0U) {
                                        gb_u32 m4 = (gb_u32(d0) << 6U) | (gb_u32(d1) << 4U) | (gb_u32(a0) << 2U) | gb_u32(a1);
                                        if (m4 == ((2U<<6U)|(3U<<4U)|(0U<<2U)|2U) || m4 == ((1U<<6U)|(3U<<4U)|(0U<<2U)|1U)) mp = 0U;
                                        else if (m4 == ((2U<<6U)|(1U<<4U)|(0U<<2U)|2U) || m4 == ((1U<<6U)|(3U<<4U)|(2U<<2U)|1U)) mp = 4U;
                                    }
                                    gb_u32 tot_sp_pen = right_pen + cur_l_pen + mp + extra_log2;
                                    if (tot_sp_pen <= thr_sp) {
                                        bool ovh5 = (sp >= 5U && sp + 5U <= m_len);
                                        gb_u32 req_m = (!exact_ok) ? 2U : ((extra_log2 == 0U && mp != 8U) ? 4U : 3U);
                                        gb_u32 nov_pen = tot_sp_pen + (exact_ok ? (2U * n_repl_sjdb) : 0U);
                                        if ((ovh5 && (mp == 0U || cur_l_mm == 0U) && ((mp == 8U && nov_pen <= thr_sp) || (mp != 8U && nov_pen + req_m <= thr_sp))) ||
                                            is_sjdb_annotated(sj_table, meta.sjdb_n, meta.sjdb_overhang, don_g0 + gb_u64(sp), gl_sp + gb_u64(sp)))
                                            return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            gb_u32 ext_l = gb_u32(loc_r);
            {
                int cur_sc = 0, best_sc = 0;
                for (int pos = int(loc_r) - 1; pos >= 0; --pos) {
                    gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + gb_u32(pos)] : complement_base(read_seq[l_read - 1U - (r_base + gb_u32(pos))]);
                    gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                    if (gv >= 5U) break;
                    cur_sc += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                    if (cur_sc > best_sc) { best_sc = cur_sc; ext_l = gb_u32(pos); }
                    if (cur_sc + pos <= best_sc) break;
                }
            }
            gb_u32 ext_r = gb_u32(loc_r + plen);
            {
                int cur_sc = 0, best_sc = 0;
                for (gb_u32 pos = ext_r; pos < m_len; ++pos) {
                    gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                    gb_u8 gv = G_base[gl_sp + gb_u64(pos)];
                    if (gv >= 5U) break;
                    cur_sc += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                    if (cur_sc > best_sc) { best_sc = cur_sc; ext_r = pos + 1U; }
                    if (cur_sc + int(m_len - 1U - pos) <= best_sc) break;
                }
            }
            if (base_pen + main_sj_pen >= 4U) {
                for (gb_u32 e = 0U; e < n_ex; ++e) {
                    if (gl_sp == ex_g[e]) continue;
                    gb_u64 diff = (gl_sp > ex_g[e]) ? (gl_sp - ex_g[e]) : (ex_g[e] - gl_sp);
                    if (diff <= 20ULL && (base_pen + main_sj_pen) >= 4U * gb_u32(diff)) {
                        gb_u32 mid_main_pen = 0U;
                        for (gb_u32 pos = ext_l; pos < ext_r; ++pos) {
                            if (pos < gb_u32(c_lm) || pos >= (m_len - gb_u32(c_rm))) mid_main_pen += 1U;
                            else {
                                gb_u8 rv = (s0_str == 0U) ? read_seq[r_base + pos] : complement_base(read_seq[l_read - 1U - (r_base + pos)]);
                                gb_u8 gv = G_base[main_g_at(pos)];
                                if ((rv | gv) >= 4U) mid_main_pen += 1U;
                                else if (rv != gv) mid_main_pen += 2U;
                            }
                        }
                        if (mid_main_pen >= 4U * gb_u32(diff)) return false;
                    }
                }
            }
            gb_u32 hi_c = (ext_r < 320U) ? ext_r : 320U;
            for (gb_u32 p = ext_l; p < hi_c; ++p) spur_cov[p >> 5U] |= (1U << (p & 31U));
        }
        gb_u32 union_kd = 0U;
        for (gb_u32 w = 0U; w < 10U; ++w) union_kd += popcount(spur_cov[w]);
        if (union_kd + 22U + base_pen >= m_len) return false;
        return true;
    };

    auto has_ow_in_range = [&](gb_u32 r0, gb_u32 r1) -> bool {
        if (r0 >= 320U || r1 <= r0) return false;
        if (r1 > 320U) r1 = 320U;
        gb_u32 w0 = r0 >> 5U, w1 = (r1 - 1U) >> 5U;
        for (gb_u32 w = w0; w <= w1; ++w) {
            gb_u32 lo = (w == w0) ? (r0 & 31U) : 0U;
            gb_u32 hi = (w == w1) ? (((r1 - 1U) & 31U) + 1U) : 32U;
            gb_u32 len = hi - lo;
            gb_u32 m = (len >= 32U) ? 0xFFFFFFFFU : (((1U << len) - 1U) << lo);
            if ((st.out_cov[w] & m) != 0U) return true;
        }
        return false;
    };
    if (!any_sj) {
        if (is_se) {
            if (!has_g0[0] || (m_g0[0] + gb_u64(l_read)) > sj_lim) return;
            gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
            if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                         0U, m_g0[0], l_read, mate_rmin[0], mate_rmax[0],
                                         vec64_en, mm_l, c_l0, c_r0)) return;
            if (!verify_spurious_in_win(0U, l_read, 0U, mm_l, c_l0, c_r0)) return;
            gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0);
            gb_u32 kept_tot = (l_read > tot_clip) ? (l_read - tot_clip) : 0U;
            gb_u32 gpen_main = g_pen_u64(gb_u64(kept_tot > 0U ? kept_tot : 1U));
            gb_u32 ow_cap = (kept_tot > 2U * gb_u32(mm_l) + gpen_main + 1U) ? (kept_tot - 2U * gb_u32(mm_l) - gpen_main - 1U) : 0U;
            if (n_ow > 0U && (ow_cap == 0U || sm_ow_ub >= ow_cap)) return;
            gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
            gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
            bool lo_bad = (tail_lo > 0U) && has_ow_in_range(0U, tail_lo);
            bool hi_bad = (tail_hi > 0U) && has_ow_in_range(l_read - tail_hi, l_read);
            bool tails_clean = (!lo_bad && !hi_bad);
            sum.fast_str = gb_u8(s0_str);
            sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[0];
            sum.fast_len_left = gb_u16(l_read); sum.fast_len_right = 0U;
            sum.fast_mm_left = mm_l; sum.fast_mm_right = 0U;
            sum.fast_novel_flags = 0U; sum.fast_sj_id0 = kNoSjId; sum.fast_sj_id1 = kNoSjId;
            sum.fast_sj_split0 = 0U; sum.fast_sj_split1 = 0U; sum.fast_t_span = l_read;
            sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = 0U; sum.fast_clip_r1 = 0U;
            sum.fast_sj2_id0 = kNoSjId; sum.fast_sj2_id1 = kNoSjId;
            sum.fast_sj2_split0 = 0U; sum.fast_sj2_split1 = 0U;
            tg_se_out[0] = 0U; tg_se_out[1] = 0U; tg_se_out[2] = (kept_tot > 0U ? kept_tot : 1U);
            tg_se_out[3] = gb_u32(m_g0[0]); tg_se_out[4] = 0U; tg_se_out[5] = 0U;
            tg_se_out[6] = gb_u32(cand_cnt[0]) | (cand_ovf[0] ? 0x100U : 0U);
            tg_ow_req[1] = 1U;
            tg_ow_req[2] = (tails_clean ? 1U : 0U) | 4U | (gb_u32(mm_l) << 16U);
            tg_ow_req[3] = gb_u32(c_l0) | (gb_u32(c_r0) << 16U);
            tg_ow_req[0] = (n_ow > 0U) ? ow_cap : 0xFFFFFFFFU;
        } else {
            if (!has_g0[0] || !has_g0[1]) { summaries[r_idx].fast_pad |= (3U << 8U); return; }
            gb_u64 g_left = m_g0[0], g_right = m_g0[1];
            if ((g_left + gb_u64(len_L)) > sj_lim || (g_right + gb_u64(len_R)) > sj_lim) return;
            gb_u64 raw_diff = (g_right >= g_left) ? (g_right - g_left) : (g_left - g_right);
            if (raw_diff > 580000ULL) return;
            gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
            if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                         0U, g_left, len_L, mate_rmin[0], mate_rmax[0],
                                         vec64_en, mm_l, c_l0, c_r0)) { summaries[r_idx].fast_pad = 24U; return; }
            if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                         r_off_R, g_right, len_R, mate_rmin[1], mate_rmax[1],
                                         vec64_en, mm_r, c_l1, c_r1)) { summaries[r_idx].fast_pad = 24U; return; }
            if (!verify_spurious_in_win(0U, len_L, 0U, mm_l, c_l0, c_r0) ||
                !verify_spurious_in_win(1U, len_R, r_off_R, mm_r, c_l1, c_r1)) { summaries[r_idx].fast_pad |= (4U << 8U); return; }
            gb_u32 tot_mm = gb_u32(mm_l) + gb_u32(mm_r);
            if (tot_mm > 10U) { summaries[r_idx].fast_pad = 26U; return; }
            gb_u64 gL_c = g_left + gb_u64(c_l0), gR_c = g_right + gb_u64(c_l1);
            gb_u64 eL_c = g_left + gb_u64(len_L - c_r0), eR_c = g_right + gb_u64(len_R - c_r1);
            gb_u32 inv_flag = 0U;
            if (gL_c > gR_c || eL_c > eR_c) {
                if (gR_c + 120ULL < gL_c || eR_c + 120ULL < eL_c) return;
                inv_flag = 2U;
            }
            gb_u64 min_g = (gL_c < gR_c) ? gL_c : gR_c;
            gb_u64 max_e = (eL_c > eR_c) ? eL_c : eR_c;
            gb_u64 span  = (inv_flag == 0U && (g_right + gb_u64(len_R)) >= g_left && g_left <= g_right)
                         ? ((g_right + gb_u64(len_R)) - g_left) : (max_e - min_g);
            if (span > 580000ULL) return;
            gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1);
            gb_u32 kept_tot = (len_L + len_R > tot_clip) ? (len_L + len_R - tot_clip) : 0U;
            gb_u32 gpen_main = g_pen_u64(span);
            gb_u32 ow_cap = (kept_tot > 2U * tot_mm + gpen_main + 1U) ? (kept_tot - 2U * tot_mm - gpen_main - 1U) : 0U;
            if (has_ow_eff && (ow_cap == 0U || sm_ow_ub >= ow_cap)) { summaries[r_idx].fast_pad = 25U; return; }
            gb_u32 tail_no_chim = 0U;
            if (tot_mm <= 6U) {
                auto range_bad = [&](gb_u32 aln_lo, gb_u32 aln_hi) -> bool {
                    gb_u32 p0 = (s0_str == 0U) ? aln_lo : (l_read - aln_hi);
                    gb_u32 p1 = (s0_str == 0U) ? aln_hi : (l_read - aln_lo);
                    return has_ow_in_range(p0, p1);
                };
                bool b0 = (c_l0 > 0U) && range_bad(0U, gb_u32(c_l0));
                bool b1 = (c_r0 > 0U) && range_bad(len_L - gb_u32(c_r0), len_L);
                bool b2 = (c_l1 > 0U) && range_bad(r_off_R, r_off_R + gb_u32(c_l1));
                bool b3 = (c_r1 > 0U) && range_bad(l_read - gb_u32(c_r1), l_read);
                if (!b0 && !b1 && !b2 && !b3) tail_no_chim = 4U;
            }
            sum.fast_str = gb_u8(s0_str);
            sum.fast_g_left = g_left; sum.fast_g_right = g_right;
            sum.fast_len_left = gb_u16(len_L); sum.fast_len_right = gb_u16(len_R);
            sum.fast_mm_left = mm_l; sum.fast_mm_right = mm_r;
            sum.fast_novel_flags = 0U; sum.fast_sj_id0 = kNoSjId; sum.fast_sj_id1 = kNoSjId;
            sum.fast_sj_split0 = 0U; sum.fast_sj_split1 = 0U; sum.fast_t_span = gb_u32(span);
            sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = c_l1; sum.fast_clip_r1 = c_r1;
            sum.fast_sj2_id0 = kNoSjId; sum.fast_sj2_id1 = kNoSjId;
            sum.fast_sj2_split0 = 0U; sum.fast_sj2_split1 = 0U;
            if (n_ow == 0U) {
                gb_u32 no_chim_flag = (!has_ow_eff || sm_ow_ub < 12U) ? 1U : 0U;
                sum.fast_ok = 1U;
                sum.fast_pad = 0x80000000U | ((sm_ow_ub & 0x3FFFU) << 16U) | (sm_ow_ub & 0xFFFFU);
                sum.fast_pad2 = no_chim_flag | inv_flag | tail_no_chim;
            } else {
                tg_ow_req[1] = 1U;
                tg_ow_req[2] = inv_flag | tail_no_chim;
                tg_ow_req[0] = ow_cap;
            }
        }
    } else {
        if (is_se) {
            if (!has_sj[0]) return;
            gb_u64 g_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(l_read - sj2_sp[0])) : (m_g1[0] + gb_u64(l_read - sj_sp[0]));
            if (g_end > sj_lim) return;
            gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
            if (sj_cnt[0] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                            0U, l_read, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                            sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                            vec64_en, mm_l, c_l0, c_r0)) return;
            } else {
                if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                           0U, l_read, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], false,
                                           mate_rmin[0], mate_rmax[0], vec64_en, mm_l, c_l0, c_r0)) return;
            }
            if (!verify_spurious_in_win(0U, l_read, 0U, mm_l, c_l0, c_r0)) return;
            gb_u64 sg_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(l_read - sj2_sp[0]) - gb_u64(c_r0)) : (m_g1[0] + gb_u64(l_read - sj_sp[0]) - gb_u64(c_r0));
            gb_u64 sg_beg = m_g0[0] + gb_u64(c_l0);
            gb_u32 sg_len = (sg_end > sg_beg) ? gb_u32(sg_end - sg_beg) : 1U;
            gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0);
            gb_u32 kept_tot = (l_read > tot_clip) ? (l_read - tot_clip) : 0U;
            gb_u32 gpen_main = g_pen_u64(gb_u64(sg_len));
            gb_u32 ow_cap = (kept_tot > 2U * gb_u32(mm_l) + gpen_main + 1U) ? (kept_tot - 2U * gb_u32(mm_l) - gpen_main - 1U) : 0U;
            if (n_ow > 0U && (ow_cap == 0U || sm_ow_ub >= ow_cap)) return;
            gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
            gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
            bool lo_bad = (tail_lo > 0U) && has_ow_in_range(0U, tail_lo);
            bool hi_bad = (tail_hi > 0U) && has_ow_in_range(l_read - tail_hi, l_read);
            bool tails_clean = (!lo_bad && !hi_bad);
            gb_u32 max_sub = 0U;
            if (sj_cnt[0] == 1U) {
                gb_u32 e0 = (sj_sp[0] > gb_u32(c_l0)) ? (sj_sp[0] - gb_u32(c_l0)) : 0U;
                gb_u32 e1 = (l_read > sj_sp[0] + gb_u32(c_r0)) ? (l_read - sj_sp[0] - gb_u32(c_r0)) : 0U;
                max_sub = (e0 > e1) ? e0 : e1;
            } else {
                gb_u32 e0 = (sj2_sp[0] > gb_u32(c_l0)) ? (sj2_sp[0] - gb_u32(c_l0)) : 0U;
                gb_u32 e1 = (l_read > sj_sp[0] + gb_u32(c_r0)) ? (l_read - sj_sp[0] - gb_u32(c_r0)) : 0U;
                max_sub = ((e0 > e1) ? e0 : e1) + 2U;
            }
            sum.fast_str = gb_u8(s0_str);
            sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[0];
            sum.fast_len_left = gb_u16(l_read); sum.fast_len_right = 0U;
            sum.fast_mm_left = mm_l; sum.fast_mm_right = 0U;
            sum.fast_novel_flags = 0U; sum.fast_sj_id0 = sj_id[0]; sum.fast_sj_id1 = kNoSjId;
            sum.fast_sj_split0 = gb_u16(sj_sp[0]); sum.fast_sj_split1 = 0U; sum.fast_t_span = l_read;
            sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = 0U; sum.fast_clip_r1 = 0U;
            sum.fast_sj2_id0 = sj2_id[0]; sum.fast_sj2_id1 = kNoSjId;
            sum.fast_sj2_split0 = gb_u16(sj2_sp[0]); sum.fast_sj2_split1 = 0U;
            tg_se_out[0] = (sj_sp[0] & 0xFFFFU) | ((sj2_sp[0] & 0xFFFFU) << 16U); tg_se_out[1] = max_sub; tg_se_out[2] = sg_len;
            tg_se_out[3] = gb_u32(m_g0[0]); tg_se_out[4] = gb_u32(m_g1[0]); tg_se_out[5] = gb_u32(m_g2[0]);
            tg_se_out[6] = gb_u32(cand_cnt[0]) | (cand_ovf[0] ? 0x100U : 0U);
            tg_ow_req[1] = 2U;
            tg_ow_req[2] = (tails_clean ? 1U : 0U) | (gb_u32(sj_cnt[0]) << 8U) | (gb_u32(mm_l) << 16U);
            tg_ow_req[3] = gb_u32(c_l0) | (gb_u32(c_r0) << 16U);
            tg_ow_req[0] = (n_ow > 0U) ? ow_cap : 0xFFFFFFFFU;
        } else {
            if (!has_g0[0] || !has_g0[1]) return;
            gb_u64 L_beg = m_g0[0];
            gb_u64 L_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(len_L - sj2_sp[0]))
                         : has_sj[0]         ? (m_g1[0] + gb_u64(len_L - sj_sp[0])) : (m_g0[0] + gb_u64(len_L));
            gb_u64 R_beg = m_g0[1];
            gb_u64 R_end = (sj_cnt[1] == 2U) ? (m_g2[1] + gb_u64(len_R - sj2_sp[1]))
                         : has_sj[1]         ? (m_g1[1] + gb_u64(len_R - sj_sp[1])) : (m_g0[1] + gb_u64(len_R));
            if (L_end > sj_lim || R_end > sj_lim) return;
            bool same_intron_1 = (sj_cnt[0] == 1U && sj_cnt[1] == 1U &&
                                  ((m_g0[0] + gb_u64(sj_sp[0])) == (m_g0[1] + gb_u64(sj_sp[1]))) && (m_g1[0] == m_g1[1]));
            bool spl_rt_ok = (L_beg > R_beg || L_end > R_end) &&
                             (R_beg + 120ULL >= L_beg && R_end + 120ULL >= L_end);
            if ((L_beg > R_beg || L_end > R_end) && !same_intron_1 && !spl_rt_ok) return;
            gb_u64 t_span = 0ULL;
            if (spl_rt_ok && !same_intron_1) {
                t_span = 0ULL;
            } else if (sj_cnt[0] == 2U || sj_cnt[1] == 2U) {
                if (L_end <= R_beg) {
                    if ((R_beg - L_end) > 580000ULL) return;
                    t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R);
                } else if (sj_cnt[0] == 2U && sj_cnt[1] == 2U) {
                    if (sj_id[0] == sj_id[1] && sj2_id[0] == sj2_id[1]) {
                        if (sj_sp[0] < sj_sp[1] || (len_R - sj2_sp[1]) < (len_L - sj2_sp[0])) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj2_sp[1]);
                    } else if (sj2_id[0] == sj_id[1]) {
                        if (sj2_sp[0] < sj_sp[1]) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else return;
                } else if (sj_cnt[0] == 2U && sj_cnt[1] == 1U) {
                    if (sj2_id[0] == sj_id[1]) {
                        if (R_beg < m_g1[0] || (sj2_sp[0] - sj_sp[0]) < sj_sp[1] || (len_R - sj_sp[1]) < (len_L - sj2_sp[0])) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else if (R_beg >= m_g2[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                        t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                    } else return;
                } else if (sj_cnt[0] == 1U && sj_cnt[1] == 2U) {
                    if (sj_id[0] == sj_id[1]) {
                        if (sj_sp[0] < sj_sp[1] || (len_L - sj_sp[0]) > (sj2_sp[1] - sj_sp[1])) return;
                        t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else if (R_beg >= m_g1[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                        t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                    } else return;
                } else if (sj_cnt[0] == 2U && !has_sj[1]) {
                    if (R_beg < m_g2[0]) return;
                    t_span = gb_u64(len_L) + (R_end - L_end);
                } else if (!has_sj[0] && sj_cnt[1] == 2U) {
                    if (L_end > m_g0[1] + gb_u64(sj_sp[1])) return;
                    t_span = (R_beg - L_beg) + gb_u64(len_R);
                } else return;
            } else if (has_sj[0] && !has_sj[1]) {
                if (L_end > R_beg) { if (R_beg < m_g1[0]) return; t_span = gb_u64(len_L) + (R_end - L_end); }
                else { if ((R_beg - L_end) > 580000ULL) return; t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R); }
            } else if (!has_sj[0] && has_sj[1]) {
                gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                if (L_end > R_beg) { if (L_end > R_d_end) return; t_span = (R_beg - L_beg) + gb_u64(len_R); }
                else { if ((R_beg - L_end) > 580000ULL) return; t_span = (R_beg - L_beg) + gb_u64(len_R); }
            } else {
                if (same_intron_1) { t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]); }
                else {
                    gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                    if (R_beg < m_g1[0] || L_end > R_d_end) return;
                    if (L_end < R_beg && (R_beg - L_end) > 580000ULL) return;
                    t_span = gb_u64(sj_sp[0]) + (R_d_end - m_g1[0]) + gb_u64(len_R - sj_sp[1]);
                }
            }
            gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
            if (sj_cnt[0] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                            0U, len_L, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                            sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                            vec64_en, mm_l, c_l0, c_r0)) return;
            } else if (has_sj[0]) {
                if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                           0U, len_L, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], false,
                                           mate_rmin[0], mate_rmax[0], vec64_en, mm_l, c_l0, c_r0)) return;
            } else {
                if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                             0U, m_g0[0], len_L, mate_rmin[0], mate_rmax[0],
                                             vec64_en, mm_l, c_l0, c_r0)) return;
            }
            if (sj_cnt[1] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                            r_off_R, len_R, sj_sp[1], sj2_sp[1], m_g0[1], m_g1[1], m_g2[1],
                                            sj_mot[1], sj2_mot[1], mate_rmin[1], mate_rmax[1],
                                            vec64_en, mm_r, c_l1, c_r1)) return;
            } else if (has_sj[1]) {
                if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                           r_off_R, len_R, sj_sp[1], m_g0[1], m_g1[1], sj_mot[1], false,
                                           mate_rmin[1], mate_rmax[1], vec64_en, mm_r, c_l1, c_r1)) return;
            } else {
                if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                             r_off_R, m_g0[1], len_R, mate_rmin[1], mate_rmax[1],
                                             vec64_en, mm_r, c_l1, c_r1)) return;
            }
            if (!verify_spurious_in_win(0U, len_L, 0U, mm_l, c_l0, c_r0) ||
                !verify_spurious_in_win(1U, len_R, r_off_R, mm_r, c_l1, c_r1)) { summaries[r_idx].fast_pad |= (5U << 8U); return; }
            gb_u32 tot_mm = gb_u32(mm_l) + gb_u32(mm_r);
            if (tot_mm > 10U) { summaries[r_idx].fast_pad |= (6U << 8U); return; }
            gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1);
            gb_u32 kept_tot = (len_L + len_R > tot_clip) ? (len_L + len_R - tot_clip) : 0U;
            gb_u64 gpen_span = (spl_rt_ok && !same_intron_1)
                ? ((max(L_end, R_end) > min(L_beg, R_beg)) ? (max(L_end, R_end) - min(L_beg, R_beg)) : gb_u64(len_L + len_R))
                : t_span;
            gb_u32 gpen_main = g_pen_u64(gpen_span);
            gb_u32 ow_cap = (kept_tot > 2U * tot_mm + gpen_main + 1U) ? (kept_tot - 2U * tot_mm - gpen_main - 1U) : 0U;
            if (has_ow_eff && (ow_cap == 0U || sm_ow_ub >= ow_cap)) { summaries[r_idx].fast_pad |= (7U << 8U); return; }
            gb_u64 L_beg_c = m_g0[0] + gb_u64(c_l0), L_end_c = L_end - gb_u64(c_r0);
            gb_u64 R_beg_c = m_g0[1] + gb_u64(c_l1), R_end_c = R_end - gb_u64(c_r1);
            gb_u32 inv_flag = 0U;
            if (L_beg_c > R_beg_c || L_end_c > R_end_c || (spl_rt_ok && !same_intron_1)) {
                if ((!same_intron_1 && !spl_rt_ok) || R_beg_c + 120ULL < L_beg_c || R_end_c + 120ULL < L_end_c) return;
                inv_flag = 2U;
            }
            sum.fast_str = gb_u8(s0_str);
            sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[1];
            sum.fast_len_left = gb_u16(len_L); sum.fast_len_right = gb_u16(len_R);
            sum.fast_mm_left = mm_l; sum.fast_mm_right = mm_r;
            sum.fast_novel_flags = 0U; sum.fast_sj_id0 = sj_id[0]; sum.fast_sj_id1 = sj_id[1];
            sum.fast_sj_split0 = gb_u16(sj_sp[0]); sum.fast_sj_split1 = gb_u16(sj_sp[1]);
            sum.fast_t_span = gb_u32(t_span);
            sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = c_l1; sum.fast_clip_r1 = c_r1;
            sum.fast_sj2_id0 = sj2_id[0]; sum.fast_sj2_id1 = sj2_id[1];
            sum.fast_sj2_split0 = gb_u16(sj2_sp[0]); sum.fast_sj2_split1 = gb_u16(sj2_sp[1]);
            gb_u32 tail_no_chim = 0U;
            if (tot_mm <= 6U) {
                auto range_bad = [&](gb_u32 aln_lo, gb_u32 aln_hi) -> bool {
                    gb_u32 p0 = (s0_str == 0U) ? aln_lo : (l_read - aln_hi);
                    gb_u32 p1 = (s0_str == 0U) ? aln_hi : (l_read - aln_lo);
                    return has_ow_in_range(p0, p1);
                };
                bool b0 = (c_l0 > 0U) && range_bad(0U, gb_u32(c_l0));
                bool b1 = (c_r0 > 0U) && range_bad(len_L - gb_u32(c_r0), len_L);
                bool b2 = (c_l1 > 0U) && range_bad(r_off_R, r_off_R + gb_u32(c_l1));
                bool b3 = (c_r1 > 0U) && range_bad(l_read - gb_u32(c_r1), l_read);
                if (!b0 && !b1 && !b2 && !b3) tail_no_chim = 4U;
            }
            if (n_ow == 0U) {
                gb_u32 no_chim_flag = (!has_ow_eff || sm_ow_ub < 12U) ? 1U : 0U;
                sum.fast_ok = 2U;
                sum.fast_pad = 0x80000000U | ((sm_ow_ub & 0x3FFFU) << 16U) | (sm_ow_ub & 0xFFFFU);
                sum.fast_pad2 = no_chim_flag | inv_flag | tail_no_chim;
            } else {
                tg_ow_req[1] = 2U;
                tg_ow_req[2] = inv_flag | tail_no_chim;
                tg_ow_req[0] = ow_cap;
            }
        }
    }
    }();
    // Phase 2c (All 32 lanes, e37p48b): ONLY runs for valid main windows with n_ow > 0, early-exiting at ow_cap!
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const gb_u32 ow_cap_req = tg_ow_req[0];
    if (ow_cap_req == 0U) return;
    if (n_ow > 0U) {
        device const gb_u8* read_seq = seq_flat + read_off;
        device const gb_u8* G_base   = g1_base + meta.g_pad_offset;
        auto eval_diag_kadane_max = [&](gb_u32 ws, gb_u32 f_idx, gb_u64 diag_g, gb_u32 stop_at) -> gb_u32 {
            gb_u32 m_lo = 0U, m_hi = l_read;
            if (!is_se) {
                gb_u32 ws_lfrag = (ws == 0U) ? 0U : 1U;
                gb_u32 ws_len_L = (ws == 0U) ? l_m0 : l_m1;
                if (f_idx == ws_lfrag) { m_lo = 0U; m_hi = ws_len_L; }
                else                   { m_lo = ws_len_L + 1U; m_hi = l_read; }
            }
            gb_u32 m_len = m_hi - m_lo;
            if (diag_g + gb_u64(m_hi) > sj_lim) return m_len + 32U;
            int cur = 0, best = 0;
            const int stop_i = int(stop_at);
            gb_u32 rpos = m_lo;
            while (rpos + 4U <= m_hi) {
                if (cur + int(m_hi - rpos) <= best) return gb_u32(best);
                uchar4 gv4 = uchar4(*(device const packed_uchar4*)(G_base + diag_g + gb_u64(rpos)));
                uchar4 rv4 = (ws == 0U)
                    ? uchar4(*(device const packed_uchar4*)(read_seq + rpos))
                    : uchar4(*(device const packed_uchar4*)(read_seq + (l_read - 4U - rpos)));
                uchar4 r4 = (ws == 0U) ? rv4 : uchar4(complement_base(rv4[3]), complement_base(rv4[2]), complement_base(rv4[1]), complement_base(rv4[0]));
                gb_u32 rv_u = as_type<gb_u32>(r4);
                gb_u32 gv_u = as_type<gb_u32>(gv4);
                if (((rv_u | gv_u) & 0xFCFCFCFCU) == 0U && rv_u == gv_u) {
                    cur += 4;
                    if (cur > best) best = cur;
                } else {
                    for (int bi = 0; bi < 4; ++bi) {
                        gb_u8 rv = r4[bi];
                        gb_u8 gv = gv4[bi];
                        if (gv >= 5U) { cur = 0; }
                        else {
                            int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                            cur += sc;
                            if (cur < 0) cur = 0;
                            if (cur > best) best = cur;
                        }
                    }
                }
                if (best >= stop_i) return stop_at;
                rpos += 4U;
            }
            for (; rpos < m_hi; ++rpos) {
                if (cur + int(m_hi - rpos) <= best) break;
                gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                gb_u8 gv = G_base[diag_g + gb_u64(rpos)];
                if (gv >= 5U) { cur = 0; continue; }
                int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                cur += sc;
                if (cur < 0) cur = 0;
                if (cur > best) best = cur;
            }
            return gb_u32(best);
        };
        gb_u32 any_hit_cap = 0U;
        for (gb_u32 w_base = 0U; w_base < n_ow; w_base += 32U) {
            gb_u32 w = w_base + lane;
            gb_u32 hit = 0U;
            if (w < n_ow) {
                gb_u32 ws = (st.ow_meta[w] >> 4U) & 1U;
                gb_u32 c0 = st.ow_cnt[w][0];
                gb_u32 c1 = is_se ? 0U : st.ow_cnt[w][1];
                gb_u32 ub0 = 0U, ub1 = 0U;
                if (is_se) {
                    if (c0 == 0U) {
                        ub0 = 0U;
                    } else if (c0 <= 8U) {
                        gb_u32 cap_k = (ow_cap_req < l_read) ? ow_cap_req : l_read;
                        gb_u32 sum_k = 2U * (c0 - 1U);
                        if (sum_k >= cap_k) { sum_k = cap_k; }
                        else {
                            for (gb_u32 k = 0U; k < c0; ++k) {
                                gb_u64 dg = gb_u64(atomic_load_explicit(&st.ow_hitg[w][k], memory_order_relaxed));
                                sum_k += eval_diag_kadane_max(ws, 0U, dg, cap_k - sum_k);
                                if (sum_k >= cap_k) { sum_k = cap_k; break; }
                            }
                        }
                        ub0 = sum_k;
                    } else {
                        ub0 = l_read + 2U * ((c0 - 1U < 8U) ? (c0 - 1U) : 8U);
                    }
                    if (ub0 >= ow_cap_req) hit = 1U;
                } else {
                    if (c0 == 0U) ub0 = 0U;
                    else if (c0 <= 4U) {
                        gb_u32 max_m0 = l_m0 + 2U * (c0 - 1U);
                        gb_u32 cap_k = (ow_cap_req < max_m0) ? ow_cap_req : max_m0;
                        gb_u32 sum_k = 2U * (c0 - 1U);
                        if (sum_k >= cap_k) { sum_k = cap_k; }
                        else {
                            for (gb_u32 k = 0U; k < c0; ++k) {
                                gb_u64 dg = gb_u64(atomic_load_explicit(&st.ow_hitg[w][k], memory_order_relaxed));
                                sum_k += eval_diag_kadane_max(ws, 0U, dg, cap_k - sum_k);
                                if (sum_k >= cap_k) { sum_k = cap_k; break; }
                            }
                        }
                        ub0 = sum_k;
                    } else ub0 = l_m0 + 2U * ((c0 - 1U < 8U) ? (c0 - 1U) : 8U);
                    if (ub0 >= ow_cap_req) {
                        hit = 1U;
                    } else {
                        gb_u32 rem_cap = ow_cap_req - ub0;
                        if (c1 == 0U) ub1 = 0U;
                        else if (c1 <= 4U) {
                            gb_u32 max_m1 = l_m1 + 2U * (c1 - 1U);
                            gb_u32 cap_k = (rem_cap < max_m1) ? rem_cap : max_m1;
                            gb_u32 sum_k = 2U * (c1 - 1U);
                            if (sum_k >= cap_k) { sum_k = cap_k; }
                            else {
                                for (gb_u32 k = 0U; k < c1; ++k) {
                                    gb_u64 dg = gb_u64(atomic_load_explicit(&st.ow_hitg[w][4U + k], memory_order_relaxed));
                                    sum_k += eval_diag_kadane_max(ws, 1U, dg, cap_k - sum_k);
                                    if (sum_k >= cap_k) { sum_k = cap_k; break; }
                                }
                            }
                            ub1 = sum_k;
                        } else ub1 = l_m1 + 2U * ((c1 - 1U < 8U) ? (c1 - 1U) : 8U);
                        if (ub0 + ub1 >= ow_cap_req) hit = 1U;
                    }
                }
                gb_u32 ub_m1 = (ub0 >= ub1) ? ub0 : ub1;
                tg_ow_ub[w] = ((ub0 + ub1) & 0xFFFFU) | ((ub_m1 & 0x3FFFU) << 16U);
            }
            if (simd_max(hit) != 0U) { any_hit_cap = 1U; break; }
        }
        if (any_hit_cap != 0U) {
            if (lane == 0U && !is_se) { if (tg_ow_req[1] == 1U) summaries[r_idx].fast_pad = 25U; else summaries[r_idx].fast_pad |= (8U << 8U); }
            return;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Phase 3b (Lane 0): Reduce max_ow_ub / second_max_ow_ub / max_ow_m1 and finalize summary
    if (lane == 0U) {
        const gb_u32 sm_ub_b = (st.pad0 & 0xFFFFU);
        gb_u32 max_ow_ub = sm_ub_b;
        gb_u32 second_max_ow_ub = sm_ub_b;
        gb_u32 max_ow_m1 = sm_ub_b;
        for (gb_u32 w = 0U; w < n_ow; ++w) {
            gb_u32 wpk = tg_ow_ub[w];
            gb_u32 wub = wpk & 0xFFFFU;
            gb_u32 wm1 = (wpk >> 16U) & 0x3FFFU;
            if (wub > max_ow_ub) { second_max_ow_ub = max_ow_ub; max_ow_ub = wub; }
            else if (wub > second_max_ow_ub) { second_max_ow_ub = wub; }
            if (wm1 > max_ow_m1) max_ow_m1 = wm1;
        }
        const bool has_ow_eff = (n_ow > 0U || sm_ub_b > 0U);
        const gb_u32 no_chim_flag = (!has_ow_eff || max_ow_ub < 12U) ? 1U : 0U;
        if (!is_se) {
            summaries[r_idx].fast_ok = gb_u8(tg_ow_req[1]);
            summaries[r_idx].fast_pad = 0x80000000U | ((max_ow_m1 & 0x3FFFU) << 16U) | (max_ow_ub & 0xFFFFU);
            summaries[r_idx].fast_pad2 = no_chim_flag | tg_ow_req[2];
        } else {
            const gb_u32 se_fl = tg_ow_req[2];
            const bool tails_clean = (se_fl & 1U) != 0U;
            const bool is_contig = (se_fl & 4U) != 0U;
            const gb_u32 n_sj = (se_fl >> 8U) & 0xFFU;
            const gb_u32 mm_l = (se_fl >> 16U) & 0xFFU;
            const gb_u32 c_l0 = tg_ow_req[3] & 0xFFFFU;
            const gb_u32 c_r0 = tg_ow_req[3] >> 16U;
            const gb_u32 kept_tot = (l_read > c_l0 + c_r0) ? (l_read - c_l0 - c_r0) : 0U;
            gb_u32 se_mnc_why = 0U;
            const gb_u32 se_sj_sp_out    = tg_se_out[0] & 0xFFFFU;
            const gb_u32 se_sj2_sp_out   = tg_se_out[0] >> 16U;
            const gb_u32 se_max_sub_out  = tg_se_out[1];
            const gb_u32 se_sg_len_out   = tg_se_out[2];
            const gb_u64 se_m_g0_out     = gb_u64(tg_se_out[3]);
            const gb_u64 se_m_g1_out     = gb_u64(tg_se_out[4]);
            const gb_u64 se_m_g2_out     = gb_u64(tg_se_out[5]);
            const gb_u8  se_cand_cnt_out = gb_u8(tg_se_out[6] & 0xFFU);
            const bool   se_cand_ovf_out = (tg_se_out[6] & 0x100U) != 0U;
            gb_u32 tail_no_chim = 0U;
            if (mm_l <= 10U) {
                bool all_cand_main = !se_cand_ovf_out;
                if (all_cand_main && !is_contig) {
                    for (gb_u8 k = 0U; k < se_cand_cnt_out; ++k) {
                        gb_u32 gl = tg_cand[k];
                        if (gl == gb_u32(se_m_g0_out)) continue;
                        if (gb_u64(gl) + gb_u64(se_sj_sp_out) == se_m_g1_out) continue;
                        if (n_sj == 2U && gb_u64(gl) + gb_u64(se_sj2_sp_out) == se_m_g2_out) continue;
                        all_cand_main = false;
                        break;
                    }
                }
                bool fast_clean = is_contig
                    ? (tails_clean && mm_l <= 3U && ((c_l0 <= 16U && c_r0 <= 16U) || (!se_cand_ovf_out && se_cand_cnt_out <= 1U)))
                    : (tails_clean && mm_l <= 3U && all_cand_main);
                if (fast_clean) {
                    tail_no_chim = 4U;
                } else if (no_chim_flag == 0U) {
                    bool safe_se = [&]() -> bool {
                        if (n_ow == 0U || n_ow > 64U) { se_mnc_why = 2U; return false; }
                        gb_u32 g_fl = (se_sg_len_out > 1U) ? (31U - clz(se_sg_len_out)) : 0U;
                        gb_u32 log2_pen = (g_fl + 2U) >> 2U;
                        gb_u32 m_sc = (kept_tot + 2U * n_sj > 2U * mm_l + log2_pen) ? (kept_tot + 2U * n_sj - 2U * mm_l - log2_pen) : 0U;
                        gb_u32 drop_thr = (l_read > 20U) ? (l_read - 20U) : 0U;
                        gb_u32 min_chim_lb = (m_sc + 1U > drop_thr) ? (m_sc + 1U) : drop_thr;
                        if (se_cand_ovf_out || se_cand_cnt_out > 0U) {
                            if (se_cand_ovf_out) { se_mnc_why = 1U; return false; }
                            for (gb_u8 k = 0U; k < se_cand_cnt_out; ++k) {
                                gb_u32 gl = tg_cand[k];
                                if (gl == gb_u32(se_m_g0_out)) continue;
                                if (!is_contig && gb_u64(gl) + gb_u64(se_sj_sp_out) == se_m_g1_out) continue;
                                if (n_sj == 2U && gb_u64(gl) + gb_u64(se_sj2_sp_out) == se_m_g2_out) continue;
                                gb_u32 cp = tg_cand[32U + k];
                                gb_u32 cr0 = cp & 0x3FFU, cr1 = (cp >> 10U) & 0x3FFU;
                                if ((c_l0 >= 17U && cr0 < c_l0) || (c_r0 >= 17U && cr1 > l_read - c_r0) ||
                                    (!is_contig && (se_max_sub_out + (cr1 > cr0 ? (cr1 - cr0) : 0U) + 16U >= min_chim_lb))) {
                                    se_mnc_why = 1U; return false;
                                }
                            }
                        }
                        gb_u32 need_fl = 0U;
                        if (max_ow_ub + second_max_ow_ub >= min_chim_lb) {
                            if (l_read > 320U || 2U * sm_ub_b >= min_chim_lb) { se_mnc_why = 3U; return false; }
                            need_fl |= 4U;
                        }
                        gb_u32 need_e0 = 0xFFFFU, need_e1 = 0xFFFFU, need_e01 = 0xFFFFU, need_e12 = 0xFFFFU, sp1_pack = 0U;
                        if (!is_contig && (se_max_sub_out + max_ow_ub >= min_chim_lb)) {
                            if (n_sj != 1U && n_sj != 2U) { se_mnc_why = 4U; return false; }
                            gb_u32 sp0 = se_sj_sp_out;
                            device const gb_u8* rseq0 = seq_flat + read_off;
                            device const gb_u8* G0 = g1_base + meta.g_pad_offset;
                            auto ext_max_sc = [&](gb_u64 dg, gb_u32 s_r, gb_u32 e_r, bool fwd) -> gb_u32 {
                                if (dg + gb_u64(l_read) > sj_lim) return fwd ? (e_r - s_r) : s_r;
                                int cur = 0, best = 0;
                                if (fwd) {
                                    for (gb_u32 r = s_r; r < e_r; ++r) {
                                        gb_u8 rv = (s0_str == 0U) ? rseq0[r] : complement_base(rseq0[l_read - 1U - r]);
                                        gb_u8 gv = G0[dg + gb_u64(r)];
                                        if (gv >= 5U) break;
                                        cur += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                        if (cur > best) best = cur;
                                    }
                                } else {
                                    for (gb_u32 d = 0U; d < s_r; ++d) {
                                        gb_u32 r = s_r - 1U - d;
                                        gb_u8 rv = (s0_str == 0U) ? rseq0[r] : complement_base(rseq0[l_read - 1U - r]);
                                        gb_u8 gv = G0[dg + gb_u64(r)];
                                        if (gv >= 5U) break;
                                        cur += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                        if (cur > best) best = cur;
                                    }
                                }
                                return gb_u32(best);
                            };
                            if (n_sj == 1U) {
                                gb_u32 e0 = (sp0 > c_l0) ? (sp0 - c_l0) : 0U;
                                gb_u32 e1 = (l_read > sp0 + c_r0) ? (l_read - sp0 - c_r0) : 0U;
                                gb_u32 e0_lp = (e0 > 1U) ? (((31U - clz(e0)) + 2U) >> 2U) : 0U;
                                gb_u32 e1_lp = (e1 > 1U) ? (((31U - clz(e1)) + 2U) >> 2U) : 0U;
                                gb_u32 e0_ub = (e0 > e0_lp) ? (e0 - e0_lp) : 0U;
                                gb_u32 e1_ub = (e1 > e1_lp) ? (e1 - e1_lp) : 0U;
                                gb_u32 e0_ext = (sp0 < l_read) ? ext_max_sc(se_m_g0_out, sp0, l_read, true) : 0U;
                                gb_u32 e1_ext = (sp0 > 0U && se_m_g1_out >= gb_u64(sp0)) ? ext_max_sc(se_m_g1_out - gb_u64(sp0), sp0, 0U, false) : sp0;
                                gb_u32 e0_tot = e0_ub + e0_ext;
                                gb_u32 e1_tot = e1_ub + e1_ext;
                                need_e0 = (min_chim_lb + 1U > e0_tot) ? (min_chim_lb + 1U - e0_tot) : 1U;
                                need_e1 = (min_chim_lb + 1U > e1_tot) ? (min_chim_lb + 1U - e1_tot) : 1U;
                            } else {
                                gb_u32 sp1 = se_sj2_sp_out;
                                if (sp1 <= sp0 || sp1 >= l_read) { se_mnc_why = 4U; return false; }
                                sp1_pack = sp1;
                                gb_u32 e0 = (sp0 > c_l0) ? (sp0 - c_l0) : 0U;
                                gb_u32 e1 = sp1 - sp0;
                                gb_u32 e2 = (l_read > sp1 + c_r0) ? (l_read - sp1 - c_r0) : 0U;
                                gb_u32 e0_lp = (e0 > 1U) ? (((31U - clz(e0)) + 2U) >> 2U) : 0U;
                                gb_u32 e1_lp = (e1 > 1U) ? (((31U - clz(e1)) + 2U) >> 2U) : 0U;
                                gb_u32 e2_lp = (e2 > 1U) ? (((31U - clz(e2)) + 2U) >> 2U) : 0U;
                                gb_u32 e01_len = e0 + e1;
                                gb_u32 e12_len = e1 + e2;
                                gb_u32 e01_lp = (e01_len > 1U) ? (((31U - clz(e01_len)) + 2U) >> 2U) : 0U;
                                gb_u32 e12_lp = (e12_len > 1U) ? (((31U - clz(e12_len)) + 2U) >> 2U) : 0U;
                                gb_u32 e0_ub = (e0 > e0_lp) ? (e0 - e0_lp) : 0U;
                                gb_u32 e1_ub = (e1 > e1_lp) ? (e1 - e1_lp) : 0U;
                                gb_u32 e2_ub = (e2 > e2_lp) ? (e2 - e2_lp) : 0U;
                                gb_u32 e01_ub = (e01_len + 2U > e01_lp) ? (e01_len + 2U - e01_lp) : 0U;
                                gb_u32 e12_ub = (e12_len + 2U > e12_lp) ? (e12_len + 2U - e12_lp) : 0U;
                                gb_u32 e0_ext = (sp0 < l_read) ? ext_max_sc(se_m_g0_out, sp0, l_read, true) : 0U;
                                gb_u32 e1_ext_l = (sp0 > 0U && se_m_g1_out >= gb_u64(sp0)) ? ext_max_sc(se_m_g1_out - gb_u64(sp0), sp0, 0U, false) : sp0;
                                gb_u32 e1_ext_r = (sp1 < l_read && se_m_g1_out >= gb_u64(sp0)) ? ext_max_sc(se_m_g1_out - gb_u64(sp0), sp1, l_read, true) : (l_read - sp1);
                                gb_u32 e2_ext = (sp1 > 0U && se_m_g2_out >= gb_u64(sp1)) ? ext_max_sc(se_m_g2_out - gb_u64(sp1), sp1, 0U, false) : sp1;
                                gb_u32 e0_tot = e0_ub + e0_ext;
                                gb_u32 e2_tot = e2_ub + e2_ext;
                                gb_u32 e1_mid = e1_ub + e1_ext_l + e1_ext_r;
                                gb_u32 e01_tot = max(e0_tot, max(e01_ub + e1_ext_r, e1_mid));
                                gb_u32 e12_tot = max(e2_tot, max(e12_ub + e1_ext_l, e1_mid));
                                need_e0  = (min_chim_lb > e0_tot)  ? (min_chim_lb - e0_tot)  : 1U;
                                need_e01 = (min_chim_lb > e01_tot) ? (min_chim_lb - e01_tot) : 1U;
                                need_e1  = (min_chim_lb > e2_tot)  ? (min_chim_lb - e2_tot)  : 1U;
                                need_e12 = (min_chim_lb > e12_tot) ? (min_chim_lb - e12_tot) : 1U;
                            }
                            need_fl |= 2U;
                        }
                        gb_u32 max_allow_k = ((drop_thr > m_sc) ? (drop_thr - m_sc) : 1U) + 1U;
                        if (!(tails_clean || (c_l0 <= 16U && c_r0 <= 16U) || (min(c_l0, c_r0) > 28U + 2U * n_sj))) {
                            need_fl |= 1U;
                        }
                        if (need_fl == 0U) return true;
                        gb_u32 min_need = 0xFFFFU;
                        if (need_fl & 1U) min_need = min(min_need, max_allow_k);
                        if (need_fl & 2U) min_need = min(min_need, min(min(need_e0, need_e01), min(need_e1, need_e12)));
                        tg_se_tail[0] = need_fl;
                        tg_se_tail[1] = c_l0;
                        tg_se_tail[2] = c_r0;
                        tg_se_tail[3] = max_allow_k;
                        tg_se_tail[4] = (se_sj_sp_out & 0xFFFFU) | ((sp1_pack & 0xFFFFU) << 16U);
                        tg_se_tail[5] = (need_e0 & 0xFFFFU) | ((need_e01 & 0xFFFFU) << 16U);
                        tg_se_tail[6] = (need_e1 & 0xFFFFU) | ((need_e12 & 0xFFFFU) << 16U);
                        tg_se_tail[7] = min_need;
                        tg_se_tail[8] = min_chim_lb;
                        tg_se_tail[9] = sm_ub_b;
                        tg_se_tail[10] = (min_chim_lb > max_ow_ub) ? (min_chim_lb - max_ow_ub) : 1U;
                        return false;
                    }();
                    if (safe_se) tail_no_chim = 4U;
                }
            } else { se_mnc_why = 1U; }
            gb_u32 single_ow_flag = (n_ow <= 1U) ? 8U : 0U;
            summaries[r_idx].fast_ok = gb_u8(tg_ow_req[1]);
            summaries[r_idx].fast_pad = 0x80000000U | (se_mnc_why << 20U) | (max_ow_ub & 0xFFFFU);
            summaries[r_idx].fast_pad2 = no_chim_flag | tail_no_chim | single_ow_flag;
        }
    }
    if (is_se) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_se_tail[0] != 0U) {
            const gb_u32 need_fl = tg_se_tail[0];
            const gb_u32 c_l0 = tg_se_tail[1];
            const gb_u32 c_r0 = tg_se_tail[2];
            const gb_u32 max_allow_k = tg_se_tail[3];
            const gb_u32 sp0 = tg_se_tail[4] & 0xFFFFU;
            const gb_u32 sp1 = tg_se_tail[4] >> 16U;
            const gb_u32 need_e0  = tg_se_tail[5] & 0xFFFFU;
            const gb_u32 need_e01 = tg_se_tail[5] >> 16U;
            const gb_u32 need_e1  = tg_se_tail[6] & 0xFFFFU;
            const gb_u32 need_e12 = tg_se_tail[6] >> 16U;
            const gb_u32 min_need = tg_se_tail[7];
            device const gb_u8* read_seq = seq_flat + read_off;
            device const gb_u8* G_base   = g1_base + meta.g_pad_offset;
            auto anchored_tail_ge17 = [&](gb_u32 ws, gb_u64 diag_g, gb_u32 len, bool is_right) -> gb_u32 {
                if (len < 17U) return 0U;
                if (diag_g + gb_u64(l_read) > sj_lim) return len + 32U;
                int cur = 0, best = 0;
                for (gb_u32 d = 0U; d < len; ++d) {
                    gb_u32 rpos = is_right ? (l_read - len + d) : (len - 1U - d);
                    gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                    gb_u8 gv = G_base[diag_g + gb_u64(rpos)];
                    if (gv >= 5U) break;
                    int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                    cur += sc;
                    if (d + 1U >= 17U && cur > best) best = cur;
                }
                return gb_u32(best);
            };
            auto anchored_multi_ge17 = [&](gb_u32 ws, thread const gb_u64 dgs[8], gb_u32 c0, gb_u32 len, bool is_right, gb_u32 thr) -> bool {
                if (len < 17U) return false;
                int dp[8];
                if (is_right) {
                    gb_u32 p = 0U;
                    for (gb_u32 k = 0U; k < c0; ++k) {
                        if (dgs[k] + gb_u64(l_read) > sj_lim) return true;
                        while (p < k && dgs[p] + 21ULL <= dgs[k]) ++p;
                        dp[k] = int(2U * p);
                    }
                } else {
                    gb_u32 p = c0;
                    for (gb_u32 kk = 0U; kk < c0; ++kk) {
                        gb_u32 k = c0 - 1U - kk;
                        if (dgs[k] + gb_u64(l_read) > sj_lim) return true;
                        while (p > k + 1U && dgs[p - 1U] >= dgs[k] + 21ULL) --p;
                        dp[k] = int(2U * (c0 - p));
                    }
                }
                const int thr_i = int(thr);
                for (gb_u32 d = 0U; d < len; ++d) {
                    gb_u32 rpos = is_right ? (l_read - len + d) : (len - 1U - d);
                    gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                    int ndp[8];
                    int best_all = dp[0];
                    if (d > 0U) { for (gb_u32 k = 1U; k < c0; ++k) if (dp[k] > best_all) best_all = dp[k]; }
                    int pen_tr = best_all - 4;
                    if (is_right) {
                        gb_u32 p = 0U;
                        int best_intr = -1000000;
                        for (gb_u32 k = 0U; k < c0; ++k) {
                            int bv = dp[k];
                            if (d > 0U) {
                                while (p < k && dgs[p] + 21ULL <= dgs[k]) { if (dp[p] > best_intr) best_intr = dp[p]; ++p; }
                                if (best_intr + 2 > bv) bv = best_intr + 2;
                                if (pen_tr > bv) bv = pen_tr;
                            }
                            gb_u8 gv = G_base[dgs[k] + gb_u64(rpos)];
                            int sc = (gv >= 5U) ? -1000 : (((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1));
                            ndp[k] = bv + sc;
                        }
                    } else {
                        gb_u32 p = c0;
                        int best_intr = -1000000;
                        for (gb_u32 kk = 0U; kk < c0; ++kk) {
                            gb_u32 k = c0 - 1U - kk;
                            int bv = dp[k];
                            if (d > 0U) {
                                while (p > k + 1U && dgs[p - 1U] >= dgs[k] + 21ULL) { --p; if (dp[p] > best_intr) best_intr = dp[p]; }
                                if (best_intr + 2 > bv) bv = best_intr + 2;
                                if (pen_tr > bv) bv = pen_tr;
                            }
                            gb_u8 gv = G_base[dgs[k] + gb_u64(rpos)];
                            int sc = (gv >= 5U) ? -1000 : (((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1));
                            ndp[k] = bv + sc;
                        }
                    }
                    for (gb_u32 k = 0U; k < c0; ++k) {
                        dp[k] = ndp[k];
                        if (d + 1U >= 17U && dp[k] >= thr_i) return true;
                    }
                }
                return false;
            };
            gb_u32 local_why = 0U;
            if (need_fl & 4U) {
                const gb_u32 min_chim_lb = tg_se_tail[8];
                const gb_u32 sm_ub_ow    = tg_se_tail[9];
                const gb_u32 ow2_w_min   = tg_se_tail[10];
                const gb_u32 n_bins      = (l_read + 7U) >> 3U;
                for (gb_u32 b = lane; b < n_bins; b += 32U) {
                    atomic_store_explicit(&tg_ow_ps[b], sm_ub_ow, memory_order_relaxed);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                gb_u32 ow2_fail = 0U;
                for (gb_u32 w = lane; w < n_ow; w += 32U) {
                    gb_u32 wub = (tg_ow_ub[w] & 0xFFFFU);
                    if (wub < ow2_w_min) continue;
                    gb_u32 ws = (st.ow_meta[w] >> 4U) & 1U;
                    gb_u32 c0 = st.ow_cnt[w][0];
                    if (c0 == 0U) continue;
                    if (c0 > 4U) { ow2_fail = 1U; break; }
                    gb_u64 dgs[4];
                    bool oob = false;
                    for (gb_u32 k = 0U; k < c0; ++k) {
                        dgs[k] = gb_u64(atomic_load_explicit(&st.ow_hitg[w][k], memory_order_relaxed));
                        if (dgs[k] + gb_u64(l_read) > sj_lim) { oob = true; break; }
                    }
                    if (oob) { ow2_fail = 1U; break; }
                    int cur[4] = {0, 0, 0, 0}, best[4] = {0, 0, 0, 0};
                    for (gb_u32 r = 0U; r < l_read; ++r) {
                        gb_u8 rv = (ws == 0U) ? read_seq[r] : complement_base(read_seq[r]);
                        gb_u32 go = (ws == 0U) ? r : (l_read - 1U - r);
                        for (gb_u32 k = 0U; k < c0; ++k) {
                            gb_u8 gv = G_base[dgs[k] + gb_u64(go)];
                            if (gv >= 5U) { cur[k] = 0; }
                            else {
                                int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                cur[k] += sc;
                                if (cur[k] < 0) cur[k] = 0;
                                if (cur[k] > best[k]) best[k] = cur[k];
                            }
                        }
                        if ((r & 7U) == 7U || r + 1U == l_read) {
                            gb_u32 sp = 2U * (c0 - 1U);
                            for (gb_u32 k = 0U; k < c0; ++k) sp += gb_u32(best[k]);
                            gb_u32 cap_p = (r + 1U) + 2U * (c0 - 1U);
                            if (sp > cap_p) sp = cap_p;
                            atomic_fetch_max_explicit(&tg_ow_ps[r >> 3U], sp, memory_order_relaxed);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_max(ow2_fail) != 0U) {
                    local_why = 3U;
                } else {
                    for (gb_u32 b = lane; b < n_bins; b += 32U) {
                        tg_cand[b] = atomic_load_explicit(&tg_ow_ps[b], memory_order_relaxed);
                        atomic_store_explicit(&tg_ow_ps[b], sm_ub_ow, memory_order_relaxed);
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (gb_u32 w = lane; w < n_ow; w += 32U) {
                        gb_u32 wub = (tg_ow_ub[w] & 0xFFFFU);
                        if (wub < ow2_w_min) continue;
                        gb_u32 ws = (st.ow_meta[w] >> 4U) & 1U;
                        gb_u32 c0 = st.ow_cnt[w][0];
                        if (c0 == 0U || c0 > 4U) continue;
                        gb_u64 dgs[4];
                        for (gb_u32 k = 0U; k < c0; ++k) dgs[k] = gb_u64(atomic_load_explicit(&st.ow_hitg[w][k], memory_order_relaxed));
                        int cur[4] = {0, 0, 0, 0}, best[4] = {0, 0, 0, 0};
                        for (gb_u32 d = 0U; d < l_read; ++d) {
                            gb_u32 r = l_read - 1U - d;
                            gb_u8 rv = (ws == 0U) ? read_seq[r] : complement_base(read_seq[r]);
                            gb_u32 go = (ws == 0U) ? r : (l_read - 1U - r);
                            for (gb_u32 k = 0U; k < c0; ++k) {
                                gb_u8 gv = G_base[dgs[k] + gb_u64(go)];
                                if (gv >= 5U) { cur[k] = 0; }
                                else {
                                    int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                                    cur[k] += sc;
                                    if (cur[k] < 0) cur[k] = 0;
                                    if (cur[k] > best[k]) best[k] = cur[k];
                                }
                            }
                            if ((r & 7U) == 0U) {
                                gb_u32 ss = 2U * (c0 - 1U);
                                for (gb_u32 k = 0U; k < c0; ++k) ss += gb_u32(best[k]);
                                gb_u32 cap_s = (l_read - r) + 2U * (c0 - 1U);
                                if (ss > cap_s) ss = cap_s;
                                atomic_fetch_max_explicit(&tg_ow_ps[r >> 3U], ss, memory_order_relaxed);
                            }
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (gb_u32 b = lane; b < n_bins; b += 32U) {
                        if ((b + 1U) * 8U > 15U && b * 8U + 15U < l_read) {
                            gb_u32 pv = tg_cand[b];
                            gb_u32 sv = atomic_load_explicit(&tg_ow_ps[b], memory_order_relaxed);
                            if (pv + sv >= min_chim_lb) ow2_fail = 1U;
                        }
                    }
                    if (simd_max(ow2_fail) != 0U) local_why = 3U;
                }
            }
            if (local_why == 0U && (need_fl & 3U) != 0U)
            for (gb_u32 w = lane; w < n_ow; w += 32U) {
                gb_u32 wub = (tg_ow_ub[w] & 0xFFFFU);
                if (wub < min_need) continue;
                gb_u32 ws = (st.ow_meta[w] >> 4U) & 1U;
                gb_u32 c0 = st.ow_cnt[w][0];
                if (c0 == 0U) continue;
                if (c0 > 8U) { local_why = 8U; break; }
                gb_u64 dgs[8];
                if (c0 == 1U) {
                    dgs[0] = gb_u64(atomic_load_explicit(&st.ow_hitg[w][0], memory_order_relaxed));
                } else {
                    for (gb_u32 k = 0U; k < c0; ++k) dgs[k] = gb_u64(atomic_load_explicit(&st.ow_hitg[w][k], memory_order_relaxed));
                    for (gb_u32 i = 1U; i < c0; ++i) {
                        gb_u64 key = dgs[i];
                        gb_u32 j = i;
                        while (j > 0U && dgs[j - 1U] > key) { dgs[j] = dgs[j - 1U]; --j; }
                        dgs[j] = key;
                    }
                }
                auto eval_side = [&](gb_u32 len, bool is_right, gb_u32 thr) -> bool {
                    if (len < 17U) return false;
                    if (c0 == 1U) {
                        if (len < thr) return false;
                        return anchored_tail_ge17(ws, dgs[0], len, is_right) >= thr;
                    }
                    if (len + 2U * (c0 - 1U) < thr) return false;
                    return anchored_multi_ge17(ws, dgs, c0, len, is_right, thr);
                };
                auto kd_range = [&](gb_u64 dg, gb_u32 r_lo, gb_u32 r_hi, gb_u32 thr) -> bool {
                    if (r_lo >= r_hi || r_hi > l_read || (r_hi - r_lo) < thr) return false;
                    if (dg + gb_u64(l_read) > sj_lim) return true;
                    int cur = 0, best = 0;
                    for (gb_u32 rpos = r_lo; rpos < r_hi; ++rpos) {
                        gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                        gb_u8 gv = G_base[dg + gb_u64(rpos)];
                        if (gv >= 5U) { cur = 0; continue; }
                        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                        cur += sc;
                        if (cur < 0) cur = 0;
                        if (cur > best) { best = cur; if (gb_u32(best) >= thr) return true; }
                    }
                    return false;
                };
                if ((need_fl & 1U) && wub >= max_allow_k) {
                    gb_u32 cl_ow = (s0_str == ws) ? c_l0 : c_r0;
                    gb_u32 cr_ow = (s0_str == ws) ? c_r0 : c_l0;
                    if (eval_side(cl_ow, false, max_allow_k) || eval_side(cr_ow, true, max_allow_k)) {
                        local_why = (c0 == 1U) ? 9U : 10U;
                        break;
                    }
                }
                if (need_fl & 2U) {
                    bool same_s = (s0_str == ws);
                    if (sp1 == 0U) {
                        gb_u32 e0_len = (sp0 > c_l0) ? (sp0 - c_l0) : 0U;
                        gb_u32 e1_len = (l_read > sp0 + c_r0) ? (l_read - sp0 - c_r0) : 0U;
                        if (e0_len >= 17U && wub >= need_e0) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? sp0 : 0U;
                            gb_u32 r0_hi = same_s ? l_read : (l_read - sp0);
                            gb_u32 r1_lo = same_s ? 0U : (l_read - c_l0);
                            gb_u32 r1_hi = same_s ? c_l0 : l_read;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e0) || kd_range(dgs[0], r1_lo, r1_hi, need_e0)) {
                                local_why = 4U;
                                break;
                            }
                        }
                        if (e1_len >= 17U && wub >= need_e1) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? 0U : (l_read - sp0);
                            gb_u32 r0_hi = same_s ? sp0 : l_read;
                            gb_u32 r1_lo = same_s ? (l_read - c_r0) : 0U;
                            gb_u32 r1_hi = same_s ? l_read : c_r0;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e1) || kd_range(dgs[0], r1_lo, r1_hi, need_e1)) {
                                local_why = 4U;
                                break;
                            }
                        }
                    } else {
                        if (wub >= need_e0) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? sp0 : 0U;
                            gb_u32 r0_hi = same_s ? l_read : (l_read - sp0);
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e0)) { local_why = 4U; break; }
                        }
                        if (wub >= need_e01) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? sp1 : 0U;
                            gb_u32 r0_hi = same_s ? l_read : (l_read - sp1);
                            gb_u32 r1_lo = same_s ? 0U : (l_read - c_l0);
                            gb_u32 r1_hi = same_s ? c_l0 : l_read;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e01) || kd_range(dgs[0], r1_lo, r1_hi, need_e01)) { local_why = 4U; break; }
                        }
                        if (wub >= need_e1) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? 0U : (l_read - sp1);
                            gb_u32 r0_hi = same_s ? sp1 : l_read;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e1)) { local_why = 4U; break; }
                        }
                        if (wub >= need_e12) {
                            if (c0 > 1U) { local_why = 4U; break; }
                            gb_u32 r0_lo = same_s ? 0U : (l_read - sp0);
                            gb_u32 r0_hi = same_s ? sp0 : l_read;
                            gb_u32 r1_lo = same_s ? (l_read - c_r0) : 0U;
                            gb_u32 r1_hi = same_s ? l_read : c_r0;
                            if (kd_range(dgs[0], r0_lo, r0_hi, need_e12) || kd_range(dgs[0], r1_lo, r1_hi, need_e12)) { local_why = 4U; break; }
                        }
                    }
                }
            }
            gb_u32 max_why = simd_max(local_why);
            if (lane == 0U) {
                if (max_why == 0U) summaries[r_idx].fast_pad2 |= 4U;
                else summaries[r_idx].fast_pad |= (max_why << 20U);
            }
        }
    }
}

kernel void star_mmp_wire_uat_kernel(
    device const gb_u8* g1_base        [[buffer(0)]],
    device const gb_u64* sa_s0         [[buffer(1)]],
    device const gb_u64* sai_s0        [[buffer(2)]],
    device const SjdbEntry* sj_table   [[buffer(3)]],
    device gb_u32* out_dummy           [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0U) return;
    out_dummy[0] = gb_u32(g1_base[0]) ^ gb_u32(sa_s0[0]) ^ gb_u32(sai_s0[0]) ^ sj_table[0].pad;
}
)";
    return ss.str();
}

// Secondary MSL Library (lazy-compiled ONLY for <32GB multi-shard fallback or TG-SRAM ablation tests)
static std::string build_msl_secondary_source(const std::string& ops_header_path) {
    std::ostringstream ss;
    ss << read_stripped_header(ops_header_path) << "\n";
    ss << R"(
using namespace gpubio::ops;

struct KernelDispatchFlags {
    gb_u32 batch_read_offset;
    gb_u32 batch_read_count;
    gb_u32 use_vec64;
    gb_u32 use_perm;
};

kernel void star_mmp_sharded_kernel(
    constant IndexMeta& meta               [[buffer(0)]],
    constant SeedSearchParams& params      [[buffer(1)]],
    constant gb_u64* sai_start_table       [[buffer(2)]],
    device const gb_u8* g1_base            [[buffer(3)]],
    device const gb_u8* seq_flat           [[buffer(4)]],
    device const gb_u32* read_offsets      [[buffer(5)]],
    device const gb_u32* read_lengths      [[buffer(6)]],
    device SeedPiece* pieces_flat          [[buffer(7)]],
    device ReadSeedSummary* summaries      [[buffer(8)]],
    constant KernelDispatchFlags& kflags   [[buffer(9)]],
    device const gb_u32* read_perm         [[buffer(10)]],
    device const gb_u64* sa_s0             [[buffer(11)]],
    device const gb_u64* sa_s1             [[buffer(12)]],
    device const gb_u64* sa_s2             [[buffer(13)]],
    device const gb_u64* sa_s3             [[buffer(14)]],
    device const gb_u64* sa_s4             [[buffer(15)]],
    device const gb_u64* sa_s5             [[buffer(16)]],
    device const gb_u64* sa_s6             [[buffer(17)]],
    device const gb_u64* sa_s7             [[buffer(18)]],
    device const gb_u64* sai_s0            [[buffer(19)]],
    device const gb_u64* sai_s1            [[buffer(20)]],
    device const SjdbEntry* sj_table       [[buffer(21)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= kflags.batch_read_count) return;
    gb_u32 raw_idx = kflags.batch_read_offset + tid;
    gb_u32 r_idx   = (kflags.use_perm != 0U) ? read_perm[raw_idx] : raw_idx;

    ShardedArrayView sa_view;
    sa_view.shards[0] = sa_s0; sa_view.shards[1] = sa_s1;
    sa_view.shards[2] = sa_s2; sa_view.shards[3] = sa_s3;
    sa_view.shards[4] = sa_s4; sa_view.shards[5] = sa_s5;
    sa_view.shards[6] = sa_s6; sa_view.shards[7] = sa_s7;
    for (uint i = 8; i < kMaxShards; ++i) sa_view.shards[i] = sa_s0;

    ShardedArrayView sai_view;
    sai_view.shards[0] = sai_s0 + meta.sai_u64_offset; sai_view.shards[1] = sai_s1;
    for (uint i = 2; i < kMaxShards; ++i) sai_view.shards[i] = sai_s0;

    device SeedPiece* seed_out = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
    ReadSeedSummary sum;
    (void)sj_table;
    map_one_read_seeds_ex_t(
        meta, params, g1_base, sa_view, sai_view, sai_start_table,
        seq_flat, gb_u64(read_offsets[r_idx]), read_lengths[r_idx],
        (kflags.use_vec64 != 0U), nullptr, seed_out, sum, false, nullptr);
    summaries[r_idx] = sum;
}

constant constexpr gb_u32 kTgAblationWidth = 64;
kernel void star_mmp_direct_tgsram_kernel(
    constant IndexMeta& meta               [[buffer(0)]],
    constant SeedSearchParams& params      [[buffer(1)]],
    constant gb_u64* sai_start_table       [[buffer(2)]],
    device const gb_u8* g1_base            [[buffer(3)]],
    device const gb_u8* seq_flat           [[buffer(4)]],
    device const gb_u32* read_offsets      [[buffer(5)]],
    device const gb_u32* read_lengths      [[buffer(6)]],
    device SeedPiece* pieces_flat          [[buffer(7)]],
    device ReadSeedSummary* summaries      [[buffer(8)]],
    constant KernelDispatchFlags& kflags   [[buffer(9)]],
    device const gb_u32* read_perm         [[buffer(10)]],
    device const gb_u64* sa_s0             [[buffer(11)]],
    device const gb_u64* sai_s0            [[buffer(12)]],
    device const SjdbEntry* sj_table       [[buffer(13)]],
    uint tid [[thread_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]])
{
    threadgroup SeedSlot16 tg_pool[kTgAblationWidth * kTgSeedCap];
    if (tid >= kflags.batch_read_count) return;
    gb_u32 raw_idx = kflags.batch_read_offset + tid;
    gb_u32 r_idx   = (kflags.use_perm != 0U) ? read_perm[raw_idx] : raw_idx;

    DirectArrayView sa_view{sa_s0};
    DirectArrayView sai_view{sai_s0 + meta.sai_u64_offset};
    device SeedPiece* seed_out = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

    ReadSeedSummary sum;
    map_one_read_seeds_ex_t(
        meta, params, g1_base, sa_view, sai_view, sai_start_table,
        seq_flat, gb_u64(read_offsets[r_idx]), read_lengths[r_idx],
        (kflags.use_vec64 != 0U), &tg_pool[lid * kTgSeedCap], seed_out, sum, true,
        (meta.sjdb_n > 0U ? sj_table : nullptr));
    summaries[r_idx] = sum;
}
)";
    return ss.str();
}

static void build_12mer_radix_perm(const ReadBatchView& batch, uint32_t* out_perm, std::vector<uint16_t>& keys_scratch) {
    constexpr uint32_t kNumBuckets = 4097;
    uint32_t counts[kNumBuckets];
    std::memset(counts, 0, sizeof(counts));

    const uint32_t N = batch.num_reads;
    if (keys_scratch.size() < N) keys_scratch.resize(N);
    uint16_t* keys = keys_scratch.data();

    const uint8_t* seq = batch.seq_flat;
    const uint32_t* offs = batch.read_offsets;
    const uint32_t* lens = batch.read_lengths;

    for (uint32_t r = 0; r < N; ++r) {
        const uint8_t* p = seq + offs[r];
        uint32_t L = lens[r] & 0xFFFFU;
        uint16_t key = 4096;
        if (L >= 6) {
            uint8_t b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3], b4 = p[4], b5 = p[5];
            if (((b0 | b1 | b2 | b3 | b4 | b5) & 0xFCU) == 0U) {
                key = static_cast<uint16_t>((b0 << 10) | (b1 << 8) | (b2 << 6) | (b3 << 4) | (b4 << 2) | b5);
            }
        }
        keys[r] = key;
        counts[key]++;
    }

    uint32_t prefix = 0;
    for (uint32_t b = 0; b < kNumBuckets; ++b) {
        uint32_t c = counts[b];
        counts[b] = prefix;
        prefix += c;
    }

    for (uint32_t r = 0; r < N; ++r) {
        out_perm[counts[keys[r]]++] = r;
    }
}

struct CachedNoCopyEntry {
    const void* ptr = nullptr;
    size_t bytes = 0;
    id<MTLBuffer> buf = nil;
};

struct AsyncSlotState {
    id<MTLBuffer> ws_seq_buf = nil;
    size_t ws_seq_cap = 0;
    id<MTLBuffer> ws_off_buf = nil;
    id<MTLBuffer> ws_len_buf = nil;
    id<MTLBuffer> ws_perm_buf = nil;
    id<MTLBuffer> ws_sum_buf = nil;
    size_t ws_reads_cap = 0;
    id<MTLBuffer> ws_pieces_buf = nil;
    size_t ws_pieces_cap = 0;

    id<MTLBuffer> ws_indirect_buf = nil;
    id<MTLBuffer> ws_active_merged_buf = nil;
    id<MTLBuffer> ws_miss_indirect_buf = nil;
    id<MTLBuffer> ws_active_miss_buf = nil;
    id<MTLBuffer> ws_active_rev_buf = nil;
    id<MTLBuffer> ws_rescue_indirect_buf = nil;
    id<MTLBuffer> ws_active_rescue_buf = nil;
    id<MTLBuffer> ws_owub_indirect_buf = nil;
    id<MTLBuffer> ws_active_owub_buf = nil;
    id<MTLBuffer> ws_hina_indirect_buf = nil;
    id<MTLBuffer> ws_active_hina_buf = nil;
    id<MTLBuffer> ws_hina_state_buf = nil;
    size_t ws_merged_cap = 0;

    std::vector<CachedNoCopyEntry> nocopy_cache;

    std::vector<uint16_t> keys_scratch;
    std::vector<id<MTLCommandBuffer>> pending_cmds;
    id<MTLBuffer> active_sum_buf = nil;
    id<MTLBuffer> active_pieces_buf = nil;
    uint32_t active_num_reads = 0;
    uint32_t active_max_seeds = 0;
    bool active_caller_out_zc = false;
    double active_sort_ms = 0.0;
    bool in_flight = false;

    id<MTLBuffer> get_or_pin_nocopy(id<MTLDevice> dev, const void* ptr, size_t aligned_bytes) {
        for (auto& e : nocopy_cache) {
            if (e.ptr == ptr && e.bytes == aligned_bytes) return e.buf;
        }
        if (nocopy_cache.size() >= 24) nocopy_cache.erase(nocopy_cache.begin());
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:const_cast<void*>(ptr)
                                                 length:aligned_bytes
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        nocopy_cache.push_back({ptr, aligned_bytes, b});
        return b;
    }

    void ensure_indirect_buffers(id<MTLDevice> dev, uint32_t merged_cap) {
        if (!ws_indirect_buf) {
            ws_indirect_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        }
        if (!ws_miss_indirect_buf) {
            ws_miss_indirect_buf = [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];
        }
        if (!ws_rescue_indirect_buf) {
            ws_rescue_indirect_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        }
        if (!ws_owub_indirect_buf) {
            ws_owub_indirect_buf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        }
        if (!ws_hina_indirect_buf) {
            ws_hina_indirect_buf = [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];
        }
        if (!ws_active_hina_buf) {
            ws_active_hina_buf = [dev newBufferWithLength:16384ULL * sizeof(uint32_t) options:MTLResourceStorageModeShared];
        }
        if (!ws_hina_state_buf) {
            ws_hina_state_buf = [dev newBufferWithLength:16384ULL * 4096ULL options:MTLResourceStorageModeShared];
        }
        if (merged_cap > ws_merged_cap) {
            ws_merged_cap = std::max<size_t>(merged_cap, 32768);
            ws_active_merged_buf = [dev newBufferWithLength:ws_merged_cap * sizeof(uint32_t)
                                                    options:MTLResourceStorageModeShared];
            ws_active_miss_buf = [dev newBufferWithLength:ws_merged_cap * sizeof(uint32_t)
                                                  options:MTLResourceStorageModeShared];
            ws_active_rev_buf = [dev newBufferWithLength:ws_merged_cap * sizeof(uint32_t)
                                                 options:MTLResourceStorageModeShared];
            ws_active_rescue_buf = [dev newBufferWithLength:ws_merged_cap * sizeof(uint32_t)
                                                    options:MTLResourceStorageModeShared];
            ws_active_owub_buf = [dev newBufferWithLength:ws_merged_cap * sizeof(uint32_t)
                                                  options:MTLResourceStorageModeShared];
        }
    }

    void ensure_workspace(id<MTLDevice> dev, size_t seq_bytes, uint32_t num_reads, size_t pieces_bytes) {
        if (seq_bytes > ws_seq_cap) {
            ws_seq_cap = std::max(seq_bytes + 64, size_t(16ULL << 20));
            ws_seq_buf = [dev newBufferWithLength:ws_seq_cap options:MTLResourceStorageModeShared];
        }
        if (num_reads > ws_reads_cap) {
            ws_reads_cap = std::max<size_t>(num_reads, 65536);
            ws_off_buf  = [dev newBufferWithLength:ws_reads_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            ws_len_buf  = [dev newBufferWithLength:ws_reads_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            ws_perm_buf = [dev newBufferWithLength:ws_reads_cap * sizeof(uint32_t) options:MTLResourceStorageModeShared];
            ws_sum_buf  = [dev newBufferWithLength:ws_reads_cap * sizeof(ops::ReadSeedSummary) options:MTLResourceStorageModeShared];
        }
        if (pieces_bytes > ws_pieces_cap) {
            ws_pieces_cap = std::max(pieces_bytes, size_t(48ULL << 20));
            ws_pieces_buf = [dev newBufferWithLength:ws_pieces_cap options:MTLResourceStorageModeShared];
        }
    }
};

static void compile_cached_msl_group(id<MTLDevice> device,
                                     const std::string& src,
                                     const std::vector<NSString*>& fn_names,
                                     std::vector<id<MTLComputePipelineState>>& out_psos) {
    out_psos.assign(fn_names.size(), nil);
    if (!device) return;

    NSError* err = nil;
    uint64_t fnv = 14695981039346656037ULL;
    for (unsigned char c : src) { fnv ^= c; fnv *= 1099511628211ULL; }

    char lib_path[256];
    std::snprintf(lib_path, sizeof(lib_path), "/tmp/gpubio_metal_lib_%016llx.metallib", (unsigned long long)fnv);
    NSURL* lib_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path]];

    char cache_path[256];
    std::snprintf(cache_path, sizeof(cache_path), "/tmp/gpubio_metal_pso_%016llx.bin", (unsigned long long)fnv);
    NSURL* cache_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path]];
    BOOL cache_exists = [[NSFileManager defaultManager] fileExistsAtPath:[cache_url path]];

    id<MTLBinaryArchive> bin_arch = nil;
    MTLBinaryArchiveDescriptor* arch_desc = [[MTLBinaryArchiveDescriptor alloc] init];
    arch_desc.url = cache_exists ? cache_url : nil;
    bin_arch = [device newBinaryArchiveWithDescriptor:arch_desc error:nil];
    if (!bin_arch && cache_exists) {
        arch_desc.url = nil;
        bin_arch = [device newBinaryArchiveWithDescriptor:arch_desc error:nil];
        cache_exists = NO;
    }

    // Fast path: load precompiled disk .metallib in <0.5 ms (skips 60 ms Clang MSL C++ front-end parse!)
    id<MTLLibrary> lib = nil;
    if ([[NSFileManager defaultManager] fileExistsAtPath:[lib_url path]]) {
        lib = [device newLibraryWithURL:lib_url error:nil];
    }
    static const bool s_has_xcrun_metal = (
        ::access("/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/metal", X_OK) == 0 ||
        ::access("/Library/Developer/CommandLineTools/usr/bin/metal", X_OK) == 0);
    if (!lib && s_has_xcrun_metal) {
        char tmp_msl[256], tmp_air[256], tmp_lib[256];
        pid_t pid = ::getpid();
        std::snprintf(tmp_msl, sizeof(tmp_msl), "/tmp/gpubio_msl_%016llx_%d.metal", (unsigned long long)fnv, int(pid));
        std::snprintf(tmp_air, sizeof(tmp_air), "/tmp/gpubio_msl_%016llx_%d.air",   (unsigned long long)fnv, int(pid));
        std::snprintf(tmp_lib, sizeof(tmp_lib), "/tmp/gpubio_msl_%016llx_%d.metallib", (unsigned long long)fnv, int(pid));
        {
            std::ofstream ofs(tmp_msl, std::ios::binary);
            if (ofs.good()) ofs.write(src.data(), static_cast<std::streamsize>(src.size()));
        }
        std::string cmd = std::string("/usr/bin/xcrun -sdk macosx metal -O3 -ffast-math -c '") + tmp_msl + "' -o '" + tmp_air +
                          "' >/dev/null 2>&1 && /usr/bin/xcrun -sdk macosx metallib '" + tmp_air + "' -o '" + tmp_lib + "' >/dev/null 2>&1";
        if (std::system(cmd.c_str()) == 0) {
            ::rename(tmp_lib, lib_path);
            lib = [device newLibraryWithURL:lib_url error:nil];
        }
        ::unlink(tmp_msl);
        ::unlink(tmp_air);
        ::unlink(tmp_lib);
    }
    if (!lib) {
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }
        lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                   options:opts
                                     error:&err];
    }
    if (!lib) {
        if (err) {
            std::fprintf(stderr, "[MetalAlignBackend] MSL JIT error: %s\n",
                         [[err localizedDescription] UTF8String]);
        }
        return;
    }

    bool added_any = false;
    for (size_t i = 0; i < fn_names.size(); ++i) {
        NSString* raw_name = fn_names[i];
        id<MTLFunction> fn = nil;
        int se_val = -1;
        NSString* base_name = raw_name;
        if ([raw_name hasSuffix:@":pe"]) {
            se_val = 1;
            base_name = [raw_name substringToIndex:[raw_name length] - 3];
        } else if ([raw_name hasSuffix:@":se"]) {
            se_val = 2;
            base_name = [raw_name substringToIndex:[raw_name length] - 3];
        } else if ([raw_name hasSuffix:@":dyn"]) {
            se_val = 0;
            base_name = [raw_name substringToIndex:[raw_name length] - 4];
        }
        if (se_val >= 0) {
            MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
            [fcv setConstantValue:&se_val type:MTLDataTypeInt atIndex:0];
            NSError* ferr = nil;
            fn = [lib newFunctionWithName:base_name constantValues:fcv error:&ferr];
            if (!fn && ferr) {
                std::fprintf(stderr, "[MetalAlignBackend] Function specialize error (%s): %s\n",
                             [raw_name UTF8String], [[ferr localizedDescription] UTF8String]);
            }
        } else {
            fn = [lib newFunctionWithName:raw_name];
        }
        if (!fn) continue;
        MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
        pdesc.computeFunction = fn;
        if (bin_arch && cache_exists) {
            pdesc.binaryArchives = @[bin_arch];
        }
        NSError* perr = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithDescriptor:pdesc
                                                                                options:MTLPipelineOptionNone
                                                                             reflection:nil
                                                                                  error:&perr];
        if (!pso) {
            pso = [device newComputePipelineStateWithFunction:fn error:&err];
        }
        if (pso && bin_arch && !cache_exists) {
            pdesc.binaryArchives = nil;
            if ([bin_arch addComputePipelineFunctionsWithDescriptor:pdesc error:nil]) {
                added_any = true;
            }
        }
        out_psos[i] = pso;
    }
    if (added_any && bin_arch) {
        [bin_arch serializeToURL:cache_url error:nil];
    }
}

struct GlobalMetalContext {
    id<MTLDevice> device = nil;
    id<MTLComputePipelineState> pso_direct = nil;
    id<MTLComputePipelineState> pso_certify = nil;
    id<MTLComputePipelineState> pso_compact_rescue = nil;
    id<MTLComputePipelineState> pso_rescue_simd = nil;
    id<MTLComputePipelineState> pso_rescue_simd_pe = nil;
    id<MTLComputePipelineState> pso_rescue_simd_se = nil;
    id<MTLComputePipelineState> pso_compact_owub = nil;
    id<MTLComputePipelineState> pso_cert_ow_ub = nil;
    id<MTLComputePipelineState> pso_hina_anchor = nil;
    id<MTLComputePipelineState> pso_hina_scan256 = nil;
    id<MTLComputePipelineState> pso_hina_scan256_pe = nil;
    id<MTLComputePipelineState> pso_hina_scan256_se = nil;
    id<MTLComputePipelineState> pso_hina_finalize = nil;
    id<MTLComputePipelineState> pso_hina_finalize_pe = nil;
    id<MTLComputePipelineState> pso_hina_finalize_se = nil;
    id<MTLComputePipelineState> pso_compact_merged = nil;
    id<MTLComputePipelineState> pso_merged_dense = nil;
    id<MTLComputePipelineState> pso_certify_dense = nil;
    id<MTLComputePipelineState> pso_certify_dense_pe = nil;
    id<MTLComputePipelineState> pso_certify_dense_se = nil;
    id<MTLComputePipelineState> pso_compact_rescue_dense = nil;
    id<MTLComputePipelineState> pso_wire_uat = nil;
    id<MTLComputePipelineState> pso_stage1_fwd = nil;
    id<MTLComputePipelineState> pso_merged_stage1_fwd = nil;
    id<MTLComputePipelineState> pso_stage2_rev = nil;
    id<MTLComputePipelineState> pso_stage2_rev_pe = nil;
    id<MTLComputePipelineState> pso_stage2_rev_se = nil;

    std::mutex sec_mtx;
    bool sec_attempted = false;
    id<MTLComputePipelineState> pso_sharded = nil;
    id<MTLComputePipelineState> pso_tgsram = nil;

    static GlobalMetalContext& instance() {
        static GlobalMetalContext g_ctx;
        return g_ctx;
    }

    GlobalMetalContext() {
        @autoreleasepool {
            device = MTLCreateSystemDefaultDevice();
            if (!device) return;

            std::string hdr_path = GPUBIO_STAR_MMP_OPS_HEADER_PATH;
            std::string src = build_msl_primary_source(hdr_path);
            std::vector<id<MTLComputePipelineState>> psos;
            compile_cached_msl_group(device, src,
                                     {@"star_mmp_direct_kernel",
                                      @"star_mmp_certify_contig_kernel",
                                      @"star_mmp_compact_rescue_kernel",
                                      @"star_mmp_rescue_simd_kernel:dyn",
                                      @"star_mmp_compact_merged_kernel",
                                      @"star_mmp_merged_dense_kernel",
                                      @"star_mmp_certify_dense_kernel:dyn",
                                      @"star_mmp_compact_rescue_dense_kernel",
                                      @"star_mmp_wire_uat_kernel",
                                      @"star_mmp_stage1_fwd_kernel",
                                      @"star_mmp_stage2_rev_kernel:dyn",
                                      @"star_mmp_merged_stage1_fwd_kernel",
                                      @"star_mmp_hina_anchor_kernel",
                                      @"star_mmp_hina_scan256_kernel:dyn",
                                      @"star_mmp_hina_finalize_kernel:dyn",
                                      @"star_mmp_compact_owub_kernel",
                                      @"star_mmp_cert_ow_ub_kernel",
                                      @"star_mmp_rescue_simd_kernel:pe",
                                      @"star_mmp_rescue_simd_kernel:se",
                                      @"star_mmp_certify_dense_kernel:pe",
                                      @"star_mmp_certify_dense_kernel:se",
                                      @"star_mmp_hina_scan256_kernel:pe",
                                      @"star_mmp_hina_scan256_kernel:se",
                                      @"star_mmp_hina_finalize_kernel:pe",
                                      @"star_mmp_hina_finalize_kernel:se",
                                      @"star_mmp_stage2_rev_kernel:pe",
                                      @"star_mmp_stage2_rev_kernel:se"},
                                     psos);
            pso_direct               = psos[0];
            pso_certify              = psos[1];
            pso_compact_rescue       = psos[2];
            pso_rescue_simd          = psos[3];
            pso_compact_merged       = psos[4];
            pso_merged_dense         = psos[5];
            pso_certify_dense        = psos[6];
            pso_compact_rescue_dense = psos[7];
            pso_wire_uat             = psos[8];
            pso_stage1_fwd           = psos[9];
            pso_stage2_rev           = psos[10];
            pso_merged_stage1_fwd    = psos[11];
            pso_hina_anchor          = psos[12];
            pso_hina_scan256         = psos[13];
            pso_hina_finalize        = psos[14];
            pso_compact_owub         = psos[15];
            pso_cert_ow_ub           = psos[16];
            pso_rescue_simd_pe       = psos[17];
            pso_rescue_simd_se       = psos[18];
            pso_certify_dense_pe     = psos[19];
            pso_certify_dense_se     = psos[20];
            pso_hina_scan256_pe      = psos[21];
            pso_hina_scan256_se      = psos[22];
            pso_hina_finalize_pe     = psos[23];
            pso_hina_finalize_se     = psos[24];
            pso_stage2_rev_pe        = psos[25];
            pso_stage2_rev_se        = psos[26];
            if (std::getenv("GPUBIO_DIAG_GPU_DETAIL") != nullptr) {
                static const char* kNames[27] = {
                    "direct", "certify", "compact_rescue", "rescue_simd",
                    "compact_merged", "merged_dense", "certify_dense", "compact_rescue_dense",
                    "wire_uat", "stage1_fwd", "stage2_rev", "merged_stage1_fwd",
                    "hina_anchor", "hina_scan256", "hina_finalize", "compact_owub", "cert_ow_ub",
                    "rescue_simd_pe", "rescue_simd_se", "certify_dense_pe", "certify_dense_se",
                    "hina_scan256_pe", "hina_scan256_se", "hina_finalize_pe", "hina_finalize_se",
                    "stage2_rev_pe", "stage2_rev_se"
                };
                for (size_t i = 0; i < 27; ++i) {
                    if (psos[i] != nil) {
                        std::fprintf(stderr, "[PsoDiag] %-22s maxTG=%4lu simdW=%2lu tgMem=%5lu\n",
                                     kNames[i],
                                     (unsigned long)[psos[i] maxTotalThreadsPerThreadgroup],
                                     (unsigned long)[psos[i] threadExecutionWidth],
                                     (unsigned long)[psos[i] staticThreadgroupMemoryLength]);
                    }
                }
            }
        }
    }

    void ensure_secondary_psos() {
        std::lock_guard<std::mutex> lk(sec_mtx);
        if (sec_attempted || !device) return;
        sec_attempted = true;
        @autoreleasepool {
            std::string hdr_path = GPUBIO_STAR_MMP_OPS_HEADER_PATH;
            std::string src = build_msl_secondary_source(hdr_path);
            std::vector<id<MTLComputePipelineState>> psos;
            compile_cached_msl_group(device, src,
                                     {@"star_mmp_sharded_kernel", @"star_mmp_direct_tgsram_kernel"},
                                     psos);
            pso_sharded = psos[0];
            pso_tgsram  = psos[1];
        }
    }
};

struct MetalAlignBackend::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pso_direct = nil;
    id<MTLComputePipelineState> pso_certify = nil;
    id<MTLComputePipelineState> pso_compact_rescue = nil;
    id<MTLComputePipelineState> pso_rescue_simd = nil;
    id<MTLComputePipelineState> pso_rescue_simd_pe = nil;
    id<MTLComputePipelineState> pso_rescue_simd_se = nil;
    id<MTLComputePipelineState> pso_compact_owub = nil;
    id<MTLComputePipelineState> pso_cert_ow_ub = nil;
    id<MTLComputePipelineState> pso_hina_anchor = nil;
    id<MTLComputePipelineState> pso_hina_scan256 = nil;
    id<MTLComputePipelineState> pso_hina_scan256_pe = nil;
    id<MTLComputePipelineState> pso_hina_scan256_se = nil;
    id<MTLComputePipelineState> pso_hina_finalize = nil;
    id<MTLComputePipelineState> pso_hina_finalize_pe = nil;
    id<MTLComputePipelineState> pso_hina_finalize_se = nil;
    id<MTLComputePipelineState> pso_compact_merged = nil;
    id<MTLComputePipelineState> pso_merged_dense = nil;
    id<MTLComputePipelineState> pso_certify_dense = nil;
    id<MTLComputePipelineState> pso_certify_dense_pe = nil;
    id<MTLComputePipelineState> pso_certify_dense_se = nil;
    id<MTLComputePipelineState> pso_compact_rescue_dense = nil;
    id<MTLComputePipelineState> pso_wire_uat = nil;
    id<MTLComputePipelineState> pso_stage1_fwd = nil;
    id<MTLComputePipelineState> pso_merged_stage1_fwd = nil;
    id<MTLComputePipelineState> pso_stage2_rev = nil;
    id<MTLComputePipelineState> pso_stage2_rev_pe = nil;
    id<MTLComputePipelineState> pso_stage2_rev_se = nil;
    id<MTLComputePipelineState> pso_sharded = nil;
    id<MTLComputePipelineState> pso_tgsram = nil;

    MetalOptConfig opt{};
    HostIndexBuffers host_idx{};
    std::vector<uint64_t> host_sai_start_copy;
    std::vector<ops::SjdbEntry> host_sjdb_copy;
    ops::ShardedArrayView host_sa_view{};
    ops::ShardedArrayView host_sai_view{};
    bool index_loaded = false;

    id<MTLBuffer> g1_buf = nil;
    id<MTLBuffer> sai_start_buf = nil;
    id<MTLBuffer> sjdb_buf = nil;
    id<MTLBuffer> prewire_dummy_buf = nil;
    id<MTLCommandBuffer> prewire_cmd = nil;
    std::vector<id<MTLBuffer>> prewire_extra_bufs;
    std::vector<id<MTLBuffer>> sa_bufs;
    std::vector<id<MTLBuffer>> sai_bufs;

    AsyncSlotState slots[MetalAlignBackend::kAsyncSlots];
    id<MTLEvent> gpu_serial_event = nil;
    uint64_t gpu_serial_seq = 0;
    uint32_t micro_batch_size = 32768;
};

void MetalAlignBackend::warmup_async() {
    static std::once_flag s_warm_once;
    std::call_once(s_warm_once, []() {
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        pthread_attr_setstacksize(&attr, 4ULL << 20);
        pthread_create(&th, &attr, [](void*) -> void* {
            @autoreleasepool {
                (void)GlobalMetalContext::instance();
            }
            return nullptr;
        }, nullptr);
        pthread_attr_destroy(&attr);
    });
}

MetalAlignBackend::MetalAlignBackend() : impl_(new Impl()) {
    @autoreleasepool {
        auto& g_ctx = GlobalMetalContext::instance();
        impl_->device             = g_ctx.device;
        impl_->pso_direct         = g_ctx.pso_direct;
        impl_->pso_certify        = g_ctx.pso_certify;
        impl_->pso_compact_rescue = g_ctx.pso_compact_rescue;
        impl_->pso_rescue_simd    = g_ctx.pso_rescue_simd;
        impl_->pso_rescue_simd_pe = g_ctx.pso_rescue_simd_pe;
        impl_->pso_rescue_simd_se = g_ctx.pso_rescue_simd_se;
        impl_->pso_compact_owub   = g_ctx.pso_compact_owub;
        impl_->pso_cert_ow_ub     = g_ctx.pso_cert_ow_ub;
        impl_->pso_hina_anchor    = g_ctx.pso_hina_anchor;
        impl_->pso_hina_scan256   = g_ctx.pso_hina_scan256;
        impl_->pso_hina_scan256_pe = g_ctx.pso_hina_scan256_pe;
        impl_->pso_hina_scan256_se = g_ctx.pso_hina_scan256_se;
        impl_->pso_hina_finalize  = g_ctx.pso_hina_finalize;
        impl_->pso_hina_finalize_pe = g_ctx.pso_hina_finalize_pe;
        impl_->pso_hina_finalize_se = g_ctx.pso_hina_finalize_se;
        impl_->pso_compact_merged = g_ctx.pso_compact_merged;
        impl_->pso_merged_dense         = g_ctx.pso_merged_dense;
        impl_->pso_certify_dense        = g_ctx.pso_certify_dense;
        impl_->pso_certify_dense_pe     = g_ctx.pso_certify_dense_pe;
        impl_->pso_certify_dense_se     = g_ctx.pso_certify_dense_se;
        impl_->pso_compact_rescue_dense = g_ctx.pso_compact_rescue_dense;
        impl_->pso_wire_uat             = g_ctx.pso_wire_uat;
        impl_->pso_stage1_fwd           = g_ctx.pso_stage1_fwd;
        impl_->pso_merged_stage1_fwd    = g_ctx.pso_merged_stage1_fwd;
        impl_->pso_stage2_rev           = g_ctx.pso_stage2_rev;
        impl_->pso_stage2_rev_pe        = g_ctx.pso_stage2_rev_pe;
        impl_->pso_stage2_rev_se        = g_ctx.pso_stage2_rev_se;
        if (impl_->device) {
            impl_->queue = [impl_->device newCommandQueue];
            impl_->gpu_serial_event = [impl_->device newEvent];
        }
    }
}

MetalAlignBackend::~MetalAlignBackend() {
    release();
    delete impl_;
}

void MetalAlignBackend::set_opt_config(const MetalOptConfig& cfg) { impl_->opt = cfg; }
MetalOptConfig MetalAlignBackend::get_opt_config() const { return impl_->opt; }

DeviceCaps MetalAlignBackend::query_caps() const {
    DeviceCaps caps{};
    uint64_t hw_mem = 0;
    size_t len = sizeof(hw_mem);
    sysctlbyname("hw.memsize", &hw_mem, &len, nullptr, 0);
    caps.total_memory_bytes = static_cast<size_t>(hw_mem);

    if (impl_->device) {
        caps.available = (impl_->pso_direct != nil);
        caps.is_unified_memory = [impl_->device hasUnifiedMemory];
        caps.recommended_working_set_bytes = [impl_->device recommendedMaxWorkingSetSize];
        caps.max_single_buffer_bytes = [impl_->device maxBufferLength];
        caps.max_threads_per_threadgroup = static_cast<uint32_t>([impl_->device maxThreadsPerThreadgroup].width);
    }
    return caps;
}

bool MetalAlignBackend::is_gpu_ready() const {
    return impl_->device != nil && impl_->pso_direct != nil;
}

Status MetalAlignBackend::load_index_zero_copy(const HostIndexBuffers& index) {
    if (!index.g1_aligned || !index.sa_aligned || !index.sai_aligned || !index.sai_start_table) {
        return Status::InvalidArgument;
    }
    release();
    impl_->host_idx = index;
    if (index.sai_start_table != nullptr && index.sai_start_count > 0) {
        impl_->host_sai_start_copy.assign(index.sai_start_table, index.sai_start_table + index.sai_start_count);
        impl_->host_idx.sai_start_table = impl_->host_sai_start_copy.data();
    }
    if (index.sjdb_table != nullptr && index.sjdb_count > 0) {
        impl_->host_sjdb_copy.assign(index.sjdb_table, index.sjdb_table + index.sjdb_count);
        impl_->host_idx.sjdb_table = impl_->host_sjdb_copy.data();
    } else {
        impl_->host_sjdb_copy.clear();
        impl_->host_idx.sjdb_table = nullptr;
        impl_->host_idx.sjdb_count = 0;
        impl_->host_idx.meta.sjdb_n = 0;
    }

    const size_t shard_bytes = (index.meta.shard_shift >= 60)
        ? index.sa_aligned_bytes
        : size_t(1ULL << index.meta.shard_shift);
    for (uint32_t i = 0; i < ops::kMaxShards; ++i) {
        size_t off = size_t(i) * shard_bytes;
        impl_->host_sa_view.shards[i] = (off < index.sa_aligned_bytes)
            ? reinterpret_cast<const uint64_t*>(index.sa_aligned + off)
            : reinterpret_cast<const uint64_t*>(index.sa_aligned);
        size_t hdr_off = (i == 0) ? (size_t(index.meta.sai_u64_offset) * sizeof(uint64_t)) : 0ULL;
        impl_->host_sai_view.shards[i] = (off + hdr_off < index.sai_aligned_bytes)
            ? reinterpret_cast<const uint64_t*>(index.sai_aligned + off + hdr_off)
            : reinterpret_cast<const uint64_t*>(index.sai_aligned + hdr_off);
    }
    impl_->index_loaded = true;

    if (!is_gpu_ready()) {
        return Status::FallbackToCpu;
    }

    @autoreleasepool {
        if ((reinterpret_cast<uintptr_t>(index.g1_aligned) % kMacPageSize != 0) ||
            (reinterpret_cast<uintptr_t>(index.sa_aligned) % kMacPageSize != 0) ||
            (reinterpret_cast<uintptr_t>(index.sai_aligned) % kMacPageSize != 0)) {
            return Status::InvalidArgument;
        }

        impl_->g1_buf = [impl_->device newBufferWithBytesNoCopy:const_cast<uint8_t*>(index.g1_aligned)
                                                         length:index.g1_aligned_bytes
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        impl_->sai_start_buf = [impl_->device newBufferWithBytes:index.sai_start_table
                                                          length:index.sai_start_count * sizeof(uint64_t)
                                                         options:MTLResourceStorageModeShared];
        if (!impl_->host_sjdb_copy.empty()) {
            impl_->sjdb_buf = [impl_->device newBufferWithBytes:impl_->host_sjdb_copy.data()
                                                         length:impl_->host_sjdb_copy.size() * sizeof(ops::SjdbEntry)
                                                        options:MTLResourceStorageModeShared];
        } else {
            ops::SjdbEntry dummy{};
            impl_->sjdb_buf = [impl_->device newBufferWithBytes:&dummy
                                                         length:sizeof(ops::SjdbEntry)
                                                        options:MTLResourceStorageModeShared];
        }

        auto map_shards = [&](const uint8_t* base, size_t total_bytes, std::vector<id<MTLBuffer>>& out_vec, size_t max_slots) {
            out_vec.clear();
            for (size_t off = 0; off < total_bytes && out_vec.size() < max_slots; off += shard_bytes) {
                size_t raw_rem = std::min(shard_bytes, total_bytes - off);
                size_t len = ((raw_rem + kMacPageSize - 1) / kMacPageSize) * kMacPageSize;
                id<MTLBuffer> b = [impl_->device newBufferWithBytesNoCopy:const_cast<uint8_t*>(base + off)
                                                                   length:len
                                                                  options:MTLResourceStorageModeShared
                                                              deallocator:nil];
                if (!b) {
                    b = [impl_->device newBufferWithLength:len options:MTLResourceStorageModeShared];
                    if (b) std::memcpy([b contents], base + off, raw_rem);
                }
                if (b) out_vec.push_back(b);
            }
        };

        map_shards(index.sa_aligned, index.sa_aligned_bytes, impl_->sa_bufs, 8);
        map_shards(index.sai_aligned, index.sai_aligned_bytes, impl_->sai_bufs, 2);
    }
    return Status::Ok;
}

void MetalAlignBackend::prewire_slot_buffers(uint32_t slot_id, uint32_t merged_cap,
                                             const void* const* nocopy_ptrs, const size_t* nocopy_bytes, size_t count) {
    if (!is_gpu_ready() || slot_id >= kAsyncSlots) return;
    @autoreleasepool {
        AsyncSlotState& sl = impl_->slots[slot_id];
        sl.ensure_indirect_buffers(impl_->device, merged_cap);
        id<MTLBuffer> ws_list[] = {
            sl.ws_indirect_buf, sl.ws_miss_indirect_buf, sl.ws_rescue_indirect_buf,
            sl.ws_owub_indirect_buf, sl.ws_hina_indirect_buf, sl.ws_active_hina_buf,
            sl.ws_hina_state_buf, sl.ws_active_merged_buf, sl.ws_active_miss_buf,
            sl.ws_active_rev_buf, sl.ws_active_rescue_buf, sl.ws_active_owub_buf
        };
        for (id<MTLBuffer> b : ws_list) {
            if (b != nil) impl_->prewire_extra_bufs.push_back(b);
        }
        for (size_t i = 0; i < count; ++i) {
            if (nocopy_ptrs[i] != nullptr && nocopy_bytes[i] > 0) {
                id<MTLBuffer> b = sl.get_or_pin_nocopy(impl_->device, nocopy_ptrs[i], nocopy_bytes[i]);
                if (b != nil) impl_->prewire_extra_bufs.push_back(b);
            }
        }
    }
}

void MetalAlignBackend::prewire_uat_async() {
    if (!impl_->index_loaded || !is_gpu_ready() || !impl_->pso_wire_uat ||
        !impl_->g1_buf || impl_->sa_bufs.empty() || impl_->sai_bufs.empty() || !impl_->sjdb_buf) {
        return;
    }
    @autoreleasepool {
        if (!impl_->prewire_dummy_buf) {
            impl_->prewire_dummy_buf = [impl_->device newBufferWithLength:256 options:MTLResourceStorageModeShared];
            std::memset([impl_->prewire_dummy_buf contents], 0, 256);
        }
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_wire_uat];
        [enc setBuffer:impl_->g1_buf offset:0 atIndex:0];
        [enc setBuffer:impl_->sa_bufs[0] offset:0 atIndex:1];
        [enc setBuffer:impl_->sai_bufs[0] offset:0 atIndex:2];
        [enc setBuffer:impl_->sjdb_buf offset:0 atIndex:3];
        [enc setBuffer:impl_->prewire_dummy_buf offset:0 atIndex:4];
        for (id<MTLBuffer> b : impl_->prewire_extra_bufs) {
            if (b != nil) {
                [enc useResource:b usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            }
        }
        [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        // Warm up all 12 hot compute PSOs (zero-work early-exit via zeroed prewire_dummy_buf)
        // so Batch-0 (b=1) avoids cold PSO residency/driver initialization stall (~130 ms).
        id<MTLComputePipelineState> warm_psos[] = {
            impl_->pso_stage1_fwd, impl_->pso_stage2_rev, impl_->pso_stage2_rev_pe, impl_->pso_stage2_rev_se, impl_->pso_merged_stage1_fwd,
            impl_->pso_certify_dense, impl_->pso_certify_dense_pe, impl_->pso_certify_dense_se,
            impl_->pso_compact_rescue_dense, impl_->pso_rescue_simd, impl_->pso_rescue_simd_pe, impl_->pso_rescue_simd_se,
            impl_->pso_compact_owub, impl_->pso_cert_ow_ub, impl_->pso_hina_anchor,
            impl_->pso_hina_scan256, impl_->pso_hina_scan256_pe, impl_->pso_hina_scan256_se,
            impl_->pso_hina_finalize, impl_->pso_hina_finalize_pe, impl_->pso_hina_finalize_se,
            impl_->pso_compact_merged
        };
        for (NSUInteger bi = 0; bi < 18; ++bi) {
            [enc setBuffer:impl_->prewire_dummy_buf offset:0 atIndex:bi];
        }
        for (id<MTLComputePipelineState> wp : warm_psos) {
            if (wp != nil) {
                [enc setComputePipelineState:wp];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }
        }
        [enc endEncoding];
        [cmd commit];
        impl_->prewire_cmd = cmd;
    }
}

void MetalAlignBackend::wait_prewire_uat() {
    @autoreleasepool {
        if (impl_->prewire_cmd != nil) {
            [impl_->prewire_cmd waitUntilCompleted];
            impl_->prewire_cmd = nil;
        }
        impl_->prewire_extra_bufs.clear();
    }
}

Status MetalAlignBackend::submit_seeds_batch_async(uint32_t slot_id,
                                                   const ReadBatchView& batch,
                                                   const ops::SeedSearchParams& params,
                                                   SeedBatchOutput& out) {
    if (!impl_->index_loaded || slot_id >= kAsyncSlots) return Status::InvalidArgument;
    if (batch.num_reads == 0) return Status::Ok;
    if (!is_gpu_ready() || impl_->sa_bufs.empty() || impl_->sai_bufs.empty() || !impl_->g1_buf) {
        return Status::FallbackToCpu;
    }

    const bool can_single = (impl_->sa_bufs.size() == 1 && impl_->sai_bufs.size() == 1 &&
                             impl_->opt.use_singlebuf_direct && impl_->host_idx.meta.sa_sparse_d <= 1U);
    if (!can_single || impl_->opt.use_tg_sram) {
        auto& g_ctx = GlobalMetalContext::instance();
        g_ctx.ensure_secondary_psos();
        impl_->pso_sharded = g_ctx.pso_sharded;
        impl_->pso_tgsram  = g_ctx.pso_tgsram;
    }

    AsyncSlotState& sl = impl_->slots[slot_id];
    @autoreleasepool {
        size_t pieces_bytes = size_t(batch.num_reads) * size_t(params.max_seeds_per_read) * sizeof(ops::SeedPiece);
        size_t sum_bytes    = size_t(batch.num_reads) * sizeof(ops::ReadSeedSummary);

        bool in_zc = (batch.seq_aligned_bytes >= batch.seq_flat_bytes + 8) &&
                     (batch.seq_aligned_bytes % kMacPageSize == 0) &&
                     (reinterpret_cast<uintptr_t>(batch.seq_flat) % kMacPageSize == 0) &&
                     (batch.offsets_aligned_bytes >= batch.num_reads * sizeof(uint32_t)) &&
                     (batch.offsets_aligned_bytes % kMacPageSize == 0) &&
                     (reinterpret_cast<uintptr_t>(batch.read_offsets) % kMacPageSize == 0) &&
                     (batch.lengths_aligned_bytes >= batch.num_reads * sizeof(uint32_t)) &&
                     (batch.lengths_aligned_bytes % kMacPageSize == 0) &&
                     (reinterpret_cast<uintptr_t>(batch.read_lengths) % kMacPageSize == 0);

        bool out_zc = (out.pieces_aligned_bytes >= pieces_bytes) &&
                      (out.pieces_aligned_bytes % kMacPageSize == 0) &&
                      (reinterpret_cast<uintptr_t>(out.pieces_flat) % kMacPageSize == 0) &&
                      (out.summaries_aligned_bytes >= sum_bytes) &&
                      (out.summaries_aligned_bytes % kMacPageSize == 0) &&
                      (reinterpret_cast<uintptr_t>(out.summaries) % kMacPageSize == 0);

        const uint32_t m_off_cand = (batch.merged_query_offset > 0) ? batch.merged_query_offset : batch.num_primary_reads;
        const bool split_merged = can_single && !impl_->opt.use_tg_sram && !impl_->opt.use_radix_sort &&
                                  (impl_->pso_compact_merged != nil) &&
                                  (impl_->pso_merged_dense != nil) &&
                                  (impl_->pso_certify_dense != nil) &&
                                  (batch.num_primary_reads > 0) &&
                                  (m_off_cand >= batch.num_primary_reads) &&
                                  (m_off_cand < batch.num_reads) &&
                                  (batch.merged_parents != nullptr);

        bool parents_zc = split_merged &&
                          (batch.parents_aligned_bytes >= batch.num_reads * sizeof(uint32_t)) &&
                          (batch.parents_aligned_bytes % kMacPageSize == 0) &&
                          (reinterpret_cast<uintptr_t>(batch.merged_parents) % kMacPageSize == 0);

        bool do_perm = !split_merged && impl_->opt.use_radix_sort && (batch.num_reads >= 2048);
        sl.ensure_workspace(impl_->device, in_zc ? 0 : batch.seq_flat_bytes,
                            (in_zc && out_zc && !do_perm && (!split_merged || parents_zc)) ? 0 : batch.num_reads,
                            out_zc ? 0 : pieces_bytes);

        id<MTLBuffer> seq_buf = nil;
        id<MTLBuffer> off_buf = nil;
        id<MTLBuffer> len_buf = nil;
        if (in_zc) {
            seq_buf = sl.get_or_pin_nocopy(impl_->device, batch.seq_flat, batch.seq_aligned_bytes);
            off_buf = sl.get_or_pin_nocopy(impl_->device, batch.read_offsets, batch.offsets_aligned_bytes);
            len_buf = sl.get_or_pin_nocopy(impl_->device, batch.read_lengths, batch.lengths_aligned_bytes);
        } else {
            std::memcpy([sl.ws_seq_buf contents], batch.seq_flat, batch.seq_flat_bytes);
            std::memset(static_cast<uint8_t*>([sl.ws_seq_buf contents]) + batch.seq_flat_bytes, 0, 16);
            std::memcpy([sl.ws_off_buf contents], batch.read_offsets, batch.num_reads * sizeof(uint32_t));
            std::memcpy([sl.ws_len_buf contents], batch.read_lengths, batch.num_reads * sizeof(uint32_t));
            seq_buf = sl.ws_seq_buf;
            off_buf = sl.ws_off_buf;
            len_buf = sl.ws_len_buf;
        }

        id<MTLBuffer> parents_buf = nil;
        id<MTLBuffer> ext_perm_buf = nil;
        if (split_merged) {
            if (parents_zc) {
                parents_buf = sl.get_or_pin_nocopy(impl_->device, batch.merged_parents, batch.parents_aligned_bytes);
            } else {
                std::memcpy([sl.ws_perm_buf contents], batch.merged_parents, batch.num_reads * sizeof(uint32_t));
                parents_buf = sl.ws_perm_buf;
            }
            if (batch.read_perm != nullptr &&
                batch.perm_aligned_bytes >= batch.num_primary_reads * sizeof(uint32_t) &&
                (batch.perm_aligned_bytes % kMacPageSize == 0) &&
                (reinterpret_cast<uintptr_t>(batch.read_perm) % kMacPageSize == 0)) {
                ext_perm_buf = sl.get_or_pin_nocopy(impl_->device, batch.read_perm, batch.perm_aligned_bytes);
            }
        }

        sl.active_sort_ms = 0.0;
        if (do_perm) {
            auto st0 = std::chrono::steady_clock::now();
            build_12mer_radix_perm(batch, static_cast<uint32_t*>([sl.ws_perm_buf contents]), sl.keys_scratch);
            auto st1 = std::chrono::steady_clock::now();
            sl.active_sort_ms = std::chrono::duration<double, std::milli>(st1 - st0).count();
        }

        sl.active_pieces_buf = out_zc
            ? sl.get_or_pin_nocopy(impl_->device, out.pieces_flat, out.pieces_aligned_bytes)
            : sl.ws_pieces_buf;

        sl.active_sum_buf = out_zc
            ? sl.get_or_pin_nocopy(impl_->device, out.summaries, out.summaries_aligned_bytes)
            : sl.ws_sum_buf;

        sl.pending_cmds.clear();

        if (split_merged) {
            const uint32_t prim_n     = batch.num_primary_reads;
            const uint32_t merged_off = m_off_cand;
            const uint32_t merged_n   = batch.num_reads - merged_off;
            const uint32_t v64_flag = impl_->opt.use_vec64_compare ? 1U : 0U;

            sl.ensure_indirect_buffers(impl_->device, std::max(prim_n, merged_n));
            uint32_t hdr_init[4] = {0U, 1U, 1U, 0U};
            std::memcpy([sl.ws_indirect_buf contents], hdr_init, sizeof(hdr_init));
            for (int mi = 0; mi < 4; ++mi) {
                std::memcpy(static_cast<uint8_t*>([sl.ws_miss_indirect_buf contents]) + mi * 32, hdr_init, sizeof(hdr_init));
            }
            std::memcpy([sl.ws_rescue_indirect_buf contents], hdr_init, sizeof(hdr_init));
            std::memcpy(static_cast<uint8_t*>([sl.ws_rescue_indirect_buf contents]) + 32, hdr_init, sizeof(hdr_init));
            std::memcpy([sl.ws_owub_indirect_buf contents], hdr_init, sizeof(hdr_init));
            std::memcpy(static_cast<uint8_t*>([sl.ws_owub_indirect_buf contents]) + 32, hdr_init, sizeof(hdr_init));
            for (int hi = 0; hi < 4; ++hi) {
                std::memcpy(static_cast<uint8_t*>([sl.ws_hina_indirect_buf contents]) + hi * 32, hdr_init, sizeof(hdr_init));
            }

            static const bool diag_gpu_pass = (std::getenv("GPUBIO_DIAG_GPU_PASS") != nullptr);
            static const bool diag_gpu_detail = (std::getenv("GPUBIO_DIAG_GPU_DETAIL") != nullptr);
            static const bool disable_serial = (std::getenv("GPUBIO_NO_GPU_SERIAL") != nullptr);
            id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
            uint64_t serial_next = 0;
            if (!diag_gpu_pass && !diag_gpu_detail && !disable_serial && impl_->gpu_serial_event != nil) {
                uint64_t prev_seq = impl_->gpu_serial_seq;
                serial_next = ++impl_->gpu_serial_seq;
                if (prev_seq > 0) {
                    [cmd encodeWaitForEvent:impl_->gpu_serial_event value:prev_seq];
                }
            }
            const bool use_fast4 = (impl_->pso_stage1_fwd != nil && impl_->pso_stage2_rev != nil &&
                                    params.seed_search_lmax == 0U && impl_->host_idx.meta.sa_sparse_d <= 1U);
            const bool prim_is_pe = (prim_n > 0U && batch.read_lengths != nullptr &&
                                     (batch.read_lengths[0] >> 16U) > 0U &&
                                     (batch.read_lengths[0] >> 16U) < (batch.read_lengths[0] & 0xFFFFU));

            // Encoder 1: Zero-Wasted-Work Stage-1 Forward-Only (i_dir==0) + Disjoint-Block Cert -> Compacted Stage-2 Reverse (i_dir==1)!
            {
                const uint32_t p1_perm = (ext_perm_buf != nil) ? 1U : 0U;
                KernelDispatchFlags kf1{0U, prim_n, v64_flag, p1_perm};
                id<MTLComputeCommandEncoder> enc1 = [cmd computeCommandEncoder];
                if (use_fast4) {
                    [enc1 setComputePipelineState:impl_->pso_stage1_fwd];
                    [enc1 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc1 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc1 setBuffer:impl_->sai_start_buf offset:0 atIndex:2];
                    [enc1 setBuffer:impl_->g1_buf offset:0 atIndex:3];
                    [enc1 setBuffer:seq_buf offset:0 atIndex:4];
                    [enc1 setBuffer:off_buf offset:0 atIndex:5];
                    [enc1 setBuffer:len_buf offset:0 atIndex:6];
                    [enc1 setBuffer:sl.active_pieces_buf offset:0 atIndex:7];
                    [enc1 setBuffer:sl.active_sum_buf offset:0 atIndex:8];
                    [enc1 setBytes:&kf1 length:sizeof(KernelDispatchFlags) atIndex:9];
                    [enc1 setBuffer:(ext_perm_buf != nil ? ext_perm_buf : len_buf) offset:0 atIndex:10];
                    [enc1 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:11];
                    [enc1 setBuffer:impl_->sai_bufs[0] offset:0 atIndex:12];
                    [enc1 setBuffer:sl.ws_miss_indirect_buf offset:0 atIndex:13];
                    [enc1 setBuffer:sl.ws_active_miss_buf offset:0 atIndex:14];
                    [enc1 setBuffer:sl.ws_miss_indirect_buf offset:64 atIndex:15];
                    [enc1 setBuffer:sl.ws_active_rev_buf offset:0 atIndex:16];
                    uint32_t tg0 = std::min<uint32_t>(32U, static_cast<uint32_t>([impl_->pso_stage1_fwd maxTotalThreadsPerThreadgroup]));
                    [enc1 dispatchThreads:MTLSizeMake(prim_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg0, 1, 1)];
                    if (diag_gpu_detail) {
                        [enc1 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                        cmd = [impl_->queue commandBuffer]; enc1 = [cmd computeCommandEncoder];
                    } else {
                        [enc1 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }

                    [enc1 setComputePipelineState:(prim_is_pe && impl_->pso_stage2_rev_pe != nil) ? impl_->pso_stage2_rev_pe : impl_->pso_stage2_rev];
                    [enc1 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc1 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc1 setBuffer:impl_->sai_start_buf offset:0 atIndex:2];
                    [enc1 setBuffer:impl_->g1_buf offset:0 atIndex:3];
                    [enc1 setBuffer:seq_buf offset:0 atIndex:4];
                    [enc1 setBuffer:off_buf offset:0 atIndex:5];
                    [enc1 setBuffer:len_buf offset:0 atIndex:6];
                    [enc1 setBuffer:sl.active_pieces_buf offset:0 atIndex:7];
                    [enc1 setBuffer:sl.active_sum_buf offset:0 atIndex:8];
                    [enc1 setBytes:&kf1 length:sizeof(KernelDispatchFlags) atIndex:9];
                    [enc1 setBuffer:sl.ws_miss_indirect_buf offset:64 atIndex:10];
                    [enc1 setBuffer:sl.ws_active_rev_buf offset:0 atIndex:11];
                    [enc1 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:12];
                    [enc1 setBuffer:impl_->sai_bufs[0] offset:0 atIndex:13];
                    [enc1 dispatchThreadgroupsWithIndirectBuffer:sl.ws_miss_indirect_buf
                                            indirectBufferOffset:64
                                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc1 setComputePipelineState:impl_->pso_direct];
                    [enc1 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc1 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc1 setBuffer:impl_->sai_start_buf offset:0 atIndex:2];
                    [enc1 setBuffer:impl_->g1_buf offset:0 atIndex:3];
                    [enc1 setBuffer:seq_buf offset:0 atIndex:4];
                    [enc1 setBuffer:off_buf offset:0 atIndex:5];
                    [enc1 setBuffer:len_buf offset:0 atIndex:6];
                    [enc1 setBuffer:sl.active_pieces_buf offset:0 atIndex:7];
                    [enc1 setBuffer:sl.active_sum_buf offset:0 atIndex:8];
                    [enc1 setBytes:&kf1 length:sizeof(KernelDispatchFlags) atIndex:9];
                    [enc1 setBuffer:(ext_perm_buf != nil ? ext_perm_buf : len_buf) offset:0 atIndex:10];
                    [enc1 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:11];
                    [enc1 setBuffer:impl_->sai_bufs[0] offset:0 atIndex:12];
                    uint32_t tg1 = std::min<uint32_t>(128U, static_cast<uint32_t>([impl_->pso_direct maxTotalThreadsPerThreadgroup]));
                    [enc1 dispatchThreads:MTLSizeMake(prim_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg1, 1, 1)];
                }
                [enc1 endEncoding];
                if (diag_gpu_pass || diag_gpu_detail) {
                    [cmd commit];
                    sl.pending_cmds.push_back(cmd);
                    cmd = [impl_->queue commandBuffer];
                }
            }

            // Encoder 2: Certify primary misses + Stage-3 32-Lane SIMD Rescue + Compact active merged IDs
            {
                KernelDispatchFlags kf2{0U, prim_n, v64_flag, 0U};
                id<MTLComputeCommandEncoder> enc2 = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (use_fast4) {
                    [enc2 setComputePipelineState:(prim_is_pe && impl_->pso_certify_dense_pe != nil) ? impl_->pso_certify_dense_pe : impl_->pso_certify_dense];
                    [enc2 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc2 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc2 setBuffer:impl_->g1_buf offset:0 atIndex:2];
                    [enc2 setBuffer:seq_buf offset:0 atIndex:3];
                    [enc2 setBuffer:off_buf offset:0 atIndex:4];
                    [enc2 setBuffer:len_buf offset:0 atIndex:5];
                    [enc2 setBuffer:sl.active_pieces_buf offset:0 atIndex:6];
                    [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:7];
                    [enc2 setBytes:&kf2 length:sizeof(KernelDispatchFlags) atIndex:8];
                    [enc2 setBuffer:sl.ws_miss_indirect_buf offset:0 atIndex:9];
                    [enc2 setBuffer:sl.ws_active_miss_buf offset:0 atIndex:10];
                    [enc2 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:11];
                    [enc2 setBuffer:impl_->sjdb_buf offset:0 atIndex:12];
                    [enc2 dispatchThreadgroupsWithIndirectBuffer:sl.ws_miss_indirect_buf
                                            indirectBufferOffset:0
                                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc2 setComputePipelineState:impl_->pso_certify];
                    [enc2 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc2 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc2 setBuffer:impl_->g1_buf offset:0 atIndex:2];
                    [enc2 setBuffer:seq_buf offset:0 atIndex:3];
                    [enc2 setBuffer:off_buf offset:0 atIndex:4];
                    [enc2 setBuffer:len_buf offset:0 atIndex:5];
                    [enc2 setBuffer:sl.active_pieces_buf offset:0 atIndex:6];
                    [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:7];
                    [enc2 setBytes:&kf2 length:sizeof(KernelDispatchFlags) atIndex:8];
                    [enc2 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:9];
                    [enc2 setBuffer:impl_->sjdb_buf offset:0 atIndex:10];
                    uint32_t tg2 = std::min<uint32_t>(64U, static_cast<uint32_t>([impl_->pso_certify maxTotalThreadsPerThreadgroup]));
                    [enc2 dispatchThreads:MTLSizeMake(prim_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
                }

                if (impl_->pso_compact_rescue != nil && impl_->pso_rescue_simd != nil) {
                    if (diag_gpu_detail) {
                        [enc2 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                        cmd = [impl_->queue commandBuffer]; enc2 = [cmd computeCommandEncoder];
                    } else {
                        [enc2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    if (use_fast4) {
                        uint64_t prim_hina_lim = 65536ULL;
                        [enc2 setComputePipelineState:impl_->pso_compact_rescue_dense];
                        [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:0];
                        [enc2 setBuffer:sl.ws_miss_indirect_buf offset:0 atIndex:1];
                        [enc2 setBuffer:sl.ws_active_miss_buf offset:0 atIndex:2];
                        [enc2 setBuffer:sl.ws_rescue_indirect_buf offset:0 atIndex:3];
                        [enc2 setBuffer:sl.ws_active_rescue_buf offset:0 atIndex:4];
                        [enc2 setBuffer:sl.ws_hina_indirect_buf offset:0 atIndex:5];
                        [enc2 setBuffer:sl.ws_active_hina_buf offset:0 atIndex:6];
                        [enc2 setBytes:&prim_hina_lim length:sizeof(uint64_t) atIndex:7];
                        [enc2 setBuffer:sl.ws_owub_indirect_buf offset:0 atIndex:8];
                        [enc2 setBuffer:sl.ws_active_owub_buf offset:0 atIndex:9];
                        [enc2 dispatchThreadgroupsWithIndirectBuffer:sl.ws_miss_indirect_buf
                                                indirectBufferOffset:0
                                               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        if (impl_->pso_compact_owub != nil && impl_->pso_cert_ow_ub != nil) {
                            const uint32_t cmp_perm_ow = (ext_perm_buf != nil && batch.perm_aligned_bytes >= batch.num_reads * sizeof(uint32_t)) ? 1U : 0U;
                            KernelDispatchFlags kf_ow{merged_off, merged_n, v64_flag, cmp_perm_ow};
                            [enc2 setComputePipelineState:impl_->pso_compact_owub];
                            [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:0];
                            [enc2 setBuffer:parents_buf offset:0 atIndex:1];
                            [enc2 setBytes:&kf_ow length:sizeof(KernelDispatchFlags) atIndex:2];
                            [enc2 setBuffer:sl.ws_owub_indirect_buf offset:0 atIndex:3];
                            [enc2 setBuffer:sl.ws_active_owub_buf offset:0 atIndex:4];
                            [enc2 setBuffer:(cmp_perm_ow != 0U ? ext_perm_buf : len_buf) offset:0 atIndex:5];
                            uint32_t tg_ow = std::min<uint32_t>(256U, static_cast<uint32_t>([impl_->pso_compact_owub maxTotalThreadsPerThreadgroup]));
                            [enc2 dispatchThreads:MTLSizeMake(merged_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_ow, 1, 1)];
                        }
                    } else {
                        [enc2 setComputePipelineState:impl_->pso_compact_rescue];
                        [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:0];
                        [enc2 setBytes:&kf2 length:sizeof(KernelDispatchFlags) atIndex:1];
                        [enc2 setBuffer:sl.ws_rescue_indirect_buf offset:0 atIndex:2];
                        [enc2 setBuffer:sl.ws_active_rescue_buf offset:0 atIndex:3];
                        [enc2 setBuffer:sl.ws_hina_indirect_buf offset:0 atIndex:4];
                        [enc2 setBuffer:sl.ws_active_hina_buf offset:0 atIndex:5];
                        uint32_t tg_cr = std::min<uint32_t>(256U, static_cast<uint32_t>([impl_->pso_compact_rescue maxTotalThreadsPerThreadgroup]));
                        [enc2 dispatchThreads:MTLSizeMake(prim_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_cr, 1, 1)];
                    }

                    if (diag_gpu_detail) {
                        [enc2 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                        cmd = [impl_->queue commandBuffer]; enc2 = [cmd computeCommandEncoder];
                    } else {
                        [enc2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    const bool has_hina = (impl_->pso_hina_anchor != nil && impl_->pso_hina_scan256 != nil && impl_->pso_hina_finalize != nil);
                    if (has_hina) {
                        [enc2 setComputePipelineState:impl_->pso_hina_anchor];
                        [enc2 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                        [enc2 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                        [enc2 setBuffer:len_buf offset:0 atIndex:2];
                        [enc2 setBuffer:sl.active_pieces_buf offset:0 atIndex:3];
                        [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:4];
                        [enc2 setBuffer:sl.ws_hina_indirect_buf offset:0 atIndex:5];
                        [enc2 setBuffer:sl.ws_active_hina_buf offset:0 atIndex:6];
                        [enc2 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:7];
                        [enc2 setBuffer:impl_->sjdb_buf offset:0 atIndex:8];
                        [enc2 setBuffer:sl.ws_hina_indirect_buf offset:32 atIndex:9];
                        [enc2 setBuffer:sl.ws_hina_state_buf offset:0 atIndex:10];
                        [enc2 dispatchThreadgroupsWithIndirectBuffer:sl.ws_hina_indirect_buf
                                                indirectBufferOffset:0
                                               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }

                    if (diag_gpu_detail) {
                        [enc2 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                        cmd = [impl_->queue commandBuffer]; enc2 = [cmd computeCommandEncoder];
                    }
                    [enc2 setComputePipelineState:(prim_is_pe && impl_->pso_rescue_simd_pe != nil) ? impl_->pso_rescue_simd_pe : impl_->pso_rescue_simd];
                    [enc2 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc2 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc2 setBuffer:impl_->g1_buf offset:0 atIndex:2];
                    [enc2 setBuffer:seq_buf offset:0 atIndex:3];
                    [enc2 setBuffer:off_buf offset:0 atIndex:4];
                    [enc2 setBuffer:len_buf offset:0 atIndex:5];
                    [enc2 setBuffer:sl.active_pieces_buf offset:0 atIndex:6];
                    [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:7];
                    [enc2 setBytes:&kf2 length:sizeof(KernelDispatchFlags) atIndex:8];
                    [enc2 setBuffer:sl.ws_rescue_indirect_buf offset:0 atIndex:9];
                    [enc2 setBuffer:sl.ws_active_rescue_buf offset:0 atIndex:10];
                    [enc2 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:11];
                    [enc2 setBuffer:impl_->sjdb_buf offset:0 atIndex:12];
                    [enc2 dispatchThreadgroupsWithIndirectBuffer:sl.ws_rescue_indirect_buf
                                            indirectBufferOffset:0
                                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (use_fast4 && impl_->pso_compact_owub != nil && impl_->pso_cert_ow_ub != nil) {
                        if (diag_gpu_detail) {
                            [enc2 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                            cmd = [impl_->queue commandBuffer]; enc2 = [cmd computeCommandEncoder];
                        }
                        [enc2 setComputePipelineState:impl_->pso_cert_ow_ub];
                        [enc2 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                        [enc2 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                        [enc2 setBuffer:impl_->g1_buf offset:0 atIndex:2];
                        [enc2 setBuffer:seq_buf offset:0 atIndex:3];
                        [enc2 setBuffer:off_buf offset:0 atIndex:4];
                        [enc2 setBuffer:len_buf offset:0 atIndex:5];
                        [enc2 setBuffer:sl.active_pieces_buf offset:0 atIndex:6];
                        [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:7];
                        [enc2 setBuffer:sl.ws_owub_indirect_buf offset:0 atIndex:8];
                        [enc2 setBuffer:sl.ws_active_owub_buf offset:0 atIndex:9];
                        [enc2 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:10];
                        [enc2 setBuffer:impl_->sjdb_buf offset:0 atIndex:11];
                        [enc2 dispatchThreadgroupsWithIndirectBuffer:sl.ws_owub_indirect_buf
                                                indirectBufferOffset:0
                                               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }

                    if (has_hina) {

                        if (diag_gpu_detail) {
                            [enc2 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                            cmd = [impl_->queue commandBuffer]; enc2 = [cmd computeCommandEncoder];
                        } else {
                            id<MTLResource> hina_res[2] = { sl.ws_hina_indirect_buf, sl.ws_hina_state_buf };
                            [enc2 memoryBarrierWithResources:hina_res count:2];
                        }
                        [enc2 setComputePipelineState:(prim_is_pe && impl_->pso_hina_scan256_pe != nil) ? impl_->pso_hina_scan256_pe : impl_->pso_hina_scan256];
                        [enc2 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                        [enc2 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                        [enc2 setBuffer:len_buf offset:0 atIndex:2];
                        [enc2 setBuffer:sl.active_pieces_buf offset:0 atIndex:3];
                        [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:4];
                        [enc2 setBuffer:sl.ws_hina_indirect_buf offset:32 atIndex:5];
                        [enc2 setBuffer:sl.ws_hina_state_buf offset:0 atIndex:6];
                        [enc2 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:7];
                        [enc2 setBuffer:impl_->sjdb_buf offset:0 atIndex:8];
                        [enc2 dispatchThreadgroupsWithIndirectBuffer:sl.ws_hina_indirect_buf
                                                indirectBufferOffset:32
                                               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (diag_gpu_detail) {
                            [enc2 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                            cmd = [impl_->queue commandBuffer]; enc2 = [cmd computeCommandEncoder];
                        } else {
                            id<MTLResource> hina_res[1] = { sl.ws_hina_state_buf };
                            [enc2 memoryBarrierWithResources:hina_res count:1];
                        }
                        [enc2 setComputePipelineState:(prim_is_pe && impl_->pso_hina_finalize_pe != nil) ? impl_->pso_hina_finalize_pe : impl_->pso_hina_finalize];
                        [enc2 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                        [enc2 setBuffer:impl_->g1_buf offset:0 atIndex:1];
                        [enc2 setBuffer:seq_buf offset:0 atIndex:2];
                        [enc2 setBuffer:off_buf offset:0 atIndex:3];
                        [enc2 setBuffer:len_buf offset:0 atIndex:4];
                        [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:5];
                        [enc2 setBytes:&kf2 length:sizeof(KernelDispatchFlags) atIndex:6];
                        [enc2 setBuffer:sl.ws_hina_indirect_buf offset:32 atIndex:7];
                        [enc2 setBuffer:sl.ws_hina_state_buf offset:0 atIndex:8];
                        [enc2 setBuffer:impl_->sjdb_buf offset:0 atIndex:9];
                        [enc2 dispatchThreadgroupsWithIndirectBuffer:sl.ws_hina_indirect_buf
                                                indirectBufferOffset:32
                                               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }

                }

                if (diag_gpu_detail) {
                    [enc2 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                    cmd = [impl_->queue commandBuffer]; enc2 = [cmd computeCommandEncoder];
                } else {
                    [enc2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                const uint32_t cmp_perm = (ext_perm_buf != nil && batch.perm_aligned_bytes >= batch.num_reads * sizeof(uint32_t)) ? 1U : 0U;
                KernelDispatchFlags kf_cmp{merged_off, merged_n, v64_flag, cmp_perm};
                [enc2 setComputePipelineState:impl_->pso_compact_merged];
                [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:0];
                [enc2 setBuffer:parents_buf offset:0 atIndex:1];
                [enc2 setBytes:&kf_cmp length:sizeof(KernelDispatchFlags) atIndex:2];
                [enc2 setBuffer:sl.ws_indirect_buf offset:0 atIndex:3];
                [enc2 setBuffer:sl.ws_active_merged_buf offset:0 atIndex:4];
                [enc2 setBuffer:(cmp_perm != 0U ? ext_perm_buf : len_buf) offset:0 atIndex:5];
                uint32_t tg_cmp = std::min<uint32_t>(256U, static_cast<uint32_t>([impl_->pso_compact_merged maxTotalThreadsPerThreadgroup]));
                [enc2 dispatchThreads:MTLSizeMake(merged_n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_cmp, 1, 1)];
                [enc2 endEncoding];
                if (diag_gpu_pass || diag_gpu_detail) {
                    [cmd commit];
                    sl.pending_cmds.push_back(cmd);
                    cmd = [impl_->queue commandBuffer];
                }
            }

            // Encoder 3: Hardware-Indirect 100%-Dense Active Merged Two-Stage Forward-Only -> Stage-2 Rev -> Dense Certify -> Rescue
            {
                KernelDispatchFlags kf3{0U, merged_n, v64_flag, 0U};
                const bool use_m_stage1 = use_fast4 && (impl_->pso_merged_stage1_fwd != nil);
                id<MTLBuffer> m_cert_hdr = use_m_stage1 ? sl.ws_miss_indirect_buf : sl.ws_indirect_buf;
                NSUInteger    m_cert_off = use_m_stage1 ? 32 : 0;
                id<MTLBuffer> m_cert_ids = use_m_stage1 ? sl.ws_active_miss_buf : sl.ws_active_merged_buf;
                id<MTLComputeCommandEncoder> enc3 = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (use_m_stage1) {
                    [enc3 setComputePipelineState:impl_->pso_merged_stage1_fwd];
                    [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc3 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc3 setBuffer:impl_->sai_start_buf offset:0 atIndex:2];
                    [enc3 setBuffer:impl_->g1_buf offset:0 atIndex:3];
                    [enc3 setBuffer:seq_buf offset:0 atIndex:4];
                    [enc3 setBuffer:off_buf offset:0 atIndex:5];
                    [enc3 setBuffer:len_buf offset:0 atIndex:6];
                    [enc3 setBuffer:sl.active_pieces_buf offset:0 atIndex:7];
                    [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:8];
                    [enc3 setBytes:&kf3 length:sizeof(KernelDispatchFlags) atIndex:9];
                    [enc3 setBuffer:sl.ws_indirect_buf offset:0 atIndex:10];
                    [enc3 setBuffer:sl.ws_active_merged_buf offset:0 atIndex:11];
                    [enc3 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:12];
                    [enc3 setBuffer:impl_->sai_bufs[0] offset:0 atIndex:13];
                    [enc3 setBuffer:sl.ws_miss_indirect_buf offset:32 atIndex:14];
                    [enc3 setBuffer:sl.ws_active_miss_buf offset:0 atIndex:15];
                    [enc3 setBuffer:sl.ws_miss_indirect_buf offset:96 atIndex:16];
                    [enc3 setBuffer:sl.ws_active_rev_buf offset:0 atIndex:17];
                    [enc3 dispatchThreadgroupsWithIndirectBuffer:sl.ws_indirect_buf
                                            indirectBufferOffset:0
                                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (diag_gpu_detail) {
                        [enc3 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                        cmd = [impl_->queue commandBuffer]; enc3 = [cmd computeCommandEncoder];
                    } else {
                        [enc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }

                    [enc3 setComputePipelineState:(impl_->pso_stage2_rev_se != nil) ? impl_->pso_stage2_rev_se : impl_->pso_stage2_rev];
                    [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc3 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc3 setBuffer:impl_->sai_start_buf offset:0 atIndex:2];
                    [enc3 setBuffer:impl_->g1_buf offset:0 atIndex:3];
                    [enc3 setBuffer:seq_buf offset:0 atIndex:4];
                    [enc3 setBuffer:off_buf offset:0 atIndex:5];
                    [enc3 setBuffer:len_buf offset:0 atIndex:6];
                    [enc3 setBuffer:sl.active_pieces_buf offset:0 atIndex:7];
                    [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:8];
                    [enc3 setBytes:&kf3 length:sizeof(KernelDispatchFlags) atIndex:9];
                    [enc3 setBuffer:sl.ws_miss_indirect_buf offset:96 atIndex:10];
                    [enc3 setBuffer:sl.ws_active_rev_buf offset:0 atIndex:11];
                    [enc3 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:12];
                    [enc3 setBuffer:impl_->sai_bufs[0] offset:0 atIndex:13];
                    [enc3 dispatchThreadgroupsWithIndirectBuffer:sl.ws_miss_indirect_buf
                                            indirectBufferOffset:96
                                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc3 setComputePipelineState:impl_->pso_merged_dense];
                    [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc3 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc3 setBuffer:impl_->sai_start_buf offset:0 atIndex:2];
                    [enc3 setBuffer:impl_->g1_buf offset:0 atIndex:3];
                    [enc3 setBuffer:seq_buf offset:0 atIndex:4];
                    [enc3 setBuffer:off_buf offset:0 atIndex:5];
                    [enc3 setBuffer:len_buf offset:0 atIndex:6];
                    [enc3 setBuffer:sl.active_pieces_buf offset:0 atIndex:7];
                    [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:8];
                    [enc3 setBytes:&kf3 length:sizeof(KernelDispatchFlags) atIndex:9];
                    [enc3 setBuffer:sl.ws_indirect_buf offset:0 atIndex:10];
                    [enc3 setBuffer:sl.ws_active_merged_buf offset:0 atIndex:11];
                    [enc3 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:12];
                    [enc3 setBuffer:impl_->sai_bufs[0] offset:0 atIndex:13];
                    [enc3 dispatchThreadgroupsWithIndirectBuffer:sl.ws_indirect_buf
                                            indirectBufferOffset:0
                                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }

                if (diag_gpu_detail) {
                    [enc3 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                    cmd = [impl_->queue commandBuffer]; enc3 = [cmd computeCommandEncoder];
                } else {
                    [enc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                [enc3 setComputePipelineState:(impl_->pso_certify_dense_se != nil) ? impl_->pso_certify_dense_se : impl_->pso_certify_dense];
                [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                [enc3 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                [enc3 setBuffer:impl_->g1_buf offset:0 atIndex:2];
                [enc3 setBuffer:seq_buf offset:0 atIndex:3];
                [enc3 setBuffer:off_buf offset:0 atIndex:4];
                [enc3 setBuffer:len_buf offset:0 atIndex:5];
                [enc3 setBuffer:sl.active_pieces_buf offset:0 atIndex:6];
                [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:7];
                [enc3 setBytes:&kf3 length:sizeof(KernelDispatchFlags) atIndex:8];
                [enc3 setBuffer:m_cert_hdr offset:m_cert_off atIndex:9];
                [enc3 setBuffer:m_cert_ids offset:0 atIndex:10];
                [enc3 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:11];
                [enc3 setBuffer:impl_->sjdb_buf offset:0 atIndex:12];
                [enc3 dispatchThreadgroupsWithIndirectBuffer:m_cert_hdr
                                        indirectBufferOffset:m_cert_off
                                       threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (impl_->pso_compact_rescue_dense != nil && impl_->pso_rescue_simd != nil) {
                    if (diag_gpu_detail) {
                        [enc3 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                        cmd = [impl_->queue commandBuffer]; enc3 = [cmd computeCommandEncoder];
                    } else {
                        [enc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    uint64_t merged_hina_lim = 65536ULL | (1ULL << 63ULL);
                    [enc3 setComputePipelineState:impl_->pso_compact_rescue_dense];
                    [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:0];
                    [enc3 setBuffer:m_cert_hdr offset:m_cert_off atIndex:1];
                    [enc3 setBuffer:m_cert_ids offset:0 atIndex:2];
                    [enc3 setBuffer:sl.ws_rescue_indirect_buf offset:32 atIndex:3];
                    [enc3 setBuffer:sl.ws_active_rescue_buf offset:0 atIndex:4];
                    [enc3 setBuffer:sl.ws_hina_indirect_buf offset:64 atIndex:5];
                    [enc3 setBuffer:sl.ws_active_hina_buf offset:0 atIndex:6];
                    [enc3 setBytes:&merged_hina_lim length:sizeof(uint64_t) atIndex:7];
                    [enc3 setBuffer:sl.ws_owub_indirect_buf offset:32 atIndex:8];
                    [enc3 setBuffer:sl.ws_active_owub_buf offset:0 atIndex:9];
                    [enc3 dispatchThreadgroupsWithIndirectBuffer:m_cert_hdr
                                            indirectBufferOffset:m_cert_off
                                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (diag_gpu_detail) {
                        [enc3 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                        cmd = [impl_->queue commandBuffer]; enc3 = [cmd computeCommandEncoder];
                    } else {
                        [enc3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    const bool has_hina3 = (impl_->pso_hina_anchor != nil && impl_->pso_hina_scan256 != nil && impl_->pso_hina_finalize != nil);
                    if (has_hina3) {
                        [enc3 setComputePipelineState:impl_->pso_hina_anchor];
                        [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                        [enc3 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                        [enc3 setBuffer:len_buf offset:0 atIndex:2];
                        [enc3 setBuffer:sl.active_pieces_buf offset:0 atIndex:3];
                        [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:4];
                        [enc3 setBuffer:sl.ws_hina_indirect_buf offset:64 atIndex:5];
                        [enc3 setBuffer:sl.ws_active_hina_buf offset:0 atIndex:6];
                        [enc3 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:7];
                        [enc3 setBuffer:impl_->sjdb_buf offset:0 atIndex:8];
                        [enc3 setBuffer:sl.ws_hina_indirect_buf offset:96 atIndex:9];
                        [enc3 setBuffer:sl.ws_hina_state_buf offset:0 atIndex:10];
                        [enc3 dispatchThreadgroupsWithIndirectBuffer:sl.ws_hina_indirect_buf
                                                indirectBufferOffset:64
                                               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }

                    if (diag_gpu_detail) {
                        [enc3 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                        cmd = [impl_->queue commandBuffer]; enc3 = [cmd computeCommandEncoder];
                    }
                    [enc3 setComputePipelineState:(impl_->pso_rescue_simd_se != nil) ? impl_->pso_rescue_simd_se : impl_->pso_rescue_simd];
                    [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc3 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc3 setBuffer:impl_->g1_buf offset:0 atIndex:2];
                    [enc3 setBuffer:seq_buf offset:0 atIndex:3];
                    [enc3 setBuffer:off_buf offset:0 atIndex:4];
                    [enc3 setBuffer:len_buf offset:0 atIndex:5];
                    [enc3 setBuffer:sl.active_pieces_buf offset:0 atIndex:6];
                    [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:7];
                    [enc3 setBytes:&kf3 length:sizeof(KernelDispatchFlags) atIndex:8];
                    [enc3 setBuffer:sl.ws_rescue_indirect_buf offset:32 atIndex:9];
                    [enc3 setBuffer:sl.ws_active_rescue_buf offset:0 atIndex:10];
                    [enc3 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:11];
                    [enc3 setBuffer:impl_->sjdb_buf offset:0 atIndex:12];
                    [enc3 dispatchThreadgroupsWithIndirectBuffer:sl.ws_rescue_indirect_buf
                                            indirectBufferOffset:32
                                           threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    if (impl_->pso_cert_ow_ub != nil) {
                        [enc3 setComputePipelineState:impl_->pso_cert_ow_ub];
                        [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                        [enc3 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                        [enc3 setBuffer:impl_->g1_buf offset:0 atIndex:2];
                        [enc3 setBuffer:seq_buf offset:0 atIndex:3];
                        [enc3 setBuffer:off_buf offset:0 atIndex:4];
                        [enc3 setBuffer:len_buf offset:0 atIndex:5];
                        [enc3 setBuffer:sl.active_pieces_buf offset:0 atIndex:6];
                        [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:7];
                        [enc3 setBuffer:sl.ws_owub_indirect_buf offset:32 atIndex:8];
                        [enc3 setBuffer:sl.ws_active_owub_buf offset:0 atIndex:9];
                        [enc3 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:10];
                        [enc3 setBuffer:impl_->sjdb_buf offset:0 atIndex:11];
                        [enc3 dispatchThreadgroupsWithIndirectBuffer:sl.ws_owub_indirect_buf
                                                indirectBufferOffset:32
                                               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }

                    if (has_hina3) {

                        if (diag_gpu_detail) {
                            [enc3 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                            cmd = [impl_->queue commandBuffer]; enc3 = [cmd computeCommandEncoder];
                        } else {
                            id<MTLResource> hina_res[2] = { sl.ws_hina_indirect_buf, sl.ws_hina_state_buf };
                            [enc3 memoryBarrierWithResources:hina_res count:2];
                        }
                        [enc3 setComputePipelineState:(impl_->pso_hina_scan256_se != nil) ? impl_->pso_hina_scan256_se : impl_->pso_hina_scan256];
                        [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                        [enc3 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                        [enc3 setBuffer:len_buf offset:0 atIndex:2];
                        [enc3 setBuffer:sl.active_pieces_buf offset:0 atIndex:3];
                        [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:4];
                        [enc3 setBuffer:sl.ws_hina_indirect_buf offset:96 atIndex:5];
                        [enc3 setBuffer:sl.ws_hina_state_buf offset:0 atIndex:6];
                        [enc3 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:7];
                        [enc3 setBuffer:impl_->sjdb_buf offset:0 atIndex:8];
                        [enc3 dispatchThreadgroupsWithIndirectBuffer:sl.ws_hina_indirect_buf
                                                indirectBufferOffset:96
                                               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (diag_gpu_detail) {
                            [enc3 endEncoding]; [cmd commit]; sl.pending_cmds.push_back(cmd);
                            cmd = [impl_->queue commandBuffer]; enc3 = [cmd computeCommandEncoder];
                        } else {
                            id<MTLResource> hina_res[1] = { sl.ws_hina_state_buf };
                            [enc3 memoryBarrierWithResources:hina_res count:1];
                        }
                        [enc3 setComputePipelineState:(impl_->pso_hina_finalize_se != nil) ? impl_->pso_hina_finalize_se : impl_->pso_hina_finalize];
                        [enc3 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                        [enc3 setBuffer:impl_->g1_buf offset:0 atIndex:1];
                        [enc3 setBuffer:seq_buf offset:0 atIndex:2];
                        [enc3 setBuffer:off_buf offset:0 atIndex:3];
                        [enc3 setBuffer:len_buf offset:0 atIndex:4];
                        [enc3 setBuffer:sl.active_sum_buf offset:0 atIndex:5];
                        [enc3 setBytes:&kf3 length:sizeof(KernelDispatchFlags) atIndex:6];
                        [enc3 setBuffer:sl.ws_hina_indirect_buf offset:96 atIndex:7];
                        [enc3 setBuffer:sl.ws_hina_state_buf offset:0 atIndex:8];
                        [enc3 setBuffer:impl_->sjdb_buf offset:0 atIndex:9];
                        [enc3 dispatchThreadgroupsWithIndirectBuffer:sl.ws_hina_indirect_buf
                                                indirectBufferOffset:96
                                               threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                }
                [enc3 endEncoding];
            }

            if (serial_next > 0 && impl_->gpu_serial_event != nil) {
                [cmd encodeSignalEvent:impl_->gpu_serial_event value:serial_next];
            }
            [cmd commit];
            sl.pending_cmds.push_back(cmd);
        } else {
            id<MTLComputePipelineState> pso = impl_->pso_sharded;
            bool need_pass2_certify = false;
            uint32_t tg_target = 64U;
            if (can_single) {
                if (impl_->opt.use_tg_sram && impl_->pso_tgsram != nil) {
                    pso = impl_->pso_tgsram;
                    tg_target = 64U;
                } else {
                    pso = impl_->pso_direct;
                    need_pass2_certify = (impl_->pso_certify != nil);
                    tg_target = 128U;
                }
            }
            if (!pso) return Status::FallbackToCpu;

            const uint32_t eff_micro_batch = can_single
                ? impl_->micro_batch_size
                : std::min<uint32_t>(impl_->micro_batch_size, 8192U);
            uint32_t offset = 0;
            while (offset < batch.num_reads) {
                uint32_t count = std::min(eff_micro_batch, batch.num_reads - offset);
                KernelDispatchFlags kflags{
                    offset,
                    count,
                    impl_->opt.use_vec64_compare ? 1U : 0U,
                    do_perm ? 1U : 0U
                };

                id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

                [enc setComputePipelineState:pso];
                [enc setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                [enc setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                [enc setBuffer:impl_->sai_start_buf offset:0 atIndex:2];
                [enc setBuffer:impl_->g1_buf offset:0 atIndex:3];
                [enc setBuffer:seq_buf offset:0 atIndex:4];
                [enc setBuffer:off_buf offset:0 atIndex:5];
                [enc setBuffer:len_buf offset:0 atIndex:6];
                [enc setBuffer:sl.active_pieces_buf offset:0 atIndex:7];
                [enc setBuffer:sl.active_sum_buf offset:0 atIndex:8];
                [enc setBytes:&kflags length:sizeof(KernelDispatchFlags) atIndex:9];
                [enc setBuffer:(do_perm ? sl.ws_perm_buf : len_buf) offset:0 atIndex:10];

                if (can_single) {
                    [enc setBuffer:impl_->sa_bufs[0] offset:0 atIndex:11];
                    [enc setBuffer:impl_->sai_bufs[0] offset:0 atIndex:12];
                    if (pso == impl_->pso_tgsram) {
                        [enc setBuffer:impl_->sjdb_buf offset:0 atIndex:13];
                    }
                } else {
                    for (uint32_t s = 0; s < 8; ++s) {
                        id<MTLBuffer> sb = (s < impl_->sa_bufs.size()) ? impl_->sa_bufs[s] : impl_->sa_bufs[0];
                        [enc setBuffer:sb offset:0 atIndex:11 + s];
                    }
                    for (uint32_t s = 0; s < 2; ++s) {
                        id<MTLBuffer> sib = (s < impl_->sai_bufs.size()) ? impl_->sai_bufs[s] : impl_->sai_bufs[0];
                        [enc setBuffer:sib offset:0 atIndex:19 + s];
                    }
                    [enc setBuffer:impl_->sjdb_buf offset:0 atIndex:21];
                }

                uint32_t tg = std::min<uint32_t>(tg_target, static_cast<uint32_t>([pso maxTotalThreadsPerThreadgroup]));
                [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                [enc endEncoding];

                if (need_pass2_certify) {
                    id<MTLComputeCommandEncoder> enc2 = [cmd computeCommandEncoder];
                    [enc2 setComputePipelineState:impl_->pso_certify];
                    [enc2 setBytes:&impl_->host_idx.meta length:sizeof(ops::IndexMeta) atIndex:0];
                    [enc2 setBytes:&params length:sizeof(ops::SeedSearchParams) atIndex:1];
                    [enc2 setBuffer:impl_->g1_buf offset:0 atIndex:2];
                    [enc2 setBuffer:seq_buf offset:0 atIndex:3];
                    [enc2 setBuffer:off_buf offset:0 atIndex:4];
                    [enc2 setBuffer:len_buf offset:0 atIndex:5];
                    [enc2 setBuffer:sl.active_pieces_buf offset:0 atIndex:6];
                    [enc2 setBuffer:sl.active_sum_buf offset:0 atIndex:7];
                    [enc2 setBytes:&kflags length:sizeof(KernelDispatchFlags) atIndex:8];
                    [enc2 setBuffer:impl_->sa_bufs[0] offset:0 atIndex:9];
                    [enc2 setBuffer:impl_->sjdb_buf offset:0 atIndex:10];

                    uint32_t tg2 = std::min<uint32_t>(64U, static_cast<uint32_t>([impl_->pso_certify maxTotalThreadsPerThreadgroup]));
                    [enc2 dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg2, 1, 1)];
                    [enc2 endEncoding];
                }

                [cmd commit];
                sl.pending_cmds.push_back(cmd);
                offset += count;
            }
        }

        sl.active_num_reads     = batch.num_reads;
        sl.active_max_seeds     = params.max_seeds_per_read;
        sl.active_caller_out_zc = out_zc;
        sl.in_flight            = true;
    }
    return Status::Ok;
}

Status MetalAlignBackend::wait_async_slot(uint32_t slot_id, SeedBatchOutput& out) {
    if (slot_id >= kAsyncSlots) return Status::InvalidArgument;
    AsyncSlotState& sl = impl_->slots[slot_id];
    if (!sl.in_flight) return Status::Ok;

    static const bool diag_gpu_pass = (std::getenv("GPUBIO_DIAG_GPU_PASS") != nullptr);
    static const bool diag_gpu_detail = (std::getenv("GPUBIO_DIAG_GPU_DETAIL") != nullptr);
    static double s_pass_ms[3] = {0.0, 0.0, 0.0};
    static double s_det_ms[24] = {0.0};
    static uint64_t s_det_cnt[12] = {0};
    static uint64_t s_pass_batches = 0;
    static uint64_t s_det_batches = 0;
    static std::once_flag s_pass_atexit;
    if (diag_gpu_pass || diag_gpu_detail) {
        std::call_once(s_pass_atexit, []() {
            std::atexit([]() {
                if (diag_gpu_pass) {
                    std::fprintf(stderr, "[GpuPassDiag] batches=%llu | enc1_direct=%.2fms enc2_cert_res_cmp=%.2fms enc3_merged_dense=%.2fms total=%.2fms\n",
                                 (unsigned long long)s_pass_batches, s_pass_ms[0], s_pass_ms[1], s_pass_ms[2],
                                 s_pass_ms[0] + s_pass_ms[1] + s_pass_ms[2]);
                }
                if (diag_gpu_detail) {
                    double tot = 0.0;
                    for (int i = 0; i < 18; ++i) tot += s_det_ms[i];
                    std::fprintf(stderr, "[GpuDetailDiag] batches=%llu total=%.2fms | p_s1=%.1f p_s2=%.1f p_cert=%.1f p_cres=%.1f p_ha=%.1f p_res=%.1f p_owub=%.1f p_hs=%.1f p_hf=%.1f cmp_m=%.1f | m_s1=%.1f m_s2=%.1f m_cert=%.1f m_cres=%.1f m_ha=%.1f m_res=%.1f m_hs=%.1f m_hf=%.1f\n",
                                 (unsigned long long)s_det_batches, tot,
                                 s_det_ms[0], s_det_ms[1], s_det_ms[2], s_det_ms[3], s_det_ms[4],
                                 s_det_ms[5], s_det_ms[6], s_det_ms[7], s_det_ms[8], s_det_ms[9],
                                 s_det_ms[10], s_det_ms[11], s_det_ms[12], s_det_ms[13], s_det_ms[14],
                                 s_det_ms[15], s_det_ms[16], s_det_ms[17]);
                    std::fprintf(stderr, "[GpuDetailCnt] p_miss=%llu p_rev=%llu p_res=%llu p_owub=%llu p_ha=%llu p_hs=%llu | m_act=%llu m_miss=%llu m_rev=%llu m_res=%llu m_ha=%llu m_hs=%llu\n",
                                 (unsigned long long)s_det_cnt[0], (unsigned long long)s_det_cnt[1], (unsigned long long)s_det_cnt[2],
                                 (unsigned long long)s_det_cnt[3], (unsigned long long)s_det_cnt[4], (unsigned long long)s_det_cnt[5],
                                 (unsigned long long)s_det_cnt[6], (unsigned long long)s_det_cnt[7], (unsigned long long)s_det_cnt[8],
                                 (unsigned long long)s_det_cnt[9], (unsigned long long)s_det_cnt[10], (unsigned long long)s_det_cnt[11]);
                }
            });
        });
    }
    double gpu_ms_total = 0.0;
    bool gpu_ok = true;
    @autoreleasepool {
        size_t cmd_idx = 0;
        for (id<MTLCommandBuffer> cmd : sl.pending_cmds) {
            [cmd waitUntilCompleted];
            if ([cmd status] != MTLCommandBufferStatusCompleted) {
                if ([cmd error] != nil) {
                    static int s_err_n = 0;
                    if (s_err_n++ < 2) {
                        std::fprintf(stderr, "[MetalAlignBackend] GPU CommandBuffer error: %s\n",
                                     [[[cmd error] localizedDescription] UTF8String]);
                    }
                }
                gpu_ok = false;
            } else {
                double step_ms = ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1000.0;
                static const bool diag_batch_cmd = (std::getenv("GPUBIO_DIAG_BATCH") != nullptr);
                if (diag_batch_cmd) {
                    static uint32_t s_cmd_b = 0;
                    if (s_cmd_b < 6) {
                        double k0 = [cmd kernelStartTime], k1 = [cmd kernelEndTime], g0 = [cmd GPUStartTime], g1 = [cmd GPUEndTime];
                        std::fprintf(stderr, "[CmdDiag] b=%u slot=%u kMs=%.2f qMs=%.2f gMs=%.2f k0=%.3f g0=%.3f\n",
                                     s_cmd_b + 1, slot_id, (k1 - k0) * 1000.0, (g0 - k1) * 1000.0, (g1 - g0) * 1000.0, k0, g0);
                    }
                    ++s_cmd_b;
                }
                gpu_ms_total += step_ms;
                if (diag_gpu_pass && cmd_idx < 3) s_pass_ms[cmd_idx] += step_ms;
                if (diag_gpu_detail && cmd_idx < 24) s_det_ms[cmd_idx] += step_ms;
                if (step_ms > 80.0 && impl_->micro_batch_size > 4096) {
                    impl_->micro_batch_size /= 2;
                } else if (step_ms > 0.0 && step_ms < 12.0 && impl_->micro_batch_size < 65536) {
                    impl_->micro_batch_size *= 2;
                }
            }
            ++cmd_idx;
        }
        if (diag_gpu_pass && cmd_idx == 3) ++s_pass_batches;
        if (diag_gpu_detail && cmd_idx >= 11) {
            ++s_det_batches;
            auto rd_cnt = [](id<MTLBuffer> b, size_t off) -> uint32_t {
                if (b == nil) return 0U;
                const uint32_t* p = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>([b contents]) + off);
                return p[3];
            };
            s_det_cnt[0]  += rd_cnt(sl.ws_miss_indirect_buf, 0);
            s_det_cnt[1]  += rd_cnt(sl.ws_miss_indirect_buf, 64);
            s_det_cnt[2]  += rd_cnt(sl.ws_rescue_indirect_buf, 0);
            s_det_cnt[3]  += rd_cnt(sl.ws_owub_indirect_buf, 0);
            s_det_cnt[4]  += rd_cnt(sl.ws_hina_indirect_buf, 0);
            s_det_cnt[5]  += rd_cnt(sl.ws_hina_indirect_buf, 32);
            s_det_cnt[6]  += rd_cnt(sl.ws_indirect_buf, 0);
            s_det_cnt[7]  += rd_cnt(sl.ws_miss_indirect_buf, 32);
            s_det_cnt[8]  += rd_cnt(sl.ws_miss_indirect_buf, 96);
            s_det_cnt[9]  += rd_cnt(sl.ws_rescue_indirect_buf, 32);
            s_det_cnt[10] += rd_cnt(sl.ws_hina_indirect_buf, 64);
            s_det_cnt[11] += rd_cnt(sl.ws_hina_indirect_buf, 96);
        }
        sl.pending_cmds.clear();
        sl.in_flight = false;

        if (!gpu_ok) return Status::DeviceError;

        if (!sl.active_caller_out_zc) {
            const auto* ws_sums = static_cast<const ops::ReadSeedSummary*>([sl.active_sum_buf contents]);
            const auto* ws_pcs  = static_cast<const ops::SeedPiece*>([sl.active_pieces_buf contents]);
            std::memcpy(out.summaries, ws_sums, sl.active_num_reads * sizeof(ops::ReadSeedSummary));
            for (uint32_t r = 0; r < sl.active_num_reads; ++r) {
                uint32_t np = ws_sums[r].n_p;
                if (np > 0) {
                    std::memcpy(out.pieces_flat + size_t(r) * sl.active_max_seeds,
                                ws_pcs + size_t(r) * sl.active_max_seeds,
                                size_t(np) * sizeof(ops::SeedPiece));
                }
            }
        }
        sl.active_sum_buf = nil;
        sl.active_pieces_buf = nil;
    }

    out.used_metal_gpu = true;
    out.last_gpu_ms    = gpu_ms_total;
    out.last_sort_ms   = sl.active_sort_ms;
    return Status::Ok;
}

Status MetalAlignBackend::search_seeds_batch(const ReadBatchView& batch,
                                             const ops::SeedSearchParams& params,
                                             SeedBatchOutput& out,
                                             bool allow_cpu_fallback) {
    if (!impl_->index_loaded) return Status::InvalidArgument;
    if (batch.num_reads == 0) return Status::Ok;

    Status st = submit_seeds_batch_async(0, batch, params, out);
    if (st == Status::Ok) {
        st = wait_async_slot(0, out);
        if (st == Status::Ok) return Status::Ok;
    }

    if (!allow_cpu_fallback) return Status::FallbackToCpu;
    out.used_metal_gpu = false;

    std::vector<uint64_t> cpu_seq_aligned((batch.seq_flat_bytes + 24) / 8, 0ULL);
    std::memcpy(cpu_seq_aligned.data(), batch.seq_flat, batch.seq_flat_bytes);
    const auto* seq_base = reinterpret_cast<const uint8_t*>(cpu_seq_aligned.data());
    const bool use_v64   = impl_->opt.use_vec64_compare;
    const ops::SjdbEntry* sj_ptr = impl_->host_idx.sjdb_table;

    const uint32_t m_off_cpu = (batch.merged_query_offset > 0) ? batch.merged_query_offset : batch.num_primary_reads;
    const bool split_m = (batch.num_primary_reads > 0 && m_off_cpu >= batch.num_primary_reads && m_off_cpu < batch.num_reads && batch.merged_parents != nullptr);
    const uint32_t prim_n = split_m ? batch.num_primary_reads : batch.num_reads;

    #pragma omp parallel for schedule(dynamic, 64)
    for (uint32_t r = 0; r < prim_n; ++r) {
        ops::SeedPiece* seed_out = out.pieces_flat + uint64_t(r) * uint64_t(params.max_seeds_per_read);
        ops::ReadSeedSummary sum{};
        ops::map_one_read_seeds_op(
            impl_->host_idx.meta, params, impl_->host_idx.g1_aligned,
            impl_->host_sa_view, impl_->host_sai_view, impl_->host_idx.sai_start_table,
            seq_base, batch.read_offsets[r], batch.read_lengths[r], seed_out, sum, use_v64, sj_ptr);
        out.summaries[r] = sum;
    }

    if (split_m) {
        #pragma omp parallel for schedule(dynamic, 64)
        for (uint32_t q = m_off_cpu; q < batch.num_reads; ++q) {
            uint32_t p_info    = batch.merged_parents[q];
            uint32_t parent_r  = p_info & 0xFFFFU;
            uint32_t m_len_exp = (p_info >> 16U) & 0x1FFFU;
            bool     can_skip  = (p_info >> 31U) != 0U;
            if (can_skip) {
                const ops::ReadSeedSummary& p_sum = out.summaries[parent_r];
                uint32_t tot_mm = uint32_t(p_sum.fast_mm_left) + uint32_t(p_sum.fast_mm_right);
                bool inner_clean = ((p_sum.fast_clip_r0 | p_sum.fast_clip_l1) == 0U) && ((p_sum.fast_pad2 & 2U) == 0U) && (p_sum.fast_t_span == m_len_exp);
                bool no_chim_p = ((p_sum.fast_pad2 & 1U) != 0U);
                bool tail_ok   = ((p_sum.fast_clip_l0 | p_sum.fast_clip_r1) == 0U) && ((p_sum.fast_pad2 & 4U) != 0U) && (tot_mm <= 3U);
                bool mm_skip_ok = (tot_mm == 0U || tail_ok || (no_chim_p && tot_mm <= 3U));
                bool skip_c = (p_sum.fast_ok == 1U) && inner_clean && mm_skip_ok;
                bool sj_compat = (p_sum.fast_sj_id0 == p_sum.fast_sj_id1 && p_sum.fast_sj2_id0 == p_sum.fast_sj2_id1);
                if (!sj_compat && p_sum.fast_ok == 2U && inner_clean && m_len_exp >= uint32_t(p_sum.fast_len_right) && (uint32_t(p_sum.fast_len_left) + uint32_t(p_sum.fast_len_right)) >= m_len_exp) {
                    uint32_t ov_beg = m_len_exp - uint32_t(p_sum.fast_len_right);
                    uint32_t ov_len = uint32_t(p_sum.fast_len_left) + uint32_t(p_sum.fast_len_right) - m_len_exp;
                    bool m0_out = (p_sum.fast_sj_id0 == ops::kNoSjId) || (uint32_t(p_sum.fast_sj_split0) + 12U < ov_beg && (p_sum.fast_sj2_id0 == ops::kNoSjId || uint32_t(p_sum.fast_sj2_split0) + 12U < ov_beg));
                    bool m1_out = (p_sum.fast_sj_id1 == ops::kNoSjId) || (uint32_t(p_sum.fast_sj_split1) > ov_len + 12U && (p_sum.fast_sj2_id1 == ops::kNoSjId || uint32_t(p_sum.fast_sj2_split1) > ov_len + 12U));
                    sj_compat = (m0_out && m1_out);
                }
                bool skip_s = (p_sum.fast_ok == 2U) && inner_clean && sj_compat && mm_skip_ok;
                if (skip_c || skip_s) {
                    ops::ReadSeedSummary m_sum{};
                    m_sum.fast_g_left = p_sum.fast_g_left;
                    m_sum.fast_g_right = p_sum.fast_g_left;
                    m_sum.fast_len_left = static_cast<uint16_t>(m_len_exp);
                    m_sum.fast_ok = 3U;
                    m_sum.fast_str = p_sum.fast_str;
                    m_sum.fast_sj_id0 = ops::kNoSjId;
                    m_sum.fast_sj_id1 = ops::kNoSjId;
                    m_sum.fast_sj2_id0 = ops::kNoSjId;
                    m_sum.fast_sj2_id1 = ops::kNoSjId;
                    m_sum.fast_t_span = m_len_exp;
                    out.summaries[q] = m_sum;
                    continue;
                }
            }
            ops::SeedPiece* seed_out = out.pieces_flat + uint64_t(q) * uint64_t(params.max_seeds_per_read);
            ops::ReadSeedSummary sum{};
            ops::map_one_read_seeds_op(
                impl_->host_idx.meta, params, impl_->host_idx.g1_aligned,
                impl_->host_sa_view, impl_->host_sai_view, impl_->host_idx.sai_start_table,
                seq_base, batch.read_offsets[q], batch.read_lengths[q], seed_out, sum, use_v64, sj_ptr);
            out.summaries[q] = sum;
        }
    }
    return Status::Ok;
}

void MetalAlignBackend::release() {
    @autoreleasepool {
        for (uint32_t i = 0; i < kAsyncSlots; ++i) {
            impl_->slots[i].pending_cmds.clear();
            impl_->slots[i].nocopy_cache.clear();
            impl_->slots[i].active_sum_buf = nil;
            impl_->slots[i].active_pieces_buf = nil;
            impl_->slots[i].in_flight = false;
        }
        if (impl_->prewire_cmd != nil) {
            [impl_->prewire_cmd waitUntilCompleted];
            impl_->prewire_cmd = nil;
        }
        impl_->prewire_extra_bufs.clear();
        impl_->prewire_dummy_buf = nil;
        impl_->g1_buf = nil;
        impl_->sai_start_buf = nil;
        impl_->sjdb_buf = nil;
        impl_->sa_bufs.clear();
        impl_->sai_bufs.clear();
        impl_->index_loaded = false;
    }
}

} // namespace gpubio
