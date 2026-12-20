#pragma once

// =============================================================================
// Shared CUDA / AMD HIP Kernels for STAR 2.7.11b MMP Seed-Search,
// Tier-2 Contig+SJDB + Tier-3 Novel Splice Certification, and Merged Compaction.
//
// Templated on SaView so Tier 1 (DirectArrayView) and Tier 2 (HybridSaArrayView)
// share 100% identical kernel logic with zero duplication.
// =============================================================================

#include "cuda_hip_compat.cuh"
#include "star_mmp_ops_gpu.cuh"

namespace gpubio {
namespace cuda_hip {
namespace kernels {

using namespace gpubio::ops;

struct KernelDispatchFlags {
    gb_u32 batch_read_offset;
    gb_u32 batch_read_count;
    gb_u32 use_vec64;
    gb_u32 use_perm;
};

// Pass 1: High-occupancy MMP seed search on primary reads [0 .. batch_read_count)
template <typename SaView, bool kSparseD1 = false>
GPUBIO_GLOBAL void star_mmp_direct_kernel(
    IndexMeta meta,
    SeedSearchParams params,
    const gb_u64* __restrict__ sai_start_table,
    const gb_u8* __restrict__ g1_base,
    const gb_u8* __restrict__ seq_flat,
    const gb_u32* __restrict__ read_offsets,
    const gb_u32* __restrict__ read_lengths,
    SeedPiece* __restrict__ pieces_flat,
    ReadSeedSummary* __restrict__ summaries,
    KernelDispatchFlags kflags,
    const gb_u32* __restrict__ read_perm,
    SaView sa_view,
    const gb_u64* __restrict__ sai_base)
{
    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kflags.batch_read_count) return;

    gb_u32 raw_idx = kflags.batch_read_offset + tid;
    gb_u32 r_idx   = (kflags.use_perm != 0U) ? read_perm[raw_idx] : raw_idx;

    DirectArrayView sai_view{sai_base + meta.sai_u64_offset};
    SeedPiece* seed_out = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

    ReadSeedSummary sum;
    map_one_read_seeds_ex_t<SaView, DirectArrayView, kSparseD1, false>(
        meta, params, g1_base, sa_view, sai_view, sai_start_table,
        seq_flat, gb_u64(read_offsets[r_idx]), read_lengths[r_idx],
        (kflags.use_vec64 != 0U), seed_out, sum, false, nullptr);
    summaries[r_idx] = sum;
}

// Pass 2: Tier-2 Contig + Annotated SJDB + Tier-3 Novel GT/AG|CT/AC Verifier
// Compacts Tier-2M candidate read IDs (fast_pad == 12 || fast_pad == 14) for dedicated Pass 2B!
template <typename SaView>
GPUBIO_GLOBAL void star_mmp_certify_contig_kernel(
    IndexMeta meta,
    SeedSearchParams params,
    const gb_u8* __restrict__ g1_base,
    const gb_u8* __restrict__ seq_flat,
    const gb_u32* __restrict__ read_offsets,
    const gb_u32* __restrict__ read_lengths,
    const SeedPiece* __restrict__ pieces_flat,
    ReadSeedSummary* __restrict__ summaries,
    KernelDispatchFlags kflags,
    SaView sa_view,
    const SjdbEntry* __restrict__ sj_table,
    gb_u32* __restrict__ mm_cand_ids,
    gb_u32* __restrict__ mm_cand_cnt,
    gb_u32* __restrict__ rescue_ids,
    gb_u32* __restrict__ rescue_cnt)
{
    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kflags.batch_read_count) return;

    gb_u32 r_idx = kflags.batch_read_offset + tid;
    ReadSeedSummary sum = summaries[r_idx];
    if (sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U || sum.fast_ok != 0U) return;

    gb_u32 l_packed = read_lengths[r_idx];
    gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0     = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;

    const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
    try_certify_fast_contig_t(
        meta, sa_view, g1_base, (meta.sjdb_n > 0U ? sj_table : nullptr),
        seq_flat, gb_u64(read_offsets[r_idx]),
        l_read, l_m0, (kflags.use_vec64 != 0U), seed_in, sum, params);
    if (sum.fast_ok != 0U && (params.cert_flags & 128U) != 0U &&
        l_m0 < l_read && l_read < 301U && sum.fast_t_span > l_read) {
        sum.fast_ok = 0U;
        sum.fast_pad = 7U;
        sum.fast_t_span = 0U;
        sum.fast_g_left = 0ULL;
        sum.fast_g_right = 0ULL;
    }
    if (sum.fast_ok != 0U) {
        summaries[r_idx] = sum;
    } else {
        gb_u32 fp = sum.fast_pad;
        if (fp != 0U || sum.fast_t_span != 0U) {
            summaries[r_idx].fast_pad = fp;
            if (sum.fast_t_span != 0U) {
                summaries[r_idx].fast_g_left  = sum.fast_g_left;
                summaries[r_idx].fast_g_right = sum.fast_g_right;
                summaries[r_idx].fast_t_span  = sum.fast_t_span;
            }
        }
        // Strike 51B + SE hit-rate: Compact high-repeat / outside-window reads (fp==2|13;
        // single-end reads also fp==14, mirroring the Pass-3R merged-SE selection) for 32-lane warp rescue.
        // Primary SE reads with large outside windows were previously dropped at fp=14 without rescue.
        const bool se_read = (l_m0 >= l_read);
        if (rescue_ids != nullptr && rescue_cnt != nullptr &&
            (fp == 2U || fp == 13U || (fp == 14U && se_read))) {
            const gb_u64 na_lim = (fp == 14U || (fp == 13U && se_read)) ? 24576ULL : 4096ULL;
            if (sum.n_a > 0ULL && sum.n_a <= na_lim) {
                gb_u32 dst = gpubio_atomic_add_u32(rescue_cnt, 1U);
                rescue_ids[dst] = r_idx;
            } else if (sum.n_a > na_lim) {
                summaries[r_idx].fast_pad = (fp == 14U) ? 28U : ((fp == 13U) ? 27U : 16U);
            }
        }
    }
}

// Pass 2B-prep (Strike 63A): Post-Pass-2R universal compaction of ALL uncertified PE reads
// (captures RescueRej 17..26 + fp 0/2/3/4/5/6/7/8/9/10/11/12/13/14/15 into Pass 2B!)
GPUBIO_GLOBAL void star_mmp_compact_mm_cands_kernel(
    const gb_u32* __restrict__ read_lengths,
    const ReadSeedSummary* __restrict__ summaries,
    KernelDispatchFlags kflags,
    gb_u32* __restrict__ mm_cand_ids,
    gb_u32* __restrict__ mm_cand_cnt)
{
    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kflags.batch_read_count) return;
    gb_u32 r_idx = kflags.batch_read_offset + tid;
    ReadSeedSummary sum = summaries[r_idx];
    if (sum.fast_ok != 0U || sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U ||
        sum.n_a == 0ULL || sum.n_a > 45000ULL) return;
    gb_u32 l_packed = read_lengths[r_idx];
    gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0     = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 >= l_read) return;
    gb_u32 dst = gpubio_atomic_add_u32(mm_cand_cnt, 1U);
    mm_cand_ids[dst] = r_idx;
}

// Pass 2B (Strike 11): Block-Cooperative Shared-Memory GPU Multi-Window Certifier
// 1 block (32 threads) = 1 candidate read -> ZERO CUDA local-memory spills, 32x parallel SA resolution,
// 24x parallel G1 window verification + Kadane dominance check! Portable across CUDA & AMD ROCm HIP.
// Strike 180C (Route A2): Optimal sm_89 balance (6 diags, 6 SJs, 24 cands) -> mm_prim <= 7.9KB smem + 162 regs (12 warps/SM, +50% occ), mm_mrg <= 5.9KB smem (16 warps/SM)
static constexpr gb_u32 kMaxWinSj = 6U;
static constexpr gb_u32 kMaxWinDiag = 6U;
struct SmWinAcc {
    gb_u64 anc_g;
    int    win_min_off;
    int    win_max_off;
    int    g_c_off[2][kMaxWinDiag];
    gb_u32 sj_id[2][kMaxWinSj];
    gb_u32 sj_pk[2][kMaxWinSj]; // sp(10) | (rmin(10)<<10) | (rmax(10)<<20)
    gb_u8  g_rmin[2][kMaxWinDiag];
    gb_u8  g_rmax[2][kMaxWinDiag];
    gb_u8  str;
    gb_u8  g_cnt[2];
    gb_u8  sj_cnt[2];
    gb_u8  has_edge_sj[2];
    gb_u8  conflict;
    gb_u8  has_any[2];

    GPUBIO_DEVICE inline gb_u64 get_win_min() const { return gb_u64((long long)anc_g + (long long)win_min_off); }
    GPUBIO_DEVICE inline gb_u64 get_win_max() const { return gb_u64((long long)anc_g + (long long)win_max_off); }
    GPUBIO_DEVICE inline void   set_win_min(gb_u64 v) { win_min_off = (int)((long long)v - (long long)anc_g); }
    GPUBIO_DEVICE inline void   set_win_max(gb_u64 v) { win_max_off = (int)((long long)v - (long long)anc_g); }
    GPUBIO_DEVICE inline gb_u64 get_gc(int m, gb_u32 d) const { return gb_u64((long long)anc_g + (long long)g_c_off[m][d]); }
    GPUBIO_DEVICE inline void   set_gc(int m, gb_u32 d, gb_u64 v) { g_c_off[m][d] = (int)((long long)v - (long long)anc_g); }
    GPUBIO_DEVICE inline gb_u16 get_sj_sp(int m, gb_u32 s) const { return gb_u16(sj_pk[m][s] & 0x3FFU); }
    GPUBIO_DEVICE inline gb_u16 get_sj_rmin(int m, gb_u32 s) const { return gb_u16((sj_pk[m][s] >> 10U) & 0x3FFU); }
    GPUBIO_DEVICE inline gb_u16 get_sj_rmax(int m, gb_u32 s) const { return gb_u16((sj_pk[m][s] >> 20U) & 0x3FFU); }
    GPUBIO_DEVICE inline void   set_sj_pk(int m, gb_u32 s, gb_u16 sp, gb_u16 rmin, gb_u16 rmax) {
        sj_pk[m][s] = (gb_u32(sp) & 0x3FFU) | ((gb_u32(rmin) & 0x3FFU) << 10U) | ((gb_u32(rmax) & 0x3FFU) << 20U);
    }
};

struct SmHit {
    gb_u64 g_loc;
    gb_u64 pg;
    gb_u64 a_start;
    gb_u32 isj;
    gb_u16 loc_r;
    gb_u16 sj1;
    gb_u16 plen;
    gb_u8  valid;
    gb_u8  is_gen;
    gb_u8  pst;
    gb_u8  pfrag;
    gb_u8  sj_mot;
    gb_u8  sh_l;
    gb_u8  sh_r;
    gb_u8  bad_fatal;
    gb_u8  is_anc;
};

struct SmLaneRes {
    FastMultimapLocus loc;
    int   score_val;
    gb_u8 state; // 0=single-mate, 1=valid clean locus, 2=conservative Kadane UB, 3=uncertain/bail
    gb_u8 fail_reason;
    gb_u8 loc2_idx; // 0xFFU = none, 0..3 = index into s_loc2
};

__device__ unsigned long long g_mm_prof[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
__device__ gb_u32 g_mm_prof_en = 0U;

// Strike 180: 32-byte compact MmMateCand (int32 offsets relative to w.anc_g) cuts 48 registers/thread in mm_prim
struct MmMateCand {
    int    raw_sc;
    int    g0_off, g1_off, g2_off;
    gb_u32 i1, i2;
    gb_u16 sp1, sp2;
    gb_u8  tp, mm, cl, cr;
    GPUBIO_DEVICE inline gb_u64 get_g0(gb_u64 anc) const { return gb_u64((long long)anc + (long long)g0_off); }
    GPUBIO_DEVICE inline gb_u64 get_g1(gb_u64 anc) const { return (tp >= 1U) ? gb_u64((long long)anc + (long long)g1_off) : 0ULL; }
    GPUBIO_DEVICE inline gb_u64 get_g2(gb_u64 anc) const { return (tp >= 2U) ? gb_u64((long long)anc + (long long)g2_off) : 0ULL; }
    GPUBIO_DEVICE inline gb_u64 get_beg(gb_u64 anc) const { return get_g0(anc) + gb_u64(cl); }
    GPUBIO_DEVICE inline gb_u64 get_end(gb_u64 anc, gb_u32 m_len) const {
        if (tp == 0U) return get_g0(anc) + gb_u64(m_len - cr);
        if (tp == 1U) return get_g1(anc) + gb_u64(m_len - sp1 - cr);
        return get_g2(anc) + gb_u64(m_len - sp2 - cr);
    }
};

GPUBIO_DEVICE GPUBIO_FORCEINLINE gb_u32 sj_range_lower_bound(
    gb_u64 jS_min,
    gb_u64 jS_max,
    const SjdbEntry* __restrict__ sj_table,
    gb_u32 sjdb_n,
    gb_u32 sjdb_overhang)
{
    if (sj_table == nullptr || sjdb_n == 0U || jS_max < gb_u64(sjdb_overhang)) return sjdb_n;
    gb_u64 td_min = (jS_min > gb_u64(sjdb_overhang)) ? (jS_min - gb_u64(sjdb_overhang)) : 0ULL;
    gb_u64 td_max = jS_max - gb_u64(sjdb_overhang);
    gb_u32 lo = 0U, hi = sjdb_n;
    while (lo < hi) {
        gb_u32 mid = lo + ((hi - lo) >> 1);
        if (sj_table[mid].d_start < td_min) lo = mid + 1U;
        else hi = mid;
    }
    return (lo < sjdb_n && sj_table[lo].d_start <= td_max) ? lo : sjdb_n;
}

GPUBIO_DEVICE GPUBIO_FORCEINLINE bool is_sj_annotated_from(
    gb_u32 ann_lo,
    gb_u64 jS,
    gb_u64 jE,
    const SjdbEntry* __restrict__ sj_table,
    gb_u32 sjdb_n,
    gb_u32 sjdb_overhang)
{
    if (ann_lo >= sjdb_n || jS < gb_u64(sjdb_overhang)) return false;
    gb_u64 td = jS - gb_u64(sjdb_overhang);
    gb_u64 ta = jE + 1ULL;
    for (gb_u32 idx = ann_lo; idx < sjdb_n; ++idx) {
        gb_u64 md = sj_table[idx].d_start;
        if (md > td) break;
        if (md == td && sj_table[idx].a_start == ta) return true;
    }
    return false;
}

GPUBIO_DEVICE GPUBIO_FORCEINLINE gb_u8 eval_mm_prim_od_unspliced(
    const SmWinAcc& w,
    int m,
    const gb_u8* __restrict__ G,
    const gb_u8* __restrict__ seq_flat,
    gb_u64 read_off,
    const gb_u8* r_sm,
    bool use_sm_seq,
    gb_u32 w_str,
    gb_u32 l_read,
    gb_u32 len_L,
    gb_u32 len_R,
    gb_u32 r_moff,
    gb_u32 m_len,
    gb_u64 sj_lim,
    gb_u64 mg0,
    gb_u64 L_beg_c,
    gb_u64 L_end_c,
    gb_u64 R_beg_c,
    gb_u64 R_end_c,
    gb_u8 b_mm_m,
    gb_u8 b_cl_m,
    gb_u8 b_cr_m,
    gb_u8 b_mm_o,
    gb_u8 b_cl_o,
    gb_u8 b_cr_o,
    bool indel_imp,
    bool emit_tie2,
    gb_u64 q_g0,
    bool q_hs1,
    gb_u64 q_acc,
    bool q_hs2,
    gb_u64 q_ex2,
    bool other_mate_complete,
    bool o_span_exact,
    gb_u64 min_o_beg,
    gb_u64 max_o_end,
    int pair_best_sc,
    const MmMateCand (&mc)[2][3],
    const gb_u8 (&mc_n)[2],
    const SjdbEntry* __restrict__ sj_table,
    gb_u32 sjdb_n,
    gb_u32 sjdb_overhang,
    int rt_mm_range = 1)
{
    auto r_base = [&](gb_u32 pos) -> gb_u8 {
        if (use_sm_seq) return r_sm[pos];
        const gb_u8* rs_fb = seq_flat + read_off;
        return (w_str == 0U) ? rs_fb[pos] : complement_base(rs_fb[l_read - 1U - pos]);
    };
    auto kad_range_od = [&](gb_u32 r_moff_s, gb_u64 dg, gb_u32 j_beg, gb_u32 j_end) -> int {
        int cur = 0, bst = 0;
        for (gb_u32 jj = j_beg; jj < j_end; ++jj) {
            gb_u8 rv = r_base(r_moff_s + jj);
            gb_u8 gv = G[dg + jj];
            int d = ((rv | gv) >= 4U || rv == gv) ? 1 : -1;
            cur += d;
            if (cur < 0) cur = 0;
            if (cur > bst) bst = cur;
        }
        return bst;
    };
    auto gpen_exact = [](gb_u64 gl) -> int {
        int g = -int(ceilf(log2f(float(gl > 0ULL ? gl : 1ULL)) * -0.25f - 0.5f));
        return (g < 0) ? 0 : g;
    };
    gb_u8 m0_dp[256];
    gb_u8 m0_dp_state = 0U;
    const gb_u64 gLen_w = (R_end_c > L_beg_c) ? (R_end_c - L_beg_c) : 1ULL;
    const int gpen_w = gpen_exact(gLen_w);
    const int o_sl = (other_mate_complete && w.g_cnt[1 - m] == 1U && mc_n[1 - m] == 1U)
                   ? 0
                   : ((w.g_cnt[1 - m] > 1U || w.sj_cnt[1 - m] > 0U)
                      ? (int(b_cl_o) + int(b_cr_o) + 2 * int(b_mm_o)) : 0);
    const int lim_sc = int(m_len) - int(b_cl_m) - int(b_cr_m) - 2 * int(b_mm_m);
    const bool no_clip_m = ((b_cl_m | b_cr_m) == 0U);
    const bool clean0_m  = (no_clip_m && b_mm_m == 0U);
    const bool use_m0_dp = (m_len <= 255U);
    gb_u32 mg0_ann_lo = 0xFFFFFFFFU;

    for (gb_u8 di = 0U; di < w.g_cnt[m]; ++di) {
        gb_u64 od = w.get_gc(m, di);
        bool is_tie2_unspl = emit_tie2 && !q_hs1 && (od == q_g0) && (od != mg0);
        bool on_ex = (od == mg0) ||
                     (emit_tie2 && ((od == q_g0) || (q_hs1 && (od == q_acc)) || (q_hs2 && (od == q_ex2))));
        if (on_ex && !is_tie2_unspl) continue;
        if (b_mm_m > 6U || od + gb_u64(m_len) > sj_lim) return 17U;
        gb_u64 dd = (od > mg0) ? (od - mg0) : (mg0 - od);
        if (!indel_imp && dd <= 20ULL) return 18U;
        if ((b_cl_m >= 3U && kad_range_od(r_moff, od, 0U, (gb_u32(b_cl_m) + 8U < m_len ? gb_u32(b_cl_m) + 8U : m_len)) >= 4) ||
            (b_cr_m >= 3U && kad_range_od(r_moff, od, (m_len > gb_u32(b_cr_m) + 8U ? m_len - gb_u32(b_cr_m) - 8U : 0U), m_len) >= 4)) {
            return 19U;
        }
        gb_u64 od_end_m = od + gb_u64(m_len);
        gb_u64 gl_od = gLen_w;
        if (m == 0) {
            gb_u64 nb = (od < R_beg_c) ? od : R_beg_c;
            gb_u64 ne = (od_end_m > R_end_c) ? od_end_m : R_end_c;
            gl_od = (ne > nb) ? (ne - nb) : 1ULL;
        } else {
            gb_u64 nb = (L_beg_c < od) ? L_beg_c : od;
            gb_u64 ne = (L_end_c > od_end_m) ? L_end_c : od_end_m;
            gl_od = (ne > nb) ? (ne - nb) : 1ULL;
        }
        int gpen_od  = gpen_exact(gl_od);
        int gpen_sav = (gpen_w > gpen_od) ? (gpen_w - gpen_od) : 0;
        gb_u64 gl_od_lb = (gl_od > gb_u64(len_L + len_R)) ? (gl_od - gb_u64(len_L + len_R)) : 1ULL;
        int gpen_od_lb  = gpen_exact(gl_od_lb);
        int gpen_inc_lb = (gpen_od_lb > gpen_w) ? (gpen_od_lb - gpen_w) : 0;
        int best_sp = 0, best_od = 0;
        bool od_in_mc_paired = false;
        if (other_mate_complete && (w.g_cnt[1 - m] == 1U || ((b_cl_o | b_cr_o) == 0U && b_mm_o == 0U))) {
            for (gb_u8 ci = 0U; ci < mc_n[m]; ++ci) {
                if (mc[m][ci].tp == 0U && mc[m][ci].get_g0(w.anc_g) == od) {
                    bool all_ok = true;
                    for (gb_u8 io = 0U; io < mc_n[1 - m]; ++io) {
                        const MmMateCand& om = mc[1 - m][io];
                        const MmMateCand& c0p = (m == 0) ? mc[m][ci] : om;
                        const MmMateCand& c1p = (m == 0) ? om : mc[m][ci];
                        const gb_u64 c0p_b = c0p.get_beg(w.anc_g), c0p_e = c0p.get_end(w.anc_g, len_L);
                        const gb_u64 c1p_b = c1p.get_beg(w.anc_g), c1p_e = c1p.get_end(w.anc_g, len_R);
                        bool geom_ok = !(c0p_b > c1p_b + gb_u64(c0p.cl) || c0p_e > c1p_e + gb_u64(c1p.cr) || c1p_e <= c0p_b);
                        bool geom_imp_io = (pair_best_sc > int(len_L + len_R) - 20 && int(m_len) + 2 < pair_best_sc) &&
                                           (c0p_b > c1p_e + 120ULL || c1p_b > c0p_e + 500500ULL);
                        if (!geom_ok && !geom_imp_io) { all_ok = false; break; }
                    }
                    if (all_ok) od_in_mc_paired = true;
                    break;
                }
            }
        }
        bool od_geom_imp = false;
        if (!od_in_mc_paired && o_span_exact && min_o_beg <= max_o_end &&
            pair_best_sc > int(len_L + len_R) - 20 && int(m_len) + 2 < pair_best_sc) {
            od_geom_imp = (m == 0)
                        ? (od > max_o_end + 120ULL || min_o_beg > od_end_m + 500500ULL)
                        : (min_o_beg > od_end_m + 120ULL || od > max_o_end + 500500ULL);
        }
        if (od < mg0) {
            if (use_m0_dp && m0_dp_state != 1U) {
                int s_cur = 0;
                m0_dp[m_len] = 0U;
                for (int j = int(m_len) - 1; j >= 0; --j) {
                    gb_u32 ju = gb_u32(j);
                    gb_u8 rv  = r_base(r_moff + ju);
                    gb_u8 gv0 = G[mg0 + ju];
                    int dm = ((rv | gv0) >= 4U) ? 0 : ((rv == gv0) ? 1 : -1);
                    s_cur += dm;
                    if (s_cur < 0) s_cur = 0;
                    m0_dp[ju] = gb_u8(s_cur);
                }
                m0_dp_state = 1U;
            }
            int cur = 0, mm_seen = 0;
            gb_u32 od_ann_lo = 0xFFFFFFFFU;
            for (gb_u32 jj = 0U; jj < m_len; ++jj) {
                gb_u8 rv  = r_base(r_moff + jj);
                gb_u8 gv1 = G[od + jj];
                if (!use_m0_dp && no_clip_m && b_mm_m > 0U && rv != G[mg0 + jj]) ++mm_seen;
                int d = ((rv | gv1) >= 4U || rv == gv1) ? 1 : -1;
                cur += d;
                if (cur < 0) cur = 0;
                if (cur > best_od) best_od = cur;
                gb_u32 sp = jj + 1U;
                if (dd >= 21ULL && sp >= 5U && sp + 5U <= m_len) {
                    int ub = use_m0_dp
                           ? (cur + int(m0_dp[sp]))
                           : (cur + int(m_len - sp) - 2 * ((no_clip_m && int(b_mm_m) > mm_seen) ? (int(b_mm_m) - mm_seen) : 0));
                    // Strike 175A-v3 + 177A: Exact STAR alignIntronMin(21) motif + lazy range-hoisted SJDB check
                    if (dd > 500ULL || (w.g_cnt[0] <= 3U && w.g_cnt[1] <= 3U) || (clean0_m && w.sj_cnt[m] == 0U && sp >= 15U && sp + 15U <= m_len)) {
                        int sp_slack = o_sl + gpen_sav;
                        int gpen_pen = (o_sl == 0) ? gpen_inc_lb : 0;
                        int ub_ann = ub + 2 - gpen_pen;
                        if (ub_ann + rt_mm_range + sp_slack >= lim_sc) {
                            gb_u64 jS = od + gb_u64(sp);
                            gb_u64 jE = mg0 + gb_u64(sp) - 1ULL;
                            gb_u8 b0 = G[jS], b1 = G[jS + 1ULL], b2 = G[jE - 1ULL], b3 = G[jE];
                            int mpen = ((b0 == 2U && b1 == 3U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 0U && b3 == 1U)) ? 0
                                     : (((b0 == 2U && b1 == 1U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 2U && b3 == 1U)) ? -4 : -8);
                            int ub_unann = ub + mpen - gpen_pen;
                            int ub_eff = ub_unann;
                            if (ub_unann + rt_mm_range + sp_slack < lim_sc) {
                                if (od_ann_lo == 0xFFFFFFFFU) {
                                    od_ann_lo = sj_range_lower_bound(od + 5ULL, od + gb_u64(m_len - 5U), sj_table, sjdb_n, sjdb_overhang);
                                }
                                if (is_sj_annotated_from(od_ann_lo, jS, jE, sj_table, sjdb_n, sjdb_overhang)) {
                                    ub_eff = ub_ann;
                                }
                            }
                            if (ub_eff > best_sp) best_sp = ub_eff;
                        }
                    } else {
                        if (ub > best_sp) best_sp = ub;
                    }
                }
            }
        } else {
            if (use_m0_dp && m0_dp_state != 2U) {
                int p_cur = 0;
                m0_dp[0] = 0U;
                for (gb_u32 j = 0U; j < m_len; ++j) {
                    gb_u8 rv  = r_base(r_moff + j);
                    gb_u8 gv0 = G[mg0 + j];
                    int dm = ((rv | gv0) >= 4U) ? 0 : ((rv == gv0) ? 1 : -1);
                    p_cur += dm;
                    if (p_cur < 0) p_cur = 0;
                    m0_dp[j + 1U] = gb_u8(p_cur);
                }
                m0_dp_state = 2U;
            }
            int cur = 0, mm_seen = 0;
            for (int jj = int(m_len) - 1; jj >= 0; --jj) {
                gb_u32 ju = gb_u32(jj);
                gb_u8 rv  = r_base(r_moff + ju);
                gb_u8 gv1 = G[od + ju];
                if (!use_m0_dp && no_clip_m && b_mm_m > 0U && rv != G[mg0 + ju]) ++mm_seen;
                int d = ((rv | gv1) >= 4U || rv == gv1) ? 1 : -1;
                cur += d;
                if (cur < 0) cur = 0;
                if (cur > best_od) best_od = cur;
                if (dd >= 21ULL && ju >= 5U && ju + 5U <= m_len) {
                    int ub = use_m0_dp
                           ? (int(m0_dp[ju]) + cur)
                           : (int(ju) + cur - 2 * ((no_clip_m && int(b_mm_m) > mm_seen) ? (int(b_mm_m) - mm_seen) : 0));
                    // Strike 175A-v3: Exact STAR alignIntronMin(21) motif + O(log sjdb_n) annotated check (guard tandem repeats dd<=500)
                    if (dd > 500ULL || (w.g_cnt[0] <= 3U && w.g_cnt[1] <= 3U) || (clean0_m && w.sj_cnt[m] == 0U && ju >= 15U && ju + 15U <= m_len)) {
                        int sp_slack = o_sl + gpen_sav;
                        int gpen_pen = (o_sl == 0) ? gpen_inc_lb : 0;
                        int ub_ann = ub + 2 - gpen_pen;
                        if (ub_ann + rt_mm_range + sp_slack >= lim_sc) {
                            gb_u64 jS = mg0 + gb_u64(ju);
                            gb_u64 jE = od + gb_u64(ju) - 1ULL;
                            gb_u8 b0 = G[jS], b1 = G[jS + 1ULL], b2 = G[jE - 1ULL], b3 = G[jE];
                            int mpen = ((b0 == 2U && b1 == 3U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 0U && b3 == 1U)) ? 0
                                     : (((b0 == 2U && b1 == 1U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 2U && b3 == 1U)) ? -4 : -8);
                            int ub_unann = ub + mpen - gpen_pen;
                            int ub_eff = ub_unann;
                            if (ub_unann + rt_mm_range + sp_slack < lim_sc) {
                                if (mg0_ann_lo == 0xFFFFFFFFU) {
                                    mg0_ann_lo = sj_range_lower_bound(mg0 + 5ULL, mg0 + gb_u64(m_len - 5U), sj_table, sjdb_n, sjdb_overhang);
                                }
                                if (is_sj_annotated_from(mg0_ann_lo, jS, jE, sj_table, sjdb_n, sjdb_overhang)) {
                                    ub_eff = ub_ann;
                                }
                            }
                            if (ub_eff > best_sp) best_sp = ub_eff;
                        }
                    } else {
                        if (ub > best_sp) best_sp = ub;
                    }
                }
            }
        }
        bool od_sp_geom_imp = false;
        if (o_span_exact && min_o_beg <= max_o_end && pair_best_sc > int(len_L + len_R) - 20 && int(m_len) + 2 < pair_best_sc) {
            od_sp_geom_imp = (m == 0) ? (od > mg0 && od > max_o_end + 120ULL)
                                      : (od < mg0 && od_end_m + 120ULL < min_o_beg);
        }
        if (!is_tie2_unspl && !od_in_mc_paired && !od_geom_imp && best_od + rt_mm_range + o_sl + gpen_sav >= lim_sc) return 20U;
        if (!od_sp_geom_imp && best_sp + rt_mm_range + o_sl + gpen_sav >= lim_sc) return 21U;
    }
    return 0U;
}

// Strike 176A: Exact unspliced + 1-SJ (od->acc_d and mg0->od) STAR motif + annotated-SJ proof for 28(od_spl)
GPUBIO_DEVICE GPUBIO_FORCEINLINE bool eval_mm_prim_od_spliced_1sj(
    const gb_u8* __restrict__ G,
    const gb_u8* __restrict__ seq_flat,
    gb_u32 read_off,
    const gb_u8* __restrict__ sm_seq,
    bool use_sm_seq,
    gb_u32 l_read,
    gb_u32 w_str,
    gb_u32 r_moff,
    gb_u32 m_len,
    gb_u64 mg0,
    gb_u64 acc_d,
    gb_u64 od,
    int lim_sc_spl,
    int sp_slack,
    const SjdbEntry* __restrict__ sj_table,
    gb_u32 sjdb_n,
    gb_u32 sjdb_overhang,
    int rt_mm_range = 1)
{
    if (m_len > 255U) return false;
    auto r_base = [&](gb_u32 idx) -> gb_u8 {
        if (use_sm_seq) return sm_seq[idx];
        if (w_str == 0U) return seq_flat[read_off + idx];
        gb_u8 b = seq_flat[read_off + (l_read - 1U - idx)];
        return (b < 4U) ? gb_u8(3U - b) : b;
    };
    gb_u8 dp_ref[256];
    // 1. Unspliced od + (od -> acc_d) 1-SJ check
    const bool can_od_acc = (acc_d >= od + 21ULL);
    if (can_od_acc) {
        int s_cur = 0;
        dp_ref[m_len] = 0U;
        for (int j = int(m_len) - 1; j >= 0; --j) {
            gb_u8 rv = r_base(r_moff + gb_u32(j));
            gb_u8 gv = G[acc_d + gb_u64(j)];
            int dm = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
            s_cur += dm;
            if (s_cur < 0) s_cur = 0;
            dp_ref[j] = gb_u8(s_cur);
        }
    }
    int cur_od = 0, best_od = 0;
    gb_u32 od_ann_lo = 0xFFFFFFFFU;
    for (gb_u32 jj = 0U; jj < m_len; ++jj) {
        gb_u8 rv  = r_base(r_moff + jj);
        gb_u8 gv1 = G[od + jj];
        int d = ((rv | gv1) >= 4U || rv == gv1) ? 1 : -1;
        cur_od += d;
        if (cur_od < 0) cur_od = 0;
        if (cur_od > best_od) best_od = cur_od;
        gb_u32 sp = jj + 1U;
        if (can_od_acc && sp >= 5U && sp + 5U <= m_len) {
            int ub = cur_od + int(dp_ref[sp]);
            if (ub + 2 + rt_mm_range + sp_slack >= lim_sc_spl) {
                gb_u64 jS = od + gb_u64(sp);
                gb_u64 jE = acc_d + gb_u64(sp) - 1ULL;
                gb_u8 b0 = G[jS], b1 = G[jS + 1ULL], b2 = G[jE - 1ULL], b3 = G[jE];
                int mpen = ((b0 == 2U && b1 == 3U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 0U && b3 == 1U)) ? 0
                         : (((b0 == 2U && b1 == 1U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 2U && b3 == 1U)) ? -4 : -8);
                if (ub + mpen + rt_mm_range + sp_slack >= lim_sc_spl) return false;
                if (od_ann_lo == 0xFFFFFFFFU) {
                    od_ann_lo = sj_range_lower_bound(od + 5ULL, od + gb_u64(m_len - 5U), sj_table, sjdb_n, sjdb_overhang);
                }
                if (is_sj_annotated_from(od_ann_lo, jS, jE, sj_table, sjdb_n, sjdb_overhang)) return false;
            }
        }
    }
    if (best_od + rt_mm_range + sp_slack >= lim_sc_spl) return false;
    // 2. (mg0 -> od) 1-SJ check
    if (od >= mg0 + 21ULL) {
        int p_cur = 0;
        dp_ref[0] = 0U;
        for (gb_u32 j = 0U; j < m_len; ++j) {
            gb_u8 rv = r_base(r_moff + j);
            gb_u8 gv = G[mg0 + j];
            int dm = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
            p_cur += dm;
            if (p_cur < 0) p_cur = 0;
            dp_ref[j + 1U] = gb_u8(p_cur);
        }
        int r_cur = 0;
        gb_u32 mg0_ann_lo = 0xFFFFFFFFU;
        for (int jj = int(m_len) - 1; jj >= 0; --jj) {
            gb_u32 ju = gb_u32(jj);
            gb_u8 rv  = r_base(r_moff + ju);
            gb_u8 gv1 = G[od + ju];
            int d = ((rv | gv1) >= 4U || rv == gv1) ? 1 : -1;
            r_cur += d;
            if (r_cur < 0) r_cur = 0;
            if (ju >= 5U && ju + 5U <= m_len) {
                int ub = int(dp_ref[ju]) + r_cur;
                if (ub + 2 + rt_mm_range + sp_slack >= lim_sc_spl) {
                    gb_u64 jS = mg0 + gb_u64(ju);
                    gb_u64 jE = od + gb_u64(ju) - 1ULL;
                    gb_u8 b0 = G[jS], b1 = G[jS + 1ULL], b2 = G[jE - 1ULL], b3 = G[jE];
                    int mpen = ((b0 == 2U && b1 == 3U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 0U && b3 == 1U)) ? 0
                             : (((b0 == 2U && b1 == 1U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 2U && b3 == 1U)) ? -4 : -8);
                    if (ub + mpen + rt_mm_range + sp_slack >= lim_sc_spl) return false;
                    if (mg0_ann_lo == 0xFFFFFFFFU) {
                        mg0_ann_lo = sj_range_lower_bound(mg0 + 5ULL, mg0 + gb_u64(m_len - 5U), sj_table, sjdb_n, sjdb_overhang);
                    }
                    if (is_sj_annotated_from(mg0_ann_lo, jS, jE, sj_table, sjdb_n, sjdb_overhang)) return false;
                }
            }
        }
    }
    return true;
}

GPUBIO_DEVICE GPUBIO_FORCEINLINE void eval_mm_prim_p2b(
    const SmWinAcc& w,
    SmLaneRes& lr,
    const gb_u8* __restrict__ G_base,
    const gb_u8* __restrict__ seq_flat,
    gb_u64 read_off,
    const gb_u8* r_sm,
    bool use_sm_seq,
    gb_u32 l_read,
    gb_u32 l_m0,
    gb_u32 l_m1,
    gb_u64 sj_lim,
    gb_u32 sjdb_overhang,
    const SjdbEntry* __restrict__ sj_table)
{
    const gb_u32 w_str   = w.str;
    const gb_u32 len_L   = (w_str == 0U) ? l_m0 : l_m1;
    const gb_u32 len_R   = (w_str == 0U) ? l_m1 : l_m0;
    const gb_u32 r_off_R = len_L + 1U;
    const bool rev_imp_p2a = (lr.loc.flags != 0U);
    const int  tie_ub_p2a  = lr.score_val;
    const gb_u8* read_seq = seq_flat + read_off;
    auto r_base2b = [&](gb_u32 pos) -> gb_u8 {
        return use_sm_seq ? r_sm[pos] : ((w_str == 0U) ? read_seq[pos] : complement_base(read_seq[l_read - 1U - pos]));
    };
    int mb[2] = {0, 0};
    gb_u64 m_min_d[2] = {~0ULL, ~0ULL}, m_max_d[2] = {0ULL, 0ULL};
    for (int m = 0; m < 2; ++m) {
        gb_u32 r_moff = (m == 0) ? 0U : r_off_R;
        gb_u32 m_len  = (m == 0) ? len_L : len_R;
        if (w.conflict != 0U || w.g_cnt[m] > kMaxWinDiag || w.sj_cnt[m] > kMaxWinSj) {
            mb[m] = int(m_len) + 12;
            continue;
        }
        gb_u64 u_diags[28];
        gb_u32 n_ud = 0U;
        bool oob_d = false;
        auto add_ud = [&](gb_u64 gd) {
            if (gd + gb_u64(m_len) > sj_lim) { oob_d = true; return; }
            for (gb_u32 ui = 0U; ui < n_ud; ++ui) { if (u_diags[ui] == gd) return; }
            if (n_ud < 28U) u_diags[n_ud++] = gd;
        };
        for (gb_u8 di = 0U; di < w.g_cnt[m]; ++di) add_ud(w.get_gc(m, di));
        for (gb_u8 si = 0U; si < w.sj_cnt[m]; ++si) {
            SjdbEntry ei = sj_table[w.sj_id[m][si]];
            gb_u16 spi = w.get_sj_sp(m, si);
            gb_u64 g0i = ei.d_start + gb_u64(sjdb_overhang) - gb_u64(spi);
            add_ud(g0i);
            if (ei.a_start >= gb_u64(spi)) add_ud(ei.a_start - gb_u64(spi));
            else oob_d = true;
        }
        if (oob_d) {
            mb[m] = int(m_len) + 6;
        } else if (n_ud == 0U) {
            mb[m] = 0;
        } else {
            int best = 0;
            bool ann_in_dp = false;
            if (n_ud == 1U) {
                m_min_d[m] = u_diags[0];
                m_max_d[m] = u_diags[0];
                const gb_u8* g_ptr0 = G_base + u_diags[0];
                int cur0 = 0;
                gb_u32 cur_l0 = 0U, best_l0 = 0U, best_r0 = 0U;
                for (gb_u32 j = 0U; j < m_len; ++j) {
                    gb_u8 rv = r_base2b(r_moff + j);
                    int sc_k = 0;
                    if (rv < 4U) {
                        gb_u8 gv = g_ptr0[j];
                        sc_k = (gv == rv) ? 1 : ((gv >= 4U) ? 0 : -1);
                    }
                    cur0 += sc_k;
                    if (cur0 < 0) { cur0 = 0; cur_l0 = j + 1U; }
                    if (cur0 > best) { best = cur0; best_l0 = cur_l0; best_r0 = j + 1U; }
                }
                if (best >= 15 && (best_l0 >= 3U || m_len - best_r0 >= 3U) && int(best_r0 - best_l0) - best <= 4) {
                    best = int(m_len) + 2;
                }
            } else {
            for (gb_u32 a = 1U; a < n_ud; ++a) {
                gb_u64 key = u_diags[a];
                int b = int(a) - 1;
                while (b >= 0 && u_diags[b] > key) { u_diags[b + 1] = u_diags[b]; --b; }
                u_diags[b + 1] = key;
            }
            m_min_d[m] = u_diags[0];
            m_max_d[m] = u_diags[n_ud - 1U];
            bool has_close = false;
            for (gb_u32 a = 1U; a < n_ud; ++a) {
                if (u_diags[a] - u_diags[a - 1U] <= 64ULL) { has_close = true; break; }
            }
            if (n_ud <= 16U && !has_close) {
                int dp[16];
                gb_u8 k_ann_mask[16];
                for (gb_u32 k = 0U; k < n_ud; ++k) { dp[k] = 0; k_ann_mask[k] = 0U; }
                const bool use_motif_dp = (!w.has_edge_sj[m] && n_ud > 1U);
                gb_u16 ann_lo[kMaxWinSj];
                gb_u16 ann_hi[kMaxWinSj];
                gb_u8  n_ann = (use_motif_dp && w.sj_cnt[m] > 0U) ? w.sj_cnt[m] : 0U;
                for (gb_u8 si = 0U; si < n_ann; ++si) {
                    SjdbEntry ei = sj_table[w.sj_id[m][si]];
                    gb_u16 sp_i = w.get_sj_sp(m, si);
                    gb_u64 acc_i = ei.a_start - gb_u64(sp_i);
                    ann_lo[si] = (sp_i > gb_u16(ei.shift_l)) ? gb_u16(sp_i - gb_u16(ei.shift_l)) : 0U;
                    ann_hi[si] = gb_u16(sp_i + gb_u16(ei.shift_r));
                    for (gb_u32 k = 1U; k < n_ud; ++k) {
                        if (u_diags[k] == acc_i) { k_ann_mask[k] |= gb_u8(1U << si); break; }
                    }
                }
                ann_in_dp = use_motif_dp;
                for (gb_u32 j = 0U; j < m_len; ++j) {
                    gb_u8 rv = r_base2b(r_moff + j);
                    int pref_max = 0;
                    int pref_can = 0, pref_gc = 0;
                    const bool mid_j = (j >= 2U && j + 2U <= m_len);
                    for (gb_u32 k = 0U; k < n_ud; ++k) {
                        int old_k = dp[k];
                        int pre = old_k;
                        const gb_u64 gk_pos = u_diags[k] + gb_u64(j);
                        if (k > 0U) {
                            if (use_motif_dp) {
                                bool is_ann_k = false;
                                gb_u32 amsk = k_ann_mask[k];
                                while (amsk != 0U) {
                                    gb_u32 si = gpubio_ctz32(amsk);
                                    amsk &= amsk - 1U;
                                    if (j >= gb_u32(ann_lo[si]) && j <= gb_u32(ann_hi[si])) {
                                        is_ann_k = true; break;
                                    }
                                }
                                if (is_ann_k) {
                                    int jsc = pref_max + 2;
                                    if (jsc > pre) pre = jsc;
                                } else if (mid_j && gk_pos >= 2ULL) {
                                    if (pref_max - 8 > pre) pre = pref_max - 8;
                                    if (pref_can + 2 > pre || pref_gc - 2 > pre) {
                                        gb_u8 a0 = G_base[gk_pos - 2ULL];
                                        gb_u8 a1 = G_base[gk_pos - 1ULL];
                                        int jsc = pre;
                                        if (a0 == 0U && (a1 == 2U || a1 == 1U)) {
                                            if (pref_can + 2 > jsc) jsc = pref_can + 2;
                                            if (pref_gc - 2 > jsc) jsc = pref_gc - 2;
                                        } else if ((a0 == 2U && a1 == 1U) || (a0 == 0U && a1 == 3U)) {
                                            if (pref_can - 2 > jsc) jsc = pref_can - 2;
                                        }
                                        pre = jsc;
                                    }
                                } else {
                                    if (pref_max > pre) pre = pref_max;
                                }
                            } else {
                                if (pref_max > pre) pre = pref_max;
                            }
                        }
                        if (old_k > pref_max) pref_max = old_k;
                        const bool need_d0 = (use_motif_dp && mid_j && (old_k > pref_can || old_k > pref_gc));
                        gb_u8 gv = 4U;
                        if (rv < 4U || need_d0) gv = G_base[gk_pos];
                        if (need_d0 && (gv == 2U || gv == 1U || gv == 0U)) {
                            gb_u8 d1 = G_base[gk_pos + 1ULL];
                            if ((gv == 2U || gv == 1U) && d1 == 3U) {
                                if (old_k > pref_can) pref_can = old_k;
                            } else if ((gv == 2U && d1 == 1U) || (gv == 0U && d1 == 3U)) {
                                if (old_k > pref_gc) pref_gc = old_k;
                            }
                        }
                        int sc_k = 0;
                        if (rv < 4U) {
                            sc_k = (gv == rv) ? 1 : ((gv >= 4U) ? 0 : -1);
                        }
                        int v = pre + sc_k;
                        if (v < 0) v = 0;
                        dp[k] = v;
                        if (v > best) best = v;
                    }
                }
            } else {
                int cur = 0;
                for (gb_u32 j = 0U; j < m_len; ++j) {
                    gb_u8 rv = r_base2b(r_moff + j);
                    int sc_j = -1;
                    if (rv >= 4U) {
                        sc_j = 0;
                    } else {
                        for (gb_u32 ui = 0U; ui < n_ud; ++ui) {
                            gb_u8 gv = G_base[u_diags[ui] + gb_u64(j)];
                            if (gv == rv) { sc_j = 1; break; }
                            if (gv >= 4U && sc_j < 0) sc_j = 0;
                        }
                    }
                    cur += sc_j;
                    if (cur < 0) cur = 0;
                    if (cur > best) best = cur;
                }
            }
            }
            int max_ch = 0;
            if (!ann_in_dp && w.sj_cnt[m] > 0U) {
                gb_u16 sp_min = 0xFFFFU, sp_max = 0U;
                for (gb_u8 si = 0U; si < w.sj_cnt[m]; ++si) {
                    if (w.get_sj_sp(m, si) < sp_min) sp_min = w.get_sj_sp(m, si);
                    if (w.get_sj_sp(m, si) > sp_max) sp_max = w.get_sj_sp(m, si);
                }
                gb_u32 sp_span = gb_u32(sp_max - sp_min);
                max_ch = (sp_span < 3U) ? 1 : ((sp_span < 6U) ? 2 : 3);
                if (max_ch > int(w.sj_cnt[m])) max_ch = int(w.sj_cnt[m]);
            }
            mb[m] = best + 2 * max_ch;
        }
    }
    bool rev_imp = rev_imp_p2a ||
                   (w.g_cnt[0] == 1U && w.g_cnt[1] == 1U && w.sj_cnt[0] == 0U && w.sj_cnt[1] == 0U && !w.has_edge_sj[0] && !w.has_edge_sj[1] &&
                    (w.get_gc(0, 0) >= w.get_gc(1, 0) + gb_u64(len_R) || w.get_gc(1, 0) > w.get_gc(0, 0) + gb_u64(len_L) + 655360ULL)) ||
                   (!w.has_edge_sj[0] && !w.has_edge_sj[1] && m_min_d[0] <= m_max_d[0] && m_min_d[1] <= m_max_d[1] &&
                    (m_min_d[0] >= m_max_d[1] + gb_u64(len_R) || m_min_d[1] > m_max_d[0] + gb_u64(len_L) + 500500ULL));
    int raw_ub = rev_imp ? ((mb[0] > mb[1]) ? mb[0] : mb[1]) : (mb[0] + mb[1]);
    if (!rev_imp &&
        !w.has_edge_sj[0] && !w.has_edge_sj[1] &&
        m_min_d[0] <= m_max_d[0] && m_min_d[1] <= m_max_d[1] &&
        m_min_d[0] > m_max_d[1]) {
        int smax = (mb[0] > mb[1]) ? mb[0] : mb[1];
        gb_u64 ov_span = (m_max_d[1] + gb_u64(len_R) > m_min_d[0]) ? (m_max_d[1] + gb_u64(len_R) - m_min_d[0]) : 0ULL;
        int inv_ub = raw_ub;
        if (ov_span == 0ULL) {
            inv_ub = smax;
        } else if (w.g_cnt[0] == 1U && w.g_cnt[1] == 1U && w.sj_cnt[0] == 0U && w.sj_cnt[1] == 0U &&
                   w.get_gc(0, 0) + gb_u64(len_L) <= sj_lim && w.get_gc(1, 0) + gb_u64(len_R) <= sj_lim) {
            gb_u32 n_cl1 = gb_u32(w.get_gc(0, 0) - w.get_gc(1, 0));
            gb_u64 e0 = w.get_gc(0, 0) + gb_u64(len_L), e1 = w.get_gc(1, 0) + gb_u64(len_R);
            gb_u32 n_cr0 = (e0 > e1) ? ((e0 - e1 > gb_u64(len_L)) ? len_L : gb_u32(e0 - e1)) : 0U;
            auto kad_sub = [&](gb_u32 r_moff_s, gb_u64 dg, gb_u32 j_beg, gb_u32 j_end) -> int {
                int cur = 0, bst = 0;
                for (gb_u32 j = j_beg; j < j_end; ++j) {
                    gb_u8 rv = r_base2b(r_moff_s + j);
                    gb_u8 gv = G_base[dg + gb_u64(j)];
                    if (gv >= 5U) { cur = 0; continue; }
                    int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                    cur += sc; if (cur < 0) cur = 0; if (cur > bst) bst = cur;
                }
                return bst;
            };
            int k0 = (n_cr0 < len_L) ? kad_sub(0U, w.get_gc(0, 0), 0U, len_L - n_cr0) : 0;
            int k1 = (n_cl1 < len_R) ? kad_sub(r_off_R, w.get_gc(1, 0), n_cl1, len_R) : 0;
            inv_ub = k0 + k1;
        } else {
            int ub0_ov = int(ov_span) + 2 * int(w.sj_cnt[0]);
            int ub1_ov = int(ov_span) + 2 * int(w.sj_cnt[1]);
            if (ub0_ov > mb[0]) ub0_ov = mb[0];
            if (ub1_ov > mb[1]) ub1_ov = mb[1];
            inv_ub = ub0_ov + ub1_ov;
        }
        if (inv_ub < smax) inv_ub = smax;
        if (inv_ub < raw_ub) raw_ub = inv_ub;
    }
    if (tie_ub_p2a >= 0 && tie_ub_p2a < raw_ub) raw_ub = tie_ub_p2a;
    int gpen_fl = 2;
    if (!rev_imp && w.sj_cnt[0] == 0U && w.sj_cnt[1] == 0U && w.g_cnt[0] >= 1U && w.g_cnt[1] >= 1U && w.g_cnt[0] <= kMaxWinDiag && w.g_cnt[1] <= kMaxWinDiag) {
        gb_u64 min_sp = ~0ULL;
        for (gb_u8 d0 = 0U; d0 < w.g_cnt[0]; ++d0) {
            for (gb_u8 d1 = 0U; d1 < w.g_cnt[1]; ++d1) {
                gb_u64 a = w.get_gc(0, d0), b = w.get_gc(1, d1);
                gb_u64 sp = (b >= a) ? (b - a + gb_u64(len_R)) : (a - b + gb_u64(len_L));
                if (sp < min_sp) min_sp = sp;
            }
        }
        if (min_sp >= 262144ULL) gpen_fl = 5;
        else if (min_sp >= 16384ULL) gpen_fl = 4;
        else if (min_sp >= 1024ULL) gpen_fl = 3;
    } else if (!rev_imp && m_min_d[0] <= m_max_d[0] && m_min_d[1] <= m_max_d[1]) {
        gb_u64 gap01 = (m_min_d[1] > m_max_d[0]) ? (m_min_d[1] - m_max_d[0])
                     : ((m_min_d[0] > m_max_d[1]) ? (m_min_d[0] - m_max_d[1]) : 0ULL);
        if (gap01 >= 262656ULL) gpen_fl = 5;
        else if (gap01 >= 16896ULL) gpen_fl = 4;
        else if (gap01 >= 1536ULL) gpen_fl = 3;
    }
    lr.score_val = (raw_ub > gpen_fl) ? (raw_ub - gpen_fl) : 0;
    int mb_p0 = (w_str == 0U) ? mb[0] : mb[1];
    int mb_p1 = (w_str == 0U) ? mb[1] : mb[0];
    lr.loc.clip_l0 = gb_u8(mb_p0 > 255 ? 255 : (mb_p0 < 0 ? 0 : mb_p0));
    lr.loc.clip_r0 = gb_u8(mb_p1 > 255 ? 255 : (mb_p1 < 0 ? 0 : mb_p1));
    lr.state     = 2U;
}

template <typename SaView>
GPUBIO_GLOBAL
#if defined(__CUDACC__)
__launch_bounds__(32, 12)
#endif
void star_mmp_certify_multimap_warp_kernel(
    IndexMeta meta,
    SeedSearchParams params,
    const gb_u8* __restrict__ g1_base,
    const gb_u8* __restrict__ seq_flat,
    const gb_u32* __restrict__ read_offsets,
    const gb_u32* __restrict__ read_lengths,
    const SeedPiece* __restrict__ pieces_flat,
    ReadSeedSummary* __restrict__ summaries,
    KernelDispatchFlags kflags,
    gb_u32* __restrict__ mm_cand_cnt,
    const gb_u32* __restrict__ mm_cand_ids,
    SaView sa_view,
    const SjdbEntry* __restrict__ sj_table,
    FastMultimapLocus* __restrict__ mm_loci,
    gb_u32* __restrict__ mm_counter,
    gb_u32 max_mm_loci)
{
    if ((params.cert_flags & (16U | 128U)) != 0U) return; // small-genome / PE safe gate
    const gb_u32 n_cand = mm_cand_cnt[0];
    if (n_cand == 0U) return;

    static constexpr gb_u32 kMaxCand = 24U;
    __shared__ SmWinAcc  s_win[kMaxCand];
    __shared__ union {
        struct {
            SmHit  hits[32];
            gb_u32 bloom[2][128];
            gb_u32 anc_bloom[64];
            gb_u32 na_pk[128];
            gb_u8  p_ord[64];
        } p1;
        struct {
            SmLaneRes         res[kMaxCand];
            FastMultimapLocus loc2[4];
            alignas(8) gb_u8  seq_str[2][520];
        } p23;
    } s_u;
    SmHit*             const s_hits      = s_u.p1.hits;
    auto&                    s_bloom     = s_u.p1.bloom;
    gb_u32*            const s_anc_bloom = s_u.p1.anc_bloom;
    gb_u32*            const s_na_pk     = s_u.p1.na_pk;
    gb_u8*             const s_p_ord     = s_u.p1.p_ord;
    SmLaneRes*         const s_res       = s_u.p23.res;
    FastMultimapLocus* const s_loc2      = s_u.p23.loc2;
    auto&                    s_seq       = s_u.p23.seq_str;
    __shared__ gb_u32        s_loc2_cnt;
    __shared__ gb_u32        s_p2a_flags;
    __shared__ gb_u32    s_bi;
    __shared__ gb_u32    s_r_idx;
    __shared__ gb_u32    s_l_read;
    __shared__ gb_u32    s_l_m0;
    __shared__ gb_u32    s_l_m1;
    __shared__ gb_u32    s_n_p;
    __shared__ gb_u32    s_n_anc_p;
    __shared__ gb_u32    s_tot_raw;
    __shared__ gb_u32    s_c_cnt;
    __shared__ gb_u32    s_bail;
    __shared__ gb_u32    s_has_single_bloom;
    __shared__ gb_u32    s_max_single_len[2];
    __shared__ gb_u32    s_skip_frag_mask;
    __shared__ gb_u32    s_skip_max_len;
    __shared__ gb_u64    s_read_off;

    const gb_u32 lane = threadIdx.x;
    const gb_u64 sj_lim = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    const bool prof_on = (g_mm_prof_en != 0U) && (lane == 0U);
    unsigned long long p_nc = 0ULL, p_raw = 0ULL, p_cc = 0ULL;
    unsigned long long p_c0 = 0ULL, p_c1s = 0ULL, p_c1c = 0ULL, p_c2 = 0ULL, p_c3 = 0ULL;

    while (true) {
    if (lane == 0U) s_bi = gpubio_atomic_add_u32(mm_cand_cnt + 1, 1U);
    __syncthreads();
    const gb_u32 bi = s_bi;
    if (bi >= n_cand) break;
    unsigned long long t_start = prof_on ? (unsigned long long)clock64() : 0ULL;
    if (prof_on) ++p_nc;
    for (gb_u32 bi_cl = lane; bi_cl < 128U; bi_cl += 32U) {
        s_bloom[0][bi_cl] = 0U;
        s_bloom[1][bi_cl] = 0U;
        if (bi_cl < 64U) s_anc_bloom[bi_cl] = 0U;
    }

    if (lane == 0U) {
        s_bail = 0U;
        s_c_cnt = 0U;
        s_has_single_bloom = 0U;
        s_max_single_len[0] = 0U;
        s_max_single_len[1] = 0U;
        s_skip_frag_mask = 0U;
        s_skip_max_len = 0U;
        gb_u32 r_idx = mm_cand_ids[bi];
        s_r_idx = r_idx;
        ReadSeedSummary sum = summaries[r_idx];
        gb_u32 l_packed = read_lengths[r_idx];
        gb_u32 l_read   = l_packed & 0xFFFFU;
        gb_u32 l_m0     = l_packed >> 16U;
        if (mm_loci == nullptr || mm_counter == nullptr || max_mm_loci < 20U ||
            sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U || sum.fast_ok != 0U ||
            l_m0 == 0U || l_m0 >= l_read || l_read <= l_m0 + 1U ||
            ((params.cert_flags & 32U) != 0U && l_read < 301U)) {
            s_bail = 1U;
        } else {
            gb_u32 l_m1 = l_read - l_m0 - 1U;
            if (l_m0 < 16U || l_m1 < 16U || l_m0 > 255U || l_m1 > 255U) {
                s_bail = 1U;
            } else {
                s_l_read = l_read; s_l_m0 = l_m0; s_l_m1 = l_m1;
                s_n_p = sum.n_p;
                s_read_off = gb_u64(read_offsets[r_idx]);
                const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
                gb_u32 acc = 0U;
                gb_u32 ord_n = 0U;
                // Pass 1: STAR anchor seeds (nr <= 50) FIRST so all windows exist before assign2!
                for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                    gb_u64 nr = seed_in[p].n_rep();
                    if (nr == 0ULL) { s_bail = 1U; break; }
                    if (nr > 50ULL) continue;
                    if (acc + gb_u32(nr) > 8192U) {
                        s_skip_frag_mask |= (1U << (seed_in[p].i_frag() & 1U));
                        s_skip_max_len += seed_in[p].length;
                        continue;
                    }
                    s_p_ord[ord_n++] = gb_u8(p);
                    acc += gb_u32(nr);
                }
                s_n_anc_p = ord_n;
                // Pass 2 (Strike 72A + s122): STAR non-anchor seeds (51 <= nr <= 7000, acc <= 45000) SECOND (assign2 only!)
                if (s_bail == 0U) {
                    for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                        gb_u64 nr = seed_in[p].n_rep();
                        if (nr <= 50ULL || nr > 10000ULL) continue;
                        if (nr > 7000ULL || acc + gb_u32(nr) > 45000U) {
                            s_skip_frag_mask |= 4U; // non-anchor skip (cannot create new windows!)
                            s_skip_max_len += seed_in[p].length;
                            continue;
                        }
                        s_p_ord[ord_n++] = gb_u8(p);
                        acc += gb_u32(nr);
                    }
                }
                s_n_p = ord_n;
                s_tot_raw = acc;
                if (acc == 0U) s_bail = 1U;
            }
        }
    }
    __syncthreads();
    if (s_bail != 0U) { if (lane == 0U && summaries[s_r_idx].fast_ok == 0U && summaries[s_r_idx].fast_pad == 12U) summaries[s_r_idx].fast_pad = 4U; __syncthreads(); continue; }

    const gb_u32 r_idx    = s_r_idx;
    const gb_u32 l_read   = s_l_read;
    const gb_u32 l_m0     = s_l_m0;
    const gb_u32 l_m1     = s_l_m1;
    const gb_u32 n_p      = s_n_p;
    const gb_u32 n_anc_p  = s_n_anc_p;
    const gb_u32 tot_raw  = s_tot_raw;
    const gb_u64 read_off = s_read_off;
    const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

    auto bloom_bit = [](gb_u32 st, gb_u64 bin) -> gb_u32 {
        gb_u32 h = gb_u32((bin ^ (bin >> 16ULL)) * 2654435761ULL) ^ (st * 0x9e3779b9U);
        return (h >> 20U) & 4095U;
    };
    auto bloom_has = [&](gb_u32 mate_m, gb_u32 st, gb_u64 bin) -> bool {
        gb_u32 b0 = bloom_bit(st, bin);
        if ((s_bloom[mate_m][b0 >> 5U] & (1U << (b0 & 31U))) != 0U) return true;
        if (bin > 0ULL) {
            gb_u32 bm = bloom_bit(st, bin - 1ULL);
            if ((s_bloom[mate_m][bm >> 5U] & (1U << (bm & 31U))) != 0U) return true;
        }
        gb_u32 bp = bloom_bit(st, bin + 1ULL);
        return (s_bloom[mate_m][bp >> 5U] & (1U << (bp & 31U))) != 0U;
    };
    auto anc_bloom_bit = [](gb_u32 st, gb_u64 bin) -> gb_u32 {
        gb_u32 h = gb_u32((bin ^ (bin >> 16ULL)) * 2654435761ULL) ^ (st * 0x9e3779b9U);
        return (h >> 21U) & 2047U;
    };
    auto anc_bloom_has = [&](gb_u32 st, gb_u64 bin) -> bool {
        gb_u32 b0 = anc_bloom_bit(st, bin);
        if ((s_anc_bloom[b0 >> 5U] & (1U << (b0 & 31U))) != 0U) return true;
        if (bin > 0ULL) {
            gb_u32 bm = anc_bloom_bit(st, bin - 1ULL);
            if ((s_anc_bloom[bm >> 5U] & (1U << (bm & 31U))) != 0U) return true;
        }
        gb_u32 bp = anc_bloom_bit(st, bin + 1ULL);
        return (s_anc_bloom[bp >> 5U] & (1U << (bp & 31U))) != 0U;
    };

    // Phase 0A (s185A): Direct per-piece anchor scan into s_bloom + 2048-bit 2-MiB s_anc_bloom (zero binary search!)
    for (gb_u32 pi = 0U; pi < n_anc_p; ++pi) {
        SeedPiece sp = seed_in[s_p_ord[pi]];
        gb_u32 nr = gb_u32(sp.n_rep());
        for (gb_u32 k = lane; k < nr; k += 32U) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + gb_u64(k), meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) {
                s_bail = 1U;
            } else {
                gb_u32 left_fr = (pst == 0U) ? 0U : 1U;
                gb_u32 m       = (sp.i_frag() == left_fr) ? 0U : 1U;
                gb_u64 g_loc   = 0ULL;
                bool ok_loc    = false;
                if (pg < sj_lim) {
                    g_loc = pg; ok_loc = true;
                } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                    gb_u64 sj_off = pg - sj_lim;
                    gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                    if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                        gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                        if (isj < meta.sjdb_n) { g_loc = sj_table[isj].d_start + sj1; ok_loc = true; }
                    }
                }
                if (ok_loc) {
                    gb_u32 bit = bloom_bit(pst, g_loc >> 19ULL);
                    atomicOr(&s_bloom[m][bit >> 5U], 1U << (bit & 31U));
                    gb_u32 abit = anc_bloom_bit(pst, g_loc >> 21ULL);
                    atomicOr(&s_anc_bloom[abit >> 5U], 1U << (abit & 31U));
                }
            }
        }
    }
    __syncthreads();

    // Phase 0B (s185A): Single-pass non-anchor filter via s_anc_bloom + deterministic warp-ballot compaction into s_na_pk!
    gb_u32 na_cnt = 0U;
    gb_u32 na_ovf = 0U;
    if (s_bail == 0U && n_anc_p > 0U) {
        for (gb_u32 pi = n_anc_p; pi < n_p; ++pi) {
            SeedPiece sp = seed_in[s_p_ord[pi]];
            gb_u32 nr = gb_u32(sp.n_rep());
            for (gb_u32 base_k = 0U; base_k < nr; base_k += 32U) {
                gb_u32 k = base_k + lane;
                bool anc_hit = false;
                if (k < nr) {
                    gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + gb_u64(k), meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) {
                        s_bail = 1U;
                    } else {
                        gb_u64 g_loc = 0ULL;
                        bool ok_loc  = false;
                        if (pg < sj_lim) {
                            g_loc = pg; ok_loc = true;
                        } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                            gb_u64 sj_off = pg - sj_lim;
                            gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                            if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                                gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                                if (isj < meta.sjdb_n) { g_loc = sj_table[isj].d_start + sj1; ok_loc = true; }
                            }
                        }
                        if (ok_loc && anc_bloom_has(pst, g_loc >> 21ULL)) {
                            anc_hit = true;
                            gb_u32 left_fr = (pst == 0U) ? 0U : 1U;
                            gb_u32 m       = (sp.i_frag() == left_fr) ? 0U : 1U;
                            gb_u32 bit = bloom_bit(pst, g_loc >> 19ULL);
                            atomicOr(&s_bloom[m][bit >> 5U], 1U << (bit & 31U));
                            gb_u32 abit = anc_bloom_bit(pst, g_loc >> 21ULL);
                            atomicOr(&s_anc_bloom[abit >> 5U], 1U << (abit & 31U));
                        }
                    }
                }
                gb_u32 keep_mask = gpubio_ballot32(anc_hit ? 1 : 0);
                if (keep_mask != 0U && na_ovf == 0U) {
                    gb_u32 n_keep = gpubio_popcount32(keep_mask);
                    if (na_cnt + n_keep <= 128U) {
                        if (anc_hit) {
                            gb_u32 off = gpubio_popcount32(keep_mask & ((1U << lane) - 1U));
                            s_na_pk[na_cnt + off] = (pi << 20U) | k;
                        }
                        na_cnt += n_keep;
                    } else {
                        na_ovf = 1U;
                    }
                }
            }
        }
    }
    __syncthreads();
    if (prof_on) { unsigned long long t1 = (unsigned long long)clock64(); p_c0 += (t1 - t_start); t_start = t1; p_raw += tot_raw; }
    if (s_bail != 0U) { __syncthreads(); continue; }

    // Phase 1 (s185A): Direct per-piece Anchor + Compacted Non-Anchor SA Resolution with Warp-Ballot Skip
    auto resolve_pe_hit = [&](const SeedPiece& sp, gb_u32 k, gb_u8 is_anc, bool check_anc) -> SmHit {
        SmHit h{};
        h.valid = 0U;
        h.bad_fatal = 0U;
        h.is_anc = is_anc;
        gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + gb_u64(k), meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
        gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
        if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) {
            h.bad_fatal = 1U;
            return h;
        }
        gb_u32 left_fr = (pst == 0U) ? 0U : 1U;
        gb_u32 len_L   = (pst == 0U) ? l_m0 : l_m1;
        gb_u32 r_off_R = len_L + 1U;
        gb_u32 pfrag   = sp.i_frag();
        gb_u32 m       = (pfrag == left_fr) ? 0U : 1U;
        if ((m == 0U && pr + gb_u64(sp.length) > gb_u64(len_L)) ||
            (m == 1U && (pr < gb_u64(r_off_R) || pr + gb_u64(sp.length) > gb_u64(l_read)))) {
            h.bad_fatal = 1U;
            return h;
        }
        gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
        if (pg < sj_lim) {
            if (check_anc && !anc_bloom_has(pst, pg >> 21ULL)) return h;
            bool pair_ok = bloom_has(1U - m, pst, pg >> 19ULL) || (is_anc == 0U && bloom_has(m, pst, pg >> 19ULL));
            if (pair_ok) {
                h.valid = 1U; h.is_gen = 1U; h.g_loc = pg; h.pg = pg; h.loc_r = gb_u16(loc_r);
                h.plen = gb_u16(sp.length); h.pst = gb_u8(pst); h.pfrag = gb_u8(m);
            } else if (is_anc != 0U) {
                s_has_single_bloom = 1U;
                atomicMax(&s_max_single_len[pfrag], gb_u32(sp.length));
            }
        } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
            gb_u64 sj_off = pg - sj_lim;
            gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
            if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                if (isj >= meta.sjdb_n) {
                    h.bad_fatal = 1U;
                } else {
                    SjdbEntry sje = sj_table[isj];
                    gb_u64 g_loc = sje.d_start + sj1;
                    if (check_anc && !anc_bloom_has(pst, g_loc >> 21ULL)) return h;
                    bool pair_ok = bloom_has(1U - m, pst, g_loc >> 19ULL) || (is_anc == 0U && bloom_has(m, pst, g_loc >> 19ULL));
                    if (pair_ok) {
                        h.valid = 1U; h.is_gen = 0U; h.g_loc = g_loc; h.pg = sje.d_start; h.a_start = sje.a_start;
                        h.loc_r = gb_u16(loc_r); h.isj = isj; h.sj1 = gb_u16(sj1); h.plen = gb_u16(sp.length);
                        h.pst = gb_u8(pst); h.pfrag = gb_u8(m);
                        h.sj_mot = sje.motif; h.sh_l = sje.shift_l; h.sh_r = sje.shift_r;
                    } else if (is_anc != 0U) {
                        s_has_single_bloom = 1U;
                        atomicMax(&s_max_single_len[pfrag], gb_u32(sp.length));
                    }
                }
            }
        }
        return h;
    };
    auto process_warp_hits = [&](const SmHit& h, unsigned long long t_sa0) {
        gb_u32 hit_mask = gpubio_ballot32((h.valid != 0U || h.bad_fatal != 0U) ? 1 : 0);
        if (hit_mask == 0U) {
            if (prof_on) p_c1s += ((unsigned long long)clock64() - t_sa0);
            return;
        }
        if (h.valid != 0U || h.bad_fatal != 0U) s_hits[lane] = h;
        __syncthreads();
        unsigned long long t_sa1 = prof_on ? (unsigned long long)clock64() : 0ULL;
        if (prof_on) p_c1s += (t_sa1 - t_sa0);
        if (lane == 0U) {
            gb_u32 m_it = hit_mask;
            while (m_it != 0U) {
                gb_u32 ci_h = gpubio_ctz32(m_it);
                m_it &= (m_it - 1U);
                const SmHit& hh = s_hits[ci_h];
                if (hh.bad_fatal != 0U) { s_bail = 1U; break; }
                if (hh.valid == 0U) continue;
                gb_u32 hit_w = kMaxCand;
                gb_u32 match_cnt = 0U;
                for (gb_u32 wi = 0U; wi < s_c_cnt; ++wi) {
                    if (s_win[wi].str == hh.pst &&
                        hh.g_loc + 655360ULL >= s_win[wi].get_win_min() &&
                        hh.g_loc <= s_win[wi].get_win_max() + 655360ULL) {
                        hit_w = wi;
                        if (++match_cnt >= 2U) break;
                    }
                }
                if (match_cnt >= 2U) { s_bail = 1U; break; }
                if (match_cnt == 1U) {
                    if (hh.g_loc < s_win[hit_w].get_win_min()) s_win[hit_w].set_win_min(hh.g_loc);
                    if (hh.g_loc > s_win[hit_w].get_win_max()) s_win[hit_w].set_win_max(hh.g_loc);
                } else {
                    if (hh.is_anc == 0U) continue; // Exact STAR assign2: non-anchor (nr>50) NEVER creates a new window!
                    if (s_c_cnt >= kMaxCand) { s_bail = 1U; break; }
                    hit_w = s_c_cnt++;
                    SmWinAcc& nw = s_win[hit_w];
                    nw.anc_g = hh.g_loc;
                    nw.win_min_off = 0;
                    nw.win_max_off = 0;
                    nw.str   = hh.pst;
                    nw.conflict = 0U;
                    nw.g_cnt[0] = 0U; nw.g_cnt[1] = 0U;
                    nw.sj_cnt[0] = 0U; nw.sj_cnt[1] = 0U;
                    nw.has_edge_sj[0] = 0U; nw.has_edge_sj[1] = 0U;
                    nw.has_any[0] = 0U; nw.has_any[1] = 0U;
                }
                SmWinAcc& w = s_win[hit_w];

                gb_u32 m = hh.pfrag;
                w.has_any[m] = 1U;
                auto add_diag = [&](gb_u64 gl, gb_u16 r0, gb_u16 r1) {
                    gb_u8 gc = w.g_cnt[m];
                    int gl_off = (int)((long long)gl - (long long)w.anc_g);
                    for (gb_u8 di = 0U; di < gc && di < kMaxWinDiag; ++di) {
                        if (w.g_c_off[m][di] == gl_off) {
                            if (gb_u8(r0) < w.g_rmin[m][di]) w.g_rmin[m][di] = gb_u8(r0);
                            if (gb_u8(r1) > w.g_rmax[m][di]) w.g_rmax[m][di] = gb_u8(r1);
                            return;
                        }
                    }
                    if (gc < kMaxWinDiag) {
                        w.g_c_off[m][gc] = gl_off;
                        w.g_rmin[m][gc] = gb_u8(r0); w.g_rmax[m][gc] = gb_u8(r1);
                        w.g_cnt[m] = gc + 1U;
                    } else { w.g_cnt[m] = gb_u8(kMaxWinDiag + 1U); }
                };
                if (hh.is_gen != 0U) {
                    if (hh.pg < gb_u64(hh.loc_r)) { w.conflict = 1U; }
                    else { add_diag(hh.pg - gb_u64(hh.loc_r), hh.loc_r, gb_u16(hh.loc_r + hh.plen)); }
                } else {
                    gb_u32 m_len = (m == 0U) ? ((w.str == 0U) ? l_m0 : l_m1) : ((w.str == 0U) ? l_m1 : l_m0);
                    gb_u32 len_D = meta.sjdb_overhang - gb_u32(hh.sj1);
                    gb_u32 split_k = gb_u32(hh.loc_r) + len_D;
                    gb_u64 d_end = hh.pg + gb_u64(meta.sjdb_overhang);
                    gb_u64 g1    = hh.a_start;
                    const gb_u32 rt_sjdb_ov = (params.align_sjdb_overhang_min > 0U) ? params.align_sjdb_overhang_min : 3U;
                    const gb_u64 rt_imax    = (params.align_intron_max > 0U) ? gb_u64(params.align_intron_max) : 655360ULL;
                    if (hh.sj_mot == 0U || d_end >= g1 || (g1 - d_end) > rt_imax) {
                        w.conflict = 1U;
                    } else if (split_k < rt_sjdb_ov || split_k + rt_sjdb_ov > m_len) {
                        if (rt_sjdb_ov > 3U && split_k >= 3U && split_k + 3U <= m_len) { w.conflict = 1U; }
                        w.has_edge_sj[m] = 1U;
                        bool use_acc = (split_k < rt_sjdb_ov);
                        gb_u64 h_r0  = use_acc ? gb_u64(split_k) : gb_u64(hh.loc_r);
                        gb_u64 h_len = use_acc ? (gb_u64(hh.loc_r) + gb_u64(hh.plen) - gb_u64(split_k)) : (gb_u64(split_k) - gb_u64(hh.loc_r));
                        gb_u64 h_pg  = use_acc ? g1 : (d_end - gb_u64(len_D));
                        if (h_len > 0ULL && h_pg >= h_r0) {
                            add_diag(h_pg - h_r0, gb_u16(h_r0), gb_u16(h_r0 + h_len));
                        }
                    } else if (d_end < gb_u64(split_k)) {
                        w.conflict = 1U;
                    } else {
                        gb_u16 r0 = hh.loc_r, r1 = gb_u16(hh.loc_r + hh.plen);
                        gb_u8 sc = w.sj_cnt[m];
                        bool seen = false;
                        for (gb_u8 si = 0U; si < sc && si < kMaxWinSj; ++si) {
                            if (w.sj_id[m][si] == hh.isj && w.get_sj_sp(m, si) == gb_u16(split_k)) {
                                gb_u16 cur_rmin = w.get_sj_rmin(m, si);
                                gb_u16 cur_rmax = w.get_sj_rmax(m, si);
                                if (r0 < cur_rmin) cur_rmin = r0;
                                if (r1 > cur_rmax) cur_rmax = r1;
                                w.set_sj_pk(m, si, gb_u16(split_k), cur_rmin, cur_rmax);
                                seen = true; break;
                            }
                        }
                        if (!seen) {
                            if (sc < kMaxWinSj) {
                                w.sj_id[m][sc] = hh.isj;
                                w.set_sj_pk(m, sc, gb_u16(split_k), r0, r1);
                                w.sj_cnt[m] = sc + 1U;
                            } else {
                                w.conflict = 1U;
                            }
                        }
                    }
                }
            }
        }
        if (prof_on) p_c1c += ((unsigned long long)clock64() - t_sa1);
        __syncthreads();
    };

    // Phase 1A: Anchors (direct per-piece, zero binary search)
    for (gb_u32 pi = 0U; pi < n_anc_p && s_bail == 0U; ++pi) {
        SeedPiece sp = seed_in[s_p_ord[pi]];
        gb_u32 nr = gb_u32(sp.n_rep());
        for (gb_u32 base_k = 0U; base_k < nr && s_bail == 0U; base_k += 32U) {
            unsigned long long t_sa0 = prof_on ? (unsigned long long)clock64() : 0ULL;
            gb_u32 k = base_k + lane;
            SmHit h{};
            if (k < nr) h = resolve_pe_hit(sp, k, 1U, false);
            process_warp_hits(h, t_sa0);
        }
    }
    // Phase 1B: Non-Anchors (compacted s_na_pk replay when !na_ovf, else anc_bloom-filtered direct loop)
    if (s_bail == 0U && s_c_cnt > 0U && n_anc_p < n_p) {
        if (na_ovf == 0U) {
            for (gb_u32 base_i = 0U; base_i < na_cnt && s_bail == 0U; base_i += 32U) {
                unsigned long long t_sa0 = prof_on ? (unsigned long long)clock64() : 0ULL;
                gb_u32 ii = base_i + lane;
                SmHit h{};
                if (ii < na_cnt) {
                    gb_u32 pk = s_na_pk[ii];
                    SeedPiece sp = seed_in[s_p_ord[pk >> 20U]];
                    h = resolve_pe_hit(sp, pk & 0xFFFFFU, 0U, false);
                }
                process_warp_hits(h, t_sa0);
            }
        } else {
            for (gb_u32 pi = n_anc_p; pi < n_p && s_bail == 0U; ++pi) {
                SeedPiece sp = seed_in[s_p_ord[pi]];
                gb_u32 nr = gb_u32(sp.n_rep());
                for (gb_u32 base_k = 0U; base_k < nr && s_bail == 0U; base_k += 32U) {
                    unsigned long long t_sa0 = prof_on ? (unsigned long long)clock64() : 0ULL;
                    gb_u32 k = base_k + lane;
                    SmHit h{};
                    if (k < nr) h = resolve_pe_hit(sp, k, 0U, true);
                    process_warp_hits(h, t_sa0);
                }
            }
        }
    }
    if (s_bail != 0U) { if (lane == 0U) summaries[r_idx].fast_pad = 1U; __syncthreads(); continue; }
    if ((s_skip_frag_mask & 7U) != 0U) { if (lane == 0U) summaries[r_idx].fast_pad = 2U; __syncthreads(); continue; }

    // Phase 2A (Strike 41 + s167A + s170A): 32x Parallel Exact Multi-Isoform Solver (defer P2d Kadane UB!)
    const gb_u32 c_cnt = s_c_cnt;
    const bool use_sm_seq = (l_read <= 512U);
    if (lane == 0U) { s_loc2_cnt = 0U; s_p2a_flags = 0U; }
    if (use_sm_seq) {
        const gb_u8* rs_gl = seq_flat + read_off;
        for (gb_u32 i = lane; i < l_read; i += 32U) {
            gb_u8 b = rs_gl[i];
            s_seq[0][i] = b;
            s_seq[1][l_read - 1U - i] = complement_base(b);
        }
        if (lane < 8U) {
            s_seq[0][l_read + lane] = 0U;
            s_seq[1][l_read + lane] = 0U;
        }
    }
    __syncthreads();
    if (prof_on) { p_cc += c_cnt; t_start = (unsigned long long)clock64(); }
    for (gb_u32 wi_p2 = lane; wi_p2 < c_cnt; wi_p2 += 32U) {
        const SmWinAcc& w = s_win[wi_p2];
        SmLaneRes lr{};
        lr.state = 3U;
        lr.score_val = 5;
        lr.loc2_idx = 0xFFU; // 1=conflict, 2=g_cnt>4, 3=geom, 4=tie, 5=mm_fail
        if (w.has_any[0] == 0U || w.has_any[1] == 0U) {
            lr.state = 0U;
        } else {
            const gb_u32 w_str   = w.str;
            const gb_u32 len_L   = (w_str == 0U) ? l_m0 : l_m1;
            const gb_u32 len_R   = (w_str == 0U) ? l_m1 : l_m0;
            const gb_u32 r_off_R = len_L + 1U;
            const bool   v64     = (kflags.use_vec64 != 0U);
            const gb_u8* r_seq_base = use_sm_seq ? s_seq[w_str] : seq_flat;
            const gb_u64 r_seq_off  = use_sm_seq ? 0ULL : read_off;
            const gb_u32 r_seq_str  = use_sm_seq ? 0U : w_str;
            auto r_base = [&](gb_u32 pos) -> gb_u8 {
                if (use_sm_seq) return r_seq_base[pos];
                const gb_u8* rs_fb = seq_flat + read_off;
                return (w_str == 0U) ? rs_fb[pos] : complement_base(rs_fb[l_read - 1U - pos]);
            };
            bool clean_ok = (w.conflict == 0U);
            if (!clean_ok) lr.score_val = 1;

            // Strike 66B: Exact top-3 candidates per mate (0=unspliced, 1=1-SJ, 2=2-SJ) using raw_sc
            using MateCand = MmMateCand;
            MateCand mc[2][3];
            gb_u8    mc_n[2] = {0U, 0U};
            const int rt_mm_range = (params.out_filter_multimap_score_range > 0U) ? int(params.out_filter_multimap_score_range) : 1;
            int      t_sc[2] = {-1000000, -1000000};
            gb_u16   m_sj_fail[2] = {0U, 0U};
            gb_u8    m_sj2_fail_mm[2] = {255U, 255U};
            gb_u16   m_sj_fail_intron[2] = {0U, 0U};
            gb_u8    m_sj_fmm[2][kMaxWinSj];
            gb_u8    m_sj_fcl[2][kMaxWinSj];
            gb_u8    m_sj_fcr[2][kMaxWinSj];

            if (clean_ok) {
                for (int m = 0; m < 2; ++m) {
                    if (w.g_cnt[m] > kMaxWinDiag || w.sj_cnt[m] > kMaxWinSj) { clean_ok = false; lr.score_val = 2; break; }
                    gb_u32 r_moff = (m == 0) ? 0U : r_off_R;
                    gb_u32 m_len  = (m == 0) ? len_L : len_R;
                    auto record_cand = [&](int raw_sc, gb_u8 tp, gb_u64 g0, gb_u64 g1, gb_u64 g2,
                                           gb_u64 /*m_beg*/, gb_u64 /*m_end*/,
                                           gb_u32 i1, gb_u32 i2, gb_u16 sp1, gb_u16 sp2,
                                           gb_u8 mm, gb_u8 cl, gb_u8 cr) {
                        int g0_o = (int)((long long)g0 - (long long)w.anc_g);
                        int g1_o = (tp >= 1U) ? (int)((long long)g1 - (long long)w.anc_g) : 0;
                        int g2_o = (tp >= 2U) ? (int)((long long)g2 - (long long)w.anc_g) : 0;
                        MateCand c{raw_sc, g0_o, g1_o, g2_o, i1, i2, sp1, sp2, tp, mm, cl, cr};
                        auto better = [&](const MateCand& a, const MateCand& b) -> bool {
                            if (a.raw_sc != b.raw_sc) return a.raw_sc > b.raw_sc;
                            gb_u64 ab = a.get_beg(w.anc_g), ae = a.get_end(w.anc_g, m_len);
                            gb_u64 bb = b.get_beg(w.anc_g), be = b.get_end(w.anc_g, m_len);
                            gb_u64 ga = (ae > ab) ? (ae - ab) : 1ULL;
                            gb_u64 gb = (be > bb) ? (be - bb) : 1ULL;
                            return ga < gb;
                        };
                        gb_u8 n = mc_n[m];
                        if (n < 3U) {
                            gb_u8 pos = n;
                            while (pos > 0U && better(c, mc[m][pos - 1U])) { mc[m][pos] = mc[m][pos - 1U]; --pos; }
                            mc[m][pos] = c;
                            mc_n[m] = n + 1U;
                        } else if (better(c, mc[m][2])) {
                            if (mc[m][2].raw_sc > t_sc[m]) t_sc[m] = mc[m][2].raw_sc;
                            gb_u8 pos = 2U;
                            while (pos > 0U && better(c, mc[m][pos - 1U])) { mc[m][pos] = mc[m][pos - 1U]; --pos; }
                            mc[m][pos] = c;
                        } else if (raw_sc > t_sc[m]) {
                            t_sc[m] = raw_sc;
                        }
                    };
                    // A. Unspliced candidates (up to kMaxWinDiag diagonals, exact per-diagonal rmin/rmax soft-clipping)
                    const gb_u32 contig_max_clip = (w.g_cnt[m] == 1U && w.sj_cnt[m] == 0U) ? 120U : ((w.sj_cnt[m] == 0U) ? 60U : 10U);
                    for (gb_u8 di = 0U; di < w.g_cnt[m]; ++di) {
                        gb_u64 g0 = w.get_gc(m, di);
                        if (g0 + gb_u64(m_len) > sj_lim) continue;
                        gb_u8 mm = 0U, cl = 0U, cr = 0U;
                        bool ok_c = check_contig_segment_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                            r_moff, g0, m_len, w.g_rmin[m][di], w.g_rmax[m][di], v64, mm, cl, cr, contig_max_clip);
                        if (!ok_c && w.sj_cnt[m] == 0U) {
                            ok_c = check_contig_kadane_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                          r_moff, g0, m_len, w.g_rmin[m][di], w.g_rmax[m][di], mm, cl, cr, contig_max_clip);
                        }
                        if (ok_c) {
                            int raw_sc = int(m_len) - int(cl) - int(cr) - 2 * int(mm);
                            record_cand(raw_sc, 0U, g0, 0ULL, 0ULL, g0 + gb_u64(cl), g0 + gb_u64(m_len - cr),
                                        kNoSjId, kNoSjId, 0U, 0U, mm, cl, cr);
                        }
                    }
                    // B. 1-SJ candidates (up to kMaxWinSj SJs/mate, exact exon-scoped rmin/rmax soft-clipping)
                    gb_u8 sjc = w.sj_cnt[m];
                    const gb_u32 sj1_max_clip = (sjc == 1U) ? 60U : 10U;
                    gb_u16 sj_fail_mask = 0U;
                    gb_u16 sj_fail_intron = 0U;
                    for (gb_u8 si = 0U; si < sjc; ++si) {
                        gb_u32 id1 = w.sj_id[m][si];
                        gb_u16 sp1 = w.get_sj_sp(m, si);
                        SjdbEntry e1 = sj_table[id1];
                        gb_u64 g0 = e1.d_start + gb_u64(meta.sjdb_overhang) - gb_u64(sp1);
                        gb_u64 g1 = e1.a_start;
                        if (g1 + gb_u64(m_len - sp1) > sj_lim) { sj_fail_mask |= gb_u16(1U << si); continue; }
                        gb_u16 rmin1 = w.get_sj_rmin(m, si), rmax1 = w.get_sj_rmax(m, si);
                        for (gb_u8 di = 0U; di < w.g_cnt[m]; ++di) {
                            if (w.get_gc(m, di) == g0 && w.g_rmin[m][di] < rmin1) rmin1 = w.g_rmin[m][di];
                            if (w.get_gc(m, di) + gb_u64(sp1) == g1 && w.g_rmax[m][di] > rmax1) rmax1 = w.g_rmax[m][di];
                        }
                        gb_u8 mm = 0U, cl = 0U, cr = 0U, fcode = 0U;
                        bool ok_s1 = check_spliced_mate_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                           r_moff, m_len, sp1, g0, g1, e1.motif, false,
                                                           rmin1, rmax1, v64, mm, cl, cr, e1.shift_l, e1.shift_r, false, false, sj1_max_clip, &fcode, rt_mm_range);
                        if (!ok_s1 && fcode == 0U && sjc == 1U) {
                            ok_s1 = check_spliced_kadane_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                            r_moff, m_len, sp1, g0, g1, e1.motif, mm, cl, cr, sj1_max_clip, rt_mm_range);
                        }
                        if (ok_s1) {
                            int raw_sc = int(m_len) - int(cl) - int(cr) - 2 * int(mm) + 2;
                            record_cand(raw_sc, 1U, g0, g1, 0ULL, g0 + gb_u64(cl), g1 + gb_u64(m_len - sp1 - cr),
                                        id1, kNoSjId, sp1, 0U, mm, cl, cr);
                        } else {
                            sj_fail_mask |= gb_u16(1U << si);
                            if (fcode == 1U) {
                                sj_fail_intron |= gb_u16(1U << si);
                                m_sj_fmm[m][si] = mm;
                                m_sj_fcl[m][si] = cl;
                                m_sj_fcr[m][si] = cr;
                            }
                        }
                    }
                    // C. 2-SJ chained candidates (exact 3-exon chain when sjc >= 2)
                    gb_u8 sj2_min_fail_mm = 255U;
                    if (sjc >= 2U) {
                        const gb_u32 sj2_max_clip = (sjc <= 4U) ? 60U : 10U;
                        for (gb_u8 si = 0U; si < sjc; ++si) {
                            gb_u32 id1 = w.sj_id[m][si];
                            gb_u16 sp1 = w.get_sj_sp(m, si);
                            SjdbEntry e1 = sj_table[id1];
                            gb_u64 g0 = e1.d_start + gb_u64(meta.sjdb_overhang) - gb_u64(sp1);
                            gb_u64 g1 = e1.a_start;
                            for (gb_u8 sj = 0U; sj < sjc; ++sj) {
                                if (sj == si || w.get_sj_sp(m, sj) < sp1 + 3U) continue;
                                gb_u32 id2 = w.sj_id[m][sj];
                                gb_u16 sp2 = w.get_sj_sp(m, sj);
                                SjdbEntry e2 = sj_table[id2];
                                gb_u64 mid_d_end = e2.d_start + gb_u64(meta.sjdb_overhang);
                                gb_u32 mid_len   = gb_u32(sp2 - sp1);
                                if (mid_d_end <= g1 || (mid_d_end - g1) != gb_u64(mid_len)) continue;
                                gb_u64 g2 = e2.a_start;
                                if (g2 + gb_u64(m_len - sp2) > sj_lim) { sj2_min_fail_mm = 0U; continue; }
                                gb_u16 rmin2 = w.get_sj_rmin(m, si), rmax2 = w.get_sj_rmax(m, sj);
                                for (gb_u8 di = 0U; di < w.g_cnt[m]; ++di) {
                                    if (w.get_gc(m, di) == g0 && w.g_rmin[m][di] < rmin2) rmin2 = w.g_rmin[m][di];
                                    if (w.get_gc(m, di) + gb_u64(sp2) == g2 && w.g_rmax[m][di] > rmax2) rmax2 = w.g_rmax[m][di];
                                }
                                gb_u8 mm = 0U, cl = 0U, cr = 0U;
                                bool ok_s2 = check_spliced2_mate_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                                    r_moff, m_len, sp1, sp2, g0, g1, g2, e1.motif, e2.motif,
                                                                    rmin2, rmax2, v64, mm, cl, cr, sj2_max_clip, 10U, rt_mm_range);
                                if (!ok_s2 && w.sj_cnt[m] <= 4U) {
                                    ok_s2 = check_spliced2_kadane_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                                     r_moff, m_len, sp1, sp2, g0, g1, g2, e1.motif, e2.motif,
                                                                     mm, cl, cr, sj2_max_clip, rt_mm_range);
                                }
                                if (ok_s2) {
                                    int raw_sc = int(m_len) - int(cl) - int(cr) - 2 * int(mm) + 4;
                                    record_cand(raw_sc, 2U, g0, g1, g2, g0 + gb_u64(cl), g2 + gb_u64(m_len - sp2 - cr),
                                                id1, id2, sp1, sp2, mm, cl, cr);
                                } else {
                                    // Strike 69A: Track exact min raw MM of failed 2-SJ chains (vs winner MM+clip budget!)
                                    const gb_u8* G2  = g1_base + meta.g_pad_offset;
                                    gb_u32 mm2 = 0U;
                                    for (gb_u32 jj = 0U; jj < gb_u32(sp1) && mm2 < 12U; ++jj) {
                                        gb_u8 rv = r_base(r_moff + jj);
                                        if (rv != G2[g0 + jj]) ++mm2;
                                    }
                                    for (gb_u32 jj = gb_u32(sp1); jj < gb_u32(sp2) && mm2 < 12U; ++jj) {
                                        gb_u8 rv = r_base(r_moff + jj);
                                        if (rv != G2[g1 + (jj - gb_u32(sp1))]) ++mm2;
                                    }
                                    for (gb_u32 jj = gb_u32(sp2); jj < m_len && mm2 < 12U; ++jj) {
                                        gb_u8 rv = r_base(r_moff + jj);
                                        if (rv != G2[g2 + (jj - gb_u32(sp2))]) ++mm2;
                                    }
                                    if (gb_u8(mm2) < sj2_min_fail_mm) sj2_min_fail_mm = gb_u8(mm2);
                                }
                            }
                        }
                    }
                    m_sj_fail[m] = sj_fail_mask;
                    m_sj_fail_intron[m] = sj_fail_intron;
                    m_sj2_fail_mm[m] = sj2_min_fail_mm;
                    if (mc_n[m] == 0U) {
                        clean_ok = false;
                        lr.score_val = (w.sj_cnt[m] >= 1U) ? 11 : ((w.g_cnt[m] >= 2U) ? 10 : 5);
                        break;
                    }
                }
            }

            // Strike 57A: Exact 2x2 pair scoring with exact STAR pair_gpen (eliminates fake mate_gpen ties!)
            gb_u8  b_type[2] = {0U, 0U};
            gb_u64 m_g0[2] = {0ULL, 0ULL}, m_g1[2] = {0ULL, 0ULL}, m_g2[2] = {0ULL, 0ULL};
            gb_u32 s1_id[2] = {kNoSjId, kNoSjId}, s2_id[2] = {kNoSjId, kNoSjId};
            gb_u16 s1_sp[2] = {0U, 0U}, s2_sp[2] = {0U, 0U};
            gb_u8  b_mm[2] = {0U, 0U}, b_cl[2] = {0U, 0U}, b_cr[2] = {0U, 0U};
            int    pair_best_sc = -1000000;
            int    pair_sec_sc  = -1000000;
            int    pair_thd_sc  = -1000000;
            gb_u8  win_i0 = 0U, win_i1 = 0U;
            gb_u8  sec_i0 = 0U, sec_i1 = 0U;
            bool   emit_tie2 = false;

            if (clean_ok) {
                bool found_pair = false;
                for (gb_u8 i0 = 0U; i0 < mc_n[0]; ++i0) {
                    const MateCand& c0 = mc[0][i0];
                    const gb_u64 c0_b = c0.get_beg(w.anc_g), c0_e = c0.get_end(w.anc_g, len_L);
                    for (gb_u8 i1 = 0U; i1 < mc_n[1]; ++i1) {
                        const MateCand& c1 = mc[1][i1];
                        const gb_u64 c1_b = c1.get_beg(w.anc_g), c1_e = c1.get_end(w.anc_g, len_R);
                        if (c0_b > c1_b + gb_u64(c0.cl) || c0_e > c1_e + gb_u64(c1.cr) || c1_e <= c0_b) continue;
                        gb_u64 pg = (c1_e > c0_b) ? (c1_e - c0_b) : 1ULL;
                        int gp = -int(ceilf(log2f(float(pg)) * -0.25f - 0.5f));
                        if (gp < 0) gp = 0;
                        int psc = c0.raw_sc + c1.raw_sc - gp;
                        if (!found_pair || psc > pair_best_sc) {
                            if (found_pair) {
                                if (pair_sec_sc > pair_thd_sc) pair_thd_sc = pair_sec_sc;
                                pair_sec_sc = pair_best_sc;
                                sec_i0 = win_i0; sec_i1 = win_i1;
                            }
                            pair_best_sc = psc;
                            win_i0 = i0; win_i1 = i1;
                            found_pair = true;
                        } else if (psc > pair_sec_sc) {
                            if (pair_sec_sc > pair_thd_sc) pair_thd_sc = pair_sec_sc;
                            pair_sec_sc = psc;
                            sec_i0 = i0; sec_i1 = i1;
                        } else if (psc > pair_thd_sc) {
                            pair_thd_sc = psc;
                        }
                    }
                }
                if (!found_pair) {
                    // Preserve top-1 coords for rev_imp check in state==2U
                    m_g0[0] = mc[0][0].get_g0(w.anc_g); m_g0[1] = mc[1][0].get_g0(w.anc_g);
                    clean_ok = false; lr.score_val = 3;
                } else {
                    const MateCand& w0 = mc[0][win_i0];
                    const MateCand& w1 = mc[1][win_i1];
                    b_type[0] = w0.tp; m_g0[0] = w0.get_g0(w.anc_g); m_g1[0] = w0.get_g1(w.anc_g); m_g2[0] = w0.get_g2(w.anc_g);
                    s1_id[0] = w0.i1; s2_id[0] = w0.i2; s1_sp[0] = w0.sp1; s2_sp[0] = w0.sp2;
                    b_mm[0] = w0.mm; b_cl[0] = w0.cl; b_cr[0] = w0.cr;
                    b_type[1] = w1.tp; m_g0[1] = w1.get_g0(w.anc_g); m_g1[1] = w1.get_g1(w.anc_g); m_g2[1] = w1.get_g2(w.anc_g);
                    s1_id[1] = w1.i1; s2_id[1] = w1.i2; s1_sp[1] = w1.sp1; s2_sp[1] = w1.sp2;
                    b_mm[1] = w1.mm; b_cl[1] = w1.cl; b_cr[1] = w1.cr;

                    // Strike 88: Unlock emit_tie2 for exact 2-way same-window ties (isoforms or clean 2-copy pairs)
                    // while preserving outFilterMultimapScoreRange=1 guard for >=3-way ties or indel-close pairs.
                    if (rt_mm_range >= 2 && (b_type[0] >= 1U || b_type[1] >= 1U)) {
                        clean_ok = false; lr.score_val = 6;
                    } else if ((t_sc[0] + (w0.tp == 0U ? rt_mm_range : (rt_mm_range + 2)) >= w0.raw_sc) ||
                        (t_sc[1] + (w1.tp == 0U ? rt_mm_range : (rt_mm_range + 2)) >= w1.raw_sc)) {
                        clean_ok = false; lr.score_val = 4;
                    } else if (pair_sec_sc + rt_mm_range >= pair_best_sc) {
                        const MateCand& q0 = mc[0][sec_i0];
                        const MateCand& q1 = mc[1][sec_i1];
                        const gb_u64 q0_g0 = q0.get_g0(w.anc_g), q1_g0 = q1.get_g0(w.anc_g);
                        gb_u64 dq0 = (q0_g0 > m_g0[0]) ? (q0_g0 - m_g0[0]) : (m_g0[0] - q0_g0);
                        gb_u64 dq1 = (q1_g0 > m_g0[1]) ? (q1_g0 - m_g0[1]) : (m_g0[1] - q1_g0);
                        bool indel_close_q = (q0.tp == 0U && w0.tp == 0U && dq0 > 0ULL && dq0 <= 20ULL) ||
                                             (q1.tp == 0U && w1.tp == 0U && dq1 > 0ULL && dq1 <= 20ULL);
                        if (!indel_close_q &&
                            (pair_thd_sc + rt_mm_range < pair_best_sc) &&
                            ((q0.mm + q1.mm) <= 10U) &&
                            ((q0.tp >= 1U || w0.tp >= 1U || q1.tp >= 1U || w1.tp >= 1U) ||
                             (w.g_cnt[0] <= 2U && w.g_cnt[1] <= 2U))) {
                            emit_tie2 = true;
                        } else {
                            clean_ok = false; lr.score_val = 4;
                        }
                    }
                }
            }

            if (clean_ok) {
                for (int m = 0; m < 2; ++m) {
                    gb_u32 r_moff = (m == 0) ? 0U : r_off_R;
                    gb_u32 m_len  = (m == 0) ? len_L : len_R;
                    gb_u8  sjc    = w.sj_cnt[m];
                    gb_u16 sj_fail_mask = m_sj_fail[m];
                    gb_u32 lim_sj2_mm = gb_u32(b_mm[m]) + ((gb_u32(b_cl[m]) + gb_u32(b_cr[m])) >> 1U) + ((b_type[m] == 0U) ? 3U : 2U) + gb_u32(rt_mm_range - 1);
                    if (m_sj2_fail_mm[m] != 255U && b_type[m] < 2U && ((b_cl[m] | b_cr[m]) != 0U || gb_u32(m_sj2_fail_mm[m]) < lim_sj2_mm)) { clean_ok = false; lr.score_val = 6; break; }
                    if (b_type[m] == 2U && sjc > 2U) {
                        bool can_chain3 = false;
                        for (gb_u8 sk = 0U; sk < sjc; ++sk) {
                            gb_u32 idk = w.sj_id[m][sk];
                            gb_u16 spk = w.get_sj_sp(m, sk);
                            if ((idk == s1_id[m] && spk == s1_sp[m]) || (idk == s2_id[m] && spk == s2_sp[m])) continue;
                            SjdbEntry ek = sj_table[idk];
                            if (spk + 3U <= s1_sp[m] && (ek.a_start + gb_u64(s1_sp[m] - spk)) == (m_g0[m] + gb_u64(s1_sp[m]))) { can_chain3 = true; break; }
                            if (spk >= s2_sp[m] + 3U && (ek.d_start + gb_u64(meta.sjdb_overhang)) == (m_g2[m] + gb_u64(spk - s2_sp[m]))) { can_chain3 = true; break; }
                            if (spk > s1_sp[m] && spk < s2_sp[m]) { can_chain3 = true; break; }
                            if ((ek.d_start + gb_u64(meta.sjdb_overhang)) == (m_g0[m] + gb_u64(spk))) { can_chain3 = true; break; }
                            if (spk <= s2_sp[m] && (ek.a_start + gb_u64(s2_sp[m] - spk)) == m_g2[m]) { can_chain3 = true; break; }
                        }
                        if (can_chain3) { clean_ok = false; lr.score_val = 6; break; }
                    }
                    // Strike 43 + 56B (0-DIFF guard): If any SJ candidate failed strict check_spliced_mate_mm,
                    // verify every failed SJ has >= lim_mm raw mismatches (works for BOTH unspliced & spliced winners!).
                    if (sj_fail_mask != 0U) {
                        const gb_u8* G_c  = g1_base + meta.g_pad_offset;
                        const bool clean0_pair = ((b_mm[0] | b_cl[0] | b_cr[0] | b_mm[1] | b_cl[1] | b_cr[1]) == 0U);
                        auto gpen_sj = [](gb_u64 gl) -> int {
                            int g = -int(ceilf(log2f(float(gl > 0ULL ? gl : 1ULL)) * -0.25f - 0.5f));
                            return (g < 0) ? 0 : g;
                        };
                        gb_u64 wb0 = mc[0][win_i0].get_beg(w.anc_g), we0 = mc[0][win_i0].get_end(w.anc_g, len_L);
                        gb_u64 wb1 = mc[1][win_i1].get_beg(w.anc_g), we1 = mc[1][win_i1].get_end(w.anc_g, len_R);
                        int gpen_pw = gpen_sj((we1 > wb0) ? (we1 - wb0) : 1ULL);
                        gb_u32 lim_mm_base = (((b_mm[m] | b_cl[m] | b_cr[m]) == 0U)
                                           ? ((b_type[m] >= 1U) ? 1U : 2U)
                                           : (gb_u32(b_mm[m]) + ((gb_u32(b_cl[m]) + gb_u32(b_cr[m])) >> 1U) + ((b_type[m] == 0U) ? 2U : 1U))) + gb_u32(rt_mm_range - 1);
                        for (gb_u8 si = 0U; si < sjc && clean_ok; ++si) {
                            if ((sj_fail_mask & gb_u16(1U << si)) == 0U) continue;
                            gb_u32 cid = w.sj_id[m][si];
                            gb_u16 csp = w.get_sj_sp(m, si);
                            const gb_u32 rt_sjdb_ov2 = (params.align_sjdb_overhang_min > 0U) ? params.align_sjdb_overhang_min : 3U;
                            if (csp < rt_sjdb_ov2 || (m_len - csp) < rt_sjdb_ov2) continue;
                            if ((b_type[m] >= 1U && cid == s1_id[m] && csp == s1_sp[m]) ||
                                (b_type[m] == 2U && cid == s2_id[m] && csp == s2_sp[m])) continue;
                            SjdbEntry ce = sj_table[cid];
                            gb_u64 cg0 = ce.d_start + gb_u64(meta.sjdb_overhang) - gb_u64(csp);
                            gb_u64 cg1 = ce.a_start;
                            if (cg1 + gb_u64(m_len - csp) > sj_lim) { clean_ok = false; lr.score_val = 6; break; }
                            if (b_type[m] == 1U && csp != s1_sp[m]) {
                                if (cg0 == m_g0[m] || (cg1 + gb_u64(s1_sp[m])) == (m_g1[m] + gb_u64(csp))) {
                                    clean_ok = false; lr.score_val = 6; break;
                                }
                                if (csp + 3U <= s1_sp[m] && (cg1 + gb_u64(s1_sp[m] - csp)) == (m_g0[m] + gb_u64(s1_sp[m]))) {
                                    clean_ok = false; lr.score_val = 6; break;
                                }
                                if (csp >= s1_sp[m] + 3U && (ce.d_start + gb_u64(meta.sjdb_overhang)) == (m_g1[m] + gb_u64(csp - s1_sp[m]))) {
                                    clean_ok = false; lr.score_val = 6; break;
                                }
                            }
                            if ((m_sj_fail_intron[m] & gb_u16(1U << si)) != 0U && t_sc[1 - m] == -1000000) {
                                gb_u8 ce_mm = m_sj_fmm[m][si], ce_cl = m_sj_fcl[m][si], ce_cr = m_sj_fcr[m][si];
                                int raw_ce = int(m_len) - int(ce_cl) - int(ce_cr) - 2 * int(ce_mm) + 2;
                                gb_u64 ce_beg = cg0 + gb_u64(ce_cl);
                                gb_u64 ce_end = cg1 + gb_u64(m_len - csp - ce_cr);
                                bool dominated = true;
                                const gb_u32 om_len_sj = (m == 0) ? len_R : len_L;
                                for (gb_u8 io = 0U; io < mc_n[1 - m]; ++io) {
                                    const MateCand& om = mc[1 - m][io];
                                    const gb_u64 om_b = om.get_beg(w.anc_g), om_e = om.get_end(w.anc_g, om_len_sj);
                                    gb_u64 c0_b = (m == 0) ? ce_beg : om_b;
                                    gb_u64 c0_e = (m == 0) ? ce_end : om_e;
                                    gb_u8  c0_cl = (m == 0) ? ce_cl : om.cl;
                                    gb_u64 c1_b = (m == 0) ? om_b : ce_beg;
                                    gb_u64 c1_e = (m == 0) ? om_e : ce_end;
                                    gb_u8  c1_cr = (m == 0) ? om.cr : ce_cr;
                                    if (c0_b > c1_b + gb_u64(c0_cl) || c0_e > c1_e + gb_u64(c1_cr) || c1_e <= c0_b) continue;
                                    int psc_ce = raw_ce + om.raw_sc - gpen_sj(c1_e - c0_b);
                                    if (psc_ce + rt_mm_range >= pair_best_sc) { dominated = false; break; }
                                }
                                if (dominated) continue;
                            }
                            gb_u32 lim_mm = lim_mm_base;
                            if (clean0_pair) {
                                gb_u64 ce_end = cg1 + gb_u64(m_len - csp);
                                gb_u64 nb = (m == 0) ? ((cg0 < wb1) ? cg0 : wb1) : ((wb0 < cg0) ? wb0 : cg0);
                                gb_u64 ne = (m == 0) ? ((ce_end > we1) ? ce_end : we1) : ((we0 > ce_end) ? we0 : ce_end);
                                int gpen_ce = gpen_sj((ne > nb) ? (ne - nb) : 1ULL);
                                int ginc = (gpen_ce > gpen_pw) ? (gpen_ce - gpen_pw) : 0;
                                if (b_type[m] == 0U) {
                                    if (ginc > rt_mm_range + 2) continue;
                                    if (ginc > rt_mm_range && lim_mm > 1U) lim_mm = 1U;
                                } else {
                                    if (ginc > rt_mm_range) continue;
                                }
                            }
                            gb_u32 j_lo = (gb_u32(b_cl[m]) < gb_u32(csp)) ? gb_u32(b_cl[m]) : 0U;
                            gb_u32 j_hi = (m_len > gb_u32(b_cr[m]) && (m_len - gb_u32(b_cr[m])) > gb_u32(csp)) ? (m_len - gb_u32(b_cr[m])) : m_len;
                            gb_u32 alt_mm = 0U;
                            for (gb_u32 jj = j_lo; jj < gb_u32(csp) && alt_mm < lim_mm; ++jj) {
                                gb_u8 rv = r_base(r_moff + jj);
                                if (rv != G_c[cg0 + jj]) ++alt_mm;
                            }
                            for (gb_u32 jj = gb_u32(csp); jj < j_hi && alt_mm < lim_mm; ++jj) {
                                gb_u8 rv = r_base(r_moff + jj);
                                if (rv != G_c[cg1 + (jj - gb_u32(csp))]) ++alt_mm;
                            }
                            if (alt_mm < lim_mm) { clean_ok = false; lr.score_val = 7; break; }
                        }
                        if (!clean_ok) break;
                    }
                }
            }

            // Pair geometry + novel-SJ extra-diagonal guard
            const bool has_sj0 = (b_type[0] >= 1U), use_sj2_0 = (b_type[0] == 2U);
            const bool has_sj1 = (b_type[1] >= 1U), use_sj2_1 = (b_type[1] == 2U);
            gb_u64 L_beg = m_g0[0], R_beg = m_g0[1];
            gb_u64 L_end = use_sj2_0 ? (m_g2[0] + gb_u64(len_L - s2_sp[0]))
                         : has_sj0   ? (m_g1[0] + gb_u64(len_L - s1_sp[0]))
                                     : (m_g0[0] + gb_u64(len_L));
            gb_u64 R_end = use_sj2_1 ? (m_g2[1] + gb_u64(len_R - s2_sp[1]))
                         : has_sj1   ? (m_g1[1] + gb_u64(len_R - s1_sp[1]))
                                     : (m_g0[1] + gb_u64(len_R));
            gb_u64 L_beg_c = L_beg + gb_u64(b_cl[0]), L_end_c = L_end - gb_u64(b_cr[0]);
            gb_u64 R_beg_c = R_beg + gb_u64(b_cl[1]), R_end_c = R_end - gb_u64(b_cr[1]);
            if (clean_ok) {
                gb_u64 g_beg_m = (L_beg_c < R_beg_c) ? L_beg_c : R_beg_c;
                gb_u64 g_end_m = (L_end_c > R_end_c) ? L_end_c : R_end_c;
                if (L_beg_c > R_beg_c + gb_u64(b_cl[0]) || L_end_c > R_end_c + gb_u64(b_cr[1]) || g_end_m <= g_beg_m || R_end > sj_lim) clean_ok = false;
                else if (L_end_c <= R_beg_c && (R_beg_c - L_end_c) > ((params.align_mates_gap_max > 0U) ? gb_u64(params.align_mates_gap_max) : 655360ULL)) clean_ok = false;
                else if (!has_sj0 && !has_sj1 && (R_end_c - L_beg_c) > 655360ULL) clean_ok = false;
                else if (L_end_c > R_beg_c) {
                    if (use_sj2_0 || use_sj2_1) {
                        if (use_sj2_0 && use_sj2_1) {
                            if (s1_id[0] == s1_id[1] && s2_id[0] == s2_id[1]) {
                                if ((s1_sp[0] - b_cl[0]) < (s1_sp[1] - b_cl[1]) || (len_R - s2_sp[1] - b_cr[1]) < (len_L - s2_sp[0] - b_cr[0])) clean_ok = false;
                            } else if (s2_id[0] == s1_id[1]) {
                                if (R_beg_c < m_g1[0]) clean_ok = false;
                            } else if (!(R_beg_c >= m_g2[0] && L_end_c <= m_g0[1] + gb_u64(s1_sp[1]))) clean_ok = false;
                        } else if (use_sj2_0 && has_sj1) {
                            if (s2_id[0] == s1_id[1]) {
                                if (R_beg_c < m_g1[0] || (len_R - s1_sp[1] - b_cr[1]) < (len_L - s2_sp[0] - b_cr[0])) clean_ok = false;
                            } else if (!(R_beg_c >= m_g2[0] && L_end_c <= m_g0[1] + gb_u64(s1_sp[1]))) clean_ok = false;
                        } else if (has_sj0 && use_sj2_1) {
                            if (s1_id[0] == s1_id[1]) {
                                if ((s1_sp[0] - b_cl[0]) < (s1_sp[1] - b_cl[1]) || L_end_c > m_g1[1] + gb_u64(s2_sp[1] - s1_sp[1])) clean_ok = false;
                            } else if (!(R_beg_c >= m_g1[0] && L_end_c <= m_g0[1] + gb_u64(s1_sp[1]))) clean_ok = false;
                        } else if (use_sj2_0 && !has_sj1) {
                            if (R_beg_c < m_g2[0]) clean_ok = false;
                        } else if (!has_sj0 && use_sj2_1) {
                            if (L_end_c > m_g0[1] + gb_u64(s1_sp[1])) clean_ok = false;
                        }
                    } else if (has_sj0 && !has_sj1) {
                        if (R_beg_c < m_g1[0]) clean_ok = false;
                    } else if (!has_sj0 && has_sj1) {
                        if (L_end_c > m_g0[1] + gb_u64(s1_sp[1])) clean_ok = false;
                    } else if (has_sj0 && has_sj1) {
                        bool same_in = ((m_g0[0] + gb_u64(s1_sp[0])) == (m_g0[1] + gb_u64(s1_sp[1]))) && (m_g1[0] == m_g1[1]);
                        if (same_in) {
                            if ((s1_sp[0] - b_cl[0]) < (s1_sp[1] - b_cl[1]) || (len_R - s1_sp[1] - b_cr[1]) < (len_L - s1_sp[0] - b_cr[0])) clean_ok = false;
                        } else {
                            if (R_beg_c < m_g1[0] || L_end_c > m_g0[1] + gb_u64(s1_sp[1])) clean_ok = false;
                        }
                    }
                }
                if (!clean_ok) lr.score_val = 12;
            }
            if (clean_ok && (gb_u32(b_mm[0]) + gb_u32(b_mm[1]) > 10U)) { clean_ok = false; lr.score_val = 13; }

            // Strike 54B: Exact exon-range novel-SJ guard for any genomic diagonal not belonging to the winning exons
            if (clean_ok) {
                const gb_u8* rs = seq_flat + read_off;
                const gb_u8* G  = g1_base + meta.g_pad_offset;
                auto kad_range_od = [&](gb_u32 r_moff, gb_u64 od, gb_u32 lo_j, gb_u32 hi_j) -> int {
                    int cur = 0, best = 0;
                    for (gb_u32 jj = lo_j; jj < hi_j; ++jj) {
                        gb_u8 rv = r_base(r_moff + jj);
                        gb_u8 gv = G[od + jj];
                        if ((rv | gv) >= 4U) return 1000000;
                        cur += (rv == gv) ? 1 : -1; if (cur < 0) cur = 0; if (cur > best) best = cur;
                    }
                    return best;
                };
                for (int m = 0; m < 2 && clean_ok; ++m) {
                    // Strike 56A + 75 + 80: Check extra diagonals even for 0-MM unspliced when w.g_cnt[m] > 1U (same-window paralogs / tandem repeats)!
                    if (b_type[m] == 0U && (b_mm[m] | b_cl[m] | b_cr[m]) == 0U && w.g_cnt[m] <= 1U) continue;
                    gb_u32 r_moff = (m == 0) ? 0U : r_off_R;
                    gb_u32 m_len  = (m == 0) ? len_L : len_R;
                    bool hs1 = (b_type[m] >= 1U), hs2 = (b_type[m] == 2U);
                    gb_u64 acc_d = hs1 ? ((m_g1[m] >= gb_u64(s1_sp[m])) ? (m_g1[m] - gb_u64(s1_sp[m])) : 0ULL) : 0ULL;
                    gb_u64 ex2_d = hs2 ? ((m_g2[m] >= gb_u64(s2_sp[m])) ? (m_g2[m] - gb_u64(s2_sp[m])) : 0ULL) : 0ULL;
                    bool indel_imp = ((b_cl[m] | b_cr[m]) == 0U && b_mm[m] <= 1U);
                    auto mm_in_range = [&](gb_u64 gd, gb_u32 lo_j, gb_u32 hi_j) -> int {
                        int mmc = 0;
                        for (gb_u32 jj = lo_j; jj < hi_j; ++jj) {
                            gb_u8 rv = r_base(r_moff + jj);
                            if (rv != G[gd + jj]) ++mmc;
                        }
                        return mmc;
                    };
                    gb_u64 q_g0 = 0ULL, q_acc = 0ULL, q_ex2 = 0ULL;
                    bool q_hs1 = false, q_hs2 = false;
                    if (emit_tie2) {
                        const MateCand& qm = (m == 0) ? mc[0][sec_i0] : mc[1][sec_i1];
                        q_g0 = qm.get_g0(w.anc_g);
                        q_hs1 = (qm.tp >= 1U && qm.i1 != kNoSjId);
                        q_hs2 = (qm.tp == 2U && qm.i2 != kNoSjId);
                        if (q_hs1) q_acc = sj_table[qm.i1].a_start - gb_u64(qm.sp1);
                        if (q_hs2) q_ex2 = sj_table[qm.i2].a_start - gb_u64(qm.sp2);
                    }
                    bool other_mate_complete = (t_sc[1 - m] == -1000000 && m_sj_fail[1 - m] == 0U &&
                                                m_sj2_fail_mm[1 - m] == 255U && !w.has_edge_sj[1 - m] &&
                                                (w.sj_cnt[1 - m] == 0U || ((b_cl[1 - m] | b_cr[1 - m]) == 0U && b_mm[1 - m] <= 2U)));
                    if (other_mate_complete) {
                        for (gb_u8 dk = 0U; dk < w.g_cnt[1 - m]; ++dk) {
                            gb_u64 gd = w.get_gc(1 - m, dk);
                            bool cov = false;
                            for (gb_u8 io = 0U; io < mc_n[1 - m]; ++io) {
                                const MateCand& om = mc[1 - m][io];
                                if (om.get_g0(w.anc_g) == gd ||
                                    (om.tp >= 1U && om.get_g1(w.anc_g) == gd + gb_u64(om.sp1)) ||
                                    (om.tp == 2U && om.get_g2(w.anc_g) == gd + gb_u64(om.sp2))) {
                                    cov = true;
                                    break;
                                }
                            }
                            if (!cov) { other_mate_complete = false; break; }
                        }
                    }
                    gb_u64 min_o_beg = ~0ULL, max_o_end = 0ULL;
                    const bool o_span_exact = (!w.has_edge_sj[1 - m] && w.g_cnt[1 - m] <= kMaxWinDiag && w.sj_cnt[1 - m] <= kMaxWinSj);
                    if (o_span_exact) {
                        const gb_u32 om_len = (m == 0) ? len_R : len_L;
                        for (gb_u8 dk = 0U; dk < w.g_cnt[1 - m]; ++dk) {
                            gb_u64 gd = w.get_gc(1 - m, dk);
                            if (gd < min_o_beg) min_o_beg = gd;
                            if (gd + gb_u64(om_len) > max_o_end) max_o_end = gd + gb_u64(om_len);
                        }
                        for (gb_u8 sk = 0U; sk < w.sj_cnt[1 - m]; ++sk) {
                            SjdbEntry oe = sj_table[w.sj_id[1 - m][sk]];
                            gb_u16 osp = w.get_sj_sp(1 - m, sk);
                            gb_u64 og0 = oe.d_start + gb_u64(meta.sjdb_overhang) - gb_u64(osp);
                            gb_u64 oge = oe.a_start + gb_u64(om_len - osp);
                            if (og0 < min_o_beg) min_o_beg = og0;
                            if (oge > max_o_end) max_o_end = oge;
                        }
                    }
                    if (!hs1) {
                        bool has_extra_od = false;
                        for (gb_u8 di = 0U; di < w.g_cnt[m]; ++di) {
                            gb_u64 od = w.get_gc(m, di);
                            bool is_tie2_unspl = emit_tie2 && !q_hs1 && (od == q_g0) && (od != m_g0[m]);
                            bool on_ex = (od == m_g0[m]) ||
                                         (emit_tie2 && ((od == q_g0) || (q_hs1 && (od == q_acc)) || (q_hs2 && (od == q_ex2))));
                            if (!on_ex || is_tie2_unspl) { has_extra_od = true; break; }
                        }
                        if (has_extra_od) {
                            gb_u8 od_fail = eval_mm_prim_od_unspliced(
                                w, m, G, seq_flat, read_off, use_sm_seq ? s_seq[w_str] : nullptr, use_sm_seq,
                                w_str, l_read, len_L, len_R, r_moff, m_len, sj_lim, m_g0[m],
                                L_beg_c, L_end_c, R_beg_c, R_end_c,
                                b_mm[m], b_cl[m], b_cr[m], b_mm[1 - m], b_cl[1 - m], b_cr[1 - m],
                                indel_imp, emit_tie2, q_g0, q_hs1, q_acc, q_hs2, q_ex2,
                                other_mate_complete, o_span_exact, min_o_beg, max_o_end,
                                pair_best_sc, mc, mc_n, sj_table, meta.sjdb_n, meta.sjdb_overhang, rt_mm_range);
                            if (od_fail != 0U) { clean_ok = false; lr.score_val = 8; lr.loc.pad = od_fail; }
                        }
                    } else {
                        if ((b_cl[m] >= 8U || b_cr[m] >= 8U) ||
                            (hs2 && b_mm[m] >= 2U && (b_cl[m] | b_cr[m]) != 0U)) {
                            clean_ok = false; lr.score_val = 8; lr.loc.pad = 22U;
                        }
                        for (gb_u8 di = 0U; di < w.g_cnt[m] && clean_ok; ++di) {
                        gb_u64 od = w.get_gc(m, di);
                        bool on_ex = (od == m_g0[m]) || (hs1 && (od == acc_d)) || (hs2 && (od == ex2_d)) ||
                                     (emit_tie2 && ((od == q_g0) || (q_hs1 && (od == q_acc)) || (q_hs2 && (od == q_ex2))));
                        if (on_ex) continue;
                        if (b_mm[m] > 6U || od + gb_u64(m_len) > sj_lim) { clean_ok = false; lr.score_val = 8; lr.loc.pad = 17U; break; }
                        gb_u64 dd = (od > m_g0[m]) ? (od - m_g0[m]) : (m_g0[m] - od);
                        gb_u64 da = hs1 ? ((od > acc_d) ? (od - acc_d) : (acc_d - od)) : 100ULL;
                        gb_u64 d2 = hs2 ? ((od > ex2_d) ? (od - ex2_d) : (ex2_d - od)) : 100ULL;
                        if (!indel_imp && (dd <= 20ULL || da <= 20ULL || d2 <= 20ULL)) { clean_ok = false; lr.score_val = 8; lr.loc.pad = 18U; break; }
                        if ((b_cl[m] >= 3U && kad_range_od(r_moff, od, 0U, (gb_u32(b_cl[m]) + 8U < m_len ? gb_u32(b_cl[m]) + 8U : m_len)) >= 4) ||
                            (b_cr[m] >= 3U && kad_range_od(r_moff, od, (m_len > gb_u32(b_cr[m]) + 8U ? m_len - gb_u32(b_cr[m]) - 8U : 0U), m_len) >= 4)) {
                            clean_ok = false; lr.score_val = 8; lr.loc.pad = 19U; break;
                        }
                        auto gpen_exact = [](gb_u64 gl) -> int {
                            int g = -int(ceilf(log2f(float(gl > 0ULL ? gl : 1ULL)) * -0.25f - 0.5f));
                            return (g < 0) ? 0 : g;
                        };
                        gb_u64 gLen_w = (R_end_c > L_beg_c) ? (R_end_c - L_beg_c) : 1ULL;
                        int gpen_w = gpen_exact(gLen_w);
                        int o_sl = (other_mate_complete && w.g_cnt[1 - m] == 1U && mc_n[1 - m] == 1U)
                                 ? 0
                                 : ((w.g_cnt[1 - m] > 1U || w.sj_cnt[1 - m] > 0U)
                                    ? (int(b_cl[1 - m]) + int(b_cr[1 - m]) + 2 * int(b_mm[1 - m])) : 0);
                        gb_u64 od_end_m = od + gb_u64(m_len);
                        gb_u64 gl_od = gLen_w;
                        if (m == 0) {
                            gb_u64 nb = (od < R_beg_c) ? od : R_beg_c;
                            gb_u64 ne = (od_end_m > R_end_c) ? od_end_m : R_end_c;
                            gl_od = (ne > nb) ? (ne - nb) : 1ULL;
                        } else {
                            gb_u64 nb = (L_beg_c < od) ? L_beg_c : od;
                            gb_u64 ne = (L_end_c > od_end_m) ? L_end_c : od_end_m;
                            gl_od = (ne > nb) ? (ne - nb) : 1ULL;
                        }
                        int gpen_od  = gpen_exact(gl_od);
                        int gpen_sav = (gpen_w > gpen_od) ? (gpen_w - gpen_od) : 0;
                        if (!hs2) {
                            int mm_d = mm_in_range(m_g0[m], gb_u32(b_cl[m]), gb_u32(s1_sp[m]));
                            int mm_a = int(b_mm[m]) - mm_d;
                            int d_sc = int(s1_sp[m]) - int(b_cl[m]) - 2 * mm_d;
                            int a_sc = int(m_len - s1_sp[m]) - int(b_cr[m]) - 2 * mm_a;
                            bool can_d = (od + gb_u64(s1_sp[m]) + 20ULL < m_g1[m]);
                            bool can_a = (od > m_g0[m] + 20ULL);
                            int kd = can_d ? kad_range_od(r_moff, od, 0U, gb_u32(s1_sp[m])) : 0;
                            int ka = can_a ? kad_range_od(r_moff, od, gb_u32(s1_sp[m]), m_len) : 0;
                            if (((mm_a >= 2 || b_cr[m] >= 3U) && od > acc_d + 20ULL && ka >= 4) ||
                                ((mm_d >= 2 || b_cl[m] >= 3U) && od + 20ULL < m_g0[m] && kd >= 4)) {
                                clean_ok = false; lr.score_val = 8; lr.loc.pad = 22U; break;
                            }
                            bool spl_fail = false;
                            if (b_mm[m] == 0U && (b_cl[m] | b_cr[m]) == 0U && s1_sp[m] >= 5U && (m_len - s1_sp[m]) >= 5U) {
                                int gpen_sav_d = (m == 0 && od > m_g0[0]) ? gpen_sav : 0;
                                int gpen_sav_a = (m == 1 && od < acc_d) ? gpen_sav : 0;
                                if (kd + o_sl + gpen_sav_d + rt_mm_range >= d_sc + 2 || ka + o_sl + gpen_sav_a + rt_mm_range >= a_sc + 2) spl_fail = true;
                            } else {
                                if (kd + rt_mm_range >= d_sc + 1 || ka + rt_mm_range >= a_sc + 1) spl_fail = true;
                            }
                            if (spl_fail) {
                                bool mid_od = (od >= m_g0[m] + 21ULL && od + 21ULL <= acc_d);
                                bool safe_rep = (dd > 500ULL || (w.g_cnt[0] <= 3U && w.g_cnt[1] <= 3U));
                                if (mid_od || !safe_rep || w.g_cnt[m] > 4U ||
                                    !eval_mm_prim_od_spliced_1sj(
                                        G, seq_flat, read_off, use_sm_seq ? s_seq[w.str] : nullptr, use_sm_seq,
                                        l_read, w.str, r_moff, m_len, m_g0[m], acc_d, od,
                                        d_sc + a_sc + 2, o_sl + gpen_sav,
                                        sj_table, meta.sjdb_n, meta.sjdb_overhang, rt_mm_range)) {
                                    clean_ok = false; lr.score_val = 8; lr.loc.pad = 22U; break;
                                }
                            }
                        } else {
                            int mm_d = mm_in_range(m_g0[m], gb_u32(b_cl[m]), gb_u32(s1_sp[m]));
                            int mm_m = mm_in_range(acc_d, gb_u32(s1_sp[m]), gb_u32(s2_sp[m]));
                            int mm_a = int(b_mm[m]) - mm_d - mm_m;
                            int d_sc = int(s1_sp[m]) - int(b_cl[m]) - 2 * mm_d;
                            int m_sc = int(s2_sp[m] - s1_sp[m]) - 2 * mm_m;
                            int a_sc = int(m_len - s2_sp[m]) - int(b_cr[m]) - 2 * mm_a;
                            bool can_d = (od + gb_u64(s1_sp[m]) + 20ULL < m_g1[m]);
                            bool can_a = (od > acc_d + 20ULL);
                            int kd = can_d ? kad_range_od(r_moff, od, 0U, gb_u32(s1_sp[m])) : 0;
                            int km = kad_range_od(r_moff, od, gb_u32(s1_sp[m]), gb_u32(s2_sp[m]));
                            int ka = can_a ? kad_range_od(r_moff, od, gb_u32(s2_sp[m]), m_len) : 0;
                            if ((od > ex2_d + 20ULL && ka >= 4) || (od + 20ULL < m_g0[m] && kd >= 4)) {
                                clean_ok = false; lr.score_val = 8; lr.loc.pad = 22U; break;
                            }
                            if (b_mm[m] == 0U && (b_cl[m] | b_cr[m]) == 0U && s1_sp[m] >= 5U && (s2_sp[m] - s1_sp[m]) >= 5U && (m_len - s2_sp[m]) >= 5U) {
                                int gpen_sav_d = (m == 0 && od > m_g0[0]) ? gpen_sav : 0;
                                int gpen_sav_a = (m == 1 && od < ex2_d) ? gpen_sav : 0;
                                if (kd + o_sl + gpen_sav_d + rt_mm_range >= d_sc + 2 || km + o_sl + rt_mm_range >= m_sc + 2 || ka + o_sl + gpen_sav_a + rt_mm_range >= a_sc + 2) {
                                    clean_ok = false; lr.score_val = 8; lr.loc.pad = 22U; break;
                                }
                            } else {
                                if (kd + rt_mm_range >= d_sc + 1 || km + rt_mm_range >= m_sc + 1 || ka + rt_mm_range >= a_sc + 1) { clean_ok = false; lr.score_val = 8; lr.loc.pad = 22U; break; }
                            }
                        }
                    }
                    }
                }
            }

            if (clean_ok) {
                gb_u64 g_beg_f = (L_beg_c < R_beg_c) ? L_beg_c : R_beg_c;
                gb_u64 g_end_f = (L_end_c > R_end_c) ? L_end_c : R_end_c;
                gb_u64 gLen = (g_end_f > g_beg_f) ? (g_end_f - g_beg_f) : 1ULL;
                int gpen = -int(ceilf(log2f(float(gLen)) * -0.25f - 0.5f));
                if (gpen < 0) gpen = 0;
                int kept = int(len_L + len_R) - int(b_cl[0]) - int(b_cr[0]) - int(b_cl[1]) - int(b_cr[1]);
                int n_sjs = int(b_type[0]) + int(b_type[1]);
                lr.loc.g_left     = m_g0[0];
                lr.loc.g_right    = m_g0[1];
                lr.loc.sj_id0     = has_sj0   ? s1_id[0] : kNoSjId;
                lr.loc.sj_id1     = has_sj1   ? s1_id[1] : kNoSjId;
                lr.loc.sj2_id0    = use_sj2_0 ? s2_id[0] : kNoSjId;
                lr.loc.sj2_id1    = use_sj2_1 ? s2_id[1] : kNoSjId;
                lr.loc.sj_split0  = has_sj0   ? s1_sp[0] : 0U;
                lr.loc.sj_split1  = has_sj1   ? s1_sp[1] : 0U;
                lr.loc.sj2_split0 = use_sj2_0 ? s2_sp[0] : 0U;
                lr.loc.sj2_split1 = use_sj2_1 ? s2_sp[1] : 0U;
                lr.loc.clip_l0    = b_cl[0];
                lr.loc.clip_r0    = b_cr[0];
                lr.loc.clip_l1    = b_cl[1];
                lr.loc.clip_r1    = b_cr[1];
                lr.loc.str        = gb_u8(w_str);
                lr.loc.mm_left    = b_mm[0];
                lr.loc.mm_right   = b_mm[1];
                lr.loc.flags      = gb_u8((has_sj0 ? 1U : 0U) | (has_sj1 ? 2U : 0U) | (use_sj2_0 ? 4U : 0U) | (use_sj2_1 ? 8U : 0U));
                lr.loc.pad        = 0U;
                lr.score_val      = kept - 2 * int(b_mm[0] + b_mm[1]) + 2 * n_sjs - gpen;
                lr.loc2_idx       = 0xFFU;
                lr.state          = 1U;
                if (emit_tie2) {
                    gb_u32 l2i = atomicAdd(&s_loc2_cnt, 1U);
                    if (l2i < 4U) {
                        const MateCand& q0 = mc[0][sec_i0];
                        const MateCand& q1 = mc[1][sec_i1];
                        FastMultimapLocus& l2 = s_loc2[l2i];
                        l2.g_left     = q0.get_g0(w.anc_g);
                        l2.g_right    = q1.get_g0(w.anc_g);
                        l2.sj_id0     = (q0.tp >= 1U) ? q0.i1 : kNoSjId;
                        l2.sj_id1     = (q1.tp >= 1U) ? q1.i1 : kNoSjId;
                        l2.sj2_id0    = (q0.tp == 2U) ? q0.i2 : kNoSjId;
                        l2.sj2_id1    = (q1.tp == 2U) ? q1.i2 : kNoSjId;
                        l2.sj_split0  = (q0.tp >= 1U) ? q0.sp1 : 0U;
                        l2.sj_split1  = (q1.tp >= 1U) ? q1.sp1 : 0U;
                        l2.sj2_split0 = (q0.tp == 2U) ? q0.sp2 : 0U;
                        l2.sj2_split1 = (q1.tp == 2U) ? q1.sp2 : 0U;
                        l2.clip_l0    = q0.cl;
                        l2.clip_r0    = q0.cr;
                        l2.clip_l1    = q1.cl;
                        l2.clip_r1    = q1.cr;
                        l2.str        = gb_u8(w_str);
                        l2.mm_left    = q0.mm;
                        l2.mm_right   = q1.mm;
                        l2.flags      = gb_u8((q0.tp >= 1U ? 1U : 0U) | (q1.tp >= 1U ? 2U : 0U) | (q0.tp == 2U ? 4U : 0U) | (q1.tp == 2U ? 8U : 0U));
                        l2.pad        = 0U;
                        lr.loc2_idx   = gb_u8(l2i);
                    } else {
                        lr.state      = 3U;
                        lr.score_val  = 4;
                    }
                }
            }

            if (!clean_ok) {
                lr.fail_reason = gb_u8(lr.score_val);
                bool rev_imp_p2a = (lr.fail_reason == 3U && mc_n[0] == 1U && mc_n[1] == 1U &&
                                    w.sj_cnt[0] <= 1U && w.sj_cnt[1] <= 1U &&
                                    w.g_cnt[0] <= gb_u8(w.sj_cnt[0] + 1U) && w.g_cnt[1] <= gb_u8(w.sj_cnt[1] + 1U) &&
                                    m_sj_fail[0] == 0U && m_sj_fail[1] == 0U &&
                                    m_sj2_fail_mm[0] == 255U && m_sj2_fail_mm[1] == 255U &&
                                    (mc[0][0].get_beg(w.anc_g) > mc[1][0].get_end(w.anc_g, len_R) + 120ULL || mc[1][0].get_beg(w.anc_g) > mc[0][0].get_end(w.anc_g, len_L) + 655360ULL));
                int tie_ub_p2a = -1;
                if (lr.fail_reason == 4U && pair_best_sc >= 0 &&
                    w.g_cnt[0] <= 3U && w.g_cnt[1] <= 3U &&
                    w.sj_cnt[0] <= 2U && w.sj_cnt[1] <= 2U &&
                    m_sj_fail[0] == 0U && m_sj_fail[1] == 0U &&
                    m_sj2_fail_mm[0] == 255U && m_sj2_fail_mm[1] == 255U &&
                    !w.has_edge_sj[0] && !w.has_edge_sj[1]) {
                    tie_ub_p2a = pair_best_sc + 2;
                }
                lr.loc.flags = rev_imp_p2a ? 1U : 0U;
                lr.score_val = tie_ub_p2a;
                lr.state     = 4U;
            }
        }
        s_res[wi_p2] = lr;
        gb_u32 l_flg = (lr.state == 1U) ? 1U : ((lr.state == 3U) ? 2U : ((lr.state == 4U) ? 4U : 0U));
        if (l_flg != 0U) atomicOr(&s_p2a_flags, l_flg);
    }
    __syncthreads();

    // Phase 2B (s167A): Run P2d Envelope Kadane UB ONLY when at least one valid window exists and no fatal bail occurred
    if ((s_p2a_flags & 7U) == 5U) {
        const gb_u8* G_base2b = g1_base + meta.g_pad_offset;
        for (gb_u32 wi_p2 = lane; wi_p2 < c_cnt; wi_p2 += 32U) {
            if (s_res[wi_p2].state != 4U) continue;
            const SmWinAcc& w = s_win[wi_p2];
            SmLaneRes lr = s_res[wi_p2];
            eval_mm_prim_p2b(
                w, lr, G_base2b, seq_flat, read_off,
                use_sm_seq ? s_seq[w.str] : nullptr, use_sm_seq,
                l_read, l_m0, l_m1, sj_lim, meta.sjdb_overhang, sj_table);
            s_res[wi_p2] = lr;
        }
        __syncthreads();
    }
    if (prof_on) { unsigned long long t2 = (unsigned long long)clock64(); p_c2 += (t2 - t_start); t_start = t2; }

    // Phase 3 (Strike 41 + 53A/C/D): Exact Dominance Check + 0-DIFF Strict Chimeric Guard
    if (lane == 0U) {
        gb_u32 n_valid = 0U;
        gb_u32 n_out_loci = 0U;
        int best_lb = -1000000;
        gb_u32 best_wi = 0U;
        int max_s2_ub = 0;
        gb_u8 first_fail = 0U;
        bool anc_skipped = ((s_skip_frag_mask & 3U) != 0U);
        bool nonanc_skipped = ((s_skip_frag_mask & 4U) != 0U);
        int  skip_bonus = nonanc_skipped ? int(s_skip_max_len) : 0;
        bool has_single = (s_has_single_bloom != 0U) || anc_skipped;
        bool bad_st = anc_skipped;
        bool all_valid_clean0 = true;
        const int    rt_mm_range  = (params.out_filter_multimap_score_range > 0U) ? int(params.out_filter_multimap_score_range) : 1;
        const int    rt_chim_drop = int(params.chim_nonchim_score_drop_min);
        const gb_u32 rt_chim_seg  = (params.chim_segment_min > 0U) ? params.chim_segment_min : 15U;
        bool all_clips_lt15 = true;
        bool any_short_ov = false;
        bool short_clip_bad = false;
        int bad_reason = 0;
        bool has_s0_win = false;
        gb_u32 s0_frag_mask = 0U;
        for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
            gb_u8 st = s_res[wi].state;
            if (st == 3U) { bad_st = true; if (bad_reason == 0) bad_reason = s_res[wi].score_val; }
            else if (st == 0U) {
                has_single = true; has_s0_win = true;
                gb_u32 f_l = (s_win[wi].str == 0U) ? 0U : 1U;
                if (s_win[wi].has_any[0] != 0U) s0_frag_mask |= (1U << f_l);
                if (s_win[wi].has_any[1] != 0U) s0_frag_mask |= (1U << (1U - f_l));
            }
            else if (st == 2U || st == 4U) {
                if (st == 2U && s_res[wi].score_val > max_s2_ub) max_s2_ub = s_res[wi].score_val;
                if (first_fail == 0U && s_res[wi].fail_reason != 0U) first_fail = s_res[wi].fail_reason;
            } else if (st == 1U) {
                ++n_valid;
                n_out_loci += (s_res[wi].loc2_idx != 0xFFU) ? 2U : 1U;
                auto scan_loc = [&](const FastMultimapLocus& lo) {
                    if ((lo.mm_left | lo.mm_right | lo.clip_l0 | lo.clip_r0 | lo.clip_l1 | lo.clip_r1) != 0U) all_valid_clean0 = false;
                    if (lo.clip_l0 >= rt_chim_seg || lo.clip_r0 >= rt_chim_seg || lo.clip_l1 >= rt_chim_seg || lo.clip_r1 >= rt_chim_seg) all_clips_lt15 = false;
                };
                scan_loc(s_res[wi].loc);
                if (s_res[wi].loc2_idx != 0xFFU) scan_loc(s_loc2[s_res[wi].loc2_idx]);
                if (s_res[wi].score_val > best_lb) { best_lb = s_res[wi].score_val; best_wi = wi; }
            }
        }
        bool nonanc_blocked = nonanc_skipped;
        if (nonanc_blocked) bad_st = true;
        bool certified = false;
        gb_u32 rej_code = 14U;
        gb_u8 rej14_sub = 6U;
        gb_u8 rej21_sub = 5U;
        do {
            if (anc_skipped || nonanc_blocked) { rej_code = 2U; break; }
            if (bad_st) {
                rej_code = (bad_reason == 1) ? 4U : (bad_reason == 2 ? 9U : (bad_reason == 3 ? 10U : (bad_reason == 4 ? 6U : (bad_reason == 6 ? 7U : 11U))));
                break;
            }
            if (n_valid == 0U) {
                rej_code = (c_cnt == 0U) ? 15U
                         : (first_fail == 1U) ? 4U
                         : (first_fail == 2U) ? 9U
                         : (first_fail == 3U) ? 19U
                         : (first_fail == 4U) ? 6U
                         : (first_fail == 7U) ? 22U
                         : (first_fail == 6U) ? 7U
                         : (first_fail == 5U) ? 17U
                         : (first_fail == 13U) ? 29U
                         : (first_fail == 10U) ? 20U
                         : (first_fail == 11U) ? 21U
                         : (first_fail == 12U) ? 10U : 12U;
                break;
            }
            // Strike 92C + 102A + 154B: Prune strictly dominated state==1U windows & track top1/top2 non-kept chimeric UB
            gb_u32 n_keep_win = 0U, n_keep_loci = 0U;
            int eff_max_s2 = max_s2_ub;
            int max_s2_p[2] = {0, 0};
            int top1_s2 = 0, top2_s2 = 0, max_intra_s2 = 0;
            bool pruned_s1_skip_dom = false;
            bool all_kept_no_intra_chim = true;
            gb_u32 min_cL = 255U, max_cL = 0U, min_cR = 255U, max_cR = 0U;
            auto rec_nonkept_s2 = [&](gb_u32 wi_nk, int sc_nk) {
                if (sc_nk <= 0) return;
                if (sc_nk >= top1_s2) { top2_s2 = top1_s2; top1_s2 = sc_nk; }
                else if (sc_nk > top2_s2) { top2_s2 = sc_nk; }
                const SmWinAcc& wnk = s_win[wi_nk];
                bool nk_no_intra = (!wnk.has_edge_sj[0] && !wnk.has_edge_sj[1] &&
                                    wnk.sj_cnt[0] == 0U && wnk.sj_cnt[1] == 0U &&
                                    wnk.g_cnt[0] <= 1U && wnk.g_cnt[1] <= 1U);
                if (!nk_no_intra && 2 * sc_nk > max_intra_s2) max_intra_s2 = 2 * sc_nk;
            };
            for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
                if (s_res[wi].state == 2U) {
                    rec_nonkept_s2(wi, s_res[wi].score_val);
                    int mp0 = int(s_res[wi].loc.clip_l0);
                    int mp1 = int(s_res[wi].loc.clip_r0);
                    if (mp0 > max_s2_p[0]) max_s2_p[0] = mp0;
                    if (mp1 > max_s2_p[1]) max_s2_p[1] = mp1;
                } else if (s_res[wi].state == 1U) {
                    if (s_res[wi].score_val + rt_mm_range >= best_lb) {
                        ++n_keep_win;
                        n_keep_loci += (s_res[wi].loc2_idx != 0xFFU) ? 2U : 1U;
                        auto scan_kept_ov = [&](const FastMultimapLocus& kl) {
                            const gb_u32 len_L_lo = (kl.str == 0U) ? l_m0 : l_m1;
                            const gb_u32 len_R_lo = (kl.str == 0U) ? l_m1 : l_m0;
                            const bool ov0 = (kl.sj_id0 != kNoSjId && (kl.sj_split0 < 12U || (kl.sj2_id0 == kNoSjId ? (len_L_lo - kl.sj_split0) : (len_L_lo - kl.sj2_split0)) < 12U));
                            const bool ov1 = (kl.sj_id1 != kNoSjId && (kl.sj_split1 < 12U || (kl.sj2_id1 == kNoSjId ? (len_R_lo - kl.sj_split1) : (len_R_lo - kl.sj2_split1)) < 12U));
                            if (ov0 || ov1) {
                                any_short_ov = true;
                                const gb_u8 n_sj0 = (kl.sj2_id0 != kNoSjId) ? 2U : 1U;
                                const gb_u8 n_sj1 = (kl.sj2_id1 != kNoSjId) ? 2U : 1U;
                                if (s_res[wi].loc2_idx != 0xFFU ||
                                    (ov0 && ((kl.clip_l0 | kl.clip_r0) != 0U || s_win[wi].has_edge_sj[0] || s_win[wi].sj_cnt[0] > n_sj0 || s_win[wi].g_cnt[0] > gb_u8(n_sj0 + 1U))) ||
                                    (ov1 && ((kl.clip_l1 | kl.clip_r1) != 0U || s_win[wi].has_edge_sj[1] || s_win[wi].sj_cnt[1] > n_sj1 || s_win[wi].g_cnt[1] > gb_u8(n_sj1 + 1U)))) {
                                    short_clip_bad = true;
                                }
                            }
                        };
                        scan_kept_ov(s_res[wi].loc);
                        if (s_res[wi].loc2_idx != 0xFFU) scan_kept_ov(s_loc2[s_res[wi].loc2_idx]);
                        const FastMultimapLocus& lo = s_res[wi].loc;
                        gb_u32 cl_p = (lo.str == 0U) ? gb_u32(lo.clip_l0) : gb_u32(lo.clip_r1);
                        gb_u32 cr_p = (lo.str == 0U) ? gb_u32(lo.clip_r1) : gb_u32(lo.clip_l0);
                        if (cl_p < min_cL) min_cL = cl_p;
                        if (cl_p > max_cL) max_cL = cl_p;
                        if (cr_p < min_cR) min_cR = cr_p;
                        if (cr_p > max_cR) max_cR = cr_p;
                        if (s_res[wi].loc2_idx != 0xFFU || s_win[wi].has_edge_sj[0] || s_win[wi].has_edge_sj[1]) {
                            all_kept_no_intra_chim = false;
                        } else {
                            for (int mm_i = 0; mm_i < 2 && all_kept_no_intra_chim; ++mm_i) {
                                gb_u64 g_l = (mm_i == 0) ? lo.g_left : lo.g_right;
                                gb_u32 i1  = (mm_i == 0) ? lo.sj_id0 : lo.sj_id1;
                                gb_u32 i2  = (mm_i == 0) ? lo.sj2_id0 : lo.sj2_id1;
                                gb_u16 sp1 = (mm_i == 0) ? lo.sj_split0 : lo.sj_split1;
                                gb_u16 sp2 = (mm_i == 0) ? lo.sj2_split0 : lo.sj2_split1;
                                gb_u8 sjc_w = s_win[wi].sj_cnt[mm_i];
                                gb_u8 gc_w  = s_win[wi].g_cnt[mm_i];
                                if (sjc_w == 0U) {
                                    if (gc_w != 1U) all_kept_no_intra_chim = false;
                                } else if (sjc_w == 1U && i1 != kNoSjId && i2 == kNoSjId && gc_w <= 2U) {
                                    gb_u64 acc_g = sj_table[i1].a_start;
                                    gb_u64 acc_d = (acc_g >= gb_u64(sp1)) ? (acc_g - gb_u64(sp1)) : ~0ULL;
                                    for (gb_u8 di = 0U; di < gc_w; ++di) {
                                        if (s_win[wi].get_gc(mm_i, di) != g_l && s_win[wi].get_gc(mm_i, di) != acc_d) {
                                            all_kept_no_intra_chim = false; break;
                                        }
                                    }
                                } else if (sjc_w == 2U && i1 != kNoSjId && i2 != kNoSjId && gc_w <= 3U) {
                                    gb_u64 a1_g = sj_table[i1].a_start;
                                    gb_u64 a1_d = (a1_g >= gb_u64(sp1)) ? (a1_g - gb_u64(sp1)) : ~0ULL;
                                    gb_u64 a2_g = sj_table[i2].a_start;
                                    gb_u64 a2_d = (a2_g >= gb_u64(sp2)) ? (a2_g - gb_u64(sp2)) : ~0ULL;
                                    for (gb_u8 di = 0U; di < gc_w; ++di) {
                                        if (s_win[wi].get_gc(mm_i, di) != g_l && s_win[wi].get_gc(mm_i, di) != a1_d && s_win[wi].get_gc(mm_i, di) != a2_d) {
                                            all_kept_no_intra_chim = false; break;
                                        }
                                    }
                                } else {
                                    all_kept_no_intra_chim = false;
                                }
                            }
                        }
                    } else {
                        if (nonanc_skipped && s_res[wi].score_val + skip_bonus + rt_mm_range >= best_lb) pruned_s1_skip_dom = true;
                        if (s_res[wi].score_val > eff_max_s2) eff_max_s2 = s_res[wi].score_val;
                        int p1_0 = (s_res[wi].score_val < int(l_m0) + 4) ? s_res[wi].score_val : (int(l_m0) + 4);
                        int p1_1 = (s_res[wi].score_val < int(l_m1) + 4) ? s_res[wi].score_val : (int(l_m1) + 4);
                        // Strike 178A: Exact per-mate single-diagonal bound for non-kept state==1U windows
                        if (s_res[wi].loc2_idx == 0xFFU) {
                            const FastMultimapLocus& l_nk = s_res[wi].loc;
                            const gb_u32 lf_nk = (l_nk.str == 0U) ? 0U : 1U;
                            const gb_u32 len_L_nk = (l_nk.str == 0U) ? l_m0 : l_m1;
                            const gb_u32 len_R_nk = (l_nk.str == 0U) ? l_m1 : l_m0;
                            if (s_win[wi].g_cnt[0] == 1U && s_win[wi].sj_cnt[0] == 0U && !s_win[wi].has_edge_sj[0] && l_nk.clip_r0 == 0U) {
                                int sc0 = int(len_L_nk) - int(l_nk.clip_l0) - 2 * int(l_nk.mm_left);
                                if (lf_nk == 0U) { if (sc0 < p1_0) p1_0 = sc0; }
                                else             { if (sc0 < p1_1) p1_1 = sc0; }
                            }
                            if (s_win[wi].g_cnt[1] == 1U && s_win[wi].sj_cnt[1] == 0U && !s_win[wi].has_edge_sj[1] && l_nk.clip_l1 == 0U) {
                                int sc1 = int(len_R_nk) - int(l_nk.clip_r1) - 2 * int(l_nk.mm_right);
                                if (lf_nk == 0U) { if (sc1 < p1_1) p1_1 = sc1; }
                                else             { if (sc1 < p1_0) p1_0 = sc1; }
                            }
                        }
                        if (p1_0 > max_s2_p[0]) max_s2_p[0] = p1_0;
                        if (p1_1 > max_s2_p[1]) max_s2_p[1] = p1_1;
                        rec_nonkept_s2(wi, s_res[wi].score_val);
                    }
                }
            }
            int s2_pair_ub = (top1_s2 + top2_s2 > max_intra_s2) ? (top1_s2 + top2_s2) : max_intra_s2;
            if (pruned_s1_skip_dom) { rej_code = 2U; break; }
            if (n_keep_loci > 20U) { rej_code = 30U; break; }
            // Strike 66C + 124B: Per-physical-mate single-mate chimeric upper bound
            gb_u32 single_frag_mask = s0_frag_mask
                                    | ((s_max_single_len[0] >= 15U) ? 1U : 0U)
                                    | ((s_max_single_len[1] >= 15U) ? 2U : 0U);
            bool chim_single = anc_skipped || (single_frag_mask != 0U);
            if (chim_single) {
                if (anc_skipped) rej14_sub = 0U;
                else if (nonanc_skipped) rej14_sub = 1U;
                else if (single_frag_mask == 3U) rej14_sub = 2U;
            }
            // Strike 132 + 152B + 153 + 178A: Exact ChimericSegment.cpp roS/roE non-overlap proof for single-mate windows
            if (chim_single && !anc_skipped && !nonanc_skipped &&
                (single_frag_mask == 1U || single_frag_mask == 2U)) {
                const gb_u32 sf = (single_frag_mask == 1U) ? 0U : 1U;
                const gb_u32 of = 1U - sf;
                const gb_u32 len_sf = (sf == 0U) ? l_m0 : l_m1;
                const gb_u32 len_of = (of == 0U) ? l_m0 : l_m1;
                const gb_u32 max_len_m = (l_m0 > l_m1) ? l_m0 : l_m1;
                const bool s2_of_safe = (eff_max_s2 + 4 < int(len_of) - 20) || (max_s2_p[of] + 4 < int(len_of) - 20);
                if (!(best_lb > int(max_len_m) + 4)) rej14_sub = 3U;
                else if (!s2_of_safe) rej14_sub = 4U;
                if (best_lb > int(max_len_m) + 4 && s2_of_safe) {
                    if (all_clips_lt15) {
                        chim_single = false;
                    } else {
                        bool all_safe = true;
                        auto chk_loc_chim = [&](gb_u32 wi_c, const FastMultimapLocus& lo_b) -> bool {
                            const gb_u32 lf = (lo_b.str == 0U) ? 0U : 1U;
                            const gb_u32 rf = 1U - lf;
                            gb_u32 mc_f[2];
                            mc_f[lf] = (lo_b.clip_l0 > lo_b.clip_r0) ? lo_b.clip_l0 : lo_b.clip_r0;
                            mc_f[rf] = (lo_b.clip_l1 > lo_b.clip_r1) ? lo_b.clip_l1 : lo_b.clip_r1;
                            if (mc_f[sf] < 15U) return true;
                            const gb_u32 len_Lb = (lo_b.str == 0U) ? l_m0 : l_m1;
                            const gb_u32 len_Rb = (lo_b.str == 0U) ? l_m1 : l_m0;
                            int ub_f[2];
                            ub_f[lf] = int(len_Lb) - int(lo_b.clip_l0) - int(lo_b.clip_r0) - 2 * int(lo_b.mm_left)
                                     + (lo_b.sj_id0 != kNoSjId ? 2 : 0) + (lo_b.sj2_id0 != kNoSjId ? 2 : 0);
                            ub_f[rf] = int(len_Rb) - int(lo_b.clip_l1) - int(lo_b.clip_r1) - 2 * int(lo_b.mm_right)
                                     + (lo_b.sj_id1 != kNoSjId ? 2 : 0) + (lo_b.sj2_id1 != kNoSjId ? 2 : 0);
                            gb_u32 sc_f[2];
                            sc_f[lf] = gb_u32(lo_b.clip_l0) + gb_u32(lo_b.clip_r0);
                            sc_f[rf] = gb_u32(lo_b.clip_l1) + gb_u32(lo_b.clip_r1);
                            // Strike 175A + 177A + 178A: Exact ChimericSegment outer_clip_sf + s0 outer-clip Kadane UB
                            const gb_u32 outer_clip_sf = (sf == lf) ? gb_u32(lo_b.clip_l0) : gb_u32(lo_b.clip_r1);
                            const gb_u32 m_of = (of == lf) ? 0U : 1U;
                            const gb_u32 inner_clip_of = (of == lf) ? gb_u32(lo_b.clip_r0) : gb_u32(lo_b.clip_l1);
                            bool pair_chim_safe = (outer_clip_sf <= 16U) ||
                                                  (ub_f[0] + ub_f[1] + int(outer_clip_sf) + 2 < int(l_m0 + l_m1) - 20);
                            bool of_1d_unew0 = (s_win[wi_c].g_cnt[m_of] == 1U && s_win[wi_c].sj_cnt[m_of] == 0U &&
                                                !s_win[wi_c].has_edge_sj[m_of] && inner_clip_of == 0U && ub_f[sf] > 6);
                            bool of_only_safe = (sc_f[of] == 0U && ub_f[sf] > 6) || of_1d_unew0 || (ub_f[of] + 4 < int(len_of) - 20);
                            return (pair_chim_safe && of_only_safe);
                        };
                        for (gb_u32 wi = 0U; wi < c_cnt && all_safe; ++wi) {
                            if (s_res[wi].state == 1U) {
                                if (!chk_loc_chim(wi, s_res[wi].loc)) all_safe = false;
                                else if (s_res[wi].loc2_idx != 0xFFU && !chk_loc_chim(wi, s_loc2[s_res[wi].loc2_idx])) all_safe = false;
                            }
                        }
                        if (all_safe) chim_single = false;
                        else rej14_sub = 5U;
                    }
                }
            }
            // Strike 123 + 153 + 154B: Clean-window chimeric proof for Pass 2B (with exact top1_s2+top2_s2 UB)
            bool best_win_1diag = (s_win[best_wi].g_cnt[0] == 1U && s_win[best_wi].g_cnt[1] == 1U &&
                                   s_win[best_wi].sj_cnt[0] == 0U && s_win[best_wi].sj_cnt[1] == 0U);
            bool no_chim_single_win = (c_cnt == 1U && n_valid == 1U && !chim_single && !anc_skipped && !nonanc_skipped &&
                                       (eff_max_s2 == 0 || (eff_max_s2 < 12 && best_win_1diag)));
            bool kept_co_clipped = (n_keep_win == 1U) || (((max_cL - min_cL) + (max_cR - min_cR)) < rt_chim_seg);
            bool no_chim_clean_win = (!chim_single && !anc_skipped && !nonanc_skipped && all_kept_no_intra_chim && kept_co_clipped);
            bool no_chim_mm = (all_clips_lt15 || no_chim_single_win || no_chim_clean_win) && (!chim_single) && ((eff_max_s2 < 12) || (s2_pair_ub < int(l_m0 + l_m1) - rt_chim_drop && (all_clips_lt15 || best_lb + eff_max_s2 < int(l_m0 + l_m1) - rt_chim_drop)));
            // Strike 158A: Exact short-overhang gate (only kept windows; skip when chimericDetection is bypassed & unclipped)
            if (any_short_ov && !no_chim_mm && (best_lb <= int(l_m0 + l_m1) - rt_chim_drop || short_clip_bad)) { rej_code = 31U; break; }
            int min_lb_thr  = no_chim_mm ? int(((l_m0 + l_m1) * 2U) / 3U) : (int(l_m0 + l_m1) - rt_chim_drop);
            if (best_lb <= min_lb_thr) { rej_code = chim_single ? 14U : 11U; break; }
            gb_u32 max_m = (l_m0 > l_m1) ? l_m0 : l_m1;
            if (has_single && best_lb <= int(max_m) + 24 + skip_bonus) { rej_code = 13U; break; }
            bool dom_fail = false;
            gb_u8 dom_reason = 0U;
            gb_u8 dom_pad = 0U;
            gb_u32 dom_wi = 0U;
            int ub_cap = int(l_m0 + l_m1) + 12;
            const bool best_unspliced = (s_res[best_wi].loc.sj_id0 == kNoSjId && s_res[best_wi].loc.sj_id1 == kNoSjId);
            for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
                if (s_res[wi].state == 2U) {
                    int eff_ub = s_res[wi].score_val + skip_bonus;
                    if (eff_ub > ub_cap) eff_ub = ub_cap;
                    bool parent_sj_comp = best_unspliced &&
                        (s_win[wi].sj_cnt[0] + s_win[wi].sj_cnt[1] > 0U || s_win[wi].has_edge_sj[0] || s_win[wi].has_edge_sj[1]);
                    if (eff_ub + rt_mm_range >= best_lb || parent_sj_comp) {
                        dom_fail = true;
                        if (dom_reason == 0U) {
                            dom_reason = s_res[wi].fail_reason;
                            dom_pad    = s_res[wi].loc.pad;
                            dom_wi     = wi;
                        }
                    }
                }
            }
            if (dom_fail && dom_reason == 3U) {
                const SmWinAcc& dw = s_win[dom_wi];
                if (dw.has_edge_sj[0] || dw.has_edge_sj[1]) rej21_sub = 0U;
                else if (dw.sj_cnt[0] == 0U && dw.sj_cnt[1] == 0U && dw.g_cnt[0] == 1U && dw.g_cnt[1] == 1U) rej21_sub = 1U;
                else if (dw.sj_cnt[0] == 0U && dw.sj_cnt[1] == 0U) rej21_sub = 2U;
                else if (dw.g_cnt[0] <= 2U && dw.g_cnt[1] <= 2U) rej21_sub = 3U;
                else rej21_sub = 4U;
            }
            if (dom_fail) {
                if (dom_reason == 8U) {
                    rej_code = (dom_pad == 17U) ? 23U
                             : (dom_pad == 18U) ? 24U
                             : (dom_pad == 19U) ? 25U
                             : (dom_pad == 20U) ? 26U
                             : (dom_pad == 21U) ? 27U
                             : (dom_pad == 22U) ? 28U : 13U;
                } else {
                    rej_code = (dom_reason == 1U || dom_reason == 2U) ? 8U
                             : (dom_reason == 4U) ? 5U
                             : (dom_reason == 7U) ? 18U
                             : (dom_reason == 6U) ? 12U
                             : (dom_reason == 3U) ? 21U
                             : (dom_reason == 5U || dom_reason == 13U) ? 22U : 10U;
                }
                break;
            }
            // Strike 92B: Exact STAR ReadAlign_chimericDetection.cpp:48 (trBest->maxScore > Lread - 20 skips chimera!)
            bool no_chim_pe = (best_lb > int(l_m0 + l_m1) - rt_chim_drop) || ((!chim_single) && all_clips_lt15 && eff_max_s2 < 12);
            // Strike 70A + 92C: Emit unique non-inverted PE winners directly as native fast_ok=1U/2U
            // so Pass 2.5 skips merged peOverlap queries and CPU hits emitFastUniqueBAMv1 / use_merged_se_fast!
            if (n_keep_win == 1U && n_keep_loci == 1U) {
                const FastMultimapLocus& lo = s_res[best_wi].loc;
                const bool h0  = (lo.sj_id0  != kNoSjId), h02 = (lo.sj2_id0 != kNoSjId);
                const bool h1  = (lo.sj_id1  != kNoSjId), h12 = (lo.sj2_id1 != kNoSjId);
                const gb_u32 len_L = (lo.str == 0U) ? l_m0 : l_m1;
                const gb_u32 len_R = (lo.str == 0U) ? l_m1 : l_m0;
                gb_u64 L_beg_c = lo.g_left  + gb_u64(lo.clip_l0);
                gb_u64 R_beg_c = lo.g_right + gb_u64(lo.clip_l1);
                gb_u64 L_end_c = (h02 ? (sj_table[lo.sj2_id0].a_start + gb_u64(len_L - lo.sj2_split0)) : h0 ? (sj_table[lo.sj_id0].a_start + gb_u64(len_L - lo.sj_split0)) : (lo.g_left + gb_u64(len_L))) - gb_u64(lo.clip_r0);
                gb_u64 R_end_c = (h12 ? (sj_table[lo.sj2_id1].a_start + gb_u64(len_R - lo.sj2_split1)) : h1 ? (sj_table[lo.sj_id1].a_start + gb_u64(len_R - lo.sj_split1)) : (lo.g_right + gb_u64(len_R))) - gb_u64(lo.clip_r1);
                if (L_beg_c <= R_beg_c && L_end_c <= R_end_c) {
                    gb_u64 t_span = 0ULL;
                    if (!h0 && !h1) {
                        if (lo.g_right >= lo.g_left) t_span = (lo.g_right + gb_u64(len_R)) - lo.g_left;
                    } else if (h0 && h1 && lo.sj_id0 == lo.sj_id1 && lo.sj2_id0 == lo.sj2_id1) {
                        t_span = h02 ? (gb_u64(lo.sj2_split0) + gb_u64(len_R - lo.sj2_split1))
                                     : (gb_u64(lo.sj_split0)  + gb_u64(len_R - lo.sj_split1));
                    } else if (h0 && !h1 && sj_table != nullptr) {
                        gb_u64 a_st  = h02 ? sj_table[lo.sj2_id0].a_start : sj_table[lo.sj_id0].a_start;
                        gb_u64 l_end = a_st + gb_u64(len_L - (h02 ? lo.sj2_split0 : lo.sj_split0));
                        if (lo.g_right >= a_st && lo.g_right + gb_u64(len_R) >= l_end) {
                            t_span = gb_u64(len_L) + (lo.g_right + gb_u64(len_R) - l_end);
                        }
                    } else if (!h0 && h1) {
                        if (lo.g_right >= lo.g_left && (lo.g_left + gb_u64(len_L)) <= (lo.g_right + gb_u64(lo.sj_split1))) {
                            t_span = (lo.g_right - lo.g_left) + gb_u64(len_R);
                        }
                    } else if (h0 && h1 && !h02 && !h12 && sj_table != nullptr) {
                        gb_u64 r_d_end = lo.g_right + gb_u64(lo.sj_split1);
                        gb_u64 l_a_beg = sj_table[lo.sj_id0].a_start;
                        gb_u64 l_end   = l_a_beg + gb_u64(len_L - lo.sj_split0);
                        if (lo.g_right >= l_a_beg && l_end <= r_d_end) {
                            t_span = gb_u64(lo.sj_split0) + (r_d_end - l_a_beg) + gb_u64(len_R - lo.sj_split1);
                        }
                    }
                    int ow_ub_int = eff_max_s2;
                    if (has_single && int(max_m) + 8 > ow_ub_int) ow_ub_int = int(max_m) + 8;
                    gb_u32 ow_ub_u = (ow_ub_int > 0) ? gb_u32(ow_ub_int) : 0U;
                    ReadSeedSummary sum = summaries[r_idx];
                    sum.fast_ok          = (!h0 && !h1) ? 1U : 2U;
                    sum.fast_str         = lo.str;
                    sum.fast_g_left      = lo.g_left;
                    sum.fast_g_right     = lo.g_right;
                    sum.fast_len_left    = gb_u16(len_L);
                    sum.fast_len_right   = gb_u16(len_R);
                    sum.fast_mm_left     = lo.mm_left;
                    sum.fast_mm_right    = lo.mm_right;
                    sum.fast_novel_flags = 0U;
                    sum.fast_sj_id0      = lo.sj_id0;
                    sum.fast_sj_id1      = lo.sj_id1;
                    sum.fast_sj_split0   = lo.sj_split0;
                    sum.fast_sj_split1   = lo.sj_split1;
                    sum.fast_t_span      = gb_u32(t_span);
                    sum.fast_clip_l0     = lo.clip_l0;
                    sum.fast_clip_r0     = lo.clip_r0;
                    sum.fast_clip_l1     = lo.clip_l1;
                    sum.fast_clip_r1     = lo.clip_r1;
                    sum.fast_sj2_id0     = lo.sj2_id0;
                    sum.fast_sj2_id1     = lo.sj2_id1;
                    sum.fast_sj2_split0  = lo.sj2_split0;
                    sum.fast_sj2_split1  = lo.sj2_split1;
                    sum.fast_pad         = 0x80000000U | (ow_ub_u & 0xFFFFU);
                    sum.fast_pad2        = no_chim_pe ? 1U : 0U;
                    summaries[r_idx]     = sum;
                    certified = true;
                    break;
                }
            }
            gb_u32 base = gpubio_atomic_add_u32(mm_counter, n_keep_loci);
            if (base + n_keep_loci > max_mm_loci) { rej_code = 30U; break; }
            gb_u32 out_k = 0U;
            for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
                if (s_res[wi].state == 1U && s_res[wi].score_val + rt_mm_range >= best_lb) {
                    mm_loci[base + out_k] = s_res[wi].loc;
                    ++out_k;
                    if (s_res[wi].loc2_idx != 0xFFU) {
                        mm_loci[base + out_k] = s_loc2[s_res[wi].loc2_idx];
                        ++out_k;
                    }
                }
            }
            ReadSeedSummary sum = summaries[r_idx];
            sum.fast_ok        = 5U;
            sum.fast_sj_id0    = base;
            sum.fast_sj_id1    = n_keep_loci;
            sum.fast_len_left  = gb_u16(l_m0);
            sum.fast_len_right = gb_u16(l_m1);
            sum.fast_pad       = 0U;
            sum.fast_pad2      = no_chim_pe ? 1U : 0U;
            summaries[r_idx]   = sum;
            certified = true;
        } while (0);
        if (!certified) {
            summaries[r_idx].fast_pad = rej_code;
            summaries[r_idx].fast_pad2 = (rej_code == 14U) ? rej14_sub : ((rej_code == 21U) ? rej21_sub : 0U);
        }
        if (!certified && n_valid > 0U && best_lb > 4) {
            const FastMultimapLocus& bl = s_res[best_wi].loc;
            gb_u32 len_R = (bl.str == 0U) ? l_m1 : l_m0;
            gb_u64 r_end = (bl.sj2_id1 != kNoSjId && sj_table != nullptr && bl.sj2_id1 < meta.sjdb_n)
                         ? (sj_table[bl.sj2_id1].a_start + gb_u64(len_R - bl.sj2_split1 - bl.clip_r1))
                         : ((bl.sj_id1 != kNoSjId && sj_table != nullptr && bl.sj_id1 < meta.sjdb_n)
                            ? (sj_table[bl.sj_id1].a_start + gb_u64(len_R - bl.sj_split1 - bl.clip_r1))
                            : (bl.g_right + gb_u64(len_R - bl.clip_r1)));
            gb_u64 l_beg = bl.g_left + gb_u64(bl.clip_l0);
            gb_u32 cons_lb = gb_u32(best_lb - 2);
            if (r_end > l_beg && cons_lb > summaries[r_idx].fast_t_span) {
                summaries[r_idx].fast_g_left  = l_beg;
                summaries[r_idx].fast_g_right = r_end - 1ULL;
                summaries[r_idx].fast_t_span  = cons_lb;
            }
        }
        if (prof_on) p_c3 += ((unsigned long long)clock64() - t_start);
    }
    __syncthreads();
    }
    if (prof_on) {
        atomicAdd(&g_mm_prof[0], p_nc);
        atomicAdd(&g_mm_prof[1], p_raw);
        atomicAdd(&g_mm_prof[2], p_cc);
        atomicAdd(&g_mm_prof[3], p_c0);
        atomicAdd(&g_mm_prof[4], p_c1s);
        atomicAdd(&g_mm_prof[5], p_c1c);
        atomicAdd(&g_mm_prof[6], p_c2);
        atomicAdd(&g_mm_prof[7], p_c3);
    }
}

// Pass 2R & 3R (Strike 50B): 32-Lane Warp-Cooperative Multi-Window Rescue Verifier (100% 0-DIFF)
// Handles BOTH Primary PE and Merged SE reads (fast_pad == 2/13/14), scanning high-repeat nrep > 50 seeds
// coalesced across 32 threads and computing exact per-window Kadane max_ow_ub + single_ow_flag + tail_no_chim.
template <typename SaView>
GPUBIO_GLOBAL void star_mmp_rescue_warp_kernel(
    IndexMeta meta,
    SeedSearchParams params,
    const gb_u8* __restrict__ g1_base,
    const gb_u8* __restrict__ seq_flat,
    const gb_u32* __restrict__ read_offsets,
    const gb_u32* __restrict__ read_lengths,
    const SeedPiece* __restrict__ pieces_flat,
    ReadSeedSummary* __restrict__ summaries,
    KernelDispatchFlags kflags,
    gb_u32* __restrict__ rescue_cnt,
    const gb_u32* __restrict__ rescue_ids,
    SaView sa_view,
    const SjdbEntry* __restrict__ sj_table)
{
    if ((params.cert_flags & (16U | 128U)) != 0U) return; // small-genome / PE safe gate
    const gb_u32 n_rescue = rescue_cnt[0];
    if (n_rescue == 0U) return;

    __shared__ gb_u64 s_in_g[48];
    __shared__ gb_u32 s_in_pack[48];
    __shared__ gb_u64 s_out_g[256];
    __shared__ gb_u8  s_out_meta[256];
    __shared__ gb_u32 s_out_pk[256];
    __shared__ gb_u32 s_ow_cnt[128][2];
    __shared__ gb_u8  s_ow_p2a[128][2];
    __shared__ gb_u64 s_ow_hitg[128][2][5];
    __shared__ gb_u32 s_ow_ub[128];
    __shared__ gb_u32 s_cnts[4];
    __shared__ gb_u32 s_out_cov[10];
    __shared__ gb_u32 s_bi;
    __shared__ gb_u32 s_has_str;
    __shared__ gb_u32 s_s0_str;
    __shared__ gb_u64 s_anchor;
    __shared__ gb_u32 s_ok2b;
    __shared__ gb_u32 s_n_ow;
    __shared__ gb_u64 s_min_ow0, s_max_ow0, s_min_ow1, s_max_ow1;
    __shared__ gb_u64 s_ow_mask0, s_ow_mask1;

    const gb_u32 lane   = threadIdx.x;
    const gb_u64 sj_lim = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    const bool   v64    = (kflags.use_vec64 != 0U);

    while (true) {
        if (lane == 0U) s_bi = gpubio_atomic_add_u32(rescue_cnt + 1, 1U);
        __syncthreads();
        const gb_u32 bi = s_bi;
        if (bi >= n_rescue) break;
        const gb_u32 r_idx    = rescue_ids[bi];
        ReadSeedSummary sum   = summaries[r_idx];
        const gb_u32 l_packed = read_lengths[r_idx];
        const gb_u32 l_read   = l_packed & 0xFFFFU;
        gb_u32 l_m0           = l_packed >> 16U;
        if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;
        const bool is_se      = (l_m0 >= l_read);
        const bool gb_pe_run  = ((params.cert_flags & 32U) != 0U);
        const bool gb_solo_se_short = ((params.cert_flags & 8U) != 0U) && is_se && !gb_pe_run;
        if (gb_solo_se_short && l_read < 150U && sum.n_um1 > 2ULL) { __syncthreads(); continue; }
        const bool gb_short_safe = is_se ? (gb_pe_run || (l_read < 150U && !gb_solo_se_short))
                                          : (gb_pe_run && l_read < 301U);
        if (gb_short_safe) { __syncthreads(); continue; }
        bool valid_read = (sum.fast_ok == 0U && sum.overflow == 0U && sum.n_p > 0U && sum.n_p <= 64U) &&
                          (is_se ? (l_read >= 16U) : (l_read > l_m0 + 1U && l_m0 >= 16U && (l_read - l_m0 - 1U) >= 16U));
        if (!valid_read) { __syncthreads(); continue; }

        const gb_u32 l_m1     = is_se ? 0U : (l_read - l_m0 - 1U);
        const gb_u64 read_off = gb_u64(read_offsets[r_idx]);
        const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

        // P0-1 fix: Phase 2b can add additional outside-window diagonals; all
        // unused slots must hold a sentinel so the atomic dedup below knows
        // which slots are free. 640 u64 = 5 KB shared, 20 stores/lane.
        for (gb_u32 ii = lane; ii < 128U * 2U * 5U; ii += 32U) {
            (&s_ow_hitg[0][0][0])[ii] = ~0ULL;
        };
        __syncthreads();

        auto mark_ow_cov = [&](gb_u32 r0, gb_u32 r1) {
            if (r0 >= 320U || r1 <= r0) return;
            if (r1 > 320U) r1 = 320U;
            gb_u32 w0 = r0 >> 5U, w1 = (r1 - 1U) >> 5U;
            for (gb_u32 w = w0; w <= w1; ++w) {
                gb_u32 lo = (w == w0) ? (r0 & 31U) : 0U;
                gb_u32 hi = (w == w1) ? (((r1 - 1U) & 31U) + 1U) : 32U;
                gb_u32 len = hi - lo;
                gb_u32 m = (len >= 32U) ? 0xFFFFFFFFU : (((1U << len) - 1U) << lo);
                atomicOr(&s_out_cov[w], m);
            }
        };

        if (lane < 10U) s_out_cov[lane] = 0U;
        if (lane == 0U) {
            for (gb_u32 c = 0U; c < 4U; ++c) s_cnts[c] = 0U;
            s_has_str = 0U; s_s0_str = 0U; s_anchor = 0ULL; s_ok2b = 0U; s_n_ow = 0U;
            gb_u32 best_u = 0U;
            if (sum.uniq_lmax >= 20ULL && sum.uniq_lmax_ind < gb_u64(sum.n_p)) {
                SeedPiece sp = seed_in[sum.uniq_lmax_ind];
                if (sp.n_rep() == 1ULL && sp.length >= 20U) {
                    gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) {
                        if (pg < sj_lim) {
                            best_u = sp.length; s_s0_str = pst; s_anchor = pg; s_has_str = 1U;
                        } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                            gb_u64 sj_off = pg - sj_lim;
                            gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                            if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                                gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                                if (isj < meta.sjdb_n) {
                                    best_u = sp.length; s_s0_str = pst; s_anchor = sj_table[isj].d_start + sj1; s_has_str = 1U;
                                }
                            }
                        }
                    }
                }
            }
            if (s_has_str == 0U) {
                for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                    SeedPiece sp = seed_in[p];
                    gb_u64 nrep = sp.n_rep();
                    if (nrep == 0ULL || nrep > 256ULL || sp.length < 20U || sp.length <= best_u) continue;
                    gb_u32 eff_cnt = 0U, cand_str = 0U; gb_u64 cand_g = 0ULL;
                    for (gb_u64 k = 0ULL; k < nrep; ++k) {
                        gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                        gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                        if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) { eff_cnt = 2U; break; }
                        if (pg < sj_lim) {
                            if (++eff_cnt > 1U) break;
                            cand_str = pst; cand_g = pg;
                        } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                            gb_u64 sj_off = pg - sj_lim;
                            gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                            if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                                gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                                if (isj < meta.sjdb_n) {
                                    if (++eff_cnt > 1U) break;
                                    cand_str = pst; cand_g = sj_table[isj].d_start + sj1;
                                }
                            }
                        }
                    }
                    if (eff_cnt == 1U) {
                        best_u = sp.length; s_s0_str = cand_str; s_anchor = cand_g; s_has_str = 1U;
                        if (best_u >= 25U) break;
                    }
                }
            }
            if (s_has_str == 0U && !is_se) {
                gb_u32 p0_best = 0xFFFFFFFFU, p1_best = 0xFFFFFFFFU;
                gb_u32 l0_best = 19U, l1_best = 19U;
                for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                    SeedPiece sp = seed_in[p];
                    gb_u64 nr = sp.n_rep();
                    if (nr < 2ULL || nr > 8ULL) continue;
                    gb_u32 fg = sp.i_frag();
                    if (fg == 0U && sp.length > l0_best) { l0_best = sp.length; p0_best = p; }
                    else if (fg == 1U && sp.length > l1_best) { l1_best = sp.length; p1_best = p; }
                }
                if (p0_best != 0xFFFFFFFFU && p1_best != 0xFFFFFFFFU) {
                    gb_u32 s0a[8], s1a[8]; gb_u64 g0a[8], g1a[8];
                    gb_u32 c0 = 0U, c1 = 0U;
                    SeedPiece sp0 = seed_in[p0_best];
                    for (gb_u64 k = 0ULL; k < sp0.n_rep() && c0 < 8U; ++k) {
                        gb_u64 raw = packed_read_any(sa_view, sp0.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                        gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                        if (!resolve_raw_sa_locus(meta, l_read, raw, sp0.dir(), sp0.length, sp0.r_start, pst, pr, pg)) continue;
                        if (pg < sj_lim) { s0a[c0] = pst; g0a[c0++] = pg; }
                        else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                            gb_u64 sj_off = pg - sj_lim; gb_u64 sj1 = sj_off % gb_u64(meta.sjdb_length);
                            if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp0.length)) > gb_u64(meta.sjdb_overhang)) {
                                gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                                if (isj < meta.sjdb_n) { s0a[c0] = pst; g0a[c0++] = sj_table[isj].d_start + sj1; }
                            }
                        }
                    }
                    SeedPiece sp1 = seed_in[p1_best];
                    for (gb_u64 k = 0ULL; k < sp1.n_rep() && c1 < 8U; ++k) {
                        gb_u64 raw = packed_read_any(sa_view, sp1.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                        gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                        if (!resolve_raw_sa_locus(meta, l_read, raw, sp1.dir(), sp1.length, sp1.r_start, pst, pr, pg)) continue;
                        if (pg < sj_lim) { s1a[c1] = pst; g1a[c1++] = pg; }
                        else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                            gb_u64 sj_off = pg - sj_lim; gb_u64 sj1 = sj_off % gb_u64(meta.sjdb_length);
                            if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp1.length)) > gb_u64(meta.sjdb_overhang)) {
                                gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                                if (isj < meta.sjdb_n) { s1a[c1] = pst; g1a[c1++] = sj_table[isj].d_start + sj1; }
                            }
                        }
                    }
                    gb_u32 pairs = 0U; gb_u32 bs = 0U; gb_u64 bg = 0ULL;
                    for (gb_u32 i = 0U; i < c0; ++i) {
                        for (gb_u32 j = 0U; j < c1; ++j) {
                            if (s0a[i] == s1a[j] && g0a[i] + 655360ULL >= g1a[j] && g1a[j] + 655360ULL >= g0a[i]) {
                                ++pairs; bs = s0a[i]; bg = g0a[i];
                            }
                        }
                    }
                    if (pairs == 1U) { s_s0_str = bs; s_anchor = bg; s_has_str = 1U; }
                }
            }
        }
        __syncthreads();
        if (s_has_str == 0U) { __syncthreads(); continue; }

        const gb_u32 s0_str   = s_s0_str;
        const gb_u64 anchor_g = s_anchor;

        // Phase 2a: 32x coalesced scan of ALL nrep <= 50 anchor seeds
        for (gb_u32 p = 0U; p < sum.n_p; ++p) {
            SeedPiece sp = seed_in[p];
            gb_u64 nrep  = sp.n_rep();
            if (nrep == 0ULL || nrep > 50ULL) continue;
            gb_u64 plen  = sp.length;
            gb_u32 pdir  = sp.dir();
            gb_u32 pfrag = sp.i_frag();
            gb_u64 pr0   = sp.r_start;
            if (is_se && pfrag != 0U) {
                if (lane == 0U) atomicOr(&s_cnts[2], 4U);
                continue;
            }
            for (gb_u64 k = gb_u64(lane); k < nrep; k += 32ULL) {
                gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (!resolve_raw_sa_locus(meta, l_read, raw_sa, pdir, plen, pr0, pst, pr, pg)) {
                    atomicOr(&s_cnts[2], 4U);
                    continue;
                }
                if (pg < sj_lim) {
                    bool in_win = (pst == s0_str) && (pg + 655360ULL >= anchor_g) && (pg <= anchor_g + 655360ULL);
                    if (in_win) {
                        gb_u32 sl = atomicAdd(&s_cnts[0], 1U);
                        if (sl < 48U) {
                            s_in_g[sl]    = pg;
                            s_in_pack[sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | ((pfrag & 1U) << 18U);
                        } else { atomicOr(&s_cnts[2], 1U); }
                    } else {
                        if (plen >= 15ULL) mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
                        gb_u32 sl = atomicAdd(&s_cnts[1], 1U);
                        if (sl < 256U) {
                            s_out_g[sl]    = pg;
                            s_out_meta[sl] = gb_u8((pst << 2U) | (1U << (pfrag & 1U)));
                            s_out_pk[sl]   = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | ((pfrag & 1U) << 18U);
                        } else { atomicOr(&s_cnts[2], 2U); }
                    }
                } else {
                    if (meta.sjdb_length == 0U || sj_table == nullptr || meta.sjdb_n == 0U) {
                        atomicOr(&s_cnts[2], 4U);
                        continue;
                    }
                    gb_u64 sj_off = pg - sj_lim;
                    gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                    if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) continue;
                    gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                    if (isj >= meta.sjdb_n) { atomicOr(&s_cnts[2], 4U); continue; }
                    SjdbEntry sje = sj_table[isj];
                    bool in_win = (pst == s0_str) && (sje.d_start + 655360ULL >= anchor_g) && (sje.d_start <= anchor_g + 655360ULL);
                    if (in_win) {
                        gb_u32 sl = atomicAdd(&s_cnts[0], 1U);
                        if (sl < 48U) {
                            s_in_g[sl]    = gb_u64(isj);
                            s_in_pack[sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) |
                                            ((pfrag & 1U) << 18U) | (1U << 19U) | ((gb_u32(sj1) & 0x3FFU) << 20U);
                        } else { atomicOr(&s_cnts[2], 1U); }
                    } else {
                        if (plen >= 15ULL) mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
                        gb_u32 sl = atomicAdd(&s_cnts[1], 2U);
                        if (sl + 1U < 256U) {
                            gb_u8 om = gb_u8((pst << 2U) | (1U << (pfrag & 1U)));
                            gb_u64 sp_r = pr + (gb_u64(meta.sjdb_overhang) - sj1);
                            gb_u32 pk_d = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | ((pfrag & 1U) << 18U) | ((pr < 512ULL) ? 0U : (1U << 19U));
                            gb_u32 pk_a = (gb_u32(sp_r) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | ((pfrag & 1U) << 18U) | ((sp_r < 512ULL) ? 0U : (1U << 19U));
                            s_out_g[sl]      = sje.d_start + sj1; s_out_meta[sl]      = om; s_out_pk[sl]      = pk_d;
                            s_out_g[sl + 1U] = sje.a_start;       s_out_meta[sl + 1U] = om; s_out_pk[sl + 1U] = pk_a;
                        } else { atomicOr(&s_cnts[2], 2U); }
                    }
                }
            }
        }
        __syncthreads();

        if (lane == 0U) {
            gb_u32 fl = s_cnts[2];
            s_min_ow0 = ~0ULL; s_max_ow0 = 0ULL; s_min_ow1 = ~0ULL; s_max_ow1 = 0ULL;
            s_ow_mask0 = 0ULL; s_ow_mask1 = 0ULL;
            if ((fl & 7U) != 0U) {
                summaries[r_idx].fast_pad = (fl & 1U) ? 17U : ((fl & 2U) ? 18U : 19U);
            } else {
                gb_u32 raw_ow = s_cnts[1];
                gb_u32 nu = 0U;
                bool ok_ow = true;
                gb_u32 ow_rej = 0U;
                for (gb_u32 i = 0U; i < raw_ow; ++i) {
                    gb_u64 wg   = s_out_g[i];
                    gb_u8  wm   = s_out_meta[i];
                    gb_u32 wpk  = s_out_pk[i];
                    gb_u32 ws   = wm >> 2U;
                    gb_u32 wf   = (wpk >> 18U) & 1U;
                    gb_u64 pr_h = gb_u64(wpk & 0x1FFU);
                    bool   is_sj_h    = ((wpk >> 19U) & 1U) != 0U;
                    bool   valid_diag = (!is_sj_h) && (wg >= pr_h);
                    gb_u64 diag_g     = valid_diag ? (wg - pr_h) : 0ULL;
                    bool merged = false;
                    gb_u32 nf = is_se ? 0U : wf;
                    for (gb_u32 w = 0U; w < nu; ++w) {
                        if ((s_out_meta[w] >> 2U) == ws &&
                            wg + 1000000ULL >= s_out_g[w] && wg <= s_out_g[w] + 1000000ULL) {
                            gb_u32 cur_c = s_ow_cnt[w][nf];
                            if (cur_c < 8U) {
                                if (!valid_diag) {
                                    s_ow_cnt[w][nf] = 8U;
                                } else {
                                    bool dup = false;
                                    for (gb_u32 d = 0U; d < cur_c; ++d) {
                                        if (s_ow_hitg[w][nf][d] == diag_g) { dup = true; break; }
                                    }
                                    if (!dup) {
                                        if (cur_c < 5U) { s_ow_hitg[w][nf][cur_c] = diag_g; s_ow_cnt[w][nf] = cur_c + 1U; }
                                        else { s_ow_cnt[w][nf] = 8U; }
                                    }
                                }
                            }
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        if (nu < 128U) {
                            s_out_g[nu]    = wg;
                            s_out_meta[nu] = wm;
                            s_ow_cnt[nu][0] = (nf == 0U) ? (valid_diag ? 1U : 8U) : 0U;
                            s_ow_cnt[nu][1] = (nf == 1U) ? (valid_diag ? 1U : 8U) : 0U;
                            if (valid_diag) s_ow_hitg[nu][nf][0] = diag_g;
                            ++nu;
                        } else { ok_ow = false; ow_rej = 20U; break; }
                    }
                }
                if (ok_ow) {
                    for (gb_u32 w = 0U; w < nu; ++w) {
                        gb_u32 c0 = s_ow_cnt[w][0], c1 = s_ow_cnt[w][1];
                        if (!is_se && c0 >= 6U && c1 >= 6U) { ok_ow = false; ow_rej = 21U; break; }
                        if (is_se && c0 >= 6U) { ok_ow = false; ow_rej = 21U; break; }
                        s_ow_p2a[w][0] = gb_u8(c0);
                        s_ow_p2a[w][1] = gb_u8(c1);
                        s_out_meta[w]  = gb_u8(s_out_meta[w] & ~3U);
                        gb_u64 wg = s_out_g[w];
                        gb_u32 b_lo = gb_u32(((wg > 1000000ULL) ? (wg - 1000000ULL) : 0ULL) >> 26U);
                        gb_u32 b_hi = gb_u32((wg + 1000000ULL) >> 26U);
                        gb_u64 bbits = ((b_lo < 64U) ? (1ULL << b_lo) : 0ULL) | ((b_hi < 64U) ? (1ULL << b_hi) : 0ULL);
                        if ((s_out_meta[w] >> 2U) == 0U) {
                            if (wg < s_min_ow0) s_min_ow0 = wg;
                            if (wg > s_max_ow0) s_max_ow0 = wg;
                            s_ow_mask0 |= bbits;
                        } else {
                            if (wg < s_min_ow1) s_min_ow1 = wg;
                            if (wg > s_max_ow1) s_max_ow1 = wg;
                            s_ow_mask1 |= bbits;
                        }
                    }
                }
                if (ok_ow && (sum.n_a <= 4096ULL || nu <= 16U)) { s_ok2b = 1U; s_n_ow = nu; }
                else { summaries[r_idx].fast_pad = (ow_rej != 0U) ? ow_rej : 20U; }
            }
        }
        __syncthreads();
        if (s_ok2b == 0U) { __syncthreads(); continue; }

        const gb_u32 n_ow     = s_n_ow;
        const gb_u64 min_ow0  = s_min_ow0, max_ow0 = s_max_ow0;
        const gb_u64 min_ow1  = s_min_ow1, max_ow1 = s_max_ow1;
        const gb_u64 ow_mask0 = s_ow_mask0, ow_mask1 = s_ow_mask1;

        // P0-1 fix: Phase 2b must dedup against diagonals already added by
        // earlier Phase 2b seeds as well as the Phase 2a base set.  The old
        // code only checked base_n (Phase 2a), so repeated hits from nrep>50
        // seeds on one diagonal could inflate c0 to >=6 and trigger a false
        // fp21 reject.  Use atomic CAS on the (5-slot) shared list; slots
        // [base_n..4] are pre-initialised to ~0ULL above.  Returns hit_ge6.
        auto add_p2b_diag = [&](gb_u32 w, gb_u32 nf, gb_u64 dg) -> bool {
            gb_u32 base_n = gb_u32(s_ow_p2a[w][nf]);
            if (base_n > 5U) { atomicOr(&s_ow_cnt[w][nf], 8U); return true; }
            for (gb_u32 d = 0U; d < base_n; ++d) {
                if (s_ow_hitg[w][nf][d] == dg) return false;
            };
            for (gb_u32 sl = base_n; sl < 5U; ++sl) {
                unsigned long long oldv = atomicCAS(
                    reinterpret_cast<unsigned long long*>(&s_ow_hitg[w][nf][sl]),
                    0xFFFFFFFFFFFFFFFFULL, static_cast<unsigned long long>(dg));
                if (oldv == 0xFFFFFFFFFFFFFFFFULL) {
                    atomicAdd(&s_ow_cnt[w][nf], 1U);
                    return false;
                };
                if (oldv == static_cast<unsigned long long>(dg)) return false;
            };
            atomicOr(&s_ow_cnt[w][nf], 8U);
            return true;
        };

        // Phase 2b: 32x coalesced scan of ALL nrep > 50 seeds with dead-window early-exit
        for (gb_u32 p = 0U; p < sum.n_p; ++p) {
            if ((s_cnts[2] & 15U) != 0U) break;
            SeedPiece sp = seed_in[p];
            gb_u64 nrep  = sp.n_rep();
            if (nrep <= 50ULL) continue;
            gb_u64 plen  = sp.length;
            gb_u32 pdir  = sp.dir();
            gb_u32 pfrag = sp.i_frag();
            gb_u64 pr0   = sp.r_start;
            gb_u32 f_idx = pfrag & 1U;
            for (gb_u64 k = gb_u64(lane); k < nrep; k += 32ULL) {
                if ((((k >> 5U) & 3U) == 0U) && (s_cnts[2] & 15U) != 0U) break;
                gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (!resolve_raw_sa_locus(meta, l_read, raw_sa, pdir, plen, pr0, pst, pr, pg)) {
                    atomicOr(&s_cnts[2], 4U);
                    continue;
                }
                if (pg < sj_lim) {
                    bool in_win = (pst == s0_str) && (pg + 655360ULL >= anchor_g) && (pg <= anchor_g + 655360ULL);
                    if (in_win) {
                        gb_u32 sl = atomicAdd(&s_cnts[0], 1U);
                        if (sl < 48U) {
                            s_in_g[sl]    = pg;
                            s_in_pack[sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) | (f_idx << 18U);
                        } else { atomicOr(&s_cnts[2], 1U); }
                    } else if (n_ow > 0U) {
                        gb_u64 lo_b = (pst == 0U) ? min_ow0 : min_ow1;
                        gb_u64 hi_b = (pst == 0U) ? max_ow0 : max_ow1;
                        gb_u32 b64  = gb_u32(pg >> 26U);
                        gb_u64 om   = (pst == 0U) ? ow_mask0 : ow_mask1;
                        if (pg + 1000000ULL >= lo_b && pg <= hi_b + 1000000ULL && (b64 >= 64U || ((om >> b64) & 1ULL) != 0ULL)) {
                            bool valid_d = (pg >= pr);
                            gb_u64 diag_g = valid_d ? (pg - pr) : 0ULL;
                            gb_u8 f_bit = gb_u8(1U << f_idx);
                            bool marked_p2b = false;
                            for (gb_u32 w = 0U; w < n_ow; ++w) {
                                gb_u8 wm = s_out_meta[w];
                                if ((wm >> 2U) == pst &&
                                    pg + 1000000ULL >= s_out_g[w] && pg <= s_out_g[w] + 1000000ULL) {
                                    if (!marked_p2b && plen >= 15ULL) { mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen)); marked_p2b = true; }
                                    gb_u32 nf = is_se ? 0U : f_idx;
                                    bool hit_ge6 = false;
                                    if (valid_d) {
                                        hit_ge6 = add_p2b_diag(w, nf, diag_g);
                                    } else {
                                        atomicOr(&s_ow_cnt[w][nf], 8U);
                                        hit_ge6 = true;
                                    };
                                    if (hit_ge6 && (is_se || s_ow_cnt[w][1U - nf] >= 6U)) {
                                        atomicOr(&s_cnts[2], 8U);
                                    }
                                }
                            }
                        }
                    }
                } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                    gb_u64 sj_off = pg - sj_lim;
                    gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                    if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) continue;
                    gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                    if (isj >= meta.sjdb_n) continue;
                    SjdbEntry sje = sj_table[isj];
                    bool in_win = (pst == s0_str) && (sje.d_start + 655360ULL >= anchor_g) && (sje.d_start <= anchor_g + 655360ULL);
                    if (in_win) {
                        gb_u32 sl = atomicAdd(&s_cnts[0], 1U);
                        if (sl < 48U) {
                            s_in_g[sl]    = gb_u64(isj);
                            s_in_pack[sl] = (gb_u32(pr) & 0x1FFU) | ((gb_u32(plen) & 0x1FFU) << 9U) |
                                            (f_idx << 18U) | (1U << 19U) | ((gb_u32(sj1) & 0x3FFU) << 20U);
                        } else { atomicOr(&s_cnts[2], 1U); }
                    } else if (n_ow > 0U) {
                        gb_u64 sp_r = pr + (gb_u64(meta.sjdb_overhang) - sj1);
                        bool ok_dd = (sje.d_start + sj1 >= pr);
                        bool ok_da = (sje.a_start >= sp_r);
                        gb_u64 dd_g = ok_dd ? (sje.d_start + sj1 - pr) : 0ULL;
                        gb_u64 da_g = ok_da ? (sje.a_start - sp_r) : 0ULL;
                        for (gb_u32 w = 0U; w < n_ow; ++w) {
                            if ((s_out_meta[w] >> 2U) == pst) {
                                gb_u64 wg = s_out_g[w];
                                bool hit_d = (sje.d_start + 1000000ULL >= wg && sje.d_start <= wg + 1000000ULL);
                                bool hit_a = (sje.a_start + 1000000ULL >= wg && sje.a_start <= wg + 1000000ULL);
                                if (hit_d || hit_a) {
                                    if (plen >= 15ULL) mark_ow_cov(gb_u32(pr0), gb_u32(pr0 + plen));
                                    gb_u32 nf = is_se ? 0U : f_idx;
                                    auto push_p2b_diag = [&](bool ok_dg, gb_u64 dg) {
                                        bool hit_ge6 = false;
                                        if (ok_dg) {
                                            hit_ge6 = add_p2b_diag(w, nf, dg);
                                        } else {
                                            atomicOr(&s_ow_cnt[w][nf], 8U);
                                            hit_ge6 = true;
                                        };
                                        if (hit_ge6 && (is_se || s_ow_cnt[w][1U - nf] >= 6U)) atomicOr(&s_cnts[2], 8U);
                                    };
                                    if (hit_d) push_p2b_diag(ok_dd, dd_g);
                                    if (hit_a) push_p2b_diag(ok_da, da_g);
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Phase 2c: 32x parallel exact Kadane max-subarray score upper-bound per outside window
        if (n_ow > 0U) {
            const gb_u8* read_seq = seq_flat + read_off;
            const gb_u8* G_base   = g1_base + meta.g_pad_offset;
            auto eval_env_kadane_max = [&](gb_u32 ws, gb_u32 f_idx, const gb_u64* diags, gb_u32 nd) -> gb_u32 {
                gb_u32 m_lo = 0U, m_hi = l_read;
                if (!is_se) {
                    gb_u32 ws_lfrag = (ws == 0U) ? 0U : 1U;
                    gb_u32 ws_len_L = (ws == 0U) ? l_m0 : l_m1;
                    if (f_idx == ws_lfrag) { m_lo = 0U; m_hi = ws_len_L; }
                    else                   { m_lo = ws_len_L + 1U; m_hi = l_read; }
                }
                gb_u32 m_len = m_hi - m_lo;
                for (gb_u32 d = 0U; d < nd; ++d) {
                    if (diags[d] + gb_u64(m_hi) > sj_lim) return m_len + 32U;
                }
                int cur = 0, best = 0;
                if (nd == 1U) {
                    gb_u64 diag_g = diags[0];
                    for (gb_u32 rpos = m_lo; rpos < m_hi; ++rpos) {
                        gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                        gb_u8 gv = G_base[diag_g + gb_u64(rpos)];
                        if (gv >= 5U) { cur = 0; continue; }
                        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                        cur += sc; if (cur < 0) cur = 0; if (cur > best) best = cur;
                    }
                    return gb_u32(best);
                }
                for (gb_u32 rpos = m_lo; rpos < m_hi; ++rpos) {
                    gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                    int sc = -1;
                    bool any_valid = false;
                    for (gb_u32 d = 0U; d < nd; ++d) {
                        gb_u8 gv = G_base[diags[d] + gb_u64(rpos)];
                        if (gv >= 5U) continue;
                        any_valid = true;
                        if ((rv | gv) >= 4U) { if (sc < 0) sc = 0; }
                        else if (rv == gv)   { sc = 1; break; }
                    }
                    if (!any_valid) { cur = 0; continue; }
                    cur += sc; if (cur < 0) cur = 0; if (cur > best) best = cur;
                }
                return gb_u32(best) + 2U * (nd - 1U);
            };
            for (gb_u32 w = lane; w < n_ow; w += 32U) {
                gb_u32 ws = s_out_meta[w] >> 2U;
                gb_u32 c0 = s_ow_cnt[w][0];
                gb_u32 c1 = is_se ? 0U : s_ow_cnt[w][1];
                gb_u32 ub0 = (c0 == 0U) ? 0U : ((c0 <= 5U) ? eval_env_kadane_max(ws, 0U, s_ow_hitg[w][0], c0) : ((is_se ? l_read : l_m0) + 32U));
                gb_u32 ub1 = (is_se || c1 == 0U) ? 0U : ((c1 <= 5U) ? eval_env_kadane_max(ws, 1U, s_ow_hitg[w][1], c1) : (l_m1 + 32U));
                s_ow_ub[w] = ub0 + ub1;
            }
        }
        __syncthreads();

        // Phase 3 (Lane 0): Main-window assembly + exact certification + max_ow_ub export
        if (lane == 0U) {
        do {
            gb_u32 fl = s_cnts[2];
            if ((fl & 15U) != 0U) { summaries[r_idx].fast_pad = (fl & 1U) ? 17U : ((fl & 2U) ? 18U : ((fl & 4U) ? 19U : 21U)); break; }
            gb_u32 max_ow_ub = 0U;
            for (gb_u32 w = 0U; w < n_ow; ++w) { if (s_ow_ub[w] > max_ow_ub) max_ow_ub = s_ow_ub[w]; }
            if (n_ow > 0U && max_ow_ub >= (is_se ? l_read : (l_m0 + l_m1))) { summaries[r_idx].fast_pad = 22U; break; }

            const gb_u32 left_frag = is_se ? 0U : ((s0_str == 0U) ? 0U : 1U);
            const gb_u32 len_L     = is_se ? l_read : ((s0_str == 0U) ? l_m0 : l_m1);
            const gb_u32 len_R     = is_se ? 0U     : ((s0_str == 0U) ? l_m1 : l_m0);
            const gb_u32 r_off_R   = is_se ? l_read : (len_L + 1U);
            const gb_u32 n_in      = s_cnts[0];
            if (n_in == 0U || n_in > 48U) break;

            gb_u8  g_off_cnt[2] = {0U, 0U};
            gb_u64 g_off0[2]    = {0ULL, 0ULL};
            bool   has_sj[2]    = {false, false};
            gb_u8  sj_cnt[2]    = {0U, 0U};
            bool   has_g0[2]    = {false, false};
            gb_u32 sj_id[2]     = {kNoSjId, kNoSjId};
            gb_u32 sj_sp[2]     = {0U, 0U};
            gb_u32 sj2_id[2]    = {kNoSjId, kNoSjId};
            gb_u32 sj2_sp[2]    = {0U, 0U};
            gb_u64 m_g0[2]      = {0ULL, 0ULL}, m_g1[2] = {0ULL, 0ULL}, m_g2[2] = {0ULL, 0ULL};
            gb_u8  sh_l[2]      = {0U, 0U}, sh_r[2] = {0U, 0U}, sj_mot[2] = {0U, 0U};
            gb_u8  sh2_l[2]     = {0U, 0U}, sh2_r[2] = {0U, 0U}, sj2_mot[2] = {0U, 0U};
            gb_u16 mate_rmin[2] = {0xFFFFU, 0xFFFFU}, mate_rmax[2] = {0U, 0U};
            bool   any_sj = false, ok_asm = true;

            for (gb_u32 i = 0U; i < n_in; ++i) {
                gb_u32 pk = s_in_pack[i];
                gb_u64 pr = gb_u64(pk & 0x1FFU), plen = gb_u64((pk >> 9U) & 0x1FFU);
                gb_u32 pfrag = (pk >> 18U) & 1U;
                bool is_sj = ((pk >> 19U) & 1U) != 0U;
                gb_u32 m = 0U; gb_u64 loc_r = pr; gb_u32 m_len = len_L;
                if (!is_se) {
                    if (pfrag == left_frag) { if (pr + plen > gb_u64(len_L)) { ok_asm = false; break; } m = 0U; loc_r = pr; m_len = len_L; }
                    else { if (pr < gb_u64(r_off_R) || pr + plen > gb_u64(l_read)) { ok_asm = false; break; } m = 1U; loc_r = pr - gb_u64(r_off_R); m_len = len_R; }
                } else if (pr + plen > gb_u64(len_L)) { ok_asm = false; break; }
                if (!is_sj) {
                    gb_u64 pg = s_in_g[i];
                    if (pg < loc_r) { g_off_cnt[m] = 3U; continue; }
                    gb_u64 gl = pg - loc_r;
                    gb_u16 r0 = gb_u16(loc_r), r1 = gb_u16(loc_r + plen);
                    if (r0 < mate_rmin[m]) mate_rmin[m] = r0; if (r1 > mate_rmax[m]) mate_rmax[m] = r1;
                    if (g_off_cnt[m] == 0U) { g_off0[m] = gl; g_off_cnt[m] = 1U; }
                    else if (g_off_cnt[m] == 1U && g_off0[m] != gl) { g_off_cnt[m] = 2U; }
                } else {
                    gb_u32 isj = gb_u32(s_in_g[i]);
                    gb_u32 sj1 = (pk >> 20U) & 0x3FFU;
                    SjdbEntry sje = sj_table[isj];
                    if (sje.motif == 0U) { ok_asm = false; break; }
                    const gb_u32 rt_sjdb_ov_r = (params.align_sjdb_overhang_min > 0U) ? params.align_sjdb_overhang_min : 3U;
                    const gb_u64 rt_imax_r    = (params.align_intron_max > 0U) ? gb_u64(params.align_intron_max) : 655360ULL;
                    gb_u32 len_D = meta.sjdb_overhang - sj1;
                    gb_u32 split_k = gb_u32(loc_r) + len_D;
                    if (split_k < rt_sjdb_ov_r || split_k + rt_sjdb_ov_r > m_len) { ok_asm = false; break; }
                    gb_u64 d_end = sje.d_start + gb_u64(meta.sjdb_overhang);
                    gb_u64 g1 = sje.a_start;
                    if (d_end >= g1 || (g1 - d_end) > rt_imax_r || d_end < gb_u64(split_k)) { ok_asm = false; break; }
                    gb_u64 g0 = d_end - gb_u64(split_k);
                    if (sj_cnt[m] == 0U) {
                        sj_cnt[m] = 1U; has_sj[m] = true; has_g0[m] = true;
                        sj_id[m] = isj; sj_sp[m] = split_k; m_g0[m] = g0; m_g1[m] = g1;
                        sh_l[m] = sje.shift_l; sh_r[m] = sje.shift_r; sj_mot[m] = sje.motif;
                    } else if (sj_id[m] == isj && sj_sp[m] == split_k) {
                    } else if (sj_cnt[m] == 1U) {
                        if (split_k == sj_sp[m]) { ok_asm = false; break; }
                        sj_cnt[m] = 2U;
                        if (split_k > sj_sp[m]) {
                            sj2_id[m] = isj; sj2_sp[m] = split_k; m_g2[m] = g1;
                            sh2_l[m] = sje.shift_l; sh2_r[m] = sje.shift_r; sj2_mot[m] = sje.motif;
                        } else {
                            sj2_id[m] = sj_id[m]; sj2_sp[m] = sj_sp[m]; m_g2[m] = m_g1[m];
                            sh2_l[m] = sh_l[m]; sh2_r[m] = sh_r[m]; sj2_mot[m] = sj_mot[m];
                            sj_id[m] = isj; sj_sp[m] = split_k; m_g0[m] = g0; m_g1[m] = g1;
                            sh_l[m] = sje.shift_l; sh_r[m] = sje.shift_r; sj_mot[m] = sje.motif;
                        }
                    } else if (!(sj2_id[m] == isj && sj2_sp[m] == split_k)) { ok_asm = false; break; }
                    gb_u16 sr0 = gb_u16(loc_r), sr1 = gb_u16(loc_r + plen);
                    if (sr0 < mate_rmin[m]) mate_rmin[m] = sr0; if (sr1 > mate_rmax[m]) mate_rmax[m] = sr1;
                    any_sj = true;
                }
            }
            if (!ok_asm) break;

            gb_u32 n_mc = is_se ? 1U : 2U;
            for (gb_u32 m = 0U; m < n_mc; ++m) {
                if (!has_sj[m]) {
                    if (g_off_cnt[m] != 1U) { ok_asm = false; break; }
                    has_g0[m] = true; m_g0[m] = g_off0[m];
                } else if (sj_cnt[m] == 2U) {
                    gb_u64 mid_d_end = sj_table[sj2_id[m]].d_start + gb_u64(meta.sjdb_overhang);
                    gb_u32 mid_len   = sj2_sp[m] - sj_sp[m];
                    if (mid_len < 3U || mid_d_end <= m_g1[m] || (mid_d_end - m_g1[m]) != gb_u64(mid_len)) { ok_asm = false; break; }
                }
            }
            if (!ok_asm) break;

            bool force_intron_d[2] = {false, false};
            bool force_intron_a[2] = {false, false};
            if (any_sj) {
                for (gb_u32 i = 0U; i < n_in; ++i) {
                    gb_u32 pk = s_in_pack[i];
                    if (((pk >> 19U) & 1U) != 0U) continue;
                    gb_u32 pfrag = (pk >> 18U) & 1U;
                    gb_u32 m = (is_se || pfrag == left_frag) ? 0U : 1U;
                    if (!has_sj[m]) continue;
                    gb_u64 pr = gb_u64(pk & 0x1FFU), plen = gb_u64((pk >> 9U) & 0x1FFU);
                    gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
                    gb_u64 pg = s_in_g[i];
                    gb_u64 spk = gb_u64(sj_sp[m]);
                    bool ok_donor = (pg >= loc_r) && ((pg - loc_r) == m_g0[m]) && ((loc_r + plen) <= (spk + gb_u64(sh_r[m])));
                    if (sj_cnt[m] == 1U) {
                        bool ok_acc = ((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk);
                        if ((pg >= loc_r) && ((pg - loc_r) == m_g0[m]) && (loc_r + plen) > spk) force_intron_a[m] = true;
                        if (((pg + spk) == (m_g1[m] + loc_r)) && loc_r < spk) force_intron_d[m] = true;
                        if (!ok_donor && !ok_acc) { ok_asm = false; break; }
                    } else {
                        gb_u64 spk2 = gb_u64(sj2_sp[m]);
                        bool ok_mid = ((pg + spk) == (m_g1[m] + loc_r)) && ((loc_r + gb_u64(sh_l[m])) >= spk) && ((loc_r + plen) <= (spk2 + gb_u64(sh2_r[m])));
                        bool ok_ex2 = ((pg + spk2) == (m_g2[m] + loc_r)) && ((loc_r + gb_u64(sh2_l[m])) >= spk2);
                        if (!ok_donor && !ok_mid && !ok_ex2) { ok_asm = false; break; }
                    }
                }
            }
            if (!ok_asm) break;

            auto has_ow_in_range = [&](gb_u32 r0, gb_u32 r1) -> bool {
                if (r0 >= 320U || r1 <= r0) return false;
                if (r1 > 320U) r1 = 320U;
                gb_u32 w0 = r0 >> 5U, w1 = (r1 - 1U) >> 5U;
                for (gb_u32 w = w0; w <= w1; ++w) {
                    gb_u32 lo = (w == w0) ? (r0 & 31U) : 0U;
                    gb_u32 hi = (w == w1) ? (((r1 - 1U) & 31U) + 1U) : 32U;
                    gb_u32 len = hi - lo;
                    gb_u32 m = (len >= 32U) ? 0xFFFFFFFFU : (((1U << len) - 1U) << lo);
                    if ((s_out_cov[w] & m) != 0U) return true;
                }
                return false;
            };
            auto check_se_tail_kadane_safe = [&](gb_u32 c_l0, gb_u32 c_r0, gb_u8 mm_l, gb_u32 kept_tot, bool is_contig, gb_u32 n_sj, gb_u32 max_sub_ex) -> bool {
                if (mm_l > 3U || n_ow == 0U || n_ow > 128U) return false;
                gb_u32 m_sc_ub = (kept_tot + 2U * n_sj > 2U * gb_u32(mm_l)) ? (kept_tot + 2U * n_sj - 2U * gb_u32(mm_l)) : 0U;
                gb_u32 rt_drop_u = params.chim_nonchim_score_drop_min;
                gb_u32 drop_thr = (l_read > rt_drop_u) ? (l_read - rt_drop_u) : 0U;
                gb_u32 min_chim_lb = (m_sc_ub > 6U && (m_sc_ub - 6U) > drop_thr) ? (m_sc_ub - 6U) : drop_thr;
                if (2U * max_ow_ub >= min_chim_lb) return false;
                if (!is_contig && (max_sub_ex + max_ow_ub >= min_chim_lb)) return false;
                if (c_l0 <= 16U && c_r0 <= 16U) return true;
                if (drop_thr <= m_sc_ub) return false;
                gb_u32 max_allow_k = drop_thr - m_sc_ub;
                const gb_u8* read_seq = seq_flat + read_off;
                const gb_u8* G_base   = g1_base + meta.g_pad_offset;
                auto kd_range = [&](gb_u32 ws, gb_u64 diag_g, gb_u32 r_lo, gb_u32 r_hi) -> gb_u32 {
                    if (r_lo >= r_hi || r_hi > l_read) return 0U;
                    if (diag_g + gb_u64(l_read) > sj_lim) return (r_hi - r_lo) + 32U;
                    int cur = 0, best = 0;
                    for (gb_u32 rpos = r_lo; rpos < r_hi; ++rpos) {
                        gb_u8 rv = (ws == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                        gb_u8 gv = G_base[diag_g + gb_u64(rpos)];
                        if (gv >= 5U) { cur = 0; continue; }
                        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
                        cur += sc; if (cur < 0) cur = 0; if (cur > best) best = cur;
                    }
                    return gb_u32(best);
                };
                for (gb_u32 w = 0U; w < n_ow; ++w) {
                    if (s_ow_ub[w] < max_allow_k) continue;
                    gb_u32 ws = s_out_meta[w] >> 2U;
                    gb_u32 c0 = s_ow_cnt[w][0];
                    if (c0 == 0U) continue;
                    if (c0 >= 6U) return false;
                    gb_u32 cl_ow = (s0_str == ws) ? c_l0 : c_r0;
                    gb_u32 cr_ow = (s0_str == ws) ? c_r0 : c_l0;
                    gb_u32 kw = 0U;
                    for (gb_u32 d = 0U; d < c0; ++d) {
                        gb_u32 kl = (cl_ow > 0U) ? kd_range(ws, s_ow_hitg[w][0][d], 0U, cl_ow) : 0U;
                        gb_u32 kr = (cr_ow > 0U) ? kd_range(ws, s_ow_hitg[w][0][d], l_read - cr_ow, l_read) : 0U;
                        kw += ((kl > kr) ? kl : kr);
                    }
                    if (c0 > 1U) kw += 2U * (c0 - 1U);
                    if (kw >= max_allow_k) return false;
                }
                return true;
            };
            const gb_u32 no_chim_flag = (n_ow == 0U || max_ow_ub < 12U) ? 1U : 0U;
            if (!any_sj) {
                if (is_se) {
                    if (!has_g0[0] || (m_g0[0] + gb_u64(l_read)) > sj_lim) break;
                    gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
                    if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                 0U, m_g0[0], l_read, mate_rmin[0], mate_rmax[0],
                                                 v64, mm_l, c_l0, c_r0)) break;
                    if (n_ow > 0U) {
                        gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0);
                        gb_u32 kept_tot = (l_read > tot_clip) ? (l_read - tot_clip) : 0U;
                        const gb_u32 rt_mm_r = (params.out_filter_multimap_score_range > 0U) ? params.out_filter_multimap_score_range : 1U;
                        if (kept_tot <= max_ow_ub + 11U + rt_mm_r + 2U * gb_u32(mm_l)) break;
                    }
                    gb_u32 tail_no_chim = 0U;
                    if (mm_l <= 3U) {
                        gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
                        gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
                        bool lo_bad = (tail_lo > 0U) && has_ow_in_range(0U, tail_lo);
                        bool hi_bad = (tail_hi > 0U) && has_ow_in_range(l_read - tail_hi, l_read);
                        if (!lo_bad && !hi_bad) tail_no_chim = 4U;
                        else if (no_chim_flag == 0U) {
                            gb_u32 kt = (l_read > gb_u32(c_l0) + gb_u32(c_r0)) ? (l_read - gb_u32(c_l0) - gb_u32(c_r0)) : 0U;
                            if (check_se_tail_kadane_safe(gb_u32(c_l0), gb_u32(c_r0), mm_l, kt, true, 0U, 0U)) tail_no_chim = 4U;
                        }
                    }
                    sum.fast_ok = 1U; sum.fast_str = gb_u8(s0_str);
                    sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[0];
                    sum.fast_len_left = gb_u16(l_read); sum.fast_len_right = 0U;
                    sum.fast_mm_left = mm_l; sum.fast_mm_right = 0U;
                    sum.fast_novel_flags = 0U; sum.fast_sj_id0 = kNoSjId; sum.fast_sj_id1 = kNoSjId;
                    sum.fast_sj_split0 = 0U; sum.fast_sj_split1 = 0U; sum.fast_t_span = l_read;
                    sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = 0U; sum.fast_clip_r1 = 0U;
                    gb_u32 single_ow_flag = (n_ow <= 1U) ? 8U : 0U;
                    sum.fast_pad = 0x80000000U | (max_ow_ub & 0xFFFFU); sum.fast_sj2_id0 = kNoSjId; sum.fast_sj2_id1 = kNoSjId;
                    sum.fast_sj2_split0 = 0U; sum.fast_sj2_split1 = 0U; sum.fast_pad2 = no_chim_flag | tail_no_chim | single_ow_flag;
                    summaries[r_idx] = sum;
                } else {
                    if (!has_g0[0] || !has_g0[1]) break;
                    gb_u64 g_left = m_g0[0], g_right = m_g0[1];
                    if ((g_left + gb_u64(len_L)) > sj_lim || (g_right + gb_u64(len_R)) > sj_lim) break;
                    gb_u64 raw_diff = (g_right >= g_left) ? (g_right - g_left) : (g_left - g_right);
                    if (raw_diff > 655360ULL) break;
                    gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
                    if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                 0U, g_left, len_L, mate_rmin[0], mate_rmax[0],
                                                 v64, mm_l, c_l0, c_r0)) { summaries[r_idx].fast_pad = 24U; break; }
                    if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                 r_off_R, g_right, len_R, mate_rmin[1], mate_rmax[1],
                                                 v64, mm_r, c_l1, c_r1)) { summaries[r_idx].fast_pad = 24U; break; }
                    gb_u32 tot_mm = gb_u32(mm_l) + gb_u32(mm_r);
                    if (tot_mm > 10U) { summaries[r_idx].fast_pad = 26U; break; }
                    gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1);
                    if (n_ow > 0U) {
                        gb_u32 kept_tot = (len_L + len_R > tot_clip) ? (len_L + len_R - tot_clip) : 0U;
                        const gb_u32 rt_mm_r = (params.out_filter_multimap_score_range > 0U) ? params.out_filter_multimap_score_range : 1U;
                        if (kept_tot <= max_ow_ub + 11U + rt_mm_r + 2U * tot_mm) { summaries[r_idx].fast_pad = 25U; break; }
                    }
                    gb_u64 gL_c = g_left + gb_u64(c_l0), gR_c = g_right + gb_u64(c_l1);
                    gb_u64 eL_c = g_left + gb_u64(len_L - c_r0), eR_c = g_right + gb_u64(len_R - c_r1);
                    gb_u32 inv_flag = 0U;
                    if (gL_c > gR_c || eL_c > eR_c) {
                        if (gR_c + 120ULL < gL_c || eR_c + 120ULL < eL_c) break;
                        inv_flag = 2U;
                    }
                    gb_u64 min_g = (gL_c < gR_c) ? gL_c : gR_c;
                    gb_u64 max_e = (eL_c > eR_c) ? eL_c : eR_c;
                    gb_u64 span  = (inv_flag == 0U && (g_right + gb_u64(len_R)) >= g_left && g_left <= g_right)
                                 ? ((g_right + gb_u64(len_R)) - g_left) : (max_e - min_g);
                    const gb_u64 rt_mgap_r = (params.align_mates_gap_max > 0U) ? gb_u64(params.align_mates_gap_max) : 655360ULL;
                    if (span > rt_mgap_r) break;
                    gb_u32 tail_no_chim = 0U;
                    if (inv_flag == 0U && tot_mm <= 3U) {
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
                    sum.fast_ok = 1U; sum.fast_str = gb_u8(s0_str);
                    sum.fast_g_left = g_left; sum.fast_g_right = g_right;
                    sum.fast_len_left = gb_u16(len_L); sum.fast_len_right = gb_u16(len_R);
                    sum.fast_mm_left = mm_l; sum.fast_mm_right = mm_r;
                    sum.fast_novel_flags = 0U; sum.fast_sj_id0 = kNoSjId; sum.fast_sj_id1 = kNoSjId;
                    sum.fast_sj_split0 = 0U; sum.fast_sj_split1 = 0U; sum.fast_t_span = gb_u32(span);
                    sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = c_l1; sum.fast_clip_r1 = c_r1;
                    sum.fast_pad = 0x80000000U | (max_ow_ub & 0xFFFFU); sum.fast_sj2_id0 = kNoSjId; sum.fast_sj2_id1 = kNoSjId;
                    sum.fast_sj2_split0 = 0U; sum.fast_sj2_split1 = 0U; sum.fast_pad2 = no_chim_flag | inv_flag | tail_no_chim;
                    summaries[r_idx] = sum;
                }
            } else {
                if (is_se) {
                    // Primary SE (STARsolo): the rescue kernel's spliced unique path has the
                    // same contiguous/shifted-splice completeness gap as the primary fast path
                    // (full-3B parity cases 32402814/177919884/122957085/...). Fall back to CPU
                    // for exact STAR multimap selection; contiguous rescue (fast_ok=1) stays on.
                    if ((params.cert_flags & 8U) != 0U) break;
                    if (!has_sj[0]) break;
                    gb_u64 g_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(l_read - sj2_sp[0])) : (m_g1[0] + gb_u64(l_read - sj_sp[0]));
                    if (g_end > sj_lim) break;
                    const gb_u32 rt_mm_r = (params.out_filter_multimap_score_range > 0U) ? params.out_filter_multimap_score_range : 1U;
                    gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
                    if (sj_cnt[0] == 2U) {
                        if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                    0U, l_read, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                                    sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                                    v64, mm_l, c_l0, c_r0, 10U, 6U, int(rt_mm_r))) break;
                    } else {
                        if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                   0U, l_read, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], false,
                                                   mate_rmin[0], mate_rmax[0], v64, mm_l, c_l0, c_r0,
                                                   sh_l[0], sh_r[0], force_intron_d[0], force_intron_a[0], 10U, nullptr, int(rt_mm_r))) break;
                    }
                    if (n_ow > 0U) {
                        gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0);
                        gb_u32 kept_tot = (l_read > tot_clip) ? (l_read - tot_clip) : 0U;
                        if (kept_tot <= max_ow_ub + 11U + rt_mm_r + 2U * gb_u32(mm_l)) break;
                    }
                    gb_u32 tail_no_chim = 0U;
                    if (mm_l <= 3U) {
                        gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
                        gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
                        bool lo_bad = (tail_lo > 0U) && has_ow_in_range(0U, tail_lo);
                        bool hi_bad = (tail_hi > 0U) && has_ow_in_range(l_read - tail_hi, l_read);
                        if (!lo_bad && !hi_bad) tail_no_chim = 4U;
                        else if (no_chim_flag == 0U) {
                            gb_u32 kt = (l_read > gb_u32(c_l0) + gb_u32(c_r0)) ? (l_read - gb_u32(c_l0) - gb_u32(c_r0)) : 0U;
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
                            if (check_se_tail_kadane_safe(gb_u32(c_l0), gb_u32(c_r0), mm_l, kt, false, gb_u32(sj_cnt[0]), max_sub)) tail_no_chim = 4U;
                        }
                    }
                    sum.fast_ok = 2U; sum.fast_str = gb_u8(s0_str);
                    sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[0];
                    sum.fast_len_left = gb_u16(l_read); sum.fast_len_right = 0U;
                    sum.fast_mm_left = mm_l; sum.fast_mm_right = 0U;
                    sum.fast_novel_flags = 0U; sum.fast_sj_id0 = sj_id[0]; sum.fast_sj_id1 = kNoSjId;
                    sum.fast_sj_split0 = gb_u16(sj_sp[0]); sum.fast_sj_split1 = 0U; sum.fast_t_span = l_read;
                    sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = 0U; sum.fast_clip_r1 = 0U;
                    gb_u32 single_ow_flag = (n_ow <= 1U) ? 8U : 0U;
                    sum.fast_pad = 0x80000000U | (max_ow_ub & 0xFFFFU); sum.fast_sj2_id0 = sj2_id[0]; sum.fast_sj2_id1 = kNoSjId;
                    sum.fast_sj2_split0 = gb_u16(sj2_sp[0]); sum.fast_sj2_split1 = 0U; sum.fast_pad2 = no_chim_flag | tail_no_chim | single_ow_flag;
                    summaries[r_idx] = sum;
                } else {
                    if (!has_g0[0] || !has_g0[1]) break;
                    gb_u64 L_beg = m_g0[0];
                    gb_u64 L_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(len_L - sj2_sp[0]))
                                 : has_sj[0]         ? (m_g1[0] + gb_u64(len_L - sj_sp[0])) : (m_g0[0] + gb_u64(len_L));
                    gb_u64 R_beg = m_g0[1];
                    gb_u64 R_end = (sj_cnt[1] == 2U) ? (m_g2[1] + gb_u64(len_R - sj2_sp[1]))
                                 : has_sj[1]         ? (m_g1[1] + gb_u64(len_R - sj_sp[1])) : (m_g0[1] + gb_u64(len_R));
                    if (L_end > sj_lim || R_end > sj_lim) break;
                    bool same_intron_1 = (sj_cnt[0] == 1U && sj_cnt[1] == 1U &&
                                          ((m_g0[0] + gb_u64(sj_sp[0])) == (m_g0[1] + gb_u64(sj_sp[1]))) && (m_g1[0] == m_g1[1]));
                    if ((L_beg > R_beg || L_end > R_end) && !same_intron_1) break;
                    gb_u64 t_span = 0ULL;
                    if (sj_cnt[0] == 2U || sj_cnt[1] == 2U) {
                        if (L_end <= R_beg) {
                            if ((R_beg - L_end) > 655360ULL) break;
                            t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R);
                        } else if (sj_cnt[0] == 2U && sj_cnt[1] == 2U) {
                            if (sj_id[0] == sj_id[1] && sj2_id[0] == sj2_id[1]) {
                                if (sj_sp[0] < sj_sp[1] || (len_R - sj2_sp[1]) < (len_L - sj2_sp[0])) break;
                                t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj2_sp[1]);
                            } else if (sj2_id[0] == sj_id[1]) {
                                if (sj2_sp[0] < sj_sp[1]) break;
                                t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                            } else break;
                        } else if (sj_cnt[0] == 2U && sj_cnt[1] == 1U) {
                            if (sj2_id[0] == sj_id[1]) {
                                if (R_beg < m_g1[0] || (sj2_sp[0] - sj_sp[0]) < sj_sp[1] || (len_R - sj_sp[1]) < (len_L - sj2_sp[0])) break;
                                t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                            } else if (R_beg >= m_g2[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                                t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                            } else break;
                        } else if (sj_cnt[0] == 1U && sj_cnt[1] == 2U) {
                            if (sj_id[0] == sj_id[1]) {
                                if (sj_sp[0] < sj_sp[1] || (len_L - sj_sp[0]) > (sj2_sp[1] - sj_sp[1])) break;
                                t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]);
                            } else if (R_beg >= m_g1[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                                t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                            } else break;
                        } else if (sj_cnt[0] == 2U && !has_sj[1]) {
                            if (R_beg < m_g2[0]) break;
                            t_span = gb_u64(len_L) + (R_end - L_end);
                        } else if (!has_sj[0] && sj_cnt[1] == 2U) {
                            if (L_end > m_g0[1] + gb_u64(sj_sp[1])) break;
                            t_span = (R_beg - L_beg) + gb_u64(len_R);
                        } else break;
                    } else if (has_sj[0] && !has_sj[1]) {
                        if (L_end > R_beg) { if (R_beg < m_g1[0]) break; t_span = gb_u64(len_L) + (R_end - L_end); }
                        else { if ((R_beg - L_end) > 655360ULL) break; t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R); }
                    } else if (!has_sj[0] && has_sj[1]) {
                        gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                        if (L_end > R_beg) { if (L_end > R_d_end) break; t_span = (R_beg - L_beg) + gb_u64(len_R); }
                        else { if ((R_beg - L_end) > 655360ULL) break; t_span = (R_beg - L_beg) + gb_u64(len_R); }
                    } else {
                        if (same_intron_1) { t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]); }
                        else {
                            gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                            if (R_beg < m_g1[0] || L_end > R_d_end) break;
                            if (L_end < R_beg && (R_beg - L_end) > 655360ULL) break;
                            t_span = gb_u64(sj_sp[0]) + (R_d_end - m_g1[0]) + gb_u64(len_R - sj_sp[1]);
                        }
                    }
                    const int rt_mm_ri = (params.out_filter_multimap_score_range > 0U) ? int(params.out_filter_multimap_score_range) : 1;
                    gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
                    if (sj_cnt[0] == 2U) {
                        if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                    0U, len_L, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                                    sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                                    v64, mm_l, c_l0, c_r0, 10U, 6U, rt_mm_ri)) break;
                    } else if (has_sj[0]) {
                        if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                   0U, len_L, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], false,
                                                   mate_rmin[0], mate_rmax[0], v64, mm_l, c_l0, c_r0,
                                                   sh_l[0], sh_r[0], force_intron_d[0], force_intron_a[0], 10U, nullptr, rt_mm_ri)) break;
                    } else {
                        if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                     0U, m_g0[0], len_L, mate_rmin[0], mate_rmax[0],
                                                     v64, mm_l, c_l0, c_r0)) break;
                    }
                    if (sj_cnt[1] == 2U) {
                        if (!check_spliced2_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                    r_off_R, len_R, sj_sp[1], sj2_sp[1], m_g0[1], m_g1[1], m_g2[1],
                                                    sj_mot[1], sj2_mot[1], mate_rmin[1], mate_rmax[1],
                                                    v64, mm_r, c_l1, c_r1, 10U, 6U, rt_mm_ri)) break;
                    } else if (has_sj[1]) {
                        if (!check_spliced_mate_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                   r_off_R, len_R, sj_sp[1], m_g0[1], m_g1[1], sj_mot[1], false,
                                                   mate_rmin[1], mate_rmax[1], v64, mm_r, c_l1, c_r1,
                                                   sh_l[1], sh_r[1], force_intron_d[1], force_intron_a[1], 10U, nullptr, rt_mm_ri)) break;
                    } else {
                        if (!check_contig_segment_mm(meta, g1_base, seq_flat, read_off, l_read, s0_str,
                                                     r_off_R, m_g0[1], len_R, mate_rmin[1], mate_rmax[1],
                                                     v64, mm_r, c_l1, c_r1)) break;
                    }
                    gb_u32 tot_mm = gb_u32(mm_l) + gb_u32(mm_r);
                    if (tot_mm > 10U) break;
                    gb_u32 tot_clip = gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1);
                    if (n_ow > 0U) {
                        gb_u32 kept_tot = (len_L + len_R > tot_clip) ? (len_L + len_R - tot_clip) : 0U;
                        const gb_u32 rt_mm_r = (params.out_filter_multimap_score_range > 0U) ? params.out_filter_multimap_score_range : 1U;
                        if (kept_tot <= max_ow_ub + 11U + rt_mm_r + 2U * tot_mm) break;
                    }
                    gb_u64 L_beg_c = m_g0[0] + gb_u64(c_l0), L_end_c = L_end - gb_u64(c_r0);
                    gb_u64 R_beg_c = m_g0[1] + gb_u64(c_l1), R_end_c = R_end - gb_u64(c_r1);
                    gb_u32 inv_flag = 0U;
                    if (L_beg_c > R_beg_c || L_end_c > R_end_c) {
                        if (!same_intron_1 || R_beg_c + 120ULL < L_beg_c || R_end_c + 120ULL < L_end_c) break;
                        inv_flag = 2U;
                    }
                    gb_u32 tail_no_chim = 0U;
                    if (inv_flag == 0U && tot_mm <= 3U) {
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
                    sum.fast_ok = 2U; sum.fast_str = gb_u8(s0_str);
                    sum.fast_g_left = m_g0[0]; sum.fast_g_right = m_g0[1];
                    sum.fast_len_left = gb_u16(len_L); sum.fast_len_right = gb_u16(len_R);
                    sum.fast_mm_left = mm_l; sum.fast_mm_right = mm_r;
                    sum.fast_novel_flags = 0U; sum.fast_sj_id0 = sj_id[0]; sum.fast_sj_id1 = sj_id[1];
                    sum.fast_sj_split0 = gb_u16(sj_sp[0]); sum.fast_sj_split1 = gb_u16(sj_sp[1]);
                    sum.fast_t_span = gb_u32(t_span);
                    sum.fast_clip_l0 = c_l0; sum.fast_clip_r0 = c_r0; sum.fast_clip_l1 = c_l1; sum.fast_clip_r1 = c_r1;
                    sum.fast_pad = 0x80000000U | (max_ow_ub & 0xFFFFU); sum.fast_sj2_id0 = sj2_id[0]; sum.fast_sj2_id1 = sj2_id[1];
                    sum.fast_sj2_split0 = gb_u16(sj2_sp[0]); sum.fast_sj2_split1 = gb_u16(sj2_sp[1]);
                    sum.fast_pad2 = no_chim_flag | inv_flag | tail_no_chim;
                    summaries[r_idx] = sum;
                }
            }
        } while (0);
        }
        __syncthreads();
    }
}

// Pass 2.5 (Strike 50A): Skip certified peOverlap merged queries (0-MM, 1..6-MM, spliced, read-through)
GPUBIO_GLOBAL void star_mmp_compact_merged_kernel(
    SeedSearchParams params,
    ReadSeedSummary* __restrict__ summaries,
    const gb_u32* __restrict__ merged_parents,
    KernelDispatchFlags kflags,
    gb_u32* __restrict__ active_count_dev,
    gb_u32* __restrict__ active_merged_ids)
{
    if ((params.cert_flags & (16U | 128U)) != 0U) return; // small-genome / PE safe gate
    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= kflags.batch_read_count) return;

    const gb_u32 rt_mm_range = (params.out_filter_multimap_score_range > 0U) ? params.out_filter_multimap_score_range : 1U;
    gb_u32 q_idx       = kflags.batch_read_offset + tid;
    gb_u32 p_info      = merged_parents[q_idx];
    gb_u32 parent_r    = p_info & 0xFFFFU;
    gb_u32 m_len_exp   = (p_info >> 16U) & 0x1FFFU;
    bool   can_skip    = (p_info >> 31U) != 0U;
    bool   can_skip_rt = ((p_info >> 30U) & 1U) != 0U;
    bool   can_skip_mm = ((p_info >> 29U) & 1U) != 0U;

    if (can_skip || can_skip_rt || can_skip_mm) {
        ReadSeedSummary p_sum = summaries[parent_r];
        gb_u32 tot_mm    = gb_u32(p_sum.fast_mm_left) + gb_u32(p_sum.fast_mm_right);
        bool   from_p2b  = ((p_sum.fast_pad & 0x80000000U) != 0U);
        gb_u32 ow_ub_p   = (p_sum.fast_pad & 0xFFFFU);
        bool   no_chim_p = ((p_sum.fast_pad2 & 1U) != 0U) && (!from_p2b || ow_ub_p == 0U);
        bool   do_skip   = false;
        if (can_skip || can_skip_mm) {
            bool inner_clean = ((p_sum.fast_clip_r0 | p_sum.fast_clip_l1) == 0U) && ((p_sum.fast_pad2 & 2U) == 0U) && (p_sum.fast_t_span == m_len_exp);
            bool tail_ok     = ((p_sum.fast_pad2 & 4U) != 0U) && (!from_p2b || ow_ub_p == 0U) && (tot_mm <= 3U) && (m_len_exp > gb_u32(p_sum.fast_clip_l0) + gb_u32(p_sum.fast_clip_r1) + 20U);
            gb_u32 c_out_sum = gb_u32(p_sum.fast_clip_l0) + gb_u32(p_sum.fast_clip_r1);
            gb_u32 l_min_m   = (p_sum.fast_len_left < p_sum.fast_len_right) ? gb_u32(p_sum.fast_len_left) : gb_u32(p_sum.fast_len_right);
            bool res_ow_ok   = from_p2b &&
                               (p_sum.fast_clip_l0 < 15U && p_sum.fast_clip_r1 < 15U) &&
                               (c_out_sum == 0U || (c_out_sum + 2U * tot_mm < 20U)) &&
                               (l_min_m > c_out_sum + ow_ub_p + 12U + rt_mm_range + 2U * tot_mm);
            gb_u32 non_ov_end = (m_len_exp > gb_u32(p_sum.fast_len_left)) ? (m_len_exp - gb_u32(p_sum.fast_len_left)) : 0U;
            bool mm_clip_ok   = (gb_u32(p_sum.fast_clip_l0) <= non_ov_end && gb_u32(p_sum.fast_clip_r1) <= non_ov_end);
            // Strike 58B: Never skip clipped 0-MM reads when no_chim_p==0 (avoids 40K full CPU mRA->mapOneRead fallbacks!)
            bool mm_skip_ok   = (p_sum.fast_clip_l0 < 15U && p_sum.fast_clip_r1 < 15U) && (can_skip
                ? ((tot_mm == 0U && c_out_sum <= 14U && (!from_p2b || ow_ub_p == 0U || (c_out_sum == 0U && l_min_m > ow_ub_p + 12U + rt_mm_range))) || tail_ok || ((no_chim_p || res_ow_ok) && tot_mm <= 3U))
                : (mm_clip_ok && (no_chim_p || res_ow_ok) && tot_mm <= 3U));
            bool skip_c = (p_sum.fast_ok == 1U) && inner_clean && mm_skip_ok;
            bool sj_compat = (p_sum.fast_sj_id0 == p_sum.fast_sj_id1 && p_sum.fast_sj2_id0 == p_sum.fast_sj2_id1);
            if (!sj_compat && p_sum.fast_ok == 2U && inner_clean && m_len_exp >= gb_u32(p_sum.fast_len_right) && (gb_u32(p_sum.fast_len_left) + gb_u32(p_sum.fast_len_right)) >= m_len_exp) {
                gb_u32 ov_beg = m_len_exp - gb_u32(p_sum.fast_len_right);
                gb_u32 ov_len = gb_u32(p_sum.fast_len_left) + gb_u32(p_sum.fast_len_right) - m_len_exp;
                bool m0_out = (p_sum.fast_sj_id0 == kNoSjId) || (gb_u32(p_sum.fast_sj_split0) > 30U && gb_u32(p_sum.fast_sj_split0) + 12U < ov_beg && (p_sum.fast_sj2_id0 == kNoSjId || gb_u32(p_sum.fast_sj2_split0) + 12U < ov_beg));
                gb_u32 m1_tail = (p_sum.fast_sj2_id1 != kNoSjId) ? (gb_u32(p_sum.fast_len_right) - gb_u32(p_sum.fast_sj2_split1)) : (gb_u32(p_sum.fast_len_right) - gb_u32(p_sum.fast_sj_split1));
                bool m1_out = (p_sum.fast_sj_id1 == kNoSjId) || (m1_tail > 30U && gb_u32(p_sum.fast_sj_split1) > ov_len + 12U && (p_sum.fast_sj2_id1 == kNoSjId || gb_u32(p_sum.fast_sj2_split1) > ov_len + 12U));
                sj_compat = (m0_out && m1_out);
            }
            bool skip_s = (p_sum.fast_ok == 2U) && inner_clean && sj_compat && mm_skip_ok;
            do_skip = (skip_c || skip_s);
        } else if (can_skip_rt && ((p_sum.fast_pad2 & 2U) == 0U) && tot_mm <= 3U &&
                   p_sum.fast_mm_left == p_sum.fast_mm_right &&
                   m_len_exp > gb_u32(p_sum.fast_len_left) && p_sum.fast_len_left == p_sum.fast_len_right) {
            gb_u32 s0 = m_len_exp - gb_u32(p_sum.fast_len_left);
            gb_u32 n_ov_rt = (gb_u32(p_sum.fast_len_left) > s0) ? (gb_u32(p_sum.fast_len_left) - s0) : 0U;
            bool rt_res_ok = ((p_sum.fast_pad & 0x80000000U) != 0U) && (s0 < 15U) &&
                             (2U * s0 + 2U * gb_u32(p_sum.fast_mm_left) < 20U) &&
                             (n_ov_rt > (p_sum.fast_pad & 0xFFFFU) + 12U + rt_mm_range + 2U * gb_u32(p_sum.fast_mm_left));
            bool rt_tail_ok = ((p_sum.fast_pad2 & 4U) != 0U) && (tot_mm <= 3U) && (n_ov_rt > 20U) &&
                              ((p_sum.fast_pad & 0x80000000U) != 0U) &&
                              (n_ov_rt > (p_sum.fast_pad & 0xFFFFU) + 12U + rt_mm_range + 2U * gb_u32(p_sum.fast_mm_left));
            bool rt_geom = (no_chim_p || rt_res_ok || rt_tail_ok) &&
                           ((p_sum.fast_clip_l0 | p_sum.fast_clip_r1) == 0U) &&
                           (gb_u32(p_sum.fast_clip_r0) == s0) && (gb_u32(p_sum.fast_clip_l1) == s0) &&
                           (p_sum.fast_g_left == p_sum.fast_g_right + gb_u64(s0));
            if (rt_geom) {
                if (p_sum.fast_ok == 1U) do_skip = true;
                else if (p_sum.fast_ok == 2U && p_sum.fast_sj_id0 != kNoSjId &&
                         p_sum.fast_sj_id0 == p_sum.fast_sj_id1 &&
                         p_sum.fast_sj2_id0 == kNoSjId && p_sum.fast_sj2_id1 == kNoSjId) do_skip = true;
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
            m_sum.fast_clip_l0 = 0; m_sum.fast_clip_r0 = 0;
            m_sum.fast_clip_l1 = 0; m_sum.fast_clip_r1 = 0;
            m_sum.fast_pad = 0;
            m_sum.fast_sj2_id0 = kNoSjId; m_sum.fast_sj2_id1 = kNoSjId;
            m_sum.fast_sj2_split0 = 0; m_sum.fast_sj2_split1 = 0;
            m_sum.fast_pad2 = 0;
            summaries[q_idx] = m_sum;
            return;
        }
    }

    gb_u32 dst = gpubio_atomic_add_u32(active_count_dev, 1U);
    active_merged_ids[dst] = q_idx;
}

// Pass 3A: 100%-dense MMP seed search on compacted active merged queries
template <typename SaView, bool kSparseD1 = false>
GPUBIO_GLOBAL void star_mmp_merged_dense_kernel(
    IndexMeta meta,
    SeedSearchParams params,
    const gb_u64* __restrict__ sai_start_table,
    const gb_u8* __restrict__ g1_base,
    const gb_u8* __restrict__ seq_flat,
    const gb_u32* __restrict__ read_offsets,
    const gb_u32* __restrict__ read_lengths,
    SeedPiece* __restrict__ pieces_flat,
    ReadSeedSummary* __restrict__ summaries,
    KernelDispatchFlags kflags,
    const gb_u32* __restrict__ active_count_dev,
    const gb_u32* __restrict__ active_merged_ids,
    SaView sa_view,
    const gb_u64* __restrict__ sai_base)
{
    gb_u32 active_n = *active_count_dev;
    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= active_n) return;

    gb_u32 q_idx = active_merged_ids[tid];
    DirectArrayView sai_view{sai_base + meta.sai_u64_offset};
    SeedPiece* seed_out = pieces_flat + gb_u64(q_idx) * gb_u64(params.max_seeds_per_read);

    ReadSeedSummary sum;
    map_one_read_seeds_ex_t<SaView, DirectArrayView, kSparseD1, false>(
        meta, params, g1_base, sa_view, sai_view, sai_start_table,
        seq_flat, gb_u64(read_offsets[q_idx]), read_lengths[q_idx],
        (kflags.use_vec64 != 0U), seed_out, sum, false, nullptr);
    summaries[q_idx] = sum;
}

// Pass 3B: Certify compacted active merged queries & compact uncertified SE reads for Pass 3R rescue
template <typename SaView>
GPUBIO_GLOBAL void star_mmp_certify_dense_kernel(
    IndexMeta meta,
    SeedSearchParams params,
    const gb_u8* __restrict__ g1_base,
    const gb_u8* __restrict__ seq_flat,
    const gb_u32* __restrict__ read_offsets,
    const gb_u32* __restrict__ read_lengths,
    const SeedPiece* __restrict__ pieces_flat,
    ReadSeedSummary* __restrict__ summaries,
    KernelDispatchFlags kflags,
    const gb_u32* __restrict__ active_count_dev,
    const gb_u32* __restrict__ active_merged_ids,
    SaView sa_view,
    const SjdbEntry* __restrict__ sj_table,
    gb_u32* __restrict__ rescue_ids,
    gb_u32* __restrict__ rescue_cnt)
{
    gb_u32 active_n = *active_count_dev;
    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= active_n) return;

    gb_u32 r_idx = active_merged_ids[tid];
    ReadSeedSummary sum = summaries[r_idx];
    if (sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U || sum.fast_ok != 0U) return;

    gb_u32 l_packed = read_lengths[r_idx];
    gb_u32 l_read   = l_packed & 0xFFFFU;
    gb_u32 l_m0     = l_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;

    const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
    try_certify_fast_contig_t(
        meta, sa_view, g1_base, (meta.sjdb_n > 0U ? sj_table : nullptr),
        seq_flat, gb_u64(read_offsets[r_idx]),
        l_read, l_m0, (kflags.use_vec64 != 0U), seed_in, sum, params);
    if (sum.fast_ok != 0U) {
        summaries[r_idx] = sum;
    } else {
        gb_u32 fp = sum.fast_pad;
        if (fp != 0U) summaries[r_idx].fast_pad = fp;
        if (rescue_ids != nullptr && rescue_cnt != nullptr &&
            (fp == 2U || fp == 13U || fp == 14U)) {
            gb_u64 na_lim = (fp == 14U) ? 24576ULL : 4096ULL;
            if (sum.n_a > 0ULL && sum.n_a <= na_lim) {
                gb_u32 dst = gpubio_atomic_add_u32(rescue_cnt, 1U);
                rescue_ids[dst] = r_idx;
            } else if (sum.n_a > na_lim) {
                summaries[r_idx].fast_pad = (fp == 14U) ? 28U : ((fp == 13U) ? 27U : 16U);
            }
        }
    }
}

// Pass 3M-prep (Strike 63B): Post-Pass-3R compaction of ALL uncertified active Merged SE reads
GPUBIO_GLOBAL void star_mmp_compact_se_mm_cands_kernel(
    const gb_u32* __restrict__ active_count_dev,
    const gb_u32* __restrict__ active_merged_ids,
    const gb_u32* __restrict__ read_lengths,
    const ReadSeedSummary* __restrict__ summaries,
    gb_u32* __restrict__ mm_cand_ids,
    gb_u32* __restrict__ mm_cand_cnt)
{
    gb_u32 active_n = *active_count_dev;
    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= active_n) return;
    gb_u32 r_idx = active_merged_ids[tid];
    ReadSeedSummary sum = summaries[r_idx];
    if (sum.fast_ok != 0U || sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U ||
        sum.n_a == 0ULL || sum.n_a > 45000ULL) return;
    gb_u32 l_read = read_lengths[r_idx] & 0xFFFFU;
    if (l_read < 16U) return;
    gb_u32 dst = gpubio_atomic_add_u32(mm_cand_cnt, 1U);
    mm_cand_ids[dst] = r_idx;
}

// Pass 3M (Strike 63B): Block-Cooperative Shared-Memory GPU Multi-Window Certifier for Merged SE Reads!
// Certifies multi-window SE reads (1..20 loci, 0/1/2 SJs, soft-clips, Envelope Kadane dominance)
// directly into shared mm_loci -> eliminates CPU fb_mra_peov!
struct SeWinAcc {
    gb_u64 anc_g;
    int    win_min_off;
    int    win_max_off;
    int    g_c_off[kMaxWinDiag];
    gb_u32 sj_id[kMaxWinSj];
    gb_u32 sj_pk[kMaxWinSj]; // sp(10) | (rmin(10)<<10) | (rmax(10)<<20)
    gb_u8  g_rmin_lo[kMaxWinDiag];
    gb_u8  g_rmax_lo[kMaxWinDiag];
    gb_u8  g_rmin_hi;
    gb_u8  g_rmax_hi;
    gb_u8  str;
    gb_u8  g_cnt;
    gb_u8  sj_cnt;
    gb_u8  has_edge_sj;
    gb_u8  conflict;

    GPUBIO_DEVICE inline gb_u64 get_win_min() const { return gb_u64((long long)anc_g + (long long)win_min_off); }
    GPUBIO_DEVICE inline gb_u64 get_win_max() const { return gb_u64((long long)anc_g + (long long)win_max_off); }
    GPUBIO_DEVICE inline void   set_win_min(gb_u64 v) { win_min_off = (int)((long long)v - (long long)anc_g); }
    GPUBIO_DEVICE inline void   set_win_max(gb_u64 v) { win_max_off = (int)((long long)v - (long long)anc_g); }
    GPUBIO_DEVICE inline gb_u64 get_gc(gb_u32 d) const { return gb_u64((long long)anc_g + (long long)g_c_off[d]); }
    GPUBIO_DEVICE inline void   set_gc(gb_u32 d, gb_u64 v) { g_c_off[d] = (int)((long long)v - (long long)anc_g); }
    GPUBIO_DEVICE inline gb_u16 get_g_rmin(gb_u32 d) const { return gb_u16(g_rmin_lo[d]) | (gb_u16((g_rmin_hi >> d) & 1U) << 8U); }
    GPUBIO_DEVICE inline gb_u16 get_g_rmax(gb_u32 d) const { return gb_u16(g_rmax_lo[d]) | (gb_u16((g_rmax_hi >> d) & 1U) << 8U); }
    GPUBIO_DEVICE inline void   set_g_rmin(gb_u32 d, gb_u16 v) {
        g_rmin_lo[d] = gb_u8(v & 0xFFU);
        if (v & 0x100U) g_rmin_hi |= gb_u8(1U << d); else g_rmin_hi &= gb_u8(~(1U << d));
    }
    GPUBIO_DEVICE inline void   set_g_rmax(gb_u32 d, gb_u16 v) {
        g_rmax_lo[d] = gb_u8(v & 0xFFU);
        if (v & 0x100U) g_rmax_hi |= gb_u8(1U << d); else g_rmax_hi &= gb_u8(~(1U << d));
    }
    GPUBIO_DEVICE inline gb_u16 get_sj_sp(gb_u32 s) const { return gb_u16(sj_pk[s] & 0x3FFU); }
    GPUBIO_DEVICE inline gb_u16 get_sj_rmin(gb_u32 s) const { return gb_u16((sj_pk[s] >> 10U) & 0x3FFU); }
    GPUBIO_DEVICE inline gb_u16 get_sj_rmax(gb_u32 s) const { return gb_u16((sj_pk[s] >> 20U) & 0x3FFU); }
    GPUBIO_DEVICE inline void   set_sj_pk(gb_u32 s, gb_u16 sp, gb_u16 rmin, gb_u16 rmax) {
        sj_pk[s] = (gb_u32(sp) & 0x3FFU) | ((gb_u32(rmin) & 0x3FFU) << 10U) | ((gb_u32(rmax) & 0x3FFU) << 20U);
    }
};

struct SeLaneRes {
    gb_u64 g_left;
    gb_u32 sj_id0;
    gb_u32 sj2_id0;
    int    score_val;
    gb_u16 sj_split0;
    gb_u16 sj2_split0;
    gb_u8  clip_l0;
    gb_u8  clip_r0;
    gb_u8  str;
    gb_u8  mm_left;
    gb_u8  flags;
    gb_u8  state;
    gb_u8  fail_reason;
    gb_u8  loc2_idx; // 0xFFU = none, 0..3 = index into s_loc2

    GPUBIO_DEVICE inline FastMultimapLocus to_mm_locus() const {
        FastMultimapLocus o{};
        o.g_left     = g_left;
        o.g_right    = g_left;
        o.sj_id0     = sj_id0;
        o.sj_id1     = kNoSjId;
        o.sj2_id0    = sj2_id0;
        o.sj2_id1    = kNoSjId;
        o.sj_split0  = sj_split0;
        o.sj_split1  = 0U;
        o.sj2_split0 = sj2_split0;
        o.sj2_split1 = 0U;
        o.clip_l0    = clip_l0;
        o.clip_r0    = clip_r0;
        o.clip_l1    = 0U;
        o.clip_r1    = 0U;
        o.str        = str;
        o.mm_left    = mm_left;
        o.mm_right   = 0U;
        o.flags      = flags;
        o.pad        = 0U;
        return o;
    }
};

GPUBIO_DEVICE GPUBIO_FORCEINLINE bool eval_mm_mrg_od_unspliced(
    const SeWinAcc& w,
    const gb_u8* __restrict__ G,
    const gb_u8* __restrict__ seq_flat,
    gb_u64 read_off,
    const gb_u8* r_sm,
    bool use_sm_seq,
    gb_u32 w_str,
    gb_u32 l_read,
    gb_u64 sj_lim,
    gb_u64 best_g0,
    gb_u64 best_g_len,
    gb_u8 best_mm,
    gb_u8 best_cl,
    gb_u8 best_cr,
    bool indel_imp,
    bool emit_tie2,
    gb_u64 q_g0,
    bool q_hs1,
    gb_u64 q_acc,
    bool q_hs2,
    gb_u64 q_ex2,
    int rt_mm_range = 1)
{
    auto r_base = [&](gb_u32 pos) -> gb_u8 {
        if (use_sm_seq) return r_sm[pos];
        const gb_u8* rs_fb = seq_flat + read_off;
        return (w_str == 0U) ? rs_fb[pos] : complement_base(rs_fb[l_read - 1U - pos]);
    };
    auto kad_od = [&](gb_u64 dg, gb_u32 j_beg, gb_u32 j_end) -> int {
        int cur = 0, bst = 0;
        for (gb_u32 jj = j_beg; jj < j_end; ++jj) {
            gb_u8 rv = r_base(jj);
            gb_u8 gv = G[dg + jj];
            int d = ((rv | gv) >= 4U || rv == gv) ? 1 : -1;
            cur += d; if (cur < 0) cur = 0; if (cur > bst) bst = cur;
        }
        return bst;
    };
    auto gpen_se0 = [](gb_u64 gl) -> int {
        int g = -int(ceilf(log2f(float(gl > 0ULL ? gl : 1ULL)) * -0.25f - 0.5f));
        return (g < 0) ? 0 : g;
    };
    gb_u16 m0_dp[321];
    gb_u8  m0_dp_state = 0U;
    const int lim_sc = int(l_read) - int(best_cl) - int(best_cr) - 2 * int(best_mm);
    const int gpen_w = gpen_se0(best_g_len);
    const int gpen_od_min = gpen_se0((lim_sc > 2) ? gb_u64(lim_sc - 2) : 1ULL);
    const int gpen_sav = (gpen_w > gpen_od_min) ? (gpen_w - gpen_od_min) : 0;
    const bool clean0_se = ((best_mm | best_cl | best_cr) == 0U);
    const bool use_m0_dp = (l_read <= 320U);

    for (gb_u8 di = 0U; di < w.g_cnt; ++di) {
        gb_u64 od = w.get_gc(di);
        bool is_tie2_unspl = emit_tie2 && !q_hs1 && (od == q_g0) && (od != best_g0);
        bool on_ex = (od == best_g0) ||
                     (emit_tie2 && ((od == q_g0) || (q_hs1 && od == q_acc) || (q_hs2 && od == q_ex2)));
        if (on_ex && !is_tie2_unspl) continue;
        if (best_mm > 6U || od + gb_u64(l_read) > sj_lim) return false;
        gb_u64 dd = (od > best_g0) ? (od - best_g0) : (best_g0 - od);
        if (!indel_imp && dd <= 20ULL) return false;
        if ((best_cl >= 3U && kad_od(od, 0U, (gb_u32(best_cl) + 8U < l_read ? gb_u32(best_cl) + 8U : l_read)) >= 4) ||
            (best_cr >= 3U && kad_od(od, (l_read > gb_u32(best_cr) + 8U ? l_read - gb_u32(best_cr) - 8U : 0U), l_read) >= 4)) {
            return false;
        }
        int gpen_sp_lb = gpen_se0((dd > 1ULL) ? dd : 1ULL);
        int gpen_inc_lb = (gpen_sp_lb > gpen_w) ? (gpen_sp_lb - gpen_w) : 0;
        int best_sp = 0, best_od = 0;
        if (od < best_g0) {
            if (use_m0_dp && m0_dp_state != 1U) {
                int s_cur = 0;
                m0_dp[l_read] = 0U;
                for (int j = int(l_read) - 1; j >= 0; --j) {
                    gb_u32 ju = gb_u32(j);
                    gb_u8 rv  = r_base(ju);
                    gb_u8 gv0 = G[best_g0 + ju];
                    int dm = ((rv | gv0) >= 4U) ? 0 : ((rv == gv0) ? 1 : -1);
                    s_cur += dm;
                    if (s_cur < 0) s_cur = 0;
                    m0_dp[ju] = gb_u16(s_cur);
                }
                m0_dp_state = 1U;
            }
            int cur = 0;
            for (gb_u32 jj = 0U; jj < l_read; ++jj) {
                gb_u8 rv  = r_base(jj);
                gb_u8 gv1 = G[od + jj];
                int d = ((rv | gv1) >= 4U || rv == gv1) ? 1 : -1;
                cur += d;
                if (cur < 0) cur = 0;
                if (cur > best_od) best_od = cur;
                gb_u32 sp = jj + 1U;
                if (dd >= 21ULL && sp >= 5U && sp + 5U <= l_read) {
                    int ub = use_m0_dp ? (cur + int(m0_dp[sp])) : (cur + int(l_read - sp));
                    if (dd > 500ULL) {
                        if (ub + 2 + rt_mm_range >= lim_sc) {
                            gb_u64 jS = od + gb_u64(sp);
                            gb_u64 jE = best_g0 + gb_u64(sp) - 1ULL;
                            gb_u8 b0 = G[jS], b1 = G[jS + 1ULL], b2 = G[jE - 1ULL], b3 = G[jE];
                            int sj_adj = 2 - gpen_inc_lb;
                            if ((b0 == 2U && b1 == 3U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 0U && b3 == 1U)) ub += sj_adj;
                            else if ((b0 == 2U && b1 == 1U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 2U && b3 == 1U)) ub += (sj_adj - 4);
                            else ub += (sj_adj - 8);
                            if (ub > best_sp) best_sp = ub;
                        }
                    } else {
                        if (ub > best_sp) best_sp = ub;
                    }
                }
            }
        } else {
            if (use_m0_dp && m0_dp_state != 2U) {
                int p_cur = 0;
                m0_dp[0] = 0U;
                for (gb_u32 j = 0U; j < l_read; ++j) {
                    gb_u8 rv  = r_base(j);
                    gb_u8 gv0 = G[best_g0 + j];
                    int dm = ((rv | gv0) >= 4U) ? 0 : ((rv == gv0) ? 1 : -1);
                    p_cur += dm;
                    if (p_cur < 0) p_cur = 0;
                    m0_dp[j + 1U] = gb_u16(p_cur);
                }
                m0_dp_state = 2U;
            }
            int cur = 0;
            for (int jj = int(l_read) - 1; jj >= 0; --jj) {
                gb_u32 ju = gb_u32(jj);
                gb_u8 rv  = r_base(ju);
                gb_u8 gv1 = G[od + ju];
                int d = ((rv | gv1) >= 4U || rv == gv1) ? 1 : -1;
                cur += d;
                if (cur < 0) cur = 0;
                if (cur > best_od) best_od = cur;
                if (dd >= 21ULL && ju >= 5U && ju + 5U <= l_read) {
                    int ub = use_m0_dp ? (int(m0_dp[ju]) + cur) : (int(ju) + cur);
                    if (dd > 500ULL) {
                        if (ub + 2 + rt_mm_range >= lim_sc) {
                            gb_u64 jS = best_g0 + gb_u64(ju);
                            gb_u64 jE = od + gb_u64(ju) - 1ULL;
                            gb_u8 b0 = G[jS], b1 = G[jS + 1ULL], b2 = G[jE - 1ULL], b3 = G[jE];
                            int sj_adj = 2 - gpen_inc_lb;
                            if ((b0 == 2U && b1 == 3U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 0U && b3 == 1U)) ub += sj_adj;
                            else if ((b0 == 2U && b1 == 1U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 2U && b3 == 1U)) ub += (sj_adj - 4);
                            else ub += (sj_adj - 8);
                            if (ub > best_sp) best_sp = ub;
                        }
                    } else {
                        if (ub > best_sp) best_sp = ub;
                    }
                }
            }
        }
        if (!is_tie2_unspl && best_od + rt_mm_range + gpen_sav >= lim_sc) return false;
        if (best_sp + rt_mm_range >= lim_sc) return false;
    }
    return true;
}

GPUBIO_DEVICE GPUBIO_FORCEINLINE void eval_mm_mrg_p2b(
    const SeWinAcc& w,
    SeLaneRes& lr,
    const gb_u8* __restrict__ G_base,
    const gb_u8* __restrict__ seq_flat,
    gb_u64 read_off,
    const gb_u8* r_sm,
    bool use_sm_seq,
    gb_u32 l_read,
    gb_u64 sj_lim,
    gb_u32 sjdb_overhang,
    const SjdbEntry* __restrict__ sj_table)
{
    const gb_u32 w_str = w.str;
    const gb_u8* read_seq = seq_flat + read_off;
    auto r_base2b = [&](gb_u32 pos) -> gb_u8 {
        return use_sm_seq ? r_sm[pos] : ((w_str == 0U) ? read_seq[pos] : complement_base(read_seq[l_read - 1U - pos]));
    };
    int ub_w = int(l_read) + 6;
    if (w.conflict == 0U && w.g_cnt <= kMaxWinDiag && w.sj_cnt <= kMaxWinSj) {
        gb_u64 u_diags[28];
        gb_u32 n_ud = 0U;
        bool oob_d = false;
        auto add_ud = [&](gb_u64 gd) {
            if (gd + gb_u64(l_read) > sj_lim) { oob_d = true; return; }
            for (gb_u32 ui = 0U; ui < n_ud; ++ui) { if (u_diags[ui] == gd) return; }
            if (n_ud < 28U) u_diags[n_ud++] = gd;
        };
        for (gb_u8 di = 0U; di < w.g_cnt; ++di) add_ud(w.get_gc(di));
        for (gb_u8 si = 0U; si < w.sj_cnt; ++si) {
            SjdbEntry ei = sj_table[w.sj_id[si]];
            gb_u16 spi = w.get_sj_sp(si);
            add_ud(ei.d_start + gb_u64(sjdb_overhang) - gb_u64(spi));
            if (ei.a_start >= gb_u64(spi)) add_ud(ei.a_start - gb_u64(spi)); else oob_d = true;
        }
        if (!oob_d) {
            int best = 0;
            bool ann_in_dp = false;
            if (n_ud == 1U) {
                const gb_u8* g_ptr0 = G_base + u_diags[0];
                int cur0 = 0;
                gb_u32 cur_l0 = 0U, best_l0 = 0U, best_r0 = 0U;
                for (gb_u32 j = 0U; j < l_read; ++j) {
                    gb_u8 rv = r_base2b(j);
                    int sc_k = 0;
                    if (rv < 4U) {
                        gb_u8 gv = g_ptr0[j];
                        sc_k = (gv == rv) ? 1 : ((gv >= 4U) ? 0 : -1);
                    }
                    cur0 += sc_k;
                    if (cur0 < 0) { cur0 = 0; cur_l0 = j + 1U; }
                    if (cur0 > best) { best = cur0; best_l0 = cur_l0; best_r0 = j + 1U; }
                }
                if (best >= 15 && (best_l0 >= 3U || l_read - best_r0 >= 3U) && int(best_r0 - best_l0) - best <= 4) {
                    best = int(l_read) + 2;
                }
            } else if (n_ud > 1U) {
            for (gb_u32 a = 1U; a < n_ud; ++a) {
                gb_u64 key = u_diags[a];
                int b = int(a) - 1;
                while (b >= 0 && u_diags[b] > key) { u_diags[b + 1] = u_diags[b]; --b; }
                u_diags[b + 1] = key;
            }
            bool has_close = false;
            for (gb_u32 a = 1U; a < n_ud; ++a) {
                if (u_diags[a] - u_diags[a - 1U] <= 64ULL) { has_close = true; break; }
            }
            if (n_ud <= 16U && !has_close) {
                int dp[16];
                gb_u8 k_ann_mask[16];
                for (gb_u32 k = 0U; k < n_ud; ++k) { dp[k] = 0; k_ann_mask[k] = 0U; }
                const bool use_motif_dp = (!w.has_edge_sj && n_ud > 1U);
                gb_u16 ann_lo[kMaxWinSj];
                gb_u16 ann_hi[kMaxWinSj];
                gb_u8  n_ann = (use_motif_dp && w.sj_cnt > 0U) ? w.sj_cnt : 0U;
                for (gb_u8 si = 0U; si < n_ann; ++si) {
                    SjdbEntry ei = sj_table[w.sj_id[si]];
                    gb_u16 sp_i = w.get_sj_sp(si);
                    gb_u64 acc_i = ei.a_start - gb_u64(sp_i);
                    ann_lo[si] = (sp_i > gb_u16(ei.shift_l)) ? gb_u16(sp_i - gb_u16(ei.shift_l)) : 0U;
                    ann_hi[si] = gb_u16(sp_i + gb_u16(ei.shift_r));
                    for (gb_u32 k = 1U; k < n_ud; ++k) {
                        if (u_diags[k] == acc_i) { k_ann_mask[k] |= gb_u8(1U << si); break; }
                    }
                }
                ann_in_dp = use_motif_dp;
                for (gb_u32 j = 0U; j < l_read; ++j) {
                    gb_u8 rv = r_base2b(j);
                    int pref_max = 0;
                    int pref_can = 0, pref_gc = 0;
                    const bool mid_j = (j >= 2U && j + 2U <= l_read);
                    for (gb_u32 k = 0U; k < n_ud; ++k) {
                        int old_k = dp[k];
                        int pre = old_k;
                        const gb_u64 gk_pos = u_diags[k] + gb_u64(j);
                        if (k > 0U) {
                            if (use_motif_dp) {
                                bool is_ann_k = false;
                                gb_u32 amsk = k_ann_mask[k];
                                while (amsk != 0U) {
                                    gb_u32 si = gpubio_ctz32(amsk);
                                    amsk &= amsk - 1U;
                                    if (j >= gb_u32(ann_lo[si]) && j <= gb_u32(ann_hi[si])) {
                                        is_ann_k = true; break;
                                    }
                                }
                                if (is_ann_k) {
                                    int jsc = pref_max + 2;
                                    if (jsc > pre) pre = jsc;
                                } else if (mid_j && gk_pos >= 2ULL) {
                                    if (pref_max - 8 > pre) pre = pref_max - 8;
                                    if (pref_can + 2 > pre || pref_gc - 2 > pre) {
                                        gb_u8 a0 = G_base[gk_pos - 2ULL];
                                        gb_u8 a1 = G_base[gk_pos - 1ULL];
                                        int jsc = pre;
                                        if (a0 == 0U && (a1 == 2U || a1 == 1U)) {
                                            if (pref_can + 2 > jsc) jsc = pref_can + 2;
                                            if (pref_gc - 2 > jsc) jsc = pref_gc - 2;
                                        } else if ((a0 == 2U && a1 == 1U) || (a0 == 0U && a1 == 3U)) {
                                            if (pref_can - 2 > jsc) jsc = pref_can - 2;
                                        }
                                        pre = jsc;
                                    }
                                } else {
                                    if (pref_max > pre) pre = pref_max;
                                }
                            } else {
                                if (pref_max > pre) pre = pref_max;
                            }
                        }
                        if (old_k > pref_max) pref_max = old_k;
                        const bool need_d0 = (use_motif_dp && mid_j && (old_k > pref_can || old_k > pref_gc));
                        gb_u8 gv = 4U;
                        if (rv < 4U || need_d0) gv = G_base[gk_pos];
                        if (need_d0 && (gv == 2U || gv == 1U || gv == 0U)) {
                            gb_u8 d1 = G_base[gk_pos + 1ULL];
                            if ((gv == 2U || gv == 1U) && d1 == 3U) {
                                if (old_k > pref_can) pref_can = old_k;
                            } else if ((gv == 2U && d1 == 1U) || (gv == 0U && d1 == 3U)) {
                                if (old_k > pref_gc) pref_gc = old_k;
                            }
                        }
                        int sc_k = 0;
                        if (rv < 4U) {
                            sc_k = (gv == rv) ? 1 : ((gv >= 4U) ? 0 : -1);
                        }
                        int v = pre + sc_k;
                        if (v < 0) v = 0;
                        dp[k] = v;
                        if (v > best) best = v;
                    }
                }
            } else {
                int cur = 0;
                for (gb_u32 j = 0U; j < l_read; ++j) {
                    gb_u8 rv = r_base2b(j);
                    int sc_j = -1;
                    if (rv >= 4U) sc_j = 0;
                    else {
                        for (gb_u32 ui = 0U; ui < n_ud; ++ui) {
                            gb_u8 gv = G_base[u_diags[ui] + gb_u64(j)];
                            if (gv == rv) { sc_j = 1; break; }
                            if (gv >= 4U && sc_j < 0) sc_j = 0;
                        }
                    }
                    cur += sc_j; if (cur < 0) cur = 0; if (cur > best) best = cur;
                }
            }
            }
            int max_ch = 0;
            if (!ann_in_dp && w.sj_cnt > 0U) {
                gb_u16 sp_min = 0xFFFFU, sp_max = 0U;
                for (gb_u8 si = 0U; si < w.sj_cnt; ++si) {
                    if (w.get_sj_sp(si) < sp_min) sp_min = w.get_sj_sp(si);
                    if (w.get_sj_sp(si) > sp_max) sp_max = w.get_sj_sp(si);
                }
                gb_u32 sp_span = gb_u32(sp_max - sp_min);
                max_ch = (sp_span < 3U) ? 1 : ((sp_span < 6U) ? 2 : 3);
                if (max_ch > int(w.sj_cnt)) max_ch = int(w.sj_cnt);
            }
            ub_w = best + 2 * max_ch;
        }
    }
    int gpen_fl = (ub_w >= 71) ? 2 : 1;
    lr.score_val = (ub_w > gpen_fl) ? (ub_w - gpen_fl) : 0;
    lr.state = 2U;
}

template <typename SaView>
GPUBIO_GLOBAL void star_mmp_certify_se_multimap_warp_kernel(
    IndexMeta meta,
    SeedSearchParams params,
    const gb_u8* __restrict__ g1_base,
    const gb_u8* __restrict__ seq_flat,
    const gb_u32* __restrict__ read_offsets,
    const gb_u32* __restrict__ read_lengths,
    const SeedPiece* __restrict__ pieces_flat,
    ReadSeedSummary* __restrict__ summaries,
    KernelDispatchFlags kflags,
    gb_u32* __restrict__ mm_cand_cnt,
    const gb_u32* __restrict__ mm_cand_ids,
    SaView sa_view,
    const SjdbEntry* __restrict__ sj_table,
    FastMultimapLocus* __restrict__ mm_loci,
    gb_u32* __restrict__ mm_counter,
    gb_u32 max_mm_loci)
{
    if ((params.cert_flags & (16U | 128U)) != 0U) return; // small-genome / PE safe gate
    const gb_u32 n_cand = mm_cand_cnt[0];
    if (n_cand == 0U) return;

    static constexpr gb_u32 kMaxSeCand = 32U;
    __shared__ SeWinAcc  s_win[kMaxSeCand];
    __shared__ union {
        struct {
            SmHit  hits[32];
            gb_u32 anc_bloom[64];
            gb_u8  p_ord[64];
        } p1;
        struct {
            SeLaneRes        res[kMaxSeCand];
            SeLaneRes        loc2[4];
            alignas(8) gb_u8 seq_str[2][520];
        } p23;
    } s_u;
    SmHit*     const s_hits      = s_u.p1.hits;
    gb_u32*    const s_anc_bloom = s_u.p1.anc_bloom;
    gb_u8*     const s_p_ord     = s_u.p1.p_ord;
    SeLaneRes* const s_res       = s_u.p23.res;
    SeLaneRes* const s_loc2      = s_u.p23.loc2;
    auto&            s_seq       = s_u.p23.seq_str;
    __shared__ gb_u32 s_loc2_cnt;
    __shared__ gb_u32 s_p2a_flags;
    __shared__ gb_u32    s_bi;
    __shared__ gb_u32    s_r_idx;
    __shared__ gb_u32    s_l_read;
    __shared__ gb_u32    s_n_p;
    __shared__ gb_u32    s_n_anc_p;
    __shared__ gb_u32    s_tot_raw;
    __shared__ gb_u32    s_c_cnt;
    __shared__ gb_u32    s_bail;
    __shared__ gb_u32    s_skip_mask;
    __shared__ gb_u32    s_skip_max_len;
    __shared__ gb_u64    s_read_off;

    const gb_u32 lane = threadIdx.x;
    const gb_u64 sj_lim = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;

    while (true) {
    if (lane == 0U) s_bi = gpubio_atomic_add_u32(mm_cand_cnt + 1, 1U);
    __syncthreads();
    const gb_u32 bi = s_bi;
    if (bi >= n_cand) break;
    for (gb_u32 bi_cl = lane; bi_cl < 64U; bi_cl += 32U) s_anc_bloom[bi_cl] = 0U;
    if (lane == 0U) {
        s_bail = 0U;
        s_c_cnt = 0U;
        s_skip_mask = 0U;
        s_skip_max_len = 0U;
        gb_u32 r_idx = mm_cand_ids[bi];
        s_r_idx = r_idx;
        ReadSeedSummary sum = summaries[r_idx];
        gb_u32 l_read = read_lengths[r_idx] & 0xFFFFU;
        if (mm_loci == nullptr || mm_counter == nullptr || max_mm_loci < 20U ||
            sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U || sum.fast_ok != 0U || l_read < 16U || l_read > 511U ||
            ((params.cert_flags & 32U) != 0U) || l_read < 150U) {
            s_bail = 1U;
        } else {
            s_l_read = l_read;
            s_read_off = gb_u64(read_offsets[r_idx]);
            const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);
            gb_u32 acc = 0U, ord_n = 0U;
            for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                gb_u64 nr = seed_in[p].n_rep();
                if (nr == 0ULL) { s_bail = 1U; break; }
                if (nr > 50ULL) continue;
                if (acc + gb_u32(nr) > 8192U) { s_skip_mask |= 1U; s_skip_max_len += seed_in[p].length; continue; }
                s_p_ord[ord_n++] = gb_u8(p);
                acc += gb_u32(nr);
            }
            s_n_anc_p = ord_n;
            if (s_bail == 0U) {
                for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                    gb_u64 nr = seed_in[p].n_rep();
                    if (nr <= 50ULL || nr > 10000ULL) continue;
                    if (nr > 7000ULL || acc + gb_u32(nr) > 45000U) { s_skip_mask |= 4U; s_skip_max_len += seed_in[p].length; continue; }
                    s_p_ord[ord_n++] = gb_u8(p);
                    acc += gb_u32(nr);
                }
            }
            s_n_p = ord_n;
            s_tot_raw = acc;
            if (acc == 0U) s_bail = 1U;
        }
    }
    __syncthreads();
    if (s_bail != 0U) { if (lane == 0U) summaries[s_r_idx].fast_pad = 1U; __syncthreads(); continue; }

    const gb_u32 r_idx    = s_r_idx;
    const gb_u32 l_read   = s_l_read;
    const gb_u32 n_p      = s_n_p;
    const gb_u32 n_anc_p  = s_n_anc_p;
    const gb_u64 read_off = s_read_off;
    const SeedPiece* seed_in = pieces_flat + gb_u64(r_idx) * gb_u64(params.max_seeds_per_read);

    auto anc_bloom_bit = [](gb_u32 st, gb_u64 bin) -> gb_u32 {
        gb_u32 h = gb_u32((bin ^ (bin >> 16ULL)) * 2654435761ULL) ^ (st * 0x9e3779b9U);
        return (h >> 21U) & 2047U;
    };
    auto anc_bloom_has = [&](gb_u32 st, gb_u64 bin) -> bool {
        gb_u32 b0 = anc_bloom_bit(st, bin);
        if ((s_anc_bloom[b0 >> 5U] & (1U << (b0 & 31U))) != 0U) return true;
        if (bin > 0ULL) {
            gb_u32 bm = anc_bloom_bit(st, bin - 1ULL);
            if ((s_anc_bloom[bm >> 5U] & (1U << (bm & 31U))) != 0U) return true;
        }
        gb_u32 bp = anc_bloom_bit(st, bin + 1ULL);
        return (s_anc_bloom[bp >> 5U] & (1U << (bp & 31U))) != 0U;
    };

    auto process_se_warp_hits = [&](const SmHit& h) {
        gb_u32 hit_mask = gpubio_ballot32((h.valid != 0U || h.bad_fatal != 0U) ? 1 : 0);
        if (hit_mask == 0U) return;
        if (h.valid != 0U || h.bad_fatal != 0U) s_hits[lane] = h;
        __syncthreads();
        if (lane == 0U) {
            gb_u32 m_it = hit_mask;
            while (m_it != 0U) {
                gb_u32 ci_h = gpubio_ctz32(m_it);
                m_it &= (m_it - 1U);
                const SmHit& hh = s_hits[ci_h];
                if (hh.bad_fatal != 0U) { s_bail = 1U; break; }
                if (hh.valid == 0U) continue;
                gb_u32 hit_w = kMaxSeCand;
                gb_u32 match_cnt = 0U;
                for (gb_u32 wi = 0U; wi < s_c_cnt; ++wi) {
                    if (s_win[wi].str == hh.pst &&
                        hh.g_loc + 655360ULL >= s_win[wi].get_win_min() &&
                        hh.g_loc <= s_win[wi].get_win_max() + 655360ULL) {
                        hit_w = wi;
                        if (++match_cnt >= 2U) break;
                    }
                }
                if (match_cnt >= 2U) { s_bail = 1U; break; }
                if (match_cnt == 1U) {
                    if (hh.g_loc < s_win[hit_w].get_win_min()) s_win[hit_w].set_win_min(hh.g_loc);
                    if (hh.g_loc > s_win[hit_w].get_win_max()) s_win[hit_w].set_win_max(hh.g_loc);
                } else {
                    if (hh.is_anc == 0U) continue;
                    if (s_c_cnt >= kMaxSeCand) { s_bail = 2U; break; }
                    hit_w = s_c_cnt++;
                    SeWinAcc& nw = s_win[hit_w];
                    nw.anc_g = hh.g_loc; nw.win_min_off = 0; nw.win_max_off = 0; nw.g_rmin_hi = 0U; nw.g_rmax_hi = 0U;
                    nw.str = hh.pst; nw.conflict = 0U;
                    nw.g_cnt = 0U; nw.sj_cnt = 0U; nw.has_edge_sj = 0U;
                }
                SeWinAcc& w = s_win[hit_w];

                auto add_diag = [&](gb_u64 gl, gb_u16 r0, gb_u16 r1) {
                    gb_u8 gc = w.g_cnt;
                    int gl_off = (int)((long long)gl - (long long)w.anc_g);
                    for (gb_u8 di = 0U; di < gc && di < kMaxWinDiag; ++di) {
                        if (w.g_c_off[di] == gl_off) {
                            if (r0 < w.get_g_rmin(di)) w.set_g_rmin(di, r0);
                            if (r1 > w.get_g_rmax(di)) w.set_g_rmax(di, r1);
                            return;
                        }
                    }
                    if (gc < kMaxWinDiag) {
                        w.g_c_off[gc] = gl_off; w.set_g_rmin(gc, r0); w.set_g_rmax(gc, r1); w.g_cnt = gc + 1U;
                    } else { w.g_cnt = gb_u8(kMaxWinDiag + 1U); }
                };
                if (hh.is_gen != 0U) {
                    if (hh.pg < gb_u64(hh.loc_r)) w.conflict = 1U;
                    else add_diag(hh.pg - gb_u64(hh.loc_r), hh.loc_r, gb_u16(hh.loc_r + hh.plen));
                } else {
                    gb_u32 len_D = meta.sjdb_overhang - gb_u32(hh.sj1);
                    gb_u32 split_k = gb_u32(hh.loc_r) + len_D;
                    gb_u64 d_end = hh.pg + gb_u64(meta.sjdb_overhang);
                    gb_u64 g1    = hh.a_start;
                    const gb_u32 rt_sjdb_ov = (params.align_sjdb_overhang_min > 0U) ? params.align_sjdb_overhang_min : 3U;
                    const gb_u64 rt_imax    = (params.align_intron_max > 0U) ? gb_u64(params.align_intron_max) : 655360ULL;
                    if (hh.sj_mot == 0U || d_end >= g1 || (g1 - d_end) > rt_imax) {
                        w.conflict = 1U;
                    } else if (split_k < rt_sjdb_ov || split_k + rt_sjdb_ov > l_read) {
                        if (rt_sjdb_ov > 3U && split_k >= 3U && split_k + 3U <= l_read) { w.conflict = 1U; }
                        w.has_edge_sj = 1U;
                        bool use_acc = (split_k < rt_sjdb_ov);
                        gb_u64 h_r0  = use_acc ? gb_u64(split_k) : gb_u64(hh.loc_r);
                        gb_u64 h_len = use_acc ? (gb_u64(hh.loc_r) + gb_u64(hh.plen) - gb_u64(split_k)) : (gb_u64(split_k) - gb_u64(hh.loc_r));
                        gb_u64 h_pg  = use_acc ? g1 : (d_end - gb_u64(len_D));
                        if (h_len > 0ULL && h_pg >= h_r0) add_diag(h_pg - h_r0, gb_u16(h_r0), gb_u16(h_r0 + h_len));
                    } else if (d_end < gb_u64(split_k)) {
                        w.conflict = 1U;
                    } else {
                        gb_u16 r0 = hh.loc_r, r1 = gb_u16(hh.loc_r + hh.plen);
                        gb_u8 sc = w.sj_cnt;
                        bool seen = false;
                        for (gb_u8 si = 0U; si < sc && si < kMaxWinSj; ++si) {
                            if (w.sj_id[si] == hh.isj && w.get_sj_sp(si) == gb_u16(split_k)) {
                                gb_u16 cur_rmin = w.get_sj_rmin(si);
                                gb_u16 cur_rmax = w.get_sj_rmax(si);
                                if (r0 < cur_rmin) cur_rmin = r0;
                                if (r1 > cur_rmax) cur_rmax = r1;
                                w.set_sj_pk(si, gb_u16(split_k), cur_rmin, cur_rmax);
                                seen = true; break;
                            }
                        }
                        if (!seen) {
                            if (sc < kMaxWinSj) {
                                w.sj_id[sc] = hh.isj; w.set_sj_pk(sc, gb_u16(split_k), r0, r1);
                                w.sj_cnt = sc + 1U;
                            } else { w.conflict = 1U; }
                        }
                    }
                }
            }
        }
        __syncthreads();
    };

    // Phase 1A (s185A): Direct per-piece Anchor SA Resolution + s_anc_bloom + Warp-Ballot Skip
    for (gb_u32 pi = 0U; pi < n_anc_p && s_bail == 0U; ++pi) {
        SeedPiece sp = seed_in[s_p_ord[pi]];
        gb_u32 nr = gb_u32(sp.n_rep());
        for (gb_u32 base_k = 0U; base_k < nr && s_bail == 0U; base_k += 32U) {
            gb_u32 k = base_k + lane;
            SmHit h{};
            h.valid = 0U; h.bad_fatal = 0U; h.is_anc = 1U;
            if (k < nr) {
                gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + gb_u64(k), meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg) ||
                    pr + gb_u64(sp.length) > gb_u64(l_read)) {
                    h.bad_fatal = 1U;
                } else if (pg < sj_lim) {
                    h.valid = 1U; h.is_gen = 1U; h.g_loc = pg; h.pg = pg; h.loc_r = gb_u16(pr);
                    h.plen = gb_u16(sp.length); h.pst = gb_u8(pst);
                    gb_u32 abit = anc_bloom_bit(pst, pg >> 21ULL);
                    atomicOr(&s_anc_bloom[abit >> 5U], 1U << (abit & 31U));
                } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                    gb_u64 sj_off = pg - sj_lim;
                    gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                    if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                        gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                        if (isj >= meta.sjdb_n) {
                            h.bad_fatal = 1U;
                        } else {
                            SjdbEntry sje = sj_table[isj];
                            gb_u64 g_loc = sje.d_start + sj1;
                            h.valid = 1U; h.is_gen = 0U; h.g_loc = g_loc; h.pg = sje.d_start; h.a_start = sje.a_start;
                            h.loc_r = gb_u16(pr); h.isj = isj; h.sj1 = gb_u16(sj1); h.plen = gb_u16(sp.length);
                            h.pst = gb_u8(pst); h.sj_mot = sje.motif; h.sh_l = sje.shift_l; h.sh_r = sje.shift_r;
                            gb_u32 abit = anc_bloom_bit(pst, g_loc >> 21ULL);
                            atomicOr(&s_anc_bloom[abit >> 5U], 1U << (abit & 31U));
                        }
                    }
                }
            }
            process_se_warp_hits(h);
        }
    }
    // Phase 1B (s185A): Direct per-piece Non-Anchor SA Resolution filtered by s_anc_bloom + Warp-Ballot Skip
    if (s_bail == 0U && s_c_cnt > 0U) {
        for (gb_u32 pi = n_anc_p; pi < n_p && s_bail == 0U; ++pi) {
            SeedPiece sp = seed_in[s_p_ord[pi]];
            gb_u32 nr = gb_u32(sp.n_rep());
            for (gb_u32 base_k = 0U; base_k < nr && s_bail == 0U; base_k += 32U) {
                gb_u32 k = base_k + lane;
                SmHit h{};
                h.valid = 0U; h.bad_fatal = 0U; h.is_anc = 0U;
                if (k < nr) {
                    gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + gb_u64(k), meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg) ||
                        pr + gb_u64(sp.length) > gb_u64(l_read)) {
                        h.bad_fatal = 1U;
                    } else if (pg < sj_lim) {
                        if (anc_bloom_has(pst, pg >> 21ULL)) {
                            h.valid = 1U; h.is_gen = 1U; h.g_loc = pg; h.pg = pg; h.loc_r = gb_u16(pr);
                            h.plen = gb_u16(sp.length); h.pst = gb_u8(pst);
                            gb_u32 abit = anc_bloom_bit(pst, pg >> 21ULL);
                            atomicOr(&s_anc_bloom[abit >> 5U], 1U << (abit & 31U));
                        }
                    } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                        gb_u64 sj_off = pg - sj_lim;
                        gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                        if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                            gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                            if (isj >= meta.sjdb_n) {
                                h.bad_fatal = 1U;
                            } else {
                                SjdbEntry sje = sj_table[isj];
                                gb_u64 g_loc = sje.d_start + sj1;
                                if (anc_bloom_has(pst, g_loc >> 21ULL)) {
                                    h.valid = 1U; h.is_gen = 0U; h.g_loc = g_loc; h.pg = sje.d_start; h.a_start = sje.a_start;
                                    h.loc_r = gb_u16(pr); h.isj = isj; h.sj1 = gb_u16(sj1); h.plen = gb_u16(sp.length);
                                    h.pst = gb_u8(pst); h.sj_mot = sje.motif; h.sh_l = sje.shift_l; h.sh_r = sje.shift_r;
                                    gb_u32 abit = anc_bloom_bit(pst, g_loc >> 21ULL);
                                    atomicOr(&s_anc_bloom[abit >> 5U], 1U << (abit & 31U));
                                }
                            }
                        }
                    }
                }
                process_se_warp_hits(h);
            }
        }
    }
    if (s_bail != 0U) { if (lane == 0U) summaries[r_idx].fast_pad = s_bail; __syncthreads(); continue; }
    if ((s_skip_mask & 5U) != 0U) { if (lane == 0U) summaries[r_idx].fast_pad = 3U; __syncthreads(); continue; }

    // Phase 2A (s167A + s170A): 32x Parallel Per-Window Exact SE Solver (defer P2d Kadane UB!)
    const gb_u32 c_cnt = s_c_cnt;
    const bool v64 = (kflags.use_vec64 != 0U);
    const bool use_sm_seq = (l_read <= 512U);
    if (lane == 0U) { s_loc2_cnt = 0U; s_p2a_flags = 0U; }
    if (use_sm_seq) {
        const gb_u8* rs_gl = seq_flat + read_off;
        for (gb_u32 i = lane; i < l_read; i += 32U) {
            gb_u8 b = rs_gl[i];
            s_seq[0][i] = b;
            s_seq[1][l_read - 1U - i] = complement_base(b);
        }
        if (lane < 8U) {
            s_seq[0][l_read + lane] = 0U;
            s_seq[1][l_read + lane] = 0U;
        }
    }
    __syncthreads();
    for (gb_u32 wi = lane; wi < c_cnt; wi += 32U) {
        const SeWinAcc& w = s_win[wi];
        SeLaneRes lr{};
        lr.state = 3U;
        lr.score_val = 0;
        lr.loc2_idx = 0xFFU;
        const gb_u32 w_str = w.str;
        const gb_u8* r_seq_base = use_sm_seq ? s_seq[w_str] : seq_flat;
        const gb_u64 r_seq_off  = use_sm_seq ? 0ULL : read_off;
        const gb_u32 r_seq_str  = use_sm_seq ? 0U : w_str;
        auto r_base = [&](gb_u32 pos) -> gb_u8 {
            if (use_sm_seq) return r_seq_base[pos];
            const gb_u8* rs_fb = seq_flat + read_off;
            return (w_str == 0U) ? rs_fb[pos] : complement_base(rs_fb[l_read - 1U - pos]);
        };
        bool clean_ok = (w.conflict == 0U && w.g_cnt <= kMaxWinDiag && w.sj_cnt <= kMaxWinSj);
        lr.fail_reason = clean_ok ? 0U : 11U;

        struct SeCand {
            int    sc;
            gb_u64 g0, g1, g2;
            gb_u64 g_len;
            gb_u32 i1, i2;
            gb_u16 sp1, sp2;
            gb_u8  tp, mm, cl, cr;
        };
        SeCand best_c{}, sec_c{};
        const int rt_mm_range = (params.out_filter_multimap_score_range > 0U) ? int(params.out_filter_multimap_score_range) : 1;
        int best_sc = -1000000, sec_sc = -1000000, thd_sc = -1000000;
        bool has_best = false, emit_tie2 = false;
        gb_u16 sj_fail_mask = 0U;
        gb_u16 sj_fail_intron = 0U;
        gb_u8  sj_fmm[kMaxWinSj];
        gb_u8  sj_fcl[kMaxWinSj];
        gb_u8  sj_fcr[kMaxWinSj];
        gb_u8  sj2_min_fail_mm = 255U;

        if (clean_ok) {
            auto rec_se = [&](int raw_sc, gb_u64 m_beg, gb_u64 m_end, gb_u8 tp, gb_u64 g0, gb_u64 g1, gb_u64 g2,
                              gb_u32 i1, gb_u32 i2, gb_u16 sp1, gb_u16 sp2, gb_u8 mm, gb_u8 cl, gb_u8 cr) {
                if (m_end <= m_beg) return;
                gb_u64 gl = m_end - m_beg;
                int gp = -int(ceilf(log2f(float(gl)) * -0.25f - 0.5f));
                if (gp < 0) gp = 0;
                int sc = raw_sc - gp;
                SeCand cand{sc, g0, g1, g2, gl, i1, i2, sp1, sp2, tp, mm, cl, cr};
                if (!has_best || sc > best_sc || (sc == best_sc && gl < best_c.g_len)) {
                    if (has_best) {
                        if (sec_sc > thd_sc) thd_sc = sec_sc;
                        sec_sc = best_sc;
                        sec_c  = best_c;
                    }
                    best_c = cand;
                    best_sc = sc;
                    has_best = true;
                } else if (sc > sec_sc || (sc == sec_sc && gl < sec_c.g_len)) {
                    if (sec_sc > thd_sc) thd_sc = sec_sc;
                    sec_sc = sc;
                    sec_c  = cand;
                } else if (sc > thd_sc) {
                    thd_sc = sc;
                }
            };
            const gb_u32 se_contig_max_clip = (w.g_cnt == 1U && w.sj_cnt == 0U) ? 120U : ((w.sj_cnt == 0U) ? 60U : 10U);
            for (gb_u8 di = 0U; di < w.g_cnt; ++di) {
                gb_u64 g0 = w.get_gc(di);
                if (g0 + gb_u64(l_read) > sj_lim) continue;
                gb_u8 mm = 0U, cl = 0U, cr = 0U;
                bool ok_c = check_contig_segment_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                    0U, g0, l_read, w.get_g_rmin(di), w.get_g_rmax(di), v64, mm, cl, cr, se_contig_max_clip);
                if (!ok_c && w.sj_cnt == 0U) {
                    ok_c = check_contig_kadane_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                  0U, g0, l_read, w.get_g_rmin(di), w.get_g_rmax(di), mm, cl, cr, se_contig_max_clip);
                }
                if (ok_c) {
                    int raw_sc = int(l_read) - int(cl) - int(cr) - 2 * int(mm);
                    rec_se(raw_sc, g0 + gb_u64(cl), g0 + gb_u64(l_read - cr), 0U, g0, 0ULL, 0ULL, kNoSjId, kNoSjId, 0U, 0U, mm, cl, cr);
                }
            }
            const gb_u32 se_sj1_max_clip = (w.sj_cnt == 1U) ? 60U : 10U;
            for (gb_u8 si = 0U; si < w.sj_cnt; ++si) {
                gb_u32 id1 = w.sj_id[si];
                gb_u16 sp1 = w.get_sj_sp(si);
                SjdbEntry e1 = sj_table[id1];
                gb_u64 g0 = e1.d_start + gb_u64(meta.sjdb_overhang) - gb_u64(sp1);
                gb_u64 g1 = e1.a_start;
                if (g1 + gb_u64(l_read - sp1) > sj_lim) { sj_fail_mask |= gb_u16(1U << si); continue; }
                gb_u16 rmin1 = w.get_sj_rmin(si), rmax1 = w.get_sj_rmax(si);
                bool fi_d = false, fi_a = false;
                for (gb_u8 di = 0U; di < w.g_cnt; ++di) {
                    if (w.get_gc(di) == g0) {
                        if (w.get_g_rmin(di) < rmin1) rmin1 = w.get_g_rmin(di);
                        if (w.get_g_rmax(di) > sp1) fi_a = true;
                    }
                    if (w.get_gc(di) + gb_u64(sp1) == g1) {
                        if (w.get_g_rmax(di) > rmax1) rmax1 = w.get_g_rmax(di);
                        if (w.get_g_rmin(di) < sp1) fi_d = true;
                    }
                }
                gb_u8 mm = 0U, cl = 0U, cr = 0U, fcode = 0U;
                bool ok_s1 = check_spliced_mate_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                   0U, l_read, sp1, g0, g1, e1.motif, false,
                                                   rmin1, rmax1, v64, mm, cl, cr, e1.shift_l, e1.shift_r, fi_d, fi_a, se_sj1_max_clip, &fcode, rt_mm_range);
                if (!ok_s1 && fcode == 0U && w.sj_cnt == 1U) {
                    ok_s1 = check_spliced_kadane_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                    0U, l_read, sp1, g0, g1, e1.motif, mm, cl, cr, se_sj1_max_clip, rt_mm_range);
                }
                if (ok_s1) {
                    int raw_sc = int(l_read) - int(cl) - int(cr) - 2 * int(mm) + 2;
                    rec_se(raw_sc, g0 + gb_u64(cl), g1 + gb_u64(l_read - sp1 - cr), 1U, g0, g1, 0ULL, id1, kNoSjId, sp1, 0U, mm, cl, cr);
                } else {
                    sj_fail_mask |= gb_u16(1U << si);
                    if (fcode == 1U) {
                        sj_fail_intron |= gb_u16(1U << si);
                        sj_fmm[si] = mm;
                        sj_fcl[si] = cl;
                        sj_fcr[si] = cr;
                    }
                }
            }
            if (w.sj_cnt >= 2U) {
                const gb_u32 se_sj2_max_clip = (w.sj_cnt == 2U && w.g_cnt <= 3U) ? 60U : 10U;
                for (gb_u8 si = 0U; si < w.sj_cnt; ++si) {
                    gb_u32 id1 = w.sj_id[si];
                    gb_u16 sp1 = w.get_sj_sp(si);
                    SjdbEntry e1 = sj_table[id1];
                    gb_u64 g0 = e1.d_start + gb_u64(meta.sjdb_overhang) - gb_u64(sp1);
                    gb_u64 g1 = e1.a_start;
                    for (gb_u8 sj = 0U; sj < w.sj_cnt; ++sj) {
                        if (sj == si || w.get_sj_sp(sj) < sp1 + 3U) continue;
                        gb_u32 id2 = w.sj_id[sj];
                        gb_u16 sp2 = w.get_sj_sp(sj);
                        SjdbEntry e2 = sj_table[id2];
                        gb_u64 mid_d_end = e2.d_start + gb_u64(meta.sjdb_overhang);
                        gb_u32 mid_len   = gb_u32(sp2 - sp1);
                        if (mid_d_end <= g1 || (mid_d_end - g1) != gb_u64(mid_len)) continue;
                        gb_u64 g2 = e2.a_start;
                        if (g2 + gb_u64(l_read - sp2) > sj_lim) { sj2_min_fail_mm = 0U; continue; }
                        gb_u16 rmin2 = w.get_sj_rmin(si), rmax2 = w.get_sj_rmax(sj);
                        for (gb_u8 di = 0U; di < w.g_cnt; ++di) {
                            if (w.get_gc(di) == g0 && w.get_g_rmin(di) < rmin2) rmin2 = w.get_g_rmin(di);
                            if (w.get_gc(di) + gb_u64(sp2) == g2 && w.get_g_rmax(di) > rmax2) rmax2 = w.get_g_rmax(di);
                        }
                        gb_u8 mm = 0U, cl = 0U, cr = 0U;
                        bool ok_s2 = check_spliced2_mate_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                            0U, l_read, sp1, sp2, g0, g1, g2, e1.motif, e2.motif,
                                                            rmin2, rmax2, v64, mm, cl, cr, se_sj2_max_clip, 10U, rt_mm_range);
                        if (!ok_s2 && w.sj_cnt == 2U && w.g_cnt <= 3U) {
                            ok_s2 = check_spliced2_kadane_mm(meta, g1_base, r_seq_base, r_seq_off, l_read, r_seq_str,
                                                             0U, l_read, sp1, sp2, g0, g1, g2, e1.motif, e2.motif,
                                                             mm, cl, cr, se_sj2_max_clip, rt_mm_range);
                        }
                        if (ok_s2) {
                            int raw_sc = int(l_read) - int(cl) - int(cr) - 2 * int(mm) + 4;
                            rec_se(raw_sc, g0 + gb_u64(cl), g2 + gb_u64(l_read - sp2 - cr), 2U, g0, g1, g2, id1, id2, sp1, sp2, mm, cl, cr);
                        } else {
                            // Strike 145: Port Pass 2B Strike 69A sj2_min_fail_mm into Pass 3M
                            const gb_u8* G2  = g1_base + meta.g_pad_offset;
                            gb_u32 mm2 = 0U;
                            for (gb_u32 jj = 0U; jj < gb_u32(sp1) && mm2 < 12U; ++jj) {
                                gb_u8 rv = r_base(jj);
                                if (rv != G2[g0 + jj]) ++mm2;
                            }
                            for (gb_u32 jj = gb_u32(sp1); jj < gb_u32(sp2) && mm2 < 12U; ++jj) {
                                gb_u8 rv = r_base(jj);
                                if (rv != G2[g1 + (jj - gb_u32(sp1))]) ++mm2;
                            }
                            for (gb_u32 jj = gb_u32(sp2); jj < l_read && mm2 < 12U; ++jj) {
                                gb_u8 rv = r_base(jj);
                                if (rv != G2[g2 + (jj - gb_u32(sp2))]) ++mm2;
                            }
                            if (gb_u8(mm2) < sj2_min_fail_mm) sj2_min_fail_mm = gb_u8(mm2);
                        }
                    }
                }
            }
            if (!has_best) {
                clean_ok = false; lr.fail_reason = (w.sj_cnt == 0U) ? 21U : ((w.sj_cnt == 1U) ? 22U : 23U);
            } else if (best_c.mm > 10U) {
                clean_ok = false; lr.fail_reason = 13U;
            } else if (rt_mm_range >= 2 && best_c.tp >= 1U) {
                clean_ok = false; lr.fail_reason = 16U;
            } else if (sec_sc + rt_mm_range >= best_sc) {
                // Strike 112B: Unlock emit_tie2 for exact 2-way same-window SE ties
                gb_u64 dq = (sec_c.g0 > best_c.g0) ? (sec_c.g0 - best_c.g0) : (best_c.g0 - sec_c.g0);
                bool indel_close_q = (sec_c.tp == 0U && best_c.tp == 0U && dq > 0ULL && dq <= 20ULL);
                if (!indel_close_q && sec_sc == best_sc && thd_sc + rt_mm_range < best_sc && sec_c.mm <= 10U &&
                    (sec_c.tp >= 1U || best_c.tp >= 1U || w.g_cnt <= 2U)) {
                    emit_tie2 = true;
                } else {
                    clean_ok = false; lr.fail_reason = 14U;
                }
            } else if (w.sj_cnt > 0U && sec_c.tp > best_c.tp && sec_sc + 3 + rt_mm_range >= best_sc) {
                // Strike 117: Spliced runner-up in same window can gain +2/+4 sjdbScore when peOverlapSEtoPE unmerges both mates across the SJ!
                clean_ok = false; lr.fail_reason = 15U;
            }
            // Strike 64C + 113A + 145: sj2_min_fail_mm budget check (matches Pass 2B Strike 69A)
            if (clean_ok && sj2_min_fail_mm != 255U) {
                auto chk_sj2_fail_se = [&](const SeCand& c) -> bool {
                    if (c.tp >= 2U) return false;
                    gb_u32 lim_sj2_mm = gb_u32(c.mm) + ((gb_u32(c.cl) + gb_u32(c.cr)) >> 1U) + ((c.tp == 0U) ? 3U : 2U) + gb_u32(rt_mm_range - 1);
                    return ((c.cl | c.cr) != 0U) || (gb_u32(sj2_min_fail_mm) < lim_sj2_mm);
                };
                if (chk_sj2_fail_se(best_c) || (emit_tie2 && chk_sj2_fail_se(sec_c))) {
                    clean_ok = false; lr.fail_reason = 16U;
                }
            }
            auto chk_chain3_se = [&](const SeCand& c) -> bool {
                if (c.tp != 2U || w.sj_cnt <= 2U) return false;
                for (gb_u8 sk = 0U; sk < w.sj_cnt; ++sk) {
                    gb_u32 idk = w.sj_id[sk]; gb_u16 spk = w.get_sj_sp(sk);
                    if ((idk == c.i1 && spk == c.sp1) || (idk == c.i2 && spk == c.sp2)) continue;
                    SjdbEntry ek = sj_table[idk];
                    if (spk + 3U <= c.sp1 && (ek.a_start + gb_u64(c.sp1 - spk)) == (c.g0 + gb_u64(c.sp1))) return true;
                    if (spk >= c.sp2 + 3U && (ek.d_start + gb_u64(meta.sjdb_overhang)) == (c.g2 + gb_u64(spk - c.sp2))) return true;
                    if (spk > c.sp1 && spk < c.sp2) return true;
                    if ((ek.d_start + gb_u64(meta.sjdb_overhang)) == (c.g0 + gb_u64(spk))) return true;
                    if (spk <= c.sp2 && (ek.a_start + gb_u64(c.sp2 - spk)) == c.g2) return true;
                }
                return false;
            };
            if (clean_ok && (chk_chain3_se(best_c) || (emit_tie2 && chk_chain3_se(sec_c)))) { clean_ok = false; lr.fail_reason = 16U; }
            if (clean_ok && sj_fail_mask != 0U) {
                const gb_u8* G_c  = g1_base + meta.g_pad_offset;
                const bool clean0_se = ((best_c.mm | best_c.cl | best_c.cr) == 0U);
                auto gpen_sj = [](gb_u64 gl) -> int {
                    int g = -int(ceilf(log2f(float(gl > 0ULL ? gl : 1ULL)) * -0.25f - 0.5f));
                    return (g < 0) ? 0 : g;
                };
                int gpen_sw = gpen_sj(best_c.g_len);
                gb_u32 lim_mm_base = (clean0_se
                                   ? ((best_c.tp >= 1U) ? 1U : 3U)
                                   : (gb_u32(best_c.mm) + ((gb_u32(best_c.cl) + gb_u32(best_c.cr)) >> 1U) + ((best_c.tp == 0U) ? 3U : 1U))) + gb_u32(rt_mm_range - 1);
                for (gb_u8 si = 0U; si < w.sj_cnt && clean_ok; ++si) {
                    if ((sj_fail_mask & gb_u16(1U << si)) == 0U) continue;
                    gb_u32 cid = w.sj_id[si]; gb_u16 csp = w.get_sj_sp(si);
                    const gb_u32 rt_sjdb_ov2 = (params.align_sjdb_overhang_min > 0U) ? params.align_sjdb_overhang_min : 3U;
                    if (csp < rt_sjdb_ov2 || (l_read - csp) < rt_sjdb_ov2) continue;
                    SjdbEntry ce = sj_table[cid];
                    gb_u64 cg0 = ce.d_start + gb_u64(meta.sjdb_overhang) - gb_u64(csp);
                    gb_u64 cg1 = ce.a_start;
                    if (cg1 + gb_u64(l_read - csp) > sj_lim) { clean_ok = false; break; }
                    if (best_c.tp == 1U) {
                        if (cg0 == best_c.g0 || (cg1 + gb_u64(best_c.sp1)) == (best_c.g1 + gb_u64(csp)) ||
                            (csp + 3U <= best_c.sp1 && (cg1 + gb_u64(best_c.sp1 - csp)) == (best_c.g0 + gb_u64(best_c.sp1))) ||
                            (csp >= best_c.sp1 + 3U && (ce.d_start + gb_u64(meta.sjdb_overhang)) == (best_c.g1 + gb_u64(csp - best_c.sp1)))) {
                            clean_ok = false; lr.fail_reason = 17U; break;
                        }
                    } else if (best_c.tp == 0U) {
                        if ((best_c.cl >= 3U && gb_u32(csp) <= gb_u32(best_c.cl) + 12U) ||
                            (best_c.cr >= 3U && gb_u32(csp) + 12U >= l_read - gb_u32(best_c.cr))) {
                            clean_ok = false; lr.fail_reason = 17U; break;
                        }
                    }
                    if ((sj_fail_intron & gb_u16(1U << si)) != 0U) {
                        gb_u8 ce_mm = sj_fmm[si], ce_cl = sj_fcl[si], ce_cr = sj_fcr[si];
                        int raw_ce = int(l_read) - int(ce_cl) - int(ce_cr) - 2 * int(ce_mm) + 2;
                        gb_u64 ce_beg = cg0 + gb_u64(ce_cl);
                        gb_u64 ce_end = cg1 + gb_u64(l_read - csp - ce_cr);
                        int sc_ce = raw_ce - gpen_sj(ce_end > ce_beg ? (ce_end - ce_beg) : 1ULL);
                        if (sc_ce + (best_c.tp == 0U ? (rt_mm_range + 2) : rt_mm_range) < best_sc) continue;
                    }
                    gb_u32 lim_mm = lim_mm_base;
                    if (clean0_se) {
                        gb_u64 ce_end = cg1 + gb_u64(l_read - csp);
                        int gpen_ce = gpen_sj((ce_end > cg0) ? (ce_end - cg0) : 1ULL);
                        int ginc = (gpen_ce > gpen_sw) ? (gpen_ce - gpen_sw) : 0;
                        if (best_c.tp == 0U) {
                            if (ginc > rt_mm_range + 4) continue;
                            if (ginc > rt_mm_range + 2 && lim_mm > 1U) lim_mm = 1U;
                        } else {
                            if (ginc > rt_mm_range) continue;
                        }
                    }
                    gb_u32 alt_mm = 0U;
                    gb_u32 j_lo = (best_c.tp == 0U && gb_u32(best_c.cl) < gb_u32(csp)) ? gb_u32(best_c.cl) : 0U;
                    gb_u32 j_hi = (best_c.tp == 0U && l_read > gb_u32(best_c.cr) + gb_u32(csp)) ? (l_read - gb_u32(best_c.cr)) : l_read;
                    for (gb_u32 jj = j_lo; jj < gb_u32(csp) && alt_mm < lim_mm; ++jj) {
                        gb_u8 rv = r_base(jj);
                        if (rv != G_c[cg0 + jj]) ++alt_mm;
                    }
                    for (gb_u32 jj = gb_u32(csp); jj < j_hi && alt_mm < lim_mm; ++jj) {
                        gb_u8 rv = r_base(jj);
                        if (rv != G_c[cg1 + (jj - gb_u32(csp))]) ++alt_mm;
                    }
                    if (alt_mm < lim_mm) { clean_ok = false; lr.fail_reason = 17U; }
                }
                if (!clean_ok && lr.fail_reason == 0U) lr.fail_reason = 17U;
            }
            if (clean_ok && (best_c.tp >= 1U || (best_c.mm | best_c.cl | best_c.cr) != 0U || w.g_cnt > 1U)) {
                const gb_u8* G  = g1_base + meta.g_pad_offset;
                bool hs1 = (best_c.tp >= 1U), hs2 = (best_c.tp == 2U);
                gb_u64 acc_d = hs1 ? ((best_c.g1 >= gb_u64(best_c.sp1)) ? (best_c.g1 - gb_u64(best_c.sp1)) : 0ULL) : 0ULL;
                gb_u64 ex2_d = hs2 ? ((best_c.g2 >= gb_u64(best_c.sp2)) ? (best_c.g2 - gb_u64(best_c.sp2)) : 0ULL) : 0ULL;
                bool indel_imp = ((best_c.cl | best_c.cr) == 0U && best_c.mm <= 1U);
                auto kad_od = [&](gb_u64 od, gb_u32 lo_j, gb_u32 hi_j) -> int {
                    int cur = 0, best = 0;
                    for (gb_u32 jj = lo_j; jj < hi_j; ++jj) {
                        gb_u8 rv = r_base(jj);
                        gb_u8 gv = G[od + jj];
                        if ((rv | gv) >= 4U) return 1000000;
                        cur += (rv == gv) ? 1 : -1; if (cur < 0) cur = 0; if (cur > best) best = cur;
                    }
                    return best;
                };
                auto mm_rng = [&](gb_u64 gd, gb_u32 lo_j, gb_u32 hi_j) -> int {
                    int mmc = 0;
                    for (gb_u32 jj = lo_j; jj < hi_j; ++jj) {
                        gb_u8 rv = r_base(jj);
                        if (rv != G[gd + jj]) ++mmc;
                    }
                    return mmc;
                };
                gb_u64 q_g0 = 0ULL, q_acc = 0ULL, q_ex2 = 0ULL;
                bool q_hs1 = false, q_hs2 = false;
                if (emit_tie2) {
                    q_g0  = sec_c.g0;
                    q_hs1 = (sec_c.tp >= 1U && sec_c.i1 != kNoSjId);
                    q_hs2 = (sec_c.tp == 2U && sec_c.i2 != kNoSjId);
                    if (q_hs1) q_acc = sj_table[sec_c.i1].a_start - gb_u64(sec_c.sp1);
                    if (q_hs2) q_ex2 = sj_table[sec_c.i2].a_start - gb_u64(sec_c.sp2);
                }
                if (!hs1) {
                    bool has_extra_od = false;
                    for (gb_u8 di = 0U; di < w.g_cnt; ++di) {
                        gb_u64 od = w.get_gc(di);
                        bool is_tie2_unspl = emit_tie2 && !q_hs1 && (od == q_g0) && (od != best_c.g0);
                        bool on_ex = (od == best_c.g0) ||
                                     (emit_tie2 && ((od == q_g0) || (q_hs1 && od == q_acc) || (q_hs2 && od == q_ex2)));
                        if (!on_ex || is_tie2_unspl) { has_extra_od = true; break; }
                    }
                    if (has_extra_od) {
                        if (!eval_mm_mrg_od_unspliced(
                                w, G, seq_flat, read_off, use_sm_seq ? s_seq[w_str] : nullptr, use_sm_seq,
                                w_str, l_read, sj_lim, best_c.g0, best_c.g_len,
                                best_c.mm, best_c.cl, best_c.cr,
                                indel_imp, emit_tie2, q_g0, q_hs1, q_acc, q_hs2, q_ex2, rt_mm_range)) {
                            clean_ok = false;
                        }
                    }
                } else for (gb_u8 di = 0U; di < w.g_cnt; ++di) {
                    gb_u64 od = w.get_gc(di);
                    bool on_ex = (od == best_c.g0) || (hs1 && od == acc_d) || (hs2 && od == ex2_d) ||
                                 (emit_tie2 && ((od == q_g0) || (q_hs1 && od == q_acc) || (q_hs2 && od == q_ex2)));
                    if (on_ex) continue;
                    if (best_c.mm > 6U || od + gb_u64(l_read) > sj_lim) { clean_ok = false; break; }
                    gb_u64 dd = (od > best_c.g0) ? (od - best_c.g0) : (best_c.g0 - od);
                    gb_u64 da = hs1 ? ((od > acc_d) ? (od - acc_d) : (acc_d - od)) : 100ULL;
                    gb_u64 d2 = hs2 ? ((od > ex2_d) ? (od - ex2_d) : (ex2_d - od)) : 100ULL;
                    if (!indel_imp && (dd <= 20ULL || da <= 20ULL || d2 <= 20ULL)) { clean_ok = false; break; }
                    if ((best_c.cl >= 3U && kad_od(od, 0U, (gb_u32(best_c.cl) + 8U < l_read ? gb_u32(best_c.cl) + 8U : l_read)) >= 4) ||
                        (best_c.cr >= 3U && kad_od(od, (l_read > gb_u32(best_c.cr) + 8U ? l_read - gb_u32(best_c.cr) - 8U : 0U), l_read) >= 4)) {
                        clean_ok = false; break;
                    }
                    if (!hs2) {
                        int mm_d = mm_rng(best_c.g0, gb_u32(best_c.cl), gb_u32(best_c.sp1));
                        int mm_a = int(best_c.mm) - mm_d;
                        int d_sc = int(best_c.sp1) - int(best_c.cl) - 2 * mm_d;
                        int a_sc = int(l_read - best_c.sp1) - int(best_c.cr) - 2 * mm_a;
                        bool can_d = (od + gb_u64(best_c.sp1) + 20ULL < best_c.g1);
                        bool can_a = (od > best_c.g0 + 20ULL);
                        int kd = can_d ? kad_od(od, 0U, gb_u32(best_c.sp1)) : 0;
                        int ka = can_a ? kad_od(od, gb_u32(best_c.sp1), l_read) : 0;
                        if (best_c.mm == 0U && (best_c.cl | best_c.cr) == 0U && best_c.sp1 >= 15U && (l_read - best_c.sp1) >= 15U) {
                            auto gpen_se = [](gb_u64 gl) -> int { int g = -int(ceilf(log2f(float(gl > 0ULL ? gl : 1ULL)) * -0.25f - 0.5f)); return (g < 0) ? 0 : g; };
                            gb_u64 se_end = best_c.g1 + gb_u64(l_read - best_c.sp1);
                            int gw = gpen_se((se_end > best_c.g0) ? (se_end - best_c.g0) : 1ULL);
                            int gs_d = (od > best_c.g0 && se_end > od) ? (gw - gpen_se(se_end - od)) : 0;
                            int gs_a = (od < acc_d && od + gb_u64(l_read) > best_c.g0) ? (gw - gpen_se(od + gb_u64(l_read) - best_c.g0)) : 0;
                            if (gs_d < 0) gs_d = 0; if (gs_a < 0) gs_a = 0;
                            if (kd + gs_d + rt_mm_range >= d_sc + 2 || ka + gs_a + rt_mm_range >= a_sc + 2) { clean_ok = false; break; }
                        } else {
                            if (kd + rt_mm_range >= d_sc + 1 || ka + rt_mm_range >= a_sc + 1) { clean_ok = false; break; }
                        }
                    } else {
                        int mm_d = mm_rng(best_c.g0, gb_u32(best_c.cl), gb_u32(best_c.sp1));
                        int mm_m = mm_rng(acc_d, gb_u32(best_c.sp1), gb_u32(best_c.sp2));
                        int mm_a = int(best_c.mm) - mm_d - mm_m;
                        int d_sc = int(best_c.sp1) - int(best_c.cl) - 2 * mm_d;
                        int m_sc = int(best_c.sp2 - best_c.sp1) - 2 * mm_m;
                        int a_sc = int(l_read - best_c.sp2) - int(best_c.cr) - 2 * mm_a;
                        bool can_d = (od + gb_u64(best_c.sp1) + 20ULL < best_c.g1);
                        bool can_a = (od > acc_d + 20ULL);
                        int kd = can_d ? kad_od(od, 0U, gb_u32(best_c.sp1)) : 0;
                        int km = kad_od(od, gb_u32(best_c.sp1), gb_u32(best_c.sp2));
                        int ka = can_a ? kad_od(od, gb_u32(best_c.sp2), l_read) : 0;
                        if ((od > ex2_d + 20ULL && ka >= 4) || (od + 20ULL < best_c.g0 && kd >= 4)) { clean_ok = false; break; }
                        if (best_c.mm == 0U && (best_c.cl | best_c.cr) == 0U && best_c.sp1 >= 15U && (best_c.sp2 - best_c.sp1) >= 15U && (l_read - best_c.sp2) >= 15U) {
                            auto gpen_se = [](gb_u64 gl) -> int { int g = -int(ceilf(log2f(float(gl > 0ULL ? gl : 1ULL)) * -0.25f - 0.5f)); return (g < 0) ? 0 : g; };
                            gb_u64 se_end = best_c.g2 + gb_u64(l_read - best_c.sp2);
                            int gw = gpen_se((se_end > best_c.g0) ? (se_end - best_c.g0) : 1ULL);
                            int gs_d = (od > best_c.g0 && se_end > od) ? (gw - gpen_se(se_end - od)) : 0;
                            int gs_a = (od < ex2_d && od + gb_u64(l_read) > best_c.g0) ? (gw - gpen_se(od + gb_u64(l_read) - best_c.g0)) : 0;
                            if (gs_d < 0) gs_d = 0; if (gs_a < 0) gs_a = 0;
                            if (kd + gs_d + rt_mm_range >= d_sc + 2 || km + rt_mm_range >= m_sc + 2 || ka + gs_a + rt_mm_range >= a_sc + 2) { clean_ok = false; break; }
                        } else {
                            if (kd + rt_mm_range >= d_sc + 1 || km + rt_mm_range >= m_sc + 1 || ka + rt_mm_range >= a_sc + 1) { clean_ok = false; break; }
                        }
                    }
                }
            }
        }

        if (clean_ok) {
            lr.g_left     = best_c.g0;
            lr.sj_id0     = (best_c.tp >= 1U) ? best_c.i1 : kNoSjId;
            lr.sj2_id0    = (best_c.tp == 2U) ? best_c.i2 : kNoSjId;
            lr.sj_split0  = (best_c.tp >= 1U) ? best_c.sp1 : 0U;
            lr.sj2_split0 = (best_c.tp == 2U) ? best_c.sp2 : 0U;
            lr.clip_l0    = best_c.cl;
            lr.clip_r0    = best_c.cr;
            lr.str        = gb_u8(w_str);
            lr.mm_left    = best_c.mm;
            lr.flags      = gb_u8((best_c.tp >= 1U ? 1U : 0U) | (best_c.tp == 2U ? 4U : 0U));
            lr.score_val  = best_sc;
            lr.loc2_idx   = 0xFFU;
            lr.state      = 1U;
            if (emit_tie2) {
                gb_u32 l2i = atomicAdd(&s_loc2_cnt, 1U);
                if (l2i < 4U) {
                    SeLaneRes& l2 = s_loc2[l2i];
                    l2.g_left     = sec_c.g0;
                    l2.sj_id0     = (sec_c.tp >= 1U) ? sec_c.i1 : kNoSjId;
                    l2.sj2_id0    = (sec_c.tp == 2U) ? sec_c.i2 : kNoSjId;
                    l2.sj_split0  = (sec_c.tp >= 1U) ? sec_c.sp1 : 0U;
                    l2.sj2_split0 = (sec_c.tp == 2U) ? sec_c.sp2 : 0U;
                    l2.clip_l0    = sec_c.cl;
                    l2.clip_r0    = sec_c.cr;
                    l2.str        = gb_u8(w_str);
                    l2.mm_left    = sec_c.mm;
                    l2.flags      = gb_u8((sec_c.tp >= 1U ? 1U : 0U) | (sec_c.tp == 2U ? 4U : 0U));
                    l2.loc2_idx   = 0xFFU;
                    lr.loc2_idx   = gb_u8(l2i);
                } else {
                    lr.state      = 3U;
                }
            }
        } else {
            if (lr.fail_reason == 0U) lr.fail_reason = 18U;
            lr.state = 4U;
        }
        s_res[wi] = lr;
        gb_u32 l_flg = (lr.state == 1U) ? 1U : ((lr.state == 3U) ? 2U : ((lr.state == 4U) ? 4U : 0U));
        if (l_flg != 0U) atomicOr(&s_p2a_flags, l_flg);
    }
    __syncthreads();

    // Phase 2B (s167A): Run SE Envelope Kadane UB ONLY when at least one valid window exists and no fatal bail occurred
    if ((s_p2a_flags & 7U) == 5U) {
        const gb_u8* G_base2b = g1_base + meta.g_pad_offset;
        for (gb_u32 wi = lane; wi < c_cnt; wi += 32U) {
            if (s_res[wi].state != 4U) continue;
            const SeWinAcc& w = s_win[wi];
            SeLaneRes lr = s_res[wi];
            eval_mm_mrg_p2b(
                w, lr, G_base2b, seq_flat, read_off,
                use_sm_seq ? s_seq[w.str] : nullptr, use_sm_seq,
                l_read, sj_lim, meta.sjdb_overhang, sj_table);
            s_res[wi] = lr;
        }
        __syncthreads();
    }

    // Phase 3 (Lane 0): Dominance + Chimeric Guard + Emit fast_ok = 5U into shared mm_loci
    if (lane == 0U) {
        gb_u32 n_valid = 0U;
        int best_lb = -1000000;
        gb_u32 best_wi = 0U;
        int max_s2_ub = 0;
        bool anc_skipped = ((s_skip_mask & 1U) != 0U);
        bool nonanc_skipped = ((s_skip_mask & 4U) != 0U);
        int skip_bonus = nonanc_skipped ? int(s_skip_max_len) : 0;
        const int    rt_mm_range  = (params.out_filter_multimap_score_range > 0U) ? int(params.out_filter_multimap_score_range) : 1;
        const int    rt_chim_drop = int(params.chim_nonchim_score_drop_min);
        const gb_u32 rt_chim_seg  = (params.chim_segment_min > 0U) ? params.chim_segment_min : 15U;
        bool all_clean0 = true;
        bool all_clips_lt15 = true;
        bool any_short_ov = false;
        bool short_clip_bad = false;
        for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
            if (s_res[wi].state == 1U) {
                ++n_valid;
                auto scan_se = [&](const SeLaneRes& lo) {
                    if ((lo.mm_left | lo.clip_l0 | lo.clip_r0) != 0U) all_clean0 = false;
                    if (lo.clip_l0 >= rt_chim_seg || lo.clip_r0 >= rt_chim_seg) all_clips_lt15 = false;
                };
                scan_se(s_res[wi]);
                if (s_res[wi].loc2_idx != 0xFFU) scan_se(s_loc2[s_res[wi].loc2_idx]);
                if (s_res[wi].score_val > best_lb) { best_lb = s_res[wi].score_val; best_wi = wi; }
            } else if (s_res[wi].state == 2U) {
                if (s_res[wi].score_val > max_s2_ub) max_s2_ub = s_res[wi].score_val;
            }
        }
        bool se_cert = false;
        gb_u32 se_rej = 1U;
        do {
            if (anc_skipped || nonanc_skipped || s_loc2_cnt > 4U) { se_rej = 3U; break; }
            if (n_valid == 0U) {
                gb_u32 top_fr = 4U;
                int top_s2 = -1;
                for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
                    if ((s_res[wi].state == 2U || s_res[wi].state == 4U) && s_res[wi].score_val > top_s2) {
                        top_s2 = s_res[wi].score_val;
                        if (s_res[wi].fail_reason >= 11U && s_res[wi].fail_reason <= 23U) top_fr = s_res[wi].fail_reason;
                    }
                }
                se_rej = top_fr;
                break;
            }
            gb_u32 n_keep = 0U, n_keep_loci = 0U;
            int eff_max_s2 = max_s2_ub;
            int top1_s2 = 0, top2_s2 = 0, max_intra_s2 = 0;
            bool pruned_s1_skip_dom = false;
            bool all_kept_no_intra_chim = true;
            gb_u32 min_cL = 255U, max_cL = 0U, min_cR = 255U, max_cR = 0U;
            auto rec_nonkept_se = [&](gb_u32 wi_nk, int sc_nk) {
                if (sc_nk <= 0) return;
                if (sc_nk >= top1_s2) { top2_s2 = top1_s2; top1_s2 = sc_nk; }
                else if (sc_nk > top2_s2) { top2_s2 = sc_nk; }
                const auto& wnk = s_win[wi_nk];
                bool nk_no_intra = (!wnk.has_edge_sj && wnk.sj_cnt == 0U && wnk.g_cnt <= 1U);
                // Strike 178C: Non-kept state==1U single-locus 1-SJ/2-SJ windows with no extra diagonals also have no intra-window chimera
                if (!nk_no_intra && s_res[wi_nk].state == 1U && s_res[wi_nk].loc2_idx == 0xFFU && !wnk.has_edge_sj) {
                    const SeLaneRes& lnk = s_res[wi_nk];
                    if (wnk.sj_cnt == 1U && lnk.sj_id0 != kNoSjId && lnk.sj2_id0 == kNoSjId && wnk.g_cnt <= 2U) {
                        gb_u64 ag = sj_table[lnk.sj_id0].a_start;
                        gb_u64 ad = (ag >= gb_u64(lnk.sj_split0)) ? (ag - gb_u64(lnk.sj_split0)) : ~0ULL;
                        bool ok_d = true;
                        for (gb_u8 di = 0U; di < wnk.g_cnt; ++di) {
                            if (wnk.get_gc(di) != lnk.g_left && wnk.get_gc(di) != ad) { ok_d = false; break; }
                        }
                        nk_no_intra = ok_d;
                    } else if (wnk.sj_cnt == 2U && lnk.sj_id0 != kNoSjId && lnk.sj2_id0 != kNoSjId && wnk.g_cnt <= 3U) {
                        gb_u64 a1g = sj_table[lnk.sj_id0].a_start;
                        gb_u64 a1d = (a1g >= gb_u64(lnk.sj_split0)) ? (a1g - gb_u64(lnk.sj_split0)) : ~0ULL;
                        gb_u64 a2g = sj_table[lnk.sj2_id0].a_start;
                        gb_u64 a2d = (a2g >= gb_u64(lnk.sj2_split0)) ? (a2g - gb_u64(lnk.sj2_split0)) : ~0ULL;
                        bool ok_d = true;
                        for (gb_u8 di = 0U; di < wnk.g_cnt; ++di) {
                            if (wnk.get_gc(di) != lnk.g_left && wnk.get_gc(di) != a1d && wnk.get_gc(di) != a2d) { ok_d = false; break; }
                        }
                        nk_no_intra = ok_d;
                    }
                }
                if (!nk_no_intra && 2 * sc_nk > max_intra_s2) max_intra_s2 = 2 * sc_nk;
            };
            for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
                if (s_res[wi].state == 2U) {
                    rec_nonkept_se(wi, s_res[wi].score_val);
                } else if (s_res[wi].state == 1U) {
                    if (s_res[wi].score_val + rt_mm_range >= best_lb) {
                        ++n_keep;
                        n_keep_loci += (s_res[wi].loc2_idx != 0xFFU) ? 2U : 1U;
                        auto scan_kept_se_ov = [&](const SeLaneRes& kl) {
                            if (kl.sj_id0 != kNoSjId && (kl.sj_split0 < 12U || (kl.sj2_id0 == kNoSjId ? (l_read - kl.sj_split0) : (l_read - kl.sj2_split0)) < 12U)) {
                                any_short_ov = true;
                                const gb_u8 n_sj0 = (kl.sj2_id0 != kNoSjId) ? 2U : 1U;
                                if (s_res[wi].loc2_idx != 0xFFU || (kl.clip_l0 | kl.clip_r0) != 0U || s_win[wi].has_edge_sj || s_win[wi].sj_cnt > n_sj0 || s_win[wi].g_cnt > gb_u8(n_sj0 + 1U)) {
                                    short_clip_bad = true;
                                }
                            }
                        };
                        scan_kept_se_ov(s_res[wi]);
                        if (s_res[wi].loc2_idx != 0xFFU) scan_kept_se_ov(s_loc2[s_res[wi].loc2_idx]);
                        const SeLaneRes& lo = s_res[wi];
                        if (lo.clip_l0 < min_cL) min_cL = lo.clip_l0;
                        if (lo.clip_l0 > max_cL) max_cL = lo.clip_l0;
                        if (lo.clip_r0 < min_cR) min_cR = lo.clip_r0;
                        if (lo.clip_r0 > max_cR) max_cR = lo.clip_r0;
                        if (s_res[wi].loc2_idx != 0xFFU || s_win[wi].has_edge_sj) {
                            all_kept_no_intra_chim = false;
                        } else if (s_win[wi].sj_cnt == 0U) {
                            if (s_win[wi].g_cnt != 1U) all_kept_no_intra_chim = false;
                        } else if (s_win[wi].sj_cnt == 1U && lo.sj_id0 != kNoSjId && lo.sj2_id0 == kNoSjId && s_win[wi].g_cnt <= 2U) {
                            gb_u64 acc_g = sj_table[lo.sj_id0].a_start;
                            gb_u64 acc_d = (acc_g >= gb_u64(lo.sj_split0)) ? (acc_g - gb_u64(lo.sj_split0)) : ~0ULL;
                            for (gb_u8 di = 0U; di < s_win[wi].g_cnt; ++di) {
                                if (s_win[wi].get_gc(di) != lo.g_left && s_win[wi].get_gc(di) != acc_d) {
                                    all_kept_no_intra_chim = false; break;
                                }
                            }
                        } else if (s_win[wi].sj_cnt == 2U && lo.sj_id0 != kNoSjId && lo.sj2_id0 != kNoSjId && s_win[wi].g_cnt <= 3U) {
                            gb_u64 a1_g = sj_table[lo.sj_id0].a_start;
                            gb_u64 a1_d = (a1_g >= gb_u64(lo.sj_split0)) ? (a1_g - gb_u64(lo.sj_split0)) : ~0ULL;
                            gb_u64 a2_g = sj_table[lo.sj2_id0].a_start;
                            gb_u64 a2_d = (a2_g >= gb_u64(lo.sj2_split0)) ? (a2_g - gb_u64(lo.sj2_split0)) : ~0ULL;
                            for (gb_u8 di = 0U; di < s_win[wi].g_cnt; ++di) {
                                if (s_win[wi].get_gc(di) != lo.g_left && s_win[wi].get_gc(di) != a1_d && s_win[wi].get_gc(di) != a2_d) {
                                    all_kept_no_intra_chim = false; break;
                                }
                            }
                        } else {
                            all_kept_no_intra_chim = false;
                        }
                    } else {
                        if (nonanc_skipped && s_res[wi].score_val + skip_bonus + rt_mm_range >= best_lb) pruned_s1_skip_dom = true;
                        if (s_res[wi].score_val > eff_max_s2) eff_max_s2 = s_res[wi].score_val;
                        rec_nonkept_se(wi, s_res[wi].score_val);
                    }
                }
            }
            int s2_pair_ub = (top1_s2 + top2_s2 > max_intra_s2) ? (top1_s2 + top2_s2) : max_intra_s2;
            if (pruned_s1_skip_dom) { se_rej = 3U; break; }
            if (n_keep_loci == 0U || n_keep_loci > 20U) { se_rej = 5U; break; }
            // Strike 146 + 147 + 154B: Exact STAR chimericDetectionMult non-overlap & top1+top2 score proof
            bool kept_co_clipped = (n_keep == 1U) || (((max_cL - min_cL) + (max_cR - min_cR)) < rt_chim_seg);
            bool no_chim_clean_win = (!anc_skipped && !nonanc_skipped) &&
                                     ((c_cnt == 1U && n_valid == 1U && eff_max_s2 == 0) ||
                                      (all_kept_no_intra_chim && kept_co_clipped));
            bool no_chim_mm = (all_clips_lt15 || no_chim_clean_win) && ((eff_max_s2 < 12) || (best_lb + eff_max_s2 < int(l_read) - rt_chim_drop && s2_pair_ub < int(l_read) - rt_chim_drop));
            // Strike 152A + 154B: Exact ChimericSegment.cpp roS/roE non-overlap proof for 20s2 (46,528 reads!)
            if (!no_chim_mm && all_clips_lt15 && all_kept_no_intra_chim && !anc_skipped && !nonanc_skipped &&
                (s2_pair_ub < int(l_read) - rt_chim_drop)) {
                no_chim_mm = true;
            }
            // Strike 148 + 152A + 154B: Exact Clipped-Tail Chimeric Upper Bound for clip >= 15 (no_chim_clean_win)
            if (!no_chim_mm && no_chim_clean_win &&
                best_lb > int((l_read * 2U) / 3U) && (s2_pair_ub < int(l_read) - rt_chim_drop)) {
                gb_u32 f_cL = 0U, f_cR = 0U;
                for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
                    if (s_res[wi].state == 1U && s_res[wi].score_val + rt_mm_range >= best_lb) {
                        const SeLaneRes& lo = s_res[wi];
                        gb_u32 cl_p = (lo.str == 0U) ? gb_u32(lo.clip_l0) : gb_u32(lo.clip_r0);
                        gb_u32 cr_p = (lo.str == 0U) ? gb_u32(lo.clip_r0) : gb_u32(lo.clip_l0);
                        if (cl_p > f_cL) f_cL = cl_p;
                        if (cr_p > f_cR) f_cR = cr_p;
                    }
                }
                const gb_u8* read_seq_p3 = seq_flat + read_off;
                const gb_u8* G_base_p3   = g1_base + meta.g_pad_offset;
                bool tail_safe = true;
                for (gb_u32 wi = 0U; wi < c_cnt && tail_safe; ++wi) {
                    bool is_kept = (s_res[wi].state == 1U && s_res[wi].score_val + rt_mm_range >= best_lb);
                    if (is_kept || s_res[wi].state == 0U) continue;
                    int s_wi = s_res[wi].score_val;
                    if (s_wi < 12 || best_lb + s_wi < int(l_read) - rt_chim_drop) continue;
                    const auto& w2 = s_win[wi];
                    if (w2.has_edge_sj || w2.sj_cnt > 2U || w2.g_cnt > 4U) {
                        tail_safe = false; break;
                    }
                    gb_u64 t_diags[8];
                    gb_u32 n_td = 0U;
                    bool lim_ok = true;
                    auto add_td = [&](gb_u64 gd) {
                        if (gd + gb_u64(l_read) > sj_lim) { lim_ok = false; return; }
                        for (gb_u32 ti = 0U; ti < n_td; ++ti) { if (t_diags[ti] == gd) return; }
                        if (n_td < 8U) t_diags[n_td++] = gd; else lim_ok = false;
                    };
                    for (gb_u8 di = 0U; di < w2.g_cnt && lim_ok; ++di) add_td(w2.get_gc(di));
                    for (gb_u8 si = 0U; si < w2.sj_cnt && lim_ok; ++si) {
                        SjdbEntry ei = sj_table[w2.sj_id[si]];
                        gb_u16 spi = w2.get_sj_sp(si);
                        add_td(ei.d_start + gb_u64(meta.sjdb_overhang) - gb_u64(spi));
                        if (ei.a_start >= gb_u64(spi)) add_td(ei.a_start - gb_u64(spi)); else lim_ok = false;
                    }
                    if (!lim_ok || n_td == 0U) { tail_safe = false; break; }
                    auto eval_tail_kadane = [&](gb_u32 p_beg, gb_u32 p_end) -> int {
                        int cur = 0, best_t = 0;
                        gb_u32 w2s = w2.str;
                        for (gb_u32 j = p_beg; j < p_end; ++j) {
                            gb_u32 rj = (w2s == 0U) ? j : (l_read - 1U - j);
                            gb_u8 rv  = (w2s == 0U) ? read_seq_p3[j] : complement_base(read_seq_p3[j]);
                            int sc_j = -1;
                            if (rv >= 4U) { sc_j = 0; }
                            else {
                                for (gb_u32 di = 0U; di < n_td; ++di) {
                                    gb_u8 gv = G_base_p3[t_diags[di] + gb_u64(rj)];
                                    if (gv == rv) { sc_j = 1; break; }
                                    if (gv >= 4U && sc_j < 0) sc_j = 0;
                                }
                            }
                            cur += sc_j; if (cur < 0) cur = 0; if (cur > best_t) best_t = cur;
                        }
                        return best_t + 2 * int(w2.sj_cnt);
                    };
                    int t_L = (f_cL > 16U) ? eval_tail_kadane(0U, f_cL) : 0;
                    int t_R = (f_cR > 16U) ? eval_tail_kadane(l_read - f_cR, l_read) : 0;
                    int t_ub = (t_L > t_R) ? t_L : t_R;
                    if (t_ub > s_wi) t_ub = s_wi;
                    if (best_lb + t_ub >= int(l_read) - rt_chim_drop) {
                        tail_safe = false; break;
                    }
                }
                if (tail_safe) no_chim_mm = true;
            }
            // Strike 158A: Exact short-overhang gate for Pass 3M
            if (any_short_ov && !no_chim_mm && (best_lb <= int(l_read) - rt_chim_drop || short_clip_bad)) { se_rej = 6U; break; }
            int min_lb_thr  = no_chim_mm ? int((l_read * 2U) / 3U) : (int(l_read) - rt_chim_drop);
            if (best_lb <= min_lb_thr) {
                se_rej = no_chim_mm ? 7U : (!(all_clips_lt15 || no_chim_clean_win) ? 19U : 20U);
                break;
            }
            bool dom_fail = false;
            int ub_cap = int(l_read) + 12;
            const bool best_unspliced = (s_res[best_wi].sj_id0 == kNoSjId);
            const int unmerge_mm_slack = 2 * int(s_res[best_wi].mm_left);
            for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
                if (s_res[wi].state == 2U) {
                    int eff_ub = s_res[wi].score_val + skip_bonus;
                    if (eff_ub > ub_cap) eff_ub = ub_cap;
                    bool parent_sj_comp = best_unspliced && (s_win[wi].sj_cnt > 0U || s_win[wi].has_edge_sj);
                    if (eff_ub + unmerge_mm_slack + rt_mm_range >= best_lb || parent_sj_comp) { dom_fail = true; break; }
                } else if (s_res[wi].state == 1U && s_res[wi].score_val + rt_mm_range < best_lb && unmerge_mm_slack > 0) {
                    if (s_res[wi].score_val + unmerge_mm_slack + rt_mm_range >= best_lb) { dom_fail = true; break; }
                }
            }
            if (dom_fail) { se_rej = 8U; break; }
            // Strike 92A + 146: Exact STAR ReadAlign_chimericDetection.cpp:48 + no_chim_mm (require clip < rt_chim_seg for merged-SE)!
            bool no_chim_se = all_clips_lt15 && ((best_lb > int(l_read) - rt_chim_drop) || no_chim_mm);
            // Strike 67A + 92C + 93: Emit unique SE winners directly as native fast_ok=1U/2U for zero-fallback fast-path!
            if (n_keep == 1U && n_keep_loci == 1U) {
                const SeLaneRes& lo = s_res[best_wi];
                ReadSeedSummary sum = summaries[r_idx];
                sum.fast_ok          = (lo.sj_id0 == kNoSjId) ? 1U : 2U;
                sum.fast_str         = lo.str;
                sum.fast_g_left      = lo.g_left;
                sum.fast_g_right     = lo.g_left;
                sum.fast_len_left    = gb_u16(l_read);
                sum.fast_len_right   = 0U;
                sum.fast_mm_left     = lo.mm_left;
                sum.fast_mm_right    = 0U;
                sum.fast_novel_flags = 0U;
                sum.fast_sj_id0      = lo.sj_id0;
                sum.fast_sj_id1      = kNoSjId;
                sum.fast_sj_split0   = lo.sj_split0;
                sum.fast_sj_split1   = 0U;
                sum.fast_t_span      = l_read;
                sum.fast_clip_l0     = lo.clip_l0;
                sum.fast_clip_r0     = lo.clip_r0;
                sum.fast_clip_l1     = 0U;
                sum.fast_clip_r1     = 0U;
                sum.fast_sj2_id0     = lo.sj2_id0;
                sum.fast_sj2_id1     = kNoSjId;
                sum.fast_sj2_split0  = lo.sj2_split0;
                sum.fast_sj2_split1  = 0U;
                gb_u32 ow_ub_u        = (eff_max_s2 > 0) ? gb_u32(eff_max_s2) : 0U;
                gb_u32 single_ow_flag = (c_cnt <= 2U) ? 8U : 0U;
                sum.fast_pad          = 0x80000000U | (ow_ub_u & 0xFFFFU);
                sum.fast_pad2         = (no_chim_se ? 1U : 0U) | single_ow_flag;
                summaries[r_idx]      = sum;
                se_cert = true;
                break;
            }
            gb_u32 base = gpubio_atomic_add_u32(mm_counter, n_keep_loci);
            if (base + n_keep_loci > max_mm_loci) { se_rej = 5U; break; }
            gb_u32 out_k = 0U;
            for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
                if (s_res[wi].state == 1U && s_res[wi].score_val + rt_mm_range >= best_lb) {
                    mm_loci[base + out_k++] = s_res[wi].to_mm_locus();
                    if (s_res[wi].loc2_idx != 0xFFU) mm_loci[base + out_k++] = s_loc2[s_res[wi].loc2_idx].to_mm_locus();
                }
            }
            ReadSeedSummary sum = summaries[r_idx];
            sum.fast_ok        = 5U;
            sum.fast_sj_id0    = base;
            sum.fast_sj_id1    = n_keep_loci;
            sum.fast_len_left  = gb_u16(l_read);
            sum.fast_len_right = 0U;
            sum.fast_pad       = 0U;
            sum.fast_pad2      = no_chim_se ? 1U : 0U;
            summaries[r_idx]   = sum;
            se_cert = true;
        } while (0);
        if (!se_cert) {
            summaries[r_idx].fast_pad = se_rej;
        }
        if (!se_cert && n_valid > 0U && best_lb > 4) {
            const SeLaneRes& bl = s_res[best_wi];
            gb_u64 l_beg = bl.g_left + gb_u64(bl.clip_l0);
            gb_u64 r_end = (bl.sj2_id0 != kNoSjId && sj_table != nullptr && bl.sj2_id0 < meta.sjdb_n)
                         ? (sj_table[bl.sj2_id0].a_start + gb_u64(l_read - bl.sj2_split0 - bl.clip_r0))
                         : ((bl.sj_id0 != kNoSjId && sj_table != nullptr && bl.sj_id0 < meta.sjdb_n)
                            ? (sj_table[bl.sj_id0].a_start + gb_u64(l_read - bl.sj_split0 - bl.clip_r0))
                            : (bl.g_left + gb_u64(l_read - bl.clip_r0)));
            gb_u32 cons_lb = gb_u32(best_lb - 2);
            if (r_end > l_beg && cons_lb > summaries[r_idx].fast_t_span) {
                summaries[r_idx].fast_g_left  = l_beg;
                summaries[r_idx].fast_g_right = r_end - 1ULL;
                summaries[r_idx].fast_t_span  = cons_lb;
            }
        }
    }
    __syncthreads();
    }
}

// Pass 4 (Discrete GPU PCIe Optimization): Block-reduced compact active SeedPieces
// Uses fast __shared__ LDS atomic per block + 1 global atomic per 256-thread block
// (256x lower L2 atomic contention on RDNA3/Ada) and cuts D2H PCIe traffic by 10x-16x.
GPUBIO_GLOBAL void star_mmp_compact_pieces_kernel(
    const SeedPiece* __restrict__ pieces_flat,
    const ReadSeedSummary* __restrict__ summaries,
    gb_u32 num_reads,
    gb_u32 max_seeds_per_read,
    gb_u32 skip_certified,
    gb_u32 gap_start,
    gb_u32 gap_end,
    gb_u32* __restrict__ compact_count_dev,
    gb_u32* __restrict__ compact_offsets,
    SeedPiece* __restrict__ compact_pieces)
{
    __shared__ gb_u32 s_block_total;
    __shared__ gb_u32 s_block_base;
    if (threadIdx.x == 0) {
        s_block_total = 0U;
        s_block_base  = 0U;
    }
    __syncthreads();

    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    gb_u32 keep = 0U;
    gb_u32 local_off = 0U;
    if (tid < num_reads) {
        if (tid >= gap_start && tid < gap_end) {
            compact_offsets[tid] = 0U;
        } else {
            ReadSeedSummary sum = summaries[tid];
            keep = (sum.overflow != 0U || sum.n_p > max_seeds_per_read ||
                    (skip_certified != 0U && sum.fast_ok != 0U)) ? 0U : sum.n_p;
            if (keep == 0U) {
                compact_offsets[tid] = 0U;
            } else {
                local_off = gpubio_atomic_add_u32(&s_block_total, keep);
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0 && s_block_total > 0U) {
        s_block_base = gpubio_atomic_add_u32(compact_count_dev, s_block_total);
    }
    __syncthreads();

    if (keep > 0U) {
        gb_u32 dst = s_block_base + local_off;
        compact_offsets[tid] = dst;
        const SeedPiece* src = pieces_flat + gb_u64(tid) * gb_u64(max_seeds_per_read);
        for (gb_u32 k = 0U; k < keep; ++k) {
            compact_pieces[dst + k] = src[k];
        }
    }
}

// Pass 4B (Strike 13): GPU Pre-Resolved SA Stream for Fallback Reads (100% Bit-Exact!)
// Offloads 200M+ random 22GB SA lookups from CPU DRAM (80ns misses) onto RTX 4090 GDDR6X VRAM!
template <typename SaView>
GPUBIO_GLOBAL void star_mmp_preresolve_sa_kernel(
    IndexMeta meta,
    const SeedPiece* __restrict__ pieces_flat,
    const ReadSeedSummary* __restrict__ summaries,
    gb_u32 num_reads,
    gb_u32 max_seeds_per_read,
    gb_u32 gap_start,
    gb_u32 gap_end,
    SaView sa_view,
    gb_u32* __restrict__ pre_sa_count_dev,
    gb_u32* __restrict__ pre_sa_offsets,
    gb_u64* __restrict__ pre_sa_out,
    gb_u32 max_pre_sa)
{
    __shared__ gb_u32 s_block_total;
    __shared__ gb_u32 s_block_base;
    __shared__ gb_u32 s_q_cnt;
    __shared__ gb_u32 s_q_tid[256];
    __shared__ gb_u32 s_q_np[256];
    __shared__ gb_u32 s_q_dst[256];
    if (threadIdx.x == 0) {
        s_block_total = 0U;
        s_block_base  = 0U;
        s_q_cnt       = 0U;
    }
    __syncthreads();

    gb_u32 tid = blockIdx.x * blockDim.x + threadIdx.x;
    gb_u32 na = 0U;
    gb_u32 np = 0U;
    gb_u32 local_off = 0U;
    if (tid < num_reads) {
        if (tid >= gap_start && tid < gap_end) {
            pre_sa_offsets[tid] = 0xFFFFFFFFU;
        } else {
            ReadSeedSummary sum = summaries[tid];
            if (sum.fast_ok == 0U && sum.overflow == 0U &&
                sum.n_p > 0U && sum.n_p <= max_seeds_per_read &&
                sum.n_a > 0ULL && sum.n_a <= 8192ULL) {
                na = gb_u32(sum.n_a);
                np = sum.n_p;
                local_off = gpubio_atomic_add_u32(&s_block_total, na);
            } else {
                pre_sa_offsets[tid] = 0xFFFFFFFFU;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0 && s_block_total > 0U) {
        s_block_base = gpubio_atomic_add_u32(pre_sa_count_dev, s_block_total);
    }
    __syncthreads();

    if (na > 0U) {
        gb_u32 dst = s_block_base + local_off;
        if (dst + na <= max_pre_sa) {
            pre_sa_offsets[tid] = dst;
            gb_u32 qi = gpubio_atomic_add_u32(&s_q_cnt, 1U);
            if (qi < 256U) {
                s_q_tid[qi] = tid;
                s_q_np[qi]  = np;
                s_q_dst[qi] = dst;
            }
        } else {
            pre_sa_offsets[tid] = 0xFFFFFFFFU;
        }
    }
    __syncthreads();

    gb_u32 q_cnt     = s_q_cnt;
    gb_u32 warp_id   = threadIdx.x >> 5U;
    gb_u32 lane      = threadIdx.x & 31U;
    gb_u32 num_warps = blockDim.x >> 5U;
    for (gb_u32 qi = warp_id; qi < q_cnt; qi += num_warps) {
        gb_u32 r_tid = s_q_tid[qi];
        gb_u32 r_np  = s_q_np[qi];
        gb_u32 r_dst = s_q_dst[qi];
        const SeedPiece* src = pieces_flat + gb_u64(r_tid) * gb_u64(max_seeds_per_read);
        for (gb_u32 p = 0U; p < r_np; ++p) {
            SeedPiece sp = src[p];
            gb_u64 nr = sp.n_rep();
            for (gb_u64 k = gb_u64(lane); k < nr; k += 32ULL) {
                pre_sa_out[r_dst + k] = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            }
            r_dst += gb_u32(nr);
        }
    }
}

} // namespace kernels
} // namespace cuda_hip
} // namespace gpubio
