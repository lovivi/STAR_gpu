#pragma once

// =============================================================================
// Dual-Target (CUDA / AMD HIP / Host C++) Stateless STAR 2.7.11b MMP Seed-Search
// & Tier-2 Contig+SJDB + Tier-3 Novel GT/AG|CT/AC Operators
//
// Strictly bit-exact with upstream STAR 2.7.11b and mac_metal/include/star_mmp_ops.hpp.
// Compiles cleanly with nvcc (CUDA), hipcc (AMD ROCm), and g++/clang++ (Host CPU).
// =============================================================================

#include <cstdint>
#include "cuda_hip_compat.cuh"

namespace gpubio {
namespace ops {

using gb_u8  = uint8_t;
using gb_u16 = uint16_t;
using gb_u32 = uint32_t;
using gb_u64 = uint64_t;
using gb_i64 = int64_t;

static constexpr gb_u32 kMaxShards          = 16;
static constexpr gb_u32 kMaxSparseD         = 8;
static constexpr gb_u32 kMaxSplits          = 12;          // Upstream STAR P.maxNsplit == 10
static constexpr gb_u32 kTgSeedCap          = 20;
static constexpr gb_u32 kMaxPackedNrep      = 0x0FFFFFFFU;
static constexpr gb_u8  kMarkFragSpacerBase = 11;
static constexpr gb_u32 kNoSjId             = 0xFFFFFFFFU;

struct IndexMeta {
    gb_u64 n_genome;
    gb_u64 n_sa;
    gb_u64 n_sai;
    gb_u64 sj_g_start;            // Start of sjdb splice sequences in G (0 -> defaults to n_genome)
    gb_u64 g_pad_offset;          // STAR L=200 negative guard offset inside G1 buffer
    gb_u64 g_strand_mask;
    gb_u64 sai_mark_n_mask;
    gb_u64 sai_mark_n_mask_c;
    gb_u64 sai_mark_absent_mask_c;
    gb_u32 g_strand_bit;
    gb_u32 sa_word_bits;          // GstrandBit + 1 (33 for GRCh38)
    gb_u32 sai_word_bits;         // GstrandBit + 3 (35 for GRCh38)
    gb_u32 sa_index_n_bases;      // default 14 (12 on 32MB bench)
    gb_u32 sa_sparse_d;           // 1 or 2
    gb_u32 shard_shift;           // log2(shard_bytes)
    gb_u32 sjdb_overhang;         // mapGen.sjdbOverhang
    gb_u32 sjdb_length;           // mapGen.sjdbLength
    gb_u32 sjdb_n;                // mapGen.sjdbN (annotated splice junctions count)
    gb_u32 sai_u64_offset;        // 64-bit word offset inside sai_s0
    gb_u64 shard_mask;            // (1ULL << shard_shift) - 1
};

struct SjdbEntry {
    gb_u64 d_start;
    gb_u64 a_start;
    gb_u8  motif;
    gb_u8  shift_l;
    gb_u8  shift_r;
    gb_u8  strand;
    gb_u32 pad;
};

struct SeedSearchParams {
    gb_u32 max_n_split;
    gb_u32 seed_split_min;
    gb_u32 seed_map_min;
    gb_u32 seed_search_start_lmax;
    float  seed_search_start_lmax_over;
    gb_u32 seed_search_lmax;
    gb_u64 seed_multimap_nmax;
    gb_u32 max_seeds_per_read;
    // Runtime STAR filter/alignment parameters (default to STAR 2.7.11b defaults)
    gb_u32 out_filter_multimap_score_range = 1U;
    gb_u32 align_sjdb_overhang_min         = 3U;
    gb_u32 align_intron_max                = 655360U;
    gb_u32 align_mates_gap_max             = 655360U;
    gb_u32 chim_nonchim_score_drop_min     = 20U;
    gb_u32 chim_segment_min                = 15U;
    gb_u32 cert_flags                      = 0U; // bit0: intronMotif, bit1: non-default sjStitchMM, bit2: splicedMateMapLmin>0, bit3: STARsolo primary SE
};

struct SeedSlot16 {
    gb_u64 sa_start;
    gb_u32 nrep_flags;
    gb_u16 r_start;
    gb_u16 length;
};

// Compact 16-byte SeedPiece (128-bit coalesced vector stores)
struct SeedPiece {
    gb_u64 sa_start;
    gb_u32 nrep_flags; // [0..27]: n_rep, [28]: dir, [29..31]: i_frag
    gb_u16 r_start;
    gb_u16 length;

    GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 n_rep()  const { return gb_u64(nrep_flags & 0x0FFFFFFFU); }
    GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 sa_end() const { return sa_start + n_rep() - 1ULL; }
    GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u8  dir()    const { return gb_u8((nrep_flags >> 28U) & 1U); }
    GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u8  i_frag() const { return gb_u8((nrep_flags >> 29U) & 7U); }
};

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u32 pack_nrep_flags(gb_u32 n_rep, gb_u32 dir, gb_u32 i_frag) {
    return (n_rep & 0x0FFFFFFFU) | ((dir & 1U) << 28U) | ((i_frag & 7U) << 29U);
}

struct ReadSeedSummary {
    gb_u64 n_a;
    gb_u64 n_um0;
    gb_u64 n_um1;
    gb_u64 uniq_lmax;
    gb_u64 uniq_lmax_ind;
    gb_u64 mult_lmax;
    gb_u64 mult_lmax_n;
    gb_u64 mult_nmin;
    gb_u64 mult_nmin_l;
    gb_u64 mult_nmax;
    gb_u64 mult_nmax_l;
    gb_u64 fast_g_left;
    gb_u64 fast_g_right;
    gb_u32 n_p;
    gb_u16 fast_len_left;
    gb_u16 fast_len_right;
    gb_u8  overflow;
    gb_u8  map_marker_code;
    gb_u8  fast_ok;          // 0=none, 1=contiguous, 2=annotated sjdb spliced, 3=merged SE equiv skip, 4=Tier-3 novel GT/AG|CT/AC
    gb_u8  fast_str;
    gb_u8  fast_mm_left;
    gb_u8  fast_mm_right;
    gb_u16 fast_novel_flags;
    gb_u32 fast_sj_id0;
    gb_u32 fast_sj_id1;
    gb_u16 fast_sj_split0;
    gb_u16 fast_sj_split1;
    gb_u32 fast_t_span;
    gb_u8  fast_clip_l0;
    gb_u8  fast_clip_r0;
    gb_u8  fast_clip_l1;
    gb_u8  fast_clip_r1;
    gb_u32 fast_pad;
    gb_u32 fast_sj2_id0;
    gb_u32 fast_sj2_id1;
    gb_u16 fast_sj2_split0;
    gb_u16 fast_sj2_split1;
    gb_u32 fast_pad2;
};

// Strike 38 (Phase 5): General 64-byte GPU-certified locus (0/1/2 SJs per mate + arbitrary 5'/3' soft-clipping, 1..20 loci)
struct FastMultimapLocus {
    gb_u64 g_left;
    gb_u64 g_right;
    gb_u32 sj_id0;
    gb_u32 sj_id1;
    gb_u32 sj2_id0;
    gb_u32 sj2_id1;
    gb_u16 sj_split0;
    gb_u16 sj_split1;
    gb_u16 sj2_split0;
    gb_u16 sj2_split1;
    gb_u8  clip_l0;
    gb_u8  clip_r0;
    gb_u8  clip_l1;
    gb_u8  clip_r1;
    gb_u8  str;
    gb_u8  mm_left;
    gb_u8  mm_right;
    gb_u8  flags; // bit0: has_sj0, bit1: has_sj1, bit2: has_sj2_0, bit3: has_sj2_1
    gb_u32 pad;
};

static constexpr gb_u32 kMaxMultimapLociPerSlot = 262144U;

struct ShardedArrayView {
    const gb_u64* shards[kMaxShards];
};

struct DirectArrayView {
    const gb_u64* base;
};

// Tier 2 Memory-Adaptive Hybrid SA View:
// Words [0 .. vram_u64_count) live in device VRAM; words >= vram_u64_count live in
// zero-copy host-mapped pinned memory (accessed over PCIe without OOM).
struct HybridSaArrayView {
    const gb_u64* vram_base;
    const gb_u64* host_mapped_base;
    gb_u64        vram_u64_count;
};

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 min_u64(gb_u64 a, gb_u64 b) { return a < b ? a : b; }
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u32 min_u32(gb_u32 a, gb_u32 b) { return a < b ? a : b; }

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 median_uint2(gb_u64 a, gb_u64 b) {
    return (a >> 1) + (b >> 1) + (((a & 1ULL) + (b & 1ULL)) >> 1);
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u8 complement_base(gb_u8 c) {
    return (c < 4) ? gb_u8(3 - c) : c;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 bswap64_op(gb_u64 x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    x = ((x & 0x00FF00FF00FF00FFULL) << 8)  | ((x >> 8)  & 0x00FF00FF00FF00FFULL);
    x = ((x & 0x0000FFFF0000FFFFULL) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFULL);
    return (x << 32) | (x >> 32);
#else
    return __builtin_bswap64(x);
#endif
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u32 ctz64_op(gb_u64 x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return gpubio_ctz64(x);
#else
    return (x == 0ULL) ? 64U : gb_u32(__builtin_ctzll(x));
#endif
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u32 popcount64_op(gb_u64 x) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return gpubio_popcount64(x);
#else
    return gb_u32(__builtin_popcountll(x));
#endif
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void mark_bit_range_320(gb_u64 cov[5], gb_u32 r0, gb_u32 r1) {
    if (r0 >= 320U || r1 <= r0) return;
    if (r1 > 320U) r1 = 320U;
    for (gb_u32 w = 0U; w < 5U; ++w) {
        gb_u32 wb = w << 6U;
        gb_u32 we = wb + 64U;
        if (r1 <= wb || r0 >= we) continue;
        gb_u32 lo = (r0 > wb) ? (r0 - wb) : 0U;
        gb_u32 hi = (r1 < we) ? (r1 - wb) : 64U;
        gb_u32 len = hi - lo;
        gb_u64 mask = (len >= 64U) ? ~0ULL : (((1ULL << len) - 1ULL) << lo);
        cov[w] |= mask;
    }
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 load_u64_aligned_funnel(const gb_u8* aligned_base, gb_u64 byte_off) {
    const gb_u64* wptr = reinterpret_cast<const gb_u64*>(aligned_base + (byte_off & ~7ULL));
    gb_u32 shift = gb_u32(byte_off & 7ULL) << 3U;
    gb_u64 lo = wptr[0];
    return (shift == 0U) ? lo : ((lo >> shift) | (wptr[1] << (64U - shift)));
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 packed_read_any(
    const DirectArrayView& arr,
    gb_u64 index,
    gb_u32 word_bits,
    gb_u32 /*shard_shift*/,
    gb_u64 /*shard_mask*/)
{
    gb_u64 bit_pos = index * gb_u64(word_bits);
    gb_u64 idx0    = bit_pos >> 6U;
    gb_u32 bit_off = gb_u32(bit_pos & 63ULL);
    gb_u64 lo      = arr.base[idx0];
    gb_u64 raw64   = (bit_off + word_bits <= 64U)
        ? (lo >> bit_off)
        : ((lo >> bit_off) | (arr.base[idx0 + 1ULL] << (64U - bit_off)));
    gb_u64 mask    = (word_bits >= 64U) ? ~0ULL : ((1ULL << word_bits) - 1ULL);
    return raw64 & mask;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 hybrid_load_u64(const HybridSaArrayView& arr, gb_u64 idx) {
    return (idx < arr.vram_u64_count) ? arr.vram_base[idx] : arr.host_mapped_base[idx];
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 packed_read_any(
    const HybridSaArrayView& arr,
    gb_u64 index,
    gb_u32 word_bits,
    gb_u32 /*shard_shift*/,
    gb_u64 /*shard_mask*/)
{
    gb_u64 bit_pos = index * gb_u64(word_bits);
    gb_u64 idx0    = bit_pos >> 6U;
    gb_u32 bit_off = gb_u32(bit_pos & 63ULL);
    gb_u64 lo      = hybrid_load_u64(arr, idx0);
    gb_u64 raw64   = (bit_off + word_bits <= 64U)
        ? (lo >> bit_off)
        : ((lo >> bit_off) | (hybrid_load_u64(arr, idx0 + 1ULL) << (64U - bit_off)));
    gb_u64 mask    = (word_bits >= 64U) ? ~0ULL : ((1ULL << word_bits) - 1ULL);
    return raw64 & mask;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 packed_read_sharded(
    const ShardedArrayView& arr,
    gb_u64 index,
    gb_u32 word_bits,
    gb_u32 shard_shift,
    gb_u64 shard_mask)
{
    gb_u64 bit_pos    = index * gb_u64(word_bits);
    gb_u64 byte_pos   = bit_pos >> 3;
    gb_u32 bit_in_b   = gb_u32(bit_pos & 7ULL);

    gb_u64 word0_byte = byte_pos & ~7ULL;
    gb_u32 byte_in_w  = gb_u32(byte_pos & 7ULL);

    gb_u32 s0   = gb_u32(word0_byte >> shard_shift);
    gb_u64 idx0 = (word0_byte & shard_mask) >> 3;
    gb_u64 lo   = arr.shards[s0][idx0];

    gb_u64 raw64 = lo;
    if (byte_in_w != 0) {
        gb_u64 word1_byte = word0_byte + 8ULL;
        gb_u32 s1   = gb_u32(word1_byte >> shard_shift);
        gb_u64 idx1 = (word1_byte & shard_mask) >> 3;
        gb_u64 hi   = arr.shards[s1][idx1];
        gb_u32 shift_w = byte_in_w << 3;
        raw64 = (lo >> shift_w) | (hi << (64U - shift_w));
    }

    gb_u64 mask = (word_bits >= 64U) ? ~0ULL : ((1ULL << word_bits) - 1ULL);
    return (raw64 >> bit_in_b) & mask;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 packed_read_any(
    const ShardedArrayView& arr,
    gb_u64 index,
    gb_u32 word_bits,
    gb_u32 shard_shift,
    gb_u64 shard_mask)
{
    return packed_read_sharded(arr, index, word_bits, shard_shift, shard_mask);
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u32 quality_split_op(
    const gb_u8* r,
    gb_u32 L,
    gb_u32 max_n_split,
    gb_u32 min_l_split,
    gb_u16 split_start[kMaxSplits],
    gb_u16 split_len[kMaxSplits],
    gb_u8  split_frag[kMaxSplits])
{
    gb_u32 iR = 0, iS = 0, iR1 = 0, l_good_min = 0, i_frag = 0;
    gb_u32 cap = min_u32(max_n_split, kMaxSplits);
    while ((iR < L) && (iS < cap)) {
        while (iR < L && r[iR] > 3) {
            if (r[iR] == kMarkFragSpacerBase) {
                i_frag++;
            }
            iR++;
        }
        if (iR == L) break;
        iR1 = iR;
        while (iR < L && r[iR] <= 3) {
            iR++;
        }
        if ((iR - iR1) > l_good_min) l_good_min = iR - iR1;
        if ((iR - iR1) < min_l_split) continue;

        split_start[iS] = gb_u16(iR1);
        split_len[iS]   = gb_u16(iR - iR1);
        split_frag[iS]  = gb_u8(i_frag);
        iS++;
    }
    if (iS == 0) split_len[0] = gb_u16(l_good_min);
    return iS;
}

template <typename SaView>
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 compare_seq_to_genome_t(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const SaView& sa_view,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u64 S,
    gb_u64 N,
    gb_u64 L,
    gb_u64 iSA,
    bool dirR,
    bool vec64_enable,
    bool& comp_res)
{
    const gb_u8* read_seq = seq_base + read_off;
    gb_u64 raw_sa = packed_read_any(sa_view, iSA, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
    bool dirG = (raw_sa >> meta.g_strand_bit) == 0;
    gb_u64 sa_str = raw_sa & meta.g_strand_mask;
    gb_u64 rem = N - L;

    if (dirR && dirG) {
        gb_u64 s_idx = S + L;
        gb_u64 g_idx = meta.g_pad_offset + sa_str + L;
        gb_u64 ii = 0;
        if (vec64_enable) {
            while (ii + 8ULL <= rem) {
                gb_u64 sw = load_u64_aligned_funnel(seq_base, read_off + s_idx + ii);
                gb_u64 gw = load_u64_aligned_funnel(g1_base, g_idx + ii);
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    gb_u32 k = ctz64_op(diff) >> 3U;
                    gb_u8 sv = gb_u8((sw >> (k << 3U)) & 0xFFULL);
                    gb_u8 gv = gb_u8((gw >> (k << 3U)) & 0xFFULL);
                    comp_res = (sv > gv);
                    return ii + gb_u64(k) + L;
                }
                ii += 8ULL;
            }
        }
        for (; ii < rem; ++ii) {
            gb_u8 sv = read_seq[s_idx + ii];
            gb_u8 gv = g1_base[g_idx + ii];
            if (sv != gv) {
                comp_res = (sv > gv);
                return ii + L;
            }
        }
        return N;
    } else if (dirR && !dirG) {
        gb_u64 s_idx = S + L;
        gb_i64 g_idx = gb_i64(meta.g_pad_offset + meta.n_genome - 1ULL - sa_str) - gb_i64(L);
        gb_u64 ii = 0;
        if (vec64_enable) {
            while (ii + 8ULL <= rem && (g_idx - gb_i64(ii)) >= 16) {
                gb_u64 sw_raw = load_u64_aligned_funnel(seq_base, read_off + s_idx + ii);
                if ((sw_raw & 0xFCFCFCFCFCFCFCFCULL) != 0ULL) break;
                gb_u64 sw = sw_raw ^ 0x0303030303030303ULL;
                gb_u64 gw = bswap64_op(load_u64_aligned_funnel(g1_base, gb_u64(g_idx - gb_i64(ii) - 7)));
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    gb_u32 k = ctz64_op(diff) >> 3U;
                    gb_u8 sv = gb_u8((sw >> (k << 3U)) & 0xFFULL);
                    gb_u8 gv = gb_u8((gw >> (k << 3U)) & 0xFFULL);
                    comp_res = !(sv > gv || gv > 3);
                    return ii + gb_u64(k) + L;
                }
                ii += 8ULL;
            }
        }
        for (; ii < rem; ++ii) {
            gb_u8 sv = complement_base(read_seq[s_idx + ii]);
            gb_u8 gv = g1_base[g_idx - gb_i64(ii)];
            if (sv != gv) {
                comp_res = !(sv > gv || gv > 3);
                return ii + L;
            }
        }
        return N;
    } else if (!dirR && dirG) {
        gb_i64 s_idx = gb_i64(S) - gb_i64(L);
        gb_u64 g_idx = meta.g_pad_offset + sa_str + L;
        gb_u64 ii = 0;
        if (vec64_enable) {
            while (ii + 8ULL <= rem && (s_idx - gb_i64(ii)) >= 7) {
                gb_u64 sw_rev = load_u64_aligned_funnel(seq_base, read_off + gb_u64(s_idx - gb_i64(ii) - 7));
                if ((sw_rev & 0xFCFCFCFCFCFCFCFCULL) != 0ULL) break;
                gb_u64 sw = bswap64_op(sw_rev) ^ 0x0303030303030303ULL;
                gb_u64 gw = load_u64_aligned_funnel(g1_base, g_idx + ii);
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    gb_u32 k = ctz64_op(diff) >> 3U;
                    gb_u8 sv = gb_u8((sw >> (k << 3U)) & 0xFFULL);
                    gb_u8 gv = gb_u8((gw >> (k << 3U)) & 0xFFULL);
                    comp_res = (sv > gv);
                    return ii + gb_u64(k) + L;
                }
                ii += 8ULL;
            }
        }
        for (; ii < rem; ++ii) {
            gb_u8 sv = complement_base(read_seq[s_idx - gb_i64(ii)]);
            gb_u8 gv = g1_base[g_idx + ii];
            if (sv != gv) {
                comp_res = (sv > gv);
                return ii + L;
            }
        }
        return N;
    } else {
        gb_i64 s_idx = gb_i64(S) - gb_i64(L);
        gb_i64 g_idx = gb_i64(meta.g_pad_offset + meta.n_genome - 1ULL - sa_str) - gb_i64(L);
        gb_u64 ii = 0;
        if (vec64_enable) {
            while (ii + 8ULL <= rem && (s_idx - gb_i64(ii)) >= 7 && (g_idx - gb_i64(ii)) >= 16) {
                gb_u64 sw_rev = load_u64_aligned_funnel(seq_base, read_off + gb_u64(s_idx - gb_i64(ii) - 7));
                if ((sw_rev & 0xFCFCFCFCFCFCFCFCULL) != 0ULL) break;
                gb_u64 sw = bswap64_op(sw_rev);
                gb_u64 gw = bswap64_op(load_u64_aligned_funnel(g1_base, gb_u64(g_idx - gb_i64(ii) - 7)));
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    gb_u32 k = ctz64_op(diff) >> 3U;
                    gb_u8 sv = gb_u8((sw >> (k << 3U)) & 0xFFULL);
                    gb_u8 gv = gb_u8((gw >> (k << 3U)) & 0xFFULL);
                    comp_res = !(sv > gv || gv > 3);
                    return ii + gb_u64(k) + L;
                }
                ii += 8ULL;
            }
        }
        for (; ii < rem; ++ii) {
            gb_u8 sv = read_seq[s_idx - gb_i64(ii)];
            gb_u8 gv = g1_base[g_idx - gb_i64(ii)];
            if (sv != gv) {
                comp_res = !(sv > gv || gv > 3);
                return ii + L;
            }
        }
        return N;
    }
}

template <typename SaView>
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 find_mult_range_t(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const SaView& sa_view,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u64 i3, gb_u64 L3,
    gb_u64 i1, gb_u64 L1,
    gb_u64 i1a, gb_u64 L1a,
    gb_u64 i1b, gb_u64 L1b,
    bool dirR, gb_u64 S,
    bool vec64_enable)
{
    bool comp_res = false;
    if (L1 < L3) {
        L1b = L1; i1b = i1; i1a = i3;
    } else {
        if (L1a < L1) {
            L1b = L1a; i1b = i1a; i1a = i1;
        }
    }
    while ((i1b + 1ULL < i1a) || (i1b > i1a + 1ULL)) {
        gb_u64 i1c = median_uint2(i1a, i1b);
        gb_u64 L1c = compare_seq_to_genome_t(meta, g1_base, sa_view, seq_base, read_off, S, L3, L1b, i1c, dirR, vec64_enable, comp_res);
        if (L1c == L3) {
            i1a = i1c;
        } else {
            i1b = i1c;
            L1b = L1c;
        }
    }
    return i1a;
}

template <typename SaView>
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 max_mappable_length_t(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const SaView& sa_view,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u64 S, gb_u64 N,
    gb_u64 i1, gb_u64 i2,
    bool dirR,
    bool vec64_enable,
    gb_u64& L,
    gb_u64 ind_start_end[2])
{
    bool comp_res = false;
    gb_u64 L1 = compare_seq_to_genome_t(meta, g1_base, sa_view, seq_base, read_off, S, N, L, i1, dirR, vec64_enable, comp_res);
    gb_u64 L2 = compare_seq_to_genome_t(meta, g1_base, sa_view, seq_base, read_off, S, N, L, i2, dirR, vec64_enable, comp_res);
    if (L1 == N && L2 == N) {
        L = N;
        ind_start_end[0] = i1;
        ind_start_end[1] = i2;
        return i2 - i1 + 1ULL;
    }
    L = min_u64(L1, L2);

    gb_u64 L1a = L1, L1b = L1, i1a = i1, i1b = i1;
    gb_u64 L2a = L2, L2b = L2, i2a = i2, i2b = i2;

    gb_u64 i3 = i1, L3 = L1;
    while (i1 + 1ULL < i2) {
        i3 = median_uint2(i1, i2);
        L3 = compare_seq_to_genome_t(meta, g1_base, sa_view, seq_base, read_off, S, N, L, i3, dirR, vec64_enable, comp_res);
        if (L3 == N) break;
        if (comp_res) {
            if (L3 > L1) {
                L1b = L1a; L1a = L1; i1b = i1a; i1a = i1;
            }
            i1 = i3; L1 = L3;
        } else {
            if (L3 > L2) {
                L2b = L2a; L2a = L2; i2b = i2a; i2a = i2;
            }
            i2 = i3; L2 = L3;
        }
        L = min_u64(L1, L2);
    }

    if (L3 < N) {
        if (L1 > L2) {
            i3 = i1; L3 = L1;
        } else {
            i3 = i2; L3 = L2;
        }
    }

    i1 = find_mult_range_t(meta, g1_base, sa_view, seq_base, read_off, i3, L3, i1, L1, i1a, L1a, i1b, L1b, dirR, S, vec64_enable);
    i2 = find_mult_range_t(meta, g1_base, sa_view, seq_base, read_off, i3, L3, i2, L2, i2a, L2a, i2b, L2b, dirR, S, vec64_enable);

    L = L3;
    ind_start_end[0] = i1;
    ind_start_end[1] = i2;
    return i2 - i1 + 1ULL;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void store_aligns_t(
    const SeedSearchParams& params,
    gb_u32 i_dir,
    gb_u64 shift,
    gb_u64 n_rep,
    gb_u64 L,
    gb_u64 sa_start,
    gb_u32 i_frag,
    SeedPiece* out_seeds,
    ReadSeedSummary& sum)
{
    if (n_rep > params.seed_multimap_nmax) {
        if (n_rep < sum.mult_nmin || sum.mult_nmin == 0ULL) {
            sum.mult_nmin   = n_rep;
            sum.mult_nmin_l = L;
        }
        return;
    }
    if (n_rep > gb_u64(kMaxPackedNrep) || i_frag > 7U) {
        sum.overflow = 1;
        return;
    }

    if (n_rep == 1ULL) sum.n_um0 += n_rep;
    else               sum.n_um1 += n_rep;
    sum.n_a += n_rep;

    gb_u64 r_start = (i_dir == 0U) ? shift : (shift + 1ULL - L);

    int iP = int(sum.n_p) - 1;
    for (; iP >= 0; --iP) {
        gb_u64 cur_r = gb_u64(out_seeds[iP].r_start);
        gb_u64 cur_l = gb_u64(out_seeds[iP].length);
        if (cur_r <= r_start) {
            if (cur_r == r_start && cur_l < L) continue;
            if (cur_r == r_start && cur_l == L) return;
            break;
        }
    }
    iP = iP + 1;
    if (sum.n_p + 1U > params.max_seeds_per_read) {
        sum.overflow = 1;
        return;
    }
    for (int ii = int(sum.n_p) - 1; ii >= iP; --ii) {
        out_seeds[ii + 1] = out_seeds[ii];
    }
    SeedPiece sp;
    sp.sa_start   = sa_start;
    sp.nrep_flags = pack_nrep_flags(gb_u32(n_rep), i_dir, i_frag);
    sp.r_start    = gb_u16(r_start);
    sp.length     = gb_u16(L);
    out_seeds[iP] = sp;
    sum.n_p++;

    if (n_rep == 1ULL) {
        if (L > sum.uniq_lmax) {
            sum.uniq_lmax     = L;
            sum.uniq_lmax_ind = gb_u64(sum.n_p - 1U);
        }
    } else {
        if (n_rep < sum.mult_nmin || sum.mult_nmin == 0ULL) {
            sum.mult_nmin   = n_rep;
            sum.mult_nmin_l = L;
        }
        if (L > sum.mult_lmax) {
            sum.mult_lmax   = L;
            sum.mult_lmax_n = n_rep;
        }
        if (n_rep > sum.mult_nmax) {
            sum.mult_nmax   = n_rep;
            sum.mult_nmax_l = L;
        }
    }
}

template <typename SaView, typename SaiView>
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void eval_one_offset_probe_t(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const SaView& sa_view,
    const SaiView& sai_view,
    const gb_u64* sai_start_table,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u64 piece_start,
    gb_u64 piece_len,
    bool dirR,
    bool vec64_enable,
    gb_u64& out_n_rep,
    gb_u64& out_max_l,
    gb_u64 out_ind_se[2])
{
    const gb_u8* read_seq = seq_base + read_off;
    gb_u64 l_max = min_u64(gb_u64(meta.sa_index_n_bases), piece_len);
    gb_u64 ind1  = 0;

    if (dirR) {
        for (gb_u64 ii = 0; ii < l_max; ++ii) {
            ind1 = (ind1 << 2ULL) + gb_u64(read_seq[piece_start + ii]);
        }
    } else {
        for (gb_u64 ii = 0; ii < l_max; ++ii) {
            ind1 = (ind1 << 2ULL) + gb_u64(3U - gb_u32(read_seq[piece_start - ii]));
        }
    }

    gb_u64 l_ind = l_max;
    gb_u64 iSA1  = 0;
    gb_u64 iSA2  = meta.n_sa - 1ULL;
    bool   iSA2_good = true;

    while (l_ind > 0ULL) {
        gb_u64 sai_idx = sai_start_table[l_ind - 1ULL] + ind1;
        iSA1 = packed_read_any(sai_view, sai_idx, meta.sai_word_bits, meta.shard_shift, meta.shard_mask);
        if ((iSA1 & meta.sai_mark_absent_mask_c) == 0ULL) {
            break;
        } else {
            --l_ind;
            ind1 >>= 2ULL;
        }
    }
    if (l_ind > 0ULL && (sai_start_table[l_ind - 1ULL] + ind1 + 1ULL < sai_start_table[l_ind])) {
        gb_u64 sai_idx2 = sai_start_table[l_ind - 1ULL] + ind1 + 1ULL;
        iSA2 = packed_read_any(sai_view, sai_idx2, meta.sai_word_bits, meta.shard_shift, meta.shard_mask);
        if ((iSA2 & meta.sai_mark_absent_mask_c) == 0ULL) {
            iSA2 = (iSA2 & meta.sai_mark_n_mask) - 1ULL;
        } else {
            iSA2 = meta.n_sa - 1ULL;
            iSA2_good = false;
        }
    } else {
        iSA2 = meta.n_sa - 1ULL;
        iSA2_good = false;
    }

    bool iSA1_no_n = ((iSA1 & meta.sai_mark_n_mask_c) == 0ULL);
    if (l_ind < gb_u64(meta.sa_index_n_bases) && iSA1_no_n && iSA2_good) {
        out_ind_se[0] = iSA1;
        out_ind_se[1] = iSA2;
        out_n_rep     = iSA2 - iSA1 + 1ULL;
        out_max_l     = l_ind;
    } else if (iSA1 == iSA2 && iSA1_no_n && iSA2_good) {
        out_ind_se[0] = out_ind_se[1] = iSA1;
        out_n_rep     = 1ULL;
        bool comp_res = false;
        out_max_l = compare_seq_to_genome_t(meta, g1_base, sa_view, seq_base, read_off, piece_start, piece_len,
                                            l_ind, iSA1, dirR, vec64_enable, comp_res);
    } else {
        out_max_l = (iSA2_good && iSA1_no_n) ? l_ind : 0ULL;
        out_n_rep = max_mappable_length_t(meta, g1_base, sa_view, seq_base, read_off, piece_start, piece_len,
                                          iSA1 & meta.sai_mark_n_mask, iSA2, dirR, vec64_enable, out_max_l, out_ind_se);
    }
}

template <typename SaView, typename SaiView>
GPUBIO_HOST_DEVICE GPUBIO_HIP_NOINLINE gb_u64 max_mappable_length_2strands_sparse_t(
    const IndexMeta& meta,
    const SeedSearchParams& params,
    const gb_u8* g1_base,
    const SaView& sa_view,
    const SaiView& sai_view,
    const gb_u64* sai_start_table,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u64 piece_start_in,
    gb_u64 piece_len_in,
    gb_u32 i_dir,
    gb_u32 i_frag,
    bool vec64_enable,
    gb_u64& max_l_best,
    SeedPiece* out_seeds,
    ReadSeedSummary& sum)
{
    bool dirR = (i_dir == 0U);
    gb_u64 n_rep_all[kMaxSparseD];
    gb_u64 ind_se_all[kMaxSparseD][2];
    gb_u64 max_l_all[kMaxSparseD];

    max_l_best = 0;
    gb_u64 dist_lim = min_u64(piece_len_in, gb_u64(meta.sa_sparse_d));
    if (dist_lim > kMaxSparseD) dist_lim = kMaxSparseD;

    gb_u64 n_rep = 0ULL;
    for (gb_u64 i_dist = 0; i_dist < dist_lim; ++i_dist) {
        gb_u64 piece_start = dirR ? (piece_start_in + i_dist) : (piece_start_in - i_dist);
        gb_u64 piece_len   = piece_len_in - i_dist;
        gb_u64 max_l = 0ULL;
        gb_u64 ind_se[2] = {0ULL, 0ULL};
        eval_one_offset_probe_t(meta, g1_base, sa_view, sai_view, sai_start_table,
                                seq_base, read_off, piece_start, piece_len, dirR, vec64_enable,
                                n_rep, max_l, ind_se);
        if (max_l + i_dist > max_l_best) {
            max_l_best = max_l + i_dist;
        }
        n_rep_all[i_dist]     = n_rep;
        ind_se_all[i_dist][0] = ind_se[0];
        ind_se_all[i_dist][1] = ind_se[1];
        max_l_all[i_dist]     = max_l;
    }

    for (gb_u64 i_dist = 0; i_dist < dist_lim; ++i_dist) {
        if ((max_l_all[i_dist] + i_dist) == max_l_best) {
            gb_u64 store_shift = dirR ? (piece_start_in + i_dist) : (piece_start_in - i_dist);
            store_aligns_t(params, i_dir, store_shift, n_rep_all[i_dist], max_l_all[i_dist],
                           ind_se_all[i_dist][0], i_frag, out_seeds, sum);
            if (sum.overflow) return n_rep;
        }
    }
    return n_rep;
}

template <typename SaView, typename SaiView, bool kSparseD1 = false>
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE gb_u64 max_mappable_length_2strands_t(
    const IndexMeta& meta,
    const SeedSearchParams& params,
    const gb_u8* g1_base,
    const SaView& sa_view,
    const SaiView& sai_view,
    const gb_u64* sai_start_table,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u64 piece_start_in,
    gb_u64 piece_len_in,
    gb_u32 i_dir,
    gb_u32 i_frag,
    bool vec64_enable,
    gb_u64& max_l_best,
    SeedPiece* out_seeds,
    ReadSeedSummary& sum)
{
    if constexpr (kSparseD1) {
        if (piece_len_in == 0ULL) { max_l_best = 0ULL; return 0ULL; }
        gb_u64 n_rep = 0ULL, max_l = 0ULL;
        gb_u64 ind_se[2] = {0ULL, 0ULL};
        eval_one_offset_probe_t(meta, g1_base, sa_view, sai_view, sai_start_table,
                                seq_base, read_off, piece_start_in, piece_len_in, (i_dir == 0U), vec64_enable,
                                n_rep, max_l, ind_se);
        max_l_best = max_l;
        store_aligns_t(params, i_dir, piece_start_in, n_rep, max_l, ind_se[0], i_frag, out_seeds, sum);
        return n_rep;
    } else {
        if (meta.sa_sparse_d <= 1U) {
            if (piece_len_in == 0ULL) { max_l_best = 0ULL; return 0ULL; }
            gb_u64 n_rep = 0ULL, max_l = 0ULL;
            gb_u64 ind_se[2] = {0ULL, 0ULL};
            eval_one_offset_probe_t(meta, g1_base, sa_view, sai_view, sai_start_table,
                                    seq_base, read_off, piece_start_in, piece_len_in, (i_dir == 0U), vec64_enable,
                                    n_rep, max_l, ind_se);
            max_l_best = max_l;
            store_aligns_t(params, i_dir, piece_start_in, n_rep, max_l, ind_se[0], i_frag, out_seeds, sum);
            return n_rep;
        }
        return max_mappable_length_2strands_sparse_t(
            meta, params, g1_base, sa_view, sai_view, sai_start_table,
            seq_base, read_off, piece_start_in, piece_len_in, i_dir, i_frag, vec64_enable,
            max_l_best, out_seeds, sum);
    }
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool check_subexon_mm(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_seg_off,
    gb_u64 g_seg_start,
    gb_u32 seg_len,
    gb_u32 guard_left,
    gb_u32 guard_right,
    gb_u32 max_mm,
    bool vec64_enable,
    gb_u8& out_mm)
{
    if (seg_len < guard_left + guard_right) return false;
    gb_u32 mm = 0U;
    gb_u32 j  = 0U;
    gb_u16 mm_pos[10];
    const gb_u8* read_seq = seq_base + read_off;
    const gb_u8* g_ptr    = g1_base + meta.g_pad_offset + g_seg_start;

    if (vec64_enable) {
        if (a_str == 0U) {
            while (j + 8U <= seg_len) {
                gb_u64 sw = load_u64_aligned_funnel(seq_base, read_off + gb_u64(r_seg_off + j));
                gb_u64 gw = load_u64_aligned_funnel(g1_base, meta.g_pad_offset + g_seg_start + gb_u64(j));
                if (((sw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL) return false;
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    for (gb_u32 b = 0U; b < 8U; ++b) {
                        if (((diff >> (b << 3U)) & 0xFFULL) != 0ULL) {
                            gb_u32 pos = j + b;
                            if (pos < guard_left || pos + guard_right >= seg_len) return false;
                            if (mm >= max_mm) return false;
                            mm_pos[mm++] = gb_u16(pos);
                        }
                    }
                }
                j += 8U;
            }
        } else {
            while (j + 8U <= seg_len) {
                gb_u32 src_end = l_read - 1U - (r_seg_off + j);
                if (src_end < 7U) break;
                gb_u64 sw_rev = load_u64_aligned_funnel(seq_base, read_off + gb_u64(src_end - 7U));
                gb_u64 gw     = load_u64_aligned_funnel(g1_base, meta.g_pad_offset + g_seg_start + gb_u64(j));
                if (((sw_rev | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL) return false;
                gb_u64 sw   = bswap64_op(sw_rev) ^ 0x0303030303030303ULL;
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    for (gb_u32 b = 0U; b < 8U; ++b) {
                        if (((diff >> (b << 3U)) & 0xFFULL) != 0ULL) {
                            gb_u32 pos = j + b;
                            if (pos < guard_left || pos + guard_right >= seg_len) return false;
                            if (mm >= max_mm) return false;
                            mm_pos[mm++] = gb_u16(pos);
                        }
                    }
                }
                j += 8U;
            }
        }
    }

    for (; j < seg_len; ++j) {
        gb_u8 rv = (a_str == 0U)
            ? read_seq[r_seg_off + j]
            : complement_base(read_seq[l_read - 1U - (r_seg_off + j)]);
        gb_u8 gv = g_ptr[j];
        if ((rv | gv) >= 4U) return false;
        if (rv != gv) {
            if (j < guard_left || j + guard_right >= seg_len) return false;
            if (mm >= max_mm) return false;
            mm_pos[mm++] = gb_u16(j);
        }
    }
    for (gb_u32 k = 0U; k < mm; ++k) {
        if (gb_u32(mm_pos[k]) + 1U <= 2U * (k + 1U)) return false;
        gb_u32 suf_len = seg_len - gb_u32(mm_pos[k]);
        gb_u32 suf_mm  = mm - k;
        if (suf_len <= 2U * suf_mm) return false;
    }
    out_mm = gb_u8(mm);
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool extend_edge_left(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_seg_off,
    gb_u64 g_seg_start,
    gb_u32 r_min,
    gb_u8& out_clip_l)
{
    if (r_min == 0U) { out_clip_l = 0U; return true; }
    const gb_u8* read_seq = seq_base + read_off;
    const gb_u8* g_ptr    = g1_base + meta.g_pad_offset + g_seg_start;
    int score = 0, max_score = 0;
    gb_u32 max_l = 0U;
    for (gb_u32 ir = 0U; ir < r_min; ++ir) {
        gb_u32 pos = r_min - 1U - ir;
        gb_u8 rv = (a_str == 0U)
            ? read_seq[r_seg_off + pos]
            : complement_base(read_seq[l_read - 1U - (r_seg_off + pos)]);
        gb_u8 gv = g_ptr[pos];
        if ((rv | gv) >= 4U) return false;
        if (rv == gv) {
            ++score;
            if (score > max_score) { max_score = score; max_l = ir + 1U; }
        } else {
            --score;
        }
    }
    gb_u32 clip_l = r_min - max_l;
    if (clip_l > 120U) return false;
    out_clip_l = gb_u8(clip_l);
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool extend_edge_right(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_seg_off,
    gb_u64 g_seg_start,
    gb_u32 seg_len,
    gb_u32 r_max,
    gb_u8& out_clip_r)
{
    if (r_max >= seg_len) { out_clip_r = 0U; return true; }
    const gb_u8* read_seq = seq_base + read_off;
    const gb_u8* g_ptr    = g1_base + meta.g_pad_offset + g_seg_start;
    gb_u32 tail_len = seg_len - r_max;
    int score = 0, max_score = 0;
    gb_u32 max_l = 0U;
    for (gb_u32 ir = 0U; ir < tail_len; ++ir) {
        gb_u32 pos = r_max + ir;
        gb_u8 rv = (a_str == 0U)
            ? read_seq[r_seg_off + pos]
            : complement_base(read_seq[l_read - 1U - (r_seg_off + pos)]);
        gb_u8 gv = g_ptr[pos];
        if ((rv | gv) >= 4U) return false;
        if (rv == gv) {
            ++score;
            if (score > max_score) { max_score = score; max_l = ir + 1U; }
        } else {
            --score;
        }
    }
    gb_u32 clip_r = tail_len - max_l;
    if (clip_r > 120U) return false;
    out_clip_r = gb_u8(clip_r);
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool check_contig_segment_mm(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_seg_off,
    gb_u64 g_seg_start,
    gb_u32 seg_len,
    gb_u32 r_min,
    gb_u32 r_max,
    bool vec64_enable,
    gb_u8& out_mm,
    gb_u8& out_clip_l,
    gb_u8& out_clip_r,
    gb_u32 max_clip = 10U)
{
    if (seg_len < 20U || r_min >= r_max || r_max > seg_len) return false;
    gb_u8 c_l = 0U, c_r = 0U;
    if (!extend_edge_left(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_seg_off, g_seg_start, r_min, c_l)) return false;
    if (!extend_edge_right(meta, g1_base, seq_base, read_off, l_read, a_str,
                           r_seg_off, g_seg_start, seg_len, r_max, c_r)) return false;
    if (gb_u32(c_l) > max_clip || gb_u32(c_r) > max_clip) return false;
    if (gb_u32(c_l) + gb_u32(c_r) + 20U > seg_len) return false;
    gb_u32 kept_len = seg_len - gb_u32(c_l) - gb_u32(c_r);
    gb_u32 gl = (c_l > 0U) ? 1U : 2U;
    gb_u32 gr = (c_r > 0U) ? 1U : 2U;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_seg_off + gb_u32(c_l), g_seg_start + gb_u64(c_l),
                          kept_len, gl, gr, 10U, vec64_enable, out_mm)) return false;
    out_clip_l = c_l;
    out_clip_r = c_r;
    return true;
}

// s111B + s122: Exact STAR Unique-Kadane Inward Soft-Clipping fallback for single-diagonal unspliced mates
// Allows N bases in soft-clipped tails (rejecting only if N lies inside kept [best_l, best_r)),
// matches STAR strict-> extendAlign on 0-score 5' prefixes (cur <= 0), and supports up to max_clip.
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool check_contig_kadane_mm(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_seg_off,
    gb_u64 g_seg_start,
    gb_u32 seg_len,
    gb_u32 r_min,
    gb_u32 r_max,
    gb_u8& out_mm,
    gb_u8& out_clip_l,
    gb_u8& out_clip_r,
    gb_u32 max_clip = 120U)
{
    if (seg_len < 20U || r_min >= r_max || r_max > seg_len) return false;
    const gb_u8* read_seq = seq_base + read_off;
    const gb_u8* g_ptr    = g1_base + meta.g_pad_offset + g_seg_start;
    int cur = 0, best_score = 0;
    gb_u32 cur_l = 0U, best_l = 0U, best_r = 0U, tie_cnt = 0U;
    for (gb_u32 j = 0U; j < seg_len; ++j) {
        gb_u8 rv = (a_str == 0U)
            ? read_seq[r_seg_off + j]
            : complement_base(read_seq[l_read - 1U - (r_seg_off + j)]);
        gb_u8 gv = g_ptr[j];
        if (gv >= 5U) {
            cur = 0;
            cur_l = j + 1U;
            continue;
        }
        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
        cur += sc;
        if (cur <= 0) {
            cur = 0;
            cur_l = j + 1U;
        } else if (cur > best_score) {
            best_score = cur;
            best_l = cur_l;
            best_r = j + 1U;
            tie_cnt = 1U;
        } else if (cur == best_score) {
            ++tie_cnt;
        }
    }
    if (best_score < 20 || best_r <= best_l) return false;
    if (tie_cnt != 1U) {
        // Strike 178C: Exact STAR extendAlign strict-'>' tie-resolution from seed span [r_min, r_max)
        int cur_l = 0, max_l = 0;
        gb_u32 ext_l = r_min;
        for (gb_u32 ii = 0U; ii < r_min; ++ii) {
            gb_u32 pos = r_min - 1U - ii;
            gb_u8 gv = g_ptr[pos];
            if (gv >= 5U) break;
            gb_u8 rv = (a_str == 0U) ? read_seq[r_seg_off + pos] : complement_base(read_seq[l_read - 1U - (r_seg_off + pos)]);
            cur_l += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
            if (cur_l > max_l) { max_l = cur_l; ext_l = pos; }
        }
        int cur_r = 0, max_r = 0;
        gb_u32 ext_r = r_max;
        for (gb_u32 pos = r_max; pos < seg_len; ++pos) {
            gb_u8 gv = g_ptr[pos];
            if (gv >= 5U) break;
            gb_u8 rv = (a_str == 0U) ? read_seq[r_seg_off + pos] : complement_base(read_seq[l_read - 1U - (r_seg_off + pos)]);
            cur_r += ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
            if (cur_r > max_r) { max_r = cur_r; ext_r = pos + 1U; }
        }
        best_l = ext_l;
        best_r = ext_r;
    }
    if (best_l >= r_max || best_r <= r_min) return false;
    gb_u32 kept_len = best_r - best_l;
    gb_u32 c_l = best_l;
    gb_u32 c_r = seg_len - best_r;
    if (kept_len < 20U || c_l > max_clip || c_r > max_clip) return false;
    // Verify zero N/spacer bases inside kept [best_l, best_r) so nMatch + nMM == kept_len is 100% exact
    gb_u32 mm = 0U;
    for (gb_u32 j = best_l; j < best_r; ++j) {
        gb_u8 rv = (a_str == 0U)
            ? read_seq[r_seg_off + j]
            : complement_base(read_seq[l_read - 1U - (r_seg_off + j)]);
        gb_u8 gv = g_ptr[j];
        if ((rv | gv) >= 4U) return false;
        if (rv != gv) {
            if (++mm > 10U) return false;
        }
    }
    if (int(kept_len) - 2 * int(mm) != best_score) return false;
    out_mm = gb_u8(mm);
    out_clip_l = gb_u8(c_l);
    out_clip_r = gb_u8(c_r);
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool check_spliced_mate_mm(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_mate_off,
    gb_u32 mate_len,
    gb_u32 split_k,
    gb_u64 g0,
    gb_u64 g1,
    gb_u8  motif,
    bool   is_novel,
    gb_u32 r_min,
    gb_u32 r_max,
    bool   vec64_enable,
    gb_u8& out_mm,
    gb_u8& out_clip_l,
    gb_u8& out_clip_r,
    gb_u8  sh_l_val = 0U,
    gb_u8  sh_r_val = 0U,
    bool   force_intron_d = false,
    bool   force_intron_a = false,
    gb_u32 max_clip = 10U,
    gb_u8* out_fail_code = nullptr,
    int    rt_mm_range = 1)
{
    gb_u32 min_ov = is_novel ? 12U : 3U;
    if (split_k < min_ov || (mate_len - split_k) < min_ov) return false;
    bool short_d = (!is_novel && split_k < 12U);
    bool short_a = (!is_novel && (mate_len - split_k) < 12U);
    if ((short_d || short_a) && motif > 2U) return false;
    (void)sh_l_val; (void)sh_r_val;
    gb_u8 c_l = 0U, c_r = 0U;
    if (!is_novel) {
        if (r_min >= split_k || r_max <= split_k || r_max > mate_len) return false;
        if (!extend_edge_left(meta, g1_base, seq_base, read_off, l_read, a_str,
                              r_mate_off, g0, r_min, c_l)) return false;
        if (!extend_edge_right(meta, g1_base, seq_base, read_off, l_read, a_str,
                               r_mate_off + split_k, g1, mate_len - split_k, r_max - split_k, c_r)) return false;
    }
    if ((short_d && c_l != 0U) || (short_a && c_r != 0U)) return false;
    if (gb_u32(c_l) > max_clip || gb_u32(c_r) > max_clip) return false;
    if (gb_u32(c_l) + min_ov > split_k || gb_u32(c_r) + min_ov > (mate_len - split_k)) return false;
    gb_u32 d_len = split_k - gb_u32(c_l);
    gb_u32 a_len = (mate_len - split_k) - gb_u32(c_r);
    if ((c_l != 0U && d_len < 12U) || (c_r != 0U && a_len < 12U)) return false;
    gb_u32 max_mm = is_novel ? 2U : ((motif <= 2U) ? 10U : 0U);
    gb_u32 per_side_cap = is_novel ? 1U : max_mm;
    gb_u32 sj_guard = is_novel ? 6U : 2U;
    gb_u32 gl = short_d ? 0U : ((c_l > 0U) ? 1U : 2U);
    gb_u32 gr = short_a ? 0U : ((c_r > 0U) ? 1U : 2U);
    gb_u32 cap_d = short_d ? 0U : per_side_cap;
    gb_u32 sj_gd_d = short_d ? 0U : sj_guard;
    gb_u8 mm_d = 0U, mm_a = 0U;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + gb_u32(c_l), g0 + gb_u64(c_l), d_len, gl, sj_gd_d, cap_d, vec64_enable, mm_d)) return false;
    gb_u32 rem_a = short_a ? 0U : (max_mm - gb_u32(mm_d));
    if (rem_a > per_side_cap) rem_a = per_side_cap;
    gb_u32 sj_gd_a = short_a ? 0U : sj_guard;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + split_k, g1, a_len, sj_gd_a, gr, rem_a, vec64_enable, mm_a)) return false;
    // Strike 5B-exact + 28: For overhangs <= 20 bp OR whenever a genomic seed extended into the intron,
    // compute exact best unspliced intron-extension score (including soft-clipping) + genomic intron-length
    // log2 penalty so unspliced/clipped extension can NEVER tie within outFilterMultimapScoreRange=1!
    if (!is_novel && (split_k <= 20U || d_len <= 20U || a_len <= 20U || force_intron_d || force_intron_a)) {
        gb_u64 intron_len = (g1 > g0 + gb_u64(split_k)) ? (g1 - (g0 + gb_u64(split_k))) : 1ULL;
        gb_u32 ilog2 = 0U;
        for (gb_u64 v = intron_len; v > 1ULL; v >>= 1ULL) ++ilog2;
        int intron_pen = int((ilog2 + 3U) >> 2U);
        const gb_u8* read_seq = seq_base + read_off;
        if (split_k <= 20U || d_len <= 20U || force_intron_d) {
            if (g1 < gb_u64(split_k)) return false;
            const gb_u8* g_intron = g1_base + meta.g_pad_offset + (g1 - gb_u64(split_k));
            int sc = 0, best_u = 0;
            for (gb_u32 ii = 0U; ii < split_k; ++ii) {
                gb_u32 pos = split_k - 1U - ii;
                gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
                gb_u8 gv = g_intron[pos];
                if (force_intron_d && (rv | gv) >= 4U) return false;
                sc += (rv == gv) ? 1 : -1;
                if (sc > best_u) best_u = sc;
            }
            int pen_d = intron_pen + (split_k > 20U ? 1 : 0);
            if (best_u + pen_d + 1 + rt_mm_range >= int(d_len) - 2 * int(mm_d)) { out_mm = gb_u8(mm_d + mm_a); out_clip_l = c_l; out_clip_r = c_r; if (out_fail_code) *out_fail_code = 1U; return false; }
        }
        if (a_len <= 20U || force_intron_a) {
            gb_u32 chk_len = (a_len <= 20U && !force_intron_a) ? a_len : (mate_len - split_k);
            if (force_intron_a && g0 + gb_u64(mate_len) > meta.n_genome) return false;
            const gb_u8* g_intron = g1_base + meta.g_pad_offset + g0 + gb_u64(split_k);
            int sc = 0, best_u = 0;
            for (gb_u32 ii = 0U; ii < chk_len; ++ii) {
                gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + split_k + ii] : complement_base(read_seq[l_read - 1U - (r_mate_off + split_k + ii)]);
                gb_u8 gv = g_intron[ii];
                if (force_intron_a && (rv | gv) >= 4U) return false;
                sc += (rv == gv) ? 1 : -1;
                if (sc > best_u) best_u = sc;
            }
            int pen_a = intron_pen + (a_len > 20U ? 1 : 0);
            if (best_u + pen_a + 1 + rt_mm_range >= int(a_len) - 2 * int(mm_a)) { out_mm = gb_u8(mm_d + mm_a); out_clip_l = c_l; out_clip_r = c_r; if (out_fail_code) *out_fail_code = 1U; return false; }
        }
    }
    out_mm = gb_u8(mm_d + mm_a);
    out_clip_l = c_l;
    out_clip_r = c_r;
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool check_spliced_kadane_mm(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_mate_off,
    gb_u32 mate_len,
    gb_u32 split_k,
    gb_u64 g0,
    gb_u64 g1,
    gb_u8  motif,
    gb_u8& out_mm,
    gb_u8& out_clip_l,
    gb_u8& out_clip_r,
    gb_u32 max_clip = 60U,
    int    rt_mm_range = 1)
{
    if (motif == 0U || motif > 2U) return false;
    if (split_k < 12U || (mate_len - split_k) < 12U) return false;
    const gb_u8* read_seq = seq_base + read_off;
    const gb_u8* G0 = g1_base + meta.g_pad_offset + g0;
    const gb_u8* G1 = g1_base + meta.g_pad_offset + g1;

    // Donor side: scan right-to-left from split_k - 1 down to 0
    int cur_d = 0, max_d = 0;
    gb_u32 best_l = split_k;
    for (gb_u32 ii = 0U; ii < split_k; ++ii) {
        gb_u32 pos = split_k - 1U - ii;
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
        gb_u8 gv = G0[pos];
        if (gv >= 5U) break;
        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
        cur_d += sc;
        if (cur_d > max_d) { max_d = cur_d; best_l = pos; }
    }
    // Acceptor side: scan left-to-right from split_k up to mate_len - 1
    int cur_a = 0, max_a = 0;
    gb_u32 best_r = split_k;
    gb_u32 a_max = mate_len - split_k;
    for (gb_u32 ii = 0U; ii < a_max; ++ii) {
        gb_u32 pos = split_k + ii;
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
        gb_u8 gv = G1[ii];
        if (gv >= 5U) break;
        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
        cur_a += sc;
        if (cur_a > max_a) { max_a = cur_a; best_r = pos + 1U; }
    }
    gb_u32 d_len = split_k - best_l;
    gb_u32 a_len = best_r - split_k;
    gb_u32 c_l   = best_l;
    gb_u32 c_r   = mate_len - best_r;
    if (d_len < 12U || a_len < 12U || c_l > max_clip || c_r > max_clip) return false;

    gb_u32 mm_d = 0U, mm_a = 0U;
    for (gb_u32 pos = best_l; pos < split_k; ++pos) {
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
        gb_u8 gv = G0[pos];
        if ((rv | gv) >= 4U) return false;
        if (rv != gv) {
            if (pos + 2U >= split_k) return false;
            if (++mm_d > 10U) return false;
        }
    }
    for (gb_u32 ii = 0U; ii < a_len; ++ii) {
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + split_k + ii] : complement_base(read_seq[l_read - 1U - (r_mate_off + split_k + ii)]);
        gb_u8 gv = G1[ii];
        if ((rv | gv) >= 4U) return false;
        if (rv != gv) {
            if (ii < 2U) return false;
            if (mm_d + (++mm_a) > 10U) return false;
        }
    }
    if (int(d_len) - 2 * int(mm_d) != max_d || int(a_len) - 2 * int(mm_a) != max_a) return false;
    if (split_k <= 20U || d_len <= 20U || a_len <= 20U) {
        gb_u64 intron_len = (g1 > g0 + gb_u64(split_k)) ? (g1 - (g0 + gb_u64(split_k))) : 1ULL;
        gb_u32 ilog2 = 0U;
        for (gb_u64 v = intron_len; v > 1ULL; v >>= 1ULL) ++ilog2;
        int intron_pen = int((ilog2 + 3U) >> 2U);
        if (split_k <= 20U || d_len <= 20U) {
            if (g1 < gb_u64(split_k)) return false;
            const gb_u8* g_intron = g1_base + meta.g_pad_offset + (g1 - gb_u64(split_k));
            int sc = 0, best_u = 0;
            for (gb_u32 ii = 0U; ii < split_k; ++ii) {
                gb_u32 pos = split_k - 1U - ii;
                gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
                sc += (rv == g_intron[pos]) ? 1 : -1;
                if (sc > best_u) best_u = sc;
            }
            if (best_u + intron_pen + (split_k > 20U ? 1 : 0) + 1 + rt_mm_range >= int(d_len) - 2 * int(mm_d)) return false;
        }
        if (a_len <= 20U) {
            const gb_u8* g_intron = g1_base + meta.g_pad_offset + g0 + gb_u64(split_k);
            int sc = 0, best_u = 0;
            for (gb_u32 ii = 0U; ii < a_len; ++ii) {
                gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + split_k + ii] : complement_base(read_seq[l_read - 1U - (r_mate_off + split_k + ii)]);
                sc += (rv == g_intron[ii]) ? 1 : -1;
                if (sc > best_u) best_u = sc;
            }
            if (best_u + intron_pen + 1 + rt_mm_range >= int(a_len) - 2 * int(mm_a)) return false;
        }
    }
    out_mm = gb_u8(mm_d + mm_a);
    out_clip_l = gb_u8(c_l);
    out_clip_r = gb_u8(c_r);
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool check_spliced2_kadane_mm(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_mate_off,
    gb_u32 mate_len,
    gb_u32 split0,
    gb_u32 split1,
    gb_u64 g0,
    gb_u64 g1,
    gb_u64 g2,
    gb_u8  mot0,
    gb_u8  mot1,
    gb_u8& out_mm,
    gb_u8& out_clip_l,
    gb_u8& out_clip_r,
    gb_u32 max_clip = 60U,
    int    rt_mm_range = 1)
{
    if (mot0 == 0U || mot0 > 2U || mot1 == 0U || mot1 > 2U) return false;
    if (split0 < 12U || split1 < split0 + 12U || (mate_len - split1) < 12U) return false;
    const gb_u8* read_seq = seq_base + read_off;
    const gb_u8* G0 = g1_base + meta.g_pad_offset + g0;
    const gb_u8* G1 = g1_base + meta.g_pad_offset + g1;
    const gb_u8* G2 = g1_base + meta.g_pad_offset + g2;

    // Donor side: scan right-to-left from split0 - 1 down to 0
    int cur_d = 0, max_d = 0;
    gb_u32 best_l = split0;
    for (gb_u32 ii = 0U; ii < split0; ++ii) {
        gb_u32 pos = split0 - 1U - ii;
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
        gb_u8 gv = G0[pos];
        if (gv >= 5U) break;
        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
        cur_d += sc;
        if (cur_d > max_d) { max_d = cur_d; best_l = pos; }
    }
    // Acceptor side: scan left-to-right from split1 up to mate_len - 1
    int cur_a = 0, max_a = 0;
    gb_u32 best_r = split1;
    gb_u32 a_max = mate_len - split1;
    for (gb_u32 ii = 0U; ii < a_max; ++ii) {
        gb_u32 pos = split1 + ii;
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
        gb_u8 gv = G2[ii];
        if (gv >= 5U) break;
        int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
        cur_a += sc;
        if (cur_a > max_a) { max_a = cur_a; best_r = pos + 1U; }
    }
    gb_u32 d_len = split0 - best_l;
    gb_u32 m_len = split1 - split0;
    gb_u32 a_len = best_r - split1;
    gb_u32 c_l   = best_l;
    gb_u32 c_r   = mate_len - best_r;
    if (d_len < 12U || a_len < 12U || c_l > max_clip || c_r > max_clip) return false;

    gb_u32 mm_d = 0U, mm_m = 0U, mm_a = 0U;
    for (gb_u32 pos = best_l; pos < split0; ++pos) {
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
        gb_u8 gv = G0[pos];
        if ((rv | gv) >= 4U) return false;
        if (rv != gv) {
            if (pos + 2U >= split0) return false;
            if (++mm_d > 10U) return false;
        }
    }
    for (gb_u32 ii = 0U; ii < m_len; ++ii) {
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + split0 + ii] : complement_base(read_seq[l_read - 1U - (r_mate_off + split0 + ii)]);
        gb_u8 gv = G1[ii];
        if ((rv | gv) >= 4U) return false;
        if (rv != gv) {
            if (ii < 2U || ii + 2U >= m_len) return false;
            if (mm_d + (++mm_m) > 10U) return false;
        }
    }
    for (gb_u32 ii = 0U; ii < a_len; ++ii) {
        gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + split1 + ii] : complement_base(read_seq[l_read - 1U - (r_mate_off + split1 + ii)]);
        gb_u8 gv = G2[ii];
        if ((rv | gv) >= 4U) return false;
        if (rv != gv) {
            if (ii < 2U) return false;
            if (mm_d + mm_m + (++mm_a) > 10U) return false;
        }
    }
    if (int(d_len) - 2 * int(mm_d) != max_d || int(a_len) - 2 * int(mm_a) != max_a) return false;
    if (split0 <= 20U || d_len <= 20U) {
        gb_u64 in0 = (g1 > g0 + gb_u64(split0)) ? (g1 - (g0 + gb_u64(split0))) : 1ULL;
        gb_u32 il2 = 0U; for (gb_u64 v = in0; v > 1ULL; v >>= 1ULL) ++il2;
        int ipen = int((il2 + 3U) >> 2U);
        if (g1 < gb_u64(split0)) return false;
        const gb_u8* gi = g1_base + meta.g_pad_offset + (g1 - gb_u64(split0));
        int sc = 0, bu = 0;
        for (gb_u32 ii = 0U; ii < split0; ++ii) {
            gb_u32 pos = split0 - 1U - ii;
            gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
            sc += (rv == gi[pos]) ? 1 : -1;
            if (sc > bu) bu = sc;
        }
        if (bu + ipen + (split0 > 20U ? 1 : 0) + 1 + rt_mm_range >= int(d_len) - 2 * int(mm_d)) return false;
    }
    if (a_len <= 20U) {
        gb_u64 in1 = (g2 > g1 + gb_u64(m_len)) ? (g2 - (g1 + gb_u64(m_len))) : 1ULL;
        gb_u32 il2 = 0U; for (gb_u64 v = in1; v > 1ULL; v >>= 1ULL) ++il2;
        int ipen = int((il2 + 3U) >> 2U);
        const gb_u8* gi = g1_base + meta.g_pad_offset + g1 + gb_u64(m_len);
        int sc = 0, bu = 0;
        for (gb_u32 ii = 0U; ii < a_len; ++ii) {
            gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + split1 + ii] : complement_base(read_seq[l_read - 1U - (r_mate_off + split1 + ii)]);
            sc += (rv == gi[ii]) ? 1 : -1;
            if (sc > bu) bu = sc;
        }
        if (bu + ipen + 1 + rt_mm_range >= int(a_len) - 2 * int(mm_a)) return false;
    }
    out_mm = gb_u8(mm_d + mm_m + mm_a);
    out_clip_l = gb_u8(c_l);
    out_clip_r = gb_u8(c_r);
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool check_spliced2_mate_mm(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_mate_off,
    gb_u32 mate_len,
    gb_u32 split0,
    gb_u32 split1,
    gb_u64 g0,
    gb_u64 g1,
    gb_u64 g2,
    gb_u8  mot0,
    gb_u8  mot1,
    gb_u32 r_min,
    gb_u32 r_max,
    bool   vec64_enable,
    gb_u8& out_mm,
    gb_u8& out_clip_l,
    gb_u8& out_clip_r,
    gb_u32 max_clip = 10U,
    gb_u32 max_mm_cap = 6U,
    int    rt_mm_range = 1)
{
    if (split0 < 3U || split1 < split0 + 3U || (mate_len - split1) < 3U) return false;
    bool short_d = (split0 < 12U);
    bool short_m = ((split1 - split0) < 12U);
    bool short_a = ((mate_len - split1) < 12U);
    if ((short_d || short_m || short_a) && (mot0 > 2U || mot1 > 2U)) return false;
    if (r_min >= split0 || r_max <= split1 || r_max > mate_len) return false;
    gb_u8 c_l = 0U, c_r = 0U;
    if (!extend_edge_left(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off, g0, r_min, c_l)) return false;
    if (!extend_edge_right(meta, g1_base, seq_base, read_off, l_read, a_str,
                           r_mate_off + split1, g2, mate_len - split1, r_max - split1, c_r)) return false;
    if ((short_d && c_l != 0U) || (short_a && c_r != 0U)) return false;
    if (gb_u32(c_l) > max_clip || gb_u32(c_r) > max_clip) return false;
    if ((c_l != 0U && (split0 - gb_u32(c_l)) < 12U) || (c_r != 0U && ((mate_len - split1) - gb_u32(c_r)) < 12U)) return false;
    gb_u32 min_d = short_d ? 3U : 12U;
    gb_u32 min_a = short_a ? 3U : 12U;
    if (gb_u32(c_l) + min_d > split0 || gb_u32(c_r) + min_a > (mate_len - split1)) return false;
    gb_u32 max_mm = (mot0 <= 2U && mot1 <= 2U) ? max_mm_cap : 0U;
    gb_u32 gl = short_d ? 0U : ((c_l > 0U) ? 1U : 2U);
    gb_u32 gr = short_a ? 0U : ((c_r > 0U) ? 1U : 2U);
    gb_u8 mm0 = 0U, mm1 = 0U, mm2 = 0U;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + gb_u32(c_l), g0 + gb_u64(c_l), split0 - gb_u32(c_l),
                          gl, short_d ? 0U : 2U, short_d ? 0U : max_mm, vec64_enable, mm0)) return false;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + split0, g1, split1 - split0,
                          short_m ? 0U : 2U, short_m ? 0U : 2U, short_m ? 0U : (max_mm - gb_u32(mm0)), vec64_enable, mm1)) return false;
    gb_u32 a_len = (mate_len - split1) - gb_u32(c_r);
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + split1, g2, a_len,
                          short_a ? 0U : 2U, gr, short_a ? 0U : (max_mm - gb_u32(mm0) - gb_u32(mm1)), vec64_enable, mm2)) return false;
    if (split0 <= 20U || a_len <= 20U) {
        const gb_u8* read_seq = seq_base + read_off;
        if (split0 <= 20U) {
            gb_u64 in0 = (g1 > g0 + gb_u64(split0)) ? (g1 - (g0 + gb_u64(split0))) : 1ULL;
            gb_u32 il2 = 0U; for (gb_u64 v = in0; v > 1ULL; v >>= 1ULL) ++il2;
            int ipen = int((il2 + 3U) >> 2U);
            if (g1 < gb_u64(split0)) return false;
            const gb_u8* gi = g1_base + meta.g_pad_offset + (g1 - gb_u64(split0));
            int sc = 0, bu = 0;
            for (gb_u32 ii = 0U; ii < split0; ++ii) {
                gb_u32 pos = split0 - 1U - ii;
                gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + pos] : complement_base(read_seq[l_read - 1U - (r_mate_off + pos)]);
                sc += (rv == gi[pos]) ? 1 : -1;
                if (sc > bu) bu = sc;
            }
            if (bu + ipen + 1 + rt_mm_range >= int(split0) - 2 * int(mm0)) return false;
        }
        if (a_len <= 20U) {
            gb_u64 in1 = (g2 > g1 + gb_u64(split1 - split0)) ? (g2 - (g1 + gb_u64(split1 - split0))) : 1ULL;
            gb_u32 il2 = 0U; for (gb_u64 v = in1; v > 1ULL; v >>= 1ULL) ++il2;
            int ipen = int((il2 + 3U) >> 2U);
            const gb_u8* gi = g1_base + meta.g_pad_offset + g1 + gb_u64(split1 - split0);
            int sc = 0, bu = 0;
            for (gb_u32 ii = 0U; ii < a_len; ++ii) {
                gb_u8 rv = (a_str == 0U) ? read_seq[r_mate_off + split1 + ii] : complement_base(read_seq[l_read - 1U - (r_mate_off + split1 + ii)]);
                sc += (rv == gi[ii]) ? 1 : -1;
                if (sc > bu) bu = sc;
            }
            if (bu + ipen + 1 + rt_mm_range >= int(a_len) - 2 * int(mm2)) return false;
        }
    }
    out_mm = gb_u8(mm0 + mm1 + mm2);
    out_clip_l = c_l;
    out_clip_r = c_r;
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool resolve_raw_sa_locus(
    const IndexMeta& meta,
    gb_u32 l_read,
    gb_u64 raw_sa,
    gb_u32 aDir,
    gb_u64 aLen,
    gb_u64 aR,
    gb_u32& out_str,
    gb_u64& out_r,
    gb_u64& out_g)
{
    gb_u64 a1   = raw_sa;
    gb_u32 aStr = gb_u32(a1 >> meta.g_strand_bit);
    a1 &= meta.g_strand_mask;
    if (aLen + aR > gb_u64(l_read)) return false;
    if (aDir == 1U && aStr == 0U) {
        aStr = 1U;
        aR   = gb_u64(l_read) - (aLen + aR);
    } else if (aDir == 0U && aStr == 1U) {
        aR   = gb_u64(l_read) - (aLen + aR);
        if (meta.n_genome < aLen + a1) return false;
        a1   = meta.n_genome - (aLen + a1);
    } else if (aDir == 1U && aStr == 1U) {
        aStr = 0U;
        if (meta.n_genome < aLen + a1) return false;
        a1   = meta.n_genome - (aLen + a1);
    }
    out_str = aStr;
    out_r   = aR;
    out_g   = a1;
    return true;
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE bool scan_novel_canonical_split(
    const IndexMeta& meta,
    const gb_u8* g1_base,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_mate_off,
    gb_u32 m_len,
    gb_u64 g0,
    gb_u64 g1_off,
    gb_u64 sj_lim,
    gb_u16 r_min0,
    gb_u16 r_max0,
    gb_u16 r_min1,
    gb_u16 r_max1,
    gb_u32& out_split_k,
    gb_u8&  out_motif)
{
    if (m_len < 24U || g1_off <= g0) return false;
    gb_u64 Del = g1_off - g0;
    if (Del < 21ULL || Del > 655360ULL) return false;
    if (g1_off + gb_u64(m_len) > sj_lim) return false;
    if (r_min0 >= r_min1 || r_max0 >= r_max1) return false;
    if (gb_u32(r_max0) > gb_u32(r_min1) + 12U) return false;

    gb_u32 b_lo = (r_max0 < r_min1) ? gb_u32(r_max0) : gb_u32(r_min1);
    gb_u32 b_hi = (r_max0 > r_min1) ? gb_u32(r_max0) : gb_u32(r_min1);
    gb_u32 k_lo = (b_lo > 12U) ? (b_lo - 12U) : 12U;
    if (k_lo < 12U) k_lo = 12U;
    gb_u32 k_hi = b_hi + 12U;
    if (k_hi > m_len - 12U) k_hi = m_len - 12U;
    if (k_lo > k_hi) return false;

    const gb_u8* G = g1_base + meta.g_pad_offset;
    const gb_u8* read_seq = seq_base + read_off;

    gb_u32 hit_cnt = 0U;
    gb_u32 best_k  = 0U;
    gb_u8  best_m  = 0U;

    for (gb_u32 k = k_lo; k <= k_hi; ++k) {
        gb_u64 jS = g0 + gb_u64(k);
        gb_u64 jE = g1_off + gb_u64(k) - 1ULL;
        gb_u8 d0 = G[jS];
        gb_u8 d1 = G[jS + 1ULL];
        gb_u8 a0 = G[jE - 1ULL];
        gb_u8 a1 = G[jE];
        gb_u8 mot = 0U;
        if (d0 == 2U && d1 == 3U && a0 == 0U && a1 == 2U) {
            mot = 1U;
        } else if (d0 == 1U && d1 == 3U && a0 == 0U && a1 == 1U) {
            mot = 2U;
        } else {
            continue;
        }

        bool flank_ok = true;
        for (gb_u32 j = 0U; j < 6U; ++j) {
            gb_u32 rd_pos = r_mate_off + k - 6U + j;
            gb_u32 ra_pos = r_mate_off + k + j;
            gb_u8 rvd = (a_str == 0U) ? read_seq[rd_pos] : complement_base(read_seq[l_read - 1U - rd_pos]);
            gb_u8 rva = (a_str == 0U) ? read_seq[ra_pos] : complement_base(read_seq[l_read - 1U - ra_pos]);
            gb_u8 gvd = G[g0 + gb_u64(k - 6U + j)];
            gb_u8 gva = G[g1_off + gb_u64(k + j)];
            if ((rvd | gvd | rva | gva) >= 4U || rvd != gvd || rva != gva) {
                flank_ok = false;
                break;
            }
        }
        if (flank_ok) {
            ++hit_cnt;
            if (hit_cnt > 1U) return false;
            best_k = k;
            best_m = mot;
        }
    }

    if (hit_cnt != 1U) return false;
    out_split_k = best_k;
    out_motif   = best_m;
    return true;
}

template <typename SaView>
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void try_certify_fast_contig_t(
    const IndexMeta& meta,
    const SaView& sa_view,
    const gb_u8* g1_base,
    const SjdbEntry* sj_table,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 l_m0,
    bool vec64_enable,
    const SeedPiece* seeds,
    ReadSeedSummary& sum,
    const SeedSearchParams& params)
{
    {
        const bool gb_is_se = (l_m0 >= l_read);
        const bool gb_pe_run = ((params.cert_flags & 32U) != 0U);
        // PE-run merged queries are SE-shaped; do not certify them with the
        // SE fast path when the run is paired (merged-length bounds differ).
        const bool gb_solo_se_short = ((params.cert_flags & 8U) != 0U) && gb_is_se && !gb_pe_run;
        if (gb_solo_se_short && l_read < 150U && sum.n_um1 > 2ULL) { sum.fast_pad = 13U; return; }
        const bool gb_short_safe = gb_is_se ? (gb_pe_run || (l_read < 150U && !gb_solo_se_short))
                                             : (gb_pe_run && l_read < 301U);
        const bool gb_sg_pe_fast = ((params.cert_flags & 128U) != 0U);
        if (!gb_sg_pe_fast && (((params.cert_flags & 16U) != 0U && (gb_is_se || l_read < 301U)) || gb_short_safe)) { sum.fast_ok = 0U; sum.fast_pad = 0U; return; }
    } // small-genome / short-read safe gate (PE <150bp or SE <150bp)
    if (sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U) { sum.fast_pad = 1U; return; }
    if ((params.cert_flags & 128U) != 0U && l_read < 301U && meta.n_genome >= 500000000ULL && sum.n_a > 32ULL) { sum.fast_pad = 8U; return; }
    const gb_u32 rt_sjdb_ov_min = (params.align_sjdb_overhang_min > 0U) ? params.align_sjdb_overhang_min : 3U;
    const gb_u64 rt_intron_max  = (params.align_intron_max > 0U) ? gb_u64(params.align_intron_max) : 655360ULL;
    const gb_u64 rt_mgap_max    = (params.align_mates_gap_max > 0U) ? gb_u64(params.align_mates_gap_max) : 655360ULL;
    const int    rt_mm_range    = (params.out_filter_multimap_score_range > 0U) ? int(params.out_filter_multimap_score_range) : 1;
    const bool   rt_need_strand = (params.cert_flags & 1U) != 0U;
    const bool   rt_nondef_sjmm = (params.cert_flags & 2U) != 0U;
    gb_u64 sj_lim = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;

    const bool is_se = (l_m0 >= l_read);
    gb_u32 l_m1 = 0U;
    if (!is_se) {
        if (l_read <= l_m0 + 1U) return;
        l_m1 = l_read - l_m0 - 1U;
        if (l_m0 < 16U || l_m1 < 16U) return;
    } else if (l_read < 16U) {
        return;
    }

    bool any_crossing_sj = false;
    bool has_str = false;
    gb_u32 s0_str = 0U, left_frag = 0U, len_L = l_read, len_R = 0U, r_off_R = l_read;

    gb_u8  g_off_cnt[2]       = {0U, 0U};
    gb_u64 g_off0[2]          = {0ULL, 0ULL};
    gb_u64 g_off1[2]          = {0ULL, 0ULL};
    gb_u16 r_min0[2]          = {0U, 0U};
    gb_u16 r_max0[2]          = {0U, 0U};
    gb_u16 r_min1[2]          = {0U, 0U};
    gb_u16 r_max1[2]          = {0U, 0U};
    gb_u64 best_gl[2]         = {0ULL, 0ULL};
    gb_u16 best_gl_plen[2]    = {0U, 0U};
    gb_u16 max_other_plen[2]  = {0U, 0U};
    bool   used_dom_diag[2]   = {false, false};
    gb_u64 dom_other_gl[2]    = {0ULL, 0ULL};
    bool   had_spur_sj[2]     = {false, false};
    bool   had_big_spur_sj[2] = {false, false};
    bool   had_edge_sj[2]     = {false, false};
    gb_u64 spur_gl[2][8];
    gb_u8  spur_gl_cnt[2]     = {0U, 0U};
    bool   spur_gl_ovf[2]     = {false, false};

    bool   has_sj[2]    = {false, false};
    gb_u8  sj_cnt[2]    = {0U, 0U};
    bool   is_novel[2]  = {false, false};
    bool   has_g0[2]    = {false, false};
    gb_u32 sj_id[2]     = {kNoSjId, kNoSjId};
    gb_u32 sj_sp[2]     = {0U, 0U};
    gb_u32 sj2_id[2]    = {kNoSjId, kNoSjId};
    gb_u32 sj2_sp[2]    = {0U, 0U};
    gb_u64 m_g0[2]      = {0ULL, 0ULL};
    gb_u64 m_g1[2]      = {0ULL, 0ULL};
    gb_u64 m_g2[2]      = {0ULL, 0ULL};
    gb_u8  sh_l[2]      = {0U, 0U};
    gb_u8  sh_r[2]      = {0U, 0U};
    gb_u8  sj_mot[2]    = {0U, 0U};
    gb_u8  sh2_l[2]     = {0U, 0U};
    gb_u8  sh2_r[2]     = {0U, 0U};
    gb_u8  sj2_mot[2]   = {0U, 0U};
    gb_u16 mate_rmin[2] = {0xFFFFU, 0xFFFFU};
    gb_u16 mate_rmax[2] = {0U, 0U};

    // Pass A: Anchor-First Effective-Unique Seed Discovery
    gb_u64 anchor_g = 0ULL;
    gb_u32 best_u_len = 0U;
    for (gb_u32 p = 0U; p < sum.n_p; ++p) {
        SeedPiece sp = seeds[p];
        gb_u64 nrep = sp.n_rep();
        if (nrep == 0ULL || nrep > 256ULL || sp.length < 20U || sp.length <= best_u_len) continue;
        gb_u32 eff_cnt = 0U;
        gb_u32 cand_str = 0U;
        gb_u64 cand_g = 0ULL;
        for (gb_u64 k = 0ULL; k < nrep; ++k) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) { eff_cnt = 2U; break; }
            if (pg < sj_lim) {
                if (++eff_cnt > 1U) break;
                cand_str = pst;
                cand_g   = pg;
            } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                gb_u64 sj_off = pg - sj_lim;
                gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                    gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                    if (isj < meta.sjdb_n) {
                        if (++eff_cnt > 1U) break;
                        cand_str = pst;
                        cand_g   = sj_table[isj].d_start + sj1;
                    }
                }
            }
        }
        if (eff_cnt == 1U) {
            best_u_len = sp.length;
            s0_str     = cand_str;
            anchor_g   = cand_g;
            has_str    = true;
        }
    }
    bool rescued_from_mult = false;
    bool had_high_nrep     = false;
    if (!has_str && !is_se) {
        // Strike 5B Paired-End Unique Rescue (code=12):
        // When no single seed is unique (eff_cnt == 1), find the lowest-multiplicity seed (2<=nrep<=20)
        // and check if EXACTLY ONE of its K loci has a matching mate-pair seed within 500kb on the same strand!
        gb_u32 best_p = 0xFFFFFFFFU;
        gb_u64 best_nrep = 21ULL;
        gb_u32 best_len  = 0U;
        for (gb_u32 p = 0U; p < sum.n_p; ++p) {
            SeedPiece sp = seeds[p];
            gb_u64 nr = sp.n_rep();
            if (nr < 2ULL || nr > 20ULL || sp.length < 20U) continue;
            if (nr < best_nrep || (nr == best_nrep && sp.length > best_len)) {
                best_nrep = nr;
                best_len  = sp.length;
                best_p    = p;
            }
        }
        if (best_p != 0xFFFFFFFFU) {
            SeedPiece sp0 = seeds[best_p];
            gb_u32 c_frag = sp0.i_frag();
            gb_u32 c_str[20];
            gb_u64 c_g[20];
            gb_u32 c_cnt = 0U;
            bool ok_cand = true;
            for (gb_u64 k = 0ULL; k < sp0.n_rep(); ++k) {
                gb_u64 raw_sa = packed_read_any(sa_view, sp0.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp0.dir(), sp0.length, sp0.r_start, pst, pr, pg)) { ok_cand = false; break; }
                gb_u64 g_loc = 0ULL;
                bool valid_loc = false;
                if (pg < sj_lim) {
                    g_loc = pg; valid_loc = true;
                } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                    gb_u64 sj_off = pg - sj_lim;
                    gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                    if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp0.length)) > gb_u64(meta.sjdb_overhang)) {
                        gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                        if (isj < meta.sjdb_n) {
                            g_loc = sj_table[isj].d_start + sj1;
                            valid_loc = true;
                        }
                    }
                }
                if (valid_loc) {
                    bool merged = false;
                    for (gb_u32 ci = 0U; ci < c_cnt; ++ci) {
                        if (c_str[ci] == pst && g_loc + 655360ULL >= c_g[ci] && g_loc <= c_g[ci] + 655360ULL) {
                            merged = true; break;
                        }
                    }
                    if (!merged && c_cnt < 20U) {
                        c_str[c_cnt] = pst;
                        c_g[c_cnt]   = g_loc;
                        ++c_cnt;
                    }
                }
            }
            if (ok_cand && c_cnt >= 1U) {
                gb_u32 mate_hit_mask = 0U;
                bool other_mate_high_rep = false;
                for (gb_u32 p = 0U; p < sum.n_p; ++p) {
                    SeedPiece sp = seeds[p];
                    if (sp.i_frag() == c_frag || sp.length < 15U) continue;
                    gb_u64 nr = sp.n_rep();
                    if (nr > 50ULL) { other_mate_high_rep = true; break; }
                    for (gb_u64 k = 0ULL; k < nr; ++k) {
                        gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                        gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                        if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) continue;
                        gb_u64 g_loc = 0ULL;
                        bool valid_loc = false;
                        if (pg < sj_lim) {
                            g_loc = pg; valid_loc = true;
                        } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                            gb_u64 sj_off = pg - sj_lim;
                            gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                            if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang)) {
                                gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                                if (isj < meta.sjdb_n) {
                                    g_loc = sj_table[isj].d_start + sj1;
                                    valid_loc = true;
                                }
                            }
                        }
                        if (!valid_loc) continue;
                        for (gb_u32 ci = 0U; ci < c_cnt; ++ci) {
                            if (c_str[ci] == pst && g_loc + 655360ULL >= c_g[ci] && g_loc <= c_g[ci] + 655360ULL) {
                                mate_hit_mask |= (1U << ci);
                            }
                        }
                    }
                }
                if (!other_mate_high_rep && mate_hit_mask != 0U && (mate_hit_mask & (mate_hit_mask - 1U)) == 0U) {
                    gb_u32 win_c = ctz64_op(gb_u64(mate_hit_mask));
                    s0_str            = c_str[win_c];
                    anchor_g          = c_g[win_c];
                    has_str           = true;
                    rescued_from_mult = true;
                }
            }
        }
    }
    if (!has_str) { sum.fast_pad = 12U; return; }
    if (is_se) {
        left_frag = 0U; len_L = l_read; len_R = 0U; r_off_R = l_read;
    } else {
        left_frag = (s0_str == 0U) ? 0U : 1U;
        len_L     = (s0_str == 0U) ? l_m0 : l_m1;
        len_R     = (s0_str == 0U) ? l_m1 : l_m0;
        r_off_R   = len_L + 1U;
    }

    // Pass B: Window-Aware Seed Accumulation with Bounded Off-Target Budget
    gb_u64 n_raw_checked = 0ULL;
    gb_u64 n_eff_checked = 0ULL;
    gb_u64 out_cov[5] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    gb_u32 out_frag_mask = 0U;
    gb_u32 out_max_plen  = 0U;
    gb_u16 sj_plen[2]    = {0U, 0U};
    gb_u32 n_disjoint_uniq = 0U;
    gb_u32 last_uniq_end   = 0U;
    gb_u32 out_sjdb_cnt    = 0U;

    // Strike 5E + 8A: Track up to 12 outside windows per mate (+ single-diag g0 & multi flag for Kadane dominance check)
    static constexpr gb_u32 kMaxOutWin = 12U;
    gb_u64 out_win_g[2][kMaxOutWin];
    gb_u64 out_win_g0[2][kMaxOutWin];
    gb_u8  out_win_s[2][kMaxOutWin];
    gb_u8  out_win_multi[2][kMaxOutWin];
    gb_u8  out_win_n[2]   = {0U, 0U};
    bool   out_win_ovf[2] = {false, false};
    auto record_outside_win = [&](gb_u32 fr, gb_u32 st, gb_u64 gpos, gb_u64 g0, bool is_multi, bool allow_new) {
        gb_u32 f = fr & 1U;
        if (out_win_ovf[f]) return;
        for (gb_u32 oi = 0U; oi < out_win_n[f]; ++oi) {
            if (out_win_s[f][oi] == gb_u8(st) && gpos + 655360ULL >= out_win_g[f][oi] && gpos <= out_win_g[f][oi] + 655360ULL) {
                if (is_multi || g0 != out_win_g0[f][oi]) out_win_multi[f][oi] = 1U;
                return;
            }
        }
        if (!allow_new) return;
        if (out_win_n[f] >= kMaxOutWin) { out_win_ovf[f] = true; return; }
        gb_u32 idx = out_win_n[f]++;
        out_win_g[f][idx]     = gpos;
        out_win_g0[f][idx]    = g0;
        out_win_s[f][idx]     = gb_u8(st);
        out_win_multi[f][idx] = is_multi ? 1U : 0U;
    };

    // Strike 5B Multi-Isoform SJDB Candidate Table (resolves code=6 alternative-isoform collisions)
    static constexpr gb_u32 kMaxCandSj = 8U;
    gb_u8  cand_sj_cnt[2] = {0U, 0U};
    gb_u32 cand_sj_id[2][kMaxCandSj];
    gb_u16 cand_sj_sp[2][kMaxCandSj];
    gb_u16 cand_sj_plen[2][kMaxCandSj];
    gb_u64 cand_sj_g0[2][kMaxCandSj];
    gb_u64 cand_sj_g1[2][kMaxCandSj];
    gb_u8  cand_sj_mot[2][kMaxCandSj];
    gb_u8  cand_sj_shl[2][kMaxCandSj];
    gb_u8  cand_sj_shr[2][kMaxCandSj];

    for (gb_u32 p = 0U; p < sum.n_p; ++p) {
        SeedPiece sp = seeds[p];
        gb_u64 nrep  = sp.n_rep();
        gb_u64 plen  = sp.length;
        gb_u32 pdir  = sp.dir();
        gb_u32 pfrag = sp.i_frag();
        gb_u64 pr0   = sp.r_start;
        if (nrep == 0ULL) return;
        if (is_se && pfrag != 0U) return;
        if (nrep > 256ULL) {
            if (rescued_from_mult) { sum.fast_pad = 2U; return; }
            if (plen >= 10ULL) mark_bit_range_320(out_cov, gb_u32(pr0), gb_u32(pr0 + plen));
            had_high_nrep = true;
            continue;
        }
        n_raw_checked += nrep;
        if (n_raw_checked > 2048ULL) { sum.fast_pad = 2U; return; }

        bool seed_had_outside = false;
        bool seed_in_win = false;
        gb_u32 seed_eff_cnt = 0U;
        for (gb_u64 k = 0ULL; k < nrep; ++k) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw_sa_locus(meta, l_read, raw_sa, pdir, plen, pr0, pst, pr, pg)) return;
            if (pg < sj_lim) {
                ++seed_eff_cnt;
                bool in_win = (pst == s0_str) && (pg + 655360ULL >= anchor_g) && (pg <= anchor_g + 655360ULL);
                if (!in_win) {
                    gb_u64 o_g0 = ~0ULL;
                    bool o_multi = true;
                    if (!is_se) {
                        gb_u32 o_lfr   = (pst == 0U) ? 0U : 1U;
                        gb_u32 o_lenL  = (pst == 0U) ? l_m0 : l_m1;
                        gb_u64 o_loc_r = (pfrag == o_lfr) ? pr : ((pr >= gb_u64(o_lenL + 1U)) ? (pr - gb_u64(o_lenL + 1U)) : ~0ULL);
                        if (o_loc_r != ~0ULL && pg >= o_loc_r) {
                            o_g0 = pg - o_loc_r;
                            o_multi = false;
                        }
                    }
                    record_outside_win(pfrag, pst, pg, o_g0, o_multi, plen >= 15ULL);
                    if (plen >= 15ULL) {
                        if (!seed_had_outside) {
                            seed_had_outside = true;
                            out_frag_mask |= (1U << (pfrag & 1U));
                            if (gb_u32(plen) > out_max_plen) out_max_plen = gb_u32(plen);
                            mark_bit_range_320(out_cov, gb_u32(pr0), gb_u32(pr0 + plen));
                        }
                    }
                    continue;
                }
                seed_in_win = true;
                if (++n_eff_checked > 128ULL) { sum.fast_pad = 3U; return; }
                gb_u32 m = 0U;
                gb_u64 loc_r = pr;
                if (!is_se) {
                    if (pfrag == left_frag) {
                        if (pr + plen > gb_u64(len_L)) return;
                        m = 0U; loc_r = pr;
                    } else if (pfrag == (1U - left_frag)) {
                        if (pr < gb_u64(r_off_R) || pr + plen > gb_u64(l_read)) return;
                        m = 1U; loc_r = pr - gb_u64(r_off_R);
                    } else {
                        return;
                    }
                } else if (pr + plen > gb_u64(len_L)) {
                    return;
                }
                if (pg < loc_r) {
                    g_off_cnt[m] = 3U;
                } else {
                    gb_u64 gl = pg - loc_r;
                    gb_u16 r0 = gb_u16(loc_r);
                    gb_u16 r1 = gb_u16(loc_r + plen);
                    if (r0 < mate_rmin[m]) mate_rmin[m] = r0;
                    if (r1 > mate_rmax[m]) mate_rmax[m] = r1;
                    if (best_gl_plen[m] == 0U) {
                        best_gl[m] = gl; best_gl_plen[m] = gb_u16(plen);
                    } else if (gl == best_gl[m]) {
                        if (gb_u16(plen) > best_gl_plen[m]) best_gl_plen[m] = gb_u16(plen);
                    } else if (gb_u16(plen) > best_gl_plen[m]) {
                        if (best_gl_plen[m] > max_other_plen[m]) max_other_plen[m] = best_gl_plen[m];
                        best_gl[m] = gl; best_gl_plen[m] = gb_u16(plen);
                    } else {
                        if (gb_u16(plen) > max_other_plen[m]) max_other_plen[m] = gb_u16(plen);
                    }
                    if (g_off_cnt[m] == 0U) {
                        g_off0[m] = gl; r_min0[m] = r0; r_max0[m] = r1;
                        g_off_cnt[m] = 1U;
                    } else if (g_off0[m] == gl) {
                        if (r0 < r_min0[m]) r_min0[m] = r0;
                        if (r1 > r_max0[m]) r_max0[m] = r1;
                    } else if (g_off_cnt[m] == 1U) {
                        if (gl > g_off0[m]) {
                            g_off1[m] = gl; r_min1[m] = r0; r_max1[m] = r1;
                        } else {
                            g_off1[m] = g_off0[m]; r_min1[m] = r_min0[m]; r_max1[m] = r_max0[m];
                            g_off0[m] = gl;        r_min0[m] = r0;        r_max0[m] = r1;
                        }
                        g_off_cnt[m] = 2U;
                    } else if (g_off_cnt[m] == 2U && g_off1[m] == gl) {
                        if (r0 < r_min1[m]) r_min1[m] = r0;
                        if (r1 > r_max1[m]) r_max1[m] = r1;
                    } else {
                        g_off_cnt[m] = 3U;
                    }
                }
                continue;
            }

            if (meta.sjdb_length == 0U) return;
            gb_u64 sj_off = pg - sj_lim;
            gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
            if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) {
                continue;
            }

            if (sj_table == nullptr || meta.sjdb_n == 0U) return;
            gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
            if (isj >= meta.sjdb_n) return;
            ++seed_eff_cnt;
            SjdbEntry sje = sj_table[isj];
            bool in_win = (pst == s0_str) && (sje.d_start + 655360ULL >= anchor_g) && (sje.d_start <= anchor_g + 655360ULL);
            if (!in_win) {
                ++out_sjdb_cnt;
                record_outside_win(pfrag, pst, sje.d_start, ~0ULL, true, plen >= 15ULL);
                if (plen >= 15ULL) {
                    if (!seed_had_outside) {
                        seed_had_outside = true;
                        out_frag_mask |= (1U << (pfrag & 1U));
                        if (gb_u32(plen) > out_max_plen) out_max_plen = gb_u32(plen);
                        mark_bit_range_320(out_cov, gb_u32(pr0), gb_u32(pr0 + plen));
                    }
                }
                continue;
            }
            seed_in_win = true;

            gb_u32 m = 0U;
            gb_u64 loc_r = pr;
            gb_u32 m_len = len_L;
            if (!is_se) {
                if (pfrag == left_frag) {
                    if (pr + plen > gb_u64(len_L)) return;
                    m = 0U; loc_r = pr; m_len = len_L;
                } else if (pfrag == (1U - left_frag)) {
                    if (pr < gb_u64(r_off_R) || pr + plen > gb_u64(l_read)) return;
                    m = 1U; loc_r = pr - gb_u64(r_off_R); m_len = len_R;
                } else {
                    return;
                }
            }

            if (++n_eff_checked > 128ULL) { sum.fast_pad = 3U; return; }
            if (sje.motif == 0U || (rt_need_strand && sje.strand == 0U)) return;
            gb_u32 len_D   = meta.sjdb_overhang - gb_u32(sj1);
            gb_u32 split_k = gb_u32(loc_r) + len_D;
            gb_u64 d_end = sje.d_start + gb_u64(meta.sjdb_overhang);
            gb_u64 g1    = sje.a_start;
            if (d_end >= g1 || (g1 - d_end) > rt_intron_max) return;
            if (split_k < rt_sjdb_ov_min || split_k + rt_sjdb_ov_min > m_len) {
                if (rt_sjdb_ov_min > 3U && split_k >= 3U && split_k + 3U <= m_len) { sum.fast_pad = 6U; return; }
                had_edge_sj[m] = true;
                // Strike 36B: Under alignSJDBoverhangMin, a <rt_sjdb_ov_min overhang SJDB junction is illegal,
                // so only its long exon half (donor or acceptor) can participate as a regular genomic seed!
                bool use_acc = (split_k < rt_sjdb_ov_min);
                gb_u64 h_r0  = use_acc ? gb_u64(split_k) : loc_r;
                gb_u64 h_len = use_acc ? (loc_r + plen - gb_u64(split_k)) : (gb_u64(split_k) - loc_r);
                gb_u64 h_pg  = use_acc ? g1 : (d_end - gb_u64(len_D));
                if (h_len > 0ULL && h_pg >= h_r0) {
                    gb_u64 gl = h_pg - h_r0;
                    gb_u16 r0 = gb_u16(h_r0), r1 = gb_u16(h_r0 + h_len);
                    if (r0 < mate_rmin[m]) mate_rmin[m] = r0;
                    if (r1 > mate_rmax[m]) mate_rmax[m] = r1;
                    if (best_gl_plen[m] == 0U) { best_gl[m] = gl; best_gl_plen[m] = gb_u16(h_len); }
                    else if (gl == best_gl[m]) { if (gb_u16(h_len) > best_gl_plen[m]) best_gl_plen[m] = gb_u16(h_len); }
                    else if (gb_u16(h_len) > best_gl_plen[m]) { if (best_gl_plen[m] > max_other_plen[m]) max_other_plen[m] = best_gl_plen[m]; best_gl[m] = gl; best_gl_plen[m] = gb_u16(h_len); }
                    else { if (gb_u16(h_len) > max_other_plen[m]) max_other_plen[m] = gb_u16(h_len); }
                    if (g_off_cnt[m] == 0U) { g_off0[m] = gl; r_min0[m] = r0; r_max0[m] = r1; g_off_cnt[m] = 1U; }
                    else if (g_off0[m] == gl) { if (r0 < r_min0[m]) r_min0[m] = r0; if (r1 > r_max0[m]) r_max0[m] = r1; }
                    else if (g_off_cnt[m] == 1U) {
                        if (gl > g_off0[m]) { g_off1[m] = gl; r_min1[m] = r0; r_max1[m] = r1; }
                        else { g_off1[m] = g_off0[m]; r_min1[m] = r_min0[m]; r_max1[m] = r_max0[m]; g_off0[m] = gl; r_min0[m] = r0; r_max0[m] = r1; }
                        g_off_cnt[m] = 2U;
                    } else if (g_off_cnt[m] == 2U && g_off1[m] == gl) {
                        if (r0 < r_min1[m]) r_min1[m] = r0; if (r1 > r_max1[m]) r_max1[m] = r1;
                    } else { g_off_cnt[m] = 3U; }
                }
                continue;
            }
            if (d_end < gb_u64(split_k)) return;
            gb_u64 g0 = d_end - gb_u64(split_k);

            bool found_c = false;
            for (gb_u32 ci = 0U; ci < cand_sj_cnt[m]; ++ci) {
                if (cand_sj_id[m][ci] == isj && cand_sj_sp[m][ci] == gb_u16(split_k)) {
                    if (gb_u16(plen) > cand_sj_plen[m][ci]) cand_sj_plen[m][ci] = gb_u16(plen);
                    found_c = true;
                    break;
                }
            }
            if (!found_c) {
                if (cand_sj_cnt[m] >= kMaxCandSj) { sum.fast_pad = 6U; return; }
                gb_u32 ci = cand_sj_cnt[m]++;
                cand_sj_id[m][ci]   = isj;
                cand_sj_sp[m][ci]   = gb_u16(split_k);
                cand_sj_plen[m][ci] = gb_u16(plen);
                cand_sj_g0[m][ci]   = g0;
                cand_sj_g1[m][ci]   = g1;
                cand_sj_mot[m][ci]  = sje.motif;
                cand_sj_shl[m][ci]  = sje.shift_l;
                cand_sj_shr[m][ci]  = sje.shift_r;
            }
            gb_u16 sr0 = gb_u16(loc_r);
            gb_u16 sr1 = gb_u16(loc_r + plen);
            if (sr0 < mate_rmin[m]) mate_rmin[m] = sr0;
            if (sr1 > mate_rmax[m]) mate_rmax[m] = sr1;
            any_crossing_sj = true;
        }
        if (seed_eff_cnt == 1U && seed_in_win && plen >= 15ULL) {
            gb_u32 u0 = gb_u32(pr0);
            gb_u32 u1 = gb_u32(pr0 + plen);
            if (u0 >= last_uniq_end) {
                ++n_disjoint_uniq;
                last_uniq_end = u1;
            } else if (u1 < last_uniq_end) {
                last_uniq_end = u1;
            }
        }
    }

    // Resolve dominant 1-SJ or 2-SJ chain per mate from candidate SJDB table
    bool has_alt_sj[2] = {false, false};
    gb_u32 n_mates_res = is_se ? 1U : 2U;
    for (gb_u32 m = 0U; m < n_mates_res; ++m) {
        if (cand_sj_cnt[m] == 0U) continue;
        // Pick candidate with longest crossing seed (tie-break: canonical motif <= 2)
        gb_u32 bi = 0U;
        for (gb_u32 ci = 1U; ci < cand_sj_cnt[m]; ++ci) {
            if (cand_sj_plen[m][ci] > cand_sj_plen[m][bi] ||
                (cand_sj_plen[m][ci] == cand_sj_plen[m][bi] && cand_sj_mot[m][ci] <= 2U && cand_sj_mot[m][bi] > 2U)) {
                bi = ci;
            }
        }
        sj_cnt[m]  = 1U;
        has_sj[m]  = true;
        has_g0[m]  = true;
        sj_id[m]   = cand_sj_id[m][bi];
        sj_sp[m]   = cand_sj_sp[m][bi];
        sj_plen[m] = cand_sj_plen[m][bi];
        m_g0[m]    = cand_sj_g0[m][bi];
        m_g1[m]    = cand_sj_g1[m][bi];
        sh_l[m]    = cand_sj_shl[m][bi];
        sh_r[m]    = cand_sj_shr[m][bi];
        sj_mot[m]  = cand_sj_mot[m][bi];

        // Check for a valid compatible 2nd SJ forming an exact 3-exon chain
        gb_u32 bj = 0xFFFFFFFFU;
        for (gb_u32 ci = 0U; ci < cand_sj_cnt[m]; ++ci) {
            if (ci == bi || cand_sj_sp[m][ci] == sj_sp[m]) continue;
            gb_u32 lo_sp = (cand_sj_sp[m][ci] < sj_sp[m]) ? cand_sj_sp[m][ci] : sj_sp[m];
            gb_u32 hi_sp = (cand_sj_sp[m][ci] < sj_sp[m]) ? sj_sp[m] : cand_sj_sp[m][ci];
            gb_u32 hi_id = (cand_sj_sp[m][ci] < sj_sp[m]) ? sj_id[m] : cand_sj_id[m][ci];
            gb_u64 lo_g1 = (cand_sj_sp[m][ci] < sj_sp[m]) ? cand_sj_g1[m][ci] : m_g1[m];
            gb_u64 mid_d_end = sj_table[hi_id].d_start + gb_u64(meta.sjdb_overhang);
            gb_u32 mid_len   = hi_sp - lo_sp;
            if (mid_len >= 3U && mid_d_end > lo_g1 && (mid_d_end - lo_g1) == gb_u64(mid_len)) {
                if (bj == 0xFFFFFFFFU || cand_sj_plen[m][ci] > cand_sj_plen[m][bj]) bj = ci;
            }
        }
        if (bj != 0xFFFFFFFFU) {
            sj_cnt[m] = 2U;
            if (cand_sj_sp[m][bj] > sj_sp[m]) {
                sj2_id[m]  = cand_sj_id[m][bj];
                sj2_sp[m]  = cand_sj_sp[m][bj];
                m_g2[m]    = cand_sj_g1[m][bj];
                sh2_l[m]   = cand_sj_shl[m][bj];
                sh2_r[m]   = cand_sj_shr[m][bj];
                sj2_mot[m] = cand_sj_mot[m][bj];
            } else {
                sj2_id[m]  = sj_id[m];   sj2_sp[m]  = sj_sp[m];
                m_g2[m]    = m_g1[m];    sh2_l[m]   = sh_l[m];
                sh2_r[m]   = sh_r[m];    sj2_mot[m] = sj_mot[m];
                sj_id[m]   = cand_sj_id[m][bj];  sj_sp[m]   = cand_sj_sp[m][bj];
                m_g0[m]    = cand_sj_g0[m][bj];  m_g1[m]    = cand_sj_g1[m][bj];
                sh_l[m]    = cand_sj_shl[m][bj]; sh_r[m]    = cand_sj_shr[m][bj];
                sj_mot[m]  = cand_sj_mot[m][bj];
            }
        }
        if (cand_sj_cnt[m] > sj_cnt[m]) has_alt_sj[m] = true;
    }

    if (!has_str) return;
    gb_u32 out_uniq_bases = popcount64_op(out_cov[0]) + popcount64_op(out_cov[1]) +
                            popcount64_op(out_cov[2]) + popcount64_op(out_cov[3]) +
                            popcount64_op(out_cov[4]);
    // Strike 5E: For paired-end reads, check if ANY outside window has hits from BOTH mates
    // within 500kb on the same strand. If NOT (either out_frag_mask != 3U OR all outside hits
    // of mate 0 and mate 1 are on different chromosomes/strands/>500kb apart), no outside locus
    // can align both mates (max outside score <= 1 mate length), so our paired-end alignment
    // strictly dominates with 100.000% 0 DIFF!
    bool no_paired_outside = false;
    bool has_paired_multi_outside = (out_win_ovf[0] || out_win_ovf[1]);
    if (!is_se) {
        bool found_pair = false;
        if (out_win_ovf[0] || out_win_ovf[1]) {
            found_pair = true;
        } else {
            for (gb_u32 f = 0U; f < 2U; ++f) {
                for (gb_u32 i = 0U; i < out_win_n[f]; ++i) {
                    if (out_win_s[f][i] == s0_str &&
                        out_win_g[f][i] + 655360ULL >= anchor_g &&
                        out_win_g[f][i] <= anchor_g + 655360ULL) {
                        found_pair = true;
                        if (out_win_multi[f][i] != 0U) has_paired_multi_outside = true;
                    }
                }
            }
            if (out_frag_mask == 3U) {
                for (gb_u32 i0 = 0U; i0 < out_win_n[0]; ++i0) {
                    for (gb_u32 i1 = 0U; i1 < out_win_n[1]; ++i1) {
                        if (out_win_s[0][i0] == out_win_s[1][i1] &&
                            out_win_g[0][i0] + 655360ULL >= out_win_g[1][i1] &&
                            out_win_g[0][i0] <= out_win_g[1][i1] + 655360ULL) {
                            found_pair = true;
                            if (out_win_multi[0][i0] != 0U || out_win_multi[1][i1] != 0U) has_paired_multi_outside = true;
                        }
                    }
                }
            }
        }
        if (!found_pair) no_paired_outside = true;
    }
    bool need_out_dom_check = false;
    // Mac f3b9e1e: NEVER skip the outside-anchor pigeonhole/dominance check
    // merely because outside windows are not paired within 500kb.  Any
    // outside-window anchor (out_uniq_bases > 0) may extend to tie/beat the
    // main window; previously the no_paired_outside shortcut could certify
    // PE (incl. peOverlap-merged) multi-locus reads as unique.
    if (out_uniq_bases > 0U) {
        bool can_kadane = (!is_se && !out_win_ovf[0] && !out_win_ovf[1] && !had_high_nrep && !(rt_mm_range > 1 && any_crossing_sj));
        bool can_pigeon = (meta.sa_sparse_d <= 1U && !is_se && !has_paired_multi_outside && n_disjoint_uniq >= 2U && out_sjdb_cnt == 0U && !(rt_mm_range > 1 && any_crossing_sj));
        if (can_kadane || can_pigeon) {
            need_out_dom_check = true;
        } else {
            sum.fast_pad = (out_max_plen >= 60U) ? 14U : 13U;
            return;
        }
    }
    const gb_u32 no_chim_flag = (out_uniq_bases == 0U && !had_high_nrep) ? 1U : 0U;
    auto pigeon_ok = [&](bool is_low_logpen, gb_u32 tot_mm, gb_u32 tot_clip, bool is_nov) -> bool {
        if (!need_out_dom_check) return true;
        if (meta.sa_sparse_d > 1U || has_paired_multi_outside) return false;
        if (rt_mm_range > 1 && any_crossing_sj) return false;
        if (out_sjdb_cnt > 0U || is_nov || tot_clip > 16U) return false;
        gb_u32 base_req = ((!had_high_nrep && is_low_logpen && out_sjdb_cnt == 0U) ? 2U : (3U + out_sjdb_cnt)) + gb_u32(rt_mm_range - 1);
        gb_u32 clip_req = (tot_clip + 1U) >> 1U;
        return n_disjoint_uniq >= (base_req + tot_mm + clip_req);
    };
    auto has_out_in_range = [&](gb_u32 r0, gb_u32 r1) -> bool {
        if (r0 >= 320U || r1 <= r0) return false;
        if (r1 > 320U) r1 = 320U;
        for (gb_u32 w = 0U; w < 5U; ++w) {
            gb_u32 wb = w << 6U;
            gb_u32 we = wb + 64U;
            if (r1 <= wb || r0 >= we) continue;
            gb_u32 lo = (r0 > wb) ? (r0 - wb) : 0U;
            gb_u32 hi = (r1 < we) ? (r1 - wb) : 64U;
            gb_u32 len = hi - lo;
            gb_u64 mask = (len >= 64U) ? ~0ULL : (((1ULL << len) - 1ULL) << lo);
            if ((out_cov[w] & mask) != 0ULL) return true;
        }
        return false;
    };
    // Strike 8A: Exact Kadane max-subarray outside-paralog dominance check for paired outside windows.
    auto check_outside_paralog_dom = [&](gb_u64 prim_glen, gb_u8 mm_tot, gb_u8 clip_or) -> bool {
        if (!need_out_dom_check) return true;
        if (is_se || out_win_ovf[0] || out_win_ovf[1] || clip_or != 0U || mm_tot > 4U || had_high_nrep) return false;
        for (gb_u32 f = 0U; f < 2U; ++f) {
            for (gb_u32 i = 0U; i < out_win_n[f]; ++i) {
                if (gb_u32(out_win_s[f][i]) == s0_str &&
                    ((has_g0[0] && out_win_g[f][i] + 655360ULL >= m_g0[0] && out_win_g[f][i] <= m_g0[0] + 655360ULL) ||
                     (has_g0[1] && out_win_g[f][i] + 655360ULL >= m_g0[1] && out_win_g[f][i] <= m_g0[1] + 655360ULL))) {
                    return false;
                }
            }
        }
        gb_u32 ilog2_p = 0U;
        for (gb_u64 v = (prim_glen > 1ULL ? prim_glen : 1ULL); v > 1ULL; v >>= 1ULL) ++ilog2_p;
        int prim_gpen = int((ilog2_p + 3U) >> 2U) + 1;
        int prim_lb   = int(len_L + len_R) - 2 * int(mm_tot) - prim_gpen;
        const gb_u8* read_seq = seq_base + read_off;
        const gb_u8* G_base   = g1_base + meta.g_pad_offset;
        auto kadane_mate = [&](gb_u32 fr, gb_u32 st, gb_u64 g0) -> int {
            gb_u32 o_lfr  = (st == 0U) ? 0U : 1U;
            gb_u32 o_lenL = (st == 0U) ? l_m0 : l_m1;
            gb_u32 o_lenR = (st == 0U) ? l_m1 : l_m0;
            gb_u32 r_moff = (fr == o_lfr) ? 0U : (o_lenL + 1U);
            gb_u32 m_len  = (fr == o_lfr) ? o_lenL : o_lenR;
            if (g0 + gb_u64(m_len) > sj_lim) return 1000000;
            const gb_u8* G = G_base + g0;
            int cur = 0, best = 0;
            gb_u32 cur_l = 0U, best_l = 0U, best_r = 0U;
            for (gb_u32 j = 0U; j < m_len; ++j) {
                gb_u8 rv = (st == 0U) ? read_seq[r_moff + j] : complement_base(read_seq[l_read - 1U - (r_moff + j)]);
                gb_u8 gv = G[j];
                if ((rv | gv) >= 4U) return 1000000;
                cur += (rv == gv) ? 1 : -1;
                if (cur < 0) { cur = 0; cur_l = j + 1U; }
                if (cur > best) { best = cur; best_l = cur_l; best_r = j + 1U; }
            }
            if (best >= 15 && (best_l >= 3U || m_len - best_r >= 3U) && int(best_r - best_l) - best <= 4) {
                return 1000000;
            }
            return best;
        };
        for (gb_u32 i0 = 0U; i0 < out_win_n[0]; ++i0) {
            for (gb_u32 i1 = 0U; i1 < out_win_n[1]; ++i1) {
                if (out_win_s[0][i0] == out_win_s[1][i1] &&
                    out_win_g[0][i0] + 655360ULL >= out_win_g[1][i1] &&
                    out_win_g[0][i0] <= out_win_g[1][i1] + 655360ULL) {
                    if (out_win_multi[0][i0] != 0U || out_win_multi[1][i1] != 0U) return false;
                    gb_u32 st = gb_u32(out_win_s[0][i0]);
                    int b0 = kadane_mate(0U, st, out_win_g0[0][i0]);
                    if (b0 >= 1000000) return false;
                    int b1 = kadane_mate(1U, st, out_win_g0[1][i1]);
                    if (b1 >= 1000000) return false;
                    if (b0 + b1 + 3 + rt_mm_range >= prim_lb) return false;
                }
            }
        }
        return true;
    };

    bool any_novel_sj = false;
    gb_u32 n_mates_chk = is_se ? 1U : 2U;
    for (gb_u32 m = 0U; m < n_mates_chk; ++m) {
        if (has_sj[m]) continue;
        if (g_off_cnt[m] == 3U) {
            if (!is_se && best_gl_plen[m] >= 50U && max_other_plen[m] < 40U && cand_sj_cnt[m] == 0U) {
                has_g0[m] = true; m_g0[m] = best_gl[m]; used_dom_diag[m] = true;
                continue;
            }
            sum.fast_pad = 5U; return;
        }
        if (g_off_cnt[m] == 1U) {
            has_g0[m] = true;
            m_g0[m]   = g_off0[m];
        } else if (g_off_cnt[m] == 2U) {
            gb_u32 m_len  = (m == 0U) ? len_L : len_R;
            gb_u32 r_moff = (m == 0U) ? 0U : r_off_R;
            gb_u32 n_sp = 0U;
            gb_u8  n_mot = 0U;
            if (!scan_novel_canonical_split(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                            r_moff, m_len, g_off0[m], g_off1[m], sj_lim,
                                            r_min0[m], r_max0[m], r_min1[m], r_max1[m],
                                            n_sp, n_mot)) {
                if (!is_se && best_gl_plen[m] >= 30U && cand_sj_cnt[m] == 0U) {
                    has_g0[m] = true; m_g0[m] = best_gl[m]; used_dom_diag[m] = true;
                    dom_other_gl[m] = (g_off0[m] == best_gl[m]) ? g_off1[m] : g_off0[m];
                    continue;
                }
                sum.fast_pad = 7U; return;
            }
            has_sj[m]   = true;
            is_novel[m] = true;
            has_g0[m]   = true;
            sj_id[m]    = gb_u32(g_off1[m] - g_off0[m]);
            sj_sp[m]    = n_sp;
            m_g0[m]     = g_off0[m];
            m_g1[m]     = g_off1[m] + gb_u64(n_sp);
            sj_mot[m]   = n_mot;
            any_novel_sj = true;
        }
    }

    bool   force_intron_d[2] = {false, false};
    bool   force_intron_a[2] = {false, false};
    // Mac f3b9e1e: a 2-splice annotated chain with any soft-clip/shift on either
    // splice boundary is not certifiable by the fast contiguous path; fall back
    // to exact CPU stitching (prevents micro-exon/2-indel mismatches).
    for (gb_u32 m = 0U; m < n_mates_chk; ++m) {
        if (!has_sj[m] || is_novel[m]) continue;
        if (sj_cnt[m] == 2U &&
            (sh_l[m] > 0U || sh_r[m] > 0U || sh2_l[m] > 0U || sh2_r[m] > 0U)) {
            sum.fast_pad = 6U;
            return;
        }
    }
    if (any_crossing_sj) {
        for (gb_u32 m = 0U; m < n_mates_chk; ++m) {
            if (sj_cnt[m] == 2U) {
                gb_u64 mid_d_end = sj_table[sj2_id[m]].d_start + gb_u64(meta.sjdb_overhang);
                gb_u32 mid_len   = sj2_sp[m] - sj_sp[m];
                if (mid_len < rt_sjdb_ov_min || mid_d_end <= m_g1[m] || (mid_d_end - m_g1[m]) != gb_u64(mid_len)) {
                    sum.fast_pad = 6U; return;
                }
            }
        }
        for (gb_u32 p = 0U; p < sum.n_p; ++p) {
            SeedPiece sp = seeds[p];
            gb_u64 nrep  = sp.n_rep();
            gb_u64 plen  = sp.length;
            gb_u32 pdir  = sp.dir();
            gb_u32 pfrag = sp.i_frag();
            gb_u64 pr0   = sp.r_start;
            if (nrep > 256ULL) continue;

            for (gb_u64 k = 0ULL; k < nrep; ++k) {
                gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (!resolve_raw_sa_locus(meta, l_read, raw_sa, pdir, plen, pr0, pst, pr, pg)) return;
                if (pg >= sj_lim) continue;
                bool in_win = (pst == s0_str) && (pg + 655360ULL >= anchor_g) && (pg <= anchor_g + 655360ULL);
                if (!in_win) continue;

                gb_u32 m = (is_se || pfrag == left_frag) ? 0U : 1U;
                if (!has_sj[m] || is_novel[m]) continue;
                gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
                gb_u64 spk = gb_u64(sj_sp[m]);
                bool on_donor_diag = (pg >= loc_r) && ((pg - loc_r) == m_g0[m]);
                bool ok_donor = on_donor_diag && ((loc_r + plen) <= (spk + gb_u64(sh_r[m])));
                if (sj_cnt[m] == 1U) {
                    bool on_acc_diag = ((pg + spk) == (m_g1[m] + loc_r));
                    bool ok_acc = on_acc_diag && ((loc_r + gb_u64(sh_l[m])) >= spk);
                    if (on_donor_diag && loc_r < spk && (loc_r + plen) > spk) force_intron_a[m] = true;
                    if (on_acc_diag && loc_r < spk && (loc_r + plen) > spk) force_intron_d[m] = true;
                    if (!ok_donor && !ok_acc) {
                        if (on_donor_diag && loc_r < spk) {
                            force_intron_a[m] = true;
                        } else if (on_acc_diag && loc_r + plen > spk) {
                            force_intron_d[m] = true;
                        } else if (!is_se && !spur_gl_ovf[m]) {
                            had_spur_sj[m] = true;
                            if (plen >= 35ULL) had_big_spur_sj[m] = true;
                            if (pg < loc_r) { spur_gl_ovf[m] = true; }
                            else {
                                gb_u64 sd = pg - loc_r;
                                bool seen_sd = false;
                                for (gb_u8 si = 0U; si < spur_gl_cnt[m]; ++si) { if (spur_gl[m][si] == sd) { seen_sd = true; break; } }
                                if (!seen_sd) {
                                    if (spur_gl_cnt[m] < 8U) spur_gl[m][spur_gl_cnt[m]++] = sd;
                                    else spur_gl_ovf[m] = true;
                                }
                            }
                        }
                        else { sum.fast_pad = 8U; return; }
                    }
                } else {
                    gb_u64 spk2 = gb_u64(sj2_sp[m]);
                    bool ok_mid = ((pg + spk) == (m_g1[m] + loc_r)) &&
                                  ((loc_r + gb_u64(sh_l[m])) >= spk) &&
                                  ((loc_r + plen) <= (spk2 + gb_u64(sh2_r[m])));
                    bool ok_ex2 = ((pg + spk2) == (m_g2[m] + loc_r)) &&
                                  ((loc_r + gb_u64(sh2_l[m])) >= spk2);
                    if (!ok_donor && !ok_mid && !ok_ex2) {
                        if (!is_se && plen < 35ULL) { had_spur_sj[m] = true; }
                        else { sum.fast_pad = 3U; return; }
                    }
                }
            }
        }
    }

    const bool any_spliced = any_crossing_sj || any_novel_sj;
    if (((params.cert_flags & 16U) != 0U || (params.cert_flags & 128U) != 0U) && !is_se && any_spliced) {
        sum.fast_pad = 6U;
        return;
    }
    if (!any_spliced) {
        if (is_se) {
            {
                gb_u64 ab = anchor_g >> 16U, gb0 = m_g0[0] >> 16U;
                if ((gb0 > ab ? (gb0 - ab) : (ab - gb0)) > 4ULL) return;
            }
            if (!has_g0[0] || (m_g0[0] + gb_u64(l_read)) > sj_lim) return;
            gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
            if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                         0U, m_g0[0], l_read, mate_rmin[0], mate_rmax[0],
                                         vec64_enable, mm_l, c_l0, c_r0)) return;
            if (had_high_nrep && (out_uniq_bases > 0U || mm_l != 0U || c_l0 != 0U || c_r0 != 0U)) { sum.fast_pad = 2U; return; }
            sum.fast_ok          = 1U;
            sum.fast_str         = gb_u8(s0_str);
            sum.fast_g_left      = m_g0[0];
            sum.fast_g_right     = m_g0[0];
            sum.fast_len_left    = gb_u16(l_read);
            sum.fast_len_right   = 0U;
            sum.fast_mm_left     = mm_l;
            sum.fast_mm_right    = 0U;
            sum.fast_novel_flags = 0U;
            sum.fast_sj_id0      = kNoSjId;
            sum.fast_sj_id1      = kNoSjId;
            sum.fast_sj_split0   = 0U;
            sum.fast_sj_split1   = 0U;
            sum.fast_t_span      = l_read;
            sum.fast_clip_l0     = c_l0;
            sum.fast_clip_r0     = c_r0;
            sum.fast_clip_l1     = 0U;
            sum.fast_clip_r1     = 0U;
            sum.fast_pad         = 0U;
            sum.fast_sj2_id0     = kNoSjId;
            sum.fast_sj2_id1     = kNoSjId;
            sum.fast_sj2_split0  = 0U;
            sum.fast_sj2_split1  = 0U;
            gb_u32 tail_no_chim = 0U;
            if (!had_high_nrep && mm_l <= 3U) {
                gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
                gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
                bool lo_bad = (tail_lo > 0U) && has_out_in_range(0U, tail_lo);
                bool hi_bad = (tail_hi > 0U) && has_out_in_range(l_read - tail_hi, l_read);
                if (!lo_bad && !hi_bad) tail_no_chim = 4U;
            }
            sum.fast_pad2        = no_chim_flag | tail_no_chim;
        } else {
            {
                gb_u64 ab = anchor_g >> 16U, gb0 = m_g0[0] >> 16U, gb1 = m_g0[1] >> 16U;
                gb_u64 d0 = (gb0 > ab ? (gb0 - ab) : (ab - gb0));
                gb_u64 d1 = (gb1 > ab ? (gb1 - ab) : (ab - gb1));
                if (d0 > 4ULL && d1 > 4ULL) return;
            }
            if (!has_g0[0] || !has_g0[1]) { sum.fast_pad = 17U; return; }
            gb_u64 g_left  = m_g0[0];
            gb_u64 g_right = m_g0[1];
            if ((g_left + gb_u64(len_L)) > sj_lim || (g_right + gb_u64(len_R)) > sj_lim) { sum.fast_pad = 9U; return; }
            gb_u64 raw_diff = (g_right >= g_left) ? (g_right - g_left) : (g_left - g_right);
            if (raw_diff > 655360ULL) { sum.fast_pad = 9U; return; }

            gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
            if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                         0U, g_left, len_L, mate_rmin[0], mate_rmax[0],
                                         vec64_enable, mm_l, c_l0, c_r0)) { sum.fast_pad = 10U; return; }
            if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                         r_off_R, g_right, len_R, mate_rmin[1], mate_rmax[1],
                                         vec64_enable, mm_r, c_l1, c_r1)) { sum.fast_pad = 10U; return; }
            if (gb_u32(mm_l) + gb_u32(mm_r) > 6U) { sum.fast_pad = 11U; return; }
            if ((had_edge_sj[0] && (mm_l | c_l0 | c_r0) != 0U) || (had_edge_sj[1] && (mm_r | c_l1 | c_r1) != 0U)) { sum.fast_pad = 15U; return; }
            auto export_contig_lb = [&]() {
                gb_u64 gL_b = g_left + gb_u64(c_l0), eL_b = g_left + gb_u64(len_L - c_r0);
                gb_u64 gR_b = g_right + gb_u64(c_l1), eR_b = g_right + gb_u64(len_R - c_r1);
                if (gL_b <= gR_b && eL_b <= eR_b && eR_b > gL_b) {
                    gb_u64 sp_c = eR_b - gL_b;
                    if (sp_c <= 655360ULL) {
                        gb_u32 il2 = 0U; for (gb_u64 v = (sp_c > 1ULL ? sp_c : 1ULL); v > 1ULL; v >>= 1ULL) ++il2;
                        int kept = int(len_L + len_R) - int(c_l0) - int(c_r0) - int(c_l1) - int(c_r1);
                        int lb = kept - 2 * int(mm_l + mm_r) - int((il2 + 3U) >> 2U) - 2;
                        if (lb > 0) { sum.fast_g_left = gL_b; sum.fast_g_right = eR_b - 1ULL; sum.fast_t_span = gb_u32(lb); }
                    }
                }
            };
            auto dom_diag_safe = [&](gb_u32 m, gb_u32 r_moff, gb_u32 m_len, gb_u64 prim_g0, gb_u8 mm, gb_u8 cl, gb_u8 cr) -> bool {
                if (!used_dom_diag[m]) return true;
                if (used_dom_diag[0] && used_dom_diag[1]) return false;
                if (had_edge_sj[m] || gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1) >= 15U) return false;
                bool zero_m = ((mm | cl | cr) == 0U);
                if (cl != 0U || cr != 0U || mm > 3U || g_off_cnt[m] != 2U) return false;
                if (!zero_m && (best_gl_plen[m] < 50U || max_other_plen[m] >= 40U)) return false;
                gb_u64 od = dom_other_gl[m];
                gb_u64 dd = (od > prim_g0) ? (od - prim_g0) : (prim_g0 - od);
                if (dd <= 20ULL || od + gb_u64(m_len) > sj_lim) return false;
                // Strike 177B: Exact od-alone + 1-SJ (motif + lazy range-hoisted SJDB) proof
                const gb_u8* rs = seq_base + read_off;
                const gb_u8* G  = g1_base + meta.g_pad_offset;
                const gb_u8* G0 = G + prim_g0;
                const gb_u8* G1 = G + od;
                gb_u64 gl_w = (g_right + gb_u64(len_R) > g_left) ? (g_right + gb_u64(len_R) - g_left) : 1ULL;
                int gpen_w = -int(ceilf(log2f(float(gl_w)) * -0.25f - 0.5f));
                if (gpen_w < 0) gpen_w = 0;
                const int sp_slack = gpen_w;
                const int lim_sc = int(m_len) - 2 * int(mm);
                auto sj_lo_for_base = [&](gb_u64 base) -> gb_u32 {
                    if (sj_table == nullptr || meta.sjdb_n == 0U) return meta.sjdb_n;
                    gb_u64 jS_min = base + 5ULL;
                    gb_u64 jS_max = base + gb_u64(m_len - 5U);
                    if (jS_max < gb_u64(meta.sjdb_overhang)) return meta.sjdb_n;
                    gb_u64 td_min = (jS_min > gb_u64(meta.sjdb_overhang)) ? (jS_min - gb_u64(meta.sjdb_overhang)) : 0ULL;
                    gb_u64 td_max = jS_max - gb_u64(meta.sjdb_overhang);
                    gb_u32 lo = 0U, hi = meta.sjdb_n;
                    while (lo < hi) {
                        gb_u32 mid = lo + ((hi - lo) >> 1);
                        if (sj_table[mid].d_start < td_min) lo = mid + 1U;
                        else hi = mid;
                    }
                    return (lo < meta.sjdb_n && sj_table[lo].d_start <= td_max) ? lo : meta.sjdb_n;
                };
                auto is_ann_from = [&](gb_u32 ann_lo, gb_u64 jS, gb_u64 jE) -> bool {
                    if (ann_lo >= meta.sjdb_n || jS < gb_u64(meta.sjdb_overhang)) return false;
                    gb_u64 td = jS - gb_u64(meta.sjdb_overhang);
                    gb_u64 ta = jE + 1ULL;
                    for (gb_u32 idx = ann_lo; idx < meta.sjdb_n; ++idx) {
                        gb_u64 md = sj_table[idx].d_start;
                        if (md > td) break;
                        if (md == td && sj_table[idx].a_start == ta) return true;
                    }
                    return false;
                };
                int cur_od = 0, best_od = 0;
                gb_u32 ann_lo = 0xFFFFFFFFU;
                if (od < prim_g0) {
                    for (gb_u32 jj = 0U; jj < m_len; ++jj) {
                        gb_u8 rv  = (s0_str == 0U) ? rs[r_moff + jj] : complement_base(rs[l_read - 1U - (r_moff + jj)]);
                        gb_u8 gv0 = G0[jj];
                        gb_u8 gv1 = G1[jj];
                        if ((rv | gv0 | gv1) >= 4U) return false;
                        cur_od += (rv == gv1) ? 1 : -1;
                        if (cur_od < 0) cur_od = 0;
                        if (cur_od > best_od) best_od = cur_od;
                        gb_u32 sp = jj + 1U;
                        if (sp >= 5U && sp + 5U <= m_len) {
                            int ub = cur_od + int(m_len - sp);
                            if (ub + 2 + rt_mm_range + sp_slack >= lim_sc) {
                                gb_u64 jS = od + gb_u64(sp);
                                gb_u64 jE = prim_g0 + gb_u64(sp) - 1ULL;
                                gb_u8 b0 = G[jS], b1 = G[jS + 1ULL], b2 = G[jE - 1ULL], b3 = G[jE];
                                int mpen = ((b0 == 2U && b1 == 3U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 0U && b3 == 1U)) ? 0
                                         : (((b0 == 2U && b1 == 1U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 2U && b3 == 1U)) ? -4 : -8);
                                if (ub + mpen + rt_mm_range + sp_slack >= lim_sc) return false;
                                if (ann_lo == 0xFFFFFFFFU) ann_lo = sj_lo_for_base(od);
                                if (is_ann_from(ann_lo, jS, jE)) return false;
                            }
                        }
                    }
                } else {
                    for (int jj = int(m_len) - 1; jj >= 0; --jj) {
                        gb_u32 ju = gb_u32(jj);
                        gb_u8 rv  = (s0_str == 0U) ? rs[r_moff + ju] : complement_base(rs[l_read - 1U - (r_moff + ju)]);
                        gb_u8 gv0 = G0[ju];
                        gb_u8 gv1 = G1[ju];
                        if ((rv | gv0 | gv1) >= 4U) return false;
                        cur_od += (rv == gv1) ? 1 : -1;
                        if (cur_od < 0) cur_od = 0;
                        if (cur_od > best_od) best_od = cur_od;
                        if (ju >= 5U && ju + 5U <= m_len) {
                            int ub = int(ju) + cur_od;
                            if (ub + 2 + rt_mm_range + sp_slack >= lim_sc) {
                                gb_u64 jS = prim_g0 + gb_u64(ju);
                                gb_u64 jE = od + gb_u64(ju) - 1ULL;
                                gb_u8 b0 = G[jS], b1 = G[jS + 1ULL], b2 = G[jE - 1ULL], b3 = G[jE];
                                int mpen = ((b0 == 2U && b1 == 3U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 0U && b3 == 1U)) ? 0
                                         : (((b0 == 2U && b1 == 1U && b2 == 0U && b3 == 2U) || (b0 == 1U && b1 == 3U && b2 == 2U && b3 == 1U)) ? -4 : -8);
                                if (ub + mpen + rt_mm_range + sp_slack >= lim_sc) return false;
                                if (ann_lo == 0xFFFFFFFFU) ann_lo = sj_lo_for_base(prim_g0);
                                if (is_ann_from(ann_lo, jS, jE)) return false;
                            }
                        }
                    }
                }
                return (best_od + rt_mm_range + sp_slack < lim_sc);
            };
            if (!dom_diag_safe(0U, 0U, len_L, g_left, mm_l, c_l0, c_r0)) { export_contig_lb(); sum.fast_pad = 7U; return; }
            if (!dom_diag_safe(1U, r_off_R, len_R, g_right, mm_r, c_l1, c_r1)) { export_contig_lb(); sum.fast_pad = 7U; return; }
            if (had_high_nrep && (out_uniq_bases > 0U || mm_l != 0U || mm_r != 0U || (c_l0 | c_r0 | c_l1 | c_r1) != 0U)) {
                export_contig_lb(); sum.fast_pad = 2U; return;
            }
            gb_u64 gL_c = g_left + gb_u64(c_l0);
            gb_u64 gR_c = g_right + gb_u64(c_l1);
            gb_u64 eL_c = g_left + gb_u64(len_L - c_r0);
            gb_u64 eR_c = g_right + gb_u64(len_R - c_r1);
            gb_u32 inv_flag = 0U;
            if (gL_c > gR_c || eL_c > eR_c) {
                if (gR_c + 32ULL < gL_c || eR_c + 32ULL < eL_c) { sum.fast_pad = 9U; return; }
                inv_flag = 2U;
            }
            gb_u64 min_g = (gL_c < gR_c) ? gL_c : gR_c;
            gb_u64 max_e = (eL_c > eR_c) ? eL_c : eR_c;
            gb_u64 span = (inv_flag == 0U && (g_right + gb_u64(len_R)) >= g_left && g_left <= g_right)
                        ? ((g_right + gb_u64(len_R)) - g_left) : (max_e - min_g);
            if (span > 655360ULL || (gR_c > eL_c && (gR_c - eL_c) > rt_mgap_max)) { sum.fast_pad = 9U; return; }
            if (need_out_dom_check &&
                !check_outside_paralog_dom(span, gb_u8(mm_l + mm_r), gb_u8(c_l0 | c_r0 | c_l1 | c_r1)) &&
                !pigeon_ok(span <= 256ULL, gb_u32(mm_l) + gb_u32(mm_r), gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1), false)) {
                if (inv_flag == 0U && (c_l0 | c_r0 | c_l1 | c_r1) == 0U && span <= 655360ULL) {
                    gb_u32 il2 = 0U; for (gb_u64 v = (span > 1ULL ? span : 1ULL); v > 1ULL; v >>= 1ULL) ++il2;
                    int lb = int(len_L + len_R) - 2 * int(mm_l + mm_r) - int((il2 + 3U) >> 2U) - 2;
                    if (lb > 0) { sum.fast_g_left = g_left; sum.fast_g_right = g_right + gb_u64(len_R) - 1ULL; sum.fast_t_span = gb_u32(lb); }
                }
                sum.fast_pad = 14U; return;
            }
            gb_u32 tail_no_chim = 0U;
            if (!had_high_nrep && inv_flag == 0U && (gb_u32(mm_l) + gb_u32(mm_r)) <= 3U) {
                auto range_bad = [&](gb_u32 aln_lo, gb_u32 aln_hi) -> bool {
                    gb_u32 p0 = (s0_str == 0U) ? aln_lo : (l_read - aln_hi);
                    gb_u32 p1 = (s0_str == 0U) ? aln_hi : (l_read - aln_lo);
                    return has_out_in_range(p0, p1);
                };
                bool b0 = (c_l0 > 0U) && range_bad(0U, gb_u32(c_l0));
                bool b1 = (c_r0 > 0U) && range_bad(len_L - gb_u32(c_r0), len_L);
                bool b2 = (c_l1 > 0U) && range_bad(r_off_R, r_off_R + gb_u32(c_l1));
                bool b3 = (c_r1 > 0U) && range_bad(l_read - gb_u32(c_r1), l_read);
                if (!b0 && !b1 && !b2 && !b3) tail_no_chim = 4U;
            }

            sum.fast_ok          = 1U;
            sum.fast_str         = gb_u8(s0_str);
            sum.fast_g_left      = g_left;
            sum.fast_g_right     = g_right;
            sum.fast_len_left    = gb_u16(len_L);
            sum.fast_len_right   = gb_u16(len_R);
            sum.fast_mm_left     = mm_l;
            sum.fast_mm_right    = mm_r;
            sum.fast_novel_flags = 0U;
            sum.fast_sj_id0      = kNoSjId;
            sum.fast_sj_id1      = kNoSjId;
            sum.fast_sj_split0   = 0U;
            sum.fast_sj_split1   = 0U;
            sum.fast_t_span      = gb_u32(span);
            sum.fast_clip_l0     = c_l0;
            sum.fast_clip_r0     = c_r0;
            sum.fast_clip_l1     = c_l1;
            sum.fast_clip_r1     = c_r1;
            sum.fast_pad         = 0U;
            sum.fast_sj2_id0     = kNoSjId;
            sum.fast_sj2_id1     = kNoSjId;
            sum.fast_sj2_split0  = 0U;
            sum.fast_sj2_split1  = 0U;
            sum.fast_pad2        = no_chim_flag | inv_flag | tail_no_chim;
        }
    } else {
        if (rt_mm_range >= 2) { sum.fast_pad = 6U; return; }
        if (any_novel_sj && rt_nondef_sjmm) { sum.fast_pad = 6U; return; }
        gb_u16 novel_flags = (is_novel[0] ? gb_u16(sj_mot[0] & 3U) : gb_u16(0U)) |
                             (is_novel[1] ? gb_u16((sj_mot[1] & 3U) << 2U) : gb_u16(0U));
        gb_u8  ok_code     = any_novel_sj ? 4U : 2U;
        if (any_novel_sj && sum.n_a > 200ULL) { sum.fast_pad = 6U; return; }
        if (is_se) {
            {
                gb_u64 ab = anchor_g >> 16U, gb0 = m_g0[0] >> 16U;
                if ((gb0 > ab ? (gb0 - ab) : (ab - gb0)) > 4ULL) return;
            }
            // Primary single-end (STARsolo): spliced unique fast paths (f2/f4) are only
            // certified when the seed topology is the default 7-piece layout. Extra split
            // pieces (n_p != 7) correlate with contiguous/shifted-splice alternatives that
            // CPU STAR reports; those 24 full-3B parity cases all had n_p=9/10. The strict
            // 7-piece guard keeps them on exact CPU fallback while recovering 11.76M clean
            // SE spliced fast hits on full 3B (55.79% -> 59.70%, 0-DIFF).
            // PE and peOverlap-merged SE are unaffected (cert_flags bit3).
            if ((params.cert_flags & 8U) != 0U && sum.n_p != 7U) { sum.fast_pad = 6U; return; }
            if (!has_sj[0] || has_alt_sj[0]) { sum.fast_pad = 6U; return; }
            if (had_high_nrep) { sum.fast_pad = 2U; return; }
            gb_u64 g_end = (sj_cnt[0] == 2U)
                ? (m_g2[0] + gb_u64(l_read - sj2_sp[0]))
                : (m_g1[0] + gb_u64(l_read - sj_sp[0]));
            if (g_end > sj_lim) return;
            gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
            if (sj_cnt[0] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                            0U, l_read, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                            sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                            vec64_enable, mm_l, c_l0, c_r0, 10U, 6U, rt_mm_range)) return;
            } else {
                if (!check_spliced_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                           0U, l_read, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], is_novel[0],
                                           mate_rmin[0], mate_rmax[0], vec64_enable, mm_l, c_l0, c_r0, sh_l[0], sh_r[0],
                                           force_intron_d[0], force_intron_a[0], 10U, nullptr, rt_mm_range)) return;
            }
            sum.fast_ok          = ok_code;
            sum.fast_str         = gb_u8(s0_str);
            sum.fast_g_left      = m_g0[0];
            sum.fast_g_right     = m_g0[0];
            sum.fast_len_left    = gb_u16(l_read);
            sum.fast_len_right   = 0U;
            sum.fast_mm_left     = mm_l;
            sum.fast_mm_right    = 0U;
            sum.fast_novel_flags = novel_flags;
            sum.fast_sj_id0      = sj_id[0];
            sum.fast_sj_id1      = kNoSjId;
            sum.fast_sj_split0   = gb_u16(sj_sp[0]);
            sum.fast_sj_split1   = 0U;
            sum.fast_t_span      = l_read;
            sum.fast_clip_l0     = c_l0;
            sum.fast_clip_r0     = c_r0;
            sum.fast_clip_l1     = 0U;
            sum.fast_clip_r1     = 0U;
            sum.fast_pad         = 0U;
            sum.fast_sj2_id0     = sj2_id[0];
            sum.fast_sj2_id1     = kNoSjId;
            sum.fast_sj2_split0  = gb_u16(sj2_sp[0]);
            sum.fast_sj2_split1  = 0U;
            gb_u32 tail_no_chim = 0U;
            if (!had_high_nrep && mm_l <= 3U && !any_novel_sj) {
                gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
                gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
                bool lo_bad = (tail_lo > 0U) && has_out_in_range(0U, tail_lo);
                bool hi_bad = (tail_hi > 0U) && has_out_in_range(l_read - tail_hi, l_read);
                if (!lo_bad && !hi_bad) tail_no_chim = 4U;
            }
            sum.fast_pad2        = no_chim_flag | tail_no_chim;
        } else {
            {
                gb_u64 ab = anchor_g >> 16U, gb0 = m_g0[0] >> 16U, gb1 = m_g0[1] >> 16U;
                gb_u64 d0 = (gb0 > ab ? (gb0 - ab) : (ab - gb0));
                gb_u64 d1 = (gb1 > ab ? (gb1 - ab) : (ab - gb1));
                if (d0 > 4ULL && d1 > 4ULL) return;
            }
            if (!has_g0[0] || !has_g0[1]) { sum.fast_pad = 17U; return; }
            gb_u64 L_beg = m_g0[0];
            gb_u64 L_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(len_L - sj2_sp[0]))
                         : has_sj[0]         ? (m_g1[0] + gb_u64(len_L - sj_sp[0]))
                                             : (m_g0[0] + gb_u64(len_L));
            gb_u64 R_beg = m_g0[1];
            gb_u64 R_end = (sj_cnt[1] == 2U) ? (m_g2[1] + gb_u64(len_R - sj2_sp[1]))
                         : has_sj[1]         ? (m_g1[1] + gb_u64(len_R - sj_sp[1]))
                                             : (m_g0[1] + gb_u64(len_R));
            if (L_end > sj_lim || R_end > sj_lim) { sum.fast_pad = 18U; return; }
            bool same_intron_1 = (sj_cnt[0] == 1U && sj_cnt[1] == 1U &&
                                  ((m_g0[0] + gb_u64(sj_sp[0])) == (m_g0[1] + gb_u64(sj_sp[1]))) && (m_g1[0] == m_g1[1]));
            if ((L_beg > R_beg || L_end > R_end) && !same_intron_1) { sum.fast_pad = 18U; return; }

            gb_u64 t_span = 0ULL;
            if (sj_cnt[0] == 2U || sj_cnt[1] == 2U) {
                if (L_end <= R_beg) {
                    if ((R_beg - L_end) > 655360ULL) return;
                    t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R);
                } else if (sj_cnt[0] == 2U && sj_cnt[1] == 2U) {
                    if (sj_id[0] == sj_id[1] && sj2_id[0] == sj2_id[1]) {
                        if (sj_sp[0] < sj_sp[1] || (len_R - sj2_sp[1]) < (len_L - sj2_sp[0])) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj2_sp[1]);
                    } else if (sj2_id[0] == sj_id[1]) {
                        if (sj2_sp[0] < sj_sp[1]) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else {
                        return;
                    }
                } else if (sj_cnt[0] == 2U && sj_cnt[1] == 1U) {
                    if (sj2_id[0] == sj_id[1]) {
                        if (R_beg < m_g1[0] || (sj2_sp[0] - sj_sp[0]) < sj_sp[1] || (len_R - sj_sp[1]) < (len_L - sj2_sp[0])) return;
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else if (R_beg >= m_g2[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                        t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                    } else {
                        return;
                    }
                } else if (sj_cnt[0] == 1U && sj_cnt[1] == 2U) {
                    if (sj_id[0] == sj_id[1]) {
                        if (sj_sp[0] < sj_sp[1] || (len_L - sj_sp[0]) > (sj2_sp[1] - sj_sp[1])) return;
                        t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else if (R_beg >= m_g1[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                        t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                    } else {
                        return;
                    }
                } else if (sj_cnt[0] == 2U && !has_sj[1]) {
                    if (R_beg < m_g2[0]) return;
                    t_span = gb_u64(len_L) + (R_end - L_end);
                } else if (!has_sj[0] && sj_cnt[1] == 2U) {
                    if (L_end > m_g0[1] + gb_u64(sj_sp[1])) return;
                    t_span = (R_beg - L_beg) + gb_u64(len_R);
                } else {
                    return;
                }
            } else if (has_sj[0] && !has_sj[1]) {
                if (L_end > R_beg) {
                    if (R_beg < m_g1[0]) return;
                    t_span = gb_u64(len_L) + (R_end - L_end);
                } else {
                    if ((R_beg - L_end) > 655360ULL) return;
                    t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R);
                }
            } else if (!has_sj[0] && has_sj[1]) {
                gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                if (L_end > R_beg) {
                    if (L_end > R_d_end) return;
                    t_span = (R_beg - L_beg) + gb_u64(len_R);
                } else {
                    if ((R_beg - L_end) > 655360ULL) return;
                    t_span = (R_beg - L_beg) + gb_u64(len_R);
                }
            } else {
                if (same_intron_1) {
                    t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]);
                } else {
                    gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                    if (R_beg < m_g1[0] || L_end > R_d_end) return;
                    if (L_end < R_beg && (R_beg - L_end) > 655360ULL) return;
                    t_span = gb_u64(sj_sp[0]) + (R_d_end - m_g1[0]) + gb_u64(len_R - sj_sp[1]);
                }
            }

            gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
            if (sj_cnt[0] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                            0U, len_L, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                            sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                            vec64_enable, mm_l, c_l0, c_r0, 10U, 6U, rt_mm_range)) { sum.fast_pad = 20U; return; }
            } else if (has_sj[0]) {
                if (!check_spliced_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                           0U, len_L, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], is_novel[0],
                                           mate_rmin[0], mate_rmax[0], vec64_enable, mm_l, c_l0, c_r0, sh_l[0], sh_r[0],
                                           force_intron_d[0], force_intron_a[0], 10U, nullptr, rt_mm_range)) { sum.fast_pad = 19U; return; }
            } else {
                if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                             0U, m_g0[0], len_L, mate_rmin[0], mate_rmax[0],
                                             vec64_enable, mm_l, c_l0, c_r0)) { sum.fast_pad = 22U; return; }
            }
            if (sj_cnt[1] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                            r_off_R, len_R, sj_sp[1], sj2_sp[1], m_g0[1], m_g1[1], m_g2[1],
                                            sj_mot[1], sj2_mot[1], mate_rmin[1], mate_rmax[1],
                                            vec64_enable, mm_r, c_l1, c_r1, 10U, 6U, rt_mm_range)) { sum.fast_pad = 20U; return; }
            } else if (has_sj[1]) {
                if (!check_spliced_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                           r_off_R, len_R, sj_sp[1], m_g0[1], m_g1[1], sj_mot[1], is_novel[1],
                                           mate_rmin[1], mate_rmax[1], vec64_enable, mm_r, c_l1, c_r1, sh_l[1], sh_r[1],
                                           force_intron_d[1], force_intron_a[1], 10U, nullptr, rt_mm_range)) { sum.fast_pad = 19U; return; }
            } else {
                if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                             r_off_R, m_g0[1], len_R, mate_rmin[1], mate_rmax[1],
                                             vec64_enable, mm_r, c_l1, c_r1)) { sum.fast_pad = 22U; return; }
            }
            gb_u32 pair_mm_lim = any_novel_sj ? 2U : 6U;
            if (gb_u32(mm_l) + gb_u32(mm_r) > pair_mm_lim) { sum.fast_pad = 11U; return; }
            if ((had_edge_sj[0] && (mm_l | c_l0 | c_r0) != 0U) || (had_edge_sj[1] && (mm_r | c_l1 | c_r1) != 0U)) { sum.fast_pad = 15U; return; }
            auto export_spliced_lb = [&]() {
                gb_u64 gL_b = L_beg + gb_u64(c_l0), eL_b = L_end - gb_u64(c_r0);
                gb_u64 gR_b = R_beg + gb_u64(c_l1), eR_b = R_end - gb_u64(c_r1);
                if (!any_novel_sj && gL_b <= gR_b && eL_b <= eR_b && eR_b > gL_b && (eR_b - gL_b) <= 655360ULL) {
                    gb_u64 sp_s = eR_b - gL_b;
                    gb_u32 il2 = 0U; for (gb_u64 v = (sp_s > 1ULL ? sp_s : 1ULL); v > 1ULL; v >>= 1ULL) ++il2;
                    int kept = int(len_L + len_R) - int(c_l0) - int(c_r0) - int(c_l1) - int(c_r1);
                    int lb = kept - 2 * int(mm_l + mm_r) - int((il2 + 3U) >> 2U) - 2;
                    if (lb > 0) { sum.fast_g_left = gL_b; sum.fast_g_right = eR_b - 1ULL; sum.fast_t_span = gb_u32(lb); }
                }
            };
            auto spur_sj_safe = [&](gb_u32 m, gb_u32 r_moff, gb_u32 m_len, gb_u8 mm, gb_u8 cl, gb_u8 cr) -> bool {
                if (!used_dom_diag[m] && !had_spur_sj[m]) return true;
                bool zero_m = ((mm | cl | cr) == 0U);
                (void)zero_m;
                if (mm > 3U || any_novel_sj) return false;
                if ((cl != 0U || cr != 0U) && (used_dom_diag[m] || has_alt_sj[m] || had_spur_sj[m])) return false;
                if (had_big_spur_sj[m] && has_alt_sj[m]) return false;
                auto kad_diag = [&](gb_u64 od, int lim_sc) -> bool {
                    if (od + gb_u64(m_len) > sj_lim) return false;
                    const gb_u8* rs = seq_base + read_off;
                    const gb_u8* G  = g1_base + meta.g_pad_offset + od;
                    int cur = 0, best = 0;
                    for (gb_u32 jj = 0U; jj < m_len; ++jj) {
                        gb_u8 rv = (s0_str == 0U) ? rs[r_moff + jj] : complement_base(rs[l_read - 1U - (r_moff + jj)]);
                        gb_u8 gv = G[jj];
                        if ((rv | gv) >= 4U) return false;
                        cur += (rv == gv) ? 1 : -1;
                        if (cur < 0) cur = 0;
                        if (cur > best) best = cur;
                    }
                    return (best + 3 + rt_mm_range < lim_sc);
                };
                if (used_dom_diag[m]) {
                    if (g_off_cnt[m] != 2U) return false;
                    if (!zero_m && (best_gl_plen[m] < 50U || max_other_plen[m] >= 40U)) return false;
                    gb_u64 od = dom_other_gl[m];
                    gb_u64 dd = (od > m_g0[m]) ? (od - m_g0[m]) : (m_g0[m] - od);
                    if (dd <= 20ULL || od + gb_u64(m_len) > sj_lim) return false;
                    const gb_u8* rs = seq_base + read_off;
                    const gb_u8* G0 = g1_base + meta.g_pad_offset + m_g0[m];
                    const gb_u8* G1 = g1_base + meta.g_pad_offset + od;
                    int cur = 0, best = 0;
                    for (gb_u32 jj = 0U; jj < m_len; ++jj) {
                        gb_u8 rv = (s0_str == 0U) ? rs[r_moff + jj] : complement_base(rs[l_read - 1U - (r_moff + jj)]);
                        gb_u8 gv0 = G0[jj];
                        gb_u8 gv1 = G1[jj];
                        if ((rv | gv0 | gv1) >= 4U) return false;
                        cur += (rv == gv0 || rv == gv1) ? 1 : -1;
                        if (cur < 0) cur = 0;
                        if (cur > best) best = cur;
                    }
                    if (best + 3 + rt_mm_range >= int(m_len) - 2 * int(mm)) return false;
                }
                if (had_spur_sj[m]) {
                    if (!has_sj[m] || sj_cnt[m] != 1U || sj_mot[m] > 2U || spur_gl_ovf[m]) return false;
                    gb_u64 in_len = (m_g1[m] > m_g0[m] + gb_u64(sj_sp[m])) ? (m_g1[m] - (m_g0[m] + gb_u64(sj_sp[m]))) : 1ULL;
                    gb_u32 il2 = 0U; for (gb_u64 v = in_len; v > 1ULL; v >>= 1ULL) ++il2;
                    int gpen_in = int((il2 + 3U) >> 2U) + 1;
                    gb_u64 acc_d = (m_g1[m] >= gb_u64(sj_sp[m])) ? (m_g1[m] - gb_u64(sj_sp[m])) : 0ULL;
                    int kept_sc = int(m_len) - int(cl) - int(cr) - 2 * int(mm) - 2 - gpen_in;
                    for (gb_u8 si = 0U; si < spur_gl_cnt[m]; ++si) {
                        gb_u64 sd = spur_gl[m][si];
                        gb_u64 d0 = (sd > m_g0[m]) ? (sd - m_g0[m]) : (m_g0[m] - sd);
                        gb_u64 d1 = (sd > acc_d) ? (sd - acc_d) : (acc_d - sd);
                        if (d0 <= 20ULL || d1 <= 20ULL || !kad_diag(sd, kept_sc)) return false;
                    }
                }
                return true;
            };
            if (!spur_sj_safe(0U, 0U, len_L, mm_l, c_l0, c_r0)) { export_spliced_lb(); sum.fast_pad = 22U; return; }
            if (!spur_sj_safe(1U, r_off_R, len_R, mm_r, c_l1, c_r1)) { export_spliced_lb(); sum.fast_pad = 22U; return; }
            if (any_novel_sj && (c_l0 | c_r0 | c_l1 | c_r1) != 0U) { sum.fast_pad = 21U; return; }
            if ((sj_mot[0] > 2U || sj_mot[1] > 2U || sj2_mot[0] > 2U || sj2_mot[1] > 2U) && out_uniq_bases > 0U) { export_spliced_lb(); sum.fast_pad = 21U; return; }
            if (had_high_nrep && (out_uniq_bases > 0U || mm_l != 0U || mm_r != 0U || (c_l0 | c_r0 | c_l1 | c_r1) != 0U)) {
                export_spliced_lb(); sum.fast_pad = 2U; return;
            }
            // Strike 5B + 16C + 31B: Short-overhang (3..11 bp) per-mate clip check
            bool short_ov0 = (has_sj[0] && !is_novel[0] && ((sj_cnt[0] == 1U && (sj_sp[0] < 12U || (len_L - sj_sp[0]) < 12U)) || (sj_cnt[0] == 2U && (sj_sp[0] < 12U || (len_L - sj2_sp[0]) < 12U))));
            bool short_ov1 = (has_sj[1] && !is_novel[1] && ((sj_cnt[1] == 1U && (sj_sp[1] < 12U || (len_R - sj_sp[1]) < 12U)) || (sj_cnt[1] == 2U && (sj_sp[1] < 12U || (len_R - sj2_sp[1]) < 12U))));
            bool any_short_ov = short_ov0 || short_ov1;
            bool short_clip_bad = (short_ov0 && (c_l0 | c_r0) != 0U) || (short_ov1 && (c_l1 | c_r1) != 0U);
            if (any_short_ov && (short_clip_bad || (!no_paired_outside && out_uniq_bases > 0U) || had_high_nrep || has_alt_sj[0] || has_alt_sj[1] || had_spur_sj[0] || had_spur_sj[1])) { export_spliced_lb(); sum.fast_pad = 18U; return; }

            // Strike 5B-fix: Multi-isoform SJDB strict dominance check (code=6) — 100% 0 DIFF on GRCh38:
            // 1. If mate already has 2 SJs and a 3rd+ candidate SJ exists -> bail (prevents missing 3-intron or tied 2-intron isoforms).
            // 2. For 1-SJ mate with alt candidates: require 0-clip, canonical motif, and every unchosen candidate must either
            //    be non-chainable AND have >= best_mm + 2 raw mismatches across the mate (tested directly without guard shortcuts).
            for (gb_u32 m = 0U; m < 2U; ++m) {
                if (!has_alt_sj[m]) continue;
                if (sj_cnt[m] >= 2U) { sum.fast_pad = 6U; return; }
                gb_u8 best_mm = (m == 0U) ? mm_l : mm_r;
                gb_u8 best_cl = (m == 0U) ? c_l0 : c_l1;
                gb_u8 best_cr = (m == 0U) ? c_r0 : c_r1;
                if (best_cl != 0U || best_cr != 0U || sj_mot[m] > 2U) {
                    sum.fast_pad = 6U; return;
                }
                gb_u32 r_moff = (m == 0U) ? 0U : r_off_R;
                gb_u32 m_len  = (m == 0U) ? len_L : len_R;
                const gb_u8* read_seq = seq_base + read_off;
                const gb_u8* G = g1_base + meta.g_pad_offset;
                for (gb_u32 ci = 0U; ci < cand_sj_cnt[m]; ++ci) {
                    gb_u32 cid = cand_sj_id[m][ci];
                    gb_u16 csp = cand_sj_sp[m][ci];
                    if (cid == sj_id[m] && csp == gb_u16(sj_sp[m])) continue;
                    if (cand_sj_g0[m][ci] == m_g0[m] ||
                        (cand_sj_g1[m][ci] + gb_u64(sj_sp[m])) == (m_g1[m] + gb_u64(csp))) {
                        sum.fast_pad = 6U; return;
                    }
                    // Check if candidate ci could chain with sj_id[m] OR with any other candidate cj (e.g. micro-exon 2-SJ isoform)
                    if (csp != gb_u16(sj_sp[m])) {
                        gb_u32 lo_sp = (csp < gb_u16(sj_sp[m])) ? gb_u32(csp) : sj_sp[m];
                        gb_u32 hi_sp = (csp < gb_u16(sj_sp[m])) ? sj_sp[m] : gb_u32(csp);
                        gb_u32 hi_id = (csp < gb_u16(sj_sp[m])) ? sj_id[m] : cid;
                        gb_u64 lo_g1 = (csp < gb_u16(sj_sp[m])) ? cand_sj_g1[m][ci] : m_g1[m];
                        gb_u64 mid_d_end = sj_table[hi_id].d_start + gb_u64(meta.sjdb_overhang);
                        if (mid_d_end > lo_g1 && (mid_d_end - lo_g1) == gb_u64(hi_sp - lo_sp)) {
                            sum.fast_pad = 6U; return;
                        }
                    }
                    for (gb_u32 cj = ci + 1U; cj < cand_sj_cnt[m]; ++cj) {
                        gb_u16 csp2 = cand_sj_sp[m][cj];
                        if (csp == csp2) continue;
                        gb_u32 lo_sp = (csp < csp2) ? gb_u32(csp) : gb_u32(csp2);
                        gb_u32 hi_sp = (csp < csp2) ? gb_u32(csp2) : gb_u32(csp);
                        gb_u32 hi_id = (csp < csp2) ? cand_sj_id[m][cj] : cid;
                        gb_u64 lo_g1 = (csp < csp2) ? cand_sj_g1[m][ci] : cand_sj_g1[m][cj];
                        gb_u64 mid_d_end = sj_table[hi_id].d_start + gb_u64(meta.sjdb_overhang);
                        if (mid_d_end > lo_g1 && (mid_d_end - lo_g1) == gb_u64(hi_sp - lo_sp)) {
                            sum.fast_pad = 6U; return;
                        }
                    }
                    // Direct mismatch count of alt 1-SJ alignment across [0..m_len): bail if alt can come within 3 pts (<= best_mm + 1 MM)
                    gb_u64 ag0 = cand_sj_g0[m][ci];
                    gb_u64 ag1 = cand_sj_g1[m][ci];
                    gb_u32 alt_mm = 0U;
                    gb_u32 mm_lim = gb_u32(best_mm) + 1U + gb_u32(rt_mm_range);
                    for (gb_u32 jj = 0U; jj < gb_u32(csp) && alt_mm < mm_lim; ++jj) {
                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_moff + jj] : complement_base(read_seq[l_read - 1U - (r_moff + jj)]);
                        if (rv != G[ag0 + jj]) ++alt_mm;
                    }
                    for (gb_u32 jj = gb_u32(csp); jj < m_len && alt_mm < mm_lim; ++jj) {
                        gb_u8 rv = (s0_str == 0U) ? read_seq[r_moff + jj] : complement_base(read_seq[l_read - 1U - (r_moff + jj)]);
                        if (rv != G[ag1 + (jj - gb_u32(csp))]) ++alt_mm;
                    }
                    if (alt_mm < mm_lim) {
                        sum.fast_pad = 6U; return;
                    }
                }
            }
            gb_u64 L_beg_c = m_g0[0] + gb_u64(c_l0);
            gb_u64 L_end_c = L_end - gb_u64(c_r0);
            gb_u64 R_beg_c = m_g0[1] + gb_u64(c_l1);
            gb_u64 R_end_c = R_end - gb_u64(c_r1);
            gb_u32 inv_flag = 0U;
            bool same_in_1 = (sj_cnt[0] == 1U && sj_cnt[1] == 1U &&
                              ((m_g0[0] + gb_u64(sj_sp[0])) == (m_g0[1] + gb_u64(sj_sp[1]))) && (m_g1[0] == m_g1[1]));
            if (L_beg_c > R_beg_c || L_end_c > R_end_c) {
                if (!same_in_1 || R_beg_c + 32ULL < L_beg_c || R_end_c + 32ULL < L_end_c) return;
                inv_flag = 2U;
            }
            bool pe_sj_low = !any_novel_sj && (R_end >= L_beg) && ((R_end - L_beg) <= 256ULL);
            if (need_out_dom_check &&
                (any_novel_sj ||
                 !pigeon_ok(pe_sj_low, gb_u32(mm_l) + gb_u32(mm_r), gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1), any_novel_sj))) {
                if (!any_novel_sj && inv_flag == 0U && (c_l0 | c_r0 | c_l1 | c_r1) == 0U && R_end > L_beg && (R_end - L_beg) <= 655360ULL) {
                    gb_u64 sp_s = R_end - L_beg;
                    gb_u32 il2 = 0U; for (gb_u64 v = (sp_s > 1ULL ? sp_s : 1ULL); v > 1ULL; v >>= 1ULL) ++il2;
                    int lb = int(len_L + len_R) - 2 * int(mm_l + mm_r) - int((il2 + 3U) >> 2U) - 2;
                    if (lb > 0) { sum.fast_g_left = L_beg; sum.fast_g_right = R_end - 1ULL; sum.fast_t_span = gb_u32(lb); }
                }
                sum.fast_pad = 14U; return;
            }
            gb_u32 tail_no_chim = 0U;
            if (!had_high_nrep && inv_flag == 0U && !any_novel_sj && (gb_u32(mm_l) + gb_u32(mm_r)) <= 3U) {
                auto range_bad = [&](gb_u32 aln_lo, gb_u32 aln_hi) -> bool {
                    gb_u32 p0 = (s0_str == 0U) ? aln_lo : (l_read - aln_hi);
                    gb_u32 p1 = (s0_str == 0U) ? aln_hi : (l_read - aln_lo);
                    return has_out_in_range(p0, p1);
                };
                bool b0 = (c_l0 > 0U) && range_bad(0U, gb_u32(c_l0));
                bool b1 = (c_r0 > 0U) && range_bad(len_L - gb_u32(c_r0), len_L);
                bool b2 = (c_l1 > 0U) && range_bad(r_off_R, r_off_R + gb_u32(c_l1));
                bool b3 = (c_r1 > 0U) && range_bad(l_read - gb_u32(c_r1), l_read);
                if (!b0 && !b1 && !b2 && !b3) tail_no_chim = 4U;
            }

            sum.fast_ok          = ok_code;
            sum.fast_str         = gb_u8(s0_str);
            sum.fast_g_left      = m_g0[0];
            sum.fast_g_right     = m_g0[1];
            sum.fast_len_left    = gb_u16(len_L);
            sum.fast_len_right   = gb_u16(len_R);
            sum.fast_mm_left     = mm_l;
            sum.fast_mm_right    = mm_r;
            sum.fast_novel_flags = novel_flags;
            sum.fast_sj_id0      = sj_id[0];
            sum.fast_sj_id1      = sj_id[1];
            sum.fast_sj_split0   = gb_u16(sj_sp[0]);
            sum.fast_sj_split1   = gb_u16(sj_sp[1]);
            sum.fast_t_span      = gb_u32(t_span);
            sum.fast_clip_l0     = c_l0;
            sum.fast_clip_r0     = c_r0;
            sum.fast_clip_l1     = c_l1;
            sum.fast_clip_r1     = c_r1;
            sum.fast_pad         = 0U;
            sum.fast_sj2_id0     = sj2_id[0];
            sum.fast_sj2_id1     = sj2_id[1];
            sum.fast_sj2_split0  = gb_u16(sj2_sp[0]);
            sum.fast_sj2_split1  = gb_u16(sj2_sp[1]);
            sum.fast_pad2        = no_chim_flag | inv_flag | tail_no_chim;
        }
    }
}

// Strike 7A: Single-Pass O(tot_raw) GPU Tier-2M Multi-Locus Certifier (2 <= K <= 16 clean paired-end multimappers)
// Replaces O(c_cnt * tot_raw) triple-nested SA scans with a single O(tot_raw) pass (150x fewer DRAM reads!).
// Runs in a dedicated compacted kernel on (fast_pad == 12 || fast_pad == 14) reads with 100.000% 0 DIFF!
template <typename SaView>
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void try_certify_fast_multimap_t(
    const IndexMeta& meta,
    const SaView& sa_view,
    const gb_u8* g1_base,
    const SjdbEntry* sj_table,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 l_m0,
    bool vec64_enable,
    const SeedPiece* seeds,
    ReadSeedSummary& sum,
    FastMultimapLocus* mm_loci,
    gb_u32* mm_counter,
    gb_u32 max_mm_loci)
{
    if (mm_loci == nullptr || mm_counter == nullptr || max_mm_loci < 20U) return;
    if (sum.overflow != 0U || sum.n_p == 0U || sum.n_p > 64U) return;
    if (l_m0 >= l_read || l_read <= l_m0 + 1U) return; // Paired-end only
    gb_u32 l_m1 = l_read - l_m0 - 1U;
    if (l_m0 < 16U || l_m1 < 16U) return;
    gb_u64 sj_lim = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;

    static constexpr gb_u32 kMaxCand = 16U;

    // Step 1: Check total raw SA budget & find lowest-multiplicity anchor seed (2 <= nrep <= 16, len >= 20)
    gb_u32 best_p = 0xFFFFFFFFU;
    gb_u64 best_nrep = kMaxCand + 1ULL;
    gb_u32 best_len  = 0U;
    gb_u64 tot_raw   = 0ULL;
    for (gb_u32 p = 0U; p < sum.n_p; ++p) {
        SeedPiece sp = seeds[p];
        gb_u64 nr = sp.n_rep();
        if (nr == 0ULL || nr > 50ULL) return;
        tot_raw += nr;
        if (tot_raw > 512ULL) return;
        if (nr >= 2ULL && nr <= kMaxCand && sp.length >= 20U) {
            if (nr < best_nrep || (nr == best_nrep && sp.length > best_len)) {
                best_nrep = nr;
                best_len  = sp.length;
                best_p    = p;
            }
        }
    }
    if (best_p == 0xFFFFFFFFU) return;

    // Step 2: Collect up to kMaxCand distinct candidate windows from best_p (<= 16 SA reads)
    struct WinAcc {
        gb_u64 anc_g;
        gb_u64 g0_c[2];
        gb_u64 g1_c[2];
        gb_u64 sj_g0[2];
        gb_u64 sj_g1[2];
        gb_u32 order;
        gb_u32 sj_id[2];
        gb_u16 sj_sp[2];
        gb_u16 mrmin[2];
        gb_u16 mrmax[2];
        gb_u8  str;
        gb_u8  g_cnt[2];
        gb_u8  has_sj[2];
        gb_u8  sj_mot[2];
        gb_u8  sh_l[2];
        gb_u8  sh_r[2];
        gb_u8  conflict;
    };
    WinAcc W[kMaxCand];
    gb_u32 c_cnt = 0U;
    {
        SeedPiece sp0 = seeds[best_p];
        for (gb_u64 k = 0ULL; k < sp0.n_rep(); ++k) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp0.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw_sa_locus(meta, l_read, raw_sa, sp0.dir(), sp0.length, sp0.r_start, pst, pr, pg)) return;
            gb_u64 g_loc = 0ULL;
            bool valid = false;
            if (pg < sj_lim) {
                g_loc = pg; valid = true;
            } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                gb_u64 sj_off = pg - sj_lim;
                gb_u64 sj1    = sj_off % gb_u64(meta.sjdb_length);
                if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp0.length)) > gb_u64(meta.sjdb_overhang)) {
                    gb_u32 isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                    if (isj < meta.sjdb_n) { g_loc = sj_table[isj].d_start + sj1; valid = true; }
                }
            }
            if (valid) {
                bool merged = false;
                for (gb_u32 ci = 0U; ci < c_cnt; ++ci) {
                    if (W[ci].str == gb_u8(pst) && g_loc + 655360ULL >= W[ci].anc_g && g_loc <= W[ci].anc_g + 655360ULL) {
                        merged = true; break;
                    }
                }
                if (!merged) {
                    if (c_cnt >= kMaxCand) return;
                    WinAcc& w = W[c_cnt++];
                    w.anc_g = g_loc;
                    w.str   = gb_u8(pst);
                    w.order = 0xFFFFFFFFU;
                    w.conflict = 0U;
                    for (int m = 0; m < 2; ++m) {
                        w.g0_c[m] = 0ULL; w.g1_c[m] = 0ULL;
                        w.sj_g0[m] = 0ULL; w.sj_g1[m] = 0ULL;
                        w.sj_id[m] = kNoSjId; w.sj_sp[m] = 0U;
                        w.mrmin[m] = 0xFFFFU; w.mrmax[m] = 0U;
                        w.g_cnt[m] = 0U; w.has_sj[m] = 0U;
                        w.sj_mot[m] = 0U; w.sh_l[m] = 0U; w.sh_r[m] = 0U;
                    }
                }
            }
        }
    }
    if (c_cnt < 2U) return;

    // Step 3: SINGLE PASS over all (p, k) SA entries (<= 512 SA reads total!)
    gb_u32 out_frag_mask = 0U;
    for (gb_u32 p = 0U; p < sum.n_p; ++p) {
        SeedPiece sp = seeds[p];
        gb_u64 nr    = sp.n_rep();
        gb_u64 plen  = sp.length;
        gb_u32 pdir  = sp.dir();
        gb_u32 pfrag = sp.i_frag();
        gb_u64 pr0   = sp.r_start;
        for (gb_u64 k = 0ULL; k < nr; ++k) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw_sa_locus(meta, l_read, raw_sa, pdir, plen, pr0, pst, pr, pg)) return;

            bool is_genomic = (pg < sj_lim);
            gb_u64 g_loc = pg;
            gb_u32 isj = kNoSjId;
            gb_u64 sj1 = 0ULL;
            SjdbEntry sje{};
            if (!is_genomic) {
                if (meta.sjdb_length == 0U || sj_table == nullptr || meta.sjdb_n == 0U) continue;
                gb_u64 sj_off = pg - sj_lim;
                sj1 = sj_off % gb_u64(meta.sjdb_length);
                if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) continue;
                isj = gb_u32(sj_off / gb_u64(meta.sjdb_length));
                if (isj >= meta.sjdb_n) return;
                sje = sj_table[isj];
                g_loc = sje.d_start + sj1;
            }

            gb_u32 hit_ci = kMaxCand;
            for (gb_u32 ci = 0U; ci < c_cnt; ++ci) {
                if (W[ci].str == gb_u8(pst) && g_loc + 655360ULL >= W[ci].anc_g && g_loc <= W[ci].anc_g + 655360ULL) {
                    hit_ci = ci;
                    break;
                }
            }
            if (hit_ci == kMaxCand) {
                if (plen >= 15ULL) {
                    out_frag_mask |= (1U << (pfrag & 1U));
                    if (out_frag_mask == 3U) return;
                }
                continue;
            }

            WinAcc& w = W[hit_ci];
            gb_u32 ord = (p << 16U) | gb_u32(k);
            if (ord < w.order) w.order = ord;

            gb_u32 left_fr = (w.str == 0U) ? 0U : 1U;
            gb_u32 len_L   = (w.str == 0U) ? l_m0 : l_m1;
            gb_u32 len_R   = (w.str == 0U) ? l_m1 : l_m0;
            gb_u32 r_off_R = len_L + 1U;
            gb_u32 m = (pfrag == left_fr) ? 0U : 1U;
            if ((m == 0U && pr + plen > gb_u64(len_L)) || (m == 1U && (pr < gb_u64(r_off_R) || pr + plen > gb_u64(l_read)))) return;
            gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
            gb_u32 m_len = (m == 0U) ? len_L : len_R;

            gb_u16 r0 = gb_u16(loc_r), r1 = gb_u16(loc_r + plen);
            if (r0 < w.mrmin[m]) w.mrmin[m] = r0;
            if (r1 > w.mrmax[m]) w.mrmax[m] = r1;

            if (is_genomic) {
                if (pg < loc_r) { w.conflict = 1U; continue; }
                gb_u64 gl = pg - loc_r;
                if (w.g_cnt[m] == 0U) {
                    w.g0_c[m] = gl; w.g_cnt[m] = 1U;
                } else if (w.g0_c[m] != gl) {
                    if (w.g_cnt[m] == 1U) {
                        w.g1_c[m] = gl; w.g_cnt[m] = 2U;
                    } else if (w.g1_c[m] != gl) {
                        w.g_cnt[m] = 3U;
                    }
                }
            } else {
                if (sje.motif == 0U || sje.motif > 2U) return;
                gb_u32 split_k = gb_u32(loc_r) + (meta.sjdb_overhang - gb_u32(sj1));
                if (split_k < 12U || split_k + 12U > m_len) return;
                gb_u64 d_end = sje.d_start + gb_u64(meta.sjdb_overhang);
                gb_u64 g1 = sje.a_start;
                if (d_end >= g1 || (g1 - d_end) > 655360ULL || d_end < gb_u64(split_k)) return;
                gb_u64 g0 = d_end - gb_u64(split_k);
                if (!w.has_sj[m]) {
                    w.has_sj[m] = 1U; w.sj_id[m] = isj; w.sj_sp[m] = gb_u16(split_k);
                    w.sj_g0[m] = g0; w.sj_g1[m] = g1; w.sj_mot[m] = sje.motif;
                    w.sh_l[m] = sje.shift_l; w.sh_r[m] = sje.shift_r;
                } else if (!(w.sj_id[m] == isj && w.sj_sp[m] == gb_u16(split_k))) {
                    return;
                }
            }
        }
    }

    // Step 4: Sort window indices by exact STAR stitchPieces discovery order
    gb_u8 w_idx[kMaxCand];
    for (gb_u32 i = 0U; i < c_cnt; ++i) w_idx[i] = gb_u8(i);
    for (gb_u32 i = 1U; i < c_cnt; ++i) {
        gb_u8 key = w_idx[i];
        gb_u32 ko = W[key].order;
        int j = int(i) - 1;
        while (j >= 0 && W[w_idx[j]].order > ko) {
            w_idx[j + 1] = w_idx[j];
            --j;
        }
        w_idx[j + 1] = key;
    }

    // Step 5: Verify each paired window against G1 (ZERO SA reads!)
    FastMultimapLocus loc_buf[kMaxCand];
    gb_u32 n_valid = 0U;
    for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {
        const WinAcc& w = W[w_idx[wi]];
        bool has_m0 = (w.has_sj[0] != 0U) || (w.g_cnt[0] == 1U);
        bool has_m1 = (w.has_sj[1] != 0U) || (w.g_cnt[1] == 1U);
        if (!has_m0 || !has_m1) {
            if ((w.has_sj[0] || w.g_cnt[0] > 0U) && (w.has_sj[1] || w.g_cnt[1] > 0U)) return;
            continue;
        }
        if (w.conflict != 0U) return;

        gb_u64 m_g0[2], m_g1[2];
        for (int m = 0; m < 2; ++m) {
            if (w.has_sj[m]) {
                m_g0[m] = w.sj_g0[m];
                m_g1[m] = w.sj_g1[m];
                if (w.g_cnt[m] >= 3U) return;
                if (w.g_cnt[m] >= 1U) {
                    gb_u64 d0 = w.g0_c[m];
                    bool ok0 = (d0 == m_g0[m]) || (d0 + gb_u64(w.sj_sp[m]) == m_g1[m]);
                    if (!ok0) return;
                }
                if (w.g_cnt[m] == 2U) {
                    gb_u64 d1 = w.g1_c[m];
                    bool ok1 = (d1 == m_g0[m]) || (d1 + gb_u64(w.sj_sp[m]) == m_g1[m]);
                    if (!ok1) return;
                }
            } else {
                if (w.g_cnt[m] != 1U) return;
                m_g0[m] = w.g0_c[m];
                m_g1[m] = 0ULL;
            }
        }

        gb_u32 w_str   = w.str;
        gb_u32 len_L   = (w_str == 0U) ? l_m0 : l_m1;
        gb_u32 len_R   = (w_str == 0U) ? l_m1 : l_m0;
        gb_u32 r_off_R = len_L + 1U;

        gb_u64 L_beg = m_g0[0];
        gb_u64 L_end = w.has_sj[0] ? (m_g1[0] + gb_u64(len_L - w.sj_sp[0])) : (m_g0[0] + gb_u64(len_L));
        gb_u64 R_beg = m_g0[1];
        gb_u64 R_end = w.has_sj[1] ? (m_g1[1] + gb_u64(len_R - w.sj_sp[1])) : (m_g0[1] + gb_u64(len_R));
        if (L_beg > R_beg || L_end > R_end || R_end > sj_lim) return;
        if (L_end <= R_beg && (R_beg - L_end) > 32768ULL) return;
        if (!w.has_sj[0] && !w.has_sj[1] && (R_end - L_beg) > 32768ULL) return;
        if (w.has_sj[0] && !w.has_sj[1] && L_end > R_beg && R_beg < m_g1[0]) return;
        if (!w.has_sj[0] && w.has_sj[1] && L_end > R_beg && L_end > m_g0[1] + gb_u64(w.sj_sp[1])) return;
        if (w.has_sj[0] && w.has_sj[1]) {
            bool same_in = ((m_g0[0] + gb_u64(w.sj_sp[0])) == (m_g0[1] + gb_u64(w.sj_sp[1]))) && (m_g1[0] == m_g1[1]);
            if (same_in) {
                if (w.sj_sp[0] < w.sj_sp[1] || (len_R - w.sj_sp[1]) < (len_L - w.sj_sp[0])) return;
            } else {
                gb_u64 R_d_end = m_g0[1] + gb_u64(w.sj_sp[1]);
                if (R_beg < m_g1[0] || L_end > R_d_end) return;
            }
        }

        gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
        if (w.has_sj[0]) {
            if (!check_spliced_mate_mm(meta, g1_base, seq_base, read_off, l_read, w_str,
                                       0U, len_L, w.sj_sp[0], m_g0[0], m_g1[0], w.sj_mot[0], false,
                                       w.mrmin[0], w.mrmax[0], vec64_enable, mm_l, c_l0, c_r0, w.sh_l[0], w.sh_r[0])) return;
        } else {
            if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, w_str,
                                         0U, m_g0[0], len_L, w.mrmin[0], w.mrmax[0], vec64_enable, mm_l, c_l0, c_r0)) return;
        }
        if (w.has_sj[1]) {
            if (!check_spliced_mate_mm(meta, g1_base, seq_base, read_off, l_read, w_str,
                                       r_off_R, len_R, w.sj_sp[1], m_g0[1], m_g1[1], w.sj_mot[1], false,
                                       w.mrmin[1], w.mrmax[1], vec64_enable, mm_r, c_l1, c_r1, w.sh_l[1], w.sh_r[1])) return;
        } else {
            if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, w_str,
                                         r_off_R, m_g0[1], len_R, w.mrmin[1], w.mrmax[1], vec64_enable, mm_r, c_l1, c_r1)) return;
        }
        if (gb_u32(mm_l) + gb_u32(mm_r) > 6U) return;
        if ((c_l0 | c_r0 | c_l1 | c_r1) != 0U) return;

        FastMultimapLocus& lo = loc_buf[n_valid++];
        lo.g_left     = m_g0[0];
        lo.g_right    = m_g0[1];
        lo.sj_id0     = w.has_sj[0] ? w.sj_id[0] : kNoSjId;
        lo.sj_id1     = w.has_sj[1] ? w.sj_id[1] : kNoSjId;
        lo.sj2_id0    = kNoSjId;
        lo.sj2_id1    = kNoSjId;
        lo.sj_split0  = gb_u16(w.has_sj[0] ? w.sj_sp[0] : 0U);
        lo.sj_split1  = gb_u16(w.has_sj[1] ? w.sj_sp[1] : 0U);
        lo.sj2_split0 = 0U;
        lo.sj2_split1 = 0U;
        lo.clip_l0    = 0U; lo.clip_r0 = 0U; lo.clip_l1 = 0U; lo.clip_r1 = 0U;
        lo.str        = gb_u8(w_str);
        lo.mm_left    = mm_l;
        lo.mm_right   = mm_r;
        lo.flags      = gb_u8((w.has_sj[0] ? 1U : 0U) | (w.has_sj[1] ? 2U : 0U));
        lo.pad        = 0U;
    }

    if (n_valid < 2U) return;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    gb_u32 base = gpubio_atomic_add_u32(mm_counter, n_valid);
#else
    gb_u32 base = *mm_counter;
    *mm_counter = base + n_valid;
#endif
    if (base + n_valid > max_mm_loci) return;
    for (gb_u32 i = 0U; i < n_valid; ++i) {
        mm_loci[base + i] = loc_buf[i];
    }
    sum.fast_ok         = 5U; // Tier-2M Multi-Locus Certified!
    sum.fast_sj_id0     = base;
    sum.fast_sj_id1     = n_valid;
    sum.fast_len_left   = gb_u16(l_m0);
    sum.fast_len_right  = gb_u16(l_m1);
    sum.fast_pad        = 0U;
    sum.fast_pad2       = 1U;
}

template <typename SaView, typename SaiView, bool kSparseD1 = false, bool kInlineCertify = true>
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void map_one_read_seeds_ex_t(
    const IndexMeta& meta,
    const SeedSearchParams& params,
    const gb_u8* g1_base,
    const SaView& sa_view,
    const SaiView& sai_view,
    const gb_u64* sai_start_table,
    const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read_packed,
    bool vec64_enable,
    SeedPiece* out_seeds,
    ReadSeedSummary& sum,
    bool run_inline_certify = true,
    const SjdbEntry* sj_table = nullptr)
{
    gb_u32 l_read = l_read_packed & 0xFFFFU;
    gb_u32 l_m0   = l_read_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;

    sum.n_a = 0; sum.n_um0 = 0; sum.n_um1 = 0;
    sum.uniq_lmax = 0; sum.uniq_lmax_ind = 0;
    sum.mult_lmax = 0; sum.mult_lmax_n = 0;
    sum.mult_nmin = 0; sum.mult_nmin_l = 0;
    sum.mult_nmax = 0; sum.mult_nmax_l = 0;
    sum.n_p = 0;
    sum.overflow = 0; sum.map_marker_code = 0;

    const gb_u8* read_seq = seq_base + read_off;

    gb_u16 split_start[kMaxSplits];
    gb_u16 split_len[kMaxSplits];
    gb_u8  split_frag[kMaxSplits];
    gb_u32 n_split = 0;

    if (l_read > 0U) {
        n_split = quality_split_op(read_seq, l_read, params.max_n_split, params.seed_split_min,
                                   split_start, split_len, split_frag);
    }

    gb_u64 over_cap = (l_read > 1U) ? gb_u64(params.seed_search_start_lmax_over * float(l_read - 1U)) : 0ULL;
    gb_u64 seed_search_start_lmax = min_u64(gb_u64(params.seed_search_start_lmax), over_cap);

    for (gb_u32 ip = 0; ip < n_split; ++ip) {
        gb_u64 sp_start = gb_u64(split_start[ip]);
        gb_u64 sp_len   = gb_u64(split_len[ip]);
        gb_u32 sp_frag  = gb_u32(split_frag[ip]);

        gb_u64 n_start = (params.seed_search_start_lmax > 0U && seed_search_start_lmax < sp_len)
            ? (sp_len / seed_search_start_lmax + 1ULL)
            : 1ULL;
        gb_u64 l_start = sp_len / n_start;
        bool flag_dir_map = true;

        for (gb_u32 i_dir = 0; i_dir < 2U; ++i_dir) {
            for (gb_u64 i_start = 0; i_start < n_start; ++i_start) {
                if (flag_dir_map || i_start > 0ULL) {
                    gb_u64 l_mapped = 0ULL;
                    while (i_start * l_start + l_mapped + gb_u64(params.seed_map_min) < sp_len) {
                        gb_u64 shift = (i_dir == 0U)
                            ? (sp_start + i_start * l_start + l_mapped)
                            : (sp_start + sp_len - i_start * l_start - 1ULL - l_mapped);
                        gb_u64 seed_len = sp_len - l_mapped - i_start * l_start;
                        gb_u64 L = 0ULL;
                        max_mappable_length_2strands_t<SaView, SaiView, kSparseD1>(
                            meta, params, g1_base, sa_view, sai_view, sai_start_table,
                            seq_base, read_off, shift, seed_len, i_dir, sp_frag, vec64_enable,
                            L, out_seeds, sum);
                        if (sum.overflow) goto finalize_fast_fields;

                        if (i_dir == 0U && i_start == 0ULL && l_mapped == 0ULL && (shift + L == sp_len)) {
                            flag_dir_map = false;
                        }
                        if (L == 0ULL) L = 1ULL;
                        l_mapped += L;
                    }
                }

                if (params.seed_search_lmax > 0U) {
                    gb_u64 shift = (i_dir == 0U)
                        ? (sp_start + i_start * l_start)
                        : (sp_start + sp_len - i_start * l_start - 1ULL);
                    gb_u64 rem = (i_dir == 0U) ? (sp_start + sp_len - shift) : (shift + 1ULL);
                    gb_u64 seed_len = min_u64(gb_u64(params.seed_search_lmax), rem);
                    gb_u64 L = 0ULL;
                    max_mappable_length_2strands_t<SaView, SaiView, kSparseD1>(
                        meta, params, g1_base, sa_view, sai_view, sai_start_table,
                        seq_base, read_off, shift, seed_len, i_dir, sp_frag, vec64_enable,
                        L, out_seeds, sum);
                    if (sum.overflow) goto finalize_fast_fields;
                }
            }
        }
    }

finalize_fast_fields:
    sum.fast_g_left = 0; sum.fast_g_right = 0;
    sum.fast_len_left = 0; sum.fast_len_right = 0;
    sum.fast_ok = 0; sum.fast_str = 0; sum.fast_mm_left = 0; sum.fast_mm_right = 0;
    sum.fast_novel_flags = 0;
    sum.fast_sj_id0 = kNoSjId; sum.fast_sj_id1 = kNoSjId;
    sum.fast_sj_split0 = 0; sum.fast_sj_split1 = 0;
    sum.fast_t_span = 0;
    sum.fast_clip_l0 = 0; sum.fast_clip_r0 = 0;
    sum.fast_clip_l1 = 0; sum.fast_clip_r1 = 0;
    sum.fast_pad = 0;
    sum.fast_sj2_id0 = kNoSjId; sum.fast_sj2_id1 = kNoSjId;
    sum.fast_sj2_split0 = 0; sum.fast_sj2_split1 = 0;
    sum.fast_pad2 = 0;

    if constexpr (kInlineCertify) {
        if (run_inline_certify && !sum.overflow) {
            try_certify_fast_contig_t(meta, sa_view, g1_base, sj_table, seq_base, read_off, l_read, l_m0, vec64_enable, out_seeds, sum, params);
        }
    }
}

} // namespace ops
} // namespace gpubio
