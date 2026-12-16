#ifndef GPUBIO_STAR_MMP_OPS_HPP
#define GPUBIO_STAR_MMP_OPS_HPP
// Dual-target stateless STAR 2.7.11b MMP Seed-Search & Tier-2 Contig+SJDB Operators (v3.1 10x Engine)
// Compiles cleanly as both Metal Shading Language (__METAL_VERSION__) and C++20 host/CPU code.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define GPUBIO_DEV          device
#define GPUBIO_CONST        constant
#define GPUBIO_STATIC_CONST constant constexpr
#define GPUBIO_THREAD       thread
#define GPUBIO_TG           threadgroup
#define GPUBIO_INLINE       inline
#define GPUBIO_NOINLINE     __attribute__((noinline))
typedef uchar   gb_u8;
typedef ushort  gb_u16;
typedef uint    gb_u32;
typedef ulong   gb_u64;
typedef long    gb_i64;
#else
#include <cstdint>
#include <algorithm>
#define GPUBIO_DEV
#define GPUBIO_CONST        const
#define GPUBIO_STATIC_CONST static constexpr
#define GPUBIO_THREAD
#define GPUBIO_TG
#define GPUBIO_INLINE       inline
#define GPUBIO_NOINLINE     inline
typedef uint8_t  gb_u8;
typedef uint16_t gb_u16;
typedef uint32_t gb_u32;
typedef uint64_t gb_u64;
typedef int64_t  gb_i64;
#endif

namespace gpubio {
namespace ops {

#ifdef __METAL_VERSION__
GPUBIO_STATIC_CONST gb_u32 kMaxShards = 8;
GPUBIO_STATIC_CONST gb_u32 kMaxSparseD = 4;
#else
GPUBIO_STATIC_CONST gb_u32 kMaxShards = 16;
GPUBIO_STATIC_CONST gb_u32 kMaxSparseD = 8;
#endif
GPUBIO_STATIC_CONST gb_u32 kMaxSplits = 12;          // Upstream STAR P.maxNsplit == 10
GPUBIO_STATIC_CONST gb_u32 kTgSeedCap = 20;
GPUBIO_STATIC_CONST gb_u32 kMaxPackedNrep = 0x0FFFFFFFU;
GPUBIO_STATIC_CONST gb_u8  kMarkFragSpacerBase = 11;
GPUBIO_STATIC_CONST gb_u32 kNoSjId = 0xFFFFFFFFU;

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
    gb_u32 sai_u64_offset;        // 64-bit word offset inside sai_s0 when SAindex is zero-copy mmap'd from offset 0
    gb_u64 shard_mask;            // (1ULL << shard_shift) - 1
};

// Compact 24-byte annotated splice-junction descriptor for GPU Tier-2 Spliced Verifier
struct SjdbEntry {
    gb_u64 d_start;               // mapGen.sjDstart[isj]
    gb_u64 a_start;               // mapGen.sjAstart[isj]
    gb_u8  motif;                 // mapGen.sjdbMotif[isj] (>0 canonical/semi-canonical)
    gb_u8  shift_l;               // mapGen.sjdbShiftLeft[isj]
    gb_u8  shift_r;               // mapGen.sjdbShiftRight[isj]
    gb_u8  strand;                // mapGen.sjdbStrand[isj]
    gb_u32 pad;
};

struct SeedSearchParams {
    gb_u32 max_n_split;                  // P.maxNsplit (default 10)
    gb_u32 seed_split_min;               // P.seedSplitMin (default 12)
    gb_u32 seed_map_min;                 // P.seedMapMin (default 5)
    gb_u32 seed_search_start_lmax;       // P.seedSearchStartLmax (default 50)
    float  seed_search_start_lmax_over;  // P.seedSearchStartLmaxOverLread (default 1.0)
    gb_u32 seed_search_lmax;             // P.seedSearchLmax (default 0)
    gb_u64 seed_multimap_nmax;           // P.seedMultimapNmax (default 10000)
    gb_u32 max_seeds_per_read;           // GPU fixed slot limit (e.g., 64 or 128)
};

struct SeedSlot16 {
    gb_u64 sa_start;
    gb_u32 nrep_flags;
    gb_u16 r_start;
    gb_u16 length;
};

// Compact 16-byte SeedPiece (128-bit coalesced vector stores, minimal VGPR pressure!)
struct SeedPiece {
    gb_u64 sa_start;
    gb_u32 nrep_flags; // [0..27]: n_rep, [28]: dir, [29..31]: i_frag
    gb_u16 r_start;
    gb_u16 length;

    GPUBIO_INLINE gb_u64 n_rep()  const { return gb_u64(nrep_flags & 0x0FFFFFFFU); }
    GPUBIO_INLINE gb_u64 sa_end() const { return sa_start + n_rep() - 1ULL; }
    GPUBIO_INLINE gb_u8  dir()    const { return gb_u8((nrep_flags >> 28U) & 1U); }
    GPUBIO_INLINE gb_u8  i_frag() const { return gb_u8((nrep_flags >> 29U) & 7U); }
};

GPUBIO_INLINE gb_u32 pack_nrep_flags(gb_u32 n_rep, gb_u32 dir, gb_u32 i_frag) {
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
    gb_u64 fast_g_left;      // Tier-2 left mate exon-0 genomic start
    gb_u64 fast_g_right;     // Tier-2 right mate exon-0 genomic start
    gb_u32 n_p;
    gb_u16 fast_len_left;
    gb_u16 fast_len_right;
    gb_u8  overflow;
    gb_u8  map_marker_code;
    gb_u8  fast_ok;          // 0=none, 1=contiguous, 2=annotated sjdb spliced, 3=merged SE equiv skip, 4=Tier-3 novel GT/AG|CT/AC
    gb_u8  fast_str;         // 0 or 1
    gb_u8  fast_mm_left;
    gb_u8  fast_mm_right;
    gb_u16 fast_novel_flags; // bits[0..1]=left novel motif (0=none/sjdb,1=GT/AG,2=CT/AC), bits[2..3]=right novel motif
    gb_u32 fast_sj_id0;      // Annotated sjdb ID (if novel_mot0==0) or novel intron length Del (if novel_mot0!=0)
    gb_u32 fast_sj_id1;      // Annotated sjdb ID (if novel_mot1==0) or novel intron length Del (if novel_mot1!=0)
    gb_u16 fast_sj_split0;   // Left mate local read offset of splice
    gb_u16 fast_sj_split1;   // Right mate local read offset of splice
    gb_u32 fast_t_span;      // Transcript-space total span of aligned pair
    gb_u8  fast_clip_l0;     // Left mate 5' soft-clip length (alignment orientation)
    gb_u8  fast_clip_r0;     // Left mate 3' soft-clip length
    gb_u8  fast_clip_l1;     // Right mate 5' soft-clip length
    gb_u8  fast_clip_r1;     // Right mate 3' soft-clip length
    gb_u32 fast_pad;
    gb_u32 fast_sj2_id0;     // 2nd annotated sjdb ID on left mate (kNoSjId if <=1 intron)
    gb_u32 fast_sj2_id1;     // 2nd annotated sjdb ID on right mate (kNoSjId if <=1 intron)
    gb_u16 fast_sj2_split0;  // Left mate local read offset of 2nd splice (> fast_sj_split0)
    gb_u16 fast_sj2_split1;  // Right mate local read offset of 2nd splice (> fast_sj_split1)
    gb_u32 fast_pad2;
};

// Minimal 56-byte register-file accumulator for MMP seed search (14 regs vs 42 regs for ReadSeedSummary!)
struct SeedSearchAccum {
    gb_u64 mult_nmin;
    gb_u32 n_a;
    gb_u32 n_um1;
    gb_u32 mult_lmax_n;
    gb_u32 mult_nmax;
    gb_u16 n_um0;
    gb_u16 uniq_lmax;
    gb_u16 mult_lmax;
    gb_u16 mult_nmin_l;
    gb_u16 mult_nmax_l;
    gb_u8  uniq_lmax_ind;
    gb_u8  n_p;
    gb_u8  overflow;
};

GPUBIO_INLINE void init_seed_accum(GPUBIO_THREAD SeedSearchAccum& acc) {
    acc.mult_nmin = 0ULL;
    acc.n_a = 0U; acc.n_um0 = 0U; acc.n_um1 = 0U;
    acc.uniq_lmax = 0U; acc.uniq_lmax_ind = 0U;
    acc.mult_lmax = 0U; acc.mult_lmax_n = 0U;
    acc.mult_nmin_l = 0U; acc.mult_nmax = 0U; acc.mult_nmax_l = 0U;
    acc.n_p = 0U; acc.overflow = 0U;
}

template <typename SumPtr>
GPUBIO_INLINE void load_seed_accum_from_summary(SumPtr sum, GPUBIO_THREAD SeedSearchAccum& acc) {
    acc.mult_nmin     = sum->mult_nmin;
    acc.n_a           = gb_u32(sum->n_a);
    acc.n_um0         = gb_u16(sum->n_um0);
    acc.n_um1         = gb_u32(sum->n_um1);
    acc.uniq_lmax     = gb_u16(sum->uniq_lmax);
    acc.uniq_lmax_ind = gb_u8(sum->uniq_lmax_ind);
    acc.mult_lmax     = gb_u16(sum->mult_lmax);
    acc.mult_lmax_n   = gb_u32(sum->mult_lmax_n);
    acc.mult_nmin_l   = gb_u16(sum->mult_nmin_l);
    acc.mult_nmax     = gb_u32(sum->mult_nmax);
    acc.mult_nmax_l   = gb_u16(sum->mult_nmax_l);
    acc.n_p           = gb_u8(sum->n_p);
    acc.overflow      = gb_u8(sum->overflow);
}

template <typename SumPtr>
GPUBIO_INLINE void write_seed_accum_only(GPUBIO_THREAD const SeedSearchAccum& acc, SumPtr sum) {
    sum->n_a           = gb_u64(acc.n_a);
    sum->n_um0         = gb_u64(acc.n_um0);
    sum->n_um1         = gb_u64(acc.n_um1);
    sum->uniq_lmax     = gb_u64(acc.uniq_lmax);
    sum->uniq_lmax_ind = gb_u64(acc.uniq_lmax_ind);
    sum->mult_lmax     = gb_u64(acc.mult_lmax);
    sum->mult_lmax_n   = gb_u64(acc.mult_lmax_n);
    sum->mult_nmin     = acc.mult_nmin;
    sum->mult_nmin_l   = gb_u64(acc.mult_nmin_l);
    sum->mult_nmax     = gb_u64(acc.mult_nmax);
    sum->mult_nmax_l   = gb_u64(acc.mult_nmax_l);
    sum->n_p           = gb_u32(acc.n_p);
    sum->overflow      = gb_u8(acc.overflow);
}

template <typename SumPtr>
GPUBIO_INLINE void write_seed_accum_full_zero_fast(GPUBIO_THREAD const SeedSearchAccum& acc, SumPtr sum) {
    write_seed_accum_only(acc, sum);
    sum->fast_g_left = 0ULL; sum->fast_g_right = 0ULL;
    sum->fast_len_left = 0U; sum->fast_len_right = 0U;
    sum->map_marker_code = 0U; sum->fast_ok = 0U; sum->fast_str = 0U;
    sum->fast_mm_left = 0U; sum->fast_mm_right = 0U;
    sum->fast_novel_flags = 0U;
    sum->fast_sj_id0 = kNoSjId; sum->fast_sj_id1 = kNoSjId;
    sum->fast_sj_split0 = 0U; sum->fast_sj_split1 = 0U;
    sum->fast_t_span = 0U;
    sum->fast_clip_l0 = 0U; sum->fast_clip_r0 = 0U;
    sum->fast_clip_l1 = 0U; sum->fast_clip_r1 = 0U;
    sum->fast_pad = 0U;
    sum->fast_sj2_id0 = kNoSjId; sum->fast_sj2_id1 = kNoSjId;
    sum->fast_sj2_split0 = 0U; sum->fast_sj2_split1 = 0U;
    sum->fast_pad2 = 0U;
}

template <typename SumPtr>
GPUBIO_INLINE void init_summary_stats_only(SumPtr sum) {
    sum->mult_lmax = 0ULL; sum->mult_lmax_n = 0ULL;
    sum->mult_nmin = 0ULL; sum->mult_nmin_l = 0ULL;
    sum->mult_nmax = 0ULL; sum->mult_nmax_l = 0ULL;
}

template <typename SumPtr>
GPUBIO_INLINE void write_stage_counts_only(gb_u32 acc_p_u0, gb_u32 acc_u1, gb_u32 acc_ul, SumPtr sum) {
    gb_u32 n_um0 = acc_p_u0 >> 16U;
    sum->n_a           = gb_u64(n_um0) + gb_u64(acc_u1);
    sum->n_um0         = gb_u64(n_um0);
    sum->n_um1         = gb_u64(acc_u1);
    sum->uniq_lmax     = gb_u64(acc_ul >> 16U);
    sum->uniq_lmax_ind = gb_u64(acc_ul & 0xFFFFU);
    sum->n_p           = acc_p_u0 & 0xFFU;
    sum->overflow      = gb_u8((acc_p_u0 >> 8U) & 0xFFU);
}

template <typename SumPtr>
GPUBIO_INLINE void write_stage1_sum_zero_fast(gb_u32 acc_p_u0, gb_u32 acc_u1, gb_u32 acc_ul, SumPtr sum) {
    write_stage_counts_only(acc_p_u0, acc_u1, acc_ul, sum);
    sum->fast_g_left = 0ULL; sum->fast_g_right = 0ULL;
    sum->fast_len_left = 0U; sum->fast_len_right = 0U;
    sum->map_marker_code = 0U; sum->fast_ok = 0U; sum->fast_str = 0U;
    sum->fast_mm_left = 0U; sum->fast_mm_right = 0U;
    sum->fast_novel_flags = 0U;
    sum->fast_sj_id0 = kNoSjId; sum->fast_sj_id1 = kNoSjId;
    sum->fast_sj_split0 = 0U; sum->fast_sj_split1 = 0U;
    sum->fast_t_span = 0U;
    sum->fast_clip_l0 = 0U; sum->fast_clip_r0 = 0U;
    sum->fast_clip_l1 = 0U; sum->fast_clip_r1 = 0U;
    sum->fast_pad = 0U;
    sum->fast_sj2_id0 = kNoSjId; sum->fast_sj2_id1 = kNoSjId;
    sum->fast_sj2_split0 = 0U; sum->fast_sj2_split1 = 0U;
    sum->fast_pad2 = 0U;
}

struct ShardedArrayView {
    GPUBIO_DEV const gb_u64* shards[kMaxShards];
};

struct DirectArrayView {
    GPUBIO_DEV const gb_u64* base;
};

GPUBIO_INLINE gb_u64 min_u64(gb_u64 a, gb_u64 b) { return a < b ? a : b; }
GPUBIO_INLINE gb_u32 min_u32(gb_u32 a, gb_u32 b) { return a < b ? a : b; }

GPUBIO_INLINE gb_u64 median_uint2(gb_u64 a, gb_u64 b) {
    return (a >> 1) + (b >> 1) + (((a & 1ULL) + (b & 1ULL)) >> 1);
}

GPUBIO_INLINE gb_u32 median_u32(gb_u32 a, gb_u32 b) {
    return (a >> 1U) + (b >> 1U) + (((a & 1U) + (b & 1U)) >> 1U);
}

GPUBIO_INLINE gb_u8 complement_base(gb_u8 c) {
    return (c < 4) ? gb_u8(3 - c) : c;
}

GPUBIO_INLINE gb_u64 bswap64_op(gb_u64 x) {
#ifdef __METAL_VERSION__
    x = ((x & 0x00FF00FF00FF00FFULL) << 8)  | ((x >> 8)  & 0x00FF00FF00FF00FFULL);
    x = ((x & 0x0000FFFF0000FFFFULL) << 16) | ((x >> 16) & 0x0000FFFF0000FFFFULL);
    return (x << 32) | (x >> 32);
#else
    return __builtin_bswap64(x);
#endif
}

GPUBIO_INLINE gb_u32 ctz64_op(gb_u64 x) {
#ifdef __METAL_VERSION__
    return gb_u32(ctz(x));
#else
    return gb_u32(__builtin_ctzll(x));
#endif
}

GPUBIO_INLINE gb_u32 clz64_op(gb_u64 x) {
#ifdef __METAL_VERSION__
    return gb_u32(clz(x));
#else
    return gb_u32(__builtin_clzll(x));
#endif
}

GPUBIO_INLINE gb_u32 popcount64_op(gb_u64 x) {
#ifdef __METAL_VERSION__
    return gb_u32(popcount(x));
#else
    return gb_u32(__builtin_popcountll(x));
#endif
}

template <typename CovPtr>
GPUBIO_INLINE void mark_bit_range_320(CovPtr cov, gb_u32 r0, gb_u32 r1) {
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

GPUBIO_INLINE gb_u64 load_u64_aligned_funnel(GPUBIO_DEV const gb_u8* aligned_base, gb_u64 byte_off) {
    GPUBIO_DEV const gb_u64* wptr = reinterpret_cast<GPUBIO_DEV const gb_u64*>(aligned_base + (byte_off & ~7ULL));
    gb_u32 shift = gb_u32(byte_off & 7ULL) << 3U;
    gb_u64 lo = wptr[0];
    return (shift == 0U) ? lo : ((lo >> shift) | (wptr[1] << (64U - shift)));
}

// Fast single-buffer bit-unpacking
GPUBIO_INLINE gb_u64 packed_read_any(
    GPUBIO_THREAD const DirectArrayView& arr,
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

GPUBIO_INLINE bool packed_read_sai_pair_if_present(
    GPUBIO_THREAD const DirectArrayView& arr,
    gb_u64 index,
    gb_u32 word_bits,
    gb_u32 /*shard_shift*/,
    gb_u64 /*shard_mask*/,
    gb_u64 absent_mask_c,
    bool has_next,
    GPUBIO_THREAD gb_u64& out0,
    GPUBIO_THREAD gb_u64& out1)
{
    gb_u64 bit_pos = index * gb_u64(word_bits);
    gb_u64 idx0    = bit_pos >> 6U;
    gb_u32 bit_off = gb_u32(bit_pos & 63ULL);
    gb_u64 mask    = (word_bits >= 64U) ? ~0ULL : ((1ULL << word_bits) - 1ULL);
    gb_u64 w0      = arr.base[idx0];
    gb_u32 end0    = bit_off + word_bits;
    gb_u64 w1      = (end0 > 64U) ? arr.base[idx0 + 1ULL] : 0ULL;
    gb_u64 raw0    = (end0 <= 64U) ? (w0 >> bit_off) : ((w0 >> bit_off) | (w1 << (64U - bit_off)));
    out0 = raw0 & mask;
    if ((out0 & absent_mask_c) != 0ULL) return false;
    if (has_next) {
        gb_u64 raw1;
        if (end0 < 64U) {
            gb_u32 end1 = end0 + word_bits;
            raw1 = (end1 <= 64U) ? (w0 >> end0) : ((w0 >> end0) | (arr.base[idx0 + 1ULL] << (64U - end0)));
        } else if (end0 == 64U) {
            raw1 = arr.base[idx0 + 1ULL];
        } else {
            gb_u32 off1 = end0 - 64U;
            gb_u32 end1 = off1 + word_bits;
            raw1 = (end1 <= 64U) ? (w1 >> off1) : ((w1 >> off1) | (arr.base[idx0 + 2ULL] << (64U - off1)));
        }
        out1 = raw1 & mask;
    }
    return true;
}

GPUBIO_INLINE GPUBIO_DEV const gb_u64* select_shard_ptr(
    GPUBIO_THREAD const ShardedArrayView& arr,
    gb_u32 s)
{
#ifdef __METAL_VERSION__
    switch (s) {
        case 0U: return arr.shards[0];
        case 1U: return arr.shards[1];
        case 2U: return arr.shards[2];
        case 3U: return arr.shards[3];
        case 4U: return arr.shards[4];
        case 5U: return arr.shards[5];
        case 6U: return arr.shards[6];
        default: return arr.shards[7];
    }
#else
    return arr.shards[s];
#endif
}

// Operator 1: General sharded bit-unpacking across <=4 GiB shards
GPUBIO_INLINE gb_u64 packed_read_sharded(
    GPUBIO_THREAD const ShardedArrayView& arr,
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
    gb_u64 lo   = select_shard_ptr(arr, s0)[idx0];

    gb_u64 raw64 = lo;
    if (byte_in_w != 0) {
        gb_u64 word1_byte = word0_byte + 8ULL;
        gb_u32 s1   = gb_u32(word1_byte >> shard_shift);
        gb_u64 idx1 = (word1_byte & shard_mask) >> 3;
        gb_u64 hi   = select_shard_ptr(arr, s1)[idx1];
        gb_u32 shift_w = byte_in_w << 3;
        raw64 = (lo >> shift_w) | (hi << (64U - shift_w));
    }

    gb_u64 mask = (word_bits >= 64U) ? ~0ULL : ((1ULL << word_bits) - 1ULL);
    return (raw64 >> bit_in_b) & mask;
}

GPUBIO_INLINE gb_u64 packed_read_any(
    GPUBIO_THREAD const ShardedArrayView& arr,
    gb_u64 index,
    gb_u32 word_bits,
    gb_u32 shard_shift,
    gb_u64 shard_mask)
{
    return packed_read_sharded(arr, index, word_bits, shard_shift, shard_mask);
}

GPUBIO_INLINE bool packed_read_sai_pair_if_present(
    GPUBIO_THREAD const ShardedArrayView& arr,
    gb_u64 index,
    gb_u32 word_bits,
    gb_u32 shard_shift,
    gb_u64 shard_mask,
    gb_u64 absent_mask_c,
    bool has_next,
    GPUBIO_THREAD gb_u64& out0,
    GPUBIO_THREAD gb_u64& out1)
{
    out0 = packed_read_sharded(arr, index, word_bits, shard_shift, shard_mask);
    if ((out0 & absent_mask_c) != 0ULL) return false;
    if (has_next) {
        out1 = packed_read_sharded(arr, index + 1ULL, word_bits, shard_shift, shard_mask);
    }
    return true;
}

// Operator 2: Compact register-friendly port of SequenceFuns.cpp::qualitySplit
GPUBIO_INLINE gb_u32 quality_split_op(
    GPUBIO_DEV const gb_u8* r,
    gb_u32 L,
    gb_u32 max_n_split,
    gb_u32 min_l_split,
    GPUBIO_THREAD gb_u16 split_start[kMaxSplits],
    GPUBIO_THREAD gb_u16 split_len[kMaxSplits],
    GPUBIO_THREAD gb_u8  split_frag[kMaxSplits])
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

// Operator 3: High-occupancy 64-bit vectorized sequence-to-genome comparison (gb_u32 lengths -> minimal VGPRs)
template <int DirMode = 2, int Vec64Mode = 2>
GPUBIO_INLINE gb_u32 compare_seq_to_genome_sa_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 S,
    gb_u32 N,
    gb_u32 L,
    gb_u64 raw_sa,
    bool dirR_rt,
    bool vec64_enable,
    GPUBIO_THREAD bool& comp_res)
{
    const bool dirR = (DirMode == 1) ? true : ((DirMode == 0) ? false : dirR_rt);
    const bool v64  = (Vec64Mode == 1) ? true : ((Vec64Mode == 0) ? false : vec64_enable);
    GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
    bool dirG = (raw_sa >> meta.g_strand_bit) == 0;
    gb_u64 sa_str = raw_sa & meta.g_strand_mask;
    gb_u32 rem = N - L;

    if (dirR && dirG) {
        gb_u32 s_idx = S + L;
        gb_u64 g_idx = meta.g_pad_offset + sa_str + gb_u64(L);
        gb_u32 ii = 0U;
        if (v64) {
            while (ii + 8U <= rem) {
                gb_u64 sw = load_u64_aligned_funnel(seq_base, read_off + gb_u64(s_idx + ii));
                gb_u64 gw = load_u64_aligned_funnel(g1_base, g_idx + gb_u64(ii));
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    gb_u32 k = ctz64_op(diff) >> 3U;
                    gb_u8 sv = gb_u8((sw >> (k << 3U)) & 0xFFULL);
                    gb_u8 gv = gb_u8((gw >> (k << 3U)) & 0xFFULL);
                    comp_res = (sv > gv);
                    return ii + k + L;
                }
                ii += 8U;
            }
        }
        for (; ii < rem; ++ii) {
            gb_u8 sv = read_seq[s_idx + ii];
            gb_u8 gv = g1_base[g_idx + gb_u64(ii)];
            if (sv != gv) {
                comp_res = (sv > gv);
                return ii + L;
            }
        }
        return N;
    } else if (dirR && !dirG) {
        gb_u32 s_idx = S + L;
        gb_i64 g_idx = gb_i64(meta.g_pad_offset + meta.n_genome - 1ULL - sa_str) - gb_i64(L);
        gb_u32 ii = 0U;
        if (v64) {
            while (ii + 8U <= rem && (g_idx - gb_i64(ii)) >= 16) {
                gb_u64 sw_raw = load_u64_aligned_funnel(seq_base, read_off + gb_u64(s_idx + ii));
                gb_u64 sw = sw_raw ^ 0x0303030303030303ULL;
                gb_u64 gw = bswap64_op(load_u64_aligned_funnel(g1_base, gb_u64(g_idx - gb_i64(ii) - 7)));
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    gb_u32 k = ctz64_op(diff) >> 3U;
                    gb_u8 sv = gb_u8((sw >> (k << 3U)) & 0xFFULL);
                    gb_u8 gv = gb_u8((gw >> (k << 3U)) & 0xFFULL);
                    comp_res = !(sv > gv || gv > 3);
                    return ii + k + L;
                }
                ii += 8U;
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
        int s_idx = int(S) - int(L);
        gb_u64 g_idx = meta.g_pad_offset + sa_str + gb_u64(L);
        gb_u32 ii = 0U;
        if (v64) {
            while (ii + 8U <= rem && (s_idx - int(ii)) >= 7) {
                gb_u64 sw_rev = load_u64_aligned_funnel(seq_base, read_off + gb_u64(s_idx - int(ii) - 7));
                gb_u64 sw = bswap64_op(sw_rev) ^ 0x0303030303030303ULL;
                gb_u64 gw = load_u64_aligned_funnel(g1_base, g_idx + gb_u64(ii));
                gb_u64 diff = sw ^ gw;
                if (diff != 0ULL) {
                    gb_u32 k = ctz64_op(diff) >> 3U;
                    gb_u8 sv = gb_u8((sw >> (k << 3U)) & 0xFFULL);
                    gb_u8 gv = gb_u8((gw >> (k << 3U)) & 0xFFULL);
                    comp_res = (sv > gv);
                    return ii + k + L;
                }
                ii += 8U;
            }
        }
        for (; ii < rem; ++ii) {
            gb_u8 sv = complement_base(read_seq[s_idx - int(ii)]);
            gb_u8 gv = g1_base[g_idx + gb_u64(ii)];
            if (sv != gv) {
                comp_res = (sv > gv);
                return ii + L;
            }
        }
        return N;
    } else {
        int s_idx = int(S) - int(L);
        gb_i64 g_idx = gb_i64(meta.g_pad_offset + meta.n_genome - 1ULL - sa_str) - gb_i64(L);
        gb_u32 ii = 0U;
        if (v64) {
            while (ii + 8U <= rem && (s_idx - int(ii)) >= 7 && (g_idx - gb_i64(ii)) >= 16) {
                gb_u64 sw_rev = load_u64_aligned_funnel(seq_base, read_off + gb_u64(s_idx - int(ii) - 7));
                gb_u64 gw_rev = load_u64_aligned_funnel(g1_base, gb_u64(g_idx - gb_i64(ii) - 7));
                gb_u64 diff = sw_rev ^ gw_rev;
                if (diff != 0ULL) {
                    gb_u32 k = clz64_op(diff) >> 3U;
                    gb_u32 sh = (7U - k) << 3U;
                    gb_u8 sv = gb_u8((sw_rev >> sh) & 0xFFULL);
                    gb_u8 gv = gb_u8((gw_rev >> sh) & 0xFFULL);
                    comp_res = !(sv > gv || gv > 3);
                    return ii + k + L;
                }
                ii += 8U;
            }
        }
        for (; ii < rem; ++ii) {
            gb_u8 sv = read_seq[s_idx - int(ii)];
            gb_u8 gv = g1_base[g_idx - gb_i64(ii)];
            if (sv != gv) {
                comp_res = !(sv > gv || gv > 3);
                return ii + L;
            }
        }
        return N;
    }
}

template <int DirMode = 2, int Vec64Mode = 2, typename ArrView>
GPUBIO_INLINE gb_u32 compare_seq_to_genome_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 S,
    gb_u32 N,
    gb_u32 L,
    gb_u64 iSA,
    bool dirR_rt,
    bool vec64_enable,
    GPUBIO_THREAD bool& comp_res)
{
    gb_u64 raw_sa = packed_read_any(sa_view, iSA, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
    return compare_seq_to_genome_sa_t<DirMode, Vec64Mode>(
        meta, g1_base, seq_base, read_off, S, N, L, raw_sa, dirR_rt, vec64_enable, comp_res);
}

template <int DirMode = 2, int Vec64Mode = 2, typename ArrView>
GPUBIO_INLINE gb_u32 find_mult_range_u32_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u64 base_sa,
    gb_u32 d3, gb_u32 L3,
    gb_u32 d1, gb_u32 L1,
    gb_u32 d1a, gb_u32 L1a,
    gb_u32 d1b, gb_u32 L1b,
    bool dirR, gb_u32 S,
    bool vec64_enable,
    GPUBIO_THREAD gb_u32& out_b_lcp)
{
    bool comp_res = false;
    if (L1 < L3) {
        L1b = L1; d1b = d1; d1a = d3;
    } else {
        if (L1a < L1) {
            L1b = L1a; d1b = d1a; d1a = d1;
        }
    }
    while ((d1b < d1a && (d1a - d1b) > 1U) || (d1a < d1b && (d1b - d1a) > 1U)) {
        gb_u32 d1c = median_u32(d1a, d1b);
        gb_u32 L1c = compare_seq_to_genome_t<DirMode, Vec64Mode>(meta, g1_base, sa_view, seq_base, read_off, S, L3, L1b, base_sa + gb_u64(d1c), dirR, vec64_enable, comp_res);
        if (L1c == L3) {
            d1a = d1c;
        } else {
            d1b = d1c;
            L1b = L1c;
        }
    }
    out_b_lcp = ((d1b < d1a && (d1a - d1b) == 1U) || (d1a < d1b && (d1b - d1a) == 1U)) ? L1b : 999U;
    return d1a;
}

template <int NeedLcpMode = 1, int DirMode = 2, int Vec64Mode = 2, typename ArrView>
GPUBIO_INLINE gb_u64 max_mappable_length_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 S, gb_u32 N,
    gb_u64 i1, gb_u64 i2,
    bool dirR,
    bool vec64_enable,
    gb_u32 bucket_outside_lcp,
    GPUBIO_THREAD gb_u32& L,
    GPUBIO_THREAD gb_u64 ind_start_end[2],
    GPUBIO_THREAD gb_u32& out_nbr_lcp,
    bool need_lcp_rt = true)
{
    const bool need_lcp = (NeedLcpMode == 1) ? true : ((NeedLcpMode == 0) ? false : need_lcp_rt);
    const gb_u64 base_sa = i1;
    const gb_u32 d2_orig = gb_u32(i2 - base_sa);
    gb_u32 d1 = 0U;
    gb_u32 d2 = d2_orig;
    bool comp_res = false;
    gb_u64 raw_sa1 = packed_read_any(sa_view, base_sa, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
    gb_u64 raw_sa2 = packed_read_any(sa_view, base_sa + gb_u64(d2), meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
    gb_u16 L1 = gb_u16(compare_seq_to_genome_sa_t<DirMode, Vec64Mode>(meta, g1_base, seq_base, read_off, S, N, L, raw_sa1, dirR, vec64_enable, comp_res));
    gb_u16 L2 = gb_u16(compare_seq_to_genome_sa_t<DirMode, Vec64Mode>(meta, g1_base, seq_base, read_off, S, N, L, raw_sa2, dirR, vec64_enable, comp_res));
    if (L1 == N && L2 == N) {
        L = N;
        ind_start_end[0] = base_sa;
        ind_start_end[1] = base_sa + gb_u64(d2);
        if (need_lcp) out_nbr_lcp = (d2 == 0U) ? bucket_outside_lcp : N;
        return gb_u64(d2) + 1ULL;
    }
    L = min_u32(L1, L2);

    gb_u16 L1a = L1, L1b = L1; gb_u32 d1a = 0U, d1b = 0U;
    gb_u16 L2a = L2, L2b = L2; gb_u32 d2a = d2, d2b = d2;

    gb_u32 d3 = (L2 == N) ? d2 : 0U;
    gb_u16 L3 = (L1 == N || L2 == N) ? gb_u16(N) : L1;
    while (L3 < N && d1 < d2 && (d2 - d1) > 1U) {
        d3 = median_u32(d1, d2);
        L3 = gb_u16(compare_seq_to_genome_t<DirMode, Vec64Mode>(meta, g1_base, sa_view, seq_base, read_off, S, N, L, base_sa + gb_u64(d3), dirR, vec64_enable, comp_res));
        if (L3 == N) break;
        if (comp_res) {
            if (L3 > L1) {
                L1b = L1a; L1a = L1; d1b = d1a; d1a = d1;
            }
            d1 = d3; L1 = L3;
        } else {
            if (L3 > L2) {
                L2b = L2a; L2a = L2; d2b = d2a; d2a = d2;
            }
            d2 = d3; L2 = L3;
        }
        L = min_u32(L1, L2);
    }

    if (L3 < N) {
        if (L1 > L2) {
            d3 = d1; L3 = L1;
        } else {
            d3 = d2; L3 = L2;
        }
    }

    gb_u32 lcp_l = 999U, lcp_r = 999U;
    d1 = find_mult_range_u32_t<DirMode, Vec64Mode>(meta, g1_base, sa_view, seq_base, read_off, base_sa, d3, L3, d1, L1, d1a, L1a, d1b, L1b, dirR, S, vec64_enable, lcp_l);
    d2 = find_mult_range_u32_t<DirMode, Vec64Mode>(meta, g1_base, sa_view, seq_base, read_off, base_sa, d3, L3, d2, L2, d2a, L2a, d2b, L2b, dirR, S, vec64_enable, lcp_r);
    if (need_lcp) {
        if (d1 == 0U) lcp_l = bucket_outside_lcp;
        if (d2 == d2_orig) lcp_r = bucket_outside_lcp;
        out_nbr_lcp = (lcp_l > lcp_r) ? lcp_l : lcp_r;
    }

    L = L3;
    ind_start_end[0] = base_sa + gb_u64(d1);
    ind_start_end[1] = base_sa + gb_u64(d2);
    return gb_u64(d2 - d1) + 1ULL;
}

GPUBIO_INLINE void store_aligns_direct_t(
    GPUBIO_CONST SeedSearchParams& params,
    gb_u32 i_dir,
    gb_u32 shift,
    gb_u64 n_rep,
    gb_u32 L,
    gb_u64 sa_start,
    gb_u32 i_frag,
    GPUBIO_DEV SeedPiece* out_seeds,
    GPUBIO_DEV ReadSeedSummary* out_sum,
    GPUBIO_THREAD gb_u32& acc_p_u0,
    GPUBIO_THREAD gb_u32& acc_u1,
    GPUBIO_THREAD gb_u32& acc_ul)
{
    if (n_rep > params.seed_multimap_nmax) {
        gb_u64 mn = out_sum->mult_nmin;
        if (n_rep < mn || mn == 0ULL) {
            out_sum->mult_nmin   = n_rep;
            out_sum->mult_nmin_l = gb_u64(L);
        }
        return;
    }
    if (n_rep > gb_u64(kMaxPackedNrep) || i_frag > 7U) {
        acc_p_u0 |= (1U << 8U);
        return;
    }
    gb_u32 n_rep32 = gb_u32(n_rep);
    if (n_rep32 == 1U) acc_p_u0 += (1U << 16U);
    else               acc_u1   += n_rep32;

    gb_u32 n_p = acc_p_u0 & 0xFFU;
    gb_u32 r_start = (i_dir == 0U) ? shift : (shift + 1U - L);
    int iP = int(n_p);
    if (n_p > 0U && gb_u32(out_seeds[n_p - 1U].r_start) < r_start) {
        if (n_p + 1U > params.max_seeds_per_read) {
            acc_p_u0 |= (1U << 8U);
            return;
        }
    } else {
        iP = int(n_p) - 1;
        for (; iP >= 0; --iP) {
            gb_u32 cur_r = gb_u32(out_seeds[iP].r_start);
            gb_u32 cur_l = gb_u32(out_seeds[iP].length);
            if (cur_r <= r_start) {
                if (cur_r == r_start && cur_l < L) continue;
                if (cur_r == r_start && cur_l == L) return;
                break;
            }
        }
        iP = iP + 1;
        if (n_p + 1U > params.max_seeds_per_read) {
            acc_p_u0 |= (1U << 8U);
            return;
        }
        for (int ii = int(n_p) - 1; ii >= iP; --ii) {
            out_seeds[ii + 1] = out_seeds[ii];
        }
    }
    SeedPiece sp;
    sp.sa_start   = sa_start;
    sp.nrep_flags = pack_nrep_flags(n_rep32, i_dir, i_frag);
    sp.r_start    = gb_u16(r_start);
    sp.length     = gb_u16(L);
    out_seeds[iP] = sp;
    acc_p_u0 += 1U;

    if (n_rep32 == 1U) {
        if (L > (acc_ul >> 16U)) {
            acc_ul = (L << 16U) | (n_p & 0xFFFFU);
        }
    } else {
        gb_u64 mn = out_sum->mult_nmin;
        if (n_rep < mn || mn == 0ULL) {
            out_sum->mult_nmin   = n_rep;
            out_sum->mult_nmin_l = gb_u64(L);
        }
        if (gb_u64(L) > out_sum->mult_lmax) {
            out_sum->mult_lmax   = gb_u64(L);
            out_sum->mult_lmax_n = gb_u64(n_rep32);
        }
        if (gb_u64(n_rep32) > out_sum->mult_nmax) {
            out_sum->mult_nmax   = gb_u64(n_rep32);
            out_sum->mult_nmax_l = gb_u64(L);
        }
    }
}

GPUBIO_INLINE void store_aligns_t(
    GPUBIO_CONST SeedSearchParams& params,
    gb_u32 i_dir,
    gb_u32 shift,
    gb_u64 n_rep,
    gb_u32 L,
    gb_u64 sa_start,
    gb_u32 i_frag,
    GPUBIO_TG SeedSlot16* tg_slots,
    GPUBIO_THREAD bool& tg_spilled,
    GPUBIO_DEV SeedPiece* out_seeds,
    GPUBIO_THREAD SeedSearchAccum& sum)
{
    if (n_rep > params.seed_multimap_nmax) {
        if (n_rep < sum.mult_nmin || sum.mult_nmin == 0ULL) {
            sum.mult_nmin   = n_rep;
            sum.mult_nmin_l = L;
        }
        return;
    }
    if (n_rep > gb_u64(kMaxPackedNrep) || i_frag > 7U) {
        sum.overflow = 1U;
        return;
    }

    gb_u32 n_rep32 = gb_u32(n_rep);
    if (n_rep32 == 1U) sum.n_um0 += n_rep32;
    else               sum.n_um1 += n_rep32;
    sum.n_a += n_rep32;

    gb_u32 r_start = (i_dir == 0U) ? shift : (shift + 1U - L);

    if (tg_slots != nullptr && !tg_spilled) {
        int iP = int(sum.n_p) - 1;
        for (; iP >= 0; --iP) {
            gb_u32 cur_r = gb_u32(tg_slots[iP].r_start);
            gb_u32 cur_l = gb_u32(tg_slots[iP].length);
            if (cur_r <= r_start) {
                if (cur_r == r_start && cur_l < L) continue;
                if (cur_r == r_start && cur_l == L) return;
                break;
            }
        }
        iP = iP + 1;
        if (sum.n_p + 1U > params.max_seeds_per_read) {
            sum.overflow = 1U;
            return;
        }
        if (sum.n_p < kTgSeedCap) {
            for (int ii = int(sum.n_p) - 1; ii >= iP; --ii) {
                tg_slots[ii + 1] = tg_slots[ii];
            }
            SeedSlot16 sl;
            sl.sa_start   = sa_start;
            sl.nrep_flags = pack_nrep_flags(n_rep32, i_dir, i_frag);
            sl.r_start    = gb_u16(r_start);
            sl.length     = gb_u16(L);
            tg_slots[iP]  = sl;
            sum.n_p++;
        } else {
            for (gb_u32 k = 0; k < sum.n_p; ++k) {
                SeedPiece sp;
                sp.sa_start   = tg_slots[k].sa_start;
                sp.nrep_flags = tg_slots[k].nrep_flags;
                sp.r_start    = tg_slots[k].r_start;
                sp.length     = tg_slots[k].length;
                out_seeds[k]  = sp;
            }
            tg_spilled = true;
            for (int ii = int(sum.n_p) - 1; ii >= iP; --ii) {
                out_seeds[ii + 1] = out_seeds[ii];
            }
            SeedPiece sp;
            sp.sa_start   = sa_start;
            sp.nrep_flags = pack_nrep_flags(n_rep32, i_dir, i_frag);
            sp.r_start    = gb_u16(r_start);
            sp.length     = gb_u16(L);
            out_seeds[iP] = sp;
            sum.n_p++;
        }
    } else {
        int iP = int(sum.n_p) - 1;
        for (; iP >= 0; --iP) {
            gb_u32 cur_r = gb_u32(out_seeds[iP].r_start);
            gb_u32 cur_l = gb_u32(out_seeds[iP].length);
            if (cur_r <= r_start) {
                if (cur_r == r_start && cur_l < L) continue;
                if (cur_r == r_start && cur_l == L) return;
                break;
            }
        }
        iP = iP + 1;
        if (sum.n_p + 1U > params.max_seeds_per_read) {
            sum.overflow = 1U;
            return;
        }
        for (int ii = int(sum.n_p) - 1; ii >= iP; --ii) {
            out_seeds[ii + 1] = out_seeds[ii];
        }
        SeedPiece sp;
        sp.sa_start   = sa_start;
        sp.nrep_flags = pack_nrep_flags(n_rep32, i_dir, i_frag);
        sp.r_start    = gb_u16(r_start);
        sp.length     = gb_u16(L);
        out_seeds[iP] = sp;
        sum.n_p++;
    }

    if (n_rep32 == 1U) {
        if (L > sum.uniq_lmax) {
            sum.uniq_lmax     = L;
            sum.uniq_lmax_ind = sum.n_p - 1U;
        }
    } else {
        if (n_rep < sum.mult_nmin || sum.mult_nmin == 0ULL) {
            sum.mult_nmin   = n_rep;
            sum.mult_nmin_l = L;
        }
        if (L > sum.mult_lmax) {
            sum.mult_lmax   = L;
            sum.mult_lmax_n = n_rep32;
        }
        if (n_rep32 > sum.mult_nmax) {
            sum.mult_nmax   = n_rep32;
            sum.mult_nmax_l = L;
        }
    }
}

template <int NeedLcpMode = 1, int DirMode = 2, int Vec64Mode = 2, typename ArrView>
GPUBIO_INLINE void eval_one_offset_probe_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_THREAD const ArrView& sai_view,
    GPUBIO_CONST gb_u64* sai_start_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 piece_start,
    gb_u32 piece_len,
    bool dirR_rt,
    bool vec64_enable,
    GPUBIO_THREAD gb_u64& out_n_rep,
    GPUBIO_THREAD gb_u32& out_max_l,
    GPUBIO_THREAD gb_u64 out_ind_se[2],
    GPUBIO_THREAD gb_u32& out_nbr_lcp,
    bool known_full_match = false,
    bool need_lcp_rt = true)
{
    const bool need_lcp = (NeedLcpMode == 1) ? true : ((NeedLcpMode == 0) ? false : need_lcp_rt);
    const bool dirR = (DirMode == 1) ? true : ((DirMode == 0) ? false : dirR_rt);
    GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
    gb_u32 l_max = min_u32(meta.sa_index_n_bases, piece_len);
    gb_u64 ind1  = 0;

    auto pack8_2bit_hi = [](gb_u64 x) -> gb_u32 {
        x = (x | (x >> 6U)) & 0x000F000F000F000FULL;
        x = (x | (x >> 12U)) & 0x000000FF000000FFULL;
        return gb_u32((x | (x >> 24U)) & 0xFFFFULL);
    };
    if (l_max == 14U) {
        if (dirR) {
            gb_u64 w0 = bswap64_op(load_u64_aligned_funnel(seq_base, read_off + gb_u64(piece_start)));
            gb_u64 w1 = bswap64_op(load_u64_aligned_funnel(seq_base, read_off + gb_u64(piece_start + 6U)));
            ind1 = (gb_u64(pack8_2bit_hi(w0)) << 12ULL) | gb_u64(pack8_2bit_hi(w1) & 0xFFFU);
        } else {
            gb_u64 w0 = load_u64_aligned_funnel(seq_base, read_off + gb_u64(piece_start - 7U)) ^ 0x0303030303030303ULL;
            gb_u64 w1 = load_u64_aligned_funnel(seq_base, read_off + gb_u64(piece_start - 13U)) ^ 0x0303030303030303ULL;
            ind1 = (gb_u64(pack8_2bit_hi(w0)) << 12ULL) | gb_u64(pack8_2bit_hi(w1) & 0xFFFU);
        }
    } else if (dirR) {
        for (gb_u32 ii = 0U; ii < l_max; ++ii) {
            ind1 = (ind1 << 2ULL) + gb_u64(read_seq[piece_start + ii]);
        }
    } else {
        for (gb_u32 ii = 0U; ii < l_max; ++ii) {
            ind1 = (ind1 << 2ULL) + gb_u64(3U - gb_u32(read_seq[piece_start - ii]));
        }
    }

    gb_u32 l_ind = l_max;
    gb_u64 iSA1  = 0ULL;
    gb_u64 iSA2  = meta.n_sa - 1ULL;
    bool   iSA2_good = false;

    while (l_ind > 0U) {
        gb_u64 sai_idx  = sai_start_table[l_ind - 1U] + ind1;
        bool   has_next = (sai_idx + 1ULL < sai_start_table[l_ind]);
        gb_u64 raw2     = 0ULL;
        if (packed_read_sai_pair_if_present(sai_view, sai_idx, meta.sai_word_bits, meta.shard_shift, meta.shard_mask,
                                            meta.sai_mark_absent_mask_c, has_next, iSA1, raw2)) {
            if (has_next) {
                gb_u64 cand_end = raw2 & meta.sai_mark_n_mask & (~meta.sai_mark_absent_mask_c);
                if ((raw2 & meta.sai_mark_absent_mask_c) == 0ULL ||
                    (cand_end > (iSA1 & meta.sai_mark_n_mask) && cand_end <= meta.n_sa)) {
                    iSA2 = cand_end - 1ULL;
                    iSA2_good = true;
                }
            }
            break;
        }
        --l_ind;
        ind1 >>= 2ULL;
    }
    if (l_ind == 0U) {
        out_ind_se[0] = 0ULL; out_ind_se[1] = 0ULL;
        out_n_rep = 0ULL; out_max_l = 0U;
        if (need_lcp) out_nbr_lcp = 999U;
        return;
    }

    bool iSA1_no_n = ((iSA1 & meta.sai_mark_n_mask_c) == 0ULL);
    gb_u32 bucket_out_lcp = (need_lcp && iSA1_no_n && iSA2_good && l_ind == meta.sa_index_n_bases) ? (l_ind - 1U) : 999U;
    if (l_ind < meta.sa_index_n_bases && iSA1_no_n && iSA2_good) {
        out_ind_se[0] = iSA1;
        out_ind_se[1] = iSA2;
        out_n_rep     = iSA2 - iSA1 + 1ULL;
        out_max_l     = l_ind;
        if (need_lcp) out_nbr_lcp = 999U;
    } else if (iSA1 == iSA2 && iSA1_no_n && iSA2_good) {
        out_ind_se[0] = out_ind_se[1] = iSA1;
        out_n_rep     = 1ULL;
        if (known_full_match) {
            out_max_l = piece_len;
        } else {
            bool comp_res = false;
            out_max_l = compare_seq_to_genome_t<DirMode, Vec64Mode>(meta, g1_base, sa_view, seq_base, read_off, piece_start, piece_len,
                                                l_ind, iSA1, dirR, vec64_enable, comp_res);
        }
        if (need_lcp) out_nbr_lcp = bucket_out_lcp;
    } else {
        out_max_l = (iSA2_good && iSA1_no_n) ? l_ind : 0U;
        out_n_rep = max_mappable_length_t<NeedLcpMode, DirMode, Vec64Mode>(meta, g1_base, sa_view, seq_base, read_off, piece_start, piece_len,
                                                   iSA1 & meta.sai_mark_n_mask, iSA2, dirR, vec64_enable, bucket_out_lcp,
                                                   out_max_l, out_ind_se, out_nbr_lcp, need_lcp);
    }
}

template <typename ArrView>
GPUBIO_INLINE gb_u64 max_mappable_length_2strands_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_CONST SeedSearchParams& params,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_THREAD const ArrView& sai_view,
    GPUBIO_CONST gb_u64* sai_start_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 piece_start_in,
    gb_u32 piece_len_in,
    gb_u32 i_dir,
    gb_u32 i_frag,
    bool vec64_enable,
    GPUBIO_THREAD gb_u32& max_l_best,
    GPUBIO_TG SeedSlot16* tg_slots,
    GPUBIO_THREAD bool& tg_spilled,
    GPUBIO_DEV SeedPiece* out_seeds,
    GPUBIO_THREAD SeedSearchAccum& sum,
    GPUBIO_THREAD gb_u32* out_nbr_lcp_ptr = nullptr,
    GPUBIO_THREAD gb_u64* out_sa0_ptr = nullptr)
{
    bool dirR = (i_dir == 0U);

    // Zero-stack-array fast path for standard sparseD == 1 indices
    if (meta.sa_sparse_d <= 1U) {
        if (piece_len_in == 0U) { max_l_best = 0U; return 0ULL; }
        gb_u64 n_rep = 0ULL;
        gb_u32 max_l = 0U, nbr_lcp = 999U;
        gb_u64 ind_se[2] = {0ULL, 0ULL};
        eval_one_offset_probe_t(meta, g1_base, sa_view, sai_view, sai_start_table,
                                seq_base, read_off, piece_start_in, piece_len_in, dirR, vec64_enable,
                                n_rep, max_l, ind_se, nbr_lcp);
        max_l_best = max_l;
        if (out_nbr_lcp_ptr != nullptr) *out_nbr_lcp_ptr = nbr_lcp;
        if (out_sa0_ptr != nullptr) *out_sa0_ptr = ind_se[0];
        store_aligns_t(params, i_dir, piece_start_in, n_rep, max_l,
                       ind_se[0], i_frag, tg_slots, tg_spilled, out_seeds, sum);
        return n_rep;
    }

    gb_u64 n_rep_all[kMaxSparseD];
    gb_u64 ind_se_all[kMaxSparseD][2];
    gb_u32 max_l_all[kMaxSparseD];

    max_l_best = 0U;
    gb_u32 dist_lim = min_u32(piece_len_in, meta.sa_sparse_d);
    if (dist_lim > kMaxSparseD) dist_lim = kMaxSparseD;

    gb_u64 n_rep = 0ULL;
    for (gb_u32 i_dist = 0U; i_dist < dist_lim; ++i_dist) {
        gb_u32 piece_start = dirR ? (piece_start_in + i_dist) : (piece_start_in - i_dist);
        gb_u32 piece_len   = piece_len_in - i_dist;
        gb_u32 max_l = 0U, nbr_lcp = 999U;
        gb_u64 ind_se[2] = {0ULL, 0ULL};
        eval_one_offset_probe_t(meta, g1_base, sa_view, sai_view, sai_start_table,
                                seq_base, read_off, piece_start, piece_len, dirR, vec64_enable,
                                n_rep, max_l, ind_se, nbr_lcp);
        if (max_l + i_dist > max_l_best) {
            max_l_best = max_l + i_dist;
        }
        n_rep_all[i_dist]     = n_rep;
        ind_se_all[i_dist][0] = ind_se[0];
        ind_se_all[i_dist][1] = ind_se[1];
        max_l_all[i_dist]     = max_l;
    }

    for (gb_u32 i_dist = 0U; i_dist < dist_lim; ++i_dist) {
        if ((max_l_all[i_dist] + i_dist) == max_l_best) {
            gb_u32 store_shift = dirR ? (piece_start_in + i_dist) : (piece_start_in - i_dist);
            store_aligns_t(params, i_dir, store_shift, n_rep_all[i_dist], max_l_all[i_dist],
                           ind_se_all[i_dist][0], i_frag, tg_slots, tg_spilled, out_seeds, sum);
            if (sum.overflow) return n_rep;
        }
    }
    return n_rep;
}

// Certifies an exact contiguous segment match with configurable left/right clean flank guards and max MM
GPUBIO_NOINLINE bool check_subexon_mm(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const gb_u8* seq_base,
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
    GPUBIO_THREAD gb_u8& out_mm)
{
    if (seg_len < guard_left + guard_right) return false;
    gb_u32 mm = 0U;
    gb_u32 j  = 0U;
    gb_u16 mm_pos[10];
    GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
    GPUBIO_DEV const gb_u8* g_ptr    = g1_base + meta.g_pad_offset + g_seg_start;

    if (vec64_enable) {
        if (a_str == 0U) {
            while (j + 8U <= seg_len) {
                gb_u64 sw = load_u64_aligned_funnel(seq_base, read_off + gb_u64(r_seg_off + j));
                gb_u64 gw = load_u64_aligned_funnel(g1_base, meta.g_pad_offset + g_seg_start + gb_u64(j));
                if (((sw | gw) & 0xFCFCFCFCFCFCFCFCULL) != 0ULL) return false;
                gb_u64 diff = sw ^ gw;
                while (diff != 0ULL) {
                    gb_u32 b = ctz64_op(diff) >> 3U;
                    diff &= ~(0xFFULL << (b << 3U));
                    gb_u32 pos = j + b;
                    if (pos < guard_left || pos + guard_right >= seg_len) return false;
                    if (mm >= max_mm) return false;
                    mm_pos[mm++] = gb_u16(pos);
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
                while (diff != 0ULL) {
                    gb_u32 b = ctz64_op(diff) >> 3U;
                    diff &= ~(0xFFULL << (b << 3U));
                    gb_u32 pos = j + b;
                    if (pos < guard_left || pos + guard_right >= seg_len) return false;
                    if (mm >= max_mm) return false;
                    mm_pos[mm++] = gb_u16(pos);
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
    // Exact STAR extendAlign no-soft-clip guarantee: every prefix & suffix must have strictly positive score (>0)!
    for (gb_u32 k = 0U; k < mm; ++k) {
        if (gb_u32(mm_pos[k]) + 1U <= 2U * (k + 1U)) return false;
        gb_u32 suf_len = seg_len - gb_u32(mm_pos[k]);
        gb_u32 suf_mm  = mm - k;
        if (suf_len <= 2U * suf_mm) return false;
    }
    out_mm = gb_u8(mm);
    return true;
}

// Exact STAR extendAlign (Local mode) 5' leftward terminal extension from leftmost seed start r_min
GPUBIO_NOINLINE bool extend_edge_left(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_seg_off,
    gb_u64 g_seg_start,
    gb_u32 r_min,
    GPUBIO_THREAD gb_u8& out_clip_l)
{
    if (r_min == 0U) { out_clip_l = 0U; return true; }
    GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
    GPUBIO_DEV const gb_u8* g_ptr    = g1_base + meta.g_pad_offset + g_seg_start;
    int score = 0, max_score = 0;
    gb_u32 max_l = 0U;
    for (gb_u32 ir = 0U; ir < r_min; ++ir) {
        gb_u32 pos = r_min - 1U - ir;
        gb_u8 rv = (a_str == 0U)
            ? read_seq[r_seg_off + pos]
            : complement_base(read_seq[l_read - 1U - (r_seg_off + pos)]);
        gb_u8 gv = g_ptr[pos];
        if (gv >= 5U) break;
        if ((rv | gv) < 4U) {
            if (rv == gv) {
                ++score;
                if (score > max_score) {
                    max_score = score;
                    max_l = ir + 1U;
                }
            } else {
                --score;
            }
        }
    }
    gb_u32 clip_l = r_min - max_l;
    if (clip_l > 120U) return false;
    out_clip_l = gb_u8(clip_l);
    return true;
}

// Exact STAR extendAlign (Local mode) 3' rightward terminal extension from rightmost seed end r_max
GPUBIO_NOINLINE bool extend_edge_right(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_seg_off,
    gb_u64 g_seg_start,
    gb_u32 seg_len,
    gb_u32 r_max,
    GPUBIO_THREAD gb_u8& out_clip_r)
{
    if (r_max >= seg_len) { out_clip_r = 0U; return true; }
    GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
    GPUBIO_DEV const gb_u8* g_ptr    = g1_base + meta.g_pad_offset + g_seg_start;
    gb_u32 tail_len = seg_len - r_max;
    int score = 0, max_score = 0;
    gb_u32 max_l = 0U;
    for (gb_u32 ir = 0U; ir < tail_len; ++ir) {
        gb_u32 pos = r_max + ir;
        gb_u8 rv = (a_str == 0U)
            ? read_seq[r_seg_off + pos]
            : complement_base(read_seq[l_read - 1U - (r_seg_off + pos)]);
        gb_u8 gv = g_ptr[pos];
        if (gv >= 5U) break;
        if ((rv | gv) < 4U) {
            if (rv == gv) {
                ++score;
                if (score > max_score) {
                    max_score = score;
                    max_l = ir + 1U;
                }
            } else {
                --score;
            }
        }
    }
    gb_u32 clip_r = tail_len - max_l;
    if (clip_r > 120U) return false;
    out_clip_r = gb_u8(clip_r);
    return true;
}

GPUBIO_NOINLINE bool check_contig_segment_mm(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 a_str,
    gb_u32 r_seg_off,
    gb_u64 g_seg_start,
    gb_u32 seg_len,
    gb_u32 r_min,
    gb_u32 r_max,
    bool vec64_enable,
    GPUBIO_THREAD gb_u8& out_mm,
    GPUBIO_THREAD gb_u8& out_clip_l,
    GPUBIO_THREAD gb_u8& out_clip_r)
{
    if (seg_len < 20U || r_min >= r_max || r_max > seg_len) return false;
    gb_u8 c_l = 0U, c_r = 0U;
    if (r_min != 0U && !extend_edge_left(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_seg_off, g_seg_start, r_min, c_l)) return false;
    if (r_max < seg_len && !extend_edge_right(meta, g1_base, seq_base, read_off, l_read, a_str,
                           r_seg_off, g_seg_start, seg_len, r_max, c_r)) return false;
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

GPUBIO_NOINLINE bool check_spliced_mate_mm(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const gb_u8* seq_base,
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
    GPUBIO_THREAD gb_u8& out_mm,
    GPUBIO_THREAD gb_u8& out_clip_l,
    GPUBIO_THREAD gb_u8& out_clip_r)
{
    gb_u32 min_ov = is_novel ? 12U : 3U;
    if (split_k < min_ov || (mate_len - split_k) < min_ov) return false;
    gb_u8 c_l = 0U, c_r = 0U;
    if (!is_novel) {
        if (r_min >= split_k || r_max <= split_k || r_max > mate_len) return false;
        if (r_min != 0U && !extend_edge_left(meta, g1_base, seq_base, read_off, l_read, a_str,
                              r_mate_off, g0, r_min, c_l)) return false;
        if (r_max < mate_len && !extend_edge_right(meta, g1_base, seq_base, read_off, l_read, a_str,
                               r_mate_off + split_k, g1, mate_len - split_k, r_max - split_k, c_r)) return false;
    }
    if (gb_u32(c_l) + min_ov > split_k || gb_u32(c_r) + min_ov > (mate_len - split_k)) return false;
    gb_u32 d_len = split_k - gb_u32(c_l);
    gb_u32 a_len = (mate_len - split_k) - gb_u32(c_r);
    gb_u32 max_mm = is_novel ? 2U : ((motif <= 2U) ? 10U : 0U);
    gb_u32 per_side_cap = is_novel ? 1U : max_mm; // Novel splice caps <=1 MM/exon so shifting cannot tie GC/AG (-4)
    gb_u32 sj_guard = is_novel ? 6U : 2U;
    gb_u32 gl = (c_l > 0U) ? 1U : 2U;
    gb_u32 gr = (c_r > 0U) ? 1U : 2U;
    gb_u8 mm_d = 0U, mm_a = 0U;
    gb_u32 d_gl = (d_len < 6U) ? 0U : gl;
    gb_u32 d_gr = (d_len < 6U) ? 0U : sj_guard;
    gb_u32 d_mm = (d_len < 6U) ? 0U : per_side_cap;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + gb_u32(c_l), g0 + gb_u64(c_l), d_len, d_gl, d_gr, d_mm, vec64_enable, mm_d)) return false;
    gb_u32 rem_a = max_mm - gb_u32(mm_d);
    if (rem_a > per_side_cap) rem_a = per_side_cap;
    gb_u32 a_gl = (a_len < 6U) ? 0U : sj_guard;
    gb_u32 a_gr = (a_len < 6U) ? 0U : gr;
    gb_u32 a_mm = (a_len < 6U) ? 0U : rem_a;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + split_k, g1, a_len, a_gl, a_gr, a_mm, vec64_enable, mm_a)) return false;
    if (d_len < 24U || a_len < 24U) {
        GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
        GPUBIO_DEV const gb_u8* G = g1_base + meta.g_pad_offset;
        if (d_len < 24U) {
            if (g1 < gb_u64(d_len)) return false;
            gb_u32 imm = 0U;
            for (gb_u32 j = 0U; j < d_len; ++j) {
                gb_u32 rpos = r_mate_off + gb_u32(c_l) + j;
                gb_u8 rv = (a_str == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                if (rv != G[g1 - gb_u64(d_len) + gb_u64(j)]) ++imm;
            }
            if (imm < (d_len < 6U ? 2U : 3U)) return false;
        }
        if (a_len < 24U) {
            gb_u64 ig = g0 + gb_u64(split_k);
            if (ig + gb_u64(a_len) > meta.n_genome) return false;
            gb_u32 imm = 0U;
            for (gb_u32 j = 0U; j < a_len; ++j) {
                gb_u32 rpos = r_mate_off + split_k + j;
                gb_u8 rv = (a_str == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                if (rv != G[ig + gb_u64(j)]) ++imm;
            }
            if (imm < (a_len < 6U ? 2U : 3U)) return false;
        }
    }
    out_mm = gb_u8(mm_d + mm_a);
    out_clip_l = c_l;
    out_clip_r = c_r;
    return true;
}

GPUBIO_NOINLINE bool check_spliced2_mate_mm(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const gb_u8* seq_base,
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
    GPUBIO_THREAD gb_u8& out_mm,
    GPUBIO_THREAD gb_u8& out_clip_l,
    GPUBIO_THREAD gb_u8& out_clip_r)
{
    if (split0 < 3U || split1 < split0 + 3U || (mate_len - split1) < 3U) return false;
    if (r_min >= split0 || r_max <= split1 || r_max > mate_len) return false;
    gb_u8 c_l = 0U, c_r = 0U;
    if (r_min != 0U && !extend_edge_left(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off, g0, r_min, c_l)) return false;
    if (r_max < mate_len && !extend_edge_right(meta, g1_base, seq_base, read_off, l_read, a_str,
                           r_mate_off + split1, g2, mate_len - split1, r_max - split1, c_r)) return false;
    if (gb_u32(c_l) + 3U > split0 || gb_u32(c_r) + 3U > (mate_len - split1)) return false;
    gb_u32 max_mm = (mot0 <= 2U && mot1 <= 2U) ? 10U : 0U;
    gb_u32 gl = (c_l > 0U) ? 1U : 2U;
    gb_u32 gr = (c_r > 0U) ? 1U : 2U;
    gb_u32 len0 = split0 - gb_u32(c_l);
    gb_u32 len1 = split1 - split0;
    gb_u32 len2 = (mate_len - split1) - gb_u32(c_r);
    gb_u8 mm0 = 0U, mm1 = 0U, mm2 = 0U;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + gb_u32(c_l), g0 + gb_u64(c_l), len0,
                          (len0 < 6U ? 0U : gl), (len0 < 6U ? 0U : 2U), (len0 < 6U ? 0U : max_mm), vec64_enable, mm0)) return false;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + split0, g1, len1,
                          (len1 < 6U ? 0U : 2U), (len1 < 6U ? 0U : 2U), (len1 < 6U ? 0U : (max_mm - gb_u32(mm0))), vec64_enable, mm1)) return false;
    if (!check_subexon_mm(meta, g1_base, seq_base, read_off, l_read, a_str,
                          r_mate_off + split1, g2, len2,
                          (len2 < 6U ? 0U : 2U), (len2 < 6U ? 0U : gr), (len2 < 6U ? 0U : (max_mm - gb_u32(mm0) - gb_u32(mm1))), vec64_enable, mm2)) return false;
    if (len0 < 24U || len2 < 24U) {
        GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
        GPUBIO_DEV const gb_u8* G = g1_base + meta.g_pad_offset;
        if (len0 < 24U) {
            if (g1 < gb_u64(len0)) return false;
            gb_u32 imm = 0U;
            for (gb_u32 j = 0U; j < len0; ++j) {
                gb_u32 rpos = r_mate_off + gb_u32(c_l) + j;
                gb_u8 rv = (a_str == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                if (rv != G[g1 - gb_u64(len0) + gb_u64(j)]) ++imm;
            }
            if (imm < (len0 < 6U ? 2U : 3U)) return false;
        }
        if (len2 < 24U) {
            gb_u64 ig = g1 + gb_u64(len1);
            if (ig + gb_u64(len2) > meta.n_genome) return false;
            gb_u32 imm = 0U;
            for (gb_u32 j = 0U; j < len2; ++j) {
                gb_u32 rpos = r_mate_off + split1 + j;
                gb_u8 rv = (a_str == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
                if (rv != G[ig + gb_u64(j)]) ++imm;
            }
            if (imm < (len2 < 6U ? 2U : 3U)) return false;
        }
    }
    out_mm = gb_u8(mm0 + mm1 + mm2);
    out_clip_l = c_l;
    out_clip_r = c_r;
    return true;
}

// Tier-3 GPU Novel Canonical GT/AG (+) & CT/AC (-) Single-Intron Splice-Site Scanner
GPUBIO_NOINLINE bool scan_novel_canonical_split(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const gb_u8* seq_base,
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
    GPUBIO_THREAD gb_u32& out_split_k,
    GPUBIO_THREAD gb_u8&  out_motif)
{
    if (m_len < 24U || g1_off <= g0) return false;
    gb_u64 Del = g1_off - g0;
    if (Del < 21ULL || Del > 500000ULL) return false;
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

    GPUBIO_DEV const gb_u8* G = g1_base + meta.g_pad_offset;
    GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;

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
            mot = 1U; // GT..AG (+)
        } else if (d0 == 1U && d1 == 3U && a0 == 0U && a1 == 1U) {
            mot = 2U; // CT..AC (-)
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

// Tier-2 GPU Coalesced Contiguous + Annotated SJDB Spliced Full-Read Verifier:
// - fast_ok == 1U: Unique colinear unspliced SE/PE read
// - fast_ok == 2U: Unique canonical/semi-canonical annotated sjdb spliced SE/PE read (<=1 sjdb per mate = up to 2 introns/pair!)
GPUBIO_INLINE void divmod_sjdb_u32(gb_u64 sj_off, gb_u32 sj_len, GPUBIO_THREAD gb_u32& isj, GPUBIO_THREAD gb_u64& sj1) {
    if (sj_off < 0x100000000ULL) {
        gb_u32 off32 = gb_u32(sj_off);
        gb_u32 q = off32 / sj_len;
        isj = q;
        sj1 = gb_u64(off32 - q * sj_len);
    } else {
        gb_u64 q = sj_off / gb_u64(sj_len);
        isj = gb_u32(q);
        sj1 = sj_off - q * gb_u64(sj_len);
    }
}

template <typename ArrView, typename SumPtr, typename OutCovPtr, int SeMode = 0>
GPUBIO_INLINE void try_certify_fast_contig_t_ex(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const SjdbEntry* sj_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 l_m0,
    bool vec64_enable,
    GPUBIO_DEV const SeedPiece* seeds,
    SumPtr sum,
    OutCovPtr out_cov)
{
    if (sum->overflow != 0U || sum->n_p == 0U || sum->n_p > 64U) { sum->fast_pad = 1U; return; }
    gb_u64 sj_lim = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
    if (sj_lim >= 0xFFFFFFF0ULL) return;

    auto resolve_raw = [&](gb_u64 raw_sa,
                           gb_u32 aDir,
                           gb_u64 aLen,
                           gb_u64 aR,
                           GPUBIO_THREAD gb_u32& out_str,
                           GPUBIO_THREAD gb_u64& out_r,
                           GPUBIO_THREAD gb_u64& out_g) -> bool {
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
    };

    const bool is_se = (SeMode == 2) ? true : ((SeMode == 1) ? false : (l_m0 >= l_read));
    gb_u32 l_m1 = 0U;
    if (!is_se) {
        if (l_read <= l_m0 + 1U) return;
        l_m1 = l_read - l_m0 - 1U;
        if (l_m0 < 16U || l_m1 < 16U) return;
    } else if (l_read < 16U) {
        return;
    }

    // Single-Pass Unspliced + Crossing-SJDB + Tier-3 2-Offset Novel Discovery
    bool any_crossing_sj = false;
    bool has_str = false;
    gb_u32 s0_str = 0U, left_frag = 0U, len_L = l_read, len_R = 0U, r_off_R = l_read;

    gb_u8  g_off_cnt[2] = {0U, 0U}; // 0, 1, 2, or 3=overflow
    gb_u32 g_off0[2]    = {0U, 0U};
    gb_u32 g_off1[2]    = {0U, 0U};
    gb_u16 r_min0[2]    = {0U, 0U};
    gb_u16 r_max0[2]    = {0U, 0U};
    gb_u16 r_min1[2]    = {0U, 0U};
    gb_u16 r_max1[2]    = {0U, 0U};

    bool   has_sj[2]    = {false, false};
    gb_u8  sj_cnt[2]    = {0U, 0U};
    bool   is_novel[2]  = {false, false};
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
    bool   hi_rep_seen[2] = {false, false};

    // Zero-SA-read fast-skip for high-rep reads: any seed with nr>50 guarantees hi_rep_seen -> certify can NEVER succeed!
    // Route directly to rescue_simd (n_a<=1024) or hina (n_a>1024) via fast_pad=2U without wasting SA/genome reads in certify.
    if (sum->n_a > 32768ULL || (sum->n_a > 1024ULL && sum->uniq_lmax >= 20ULL)) {
        for (gb_u32 p = 0U; p < sum->n_p; ++p) {
            gb_u32 nf = seeds[p].nrep_flags;
            gb_u32 nr = nf & 0x0FFFFFFFU;
            if (nr == 0U) return;
            if (nr > 50U) {
                sum->fast_pad = (sum->n_a <= 131072ULL && sum->n_p <= 64U) ? 2U : 16U;
                return;
            }
        }
    }

    // Pass A: Anchor-First Effective-Unique Seed Discovery (O(1) uniq_lmax_ind fast-path + early exit!)
    gb_u64 anchor_g = 0ULL;
    gb_u32 best_u_len = 0U;
    if (sum->uniq_lmax >= 20ULL && sum->uniq_lmax_ind < gb_u64(sum->n_p)) {
        SeedPiece sp = seeds[sum->uniq_lmax_ind];
        if (sp.n_rep() == 1ULL && sp.length >= 20U) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (resolve_raw(raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) {
                if (pg < sj_lim) {
                    best_u_len = sp.length; s0_str = pst; anchor_g = pg; has_str = true;
                } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                    gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                    divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                    if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                        best_u_len = sp.length; s0_str = pst; anchor_g = sj_table[isj].d_start + sj1; has_str = true;
                    }
                }
            }
        }
    }
    if (!has_str) {
        for (gb_u32 p = 0U; p < sum->n_p; ++p) {
            SeedPiece sp = seeds[p];
            gb_u64 nrep = sp.n_rep();
            if (nrep == 0ULL || nrep > 256ULL || sp.length < 20U || sp.length <= best_u_len) continue;
            gb_u32 eff_cnt = 0U;
            gb_u32 cand_str = 0U;
            gb_u64 cand_g = 0ULL;
            auto check_pa_sa = [&](gb_u64 raw_sa) -> bool {
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (!resolve_raw(raw_sa, sp.dir(), sp.length, sp.r_start, pst, pr, pg)) { eff_cnt = 2U; return false; }
                if (pg < sj_lim) {
                    if (++eff_cnt > 1U) return false;
                    cand_str = pst;
                    cand_g   = pg;
                } else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                    gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                    divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                    if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                        if (++eff_cnt > 1U) return false;
                        cand_str = pst;
                        cand_g   = sj_table[isj].d_start + sj1;
                    }
                }
                return true;
            };
            gb_u64 k = 0ULL;
            for (; k + 1ULL < nrep; k += 2ULL) {
                gb_u64 raw0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u64 raw1 = packed_read_any(sa_view, sp.sa_start + k + 1ULL, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                if (!check_pa_sa(raw0) || !check_pa_sa(raw1)) break;
            }
            if (eff_cnt <= 1U && k < nrep) {
                gb_u64 raw0 = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                check_pa_sa(raw0);
            }
            if (eff_cnt == 1U) {
                best_u_len = sp.length;
                s0_str     = cand_str;
                anchor_g   = cand_g;
                has_str    = true;
                if (best_u_len >= 25U) break;
            }
        }
    }
    if (!has_str && !is_se) {
        // Paired nrep=2..8 anchor discovery when no single unique seed exists
        gb_u32 p0_best = 0xFFFFFFFFU, p1_best = 0xFFFFFFFFU;
        gb_u32 l0_best = 15U, l1_best = 15U;
        for (gb_u32 p = 0U; p < sum->n_p; ++p) {
            SeedPiece sp = seeds[p];
            gb_u64 nr = sp.n_rep();
            if (nr < 2ULL || nr > 8ULL) continue;
            gb_u32 fg = sp.i_frag();
            if (fg == 0U && sp.length > l0_best) { l0_best = sp.length; p0_best = p; }
            else if (fg == 1U && sp.length > l1_best) { l1_best = sp.length; p1_best = p; }
        }
        if (p0_best != 0xFFFFFFFFU && p1_best != 0xFFFFFFFFU) {
            gb_u32 g0a[8];
            gb_u8  s0m = 0U;
            gb_u32 c0 = 0U;
            SeedPiece sp0 = seeds[p0_best];
            for (gb_u64 k = 0ULL; k < sp0.n_rep() && c0 < 8U; ++k) {
                gb_u64 raw = packed_read_any(sa_view, sp0.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (!resolve_raw(raw, sp0.dir(), sp0.length, sp0.r_start, pst, pr, pg)) continue;
                if (pg < sj_lim) { if (pst & 1U) s0m |= gb_u8(1U << c0); g0a[c0++] = gb_u32(pg); }
                else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
                    gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
                    divmod_sjdb_u32(pg - sj_lim, meta.sjdb_length, isj, sj1);
                    if (sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + gb_u64(sp0.length)) > gb_u64(meta.sjdb_overhang) && isj < meta.sjdb_n) {
                        if (pst & 1U) s0m |= gb_u8(1U << c0);
                        g0a[c0++] = gb_u32(sj_table[isj].d_start + sj1);
                    }
                }
            }
            gb_u32 pairs = 0U;
            gb_u32 c1 = 0U;
            SeedPiece sp1 = seeds[p1_best];
            for (gb_u64 k = 0ULL; k < sp1.n_rep() && c1 < 8U; ++k) {
                gb_u64 raw = packed_read_any(sa_view, sp1.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                if (!resolve_raw(raw, sp1.dir(), sp1.length, sp1.r_start, pst, pr, pg)) continue;
                gb_u64 p1 = 0ULL;
                if (pg < sj_lim) { p1 = pg; }
                else if (meta.sjdb_length > 0U && sj_table != nullptr && meta.sjdb_n > 0U) {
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
                        if (p0 + 580000ULL >= p1 && p1 + 580000ULL >= p0) { ++pairs; }
                    }
                }
            }
            if (pairs == 1U) { sum->fast_pad = 13U; return; }
        }
    }
    if (!has_str) { sum->fast_pad = 12U; return; }
    if (is_se) {
        left_frag = 0U; len_L = l_read; len_R = 0U; r_off_R = l_read;
    } else {
        left_frag = (s0_str == 0U) ? 0U : 1U;
        len_L     = (s0_str == 0U) ? l_m0 : l_m1;
        len_R     = (s0_str == 0U) ? l_m1 : l_m0;
        r_off_R   = len_L + 1U;
    }

    // Pass B: Window-Aware Seed Accumulation + Anchor-Exact Zero-Outside-Window Theorem (100% 0-DIFF)
    gb_u8  n_eff_checked   = 0U;
    for (gb_u32 cw = 0U; cw < 5U; ++cw) out_cov[cw] = 0ULL;
    gb_u16 n_disjoint_uniq = 0U;
    gb_u16 last_uniq_end   = 0U;
    gb_u16 out_sjdb_cnt    = 0U;
    gb_u16 out_hit_cnt     = 0U;
    gb_u16 out_anchor_cnt  = 0U;
    gb_u8  mate_ow_mask    = 0U;
    gb_u8  ow0_str         = 0U;
    gb_u32 ow0_diag        = 0U;
    bool   ow0_valid       = false;
    bool   hi_rep_gt50     = false;
    bool   mate_has_uniq[2] = {false, false};
    gb_u8  need_pigeon     = 0U; // 0=none, 1=out_bases/long_out, 2=skipped_nrep/raw_cap
    for (gb_u32 p = 0U; p < sum->n_p; ++p) {
        SeedPiece sp = seeds[p];
        gb_u64 nrep  = sp.n_rep();
        gb_u64 plen  = sp.length;
        gb_u32 pdir  = sp.dir();
        gb_u32 pfrag = sp.i_frag();
        gb_u64 pr0   = sp.r_start;
        if (nrep == 0ULL) return;
        if (is_se && pfrag != 0U) return;
        gb_u32 hm = (is_se || pfrag == left_frag) ? 0U : 1U;
        if (nrep > 50ULL) {
            if (plen >= 15ULL) {
                if (plen >= 20ULL) {
                    hi_rep_gt50 = true;
                }
                mark_bit_range_320(out_cov, gb_u32(pr0), gb_u32(pr0 + plen));
            }
            hi_rep_seen[hm] = true;
            continue;
        }


        bool seed_had_outside = false;
        bool seed_in_win = false;
        gb_u32 seed_out_cnt = 0U;
        gb_u32 seed_eff_cnt = 0U;
        for (gb_u64 k = 0ULL; k < nrep; ++k) {
            gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
            gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
            if (!resolve_raw(raw_sa, pdir, plen, pr0, pst, pr, pg)) return;
            if (pg < sj_lim) {
                ++seed_eff_cnt;
                bool in_win = (pst == s0_str) && (pg + 917504ULL >= anchor_g) && (pg <= anchor_g + 917504ULL);
                if (!in_win) {
                    mate_ow_mask |= (1U << hm);
                    ++out_hit_cnt;
                    if (out_hit_cnt == 1U && pg >= pr) {
                        ow0_str = pst;
                        ow0_diag = gb_u32(pg - pr);
                        ow0_valid = true;
                    }
                    if (nrep <= 50ULL) ++out_anchor_cnt;
                    if (plen >= 60ULL && need_pigeon < 1U) need_pigeon = 1U;
                    if (!seed_had_outside) {
                        seed_had_outside = true;
                        mark_bit_range_320(out_cov, gb_u32(pr0), gb_u32(pr0 + plen));
                    }
                    continue;
                }
                seed_in_win = true;
                if (++n_eff_checked > 48U) { sum->fast_pad = 3U; return; }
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
                    gb_u32 gl32 = gb_u32(gl);
                    if (g_off_cnt[m] == 0U) {
                        g_off0[m] = gl32; r_min0[m] = r0; r_max0[m] = r1;
                        g_off_cnt[m] = 1U;
                    } else if (g_off0[m] == gl32) {
                        if (r0 < r_min0[m]) r_min0[m] = r0;
                        if (r1 > r_max0[m]) r_max0[m] = r1;
                    } else if (g_off_cnt[m] == 1U) {
                        if (gl32 > g_off0[m]) {
                            g_off1[m] = gl32; r_min1[m] = r0; r_max1[m] = r1;
                        } else {
                            g_off1[m] = g_off0[m]; r_min1[m] = r_min0[m]; r_max1[m] = r_max0[m];
                            g_off0[m] = gl32;      r_min0[m] = r0;        r_max0[m] = r1;
                        }
                        g_off_cnt[m] = 2U;
                    } else if (g_off_cnt[m] == 2U && g_off1[m] == gl32) {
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
            gb_u32 isj = 0U; gb_u64 sj1 = 0ULL;
            divmod_sjdb_u32(sj_off, meta.sjdb_length, isj, sj1);
            if (!(sj1 < gb_u64(meta.sjdb_overhang) && (sj1 + plen) > gb_u64(meta.sjdb_overhang))) {
                continue; // Non-crossing sjdb flank duplicate (sjAlignSplit == false)
            }

            if (sj_table == nullptr || meta.sjdb_n == 0U) return;
            if (isj >= meta.sjdb_n) return;
            ++seed_eff_cnt;
            SjdbEntry sje = sj_table[isj];
            bool in_win = (pst == s0_str) && (((sje.d_start + 917504ULL >= anchor_g) && (sje.d_start <= anchor_g + 917504ULL)) || ((sje.a_start + 917504ULL >= anchor_g) && (sje.a_start <= anchor_g + 917504ULL)));
            if (!in_win) {
                mate_ow_mask |= (1U << hm);
                ++out_sjdb_cnt;
                ++out_hit_cnt;
                if (nrep <= 50ULL) ++out_anchor_cnt;
                if (plen >= 60ULL && need_pigeon < 1U) need_pigeon = 1U;
                if (!seed_had_outside) {
                    seed_had_outside = true;
                    mark_bit_range_320(out_cov, gb_u32(pr0), gb_u32(pr0 + plen));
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

            if (++n_eff_checked > 48U) { sum->fast_pad = 3U; return; }
            if (sje.motif == 0U) return;
            gb_u32 len_D   = meta.sjdb_overhang - gb_u32(sj1);
            gb_u32 split_k = gb_u32(loc_r) + len_D;
            if (split_k < 3U || split_k + 3U > m_len) return;

            gb_u64 d_end = sje.d_start + gb_u64(meta.sjdb_overhang);
            gb_u64 g1    = sje.a_start;
            if (d_end >= g1 || (g1 - d_end) > 580000ULL) return;
            if (d_end < gb_u64(split_k)) return;
            gb_u64 g0 = d_end - gb_u64(split_k);

            if (sj_cnt[m] == 0U) {
                sj_cnt[m] = 1U;
                has_sj[m] = true;
                has_g0[m] = true;
                sj_id[m]  = isj;
                sj_sp[m]  = split_k;
                m_g0[m]   = gb_u32(g0);
                m_g1[m]   = gb_u32(g1);
                sh_l[m]   = sje.shift_l;
                sh_r[m]   = sje.shift_r;
                sj_mot[m] = sje.motif;
            } else if (sj_id[m] == isj && sj_sp[m] == split_k) {
                // Same junction 0
            } else if (sj_cnt[m] == 1U) {
                if (split_k == sj_sp[m]) { sum->fast_pad = 6U; return; }
                sj_cnt[m] = 2U;
                if (split_k > sj_sp[m]) {
                    sj2_id[m]  = isj;
                    sj2_sp[m]  = split_k;
                    m_g2[m]    = gb_u32(g1);
                    sh2_l[m]   = sje.shift_l;
                    sh2_r[m]   = sje.shift_r;
                    sj2_mot[m] = sje.motif;
                } else {
                    sj2_id[m]  = sj_id[m];  sj2_sp[m]  = sj_sp[m];
                    m_g2[m]    = m_g1[m];   sh2_l[m]   = sh_l[m];
                    sh2_r[m]   = sh_r[m];   sj2_mot[m] = sj_mot[m];
                    sj_id[m]   = isj;       sj_sp[m]   = split_k;
                    m_g0[m]    = gb_u32(g0); m_g1[m]   = gb_u32(g1);
                    sh_l[m]    = sje.shift_l; sh_r[m]  = sje.shift_r;
                    sj_mot[m]  = sje.motif;
                }
            } else if (!(sj2_id[m] == isj && sj2_sp[m] == split_k)) {
                sum->fast_pad = 6U; return;
            }
            gb_u16 sr0 = gb_u16(loc_r);
            gb_u16 sr1 = gb_u16(loc_r + plen);
            if (sr0 < mate_rmin[m]) mate_rmin[m] = sr0;
            if (sr1 > mate_rmax[m]) mate_rmax[m] = sr1;
            any_crossing_sj = true;
        }
        if (seed_eff_cnt == 1U && seed_in_win && plen >= 15ULL) {
            mate_has_uniq[hm] = true;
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

    if (!has_str) return;
    gb_u32 out_uniq_bases = 0U;
    bool single_mate_ow = false;
    const bool single_mate_hr = (!is_se && (hi_rep_seen[0] != hi_rep_seen[1]));
    gb_u32 sm_ow_ub = 0U;
    if (out_anchor_cnt == 0U) {
        // Exact STAR Theorem: nrep > 50 (winAnchorMultimapNmax) seeds CANNOT create windows -> 0 outside windows exist!
        need_pigeon = 0U;
        out_sjdb_cnt = 0U;
        out_hit_cnt = 0U;
    } else {
        if (!is_se) {
            gb_u32 m_mask = mate_ow_mask | (hi_rep_seen[0] ? 1U : 0U) | (hi_rep_seen[1] ? 2U : 0U);
            if (m_mask == 1U || m_mask == 2U) {
                single_mate_ow = true;
                sm_ow_ub = ((m_mask == 1U) ? len_L : len_R) + 16U;
            }
        }
        if (hi_rep_gt50) need_pigeon = 2U;
        out_uniq_bases = popcount64_op(out_cov[0]) + popcount64_op(out_cov[1]) +
                         popcount64_op(out_cov[2]) + popcount64_op(out_cov[3]) +
                         popcount64_op(out_cov[4]);
        // Exact 0-DIFF guard: ANY outside-window anchor (out_anchor_cnt > 0) can extend past 2-3 MMs
        // to cover the entire read and tie/beat the main window -> NEVER skip pigeon_ok when out_anchor_cnt > 0!
        if (need_pigeon < 1U) need_pigeon = 1U;
        if (need_pigeon != 0U && (n_disjoint_uniq < 2U || out_sjdb_cnt > 4U)) {
            if (!single_mate_ow) {
                sum->fast_pad = (need_pigeon == 2U) ? 2U : 13U;
                return;
            } else if (hi_rep_seen[0] || hi_rep_seen[1]) {
                sum->fast_pad = 14U;
                return;
            }
        }
    }
    const gb_u32 no_chim_flag = (out_anchor_cnt == 0U || (out_uniq_bases == 0U && need_pigeon == 0U)) ? 1U : 0U;
    auto pigeon_ok = [&](bool is_low_logpen, gb_u32 tot_mm, gb_u32 tot_clip, bool is_nov) -> bool {
        if (need_pigeon == 0U) return true;
        if (out_sjdb_cnt > 4U || is_nov) return false;
        if (tot_clip > 16U) return false;
        gb_u32 base_req = (need_pigeon == 1U && is_low_logpen && out_sjdb_cnt == 0U) ? 2U : (3U + out_sjdb_cnt);
        gb_u32 clip_req = (tot_clip + 1U) >> 1U;
        return n_disjoint_uniq >= (base_req + tot_mm + clip_req);
    };
    auto eval_ow0_se_kadane = [&](gb_u32 r_lo, gb_u32 r_hi) -> gb_u32 {
        if (r_lo >= r_hi || r_hi > l_read) return 0U;
        if (gb_u64(ow0_diag) + gb_u64(l_read) > sj_lim) return (r_hi - r_lo) + 32U;
        GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
        GPUBIO_DEV const gb_u8* G_base   = g1_base + meta.g_pad_offset;
        int cur = 0, best = 0;
        for (gb_u32 rpos = r_lo; rpos < r_hi; ++rpos) {
            gb_u8 rv = (ow0_str == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
            gb_u8 gv = G_base[ow0_diag + gb_u64(rpos)];
            if (gv >= 5U) { cur = 0; continue; }
            int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
            cur += sc;
            if (cur < 0) cur = 0;
            if (cur > best) best = cur;
        }
        return gb_u32(best);
    };
    auto eval_ow0_se_anchored_ge17 = [&](gb_u32 len, bool is_right) -> gb_u32 {
        if (len < 17U) return 0U;
        if (gb_u64(ow0_diag) + gb_u64(l_read) > sj_lim) return len + 32U;
        GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;
        GPUBIO_DEV const gb_u8* G_base   = g1_base + meta.g_pad_offset;
        int cur = 0, best = 0;
        for (gb_u32 d = 0U; d < len; ++d) {
            gb_u32 rpos = is_right ? (l_read - len + d) : (len - 1U - d);
            gb_u8 rv = (ow0_str == 0U) ? read_seq[rpos] : complement_base(read_seq[l_read - 1U - rpos]);
            gb_u8 gv = G_base[ow0_diag + gb_u64(rpos)];
            if (gv >= 5U) break;
            int sc = ((rv | gv) >= 4U) ? 0 : ((rv == gv) ? 1 : -1);
            cur += sc;
            if (d + 1U >= 17U && cur > best) best = cur;
        }
        return gb_u32(best);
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

    // Resolve Tier-3 novel canonical GT/AG or CT/AC mates (where !has_sj[m] && g_off_cnt[m] == 2U)
    bool any_novel_sj = false;
    gb_u32 n_mates_chk = is_se ? 1U : 2U;
    for (gb_u32 m = 0U; m < n_mates_chk; ++m) {
        if (has_sj[m]) continue;
        if (g_off_cnt[m] == 3U) { sum->fast_pad = 5U; return; }
        if (g_off_cnt[m] == 1U) {
            has_g0[m] = true;
            m_g0[m]   = g_off0[m];
        } else if (g_off_cnt[m] == 2U) {
            gb_u32 m_len = (m == 0U) ? len_L : len_R;
            gb_u32 r_moff = (m == 0U) ? 0U : r_off_R;
            gb_u32 n_sp = 0U;
            gb_u8  n_mot = 0U;
            if (!scan_novel_canonical_split(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                            r_moff, m_len, g_off0[m], g_off1[m], sj_lim,
                                            r_min0[m], r_max0[m], r_min1[m], r_max1[m],
                                            n_sp, n_mot)) { sum->fast_pad = 7U; return; }
            has_sj[m]   = true;
            is_novel[m] = true;
            has_g0[m]   = true;
            sj_id[m]    = g_off1[m] - g_off0[m]; // Store exact intron length Del
            sj_sp[m]    = n_sp;
            m_g0[m]     = g_off0[m];
            m_g1[m]     = g_off1[m] + n_sp;
            sj_mot[m]   = n_mot;
            any_novel_sj = true;
        }
    }

    if (any_crossing_sj) {
        bool need_2sj_sa_scan = false;
        // Validate middle exon geometry for 2-intron annotated sjdb mates & O(1) check 1-intron mates
        for (gb_u32 m = 0U; m < n_mates_chk; ++m) {
            if (!has_sj[m] || is_novel[m]) continue;
            if (sj_cnt[m] == 2U) {
                if (sh_l[m] > 0U || sh_r[m] > 0U || sh2_l[m] > 0U || sh2_r[m] > 0U) {
                    sum->fast_pad = 6U; return;
                }
                gb_u64 mid_d_end = sj_table[sj2_id[m]].d_start + gb_u64(meta.sjdb_overhang);
                gb_u32 mid_len   = sj2_sp[m] - sj_sp[m];
                if (mid_len < 3U || mid_d_end <= m_g1[m] || (mid_d_end - m_g1[m]) != gb_u64(mid_len)) {
                    sum->fast_pad = 6U; return;
                }
                if (g_off_cnt[m] > 0U) need_2sj_sa_scan = true;
            } else {
                // O(1) exact genomic consistency check for 1-intron annotated sjdb mates (0 extra SA reads!)
                if (g_off_cnt[m] == 3U) { sum->fast_pad = 8U; return; }
                gb_u64 spk = gb_u64(sj_sp[m]);
                if (g_off_cnt[m] >= 1U) {
                    bool ok0 = ((g_off0[m] == m_g0[m]) && (gb_u64(r_max0[m]) <= (spk + gb_u64(sh_r[m])))) ||
                               (((g_off0[m] + spk) == m_g1[m]) && ((gb_u64(r_min0[m]) + gb_u64(sh_l[m])) >= spk));
                    if (!ok0) { sum->fast_pad = 8U; return; }
                }
                if (g_off_cnt[m] == 2U) {
                    bool ok1 = ((g_off1[m] == m_g0[m]) && (gb_u64(r_max1[m]) <= (spk + gb_u64(sh_r[m])))) ||
                               (((g_off1[m] + spk) == m_g1[m]) && ((gb_u64(r_min1[m]) + gb_u64(sh_l[m])) >= spk));
                    if (!ok1) { sum->fast_pad = 8U; return; }
                }
            }
        }
        // Only run 2nd SA pass on 2-intron annotated spliced mates that have in-window genomic seeds
        if (need_2sj_sa_scan) {
            for (gb_u32 p = 0U; p < sum->n_p; ++p) {
                SeedPiece sp = seeds[p];
                gb_u64 nrep  = sp.n_rep();
                gb_u64 plen  = sp.length;
                gb_u32 pdir  = sp.dir();
                gb_u32 pfrag = sp.i_frag();
                gb_u64 pr0   = sp.r_start;
                if (nrep > 50ULL) continue;

                for (gb_u64 k = 0ULL; k < nrep; ++k) {
                    gb_u64 raw_sa = packed_read_any(sa_view, sp.sa_start + k, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
                    gb_u32 pst = 0U; gb_u64 pr = 0ULL, pg = 0ULL;
                    if (!resolve_raw(raw_sa, pdir, plen, pr0, pst, pr, pg)) return;
                    if (pg >= sj_lim) continue;
                    bool in_win = (pst == s0_str) && (pg + 917504ULL >= anchor_g) && (pg <= anchor_g + 917504ULL);
                    if (!in_win) continue;

                    gb_u32 m = (is_se || pfrag == left_frag) ? 0U : 1U;
                    if (!has_sj[m] || is_novel[m] || sj_cnt[m] != 2U) continue;
                    gb_u64 loc_r = (m == 0U) ? pr : (pr - gb_u64(r_off_R));
                    gb_u64 spk = gb_u64(sj_sp[m]);
                    gb_u64 spk2 = gb_u64(sj2_sp[m]);
                    bool ok_donor = (pg >= loc_r) && ((pg - loc_r) == m_g0[m]) &&
                                    ((loc_r + plen) <= (spk + gb_u64(sh_r[m])));
                    bool ok_mid = ((pg + spk) == (m_g1[m] + loc_r)) &&
                                  ((loc_r + gb_u64(sh_l[m])) >= spk) &&
                                  ((loc_r + plen) <= (spk2 + gb_u64(sh2_r[m])));
                    bool ok_ex2 = ((pg + spk2) == (m_g2[m] + loc_r)) &&
                                  ((loc_r + gb_u64(sh2_l[m])) >= spk2);
                    if (!ok_donor && !ok_mid && !ok_ex2) { sum->fast_pad = 8U; return; }
                }
            }
        }
    }

    const bool any_spliced = any_crossing_sj || any_novel_sj;
    if (!any_spliced) {
        if (is_se) {
            if (!has_g0[0]) { if (hi_rep_seen[0]) sum->fast_pad = (out_anchor_cnt == 0U) ? 14U : 2U; return; }
            if ((m_g0[0] + gb_u64(l_read)) > sj_lim) return;
            gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
            if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                         0U, m_g0[0], l_read, mate_rmin[0], mate_rmax[0],
                                         vec64_enable, mm_l, c_l0, c_r0)) return;
            if (hi_rep_seen[0]) { sum->fast_pad = (out_anchor_cnt == 0U) ? 14U : 2U; return; }
            if (!pigeon_ok(true, gb_u32(mm_l), gb_u32(c_l0) + gb_u32(c_r0), false)) { sum->fast_pad = 13U; return; }
            gb_u32 tail_no_chim = 0U;
            if (need_pigeon <= 1U && mm_l <= 3U) {
                gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
                gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
                bool lo_bad = (tail_lo > 0U) && has_out_in_range(0U, tail_lo);
                bool hi_bad = (tail_hi > 0U) && has_out_in_range(l_read - tail_hi, l_read);
                if (!lo_bad && !hi_bad) tail_no_chim = 4U;
            }

            if ((c_l0 | c_r0) != 0U && (no_chim_flag | tail_no_chim) == 0U && out_hit_cnt > 1U &&
                (c_l0 >= 15U || c_r0 >= 15U || (gb_u32(c_l0) + gb_u32(c_r0) + 2U * gb_u32(mm_l)) >= 20U) &&
                sum->n_a <= 4096ULL) {
                sum->fast_pad = 13U;
                return;
            }
            sum->fast_ok          = 1U;
            sum->fast_str         = gb_u8(s0_str);
            sum->fast_g_left      = m_g0[0];
            sum->fast_g_right     = m_g0[0];
            sum->fast_len_left    = gb_u16(l_read);
            sum->fast_len_right   = 0U;
            sum->fast_mm_left     = mm_l;
            sum->fast_mm_right    = 0U;
            sum->fast_novel_flags = 0U;
            sum->fast_sj_id0      = kNoSjId;
            sum->fast_sj_id1      = kNoSjId;
            sum->fast_sj_split0   = 0U;
            sum->fast_sj_split1   = 0U;
            sum->fast_t_span      = l_read;
            sum->fast_clip_l0     = c_l0;
            sum->fast_clip_r0     = c_r0;
            sum->fast_clip_l1     = 0U;
            sum->fast_clip_r1     = 0U;
            gb_u32 single_ow_flag = (!hi_rep_seen[0] && need_pigeon < 2U && out_hit_cnt <= 1U) ? 8U : 0U;
            gb_u32 se_pad = 0U;
            gb_u32 se_nc  = no_chim_flag;
            if (single_ow_flag != 0U && (no_chim_flag | tail_no_chim) == 0U && out_hit_cnt == 1U && out_sjdb_cnt == 0U && ow0_valid) {
                gb_u32 ow_ub = eval_ow0_se_kadane(0U, l_read);
                se_pad = 0x80000000U | (ow_ub & 0xFFFFU);
                if (ow_ub < 12U) se_nc = 1U;
                if (se_nc == 0U && mm_l <= 3U) {
                    if (c_l0 <= 16U && c_r0 <= 16U) {
                        tail_no_chim = 4U;
                    } else {
                        gb_u32 kt = (l_read > gb_u32(c_l0) + gb_u32(c_r0)) ? (l_read - gb_u32(c_l0) - gb_u32(c_r0)) : 0U;
                        gb_u32 m_sc_ub = (kt > 2U * gb_u32(mm_l)) ? (kt - 2U * gb_u32(mm_l)) : 0U;
                        gb_u32 drop_thr = (l_read > 20U) ? (l_read - 20U) : 0U;
                        gb_u32 max_allow_k = (drop_thr > m_sc_ub) ? (drop_thr - m_sc_ub) : 1U;
                        gb_u32 cl_ow = (s0_str == ow0_str) ? gb_u32(c_l0) : gb_u32(c_r0);
                        gb_u32 cr_ow = (s0_str == ow0_str) ? gb_u32(c_r0) : gb_u32(c_l0);
                        gb_u32 k0l = eval_ow0_se_anchored_ge17(cl_ow, false);
                        gb_u32 k0r = eval_ow0_se_anchored_ge17(cr_ow, true);
                        if (k0l < max_allow_k && k0r < max_allow_k) tail_no_chim = 4U;
                    }
                }
            }
            sum->fast_pad         = se_pad;
            sum->fast_pad2        = se_nc | tail_no_chim | single_ow_flag;
        } else {
            if (!has_g0[0] || !has_g0[1]) { sum->fast_pad = (hi_rep_seen[0] || hi_rep_seen[1]) ? ((out_anchor_cnt == 0U || single_mate_ow || single_mate_hr) ? 14U : 2U) : 15U; return; }
            gb_u64 g_left  = m_g0[0];
            gb_u64 g_right = m_g0[1];
            if ((g_left + gb_u64(len_L)) > sj_lim || (g_right + gb_u64(len_R)) > sj_lim) { sum->fast_pad = 9U; return; }
            gb_u64 raw_diff = (g_right >= g_left) ? (g_right - g_left) : (g_left - g_right);
            if (raw_diff > 580000ULL) { sum->fast_pad = 9U; return; }

            gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
            if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                         0U, g_left, len_L, mate_rmin[0], mate_rmax[0],
                                         vec64_enable, mm_l, c_l0, c_r0)) { sum->fast_pad = 10U; return; }
            if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                         r_off_R, g_right, len_R, mate_rmin[1], mate_rmax[1],
                                         vec64_enable, mm_r, c_l1, c_r1)) { sum->fast_pad = 10U; return; }

            if (hi_rep_seen[0] || hi_rep_seen[1]) { sum->fast_pad = (out_anchor_cnt == 0U || single_mate_ow || single_mate_hr) ? 14U : 2U; return; }
            if (gb_u32(mm_l) + gb_u32(mm_r) > 10U) { sum->fast_pad = 11U; return; }
            gb_u64 gL_c = g_left + gb_u64(c_l0);
            gb_u64 gR_c = g_right + gb_u64(c_l1);
            gb_u64 eL_c = g_left + gb_u64(len_L - c_r0);
            gb_u64 eR_c = g_right + gb_u64(len_R - c_r1);
            gb_u32 inv_flag = 0U;
            if (gL_c > gR_c || eL_c > eR_c) {
                if (gR_c + 120ULL < gL_c || eR_c + 120ULL < eL_c) { sum->fast_pad = 9U; return; }
                inv_flag = 2U;
            }
            gb_u64 min_g = (gL_c < gR_c) ? gL_c : gR_c;
            gb_u64 max_e = (eL_c > eR_c) ? eL_c : eR_c;
            gb_u64 span = (inv_flag == 0U && (g_right + gb_u64(len_R)) >= g_left && g_left <= g_right)
                        ? ((g_right + gb_u64(len_R)) - g_left) : (max_e - min_g);
            if (span > 580000ULL) { sum->fast_pad = 9U; return; }
            gb_u32 tot_mm_c = gb_u32(mm_l) + gb_u32(mm_r);
            gb_u32 tot_cl_c = gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1);
            if (!pigeon_ok(span <= 4096ULL, tot_mm_c, tot_cl_c, false)) {
                gb_u32 kept_c = (len_L + len_R > tot_cl_c) ? (len_L + len_R - tot_cl_c) : 0U;
                if (!(single_mate_ow && kept_c > sm_ow_ub + 12U + 2U * tot_mm_c)) { sum->fast_pad = 13U; return; }
            }

            sum->fast_ok          = 1U;
            sum->fast_str         = gb_u8(s0_str);
            sum->fast_g_left      = g_left;
            sum->fast_g_right     = g_right;
            sum->fast_len_left    = gb_u16(len_L);
            sum->fast_len_right   = gb_u16(len_R);
            sum->fast_mm_left     = mm_l;
            sum->fast_mm_right    = mm_r;
            sum->fast_novel_flags = 0U;
            sum->fast_sj_id0      = kNoSjId;
            sum->fast_sj_id1      = kNoSjId;
            sum->fast_sj_split0   = 0U;
            sum->fast_sj_split1   = 0U;
            sum->fast_t_span      = gb_u32(span);
            sum->fast_clip_l0     = c_l0;
            sum->fast_clip_r0     = c_r0;
            sum->fast_clip_l1     = c_l1;
            sum->fast_clip_r1     = c_r1;
            gb_u32 tail_no_chim = 0U;
            if (need_pigeon <= 1U && (gb_u32(mm_l) + gb_u32(mm_r)) <= 6U) {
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
            sum->fast_pad         = 0U;
            sum->fast_pad2        = no_chim_flag | inv_flag | tail_no_chim;
        }
    } else {
        gb_u16 novel_flags = (is_novel[0] ? gb_u16(sj_mot[0] & 3U) : gb_u16(0U)) |
                             (is_novel[1] ? gb_u16((sj_mot[1] & 3U) << 2U) : gb_u16(0U));
        gb_u8  ok_code     = any_novel_sj ? 4U : 2U;
        if (is_se) {
            if (!has_sj[0]) return;
            gb_u64 g_end = (sj_cnt[0] == 2U)
                ? (m_g2[0] + gb_u64(l_read - sj2_sp[0]))
                : (m_g1[0] + gb_u64(l_read - sj_sp[0]));
            if (g_end > sj_lim) return;
            gb_u8 mm_l = 0U, c_l0 = 0U, c_r0 = 0U;
            if (sj_cnt[0] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                            0U, l_read, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                            sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                            vec64_enable, mm_l, c_l0, c_r0)) return;
            } else {
                if (!check_spliced_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                           0U, l_read, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], is_novel[0],
                                           mate_rmin[0], mate_rmax[0], vec64_enable, mm_l, c_l0, c_r0)) return;
            }

            if (hi_rep_seen[0]) { sum->fast_pad = (out_anchor_cnt == 0U) ? 14U : 2U; return; }
            bool se_sj_low = !any_novel_sj && (g_end >= m_g0[0]) && ((g_end - m_g0[0]) <= 256ULL);
            if (!pigeon_ok(se_sj_low, gb_u32(mm_l), gb_u32(c_l0) + gb_u32(c_r0), any_novel_sj)) { sum->fast_pad = 13U; return; }
            gb_u32 tail_no_chim = 0U;
            if (need_pigeon <= 1U && mm_l <= 3U && !any_novel_sj) {
                gb_u32 tail_lo = (s0_str == 0U) ? gb_u32(c_l0) : gb_u32(c_r0);
                gb_u32 tail_hi = (s0_str == 0U) ? gb_u32(c_r0) : gb_u32(c_l0);
                bool lo_bad = (tail_lo > 0U) && has_out_in_range(0U, tail_lo);
                bool hi_bad = (tail_hi > 0U) && has_out_in_range(l_read - tail_hi, l_read);
                if (!lo_bad && !hi_bad) tail_no_chim = 4U;
            }
            if (!any_novel_sj && (c_l0 | c_r0) != 0U && (no_chim_flag | tail_no_chim) == 0U && out_hit_cnt > 1U &&
                (c_l0 >= 15U || c_r0 >= 15U || (gb_u32(c_l0) + gb_u32(c_r0) + 2U * gb_u32(mm_l)) >= 20U) &&
                sum->n_a <= 4096ULL) {
                sum->fast_pad = 13U;
                return;
            }
            sum->fast_ok          = ok_code;
            sum->fast_str         = gb_u8(s0_str);
            sum->fast_g_left      = m_g0[0];
            sum->fast_g_right     = m_g0[0];
            sum->fast_len_left    = gb_u16(l_read);
            sum->fast_len_right   = 0U;
            sum->fast_mm_left     = mm_l;
            sum->fast_mm_right    = 0U;
            sum->fast_novel_flags = novel_flags;
            sum->fast_sj_id0      = sj_id[0];
            sum->fast_sj_id1      = kNoSjId;
            sum->fast_sj_split0   = gb_u16(sj_sp[0]);
            sum->fast_sj_split1   = 0U;
            sum->fast_t_span      = l_read;
            sum->fast_clip_l0     = c_l0;
            sum->fast_clip_r0     = c_r0;
            sum->fast_clip_l1     = 0U;
            sum->fast_clip_r1     = 0U;
            gb_u32 single_ow_flag = (!hi_rep_seen[0] && need_pigeon < 2U && out_hit_cnt <= 1U && !any_novel_sj) ? 8U : 0U;
            gb_u32 se_pad = 0U;
            gb_u32 se_nc  = no_chim_flag;
            if (single_ow_flag != 0U && (no_chim_flag | tail_no_chim) == 0U && out_hit_cnt == 1U && out_sjdb_cnt == 0U && ow0_valid) {
                gb_u32 ow_ub = eval_ow0_se_kadane(0U, l_read);
                se_pad = 0x80000000U | (ow_ub & 0xFFFFU);
                if (ow_ub < 12U) se_nc = 1U;
                if (se_nc == 0U && mm_l <= 3U) {
                    gb_u32 kt = (l_read > gb_u32(c_l0) + gb_u32(c_r0)) ? (l_read - gb_u32(c_l0) - gb_u32(c_r0)) : 0U;
                    gb_u32 m_sc_ub = (kt + 2U * gb_u32(sj_cnt[0]) > 2U * gb_u32(mm_l)) ? (kt + 2U * gb_u32(sj_cnt[0]) - 2U * gb_u32(mm_l)) : 0U;
                    gb_u32 drop_thr = (l_read > 20U) ? (l_read - 20U) : 0U;
                    gb_u32 min_chim_lb = (m_sc_ub > 6U && (m_sc_ub - 6U) > drop_thr) ? (m_sc_ub - 6U) : drop_thr;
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
                    if (max_sub + ow_ub < min_chim_lb) {
                        if (c_l0 <= 16U && c_r0 <= 16U) {
                            tail_no_chim = 4U;
                        } else {
                            gb_u32 max_allow_k = (drop_thr > m_sc_ub) ? (drop_thr - m_sc_ub) : 1U;
                            gb_u32 cl_ow = (s0_str == ow0_str) ? gb_u32(c_l0) : gb_u32(c_r0);
                            gb_u32 cr_ow = (s0_str == ow0_str) ? gb_u32(c_r0) : gb_u32(c_l0);
                            gb_u32 k0l = eval_ow0_se_anchored_ge17(cl_ow, false);
                            gb_u32 k0r = eval_ow0_se_anchored_ge17(cr_ow, true);
                            if (k0l < max_allow_k && k0r < max_allow_k) tail_no_chim = 4U;
                        }
                    }
                }
            }
            sum->fast_pad         = se_pad;
            sum->fast_sj2_id0     = sj2_id[0];
            sum->fast_sj2_id1     = kNoSjId;
            sum->fast_sj2_split0  = gb_u16(sj2_sp[0]);
            sum->fast_sj2_split1  = 0U;
            sum->fast_pad2        = se_nc | tail_no_chim | single_ow_flag;
        } else {
            if (!has_g0[0] || !has_g0[1]) { sum->fast_pad = (hi_rep_seen[0] || hi_rep_seen[1]) ? ((out_anchor_cnt == 0U || single_mate_ow || single_mate_hr) ? 14U : 2U) : 15U; return; }
            gb_u64 L_beg = m_g0[0];
            gb_u64 L_end = (sj_cnt[0] == 2U) ? (m_g2[0] + gb_u64(len_L - sj2_sp[0]))
                         : has_sj[0]         ? (m_g1[0] + gb_u64(len_L - sj_sp[0]))
                                             : (m_g0[0] + gb_u64(len_L));
            gb_u64 R_beg = m_g0[1];
            gb_u64 R_end = (sj_cnt[1] == 2U) ? (m_g2[1] + gb_u64(len_R - sj2_sp[1]))
                         : has_sj[1]         ? (m_g1[1] + gb_u64(len_R - sj_sp[1]))
                                             : (m_g0[1] + gb_u64(len_R));

            if (L_end > sj_lim || R_end > sj_lim) { sum->fast_pad = 9U; return; }
            bool same_intron_1 = (sj_cnt[0] == 1U && sj_cnt[1] == 1U &&
                                  ((m_g0[0] + gb_u64(sj_sp[0])) == (m_g0[1] + gb_u64(sj_sp[1]))) && (m_g1[0] == m_g1[1]));
            bool spl_rt_ok = (L_beg > R_beg || L_end > R_end) &&
                             (R_beg + 120ULL >= L_beg && R_end + 120ULL >= L_end);
            if ((L_beg > R_beg || L_end > R_end) && !same_intron_1 && !spl_rt_ok) { sum->fast_pad = 9U; return; }

            gb_u64 t_span = 0ULL;
            if (spl_rt_ok && !same_intron_1) {
                t_span = 0ULL;
            } else if (sj_cnt[0] == 2U || sj_cnt[1] == 2U) {
                if (L_end <= R_beg) {
                    if ((R_beg - L_end) > 580000ULL) { sum->fast_pad = 9U; return; }
                    t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R);
                } else if (sj_cnt[0] == 2U && sj_cnt[1] == 2U) {
                    if (sj_id[0] == sj_id[1] && sj2_id[0] == sj2_id[1]) {
                        if (sj_sp[0] < sj_sp[1] || (len_R - sj2_sp[1]) < (len_L - sj2_sp[0])) { sum->fast_pad = 9U; return; }
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj2_sp[1]);
                    } else if (sj2_id[0] == sj_id[1]) {
                        if (sj2_sp[0] < sj_sp[1]) { sum->fast_pad = 9U; return; }
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else {
                        sum->fast_pad = 9U; return;
                    }
                } else if (sj_cnt[0] == 2U && sj_cnt[1] == 1U) {
                    if (sj2_id[0] == sj_id[1]) {
                        if (R_beg < m_g1[0] || (sj2_sp[0] - sj_sp[0]) < sj_sp[1] || (len_R - sj_sp[1]) < (len_L - sj2_sp[0])) { sum->fast_pad = 9U; return; }
                        t_span = gb_u64(sj2_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else if (R_beg >= m_g2[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                        t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                    } else {
                        sum->fast_pad = 9U; return;
                    }
                } else if (sj_cnt[0] == 1U && sj_cnt[1] == 2U) {
                    if (sj_id[0] == sj_id[1]) {
                        if (sj_sp[0] < sj_sp[1] || (len_L - sj_sp[0]) > (sj2_sp[1] - sj_sp[1])) { sum->fast_pad = 9U; return; }
                        t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]);
                    } else if (R_beg >= m_g1[0] && L_end <= m_g0[1] + gb_u64(sj_sp[1])) {
                        t_span = gb_u64(len_L) + (m_g0[1] + gb_u64(sj_sp[1]) - L_end) + gb_u64(len_R - sj_sp[1]);
                    } else {
                        sum->fast_pad = 9U; return;
                    }
                } else if (sj_cnt[0] == 2U && !has_sj[1]) {
                    if (R_beg < m_g2[0]) { sum->fast_pad = 9U; return; }
                    t_span = gb_u64(len_L) + (R_end - L_end);
                } else if (!has_sj[0] && sj_cnt[1] == 2U) {
                    if (L_end > m_g0[1] + gb_u64(sj_sp[1])) { sum->fast_pad = 9U; return; }
                    t_span = (R_beg - L_beg) + gb_u64(len_R);
                } else {
                    sum->fast_pad = 9U; return;
                }
            } else if (has_sj[0] && !has_sj[1]) {
                if (L_end > R_beg) {
                    if (R_beg < m_g1[0]) { sum->fast_pad = 9U; return; }
                    t_span = gb_u64(len_L) + (R_end - L_end);
                } else {
                    if ((R_beg - L_end) > 580000ULL) { sum->fast_pad = 9U; return; }
                    t_span = gb_u64(len_L) + (R_beg - L_end) + gb_u64(len_R);
                }
            } else if (!has_sj[0] && has_sj[1]) {
                gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                if (L_end > R_beg) {
                    if (L_end > R_d_end) { sum->fast_pad = 9U; return; }
                    t_span = (R_beg - L_beg) + gb_u64(len_R);
                } else {
                    if ((R_beg - L_end) > 580000ULL) { sum->fast_pad = 9U; return; }
                    t_span = (R_beg - L_beg) + gb_u64(len_R);
                }
            } else {
                if (same_intron_1) {
                    t_span = gb_u64(sj_sp[0]) + gb_u64(len_R - sj_sp[1]);
                } else {
                    gb_u64 R_d_end = m_g0[1] + gb_u64(sj_sp[1]);
                    if (R_beg < m_g1[0] || L_end > R_d_end) { sum->fast_pad = 9U; return; }
                    if (L_end < R_beg && (R_beg - L_end) > 580000ULL) { sum->fast_pad = 9U; return; }
                    t_span = gb_u64(sj_sp[0]) + (R_d_end - m_g1[0]) + gb_u64(len_R - sj_sp[1]);
                }
            }

            gb_u8 mm_l = 0U, mm_r = 0U, c_l0 = 0U, c_r0 = 0U, c_l1 = 0U, c_r1 = 0U;
            if (sj_cnt[0] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                            0U, len_L, sj_sp[0], sj2_sp[0], m_g0[0], m_g1[0], m_g2[0],
                                            sj_mot[0], sj2_mot[0], mate_rmin[0], mate_rmax[0],
                                            vec64_enable, mm_l, c_l0, c_r0)) { sum->fast_pad = 10U; return; }
            } else if (has_sj[0]) {
                if (!check_spliced_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                           0U, len_L, sj_sp[0], m_g0[0], m_g1[0], sj_mot[0], is_novel[0],
                                           mate_rmin[0], mate_rmax[0], vec64_enable, mm_l, c_l0, c_r0)) { sum->fast_pad = 10U; return; }
            } else {
                if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                             0U, m_g0[0], len_L, mate_rmin[0], mate_rmax[0],
                                             vec64_enable, mm_l, c_l0, c_r0)) { sum->fast_pad = 10U; return; }
            }
            if (sj_cnt[1] == 2U) {
                if (!check_spliced2_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                            r_off_R, len_R, sj_sp[1], sj2_sp[1], m_g0[1], m_g1[1], m_g2[1],
                                            sj_mot[1], sj2_mot[1], mate_rmin[1], mate_rmax[1],
                                            vec64_enable, mm_r, c_l1, c_r1)) { sum->fast_pad = 10U; return; }
            } else if (has_sj[1]) {
                if (!check_spliced_mate_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                           r_off_R, len_R, sj_sp[1], m_g0[1], m_g1[1], sj_mot[1], is_novel[1],
                                           mate_rmin[1], mate_rmax[1], vec64_enable, mm_r, c_l1, c_r1)) { sum->fast_pad = 10U; return; }
            } else {
                if (!check_contig_segment_mm(meta, g1_base, seq_base, read_off, l_read, s0_str,
                                             r_off_R, m_g0[1], len_R, mate_rmin[1], mate_rmax[1],
                                             vec64_enable, mm_r, c_l1, c_r1)) { sum->fast_pad = 10U; return; }
            }

            if (hi_rep_seen[0] || hi_rep_seen[1]) { sum->fast_pad = (out_anchor_cnt == 0U || single_mate_ow || single_mate_hr) ? 14U : 2U; return; }
            gb_u32 pair_mm_lim = any_novel_sj ? 2U : 10U;
            gb_u32 tot_mm_s = gb_u32(mm_l) + gb_u32(mm_r);
            gb_u32 tot_cl_s = gb_u32(c_l0) + gb_u32(c_r0) + gb_u32(c_l1) + gb_u32(c_r1);
            if (tot_mm_s > pair_mm_lim) { sum->fast_pad = 11U; return; }
            if (any_novel_sj && tot_cl_s != 0U) { sum->fast_pad = 10U; return; }
            bool pe_sj_low = !any_novel_sj && (R_end >= L_beg) && ((R_end - L_beg) <= 256ULL);
            if (!pigeon_ok(pe_sj_low, tot_mm_s, tot_cl_s, any_novel_sj)) {
                gb_u32 kept_s = (len_L + len_R > tot_cl_s) ? (len_L + len_R - tot_cl_s) : 0U;
                if (!(!any_novel_sj && single_mate_ow && kept_s > sm_ow_ub + 12U + 2U * tot_mm_s)) { sum->fast_pad = 13U; return; }
            }
            gb_u64 L_beg_c = m_g0[0] + gb_u64(c_l0);
            gb_u64 L_end_c = L_end - gb_u64(c_r0);
            gb_u64 R_beg_c = m_g0[1] + gb_u64(c_l1);
            gb_u64 R_end_c = R_end - gb_u64(c_r1);
            gb_u32 inv_flag = 0U;
            if (L_beg_c > R_beg_c || L_end_c > R_end_c || (spl_rt_ok && !same_intron_1)) {
                if (R_beg_c + 120ULL < L_beg_c || R_end_c + 120ULL < L_end_c) { sum->fast_pad = 9U; return; }
                inv_flag = 2U;
            }

            sum->fast_ok          = ok_code;
            sum->fast_str         = gb_u8(s0_str);
            sum->fast_g_left      = m_g0[0];
            sum->fast_g_right     = m_g0[1];
            sum->fast_len_left    = gb_u16(len_L);
            sum->fast_len_right   = gb_u16(len_R);
            sum->fast_mm_left     = mm_l;
            sum->fast_mm_right    = mm_r;
            sum->fast_novel_flags = novel_flags;
            sum->fast_sj_id0      = sj_id[0];
            sum->fast_sj_id1      = sj_id[1];
            sum->fast_sj_split0   = gb_u16(sj_sp[0]);
            sum->fast_sj_split1   = gb_u16(sj_sp[1]);
            sum->fast_t_span      = gb_u32(t_span);
            sum->fast_clip_l0     = c_l0;
            sum->fast_clip_r0     = c_r0;
            sum->fast_clip_l1     = c_l1;
            sum->fast_clip_r1     = c_r1;
            sum->fast_pad         = 0U;
            sum->fast_sj2_id0     = sj2_id[0];
            sum->fast_sj2_id1     = sj2_id[1];
            sum->fast_sj2_split0  = gb_u16(sj2_sp[0]);
            gb_u32 tail_no_chim = 0U;
            if (need_pigeon <= 1U && !any_novel_sj && (gb_u32(mm_l) + gb_u32(mm_r)) <= 6U) {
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
            sum->fast_sj2_split1  = gb_u16(sj2_sp[1]);
            sum->fast_pad2        = no_chim_flag | inv_flag | tail_no_chim;
        }
    }
}

template <typename ArrView, typename SumPtr>
GPUBIO_INLINE void try_certify_fast_contig_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_DEV const SjdbEntry* sj_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read,
    gb_u32 l_m0,
    bool vec64_enable,
    GPUBIO_DEV const SeedPiece* seeds,
    SumPtr sum)
{
    gb_u64 out_cov[5];
    try_certify_fast_contig_t_ex(
        meta, sa_view, g1_base, sj_table, seq_base,
        read_off, l_read, l_m0, vec64_enable, seeds, sum, out_cov);
}

// Fast exact-unique full-length probe with 25-bp capped neighbor LCP certification (for Pass-0 4-Probe Pre-Pass)
template <typename ArrView>
GPUBIO_INLINE bool eval_exact_unique_probe_lcp_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_THREAD const ArrView& sai_view,
    GPUBIO_CONST gb_u64* sai_start_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 piece_start,
    gb_u32 piece_len,
    bool dirR,
    bool vec64_enable,
    gb_u32 max_lcp_lim,
    GPUBIO_THREAD gb_u64& out_sa_idx)
{
    gb_u64 n_rep = 0ULL;
    gb_u32 max_l = 0U, nbr_lcp = 999U;
    gb_u64 ind_se[2] = {0ULL, 0ULL};
    eval_one_offset_probe_t(meta, g1_base, sa_view, sai_view, sai_start_table,
                            seq_base, read_off, piece_start, piece_len, dirR, vec64_enable,
                            n_rep, max_l, ind_se, nbr_lcp);
    if (n_rep != 1ULL || max_l != piece_len || nbr_lcp >= max_lcp_lim) return false;
    out_sa_idx = ind_se[0];
    return true;
}

template <typename ArrView>
GPUBIO_INLINE void map_one_read_seeds_ex_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_CONST SeedSearchParams& params,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_THREAD const ArrView& sai_view,
    GPUBIO_CONST gb_u64* sai_start_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read_packed,
    bool vec64_enable,
    GPUBIO_TG SeedSlot16* tg_slots,
    GPUBIO_DEV SeedPiece* out_seeds,
    GPUBIO_THREAD ReadSeedSummary& sum,
    bool run_inline_certify = true,
    GPUBIO_DEV const SjdbEntry* sj_table = nullptr)
{
    gb_u32 l_read = l_read_packed & 0xFFFFU;
    gb_u32 l_m0   = l_read_packed >> 16U;
    if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;

    SeedSearchAccum acc;
    init_seed_accum(acc);

    bool tg_spilled = (tg_slots == nullptr);
    GPUBIO_DEV const gb_u8* read_seq = seq_base + read_off;

    gb_u16 split_start[kMaxSplits];
    gb_u16 split_len[kMaxSplits];
    gb_u8  split_frag[kMaxSplits];
    gb_u32 n_split = 0U;

    if (l_read > 0U) {
        n_split = quality_split_op(read_seq, l_read, params.max_n_split, params.seed_split_min,
                                   split_start, split_len, split_frag);
    }

    gb_u32 over_cap = (l_read > 1U) ? gb_u32(params.seed_search_start_lmax_over * float(l_read - 1U)) : 0U;
    gb_u32 seed_search_start_lmax = min_u32(params.seed_search_start_lmax, over_cap);

    for (gb_u32 ip = 0U; ip < n_split; ++ip) {
        gb_u32 sp_start = gb_u32(split_start[ip]);
        gb_u32 sp_len   = gb_u32(split_len[ip]);
        gb_u32 sp_frag  = gb_u32(split_frag[ip]);

        gb_u32 n_start = (params.seed_search_start_lmax > 0U && seed_search_start_lmax < sp_len)
            ? (sp_len / seed_search_start_lmax + 1U)
            : 1U;
        gb_u32 l_start = sp_len / n_start;
        bool flag_dir_map = true;

        for (gb_u32 i_dir = 0U; i_dir < 2U; ++i_dir) {
            for (gb_u32 i_start = 0U; i_start < n_start; ++i_start) {
                if (flag_dir_map || i_start > 0U) {
                    gb_u32 l_mapped = 0U;
                    while (i_start * l_start + l_mapped + params.seed_map_min < sp_len) {
                        gb_u32 shift = (i_dir == 0U)
                            ? (sp_start + i_start * l_start + l_mapped)
                            : (sp_start + sp_len - i_start * l_start - 1U - l_mapped);
                        gb_u32 seed_len = sp_len - l_mapped - i_start * l_start;
                        gb_u32 L = 0U;
                        max_mappable_length_2strands_t(
                            meta, params, g1_base, sa_view, sai_view, sai_start_table,
                            seq_base, read_off, shift, seed_len, i_dir, sp_frag, vec64_enable,
                            L, tg_slots, tg_spilled, out_seeds, acc);
                        if (acc.overflow) {
                            write_seed_accum_full_zero_fast(acc, &sum);
                            return;
                        }

                        if (i_dir == 0U && i_start == 0U && l_mapped == 0U && (shift + L == sp_len)) {
                            flag_dir_map = false;
                        }
                        if (L == 0U) L = 1U;
                        l_mapped += L;
                    }
                }

                if (params.seed_search_lmax > 0U) {
                    gb_u32 shift = (i_dir == 0U)
                        ? (sp_start + i_start * l_start)
                        : (sp_start + sp_len - i_start * l_start - 1U);
                    gb_u32 rem = (i_dir == 0U) ? (sp_start + sp_len - shift) : (shift + 1U);
                    gb_u32 seed_len = min_u32(params.seed_search_lmax, rem);
                    gb_u32 L = 0U;
                    max_mappable_length_2strands_t(
                        meta, params, g1_base, sa_view, sai_view, sai_start_table,
                        seq_base, read_off, shift, seed_len, i_dir, sp_frag, vec64_enable,
                        L, tg_slots, tg_spilled, out_seeds, acc);
                    if (acc.overflow) {
                        write_seed_accum_full_zero_fast(acc, &sum);
                        return;
                    }
                }
            }
        }
    }

    if (!tg_spilled && acc.n_p > 0U) {
        for (gb_u32 k = 0U; k < acc.n_p; ++k) {
            SeedPiece sp;
            sp.sa_start   = tg_slots[k].sa_start;
            sp.nrep_flags = tg_slots[k].nrep_flags;
            sp.r_start    = tg_slots[k].r_start;
            sp.length     = tg_slots[k].length;
            out_seeds[k]  = sp;
        }
    }

    write_seed_accum_full_zero_fast(acc, &sum);

    if (run_inline_certify) {
        try_certify_fast_contig_t(meta, sa_view, g1_base, sj_table, seq_base, read_off, l_read, l_m0, vec64_enable, out_seeds, &sum);
    }
}

// Stage-1 Forward-Only (i_dir==0) Seed Search + Disjoint-Block Pigeonhole 0-MM Certification (Zero Wasted Work!)
// Writes directly to GPUBIO_DEV ReadSeedSummary* ONLY after binary search completes (saves 28 live VGPRs!).
// Returns true if certified fast_ok==1 (skips Stage-2 reverse probes & certify_contig completely!)
template <bool IsMergedSE = false, typename ArrView, typename MemoPtr>
GPUBIO_INLINE bool map_one_read_seeds_stage1_fwd_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_CONST SeedSearchParams& params,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_THREAD const ArrView& sai_view,
    GPUBIO_CONST gb_u64* sai_start_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read_packed,
    bool vec64_enable,
    GPUBIO_DEV SeedPiece* out_seeds,
    GPUBIO_DEV ReadSeedSummary* out_sum,
    MemoPtr memo_pu0,
    MemoPtr memo_u1)
{
    gb_u32 l_read = l_read_packed & 0xFFFFU;
    init_summary_stats_only(out_sum);
    if (l_read == 0U) {
        write_stage1_sum_zero_fast(0U, 0U, 0U, out_sum);
        return false;
    }

    memo_pu0[4] = 0U; // acc_p_u0
    memo_pu0[5] = 0U; // acc_u1
    memo_pu0[6] = 0U; // acc_ul
    {
        gb_u32 fl0 = 4U;
        if (IsMergedSE) {
            if (l_read >= 150U) fl0 |= 2U;
        } else {
            gb_u32 lm0 = l_read_packed >> 16U;
            if (lm0 == 0U || lm0 > l_read) lm0 = l_read;
            bool is_se = (lm0 >= l_read);
            gb_u32 lm1 = (!is_se && l_read > lm0 + 1U) ? (l_read - lm0 - 1U) : 0U;
            if (!is_se && lm0 >= 20U && lm1 >= 20U) fl0 |= 1U;
            if (is_se && l_read >= 150U)            fl0 |= 2U;
        }
        memo_pu0[7] = fl0; // s1_fl
    }
    memo_u1[4] = 0U; // skip_rev0_mask
    memo_u1[5] = 0U; // skip_rev_starts_mask
    memo_u1[7] = 0U; // iR | (ip << 16) | (i_frag << 24)

    gb_u32 over_cap = (l_read > 1U) ? gb_u32(params.seed_search_start_lmax_over * float(l_read - 1U)) : 0U;
    gb_u32 seed_search_start_lmax = min_u32(params.seed_search_start_lmax, over_cap);
    gb_u32 split_cap = min_u32(params.max_n_split, kMaxSplits);

    while (true) {
        gb_u32 st7 = memo_u1[7];
        gb_u32 iR = st7 & 0xFFFFU;
        gb_u32 ip = (st7 >> 16U) & 0xFFU;
        gb_u32 i_frag = st7 >> 24U;
        if (iR >= l_read || ip >= split_cap) break;
        while (iR < l_read && seq_base[read_off + gb_u64(iR)] > 3U) {
            if (!IsMergedSE && seq_base[read_off + gb_u64(iR)] == kMarkFragSpacerBase) ++i_frag;
            ++iR;
        }
        if (iR == l_read) { memo_u1[7] = iR | (ip << 16U) | (i_frag << 24U); break; }
        gb_u32 sp_start = iR;
        while (iR + 8U <= l_read) {
            gb_u64 hi = load_u64_aligned_funnel(seq_base, read_off + gb_u64(iR)) & 0xFCFCFCFCFCFCFCFCULL;
            if (hi != 0ULL) { iR += (ctz64_op(hi) >> 3U); break; }
            iR += 8U;
        }
        while (iR < l_read && seq_base[read_off + gb_u64(iR)] <= 3U) ++iR;
        gb_u32 sp_len = iR - sp_start;
        if (sp_len < params.seed_split_min) { memo_u1[7] = iR | (ip << 16U) | (i_frag << 24U); continue; }
        gb_u32 sp_frag = i_frag;
        memo_u1[7] = iR | ((ip + 1U) << 16U) | (i_frag << 24U);

        gb_u32 s1_fl = memo_pu0[7];
        if (IsMergedSE) {
            if ((s1_fl & 2U) != 0U) {
                if (ip != 0U || sp_start != 0U || sp_len != l_read) s1_fl &= ~2U;
            }
        } else if ((s1_fl & 3U) != 0U) {
            gb_u32 lm0 = l_read_packed >> 16U;
            if (lm0 == 0U || lm0 > l_read) lm0 = l_read;
            gb_u32 lm1 = (l_read > lm0 + 1U) ? (l_read - lm0 - 1U) : 0U;
            if (ip == 0U) {
                if ((s1_fl & 1U) && (sp_start != 0U || sp_len != lm0 || sp_frag != 0U)) s1_fl &= ~1U;
                if ((s1_fl & 2U) && (sp_start != 0U || sp_len != l_read || sp_frag != 0U)) s1_fl &= ~2U;
            } else if (ip == 1U) {
                if ((s1_fl & 1U) && (sp_start != lm0 + 1U || sp_len != lm1 || sp_frag != 1U)) s1_fl &= ~1U;
                s1_fl &= ~2U;
            } else {
                s1_fl &= ~3U;
            }
        }

        gb_u32 n_start = (params.seed_search_start_lmax > 0U && seed_search_start_lmax < sp_len)
            ? (sp_len / seed_search_start_lmax + 1U)
            : 1U;
        gb_u32 l_start = sp_len / n_start;
        if (n_start < 4U) s1_fl &= ~3U;
        s1_fl &= ~8U;
        if (params.seed_map_min >= sp_len) s1_fl &= ~7U;
        memo_pu0[7] = s1_fl;

        memo_u1[6] = 0U;
        for (gb_u32 i_start = 0U; i_start < n_start; ++i_start) {
            gb_u32 l_mapped = 0U;
            gb_u32 mc = memo_u1[6] & 0xFFU;
            gb_u32 msp = (i_start + 1U < n_start) ? ((i_start + 1U) * l_start) : 0xFFFFU;
            memo_u1[6] = mc | (mc << 8U) | (msp << 16U);
            while (i_start * l_start + l_mapped + params.seed_map_min < sp_len) {
                const bool is_pos0 = (i_start == 0U && l_mapped == 0U);
                gb_u32 pos = i_start * l_start + l_mapped;
                gb_u32 st6 = memo_u1[6];
                gb_u32 memo_cnt = st6 & 0xFFU;
                gb_u32 rec_start = (st6 >> 8U) & 0xFFU;
                gb_u32 min_store_pos = st6 >> 16U;
                if (i_start > 0U && rec_start > 0U) {
                    bool memo_hit = false;
                    for (gb_u32 mi = 0U; mi < rec_start; ++mi) {
                        if ((memo_pu0[mi] & 0xFFFFU) == pos) {
                            gb_u32 du0 = memo_pu0[mi] >> 16U;
                            gb_u32 du1 = memo_u1[mi];
                            memo_pu0[4] += (du0 << 16U);
                            memo_pu0[5] += du1;
                            memo_pu0[7] &= ~3U;
                            memo_hit = true;
                            break;
                        }
                    }
                    if (memo_hit) break;
                }
                if (!is_pos0 && pos >= min_store_pos && memo_cnt < 4U) {
                    memo_pu0[memo_cnt] = (pos & 0xFFFFU) | (memo_pu0[4] & 0xFFFF0000U);
                    memo_u1[memo_cnt]  = memo_pu0[5];
                    memo_u1[6] = (memo_cnt + 1U) | (rec_start << 8U) | (min_store_pos << 16U);
                }
                gb_u32 shift    = sp_start + pos;
                gb_u32 seed_len = sp_len - pos;
                gb_u64 n_rep = 0ULL;
                gb_u32 L = 0U, nbr_lcp = 999U;
                gb_u64 ind_se[2] = {0ULL, 0ULL};
                bool kfm = (!is_pos0 && ((memo_pu0[7] & 8U) != 0U) && l_mapped == 0U);
                eval_one_offset_probe_t<2, 1, 1>(
                    meta, g1_base, sa_view, sai_view, sai_start_table,
                    seq_base, read_off, shift, seed_len, true, vec64_enable,
                    n_rep, L, ind_se, nbr_lcp, kfm, is_pos0);
                gb_u32 acc_p_u0 = memo_pu0[4], acc_u1 = memo_pu0[5], acc_ul = memo_pu0[6];
                store_aligns_direct_t(params, 0U, shift, n_rep, L, ind_se[0], sp_frag, out_seeds, out_sum, acc_p_u0, acc_u1, acc_ul);
                memo_pu0[4] = acc_p_u0; memo_pu0[5] = acc_u1; memo_pu0[6] = acc_ul;
                if ((acc_p_u0 & 0xFF00U) != 0U) {
                    write_stage1_sum_zero_fast(acc_p_u0, acc_u1, acc_ul, out_sum);
                    return false;
                }
                gb_u32 cur_fl = memo_pu0[7];
                if (is_pos0) {
                    gb_u32 cur_ip = ((memo_u1[7] >> 16U) & 0xFFU) - 1U;
                    if (cur_ip < 4U && n_rep == 1ULL) {
                        gb_u32 srm = memo_u1[5];
                        for (gb_u32 rs = 0U; rs < n_start && rs < 8U; ++rs) {
                            gb_u32 rlen = sp_len - rs * l_start;
                            if (rlen <= L && nbr_lcp < rlen) {
                                srm |= (1U << (cur_ip * 8U + rs));
                            }
                        }
                        memo_u1[5] = srm;
                    }
                    if (L == sp_len) {
                        cur_fl |= 8U;
                        if (cur_ip < 15U) memo_u1[4] |= (1U << cur_ip);
                        gb_u32 min_rev_len = sp_len - (n_start - 1U) * l_start;
                        if (n_rep == 1ULL && nbr_lcp < min_rev_len && cur_ip < 15U) {
                            memo_u1[4] |= (1U << (16U + cur_ip));
                        } else {
                            cur_fl &= ~4U;
                        }
                    } else {
                        // Exact Vanilla STAR 2.7.11b parity (ReadAlign_mapOneRead.cpp:72: Shift+L == splitR[1][ip])
                        if ((shift + L) == sp_len && cur_ip < 15U) memo_u1[4] |= (1U << cur_ip);
                        cur_fl &= ~4U;
                    }
                    if ((cur_fl & 3U) != 0U && cur_ip < 2U) {
                        if (cur_ip == 0U) out_sum->fast_g_left = ind_se[0];
                        else out_sum->fast_g_right = ind_se[0];
                    }
                    if ((cur_fl & 3U) != 0U) {
                        if (n_rep != 1ULL || L != sp_len || nbr_lcp >= (sp_len - (n_start - 1U) * l_start)) {
                            cur_fl &= ~3U;
                        }
                    }
                    memo_pu0[7] = cur_fl;
                } else if ((cur_fl & 3U) != 0U) {
                    if (l_mapped != 0U || n_rep != 1ULL || L != seed_len) {
                        memo_pu0[7] = cur_fl & ~3U;
                    }
                }
                if (L == 0U) L = 1U;
                l_mapped += L;
            }
            gb_u32 st6e = memo_u1[6];
            gb_u32 mce = st6e & 0xFFU;
            gb_u32 rse = (st6e >> 8U) & 0xFFU;
            gb_u32 a_p = memo_pu0[4], a_u1 = memo_pu0[5];
            for (gb_u32 mi = rse; mi < mce; ++mi) {
                gb_u32 p_lo = memo_pu0[mi] & 0xFFFFU;
                gb_u32 du0  = gb_u32(gb_u16((a_p >> 16U) - (memo_pu0[mi] >> 16U)));
                memo_pu0[mi] = p_lo | (du0 << 16U);
                memo_u1[mi] = a_u1 - memo_u1[mi];
            }
        }
    }
    gb_u32 ip_tot = (memo_u1[7] >> 16U) & 0xFFU;
    gb_u32 s1_fl  = memo_pu0[7];
    gb_u32 acc_p_u0 = memo_pu0[4], acc_u1 = memo_pu0[5], acc_ul = memo_pu0[6];
    if (ip_tot != 2U) s1_fl &= ~1U;
    if (ip_tot != 1U) s1_fl &= ~2U;

    gb_u64 sm0 = ((s1_fl & 3U) != 0U) ? out_sum->fast_g_left : 0ULL;
    gb_u64 sm1 = ((s1_fl & 1U) != 0U) ? out_sum->fast_g_right : 0ULL;
    write_stage1_sum_zero_fast(acc_p_u0, acc_u1, acc_ul, out_sum);

    if (!IsMergedSE && (s1_fl & 1U) != 0U && (acc_p_u0 & 0xFF00U) == 0U) {
        gb_u32 l_m0 = l_read_packed >> 16U;
        if (l_m0 == 0U || l_m0 > l_read) l_m0 = l_read;
        gb_u32 l_m1 = (l_read > l_m0 + 1U) ? (l_read - l_m0 - 1U) : 0U;
        gb_u64 raw0 = packed_read_any(sa_view, sm0, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
        gb_u64 raw1 = packed_read_any(sa_view, sm1, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
        gb_u32 st0  = gb_u32(raw0 >> meta.g_strand_bit);
        gb_u32 st1  = gb_u32(raw1 >> meta.g_strand_bit);
        if (st0 == st1) {
            gb_u64 a0 = raw0 & meta.g_strand_mask;
            gb_u64 a1 = raw1 & meta.g_strand_mask;
            bool ok01 = true;
            if (st0 == 1U) {
                if (meta.n_genome < gb_u64(l_m0) + a0 || meta.n_genome < gb_u64(l_m1) + a1) ok01 = false;
                else { a0 = meta.n_genome - (gb_u64(l_m0) + a0); a1 = meta.n_genome - (gb_u64(l_m1) + a1); }
            }
            if (ok01) {
                gb_u64 sj_lim  = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
                gb_u64 g_left  = (st0 == 0U) ? a0 : a1;
                gb_u64 g_right = (st0 == 0U) ? a1 : a0;
                gb_u32 len_L   = (st0 == 0U) ? l_m0 : l_m1;
                gb_u32 len_R   = (st0 == 0U) ? l_m1 : l_m0;
                if (g_left + gb_u64(len_L) <= sj_lim && g_right + gb_u64(len_R) <= sj_lim &&
                    g_left <= g_right && (g_left + gb_u64(len_L)) <= (g_right + gb_u64(len_R))) {
                    gb_u64 span = (g_right + gb_u64(len_R)) - g_left;
                    if (span <= 580000ULL) {
                        out_sum->fast_g_left = g_left; out_sum->fast_g_right = g_right;
                        out_sum->fast_len_left = gb_u16(len_L); out_sum->fast_len_right = gb_u16(len_R);
                        out_sum->fast_ok = 1U; out_sum->fast_str = gb_u8(st0);
                        out_sum->fast_t_span = gb_u32(span);
                        out_sum->fast_pad2 = 1U;
                        return true;
                    }
                }
            }
        }
    } else if ((s1_fl & 2U) != 0U && (acc_p_u0 & 0xFF00U) == 0U) {
        gb_u64 raw0 = packed_read_any(sa_view, sm0, meta.sa_word_bits, meta.shard_shift, meta.shard_mask);
        gb_u32 st0  = gb_u32(raw0 >> meta.g_strand_bit);
        gb_u64 a0   = raw0 & meta.g_strand_mask;
        bool ok0    = true;
        if (st0 == 1U) {
            if (meta.n_genome < gb_u64(l_read) + a0) ok0 = false;
            else a0 = meta.n_genome - (gb_u64(l_read) + a0);
        }
        gb_u64 sj_lim = (meta.sj_g_start > 0ULL) ? meta.sj_g_start : meta.n_genome;
        if (ok0 && (a0 + gb_u64(l_read)) <= sj_lim) {
            out_sum->fast_g_left = a0; out_sum->fast_g_right = a0;
            out_sum->fast_len_left = gb_u16(l_read); out_sum->fast_len_right = 0U;
            out_sum->fast_ok = 1U; out_sum->fast_str = gb_u8(st0);
            out_sum->fast_t_span = l_read;
            out_sum->fast_pad2 = 4U; // 0 MM, 0 clip -> tail_no_chim exact!
            return true;
        }
    }

    gb_u32 skip_rev0_mask = memo_u1[4];
    if (ip_tot > 0U && ((s1_fl & 4U) != 0U)) {
        skip_rev0_mask |= 0x80000000U;
    } else {
        out_sum->fast_t_span = memo_u1[5];
    }
    out_sum->fast_pad = skip_rev0_mask;
    return false;
}

// Stage-2 Reverse-Only (i_dir==1) Resume Seed Search (completes exact STAR SeedPiece[] for Stage-1 misses!)
template <bool IsMergedSE = false, gb_u32 MemoCap = 4U, typename ArrView, typename MemoPtr>
GPUBIO_INLINE void map_one_read_seeds_stage2_rev_t(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_CONST SeedSearchParams& params,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ArrView& sa_view,
    GPUBIO_THREAD const ArrView& sai_view,
    GPUBIO_CONST gb_u64* sai_start_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read_packed,
    bool vec64_enable,
    GPUBIO_DEV SeedPiece* out_seeds,
    GPUBIO_DEV ReadSeedSummary* out_sum,
    MemoPtr memo_pu0,
    MemoPtr memo_u1)
{
    if (out_sum->overflow != 0U) return;
    gb_u32 skip_rev0_mask = out_sum->fast_pad;
    gb_u32 skip_rev_starts_mask = out_sum->fast_t_span;
    out_sum->fast_pad = 0U;
    out_sum->fast_t_span = 0U;
    if ((skip_rev0_mask & 0x80000000U) != 0U) return;

    gb_u32 l_read = l_read_packed & 0xFFFFU;
    if (l_read == 0U) return;

    gb_u32 acc_p_u0 = (gb_u32(out_sum->n_p) & 0xFFU) | ((gb_u32(out_sum->n_um0) & 0xFFFFU) << 16U);
    gb_u32 acc_u1   = gb_u32(out_sum->n_um1);
    gb_u32 acc_ul   = (gb_u32(out_sum->uniq_lmax) << 16U) | (gb_u32(out_sum->uniq_lmax_ind) & 0xFFFFU);

    gb_u32 over_cap = (l_read > 1U) ? gb_u32(params.seed_search_start_lmax_over * float(l_read - 1U)) : 0U;
    gb_u32 seed_search_start_lmax = min_u32(params.seed_search_start_lmax, over_cap);

    gb_u32 iR = 0U, ip = 0U, i_frag = 0U;
    gb_u32 split_cap = min_u32(params.max_n_split, kMaxSplits);
    while (iR < l_read && ip < split_cap) {
        while (iR < l_read && seq_base[read_off + gb_u64(iR)] > 3U) {
            if (!IsMergedSE && seq_base[read_off + gb_u64(iR)] == kMarkFragSpacerBase) ++i_frag;
            ++iR;
        }
        if (iR == l_read) break;
        gb_u32 sp_start = iR;
        while (iR + 8U <= l_read) {
            gb_u64 hi = load_u64_aligned_funnel(seq_base, read_off + gb_u64(iR)) & 0xFCFCFCFCFCFCFCFCULL;
            if (hi != 0ULL) { iR += (ctz64_op(hi) >> 3U); break; }
            iR += 8U;
        }
        while (iR < l_read && seq_base[read_off + gb_u64(iR)] <= 3U) ++iR;
        gb_u32 sp_len = iR - sp_start;
        if (sp_len < params.seed_split_min) continue;
        gb_u32 sp_frag = IsMergedSE ? 0U : i_frag;

        if (ip < 15U && ((skip_rev0_mask >> (16U + ip)) & 1U) != 0U) {
            ++ip;
            continue;
        }
        gb_u32 n_start = (params.seed_search_start_lmax > 0U && seed_search_start_lmax < sp_len)
            ? (sp_len / seed_search_start_lmax + 1U)
            : 1U;
        gb_u32 l_start = sp_len / n_start;
        bool flag_dir_map = (ip >= 15U) || (((skip_rev0_mask >> ip) & 1U) == 0U);

        gb_u32 memo_cnt = 0U;
        for (gb_u32 i_start = 0U; i_start < n_start; ++i_start) {
            if ((flag_dir_map || i_start > 0U) &&
                !(ip < 4U && i_start < 8U && ((skip_rev_starts_mask >> (ip * 8U + i_start)) & 1U) != 0U)) {
                gb_u32 l_mapped = 0U;
                gb_u32 rec_start = memo_cnt;
                gb_u32 min_store_pos = (i_start + 1U < n_start) ? ((i_start + 1U) * l_start) : 0xFFFFU;
                while (i_start * l_start + l_mapped + params.seed_map_min < sp_len) {
                    gb_u32 pos = i_start * l_start + l_mapped;
                    if (rec_start > 0U) {
                        bool memo_hit = false;
                        for (gb_u32 mi = 0U; mi < rec_start; ++mi) {
                            if ((memo_pu0[mi] & 0xFFFFU) == pos) {
                                gb_u32 du0 = memo_pu0[mi] >> 16U;
                                gb_u32 du1 = memo_u1[mi];
                                acc_p_u0 += (du0 << 16U);
                                acc_u1   += du1;
                                memo_hit = true;
                                break;
                            }
                        }
                        if (memo_hit) break;
                    }
                    if (pos >= min_store_pos && memo_cnt < MemoCap) {
                        memo_pu0[memo_cnt] = (pos & 0xFFFFU) | (acc_p_u0 & 0xFFFF0000U);
                        memo_u1[memo_cnt]  = acc_u1;
                        ++memo_cnt;
                    }
                    gb_u32 shift    = sp_start + sp_len - 1U - pos;
                    gb_u32 seed_len = sp_len - pos;
                    gb_u64 n_rep = 0ULL;
                    gb_u32 L = 0U, nbr_lcp = 999U;
                    gb_u64 ind_se[2] = {0ULL, 0ULL};
                    eval_one_offset_probe_t<false, 0, 1>(
                        meta, g1_base, sa_view, sai_view, sai_start_table,
                        seq_base, read_off, shift, seed_len, false, vec64_enable,
                        n_rep, L, ind_se, nbr_lcp, (!flag_dir_map && sp_start == 0U && l_mapped == 0U));
                    store_aligns_direct_t(params, 1U, shift, n_rep, L, ind_se[0], sp_frag, out_seeds, out_sum, acc_p_u0, acc_u1, acc_ul);
                    if ((acc_p_u0 & 0xFF00U) != 0U) {
                        write_stage_counts_only(acc_p_u0, acc_u1, acc_ul, out_sum);
                        return;
                    }
                    if (L == 0U) L = 1U;
                    l_mapped += L;
                }
                for (gb_u32 mi = rec_start; mi < memo_cnt; ++mi) {
                    gb_u32 p_lo = memo_pu0[mi] & 0xFFFFU;
                    gb_u32 du0  = gb_u32(gb_u16((acc_p_u0 >> 16U) - (memo_pu0[mi] >> 16U)));
                    memo_pu0[mi] = p_lo | (du0 << 16U);
                    memo_u1[mi] = acc_u1 - memo_u1[mi];
                }
            }
        }
        ++ip;
    }
    write_stage_counts_only(acc_p_u0, acc_u1, acc_ul, out_sum);
}

#ifndef __METAL_VERSION__
GPUBIO_INLINE void map_one_read_seeds_op(
    GPUBIO_CONST IndexMeta& meta,
    GPUBIO_CONST SeedSearchParams& params,
    GPUBIO_DEV const gb_u8* g1_base,
    GPUBIO_THREAD const ShardedArrayView& sa_view,
    GPUBIO_THREAD const ShardedArrayView& sai_view,
    GPUBIO_CONST gb_u64* sai_start_table,
    GPUBIO_DEV const gb_u8* seq_base,
    gb_u64 read_off,
    gb_u32 l_read_packed,
    GPUBIO_DEV SeedPiece* out_seeds,
    GPUBIO_THREAD ReadSeedSummary& sum,
    bool vec64_enable = true,
    GPUBIO_DEV const SjdbEntry* sj_table = nullptr)
{
    SeedSlot16 local_slots[kTgSeedCap];
    map_one_read_seeds_ex_t(meta, params, g1_base, sa_view, sai_view, sai_start_table,
                            seq_base, read_off, l_read_packed, vec64_enable, local_slots, out_seeds, sum, true, sj_table);
}
#endif

} // namespace ops
} // namespace gpubio

#endif // GPUBIO_STAR_MMP_OPS_HPP
