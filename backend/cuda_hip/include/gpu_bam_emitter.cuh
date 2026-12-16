#pragma once

// =============================================================================
// Phase 2 (M6) Dual-Target (CUDA / AMD HIP / Host C++) GPU Direct BAM v1
// Binary Record Emitter & Coordinate Sort-Key Generator.
//
// Strictly bit-exact with upstream STAR 2.7.11b (ReadAlign_alignBAM.cpp &
// BAMbinSortByCoordinate.cpp):
//   - Exact HTSlib reg2bin(beg, end) BAI bin computation
//   - Exact 4-bit IUPAC SEQ nibble packing (forward & reverse-complement)
//   - Exact CIGAR u32 encoding (5'/3' soft-clip + 0/1/2 introns)
//   - Exact STAR auxiliary tags (NH, HI, AS, nM) in canonical order
//   - Exact (refID<<32 | pos, iReadAll<<32 | mate_ord) deterministic sort keys
// =============================================================================

#include <cstdint>
#include "cuda_hip_compat.cuh"

namespace gpubio {
namespace bam_gpu {

// BAM v1 CIGAR op codes (SAM/BAM spec section 4.2)
static constexpr uint32_t kBamCMatch     = 0U; // M
static constexpr uint32_t kBamCIns       = 1U; // I
static constexpr uint32_t kBamCDel       = 2U; // D
static constexpr uint32_t kBamCRefSkip   = 3U; // N (intron)
static constexpr uint32_t kBamCSoftClip  = 4U; // S
static constexpr uint32_t kBamCHardClip  = 5U; // H

// BAM v1 bit flags
static constexpr uint16_t kFlagPaired    = 0x0001U;
static constexpr uint16_t kFlagProper    = 0x0002U;
static constexpr uint16_t kFlagRev       = 0x0010U;
static constexpr uint16_t kFlagMateRev   = 0x0020U;
static constexpr uint16_t kFlagRead1     = 0x0040U;
static constexpr uint16_t kFlagRead2     = 0x0080U;

// Deterministic 24-byte coordinate sort key matching BAMbinSortByCoordinate.cpp
struct BamSortKey {
    uint64_t pos_key;    // (uint64_t(uint32_t(refID)) << 32) | uint64_t(uint32_t(pos))
    uint64_t iread_key;  // (iReadAll << 32) | mate_ord
    uint32_t rec_offset; // Byte offset into d_bam_arena
    uint32_t rec_bytes;  // Total bytes including 4-byte block_size prefix
};

// Exact HTSlib / STAR reg2bin(beg, end) for BAM core.bin field
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE uint16_t bam_reg2bin(int32_t beg, int32_t end) {
    --end;
    if ((beg >> 14) == (end >> 14)) return static_cast<uint16_t>(((1 << 15) - 1) / 7 + (beg >> 14));
    if ((beg >> 17) == (end >> 17)) return static_cast<uint16_t>(((1 << 12) - 1) / 7 + (beg >> 17));
    if ((beg >> 20) == (end >> 20)) return static_cast<uint16_t>(((1 << 9)  - 1) / 7 + (beg >> 20));
    if ((beg >> 23) == (end >> 23)) return static_cast<uint16_t>(((1 << 6)  - 1) / 7 + (beg >> 23));
    if ((beg >> 26) == (end >> 26)) return static_cast<uint16_t>(((1 << 3)  - 1) / 7 + (beg >> 26));
    return 0U;
}

// Convert ASCII base to BAM 4-bit IUPAC nibble (=0, A=1, C=2, G=4, T=8, N=15)
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE uint8_t ascii_to_bam4(uint8_t c, bool complement) {
    uint8_t up = c & 0xDFU;
    if (!complement) {
        if (up == 'A') return 1U;
        if (up == 'C') return 2U;
        if (up == 'G') return 4U;
        if (up == 'T') return 8U;
        return 15U;
    } else {
        if (up == 'A') return 8U;
        if (up == 'C') return 4U;
        if (up == 'G') return 2U;
        if (up == 'T') return 1U;
        return 15U;
    }
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE uint32_t pack_cigar_op(uint32_t len, uint32_t op) {
    return (len << 4U) | (op & 0xFU);
}

// Little-endian unaligned-safe writers for device/host byte arenas
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void put_u16_le(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void put_u32_le(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFFU);
    p[1] = static_cast<uint8_t>((v >> 8U) & 0xFFU);
    p[2] = static_cast<uint8_t>((v >> 16U) & 0xFFU);
    p[3] = static_cast<uint8_t>((v >> 24U) & 0xFFU);
}

GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE void put_i32_le(uint8_t* p, int32_t v) {
    put_u32_le(p, static_cast<uint32_t>(v));
}

// Append STAR-compatible integer aux tag ('i' = int32_t, matching ReadAlign_alignBAM.cpp)
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE uint32_t append_aux_i32(
    uint8_t* dst, char t0, char t1, int32_t val)
{
    dst[0] = static_cast<uint8_t>(t0);
    dst[1] = static_cast<uint8_t>(t1);
    dst[2] = static_cast<uint8_t>('i');
    put_i32_le(dst + 3, val);
    return 7U;
}

// Compute exact byte size (including 4-byte block_size prefix) for a standard
// Tier-2 certified BAM record with NH/HI/AS/nM tags.
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE uint32_t calc_bam_record_bytes(
    uint32_t qname_len_no_nul,
    uint32_t n_cigar_op,
    uint32_t l_seq,
    uint32_t extra_aux_bytes = 0U)
{
    uint32_t l_read_name = qname_len_no_nul + 1U;
    uint32_t seq_bytes   = (l_seq + 1U) >> 1U;
    uint32_t std_aux     = 4U * 7U; // NH:i + HI:i + AS:i + nM:i = 28 bytes
    uint32_t block_size  = 32U + l_read_name + (n_cigar_op * 4U) + seq_bytes + l_seq + std_aux + extra_aux_bytes;
    return 4U + block_size;
}

struct BamEmitInput {
    int32_t  ref_id;
    int32_t  pos_0based;
    int32_t  ref_span;        // Sum of M/N/D ops for reg2bin(pos, pos + ref_span)
    int32_t  next_ref_id;
    int32_t  next_pos_0based;
    int32_t  tlen;
    uint16_t flag;
    uint8_t  mapq;
    bool     rev_comp_seq;
    const uint8_t* qname;     // Without leading '@' and without NUL
    uint32_t qname_len;
    const uint32_t* cigar;
    uint32_t n_cigar;
    const uint8_t* ascii_seq; // Original FASTQ ASCII sequence
    const uint8_t* ascii_qual;// Original FASTQ ASCII Phred+33 quality
    uint32_t l_seq;
    int32_t  tag_nh;
    int32_t  tag_hi;
    int32_t  tag_as;
    int32_t  tag_nm;
};

// Emit one complete BAM v1 binary record (including 4-byte block_size prefix)
// directly into `dst` (device or host memory). Returns total bytes written.
GPUBIO_HOST_DEVICE GPUBIO_FORCEINLINE uint32_t emit_bam_record_v1(
    uint8_t* dst,
    const BamEmitInput& in)
{
    const uint32_t l_read_name = in.qname_len + 1U;
    const uint32_t seq_bytes   = (in.l_seq + 1U) >> 1U;
    const uint32_t std_aux     = 28U; // NH + HI + AS + nM
    const uint32_t block_size  = 32U + l_read_name + (in.n_cigar * 4U) + seq_bytes + in.l_seq + std_aux;

    uint16_t bin = bam_reg2bin(in.pos_0based, in.pos_0based + (in.ref_span > 0 ? in.ref_span : 1));
    uint32_t bin_mq_nl = (uint32_t(bin) << 16U) | (uint32_t(in.mapq) << 8U) | (l_read_name & 0xFFU);
    uint32_t flag_nc   = (uint32_t(in.flag) << 16U) | (in.n_cigar & 0xFFFFU);

    put_u32_le(dst + 0,  block_size);
    put_i32_le(dst + 4,  in.ref_id);
    put_i32_le(dst + 8,  in.pos_0based);
    put_u32_le(dst + 12, bin_mq_nl);
    put_u32_le(dst + 16, flag_nc);
    put_i32_le(dst + 20, static_cast<int32_t>(in.l_seq));
    put_i32_le(dst + 24, in.next_ref_id);
    put_i32_le(dst + 28, in.next_pos_0based);
    put_i32_le(dst + 32, in.tlen);

    uint32_t off = 36U;
    for (uint32_t i = 0; i < in.qname_len; ++i) {
        dst[off++] = in.qname[i];
    }
    dst[off++] = 0U; // NUL terminator

    for (uint32_t i = 0; i < in.n_cigar; ++i) {
        put_u32_le(dst + off, in.cigar[i]);
        off += 4U;
    }

    // 4-bit packed SEQ (forward or reverse-complement)
    if (!in.rev_comp_seq) {
        for (uint32_t i = 0; i < in.l_seq; i += 2U) {
            uint8_t hi = ascii_to_bam4(in.ascii_seq[i], false);
            uint8_t lo = (i + 1U < in.l_seq) ? ascii_to_bam4(in.ascii_seq[i + 1U], false) : 0U;
            dst[off++] = static_cast<uint8_t>((hi << 4U) | lo);
        }
        for (uint32_t i = 0; i < in.l_seq; ++i) {
            dst[off++] = static_cast<uint8_t>(in.ascii_qual[i] - 33U);
        }
    } else {
        for (uint32_t i = 0; i < in.l_seq; i += 2U) {
            uint8_t hi = ascii_to_bam4(in.ascii_seq[in.l_seq - 1U - i], true);
            uint8_t lo = (i + 1U < in.l_seq) ? ascii_to_bam4(in.ascii_seq[in.l_seq - 2U - i], true) : 0U;
            dst[off++] = static_cast<uint8_t>((hi << 4U) | lo);
        }
        for (uint32_t i = 0; i < in.l_seq; ++i) {
            dst[off++] = static_cast<uint8_t>(in.ascii_qual[in.l_seq - 1U - i] - 33U);
        }
    }

    off += append_aux_i32(dst + off, 'N', 'H', in.tag_nh);
    off += append_aux_i32(dst + off, 'H', 'I', in.tag_hi);
    off += append_aux_i32(dst + off, 'A', 'S', in.tag_as);
    off += append_aux_i32(dst + off, 'n', 'M', in.tag_nm);

    return off;
}

} // namespace bam_gpu
} // namespace gpubio
