#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../include/gpu_bam_emitter.cuh"

int main() {
    using namespace gpubio::bam_gpu;

    // 1. Verify HTSlib reg2bin exact values
    assert(bam_reg2bin(0, 150) == 4681U);
    assert(bam_reg2bin(16384, 16534) == 4682U);
    assert(bam_reg2bin(16300, 16500) == 585U); // crosses 16K boundary

    // 2. Verify forward spliced BAM record emission (10S 40M 500N 100M)
    const char* qname = "READ_0001";
    const char* seq   = "ACGTN" "ACGT"; // 9 bp
    const char* qual  = "IIIIIIIII";    // Phred 40 ('I' - 33 = 40)
    uint32_t cigar[3] = {
        pack_cigar_op(4, kBamCMatch),
        pack_cigar_op(500, kBamCRefSkip),
        pack_cigar_op(5, kBamCMatch),
    };

    BamEmitInput in{};
    in.ref_id          = 0;
    in.pos_0based      = 1000;
    in.ref_span        = 509;
    in.next_ref_id     = 0;
    in.next_pos_0based = 1600;
    in.tlen            = 750;
    in.flag            = kFlagPaired | kFlagProper | kFlagMateRev | kFlagRead1;
    in.mapq            = 255;
    in.rev_comp_seq    = false;
    in.qname           = reinterpret_cast<const uint8_t*>(qname);
    in.qname_len       = 9;
    in.cigar           = cigar;
    in.n_cigar         = 3;
    in.ascii_seq       = reinterpret_cast<const uint8_t*>(seq);
    in.ascii_qual      = reinterpret_cast<const uint8_t*>(qual);
    in.l_seq           = 9;
    in.tag_nh          = 1;
    in.tag_hi          = 1;
    in.tag_as          = 18;
    in.tag_nm          = 0;

    uint32_t expected_bytes = calc_bam_record_bytes(in.qname_len, in.n_cigar, in.l_seq);
    std::vector<uint8_t> buf(expected_bytes, 0);
    uint32_t written = emit_bam_record_v1(buf.data(), in);
    assert(written == expected_bytes);

    // Check block_size prefix
    uint32_t blk_sz = 0;
    std::memcpy(&blk_sz, buf.data(), 4);
    assert(blk_sz + 4U == written);

    // Check 4-bit SEQ nibbles: "ACGTNACGT" -> (1,2), (4,8), (15,1), (2,4), (8,0)
    uint32_t seq_off = 36U + (9U + 1U) + (3U * 4U);
    assert(buf[seq_off + 0] == ((1U << 4) | 2U));
    assert(buf[seq_off + 1] == ((4U << 4) | 8U));
    assert(buf[seq_off + 2] == ((15U << 4) | 1U));
    assert(buf[seq_off + 3] == ((2U << 4) | 4U));
    assert(buf[seq_off + 4] == ((8U << 4) | 0U));

    // 3. Verify reverse-complement SEQ & reversed QUAL
    in.rev_comp_seq = true;
    const char* qual2 = "ABCDEFGHI";
    in.ascii_qual = reinterpret_cast<const uint8_t*>(qual2);
    uint32_t written_rc = emit_bam_record_v1(buf.data(), in);
    assert(written_rc == expected_bytes);
    // Reverse complement of "ACGTNACGT" is "ACGTNACGT" (palindromic!)
    assert(buf[seq_off + 0] == ((1U << 4) | 2U));
    assert(buf[seq_off + 4] == ((8U << 4) | 0U));
    // Reversed QUAL: 'I' - 33 = 40 first, 'A' - 33 = 32 last
    uint32_t qual_off = seq_off + 5U;
    assert(buf[qual_off + 0] == ('I' - 33));
    assert(buf[qual_off + 8] == ('A' - 33));

    std::printf("[PASS] gpu_bam_emitter.cuh host unit test passed (%u bytes/record, 0 errors).\n", written);
    return 0;
}
