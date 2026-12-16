#!/usr/bin/env python3
"""
Idempotent helper to add x86_64 AVX2 fast paths to STAR's SequenceFuns.cpp
(complementSeqNumbers, revComplementSeqNumbers, convertNucleotidesToNumbers,
revComplementNucleotides, and nuclPackBAM) during Linux CUDA/HIP builds.
Does NOT modify local third_party/STAR/ unless explicitly invoked on a build copy.
"""
import sys
from pathlib import Path

def patch_file(path_str: str) -> None:
    p = Path(path_str)
    orig = p.with_suffix(".cpp.orig_avx2")
    if not orig.exists():
        orig.write_text(p.read_text(encoding="utf-8"), encoding="utf-8")
    src = orig.read_text(encoding="utf-8")

    if "#include <immintrin.h>" not in src:
        src = src.replace(
            "#ifdef __aarch64__\n#include <arm_neon.h>\n#endif",
            "#ifdef __aarch64__\n#include <arm_neon.h>\n#elif defined(__AVX2__)\n#include <immintrin.h>\n#endif",
            1,
        )

    old_comp = """    for (; jj + 16 <= Lread; jj += 16) {
        uint8x16_t v = vld1q_u8(uIn + jj);
        uint8x16_t m = vcltq_u8(v, vFour);
        vst1q_u8(uOut + jj, vbslq_u8(m, vsubq_u8(vThree, v), v));
    }
#endif"""
    new_comp = """    for (; jj + 16 <= Lread; jj += 16) {
        uint8x16_t v = vld1q_u8(uIn + jj);
        uint8x16_t m = vcltq_u8(v, vFour);
        vst1q_u8(uOut + jj, vbslq_u8(m, vsubq_u8(vThree, v), v));
    }
#elif defined(__AVX2__)
    const __m256i vThree = _mm256_set1_epi8(3);
    const uint8_t* uIn  = reinterpret_cast<const uint8_t*>(ReadsIn);
    uint8_t*       uOut = reinterpret_cast<uint8_t*>(ReadsOut);
    for (; jj + 32 <= Lread; jj += 32) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uIn + jj));
        __m256i m = _mm256_cmpeq_epi8(v, _mm256_min_epu8(v, vThree));
        __m256i c = _mm256_sub_epi8(vThree, v);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(uOut + jj), _mm256_blendv_epi8(v, c, m));
    }
#endif"""
    if old_comp in src:
        src = src.replace(old_comp, new_comp, 1)

    old_rev = """        vst1q_u8(uOut + done, vbslq_u8(m, vsubq_u8(vThree, rev), rev));
        done += 16;
    }
#endif"""
    new_rev = """        vst1q_u8(uOut + done, vbslq_u8(m, vsubq_u8(vThree, rev), rev));
        done += 16;
    }
#elif defined(__AVX2__)
    const __m256i vThree = _mm256_set1_epi8(3);
    const __m256i vRev16 = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    while (done + 32 <= Lread) {
        __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uIn + (Lread - 32 - done)));
        __m256i s   = _mm256_shuffle_epi8(v, vRev16);
        __m256i rev = _mm256_permute2x128_si256(s, s, 0x01);
        __m256i m   = _mm256_cmpeq_epi8(rev, _mm256_min_epu8(rev, vThree));
        __m256i c   = _mm256_sub_epi8(vThree, rev);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(uOut + done), _mm256_blendv_epi8(rev, c, m));
        done += 32;
    }
#endif"""
    if old_rev in src:
        src = src.replace(old_rev, new_rev, 1)

    # Strike 179A: AVX2 32-byte revComplementNucleotides (100% bit-exact for all 256 ASCII bytes)
    old_rc_ascii = """void revComplementNucleotides(char* ReadsIn, char* ReadsOut, uint Lread) {
    const char* tbl = g_seqLUT.revCompAscii;
    const uint8_t* uIn = reinterpret_cast<const uint8_t*>(ReadsIn);
    for (uint jj = 0; jj < Lread; ++jj) {
        ReadsOut[jj] = tbl[uIn[Lread - 1 - jj]];
    }
}"""
    new_rc_ascii = """void revComplementNucleotides(char* ReadsIn, char* ReadsOut, uint Lread) {
    const char* tbl = g_seqLUT.revCompAscii;
    const uint8_t* uIn = reinterpret_cast<const uint8_t*>(ReadsIn);
    uint done = 0;
#ifdef __AVX2__
    const __m256i vRev16 = _mm256_setr_epi8(
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0,
        15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vN = _mm256_set1_epi8('N');
    while (done + 32 <= Lread) {
        __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uIn + (Lread - 32 - done)));
        __m256i s   = _mm256_shuffle_epi8(v, vRev16);
        __m256i rev = _mm256_permute2x128_si256(s, s, 0x01);
        __m256i isA = _mm256_cmpeq_epi8(rev, vA);
        __m256i isC = _mm256_cmpeq_epi8(rev, vC);
        __m256i isG = _mm256_cmpeq_epi8(rev, vG);
        __m256i isT = _mm256_cmpeq_epi8(rev, vT);
        __m256i isN = _mm256_cmpeq_epi8(rev, vN);
        __m256i ok  = _mm256_or_si256(_mm256_or_si256(_mm256_or_si256(isA, isC), _mm256_or_si256(isG, isT)), isN);
        if (__builtin_expect(_mm256_movemask_epi8(ok) == -1, 1)) {
            __m256i out = _mm256_blendv_epi8(vN, vT, isA);
            out = _mm256_blendv_epi8(out, vG, isC);
            out = _mm256_blendv_epi8(out, vC, isG);
            out = _mm256_blendv_epi8(out, vA, isT);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ReadsOut + done), out);
        } else {
            for (uint k = 0; k < 32; ++k) ReadsOut[done + k] = tbl[uIn[Lread - 1 - (done + k)]];
        }
        done += 32;
    }
#endif
    for (; done < Lread; ++done) {
        ReadsOut[done] = tbl[uIn[Lread - 1 - done]];
    }
}"""
    assert old_rc_ascii in src, "revComplementNucleotides anchor not found"
    src = src.replace(old_rc_ascii, new_rc_ascii, 1)

    # Strike 179A: AVX2 32-base -> 16-byte nuclPackBAM (100% bit-exact with scalar fallback)
    old_pack = """void nuclPackBAM(char* ReadsIn, char* ReadsOut, uint Lread) {
    const uint8_t* tbl = g_seqLUT.bamCode;
    const uint8_t* uIn = reinterpret_cast<const uint8_t*>(ReadsIn);
    uint8_t* uOut = reinterpret_cast<uint8_t*>(ReadsOut);
    uint pairs = Lread >> 1;
    for (uint jj = 0; jj < pairs; ++jj) {
        uOut[jj] = static_cast<uint8_t>((tbl[uIn[2 * jj]] << 4) | tbl[uIn[2 * jj + 1]]);
    }
    if (Lread & 1U) {
        uOut[pairs] = static_cast<uint8_t>(tbl[uIn[Lread - 1]] << 4);
    }
}"""
    new_pack = """void nuclPackBAM(char* ReadsIn, char* ReadsOut, uint Lread) {
    const uint8_t* tbl = g_seqLUT.bamCode;
    const uint8_t* uIn = reinterpret_cast<const uint8_t*>(ReadsIn);
    uint8_t* uOut = reinterpret_cast<uint8_t*>(ReadsOut);
    uint pairs = Lread >> 1;
    uint jj = 0;
#ifdef __AVX2__
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i vN = _mm256_set1_epi8('N');
    const __m256i v1 = _mm256_set1_epi8(1);
    const __m256i v2 = _mm256_set1_epi8(2);
    const __m256i v4 = _mm256_set1_epi8(4);
    const __m256i v8 = _mm256_set1_epi8(8);
    const __m256i v15 = _mm256_set1_epi8(15);
    const __m256i vMul = _mm256_set1_epi16(0x0110); // even*16 + odd*1
    for (; jj + 16 <= pairs; jj += 16) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(uIn + (jj << 1)));
        __m256i isA = _mm256_cmpeq_epi8(v, vA);
        __m256i isC = _mm256_cmpeq_epi8(v, vC);
        __m256i isG = _mm256_cmpeq_epi8(v, vG);
        __m256i isT = _mm256_cmpeq_epi8(v, vT);
        __m256i isN = _mm256_cmpeq_epi8(v, vN);
        __m256i ok  = _mm256_or_si256(_mm256_or_si256(_mm256_or_si256(isA, isC), _mm256_or_si256(isG, isT)), isN);
        if (__builtin_expect(_mm256_movemask_epi8(ok) == -1, 1)) {
            __m256i c = _mm256_blendv_epi8(v15, v1, isA);
            c = _mm256_blendv_epi8(c, v2, isC);
            c = _mm256_blendv_epi8(c, v4, isG);
            c = _mm256_blendv_epi8(c, v8, isT);
            __m256i p16 = _mm256_maddubs_epi16(c, vMul);
            __m256i p8  = _mm256_packus_epi16(p16, p16);
            __m256i res = _mm256_permute4x64_epi64(p8, 0xD8);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(uOut + jj), _mm256_castsi256_si128(res));
        } else {
            for (uint k = 0; k < 16; ++k) {
                uint idx = (jj + k) << 1;
                uOut[jj + k] = static_cast<uint8_t>((tbl[uIn[idx]] << 4) | tbl[uIn[idx + 1]]);
            }
        }
    }
#endif
    for (; jj < pairs; ++jj) {
        uOut[jj] = static_cast<uint8_t>((tbl[uIn[2 * jj]] << 4) | tbl[uIn[2 * jj + 1]]);
    }
    if (Lread & 1U) {
        uOut[pairs] = static_cast<uint8_t>(tbl[uIn[Lread - 1]] << 4);
    }
}"""
    assert old_pack in src, "nuclPackBAM anchor not found"
    src = src.replace(old_pack, new_pack, 1)

    old_conv = """        r = vbslq_u8(vceqq_u8(up, vT), v3, r);
        vst1q_u8(uOut + jj, r);
    }
#endif"""
    new_conv = """        r = vbslq_u8(vceqq_u8(up, vT), v3, r);
        vst1q_u8(uOut + jj, r);
    }
#elif defined(__AVX2__)
    const __m256i vMaskDF = _mm256_set1_epi8(static_cast<char>(0xDF));
    const __m256i vA = _mm256_set1_epi8('A');
    const __m256i vC = _mm256_set1_epi8('C');
    const __m256i vG = _mm256_set1_epi8('G');
    const __m256i vT = _mm256_set1_epi8('T');
    const __m256i v0 = _mm256_set1_epi8(0);
    const __m256i v1 = _mm256_set1_epi8(1);
    const __m256i v2 = _mm256_set1_epi8(2);
    const __m256i v3 = _mm256_set1_epi8(3);
    const __m256i v4 = _mm256_set1_epi8(4);
    for (; jj + 32 <= Lread; jj += 32) {
        __m256i up = _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(uIn + jj)), vMaskDF);
        __m256i r  = _mm256_blendv_epi8(v4, v0, _mm256_cmpeq_epi8(up, vA));
        r = _mm256_blendv_epi8(r, v1, _mm256_cmpeq_epi8(up, vC));
        r = _mm256_blendv_epi8(r, v2, _mm256_cmpeq_epi8(up, vG));
        r = _mm256_blendv_epi8(r, v3, _mm256_cmpeq_epi8(up, vT));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(uOut + jj), r);
    }
#endif"""
    if old_conv in src:
        src = src.replace(old_conv, new_conv, 1)

    p.write_text(src, encoding="utf-8")
    print(f"[OK] Patched {p} with Strike 179A AVX2 fast paths (comp/rev/revAscii/packBAM/conv).")

if __name__ == "__main__":
    patch_file(sys.argv[1])
