#!/usr/bin/env python3
"""Add P0-1 diagnostic cross-tab (fallback n_a bucket x GPU rejection code) to
the generated StarMetalPipeline.cpp.

This runs AFTER apply_p2_e2e_opts.py (which regenerates StarMetalPipeline.cpp)
and is idempotent. The extra counters are updated only when GPUBIO_DIAG_FAST=1
is set; production runs pay no extra atomic updates. Output format:

  [FastDiagXtab] fb=3 fp0=.../...ms fp6=... ; ...
  fb: 3=na<=64, 4=na<=512, 5=na>512, fp: fast_pad rejection code.

Purpose: identify which rejection paths dominate the expensive na>512 CPU
fallback bucket before deciding on GPU window/pruning work. No behavior change.
"""
from pathlib import Path
import re
import sys


DECL_ANCHOR = "    std::atomic<uint64_t> diag_fb_cnt[6];\n"
DECL_ADD = (
    "    std::atomic<uint64_t> diag_fb_fp_cnt[6][32]; // P0-1 diag: fallback bucket x rejection code\n"
    "    std::atomic<uint64_t> diag_fb_fp_ns[6][32];\n"
    "    std::atomic<uint64_t> diag_fb_fp_cls_cnt[6][32][6]; // class: 0=uniq_contig 1=uniq_spliced 2=uniq_indel 3=multimap 4=chim 5=unmapped\n"
    "    std::atomic<uint64_t> diag_fb_fp_cls_ns[6][32][6];\n"
)

INIT_ANCHOR = (
    "    for (int i = 0; i < 6; ++i) { diag_fb_ns[i].store(0, std::memory_order_relaxed); "
    "diag_fb_cnt[i].store(0, std::memory_order_relaxed); diag_fb_out_cat[i].store(0, "
    "std::memory_order_relaxed); diag_fb_out_ns[i].store(0, std::memory_order_relaxed); }\n"
)
INIT_ADD = (
    "    for (int i = 0; i < 6; ++i) for (int j = 0; j < 32; ++j) {\n"
    "        diag_fb_fp_cnt[i][j].store(0, std::memory_order_relaxed);\n"
    "        diag_fb_fp_ns[i][j].store(0, std::memory_order_relaxed);\n"
    "    }\n"
    "    for (int i = 0; i < 6; ++i) for (int j = 0; j < 32; ++j) for (int k = 0; k < 6; ++k) {\n"
    "        diag_fb_fp_cls_cnt[i][j][k].store(0, std::memory_order_relaxed);\n"
    "        diag_fb_fp_cls_ns[i][j][k].store(0, std::memory_order_relaxed);\n"
    "    }\n"
)

UPDATE_ANCHOR = "                        diag_fb_cnt[fbk].fetch_add(1, std::memory_order_relaxed);\n"
UPDATE_ADD = (
    "                        if (p_sum->fast_ok == 0U) {\n"
    "                            uint32_t rc_ = p_sum->fast_pad < 32U ? p_sum->fast_pad : 31U;\n"
    "                            diag_fb_fp_cnt[fbk][rc_].fetch_add(1, std::memory_order_relaxed);\n"
    "                            diag_fb_fp_ns[fbk][rc_].fetch_add(pe_ns, std::memory_order_relaxed);\n"
    "                        }\n"
)

CLS_ANCHOR = "                        diag_fb_out_ns[ocat].fetch_add(tot_fb_ns, std::memory_order_relaxed);\n"
CLS_ADD = (
    "                        {\n"
    "                            int fcls = 5;\n"
    "                            if (RA->chimRecord) fcls = 4;\n"
    "                            else if (RA->nTr == 0 || RA->nTr > P.outFilterMultimapNmax) fcls = 5;\n"
    "                            else if (RA->nTr == 1) {\n"
    "                                const Transcript &trc = *RA->trMult[0];\n"
    "                                fcls = (trc.nExons > 1) ? 1 : ((trc.nDel > 0 || trc.nIns > 0) ? 2 : 0);\n"
    "                            } else fcls = 3;\n"
    "                            if (p_sum->fast_ok == 0U) {\n"
    "                                uint32_t rc2 = p_sum->fast_pad < 32U ? p_sum->fast_pad : 31U;\n"
    "                                diag_fb_fp_cls_cnt[fbk][rc2][fcls].fetch_add(1, std::memory_order_relaxed);\n"
    "                                diag_fb_fp_cls_ns[fbk][rc2][fcls].fetch_add(tot_fb_ns, std::memory_order_relaxed);\n"
    "                            }\n"
    "                        };\n"
)

PRINT_TAIL = '<< "[Rej14_21] r14(anc/nonanc/sfm3/lb/effs2/clip/oth)="'
PRINT_ADD = r"""
        for (int fbx = 3; fbx <= 5; ++fbx) {
            P.inOut->logMain << "[FastDiagXtab] fb=" << fbx;
            for (int rcx = 0; rcx < 32; ++rcx) {
                uint64_t cc = diag_fb_fp_cnt[fbx][rcx].load(std::memory_order_relaxed);
                if (cc != 0ULL)
                    P.inOut->logMain << " fp" << rcx << "=" << cc << "/"
                                     << (diag_fb_fp_ns[fbx][rcx].load(std::memory_order_relaxed) * 1e-6) << "ms";
            };
            P.inOut->logMain << "\n" << flush;
        };
        for (int fbx = 3; fbx <= 5; ++fbx) {
            for (int rcx = 0; rcx < 32; ++rcx) {
                uint64_t tc = 0ULL;
                for (int k = 0; k < 6; ++k) tc += diag_fb_fp_cls_cnt[fbx][rcx][k].load(std::memory_order_relaxed);
                if (tc == 0ULL) continue;
                P.inOut->logMain << "[FastDiagCls] fb=" << fbx << " fp" << rcx;
                for (int k = 0; k < 6; ++k) {
                    uint64_t cc = diag_fb_fp_cls_cnt[fbx][rcx][k].load(std::memory_order_relaxed);
                    if (cc != 0ULL)
                        P.inOut->logMain << " c" << k << "=" << cc << "/"
                                         << (diag_fb_fp_cls_ns[fbx][rcx][k].load(std::memory_order_relaxed) * 1e-6) << "ms";
                };
                P.inOut->logMain << "\n" << flush;
            };
        };
"""


def patch(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    if "GPUBIO_CONSUME_CHUNK" not in src:
        old_chunk = "            uint32_t r_beg = next_r.fetch_add(64U, std::memory_order_relaxed);"
        new_chunk = (
            "            static const uint32_t g_consume_chunk = []() {\n"
            "                const char* e = std::getenv(\"GPUBIO_CONSUME_CHUNK\");\n"
            "                uint32_t v = (e && *e) ? static_cast<uint32_t>(std::atoi(e)) : 64U;\n"
            "                return (v >= 1U && v <= 4096U) ? v : 64U;\n"
            "            }();\n"
            "            uint32_t r_beg = next_r.fetch_add(g_consume_chunk, std::memory_order_relaxed);"
        )
        assert old_chunk in src, "consume chunk anchor not found"
        src = src.replace(old_chunk, new_chunk, 1)
        old_end = "            uint32_t r_end = std::min<uint32_t>(N, r_beg + 64U);"
        new_end = "            uint32_t r_end = std::min<uint32_t>(N, r_beg + g_consume_chunk);"
        assert old_end in src, "consume chunk end anchor not found"
        src = src.replace(old_end, new_end, 1)
    if "gpubio_win_bound_ab_ns" not in src:
        src = ("extern \"C\" unsigned long long gpubio_win_bound_ab_ns(int);\n"
               "extern \"C\" unsigned long long gpubio_win_bound_ab_cnt(int);\n") + src
        mt_anchor = '<< "ms seqCat=" << smp_ms(smp_t_flush1, smp_t_cat1)'
        assert mt_anchor in src, "MetalTimer seqCat anchor not found"
        mt_add = ('\n                     << " wb_ab0=" << (gpubio_win_bound_ab_ns(0)*1e-6) << "/" << gpubio_win_bound_ab_cnt(0)'
                  '\n                     << " wb_ab1=" << (gpubio_win_bound_ab_ns(1)*1e-6) << "/" << gpubio_win_bound_ab_cnt(1)')
        src = src.replace(mt_anchor, mt_anchor + mt_add, 1)
    if "diag_fb_fp_cls_cnt" in src:
        print(f"[solo_diag] already patched {path}")
        return

    if DECL_ANCHOR not in src:
        raise SystemExit("apply_solo_diag: diag_fb_cnt declaration anchor not found")
    src = src.replace(DECL_ANCHOR, DECL_ANCHOR + DECL_ADD, 1)

    if INIT_ANCHOR not in src:
        raise SystemExit("apply_solo_diag: diag init anchor not found")
    src = src.replace(INIT_ANCHOR, INIT_ANCHOR + INIT_ADD, 1)

    if UPDATE_ANCHOR not in src:
        raise SystemExit("apply_solo_diag: diag_fb_cnt update anchor not found")
    src = src.replace(UPDATE_ANCHOR, UPDATE_ANCHOR + UPDATE_ADD, 1)

    if CLS_ANCHOR not in src:
        raise SystemExit("apply_solo_diag: output class anchor not found")
    src = src.replace(CLS_ANCHOR, CLS_ANCHOR + CLS_ADD, 1)

    # Insert a small loop after the existing large FastDiag print, inside its
    # `if (diag_fast)` scope. Anchor on the unique [Rej14_21] tail line.
    print_block_end = src.find('<< "\\n" << flush;\n    }\n', src.find(PRINT_TAIL))
    if print_block_end < 0:
        raise SystemExit("apply_solo_diag: FastDiag print tail anchor not found")
    insert_at = print_block_end + len('<< "\\n" << flush;\n')
    src = src[:insert_at] + PRINT_ADD + src[insert_at:]
    # The upstream diagnostic strings predate configurable workers and the
    # combined window-capacity / work-budget rejection in rescue phase 2a.
    src = src.replace('CpuThreadMs(10T sum)', 'CpuThreadMs(" << nWorkers << "T sum)')
    src = src.replace('20(nu64)=', '20(window_cap_or_budget)=')
    src = src.replace('21(2a_c2)=', '21(diag_limit_2a_or_2b)=')
    path.write_text(src, encoding="utf-8")
    print(f"[solo_diag] patched {path}")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("usage: apply_solo_diag.py <StarMetalPipeline.cpp>")
    patch(Path(sys.argv[1]))


if __name__ == "__main__":
    main()
