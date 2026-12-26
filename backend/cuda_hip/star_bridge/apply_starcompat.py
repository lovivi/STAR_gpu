#!/usr/bin/env python3
"""STAR 2.7.11b CLI compatibility layer for the GPU build.

The GPU binary must accept the same command line as upstream STAR without an
extra activation flag (seamless migration).  The only additive flag is the
optional ``--useMetal No`` escape hatch for forcing the CPU path.

This patch:
  1. Changes the default value of ``useMetal`` in STAR's parametersDefault blob
     to ``Yes``; it does not add/remove any of the 205 upstream STAR parameters
     and does not require any GPUBIO_* environment variable to run the GPU path.
  2. Restores the upstream automatic BAM-sort defaults exactly:
       sorting threads = min(6, runThreadN)
       outBAMcoordNbins = max(sortingThreadNactual * 3, outBAMsortingBinsN)
     The older GPU port raised these to min(8, ...) and max(threads*16, 256)
     for a BAM-sort throughput experiment; that changes effective parameter
     defaults, so it is reverted for upstream compatibility.
"""
from pathlib import Path
import re
import sys


def apply_host_parity_fixes(src: Path) -> None:
    """Host parity fixes for bulk fast-path emission and exact upstream fallback (0-DIFF)."""
    # 1. StarMetalPipeline.cpp
    mp = src / "StarMetalPipeline.cpp"
    if mp.is_file():
        t = mp.read_text()
        if "uSubWinNonEmpty" not in t:
            old_entry = "if (gpu_ok && (p_sum->fast_ok == 1U || p_sum->fast_ok == 2U || (p_sum->fast_ok == 4U && novel_score_safe)) &&"
            new_entry = "if (gpu_ok && ((p_sum->fast_ok == 1U && P.pSolo.type != 0) || p_sum->fast_ok == 2U || (p_sum->fast_ok == 4U && novel_score_safe)) &&"
            if old_entry in t:
                t = t.replace(old_entry, new_entry, 1)
            old_fb1 = "            tRA->hasGpuPreResolvedSA = false;\n            tRA->mapOneRead();\n            return;"
            new_fb1 = "            tRA->hasGpuPreResolvedSA = false;\n            gpubio_set_preresolved_sa(nullptr);\n            tRA->mapOneRead();\n            return;"
            assert old_fb1 in t, "fallback mapOneRead anchor missing"
            t = t.replace(old_fb1, new_fb1, 1)
            old_st = "        } else if (tRA->nA > 0) {\n            tRA->stitchPieces(tRA->Read1, tRA->Lread);\n        } else {"
            new_st = """        } else if (tRA->nA > 0) {
            tRA->stitchPieces(tRA->Read1, tRA->Lread);
            if (tRA->nW == 0 && tRA->Lread >= tRA->P.outFilterMatchNmin) {
                // Rare zero-window boundary: run exact upstream mapOneRead with properly populated
                // complement/reverse arrays (as upstream peMergeMates does) ONLY to determine unmapType,
                // then restore zero-window unmapped state so no alignment output changes.
                const uint savedLread = tRA->Lread;
                const uint savedRL0 = tRA->readLength[0], savedRL1 = tRA->readLength[1];
                const uint savedRNm = tRA->readNmates;
                const uint savedRO0 = tRA->readLengthOriginal[0], savedRO1 = tRA->readLengthOriginal[1];
                tRA->readLength[0] = savedLread; tRA->readLength[1] = 0; tRA->readNmates = 1;
                tRA->readLengthOriginal[0] = savedLread; tRA->readLengthOriginal[1] = 0;
                complementSeqNumbers(tRA->Read1[0], tRA->Read1[1], savedLread);
                for (uint ii = 0; ii < savedLread; ii++) tRA->Read1[2][savedLread - ii - 1] = tRA->Read1[1][ii];
                tRA->hasGpuPreResolvedSA = false;
                gpubio_set_preresolved_sa(nullptr);
                tRA->mapOneRead();
                tRA->uSubWinNonEmpty = (tRA->nW > 0);
                tRA->readLength[0] = savedRL0; tRA->readLength[1] = savedRL1; tRA->readNmates = savedRNm;
                tRA->readLengthOriginal[0] = savedRO0; tRA->readLengthOriginal[1] = savedRO1;
                complementSeqNumbers(tRA->Read1[0], tRA->Read1[1], savedLread);
                for (uint ii = 0; ii < savedLread; ii++) tRA->Read1[2][savedLread - ii - 1] = tRA->Read1[1][ii];
                tRA->nW = 0; tRA->nTr = 0; tRA->mapMarker = MARKER_NO_GOOD_WINDOW;
                tRA->trBest = tRA->trInit;
                tRA->trInit->maxScore = 0; tRA->trInit->nMatch = 0; tRA->trInit->rLength = 0;
            }
        } else {"""
            assert old_st in t, "stitchPieces branch anchor missing"
            t = t.replace(old_st, new_st, 1)
            guard_anchor = "        if (!gpu_ok || sum == nullptr || sum->fast_ok == 3U || sum->overflow != 0 || sum->n_p > tRA->P.seedPerReadNmax) {"
            assert guard_anchor in t
            t = t.replace(guard_anchor, "        tRA->uSubWinNonEmpty = false;\n" + guard_anchor, 1)
            old_mf = "                    RA->multMapSelect();\n                    RA->mappedFilter();"
            new_mf = """                    RA->multMapSelect();
                    RA->mappedFilter();
                    if (RA->uSubWinNonEmpty && RA->unmapType == 0) {
                        RA->unmapType = 1;
                        RA->statsRA.unmappedOther--;
                        RA->statsRA.unmappedShort++;
                    }"""
            assert old_mf in t, "mappedFilter anchor missing"
            t = t.replace(old_mf, new_mf, 1)
            mp.write_text(t)

    hp = src / "ReadAlign.h"
    if hp.is_file() and "uSubWinNonEmpty" not in hp.read_text():
        hs = hp.read_text()
        assert "        bool hasGpuPreResolvedSA;" in hs
        hp.write_text(hs.replace("        bool hasGpuPreResolvedSA;", "        bool hasGpuPreResolvedSA;\n        bool uSubWinNonEmpty;", 1))

    cp = src / "ReadAlign.cpp"
    if cp.is_file() and "uSubWinNonEmpty = false;" not in cp.read_text():
        cs = cp.read_text()
        assert "        hasGpuPreResolvedSA = false;" in cs
        cp.write_text(cs.replace("        hasGpuPreResolvedSA = false;", "        hasGpuPreResolvedSA = false;\n        uSubWinNonEmpty = false;", 1))

    m1 = src / "ReadAlign_mapOneRead.cpp"
    if m1.is_file() and "if (L==0) break;" not in m1.read_text():
        ms = m1.read_text()
        assert "                        Lmapped+=L;" in ms
        m1.write_text(ms.replace("                        Lmapped+=L;", "                        Lmapped+=L;\n                        if (L==0) break; // avoid non-advancing loop", 1))


def apply_l3_bulk_chim_parity(src: Path) -> None:
    """Restrict non-exact multi-locus/JDB fast emission when chimeric detection is on in bulk CLI."""
    mp = src / "StarMetalPipeline.cpp"
    if not mp.is_file():
        return
    t = mp.read_text()
    if "L3 bulk chim gate" in t:
        return
    marker = "/* L3 bulk chim gate */"
    reps = [
        (
            "if (gpu_ok && ((p_sum->fast_ok == 1U && P.pSolo.type != 0) || p_sum->fast_ok == 2U || (p_sum->fast_ok == 4U && novel_score_safe)) &&",
            "if (gpu_ok && ((p_sum->fast_ok == 1U && P.pSolo.type != 0) || ((p_sum->fast_ok == 2U || (p_sum->fast_ok == 4U && novel_score_safe)) && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0))) &&",
        ),
        (
            "if (!used_fast_contig && gpu_ok && p_sum->fast_ok == 5U &&",
            "if (!used_fast_contig && gpu_ok && p_sum->fast_ok == 5U && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0) &&",
        ),
        (
            "if (gpu_ok && (m_sum->fast_ok == 1U || m_sum->fast_ok == 2U) &&",
            "if (gpu_ok && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0) && (m_sum->fast_ok == 1U || m_sum->fast_ok == 2U) &&",
        ),
        (
            "if (!m_prepopulated && gpu_ok && m_sum->fast_ok == 5U &&",
            "if (!m_prepopulated && gpu_ok && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0) && m_sum->fast_ok == 5U &&",
        ),
    ]
    for old, new in reps:
        if new in t:
            continue
        assert old in t, f"L3 gate anchor not found: {old[:50]}"
        t = t.replace(old, new, 1)
    # Store marker as a comment at the end of file for idempotence
    t = t.rstrip() + "\n// " + marker.split("/* ")[1] + "\n"
    mp.write_text(t)


def apply_cli_fallback_normalization(src: Path) -> None:
    """Normalize CPU fallback to exact upstream --useMetal No semantics; fix 2-pass and PKO gating."""
    marker = "// CLI fallback normalization fix"
    # 1. Parameters.cpp: normalize useMetal="No" when canRun() is false before opening streams/buffers
    pc = src / "Parameters.cpp"
    if pc.is_file():
        t = pc.read_text()
        if "normalized useMetal=No for exact upstream CPU execution" not in t:
            if '#include "StarMetalPipeline.h"' not in t:
                idx = t.index("\n", t.index("#include"))
                t = t[:idx] + "\n#include \"StarMetalPipeline.h\"" + t[idx:]
            anchor = "    // openReadFiles depends on twoPass for reading SAM header"
            norm = (
                "    // Normalize CPU fallback to exact upstream --useMetal No semantics before opening streams/buffers\n"
                "    if ((useMetal == \"Yes\" || useMetal == \"yes\" || useMetal == \"1\") && !StarMetalPipeline::canRun(*this)) {\n"
                "        inOut->logMain << \"[STAR_gpu] GPU path not used for this configuration; normalized useMetal=No for exact upstream CPU execution.\\n\" << flush;\n"
                "        useMetal = \"No\";\n"
                "    }\n\n"
            )
            assert anchor in t, "openReadsFiles comment anchor missing in Parameters.cpp"
            t = t.replace(anchor, norm + anchor, 1)
            pc.write_text(t)

    # 2. StarMetalPipeline.cpp: canRun guards for twoPass and PairedKeepInputOrder
    mp = src / "StarMetalPipeline.cpp"
    if mp.is_file():
        t = mp.read_text()
        old1 = "    if (P.outFilterBySJoutStage != 0) return false;\n    if (P.outSAMbool && P.outSAMorder == \"PairedKeepInputOrder\" && P.runThreadN > 1) return false;"
        new1 = "    if (P.outFilterBySJoutStage != 0) return false;\n    if (P.twoPass.yes || P.sjdbInsert.pass1) return false;\n    if (P.outSAMbool && P.outSAMorder == \"PairedKeepInputOrder\") return false;"
        if old1 in t:
            t = t.replace(old1, new1, 1)
        # Ensure twoPass guard exists if PKO was already unconditioned
        if "P.twoPass.yes || P.sjdbInsert.pass1" not in t:
            t = t.replace("    if (P.outFilterBySJoutStage != 0) return false;",
                          "    if (P.outFilterBySJoutStage != 0) return false;\n    if (P.twoPass.yes || P.sjdbInsert.pass1) return false;", 1)
        if "P.outSAMorder == \"PairedKeepInputOrder\") return false;" not in t:
            t = t.replace('P.outSAMorder == "PairedKeepInputOrder" && P.runThreadN > 1', 'P.outSAMorder == "PairedKeepInputOrder"')
        mp.write_text(t)

    # 3. STAR.cpp: PKO fallback reason without thread restriction
    sp = src / "STAR.cpp"
    if sp.is_file():
        t = sp.read_text()
        t = t.replace('if (P.outSAMbool && P.outSAMorder == "PairedKeepInputOrder" && P.runThreadN > 1)',
                      'if (P.outSAMbool && P.outSAMorder == "PairedKeepInputOrder")')
        sp.write_text(t)

    # 4. ReadAlignChunk.cpp: skipChunkInAlloc only when canRun(P) is true (double protection)
    rc = src / "ReadAlignChunk.cpp"
    if rc.is_file():
        t = rc.read_text()
        if "StarMetalPipeline::canRun(P)" not in t:
            if '#include "StarMetalPipeline.h"' not in t:
                t = t.replace('#include "ReadAlignChunk.h"', '#include "ReadAlignChunk.h"\n#include "StarMetalPipeline.h"', 1)
            old_s = "                                  (P.pGe.gType != 101 && P.pSolo.type == 0 && P.readFilesTypeN == 1 && P.outFilterBySJoutStage == 0);"
            new_s = "                                  (P.pGe.gType != 101 && P.pSolo.type == 0 && P.readFilesTypeN == 1 && P.outFilterBySJoutStage == 0) &&\n                                  StarMetalPipeline::canRun(P);"
            assert old_s in t, "skipChunkInAlloc anchor missing"
            t = t.replace(old_s, new_s, 1)
            rc.write_text(t)


def apply_fast_mode_option(src: Path) -> None:
    """Add --fast Yes|No option (default No = strict 0-DIFF) with balanced fast_ok==1 mask and skip redundant stitch probe."""
    # 1. parametersDefault entry
    pd = src / "parametersDefault"
    if pd.is_file():
        t = pd.read_text()
        if "\nfast " not in t:
            block = (
                "fast                            No\n"
                "    string: GPU fast-path relaxation mode: No (default, strict 0-DIFF with upstream STAR) or Yes (allow multimapper tie / primary-secondary label differences for higher speed).\n\n"
            )
            t = t.replace("useMetal                        Yes", block + "useMetal                        Yes", 1)
            pd.write_text(t)

    # 2. Parameters.h fields
    ph = src / "Parameters.h"
    if ph.is_file():
        t = ph.read_text()
        if "string fast;" not in t:
            t = t.replace("        string useMetal;", "        string fast;\n        int fastMask;\n        string useMetal;", 1)
            ph.write_text(t)

    # 3. Parameters.cpp registration and fastMask parsing
    pc = src / "Parameters.cpp"
    if pc.is_file():
        t = pc.read_text()
        if '"fast", &fast' not in t:
            t = t.replace('parArray.push_back(new ParameterInfoScalar <string> (-1, -1, "useMetal", &useMetal));',
                          'parArray.push_back(new ParameterInfoScalar <string> (-1, -1, "useMetal", &useMetal));\n    parArray.push_back(new ParameterInfoScalar <string> (-1, -1, "fast", &fast));', 1)
        if "fastMask = 27;" not in t:
            parse_code = (
                "    // Parse GPU fast relaxation mode into bitmask (Yes = 27: balanced fast_ok==1/2/5 + merged, novel kept on CPU)\n"
                "    fastMask = 0;\n"
                "    if (fast == \"Yes\" || fast == \"yes\") {\n"
                "        fastMask = 27;\n"
                "    } else if (fast != \"No\" && fast != \"no\" && fast != \"0\") {\n"
                "        try { fastMask = std::stoi(fast); } catch (...) { fastMask = 0; }\n"
                "        if (fastMask < 0 || fastMask > 31) {\n"
                "            ostringstream errOut;\n"
                "            errOut << \"EXITING: invalid value for parameter fast: \" << fast << \"\\nSOLUTION: use fast No or fast Yes\\n\";\n"
                "            exitWithError(errOut.str(), std::cerr, inOut->logMain, EXIT_CODE_PARAMETER, *this);\n"
                "        }\n"
                "    }\n\n"
            )
            t = t.replace("    twoPass.yes=false;", parse_code + "    twoPass.yes=false;", 1)
        pc.write_text(t)

    # 4. StarMetalPipeline.cpp gate wiring and redundant stitch probe skip
    mp = src / "StarMetalPipeline.cpp"
    if mp.is_file():
        t = mp.read_text()
        import re as _re_inc
        _hpp_rel = Path("../../backend/cuda_hip/star_bridge/metal_align_backend.hpp")
        _hpp_abs = src.resolve() / _hpp_rel
        if _hpp_abs.is_file():
            t = _re_inc.sub(r'#include\s+"[^"]*metal_align_backend\.hpp"', '#include "' + str(_hpp_rel) + '"', t)
        old1 = "((p_sum->fast_ok == 1U && P.pSolo.type != 0) || ((p_sum->fast_ok == 2U || (p_sum->fast_ok == 4U && novel_score_safe)) && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0)))"
        new1 = "((p_sum->fast_ok == 1U && (P.pSolo.type != 0 || (P.fastMask & 1) != 0)) || (p_sum->fast_ok == 2U && (P.fastMask & 2) != 0) || (p_sum->fast_ok == 2U && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0)) || ((p_sum->fast_ok == 4U && novel_score_safe) && ((P.fastMask & 4) != 0 || !(P.pCh.segmentMin > 0 && P.pSolo.type == 0))))"
        if old1 in t:
            t = t.replace(old1, new1, 1)
        old2 = "if (!used_fast_contig && gpu_ok && p_sum->fast_ok == 5U && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0) &&"
        new2 = "if (!used_fast_contig && gpu_ok && p_sum->fast_ok == 5U && ((P.fastMask & 8) != 0 || !(P.pCh.segmentMin > 0 && P.pSolo.type == 0)) &&"
        if old2 in t:
            t = t.replace(old2, new2, 1)
        old3 = "if (gpu_ok && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0) && (m_sum->fast_ok == 1U || m_sum->fast_ok == 2U) &&"
        new3 = "if (gpu_ok && ((P.fastMask & 16) != 0 || !(P.pCh.segmentMin > 0 && P.pSolo.type == 0)) && (m_sum->fast_ok == 1U || m_sum->fast_ok == 2U) &&"
        if old3 in t:
            t = t.replace(old3, new3, 1)
        old4 = "if (!m_prepopulated && gpu_ok && !(P.pCh.segmentMin > 0 && P.pSolo.type == 0) && m_sum->fast_ok == 5U &&"
        new4 = "if (!m_prepopulated && gpu_ok && ((P.fastMask & 16) != 0 || !(P.pCh.segmentMin > 0 && P.pSolo.type == 0)) && m_sum->fast_ok == 5U &&"
        if old4 in t:
            t = t.replace(old4, new4, 1)
        # Skip redundant mapOneRead stitch probe in bulk fast mode (source may have been gated with P.fastMask==0 already)
        t = t.replace("if (tRA->nW == 0 && tRA->Lread >= tRA->P.outFilterMatchNmin && P.fastMask == 0) {",
                      "if (tRA->nW == 0 && tRA->Lread >= tRA->P.outFilterMatchNmin && (P.fastMask == 0 || P.pSolo.type != 0)) {")
        t = t.replace("if (tRA->nW == 0 && tRA->Lread >= tRA->P.outFilterMatchNmin) {",
                      "if (tRA->nW == 0 && tRA->Lread >= tRA->P.outFilterMatchNmin && (P.fastMask == 0 || P.pSolo.type != 0)) {", 1) if 'P.fastMask == 0 || P.pSolo.type != 0' not in t else t
        mp.write_text(t)


def apply_gpu_vram_fallback_guard(src: Path) -> None:
    """In-pipeline exact host fallback on GPU index/VRAM preallocation failure (avoids deadlocks/crashes on smaller VRAM cards)."""
    mp = src / "StarMetalPipeline.cpp"
    if not mp.is_file():
        return
    t = mp.read_text()
    if "force_host_fallback" in t:
        return
    old_b = (
        "    if (!used_prebind && !bindMetalIndexInto(P, mapGen, cpu_sim, local_state)) {\n"
        "        P.inOut->logMain << \"[Metal] Metal GPU unavailable in current environment; falling back to CPU threads.\\n\" << flush;\n"
        "        P.iReadAll = 0;\n"
        "        local_state.cleanup();\n"
        "        return false;\n"
        "    }\n"
        "    auto smp_t_idx = std::chrono::steady_clock::now();\n"
        "    gpubio::MetalAlignBackend* backend_ptr = local_state.backend.get();"
    )
    new_b = (
        "    bool force_host_fallback = false;\n"
        "    if (!used_prebind && !bindMetalIndexInto(P, mapGen, cpu_sim, local_state)) {\n"
        "        P.inOut->logMain << \"[STAR_gpu] GPU index/VRAM preallocation insufficient; switching to in-pipeline exact host CPU alignment (0-DIFF).\\n\" << flush;\n"
        "        P.iReadAll = 0;\n"
        "        local_state.cleanup();\n"
        "        force_host_fallback = true;\n"
        "    }\n"
        "    auto smp_t_idx = std::chrono::steady_clock::now();\n"
        "    gpubio::MetalAlignBackend* backend_ptr = local_state.backend.get();"
    )
    if old_b not in t:
        print("[vram_guard] bind anchor mismatch, skipped");
        return
    t = t.replace(old_b, new_b, 1)
    t = t.replace("slots[s].init(P.readNends, backend_ptr->get_prealloc_slot(s));",
                  "slots[s].init(P.readNends, force_host_fallback ? nullptr : backend_ptr->get_prealloc_slot(s));", 1)
    t = t.replace("        if (cpu_sim) {\n            backend_ptr->search_seeds_batch(bview, seed_params, sl.gpu_out, true);",
                  "        if (force_host_fallback) {\n            sl.gpu_out.used_metal_gpu = false;\n        } else if (cpu_sim) {\n            backend_ptr->search_seeds_batch(bview, seed_params, sl.gpu_out, true);", 1)
    t = t.replace("gpubio::Status st = cpu_sim ? gpubio::Status::Ok : backend_ptr->wait_async_slot(cur, sl.gpu_out);",
                  "gpubio::Status st = (cpu_sim || force_host_fallback) ? gpubio::Status::Ok : backend_ptr->wait_async_slot(cur, sl.gpu_out);", 1)
    t = t.replace("bool gpu_ok = cpu_sim ? true : (st == gpubio::Status::Ok && sl.gpu_out.used_metal_gpu);",
                  "bool gpu_ok = force_host_fallback ? false : (cpu_sim ? true : (st == gpubio::Status::Ok && sl.gpu_out.used_metal_gpu));", 1)
    t = t.replace("        g_prebound = std::move(local_state);",
                  "    if (!force_host_fallback)\n        g_prebound = std::move(local_state);", 1)
    mp.write_text(t)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: apply_starcompat.py <star_source_dir>", file=sys.stderr)
        return 2
    src = Path(sys.argv[1])
    apply_host_parity_fixes(src)
    apply_l3_bulk_chim_parity(src)
    apply_cli_fallback_normalization(src)
    apply_fast_mode_option(src)
    apply_gpu_vram_fallback_guard(src)

    # --- 1. GPU on by default; upstream STAR command needs no extra flag ----
    p = src / "parametersDefault"
    if not p.is_file():
        print(f"missing {p}", file=sys.stderr)
        return 1
    text = p.read_text()
    text, n = re.subn(r"(?m)^(useMetal\s+)No\s*$", r"\1Yes", text)
    if n == 0 and not re.search(r"(?m)^useMetal\s+Yes\s*$", text):
        print("useMetal default anchor not found in parametersDefault", file=sys.stderr)
        return 1
    help_desc = (
        "Yes/No - enable GPU accelerated alignment (CUDA or AMD ROCm/HIP; default Yes; No forces CPU path). "
        "Select a GPU with CUDA_VISIBLE_DEVICES (NVIDIA) or HIP_VISIBLE_DEVICES (AMD); "
        "VRAM tier (full / hybrid / mapped) adapts automatically to free VRAM."
    )
    text, nh = re.subn(
        r"(?m)^(\s*string:\s*)Yes/No - enable Apple Silicon Metal zero-copy GPU seed search and async double-buffered pipeline\.?\s*$",
        lambda m: m.group(1) + help_desc,
        text,
    )
    if nh == 0 and help_desc not in text:
        print("useMetal help description anchor not found in parametersDefault", file=sys.stderr)
        return 1

    gpu_help = (
        "gpuDevice                      -1\n"
        "    int: GPU device index to use (>=0 selects that GPU; -1 = auto, honor CUDA_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES or use device 0).\n"
    )
    if "gpuDevice" not in text:
        m = re.search(r"(?m)^useMetal\s+Yes\s*\n\s*string:[^\n]*\n", text)
        if not m:
            print("useMetal block not found for gpuDevice insertion", file=sys.stderr)
            return 1
        pos = m.end()
        text = text[:pos] + "\n\n" + gpu_help + text[pos:]
    p.write_text(text)

    # --- 1b. Register gpuDevice in Parameters.h / Parameters.cpp ----------
    ph_p = src / "Parameters.h"
    ph = ph_p.read_text()
    if "gpuDevice" not in ph:
        anchor = "        string useMetal; // Yes / No: Apple Silicon Metal GPU zero-copy acceleration\n"
        if anchor not in ph:
            print("Parameters.h useMetal anchor not found", file=sys.stderr)
            return 1
        ph = ph.replace(anchor, anchor + "        int gpuDevice = -1; // GPU index >=0, or -1 for auto (CUDA_VISIBLE_DEVICES/HIP_VISIBLE_DEVICES)\n", 1)
        ph_p.write_text(ph)

    pc_p = src / "Parameters.cpp"
    pc = pc_p.read_text()
    if '"gpuDevice"' not in pc:
        anchor = '    parArray.push_back(new ParameterInfoScalar <string> (-1, -1, "useMetal", &useMetal));\n'
        if anchor not in pc:
            print("Parameters.cpp useMetal anchor not found", file=sys.stderr)
            return 1
        pc = pc.replace(anchor, anchor + '    parArray.push_back(new ParameterInfoScalar <int> (-1, -1, "gpuDevice", &gpuDevice));\n', 1)
        pc_p.write_text(pc)

    # --- 1c. Apply --gpuDevice before GPU warmupAsync()/backend init -------
    st_p = src / "STAR.cpp"
    st = st_p.read_text()
    if "gb_parse_gpu_device" not in st:
        anchor = "    auto pt_t0 = std::chrono::steady_clock::now();\n"
        dev_code = r'''    // --gpuDevice=N / --gpuDevice N: pin visible GPU before any CUDA/HIP init (warmupAsync).
    int gb_parse_gpu_device = -1;
    bool gb_gpu_device_seen = false;
    bool gb_cpu_forced = false;
    for (int ia = 1; ia < argInN; ++ia) {
        const char* val = nullptr;
        if (strcmp(argIn[ia], "--useMetal") == 0 && ia + 1 < argInN) {
            const char* mv = argIn[ia + 1];
            gb_cpu_forced = !(strcmp(mv, "Yes") == 0 || strcmp(mv, "yes") == 0 || strcmp(mv, "1") == 0);
        } else if (strncmp(argIn[ia], "--useMetal=", 11) == 0) {
            const char* mv = argIn[ia] + 11;
            gb_cpu_forced = !(strcmp(mv, "Yes") == 0 || strcmp(mv, "yes") == 0 || strcmp(mv, "1") == 0);
        }
        if (strcmp(argIn[ia], "--gpuDevice") == 0 && ia + 1 < argInN) {
            val = argIn[ia + 1];
        } else if (strncmp(argIn[ia], "--gpuDevice=", 12) == 0) {
            val = argIn[ia] + 12;
        }
        if (val != nullptr) {
            char* endp = nullptr;
            long d = std::strtol(val, &endp, 10);
            if (endp == val || *endp != '\0' || d < -1 || d > 1024) {
                std::fprintf(stderr, "EXITING because of fatal ERROR: invalid --gpuDevice value '%s' (expected -1 or GPU index >= 0)\n", val);
                std::exit(102);
            }
            gb_parse_gpu_device = static_cast<int>(d);
            gb_gpu_device_seen = true;
        }
    }
    if (!gb_cpu_forced && gb_gpu_device_seen && gb_parse_gpu_device >= 0) {
        std::string dev_str = std::to_string(gb_parse_gpu_device);
        setenv("CUDA_VISIBLE_DEVICES", dev_str.c_str(), 1);
        setenv("HIP_VISIBLE_DEVICES", dev_str.c_str(), 1);
        if (!StarMetalPipeline::isGpuAvailable()) {
            std::fprintf(stderr, "EXITING because of fatal ERROR: --gpuDevice=%d requested, but no GPU is visible at that index\n",
                         gb_parse_gpu_device);
            std::exit(102);
        }
        std::fprintf(stderr, "[Metal] --gpuDevice=%d selected (CUDA_VISIBLE_DEVICES=%s, HIP_VISIBLE_DEVICES=%s)\n",
                     gb_parse_gpu_device, dev_str.c_str(), dev_str.c_str());
    }

    // CPU feature preflight: this build uses AVX2/FMA kernels; fail loudly instead of SIGILL.
#if defined(__x86_64__) && defined(__GNUC__)
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        std::fprintf(stderr, "EXITING because of fatal ERROR: STAR_gpu requires x86-64 CPU with AVX2 and FMA support (this CPU does not advertise them).\\n");
        std::exit(102);
    }
#endif

'''
        if anchor not in st:
            print("STAR.cpp pt_t0 anchor not found", file=sys.stderr)
            return 1
        st = st.replace(anchor, dev_code + anchor, 1)
        st = st.replace("#include <thread>\n", "#include <thread>\n#include <string>\n", 1)
        st_p.write_text(st)

    # --- 1d. STAR_gpu product identity (keep upstream STAR version line for parsers) ---
    if "STAR_gpu version=" not in st:
        st = st.replace(
            'cout << "Usage: STAR  [options]... --genomeDir /path/to/genome/index/   --readFilesIn R1.fq R2.fq\\n";',
            'cout << "Usage: STAR_gpu  [options]... --genomeDir /path/to/genome/index/   --readFilesIn R1.fq R2.fq\\n";',
            1,
        )
        st = st.replace(
            'cout << "Spliced Transcripts Alignment to a Reference (c) Alexander Dobin, 2009-2022\\n\\n";',
            'cout << "STAR_gpu: GPU-accelerated Spliced Transcripts Alignment to a Reference (gpubio CUDA/HIP backend; based on STAR (c) Alexander Dobin, 2009-2022)\\n\\n";',
            1,
        )
        st = st.replace(
            '    cout << "STAR version=" << STAR_VERSION << "\\n";',
            '    cout << "STAR_gpu version=" << STAR_VERSION << "\\n";\n    cout << "STAR version=" << STAR_VERSION << "\\n";',
            1,
        )
        st_p.write_text(st)

    pc = pc_p.read_text()
    if '"STAR_gpu "' not in pc:
        old_v = 'if (oneArg=="--version") {//print version and exit\n                std::cout << STAR_VERSION <<std::endl;'
        new_v = 'if (oneArg=="--version") {//print version and exit\n                std::cout << STAR_VERSION << " (STAR_gpu)" <<std::endl;'
        if old_v in pc:
            pc = pc.replace(old_v, new_v, 1)
        pc = pc.replace(
            'inOut->logMain << "STAR version=" << STAR_VERSION << "\\n";',
            'inOut->logMain << "STAR_gpu version=" << STAR_VERSION << " (gpubio CUDA/HIP GPU backend)\\n";\n    inOut->logMain << "STAR version=" << STAR_VERSION << "\\n";',
            1,
        )
        pc_p.write_text(pc)


    # --- 1f. Early no-GPU preflight: force P.useMetal=No before any GPU thread/spawn ---
    st = st_p.read_text()
    st = st.replace(
        "        if (wantMetal && !nonAlign) {\n            StarMetalPipeline::warmupAsync();\n        }",
        "        if (wantMetal && !nonAlign && StarMetalPipeline::isGpuAvailable()) {\n            StarMetalPipeline::warmupAsync();\n        }",
        1,
    )
    preflight_anchor = "    P.inputParameters(argInN, argIn);\n"
    preflight_code = (
        "    if ((P.runMode == \"alignReads\" || P.runMode == \"soloCellFiltering\") &&\n"
        "        (P.useMetal == \"Yes\" || P.useMetal == \"yes\" || P.useMetal == \"1\") &&\n"
        "        !StarMetalPipeline::isGpuAvailable()) {\n"
        "        std::fprintf(stderr, \"[STAR_gpu] Warning: no usable GPU detected (check NVIDIA/AMD driver and visible devices); automatically falling back to CPU path (--useMetal No).\\n\");\n"
        "        P.useMetal = \"No\";\n"
        "    }\n"
    )
    if preflight_code not in st:
        if preflight_anchor not in st:
            print("STAR.cpp inputParameters anchor not found", file=sys.stderr)
            return 1
        st = st.replace(preflight_anchor, preflight_anchor + preflight_code, 1)
        st_p.write_text(st)

    # --- 2. Restore upstream automatic BAM-sort parameter defaults ----------
    par = src / "Parameters.cpp"
    if not par.is_file():
        print(f"missing {par}", file=sys.stderr)
        return 1
    pt = par.read_text()
    pt2 = pt.replace(
        "outBAMsortingThreadNactual=min(8, runThreadN);",
        "outBAMsortingThreadNactual=min(6, runThreadN);",
    )
    old_block = (
        'uint32 minAutoBins = (useMetal == "Yes" || useMetal == "yes" || useMetal == "1") '
        "? max((uint32)outBAMsortingThreadNactual * 16, (uint32)256) "
        ": (uint32)outBAMsortingThreadNactual * 3;\n"
        "                outBAMcoordNbins = max(minAutoBins, outBAMsortingBinsN);"
    )
    new_block = "outBAMcoordNbins=max((uint32)outBAMsortingThreadNactual*3,outBAMsortingBinsN);"
    if old_block in pt2:
        pt2 = pt2.replace(old_block, new_block)
    elif new_block not in pt2:
        print("starcompat: BAM auto-default anchor not found in Parameters.cpp", file=sys.stderr)
        return 1
    if pt2 != pt:
        par.write_text(pt2)
        print("starcompat: restored upstream BAM auto defaults (min(6,threads); bins=threads*3 override outBAMsortingBinsN)")

    # --- 1e. Explicit CPU-fallback diagnostics in STAR.cpp ----------------
    st = st_p.read_text()
    if "gb_gpu_fallback_reason" not in st:
        helper_fn = r"""
static std::string gb_gpu_fallback_reason(Parameters& P) {
    if (P.useMetal != "Yes" && P.useMetal != "yes" && P.useMetal != "1") return "";
    if (P.runMode != "alignReads" && P.runMode != "soloCellFiltering") return "";
    if (!StarMetalPipeline::isGpuAvailable())
        return "no usable GPU detected (check NVIDIA/AMD driver, visible devices, or --gpuDevice index; pass --useMetal No to force CPU)";
    if (P.var.yes) return "--var (variation/WASP-aware alignment) is not supported on the GPU path";
    if (P.wasp.yes) return "--wasp is not supported on the GPU path";
    if (P.twoPass.yes || P.sjdbInsert.pass1) return "2-pass / sjdbInsert pass1 runs on the upstream CPU path";
    if (P.pGe.gType == 101) return "SuperTranscriptome (genomeType 101) uses SpliceGraph on the CPU path";
    if (P.pSolo.type != 0 && !(P.pSolo.type == P.pSolo.SoloTypes::CB_UMI_Simple && P.readNmates == 1 && P.readNends == 2))
        return "this STARsolo configuration (only 10x CB_UMI_Simple with separate barcode read is GPU-accelerated) uses the CPU path";
    if (P.readFilesTypeN != 1) return "inputAlignmentsFromBAM uses the CPU path";
    if (P.outFilterBySJoutStage != 0) return "--outFilterBySJout uses the CPU path";
    if (P.outSAMbool && P.outSAMorder == "PairedKeepInputOrder" && P.runThreadN > 1)
        return "--outSAMorder PairedKeepInputOrder uses the CPU path";
    if (P.pClip.adapterType[0] == "CellRanger4") return "--clipAdapterType CellRanger4 uses the CPU path";
    return "";
}
"""
        anchor_ns = "void usage(int usageType)\n"
        if anchor_ns not in st:
            print("STAR.cpp usage anchor not found", file=sys.stderr)
            return 1
        st = st.replace(anchor_ns, helper_fn + "\n" + anchor_ns, 1)
        run_anchor = "        if (!ranMetal) {\n"
        if run_anchor not in st:
            print("STAR.cpp !ranMetal anchor not found", file=sys.stderr)
            return 1
        st = st.replace(
            run_anchor,
            "        if (!ranMetal) {\n"
            "            const std::string gb_fb_why = gb_gpu_fallback_reason(P);\n"
            "            if (!gb_fb_why.empty()) {\n"
            "                P.inOut->logMain << \"[STAR_gpu] GPU path not used: \" << gb_fb_why << \". Running upstream CPU STAR path (0-DIFF).\\n\" << flush;\n"
            "            }\n",
            1,
        )
        st_p.write_text(st)

    print("starcompat: useMetal default=Yes (optional --useMetal No forces CPU)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
