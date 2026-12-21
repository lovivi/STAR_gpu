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


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: apply_starcompat.py <star_source_dir>", file=sys.stderr)
        return 2
    src = Path(sys.argv[1])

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
    print("starcompat: useMetal default=Yes (optional --useMetal No forces CPU)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
