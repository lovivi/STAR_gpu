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
    p.write_text(text)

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
