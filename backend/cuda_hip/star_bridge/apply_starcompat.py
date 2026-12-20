#!/usr/bin/env python3
"""STAR 2.7.11b CLI compatibility layer for the GPU build.

The GPU binary must accept the same command line as upstream STAR without an
extra activation flag (seamless migration).  The only additive flag is the
optional ``--useMetal No`` escape hatch for forcing the CPU path.

This patch changes the *default* value of the existing ``useMetal`` parameter
in STAR's parametersDefault blob to ``Yes``.  It does not add/remove any of the
205 upstream STAR parameters and does not require any GPUBIO_* environment
variable to run the GPU path.
"""
from pathlib import Path
import re
import sys


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: apply_starcompat.py <star_source_dir>", file=sys.stderr)
        return 2
    src = Path(sys.argv[1])
    p = src / "parametersDefault"
    if not p.is_file():
        print(f"missing {p}", file=sys.stderr)
        return 1
    text = p.read_text()

    # Default GPU activation unless the user explicitly passes --useMetal No
    # (or a parameter file sets useMetal).
    text, n = re.subn(r"(?m)^(useMetal\s+)No\s*$", r"\1Yes", text)
    if n == 0 and not re.search(r"(?m)^useMetal\s+Yes\s*$", text):
        print("useMetal default anchor not found in parametersDefault", file=sys.stderr)
        return 1
    # Make the additive option self-explanatory in --help output.
    text = re.sub(
        r"(?m)^(\s*string:\s*)Yes/No - enable Apple Silicon Metal zero-copy GPU seed search and async double-buffered pipeline\s*$",
        r"\1Yes/No - enable GPU accelerated alignment (default Yes; No forces CPU path)",
        text,
    )
    p.write_text(text)
    print("starcompat: useMetal default=Yes (optional --useMetal No forces CPU)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
