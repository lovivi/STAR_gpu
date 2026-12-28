#!/usr/bin/env python3
"""Compare two STAR_gpu output directories without third-party packages.

Usage:
    python3 check_parity.py <cpu_dir> <gpu_dir>

Prints a JSON summary on stdout and exits with code 0 if strict L1 parity holds
(non-timing Log.final lines, SJ.out.tab, and ReadsPerGene.out.tab identical).
"""
import json
import sys
from pathlib import Path


def load_log_nonchim(d: Path):
    p = d / "Log.final.out"
    if not p.is_file():
        return None
    out = []
    for line in p.read_text(errors="replace").splitlines():
        low = line.lower()
        if "started" in low or "finished" in low or "mapping speed" in low:
            continue
        if "chimeric" in low:
            # Keep chimeric lines in strict mode, but allow callers to also inspect non-chim
            pass
        out.append(line)
    return out


def load_sj(d: Path):
    p = d / "SJ.out.tab"
    if not p.is_file():
        return None
    lines = [l for l in p.read_text(errors="replace").splitlines() if l]
    return sorted(lines)


def load_rpg(d: Path):
    p = d / "ReadsPerGene.out.tab"
    if not p.is_file():
        return None
    rows = {}
    for line in p.read_text(errors="replace").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 5 and parts[0]:
            rows[parts[0]] = parts[1:5]
    return rows


def main():
    if len(sys.argv) != 3:
        print("usage: check_parity.py <dir_a> <dir_b>", file=sys.stderr)
        return 2
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    la, lb = load_log_nonchim(a), load_log_nonchim(b)
    sa, sb = load_sj(a), load_sj(b)
    ra, rb = load_rpg(a), load_rpg(b)

    missing = la is None or lb is None or sa is None or sb is None or ra is None or rb is None
    log_diff = 0 if (la is not None and la == lb) else sum(1 for x, y in zip(la or [], lb or []) if x != y) + abs(len(la or []) - len(lb or []))
    sj_diff = 0 if (sa is not None and sa == sb) else (len(set(sa or []) ^ set(sb or [])))
    if ra is not None and rb is not None:
        keys = set(ra) | set(rb)
        rpg_diff_genes = sum(1 for k in keys if ra.get(k) != rb.get(k))
    else:
        rpg_diff_genes = -1

    ok = (not missing) and log_diff == 0 and sj_diff == 0 and rpg_diff_genes == 0
    res = {
        "l1_equal": ok,
        "log_diff_lines": log_diff,
        "sj_diff_rows": sj_diff,
        "rpg_diff_genes": rpg_diff_genes,
        "missing_files": missing,
    }
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
