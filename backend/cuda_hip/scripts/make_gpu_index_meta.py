#!/usr/bin/env python3
"""Reconstruct offline meta/sjdb/chr files for replay_star_gpu_windows.cu.

Defaults match the GRCh38 STAR index and default STAR 2.7.11b window settings
used by the validation runs.  The production backend should use its own
in-memory IndexMeta/SjdbEntry/chr tables when this is integrated.
"""
import argparse
import math
import struct
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('index', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--win-bits', type=int, default=16)
    ap.add_argument('--win-anchor-dist', type=int, default=9)
    ap.add_argument('--win-flank', type=int, default=4)
    ap.add_argument('--max-windows', type=int, default=10000)
    ap.add_argument('--seed-cap', type=int, default=50)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cs = [int(x) for x in (a.index / 'chrStart.txt').read_text().split()]
    cl = [int(x) for x in (a.index / 'chrLength.txt').read_text().split()]
    nchr = len(cl)
    ngen = (a.index / 'Genome').stat().st_size
    sj_g = cs[nchr]
    params = {}
    for line in (a.index / 'genomeParameters.txt').read_text().splitlines():
        if '\t' in line:
            k, v = line.split('\t', 1)
            params[k] = v.strip()
    chr_bits = int(params.get('genomeChrBinNbits', '18'))
    ov = int(params.get('sjdbOverhang', '0'))
    sj_len = 2 * ov + 1
    lines = (a.index / 'sjdbInfo.txt').read_text().splitlines()
    sj_n, file_ov = map(int, lines[0].split())
    if ov and file_ov != ov:
        raise SystemExit('sjdbOverhang mismatch')
    if not ov:
        ov = file_ov
        sj_len = 2 * ov + 1
    if len(lines) - 1 != sj_n:
        raise SystemExit('sjdb count mismatch')
    g_strand_bit = max(32, int(math.floor(math.log2(ngen))) + 1)
    g_strand_mask = ((1 << 64) - 1) ^ (1 << g_strand_bit)
    meta = struct.pack('<9Q10IQ', ngen, 0, 0, sj_g, 0, g_strand_mask,
                       0, 0, 0, g_strand_bit, g_strand_bit + 1,
                       g_strand_bit + 3, 14, int(params.get('genomeSAsparseD', '1')),
                       0, ov, sj_len, sj_n, 0, 0)
    assert len(meta) == 120
    (a.out / 'meta.bin').write_bytes(meta)
    with (a.out / 'sjdb.bin').open('wb') as f:
        for line in lines[1:]:
            v = list(map(int, line.split()))
            dstart, aend, motif, sl, sr, strand = v[:6]
            ds = dstart - ov
            as_ = aend + 1
            if motif == 0:
                ds += sl
                as_ += sl
            f.write(struct.pack('<QQBBBB I', ds, as_, motif & 255, sl & 255,
                                sr & 255, strand & 255, 0))
    win_chr_bits = chr_bits - a.win_bits
    win_n = ngen // (1 << a.win_bits) + 1
    chrbin_n = sj_g // (1 << chr_bits) + 1
    chrbin = [0] * chrbin_n
    ichr = 1
    for ii in range(chrbin_n):
        if ichr < nchr and ii * (1 << chr_bits) >= cs[ichr]:
            ichr += 1
        chrbin[ii] = ichr - 1
    chr_tab = [chrbin[b >> win_chr_bits] if (b >> win_chr_bits) < chrbin_n else nchr
               for b in range(win_n)]
    cfg = struct.pack('<8Q', win_n, a.win_bits, a.win_anchor_dist, a.win_flank,
                      a.max_windows, a.seed_cap, sj_g, ngen)
    (a.out / 'chr.bin').write_bytes(
        cfg + b''.join(struct.pack('<Q', x) for x in chr_tab))
    print(f'index={a.index} out={a.out} nGenome={ngen} winBinN={win_n} '
          f'sjGstart={sj_g} sjdbN={sj_n} overhang={ov}')


if __name__ == '__main__':
    main()
