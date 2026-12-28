#!/usr/bin/env python3
"""Generate a reproducible synthetic paired-end RNA-seq read set from a reference FASTA.

Uses a fixed random seed so every run produces identical read sequences.
Parameters mimic typical Illumina paired-end libraries (fragment length ~N(335, 30),
2x150 bp reads, ~0.4% substitution sequencing error per base).

Usage:
    python3 demo/gen_reads.py <genome.fa> <out_dir> [--pairs 6000000]
"""
import argparse
import gzip
import random
from pathlib import Path

COMP = str.maketrans("ACGTN", "TGCAN")
BASES = "ACGT"


def revcomp(s: str) -> str:
    return s.translate(COMP)[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("genome_fa")
    ap.add_argument("out_dir")
    ap.add_argument("--pairs", type=int, default=6000000)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    seq_parts = []
    for line in open(args.genome_fa, errors="replace"):
        if not line.startswith(">"):
            seq_parts.append(line.strip().upper())
    seq = "".join(seq_parts)
    n_seq = len(seq)
    if n_seq < 1000:
        raise SystemExit("reference sequence too short")

    rng = random.Random(42)
    n_pairs = args.pairs
    r1_path = out / f"sim_{n_pairs}_R1.fq.gz"
    r2_path = out / f"sim_{n_pairs}_R2.fq.gz"

    with gzip.open(r1_path, "wt", compresslevel=1) as f1, gzip.open(r2_path, "wt", compresslevel=1) as f2:
        qual = "I" * 150
        for i in range(n_pairs):
            frag_len = int(rng.gauss(335, 30))
            if frag_len < 300:
                frag_len = 300
            elif frag_len > 420:
                frag_len = 420
            pos = rng.randrange(0, n_seq - frag_len)
            s = seq[pos:pos + frag_len]
            r1 = list(s[:150])
            r2 = list(revcomp(s[-150:]))
            for arr in (r1, r2):
                if rng.random() < 0.55:
                    idx = rng.randrange(150)
                    arr[idx] = BASES[rng.randrange(4)]
            f1.write(f"@sim_{i}/1\n{''.join(r1)}\n+\n{qual}\n")
            f2.write(f"@sim_{i}/2\n{''.join(r2)}\n+\n{qual}\n")

    print(f"{r1_path}\n{r2_path}")


if __name__ == "__main__":
    main()
