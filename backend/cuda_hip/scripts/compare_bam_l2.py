#!/usr/bin/env python3
"""L2 BAM alignment-set comparison for CPU-vs-GPU parity.

Definition (accepted project L2 criterion):
  * Every read/alignment record must keep the same chromosome, position, CIGAR,
    MAPQ, mate fields, sequence and quality.
  * The global primary/secondary designation among equal-score alignments and
    the auxiliary tags (including NH/HI/AS/nM/NM ordering) are NOT required to
    be identical; FLAG bit 0x100 (secondary) is cleared before comparison and
    all aux tags are ignored.
  * Per-QNAME multiplicities are compared (order of records in BAM is ignored).

Exit code 0 when the canonical per-QNAME alignment multisets are identical.
"""
import argparse
import collections
import gzip
import hashlib
import struct
import sys


def canonical_per_qname(path):
    with gzip.open(path, 'rb') as f:
        magic = f.read(4)
        if magic != b'BAM\x01':
            raise SystemExit(f'not a BAM file: {path}')
        l_text = struct.unpack('<I', f.read(4))[0]
        f.read(l_text)
        n_ref = struct.unpack('<I', f.read(4))[0]
        for _ in range(n_ref):
            l_name = struct.unpack('<I', f.read(4))[0]
            f.read(l_name + 4)
        data = f.read()
    out = collections.defaultdict(collections.Counter)
    off = 0
    while off < len(data):
        bs = struct.unpack_from('<i', data, off)[0]
        rec = data[off + 4:off + 4 + bs]
        off += 4 + bs
        lrn = rec[8]
        flag = struct.unpack_from('<H', rec, 14)[0] & ~0x100
        qn = bytes(rec[32:32 + lrn].rstrip(b'\0'))
        nco = struct.unpack_from('<H', rec, 12)[0]
        lseq = struct.unpack_from('<i', rec, 16)[0]
        rest = 32 + lrn
        sp = rest + 4 * nco
        sbn = (lseq + 1) // 2
        # core with 0x100-cleared flag, qname, cigar, seq, qual; excludes aux tags
        key = rec[0:14] + struct.pack('<H', flag) + rec[16:32] + rec[32:sp + sbn + lseq]
        out[qn][hashlib.blake2b(key, digest_size=16).digest()] += 1
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cpu_bam')
    ap.add_argument('gpu_bam')
    ap.add_argument('--max-examples', type=int, default=20)
    args = ap.parse_args()
    a = canonical_per_qname(args.cpu_bam)
    b = canonical_per_qname(args.gpu_bam)
    keys = set(a) | set(b)
    diffs = [q for q in keys if a.get(q) != b.get(q)]
    print(f'cpu_qnames={len(a)} gpu_qnames={len(b)} union_qnames={len(keys)} canonical_diff_qnames={len(diffs)}')
    for q in diffs[:args.max_examples]:
        print('DIFF_QNAME', q.decode('latin1'))
    if diffs:
        print('L2_RESULT: FAIL')
        return 1
    print('L2_RESULT: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())
