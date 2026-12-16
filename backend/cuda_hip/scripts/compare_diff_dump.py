#!/usr/bin/env python3
"""Compare CPU vs GPU per-read parity-dump files written by gpubio_diff_dump.h.

Each slot is indexed by ReadAlign::iReadAll and holds:
  uint32 nTr, int32 unmapType, uint64 signature(alignment exon structure).

The signature is the order-insensitive sum of per-transcript FNV hashes, so it
catches unique/multi and exon/splice-structure differences. It intentionally
does not include scores, tags, or alignment order.

Example:
  python3 compare_diff_dump.py --cpu cpu.bin --gpu gpu.bin --reads 300706168 \
      --out-prefix runs/parity/full_cpu_vs_safe
"""
import argparse
from pathlib import Path

import numpy as np

DTYPE = np.dtype([("ntr", "<u4"), ("unmap", "<i4"), ("sig", "<u8")])
SENT_NTR = np.uint32(0xFFFFFFFF)
SENT_UNMAP = np.int32(-1)
SENT_SIG = np.uint64(0xFFFFFFFFFFFFFFFF)


def classes(ntr):
    out = np.empty(ntr.shape, dtype=np.int8)
    out[ntr == 0] = 0
    out[ntr == 1] = 1
    out[ntr > 1] = 2
    return out


def cls_name(c):
    return ("unmapped", "unique", "multi")[int(c)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--reads", type=int, required=True,
                    help="number of slots to compare (input_reads + slack)")
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--chunk", type=int, default=16_000_000)
    args = ap.parse_args()

    n = args.reads
    rec = np.dtype(DTYPE).itemsize
    for label, path in (("cpu", args.cpu), ("gpu", args.gpu)):
        size = Path(path).stat().st_size
        if size < n * rec:
            raise SystemExit(f"{label} dump {path} is too small: {size} < {n * rec}")
    cpu = np.memmap(args.cpu, dtype=DTYPE, mode="r", shape=(n,))
    gpu = np.memmap(args.gpu, dtype=DTYPE, mode="r", shape=(n,))

    present_both = 0
    missing_cpu = 0
    missing_gpu = 0
    n_diff = 0
    n_ntr = n_unmap = n_sig = 0
    transitions = {}
    issue_idx = []
    issue_kind = []
    rows = []
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    for lo in range(0, n, args.chunk):
        hi = min(n, lo + args.chunk)
        a = np.array(cpu[lo:hi])
        b = np.array(gpu[lo:hi])
        sent_a = (a["ntr"] == SENT_NTR) & (a["unmap"] == SENT_UNMAP) & (a["sig"] == SENT_SIG)
        sent_b = (b["ntr"] == SENT_NTR) & (b["unmap"] == SENT_UNMAP) & (b["sig"] == SENT_SIG)
        both = ~(sent_a | sent_b)
        present_both += int(both.sum())
        missing_cpu += int(sent_a.sum())
        missing_gpu += int(sent_b.sum())

        d_ntr = both & (a["ntr"] != b["ntr"])
        d_unmap = both & (a["unmap"] != b["unmap"])
        d_sig = both & (a["sig"] != b["sig"])
        diff = d_ntr | d_unmap | d_sig
        n_diff += int(diff.sum())
        n_ntr += int(d_ntr.sum())
        n_unmap += int(d_unmap.sum())
        n_sig += int(d_sig.sum())

        if diff.any():
            idx = lo + np.nonzero(diff)[0]
            ca = classes(a["ntr"][diff])
            cb = classes(b["ntr"][diff])
            for x, y in zip(ca.tolist(), cb.tolist()):
                key = (cls_name(x), cls_name(y))
                transitions[key] = transitions.get(key, 0) + 1
            issue_idx.append(idx.astype(np.uint64))
            issue_kind.append(np.zeros(idx.shape, dtype=np.uint8))  # 0 = diff
            for j, i in enumerate(np.nonzero(diff)[0]):
                rows.append((int(lo + i), "diff",
                             int(a["ntr"][i]), int(a["unmap"][i]), int(a["sig"][i]),
                             int(b["ntr"][i]), int(b["unmap"][i]), int(b["sig"][i])))
        sent = sent_a | sent_b
        if sent.any():
            idx = lo + np.nonzero(sent)[0]
            issue_idx.append(idx.astype(np.uint64))
            issue_kind.append(np.where(sent_a[sent], 1, 2).astype(np.uint8))
            for i in np.nonzero(sent)[0]:
                rows.append((int(lo + i),
                             "missing_cpu" if sent_a[i] else "missing_gpu",
                             int(a["ntr"][i]), int(a["unmap"][i]), int(a["sig"][i]),
                             int(b["ntr"][i]), int(b["unmap"][i]), int(b["sig"][i])))

    print(f"slots={n} present_both={present_both} missing_cpu={missing_cpu} missing_gpu={missing_gpu}")
    print(f"diffs={n_diff} (ntr={n_ntr}, unmap={n_unmap}, sig={n_sig})")
    if transitions:
        print("class transitions:", ", ".join(f"{k[0]}->{k[1]}:{v}" for k, v in sorted(transitions.items())))
    with open(str(prefix) + ".diff.tsv", "w") as f:
        f.write("index\tkind\tcpu_ntr\tcpu_unmap\tcpu_sig\tgpu_ntr\tgpu_unmap\tgpu_sig\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    print(f"wrote {prefix}.diff.tsv ({len(rows)} rows)")
    with open(str(prefix) + ".summary.txt", "w") as f:
        f.write(f"slots={n}\n")
        f.write(f"present_both={present_both}\nmissing_cpu={missing_cpu}\nmissing_gpu={missing_gpu}\n")
        f.write(f"diffs={n_diff}\nntr_diff={n_ntr}\nunmap_diff={n_unmap}\nsig_diff={n_sig}\n")
        for k, v in sorted(transitions.items()):
            f.write(f"transition {k[0]}->{k[1]}={v}\n")


if __name__ == "__main__":
    main()
