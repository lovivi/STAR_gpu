#!/usr/bin/env python3
"""Extract selected FASTQ records (by first whitespace-delimited read name).

Scans the source FASTQ(.gz) streams and writes only records whose name is in the
requested set. Both mates are filtered with the same set so record order stays
paired. Uses pigz for .gz when available.

Example:
  printf '%s\n' SRR31868843.123 SRR31868843.456 > names.txt
  extract_fastq_by_name.py --names names.txt \
      --r2 full_R2.fastq.gz --r1 full_R1.fastq.gz --out-dir runs/parity/candidates
"""
import argparse
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def open_fastq(path: str):
    if path.endswith(".gz"):
        if shutil.which("pigz"):
            p = subprocess.Popen(["pigz", "-dc", path], stdout=subprocess.PIPE,
                                 bufsize=1 << 20, text=True)
            return p.stdout, p
        import gzip
        return gzip.open(path, "rt"), None
    return open(path), None


def extract_one(in_path: str, out_path: Path, names: set):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    found = set()
    n_read = 0
    stream, proc = open_fastq(in_path)
    try:
        with open(out_path, "w") as out:
            while True:
                h = stream.readline()
                if not h:
                    break
                seq = stream.readline()
                plus = stream.readline()
                qual = stream.readline()
                if not qual:
                    raise RuntimeError(f"truncated FASTQ in {in_path}")
                n_read += 1
                name = h[1:].split(None, 1)[0] if h.startswith("@") else ""
                if name in names:
                    out.write(h + seq + plus + qual)
                    found.add(name)
    finally:
        try:
            stream.close()
        except Exception:
            pass
        if proc is not None:
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()
    return in_path, n_read, found


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--r1", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    names = {x.strip() for x in Path(args.names).read_text().splitlines() if x.strip()}
    if not names:
        raise SystemExit("no names requested")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(args.r2, out_dir / "R2.fq"), (args.r1, out_dir / "R1.fq")]
    with ThreadPoolExecutor(max_workers=max(1, min(args.threads, 2))) as ex:
        futs = [ex.submit(extract_one, a, b, names) for a, b in jobs]
        results = [f.result() for f in futs]
    for in_path, n_read, found in results:
        print(f"{in_path}: scanned {n_read} records, wrote {len(found)} matches")
    missing = names - set().union(*(r[2] for r in results))
    if missing:
        print(f"ERROR: {len(missing)} names not found: {sorted(missing)[:10]}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
