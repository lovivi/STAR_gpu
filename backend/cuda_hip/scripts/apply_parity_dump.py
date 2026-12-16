#!/usr/bin/env python3
"""Optional per-read parity-dump instrumentation for star_gpu/source.

Used only by build_star_gpu.sh --parity-dump. Inserts a 16-byte per-read record
(ReadAlign::iReadAll -> {nTr, unmapType, signature}) at the two places where a
read is finished:
  - StarMetalPipeline.cpp      (GPU pipeline consumer / CPU fallback)
  - ReadAlignChunk_mapChunk.cpp (--useMetal No / normal STAR CPU path)

The mapChunk.cpp source is backed up as ReadAlignChunk_mapChunk.cpp.orig_parity;
normal builds call this script with --restore so the production source stays clean.
"""
import argparse
import re
import shutil
from pathlib import Path

HELPER = r'''
// ---- gpubio parity dump (optional diagnostic, built with --parity-dump) ----
static inline uint64_t gpubio_diff_sig_ra(const ReadAlign* RA) {
    uint64_t sum = 0ULL;
    uint64_t nt = RA->nTr;
    if (nt > 64ULL) nt = 64ULL;
    for (uint64_t ti = 0; ti < nt; ++ti) {
        const Transcript* tr = RA->trMult[ti];
        if (tr == nullptr) continue;
        uint64_t h = 1469598103934665603ULL;
        h = gpubio_diff_mix(h, tr->Chr);
        h = gpubio_diff_mix(h, tr->Str);
        h = gpubio_diff_mix(h, tr->gStart);
        h = gpubio_diff_mix(h, tr->gLength);
        h = gpubio_diff_mix(h, tr->nExons);
        uint32_t ne = tr->nExons;
        if (ne > static_cast<uint32_t>(MAX_N_EXONS)) ne = static_cast<uint32_t>(MAX_N_EXONS);
        for (uint32_t ei = 0; ei < ne; ++ei) {
            h = gpubio_diff_mix(h, tr->exons[ei][0]);
            h = gpubio_diff_mix(h, tr->exons[ei][1]);
            h = gpubio_diff_mix(h, tr->exons[ei][2]);
        }
        sum += h;
    }
    return sum;
}

static inline void gpubio_parity_dump_ra(const ReadAlign* RA) {
    if (RA == nullptr) return;
    const uint32_t ntr = (RA->nTr > 0xFFFFFFFEULL)
                       ? 0xFFFFFFFEU
                       : static_cast<uint32_t>(RA->nTr);
    // unmapType is private in ReadAlign; nTr==0 already identifies unmapped reads.
    gpubio_diff_write_record(RA->iReadAll, ntr, 0, gpubio_diff_sig_ra(RA));
}
'''


def insert_helper(src: str, tag: str) -> str:
    if "gpubio_parity_dump_ra" in src:
        return src  # already instrumented
    matches = list(re.finditer(r"^#include[^\n]*\n", src, re.M))
    if not matches:
        raise RuntimeError(f"{tag}: no #include line found")
    pos = matches[-1].end()
    return src[:pos] + '\n#include "gpubio_diff_dump.h"\n' + HELPER + "\n" + src[pos:]


def patch_pipeline(path: Path) -> None:
    src = path.read_text()
    if "gpubio_parity_dump_ra" in src:
        print(f"[OK] {path.name}: already instrumented")
        return
    src = insert_helper(src, path.name)
    anchor = (
        "                RA->iRead++;\n"
        "                chunk->chunkOutBAMtotal += RA->outBAMbytes;"
    )
    if src.count(anchor) != 1:
        raise RuntimeError(f"{path.name}: expected 1 consumer anchor, got {src.count(anchor)}")
    src = src.replace(
        anchor,
        "                gpubio_parity_dump_ra(RA);\n" + anchor,
        1,
    )
    path.write_text(src)
    print(f"[OK] {path.name}: parity dump instrumented")


def patch_mapchunk(path: Path) -> None:
    backup = path.with_name(path.name + ".orig_parity")
    if not backup.exists():
        if "gpubio_parity_dump_ra" in path.read_text():
            raise RuntimeError(f"{path.name}: instrumented but backup {backup.name} is missing")
        shutil.copyfile(path, backup)
    src = backup.read_text()
    src = insert_helper(src, path.name)
    anchor = "if (readStatus==0) {//there was a read processed\n            RA->iRead++;"
    if src.count(anchor) != 1:
        raise RuntimeError(f"{path.name}: expected 1 read-completion anchor, got {src.count(anchor)}")
    src = src.replace(
        anchor,
        "if (readStatus==0) {//there was a read processed\n"
        "            gpubio_parity_dump_ra(RA);\n"
        "            RA->iRead++;",
        1,
    )
    path.write_text(src)
    print(f"[OK] {path.name}: parity dump instrumented (backup: {backup.name})")


def restore_mapchunk(path: Path) -> None:
    backup = path.with_name(path.name + ".orig_parity")
    if backup.exists():
        shutil.copyfile(backup, path)
        print(f"[OK] {path.name}: restored from {backup.name}")
    else:
        print(f"[OK] {path.name}: no parity backup; nothing to restore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("source_dir")
    ap.add_argument("--restore", action="store_true",
                    help="restore mapChunk.cpp from .orig_parity (no-op if absent)")
    args = ap.parse_args()
    source_dir = Path(args.source_dir).resolve()
    pipeline = source_dir / "StarMetalPipeline.cpp"
    mapchunk = source_dir / "ReadAlignChunk_mapChunk.cpp"
    # The STAR Makefile builds Depend.list without CXXFLAGSextra include paths, so
    # keep the header next to the sources for the instrumentation build.
    header_src = Path(__file__).resolve().parent.parent / "include" / "gpubio_diff_dump.h"
    header_dst = source_dir / "gpubio_diff_dump.h"
    if args.restore:
        restore_mapchunk(mapchunk)
        if header_dst.exists():
            header_dst.unlink()
            print(f"[OK] removed {header_dst.name} from {source_dir}")
    else:
        if not pipeline.exists() or not mapchunk.exists():
            raise SystemExit(f"missing source files under {source_dir}")
        if not header_src.exists():
            raise SystemExit(f"missing header {header_src}")
        shutil.copyfile(header_src, header_dst)
        patch_pipeline(pipeline)
        patch_mapchunk(mapchunk)


if __name__ == "__main__":
    main()
