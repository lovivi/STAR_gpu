# GPU-Accelerated STAR 2.7.11b Backend (CUDA / AMD ROCm HIP)

Cross-platform **NVIDIA CUDA** & **AMD ROCm HIP** acceleration backend for **STAR 2.7.11b** RNA-seq alignment (`BAM SortedByCoordinate + GeneCounts + Chimeric + peOverlap`), verified at **100.000% `0 DIFF`** and **`BAM_BODY DELTA = 0`** against upstream CPU STAR 2.7.11b on the full human **28.6 GB GRCh38.p14 + GENCODE v47** reference.

## Architecture Overview
- **`include/cuda_hip_compat.cuh`**: Unified CUDA/HIP portability layer (0 unguarded CUDA-only primitives in kernels; supports NVIDIA `sm_89`/Blackwell and AMD CDNA/RDNA3 via `-DGPUBIO_USE_HIP=ON`).
- **`kernels/star_mmp_kernels.cuh`**:
  - Warp/block-cooperative 12-mer coalesced seed search (`star_mmp_direct_kernel`, `star_mmp_merged_dense_kernel`)
  - In-VRAM Tier-2/3 unified exact certifier (`star_mmp_certify_contig_kernel`, `star_mmp_rescue_warp_kernel`, `star_mmp_certify_multimap_warp_kernel` `mm_prim`, `star_mmp_certify_se_multimap_warp_kernel` `mm_mrg`) with compact 32 B `MmMateCand`, `162 regs / 7,672 B smem` (12 warps/SM, `0` spills on `sm_89`), and `~75.4%–75.7%` exact certification rate
  - GPU compact D2H (`star_mmp_compact_pieces_kernel`) + GPU pre-resolved SA stream (`star_mmp_preresolve_sa_kernel`)
- **`src/cuda_hip_align_backend.cu`**: Zero-bubble 4-slot pinned async pipeline, single contiguous VRAM slab index binding, and adaptive Tier 1 (`FullResident`) / Tier 2A (`HybridPagedSA`) / Tier 2B (`ZeroCopyMappedSA`) execution.
- **`star_bridge/`**: Non-invasive STAR 2.7.11b integration patches (`apply_stitch_opts.py`, `apply_p2_e2e_opts.py`, `apply_x86_avx2_seqfuns.py`, `metal_align_backend.hpp`), including SSE4.2 CRC32C 16 B `SwMemoEntry`, AVX2 `SequenceFuns`/`extendAlign`, `libdeflate` parallel BGZF, `O(N)` radix BAM sort, L2-resident `GeneCounts`, and zero-OOM persistent multi-sample mode (`GPUBIO_SAMPLE_MANIFEST`).

## Verified Performance (`s180C`, Full Human GRCh38.p14 + GENCODE v47)
Hardware: **NVIDIA RTX 4090 D 48 GB (`sm_89`) + AMD Ryzen 9 9950X (16T)**, canonical flags:
`--outSAMtype BAM SortedByCoordinate --quantMode GeneCounts --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --limitBAMsortRAM 16000000000`

| Benchmark | Workload | End-to-End Wall | Core Alignment (`loopTotal` / `GPU kernel`) | Speedup vs 16T CPU (`194.59 M/hr`) | Peak RSS | Correctness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GRCh38 2M Verify** | 2M PE150 | `7.49 – 8.54 s` | `~2.58 – 3.16 s` / `1.57 s` (`GpuKDiag`) | — | ~31 GiB | **100% `0 DIFF` + `BAM_BODY DELTA = 0` (`1,507,446,308` B)** |
| **GRCh38 8M Clean** | 8M PE150 | **`15.042 s`** (`PhaseTimer 13.328 s`) | `8.362 s` / **`7.194 s`** | **`17.70×`** (`3,444 M/hr`; `s179B` peak `17.81×`) | ~35 GiB | **100% `0 DIFF` + `DELTA = 0`** |
| **Big Data A (Single)** | **32M PE150** (64M reads, ~9.6 GB) | **`51.828 s`** (incl. `bamSort 7.84 s`) | `37.287 s` / **`28.777 s`** | **`11.42×`** E2E / **`15.88×`** core / **`20.57×`** GPU | `55.00 GiB` | 905 MB sorted BAM, 84.57% uniq, zero OOM |
| **Big Data B (Multi-Sample)** | **4 × 8M PE150** (32M PE, `GPUBIO_SAMPLE_MANIFEST`) | **`48.973 s`** (**`12.24 s/sample`**) | `8.556 s` / `7.353 s` per sample | **`12.09×`** full E2E incl. BAM sort (`~2,506 M/hr` steady) | **`36.73 GiB`** (constant) | 4× complete sorted BAM + GeneCounts + Chimeric, zero OOM |

## Quick Usage
```bash
# Same STAR 2.7.11b command line as upstream; GPU is enabled by default and
# no GPUBIO_* environment variable is required for normal runs.
./STAR_cuda_v014 --runThreadN 16 --genomeDir /path/to/grch38_idx \
  --readFilesIn R1.fq R2.fq --outFileNamePrefix out/ \
  --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts \
  --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
  --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --limitBAMsortRAM 16000000000

# Optional escape hatch for CPU-only execution (not an upstream STAR flag):
#   add --useMetal No
# Optional memory-tier override (default: Auto):
#   GPUBIO_CUDA_TIER=full|hybrid50|hybrid25|mapped ./STAR_cuda_v014 ...

# Multi-sample persistent mode (manifest.tsv: out_prefix<TAB>R1<TAB>R2)
GPUBIO_SAMPLE_MANIFEST=manifest.tsv ./STAR_cuda_v014 --runThreadN 16 \
  --genomeDir /path/to/grch38_idx ...
```
All 205 upstream STAR 2.7.11b parameters remain accepted; the only additive option is optional `--useMetal No` (default `Yes`, also accepted explicitly for backward compatibility). See [`docs/V014_STAR_COMPAT.md`](docs/V014_STAR_COMPAT.md) for the v0.1.4 parameter-compatibility audit and matrix.

Full milestone history, operator proofs, AMD RX 7900 XTX (`gfx1100`) ROCm results, and profiling breakdowns are documented in [`VERIFICATION_REPORT_CUDA_HIP.md`](VERIFICATION_REPORT_CUDA_HIP.md).
