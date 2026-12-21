# STAR_gpu

GPU-accelerated **STAR 2.7.11b** for RNA-seq and STARsolo alignment, supporting **NVIDIA CUDA** and **AMD ROCm HIP** with **strict 0-DIFF** parity against upstream CPU STAR.

`STAR_gpu` is a drop-in replacement for STAR: all **407 upstream STAR 2.7.11b parameters** keep their original names, defaults, and semantics, and GPU acceleration is enabled automatically without extra flags or environment variables. Whenever an input, option, or hardware limit cannot be proven bit-exact on GPU, STAR_gpu automatically falls back to the upstream CPU path.

## Highlights

- **Seamless migration**: use your existing STAR command line and genome indexes unchanged.
- **Strict 0-DIFF**: verified with exact `SJ.out.tab`, `ReadsPerGene.out.tab`, `Chimeric.out.junction`, `Log.final.out`, `Solo.out`, and per-qname BAM record-set (L2) comparison.
- **Cross-vendor**: single-source CUDA / HIP backend (`-DGPUBIO_USE_HIP=ON`).
- **Adaptive VRAM**: automatically selects Full-Resident → Hybrid-Paged SA → Zero-Copy Mapped SA based on free GPU memory.
- **Explicit diagnostics**: startup CPU feature check (AVX2/FMA), no-GPU fallback warning, and per-option CPU fallback reasons.


## Benchmark summary (cross-platform comparison)

Each cell shows **end-to-end wall time (speedup vs same-platform CPU STAR 2.7.11b)**; `—` = not benchmarked under comparable settings. All `STAR_gpu` cells are verified **strict 0-DIFF** against upstream CPU STAR on the same index and flags. Full audit tables: [`backend/cuda_hip/docs/BENCHMARK_SUMMARY.md`](backend/cuda_hip/docs/BENCHMARK_SUMMARY.md).

| Dataset | Reads / Layout | Linux CPU STAR (9950X, 16T) | Mac CPU STAR (M1 Max, 10T) | NVIDIA ref GPU (Parabricks 4.7.1, 1× 4090 D) | **Our Mac (Metal, 10T)** | **Our NVIDIA (CUDA, 16T)** | **Our AMD (HIP)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full GEM-X Melanoma** (top100k) | 746.9M (10x PE150) | 1976 s | — | 3967 s | — | **494.2 s (4.00×)** | — |
| **Full 3B PBMC** `SRR31868843` (3M) | 300.7M (10x PE150) | 1337 s | — | 2460 s | — | **334.7 s (4.00×)** | — |
| **Yeast** `SRR30570751` (strict CLI) | 12.29M pairs (PE150) | **282.3 s** | 661 s | — | **152 s (4.35×)** | **149 s ᵉ** | **238 s (1.89×)** ᵃ |
| **TAIR10** `SRR4420293` (strict CLI) | 16.47M pairs (PE100) | **673.0 s** | 1880 s | — | **199 s (9.45×)** | **716 s ᵉ** | **74 s (3.51×)** ᵃⁿ |
| **Mouse** `DRR091092` (strict CLI) | 11.62M pairs (PE100) | **276.6 s** | 218 s | — | **57 s (3.82×)** | **66 s ᵉ** | **41.1 s (2.65×)** ᵃ |
| **Human** `HCC1395_391k` (strict CLI) | 390.6K pairs (PE150) | **37.3 s** ᵈ | 11 s | — | **4 s (2.75×)** | **7 s ᵉ** | — |
| **Human** `HCC1395_2.17M` (strict CLI) | 2.17M pairs (PE150) | **71.0 s** ᵈ | 57 s | — | **13 s (4.38×)** | **13 s ᵉ** | — |
| **Human** `SRR628584` (strict CLI) | 10.57M pairs (PE101) | 96.07 s | 217 s | 265.9 s | **29 s (7.48×)** | **23.10 s (4.16×)** ᵇ | **61.75 s (2.14×)** ᶜ |
| **Human** `SRR628582` (strict CLI) | 14.32M pairs (PE101) | 126.19 s | 195 s | 292.4 s | **41 s (4.76×)** | **30.11 s (4.19×)** ᵇ | **100.25 s (1.89×)** ᶜ |
| **Human** `SRR628589` (strict CLI) | 18.13M pairs (PE101) | 174.34 s | 296 s | 280.1 s | **82 s (3.61×)** | **45.68 s (3.82×)** ᵇ | **110.75 s (2.32×)** ᶜ |
| **32M Tumor PE150** (clean BAMsort) | 64.0M reads (PE150) | 596–686 s | — | 569–895 s | — | **97–109 s (5.8–7.1×)** ᵇ | — |
| **32MB Tumor 2M** (BAM Sorted) | 2.0M pairs (PE150) | 11.6 s | — | — | — | **3.2 s (3.63×)** | **2.46 s (5.32×)** ᵃ |
| **32MB Tumor 500K** (`outSAMtype None`) | 500K pairs (PE150) | 3.8 s | — | — | — | **2.1 s (1.81×)** ᵃ | **1.30 s (3.36×)** ᵃ |
| **STARsolo 500K** (3M whitelist) | 500K pairs (PE150) | 53.7 s | — | — | — | **13.2 s (4.07×)** | **14.68 s (1.96×)** ᵃ |
| **PRJNA182344 500K** (clinical flags) | 500K pairs (PE150) | **30.3 s** ᵈ | — | — | — | **7.8 s (3.9×)** | **10.45 s (3.26×)** ᵃ |
| **GEM-X 20M subset** (top100k) | 20.0M (10x PE150) | 154 s ᵃ | — | — | — | **~30 s ᵉ** | **32.15 s (2.97×)** ᵃ |

**Notes**:
- **Strict CLI** = `--outSAMtype BAM SortedByCoordinate --quantMode GeneCounts --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions --peOverlapNbasesMin 12 --peOverlapMMp 0.1`. `ᵃ` = measured on AMD Ryzen 7 9800X3D 8T host (CPU & HIP on same host). `ᵇ` = NVIDIA CUDA from the same-host three-way benchmark run (`c628dd2`); full GEM-X / 3B use clean 16T gate2 timings (v0.1.6 re-verified 0-DIFF). `ᶜ` = AMD HIP on i5-14600K 16T host vs same-host CPU STAR 16T.
- `ᵉ` = NVIDIA CUDA (RTX 4090 D, 16T) from the v0.1.6 final-verification runs; those walls were recorded under variable external host load, so they are shown without speedup ratios (the invariant comparison is the 0-DIFF output and fast-hit counts). `ⁿ` = AMD HIP TAIR10 row measured with `outSAMtype None` on the 9800X3D 8T host.
- `ᵈ` = Linux CPU baseline re-measured on 2026-12-22 in warm-cache mode (second run, 28.6 GB index already in page cache); first cold-load runs take an extra ~195 s / ~230 s for index loading (logs: `/mnt/highspeeddata/linux_cpu_baseline_fill/`). Speedup ratios in each column remain relative to the same-platform CPU.
- **NVIDIA ref GPU** = NVIDIA Parabricks 4.7.1 (`rna_fq2bam` / STARsolo Droplet, 1× RTX 4090 D); its BAM/BQSR/STARsolo parameterization differs slightly from upstream STAR, so it is shown as a vendor reference rather than a 0-DIFF baseline.
- Under heavy short-read chimeric `strict CLI` workloads, current CUDA/HIP conservatively routes chimeric/ambiguous reads to exact CPU stitching to preserve 0-DIFF; non-chimeric STARsolo and clean PE150 workloads see the largest GPU gains.

## Prebuilt bundles

Download the bundle for your platform from the [Releases](../../releases) page:

| Bundle | Platform | Notes |
| :--- | :--- | :--- |
| `STAR_gpu-0.1.6-linux-x86_64-cuda.tar.gz` | Linux x86-64, NVIDIA CUDA 12 | Bundles `libcudart.so.12`; needs NVIDIA driver + AVX2/FMA CPU |
| `STAR_gpu-0.1.6-linux-x86_64-hip-gfx1100.tar.gz` | Linux x86-64, AMD ROCm HIP (gfx1100) | Bundles ROCm 7.2 userspace libs; tested on RX 7900 XTX |
| `STAR_gpu-0.1.6-macos-arm64-metal.tar.gz` | macOS Apple Silicon (arm64) Metal | Bundles `libomp.dylib`; built & verified on M1 Max |
| `STAR_gpu-0.1.4-linux-x86_64-cuda.tar.gz` | Legacy v0.1.4 Linux x86-64, NVIDIA CUDA | Previous stable CLI-compatibility baseline |

```bash
tar -xzf STAR_gpu-0.1.6-linux-x86_64-cuda.tar.gz   # or the macos / hip bundle
export PATH="$PWD/STAR_gpu-0.1.6-linux-x86_64-cuda/bin:$PATH"

STAR --version        # 2.7.11b (STAR_gpu)
STAR_gpu --help       # full parameter list (upstream + useMetal + gpuDevice)
```

Every bundle contains `bin/STAR_gpu`, a `bin/STAR -> STAR_gpu` symlink, runtime libraries under `lib/`, and `SHA256SUMS`. No CUDA Toolkit, ROCm userspace install, Homebrew libomp, Python, htslib, or external `zcat` is required.

## Quick usage

```bash
STAR --runThreadN 16 \
  --genomeDir /path/to/grch38_idx \
  --readFilesIn R1.fq.gz R2.fq.gz --readFilesCommand zcat \
  --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts \
  --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions \
  --peOverlapNbasesMin 12 --peOverlapMMp 0.1
```

### STAR_gpu-specific options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--useMetal Yes\|No` | `Yes` | `Yes` enables the GPU path; `No` forces the exact upstream CPU path. |
| `--gpuDevice N` | `-1` | `-1` = auto (honors `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`, else device 0). `N >= 0` selects GPU `N` before warmup/prebind. Invalid or unavailable indices exit cleanly with code 102. |

## Automatic fallback & diagnostics

| Condition | Behavior |
| :--- | :--- |
| CPU lacks AVX2/FMA | Clear fatal error (exit 102) instead of `SIGILL`. |
| No usable GPU / driver not ready / invalid `*_VISIBLE_DEVICES` | Logs a warning and runs the pure upstream CPU path (never touches CUDA host allocators). |
| Unsupported GPU options (`--var`, `--wasp`, 2-pass pass1, SuperTranscriptome, `--outFilterBySJout`, `--outSAMorder PairedKeepInputOrder`, CellRanger4, BAM input, non-10x STARsolo) | Logs `[STAR_gpu] GPU path not used: <reason>` and runs upstream CPU STAR. |
| Insufficient VRAM | Steps down from Full-Resident to Hybrid-Paged SA (partial SA over PCIe) or Zero-Copy Mapped SA. |
| Boundary / repetitive reads that cannot be certified exactly | Falls back per read to exact CPU stitching/multimap selection. |

> **Performance note**: STARsolo (`CB_UMI_Simple`) and standard bulk RNA-seq mapping see the largest gains. Heavy chimeric-detection configurations (`--chimSegmentMin 15 --chimOutType Junctions` with short-read clinical/PE100 inputs) may intentionally route most reads to the exact CPU chimeric detector.

## Build from source

Requirements: Linux x86-64, `g++` with OpenMP, Python 3, `make`, `zlib`; NVIDIA CUDA 12 (`nvcc`) or AMD ROCm/HIP (`hipcc`).

```bash
# NVIDIA CUDA (produces ./STAR_gpu and STAR -> STAR_gpu)
bash backend/cuda_hip/scripts/build_star_gpu.sh

# Self-contained CUDA release tarball (stripped debug info + bundled libcudart)
bash backend/cuda_hip/scripts/package_star_gpu.sh
```

See [`backend/cuda_hip/README.md`](backend/cuda_hip/README.md) for backend architecture and AMD HIP build notes.

## Validation summary

- **Upstream CLI compatibility**: all 407 upstream STAR 2.7.11b parameters preserved; only `useMetal` and `gpuDevice` added. 19-case parameter matrix passes 0-DIFF.
- **Mac `mac_metal` port**: 8 public datasets across yeast, TAIR10, mouse, and human (HCC1395 391k / 2.17M, SRR628584 / SRR628582 / SRR628589) — 209,259,008 BAM records, 100% L1 + L2 0-DIFF.
- **Large-scale regression**: full GEM-X (746,942,959 reads) and full STARsolo 3B (300,706,166 reads) match CPU STAR output; local 32MB / 2M / solo500k / PRJNA500k regressions pass L1 + BAM L2 0-DIFF.
- **AMD HIP (RX 7900 XTX, gfx1100, ROCm 7.2)**: operator parity, 32MB 500K/2M, solo500k, PRJNA500k, GEM-X 20M, yeast full (including strict chimeric/peOverlap BAM-sorted mode), and TAIR10 full all pass 0-DIFF.

Detailed reports: [`backend/cuda_hip/docs/MAC_PORT_20261221.md`](backend/cuda_hip/docs/MAC_PORT_20261221.md) and [`backend/cuda_hip/docs/AMD_HIP_V015_20261221.md`](backend/cuda_hip/docs/AMD_HIP_V015_20261221.md).

## License

STAR_gpu is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)**, SPDX `LicenseRef-MITNC-1.0` — see [`LICENSE`](LICENSE).

- Grants MIT-style rights (use, modify, redistribute, and sell, including commercial use) to all parties **except Anthropic, PBC** (its affiliates, personnel acting on its behalf, crawlers, and training/evaluation pipelines), with text-and-data-mining rights reserved (EU DSM Art. 4(3) opt-out). This is a custom source-available license, not an OSI-approved open-source license.
- Upstream [STAR 2.7.11b](https://github.com/alexdobin/STAR) (`Copyright (c) 2019 Alexander Dobin`) and htslib remain under their original **MIT** licenses, preserved in [`LICENSES/STAR-MIT.txt`](LICENSES/STAR-MIT.txt) and [`LICENSES/htslib-MIT.txt`](LICENSES/htslib-MIT.txt).
- Bundled third-party runtime libraries (NVIDIA CUDA runtime, AMD ROCm libraries, `libomp`) remain subject to their respective upstream licenses.

GPU backend & STAR_gpu modifications: Copyright (c) 2026 Song Jie (STAR_gpu contributors).
