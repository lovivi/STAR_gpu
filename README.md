# STAR_gpu

GPU-accelerated **STAR 2.7.11b** for RNA-seq and STARsolo alignment, supporting **NVIDIA CUDA** and **AMD ROCm HIP** with **strict 0-DIFF** parity against upstream CPU STAR.

`STAR_gpu` is a drop-in replacement for STAR: all **407 upstream STAR 2.7.11b parameters** keep their original names, defaults, and semantics, and GPU acceleration is enabled automatically without extra flags or environment variables. Whenever an input, option, or hardware limit cannot be proven bit-exact on GPU, STAR_gpu automatically falls back to the upstream CPU path.

## Highlights

- **Seamless migration**: use your existing STAR command line and genome indexes unchanged.
- **Strict 0-DIFF**: verified with exact `SJ.out.tab`, `ReadsPerGene.out.tab`, `Chimeric.out.junction`, `Log.final.out`, `Solo.out`, and per-qname BAM record-set (L2) comparison.
- **Cross-vendor**: single-source CUDA / HIP backend (`-DGPUBIO_USE_HIP=ON`).
- **Adaptive VRAM**: automatically selects Full-Resident → Hybrid-Paged SA → Zero-Copy Mapped SA based on free GPU memory.
- **Explicit diagnostics**: startup CPU feature check (AVX2/FMA), no-GPU fallback warning, and per-option CPU fallback reasons.


## Benchmark summary

CPU baseline: AMD Ryzen 9 9950X 16T (Linux); GPU: NVIDIA RTX 4090 D (CUDA 12.0) / AMD RX 7900 XTX 24GB (ROCm 7.2, gfx1100) / Apple M1 Max (Metal). Software: upstream STAR 2.7.11b vs STAR_gpu v0.1.6, same index & parameters. All cells are strict **L1 + L2 0-DIFF** verified; each speedup is vs the same-platform CPU. Full audit: [`backend/cuda_hip/docs/BENCHMARK_SUMMARY.md`](backend/cuda_hip/docs/BENCHMARK_SUMMARY.md).

| Dataset | Reads / Layout | CPU STAR (16T) | Mac CPU (10T) | NVIDIA Parabricks (1× 4090 D) | **Our Mac (Metal)** | **Our NVIDIA (CUDA)** | **Our AMD (HIP)** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full GEM-X Melanoma** (top100k) | 746.9M (10x PE150) | 1976 s | — | 3967 s | — | **494.2 s (4.00×)** | — |
| **Full 3B PBMC** (3M whitelist) | 300.7M (10x PE150) | 1337 s | — | 2460 s | — | **334.7 s (4.00×)** | — |
| **Yeast** `SRR30570751` | 12.29M pairs (PE150) | 282.3 s | 661 s | — | **152 s (4.35×)** | **149 s (1.89×)** | **238 s ᵃ** |
| **TAIR10** `SRR4420293` | 16.47M pairs (PE100) | 673.0 s | 1880 s | — | **199 s (9.45×)** | - | **74 s ᵃ** |
| **Mouse** `DRR091092` | 11.62M pairs (PE100) | 276.6 s | 218 s | — | **57 s (3.82×)** | **66 s (4.19×)** | **41.1 s ᵃ** |
| **Human** `HCC1395_391k` | 390.6K pairs (PE150) | 37.3 s ᵈ | 11 s | — | **4 s (2.75×)** | **7 s (5.33×)** | — |
| **Human** `HCC1395_2.17M` | 2.17M pairs (PE150) | 71.0 s ᵈ | 57 s | — | **13 s (4.38×)** | **13 s (5.46×)** | — |
| **Human** `SRR628584` | 10.57M pairs (PE101) | 96.07 s | 217 s | 265.9 s | **29 s (7.48×)** | **23.10 s (4.16×)** | **61.75 s ᶜ** |
| **Human** `SRR628582` | 14.32M pairs (PE101) | 126.19 s | 195 s | 292.4 s | **41 s (4.76×)** | **30.11 s (4.19×)** | **100.25 s ᶜ** |
| **Human** `SRR628589` | 18.13M pairs (PE101) | 174.34 s | 296 s | 280.1 s | **82 s (3.61×)** | **45.68 s (3.82×)** | **110.75 s ᶜ** |
| **32M Tumor PE150** (clean BAMsort) | 64.0M reads (PE150) | 596–686 s | — | 569–895 s | — | **97–109 s (5.8–7.1×)** | — |
| **32MB Tumor 2M** (BAM Sorted) | 2.0M pairs (PE150) | 11.6 s | **28.95 s** | — | **23.86 s (1.21×)** | **3.2 s (3.63×)** | **2.46 s (5.32×)** |
| **32MB Tumor 500K** | 500K pairs (PE150) | 3.8 s | **10.27 s** | — | **7.36 s (1.40×)** | **2.1 s (1.81×)** | **1.30 s (3.36×)** |
| **STARsolo 500K** (3M whitelist) | 500K pairs (PE150) | 53.7 s | **143.84 s** | — | **37.16 s (3.87×)** ⁱ | **13.2 s (4.07×)** | **14.68 s (1.96×)** |
| **PRJNA182344 500K** | 500K pairs (PE150) | 30.3 s ᵈ | **25.31 s** | — | **16.28 s (1.55×)** ᵍ | **7.8 s (3.9×)** | **10.45 s (2.90×)** |
| **GEM-X 20M subset** (top100k) | 20.0M (10x PE150) | **287.1 s** | **132.3 s** | — | **ⁱ** | **21.1 s (13.6×)** ᶠ | **32.15 s ᵃ** |

All datasets use the full heavy CLI (`--outSAMtype BAM SortedByCoordinate --quantMode GeneCounts --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions --peOverlapNbasesMin 12 --peOverlapMMp 0.1`) except where the layout column says otherwise; `—` = not benchmarked. `ᵃ` = measured on AMD Ryzen 7 9800X3D 8T host (no same-host CPU ratio shown where the CPU cell is from a different machine). `ᶜ` = AMD HIP vs same-host i5-14600K 16T CPU. `ⁱ` = macOS Metal now supports STARsolo (`CB_UMI_Simple` with separate barcode read, unblocked; Mac repo `bc58c0b`/`c6b8423`). Verified on M1 Max: on a SAsparseD=1 index, a 200K GEM-X STARsolo run runs through the Metal pipeline and is Solo/SJ/Log 0-DIFF (wall 10.7s vs CPU 48.4s); on S2/sparse-SA indexes (`SAsparseD>=2`) Metal safely falls back to exact CPU. Also fixed two latent memory issues: `PingPongSlot::init` now allocates `raw_slab` for `readNends` files (not `readNmates`, which caused a heap overflow on 2-file STARsolo input), and `seqDedup` is disabled for STARsolo. Rebuilt macOS bundle sha256 `73fac8f3e09ae32a608a10be6f40788ee5b235c9a055e226c1accb095ed2b0a2`. `ᵍ` = Mac PRJNA500K measured with the GRCh38 SAsparseD=2 index (warm cache), L1 0-DIFF.
`ᶠ` = GEM-X 20M CUDA/CPU pair measured on 2026-12-22 with the GRCh38 v47 (SAsparseD=1) index; the AMD HIP cell uses the GRCh38 v50 SAsparseD=2 index on the 9800X3D host.
`ᵈ` = warm-cache run (28.6 GB index pre-loaded). Parabricks 4.7.1 (`rna_fq2bam` / Droplet) is a vendor reference with different BAM/BQSR output settings, not a 0-DIFF baseline.

## Prebuilt bundles

Download the bundle for your platform from the [Releases](../../releases) page:

| Bundle | Platform | Notes | SHA256 |
| :--- | :--- | :--- | :--- |
| `STAR_gpu-0.1.6-linux-x86_64-cuda.tar.gz` | Linux x86-64, NVIDIA CUDA 12 | Bundles `libcudart.so.12`; needs NVIDIA driver + AVX2/FMA CPU | `0b8ecd853cccecce482c15e1c114f3c8d909383cc42f89834c80cc04d2519fa4` |
| `STAR_gpu-0.1.6-linux-x86_64-hip-gfx1100.tar.gz` | Linux x86-64, AMD ROCm HIP (gfx1100) | Bundles ROCm 7.2 userspace libs; tested on RX 7900 XTX | `276b3b1ac43600a31066cece4d6244d9edff88bc80735d44998a2ec583e50e52` |
| `STAR_gpu-0.1.6-macos-arm64-metal.tar.gz` | macOS Apple Silicon (arm64) Metal | Bundles `libomp.dylib`; built & 0-DIFF verified on M1 Max (bulk + STARsolo) | `73fac8f3e09ae32a608a10be6f40788ee5b235c9a055e226c1accb095ed2b0a2` |
| `STAR_gpu-0.1.4-linux-x86_64-cuda.tar.gz` | Legacy v0.1.4 Linux x86-64, NVIDIA CUDA | Previous stable CLI-compatibility baseline | `6885223d96b1ab5c0ed277db72ecd4e2bb8f3431a63db8439d16ec62f043d645` |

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

## Building on macOS Apple Silicon (Metal)

With a STAR 2.7.11b source tree (including the gpubio Metal integration host files) placed under `third_party/STAR/source`:

```bash
bash mac_metal/scripts/build_star_gpu_mac.sh /path/to/STAR/source
```
This applies `mac_metal/patches/metal_starsolo_pipeline.patch` (STARsolo enablement + `raw_slab` heap-bounds fix + `SAsparseD<=1` dense-SA gate) and the CLI compatibility layer, embeds the Metal ops header into the binary, and links `libomp` from `OMP_PREFIX` (default `/opt/homebrew/opt/libomp`).
