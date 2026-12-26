# STAR_gpu

**STAR_gpu** is a drop-in GPU-accelerated build of **STAR 2.7.11b** for RNA-seq and STARsolo alignment, supporting **NVIDIA CUDA**, **AMD ROCm HIP**, and **Apple Silicon Metal**.

It aims for **strict 0-DIFF** output parity with upstream STAR: all 407 upstream parameters keep their original names, defaults, and semantics. GPU acceleration runs automatically without extra flags; whenever a read or option cannot be proven exact on GPU, STAR_gpu falls back to the exact upstream CPU path.

## Download (prebuilt binaries)

**Releases page:** https://github.com/lovivi/STAR_gpu/releases/tag/v0.1.6-starsolo-gpu-stargpu

Click a bundle name below to download it directly:

| Bundle (click to download) | Supported GPUs / architectures | Runtime requirements |
| :--- | :--- | :--- |
| [`STAR_gpu-0.1.6-linux-x86_64-cuda-multiarch.tar.gz`](https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-linux-x86_64-cuda-multiarch.tar.gz) (also at `STAR_gpu-0.1.6-linux-x86_64-cuda.tar.gz`) | **NVIDIA multi-arch CUDA 12**: native cubins for `sm_80` (A100), `sm_86` (RTX 3060–3090), `sm_89` (RTX 4060–4090), `sm_90` (H100/H200); embedded PTX also allows newer GPUs (e.g. RTX 50 series) to JIT via the driver. | NVIDIA driver (CUDA 12 compatible), x86-64 CPU with AVX2 + FMA. Bundles `libcudart`. |
| [`STAR_gpu-0.1.6-linux-x86_64-hip-multiarch.tar.gz`](https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-linux-x86_64-hip-multiarch.tar.gz) | **AMD multi-arch ROCm HIP**: `gfx1100` (RX 7900 XTX/XT/GRE), `gfx1101` (RX 7800 XT / 7700 XT), `gfx1102`, `gfx1103` (RX 7600 / mobile RDNA3), `gfx1200` (RX 9070 family), `gfx1201` (RX 9060 XT / 9060). | AMD `amdgpu` kernel driver, x86-64 CPU with AVX2 + FMA. Bundles ROCm 7.2 userspace libraries. |
| [`STAR_gpu-0.1.6-linux-x86_64-hip-gfx1100.tar.gz`](https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-linux-x86_64-hip-gfx1100.tar.gz) | AMD `gfx1100` **only** (RX 7900 XTX / XT). Do not run directly on non-`gfx1100` cards — use the multi-arch bundle above instead. | Same as above; 7900 XTX benchmarked build. |
| [`STAR_gpu-0.1.6-macos-arm64-metal.tar.gz`](https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-macos-arm64-metal.tar.gz) | **macOS Apple Silicon universal (`arm64`, Metal)**: works on all M1 / M2 / M3 / M4 Macs running **macOS 12.0+** (`minos=12.0`, deployment target rebuilt). | Bundles `minos=12.0` `libomp.dylib` (rpath configured). Metal GPU mode supports `SAsparseD=1` dense indexes. |
| [`STAR_gpu-0.1.6-source.tar.gz`](https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-source.tar.gz) | Host source integration bundle (`star_gpu/source` + `metal_host/StarMetalPipeline.cpp`) for self-compilation. | Requires toolchain (see Build from source). |

### Quick start (no compilation needed)

```bash
# Linux CUDA example (for HIP or macOS, download the corresponding bundle above)
curl -LO https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-linux-x86_64-cuda.tar.gz
tar -xzf STAR_gpu-0.1.6-linux-x86_64-cuda.tar.gz
export PATH="$PWD/STAR_gpu-0.1.6-linux-x86_64-cuda/bin:$PATH"

STAR --version    # -> 2.7.11b (STAR_gpu)
```

Every bundle contains `bin/STAR_gpu`, a `bin/STAR -> STAR_gpu` symlink, runtime libraries in `lib/`, `README.txt`, and `SHA256SUMS`. On Linux, verify integrity with `(cd STAR_gpu-0.1.6-* && sha256sum -c SHA256SUMS)`. No CUDA Toolkit, ROCm userspace install, Python, or htslib install is required at runtime.

## Usage

Use the exact same command line you already use for STAR:

```bash
STAR --runThreadN 16 \
  --genomeDir /path/to/grch38_idx \
  --readFilesIn R1.fq.gz R2.fq.gz --readFilesCommand zcat \
  --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts
```

GPU acceleration is enabled by default. Two extra options are available:

| Option | Default | Description |
| :--- | :--- | :--- |
| `--useMetal Yes\|No` | `Yes` | `Yes` enables GPU acceleration; `No` forces the upstream CPU code path. |
| `--gpuDevice N` | `-1` | `-1` = automatic (honors `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`, or device 0). `N >= 0` selects GPU `N` before warmup. Invalid/unavailable indices exit cleanly with code 102. |
| `--fast Yes\|No` | `No` | Linux CUDA/HIP only. `No` (default) keeps strict 0-DIFF with upstream STAR. `Yes` enables balanced GPU fast-path direct emission (`fast_ok=1/2/5` + merged pairs) and skips a redundant zero-window CPU re-stitch probe, allowing small multimapper tie / `0x100` primary-secondary label differences. Advanced users can pass an integer mask `0..31` (bits: 1=contig, 2=sjdb, 4=novel, 8=multi-window, 16=merged). |

### Automatic CPU fallback and diagnostics

| Condition | Behavior |
| :--- | :--- |
| No usable GPU / driver not initialized / invalid `*_VISIBLE_DEVICES` | Logs a warning and runs the exact CPU path. |
| CPU lacks AVX2/FMA | Clear fatal error (exit code 102) instead of an illegal-instruction crash. |
| Unsupported GPU options (`--var`, `--wasp`, 2-pass pass 1, SuperTranscriptome, `--outFilterBySJout`, `--outSAMorder PairedKeepInputOrder`, CellRanger4, BAM input, non-10x STARsolo) | Logs `GPU path not used: <reason>` and runs upstream CPU STAR. |
| Insufficient GPU VRAM | Automatically steps down through Full-Resident, Hybrid-Paged SA, and Zero-Copy Mapped SA memory tiers. If index/slot VRAM preallocation still fails, switches cleanly inside the pipeline to exact host CPU alignment (`mapOneRead`, strict 0-DIFF) instead of deadlocking or crashing. |
| Reads whose alignment cannot be proven exact on GPU | Falls back per read to exact CPU stitching and multimapper selection. |

## Benchmarks

Baseline and same-machine comparisons are warm-cache wall times in seconds; parentheses show speedup versus the CPU baseline of the same platform. CPU baselines: Linux AMD Ryzen 9 9950X (16 threads) and Mac M1 Max (10 threads). GPU columns correspond to: **Parabricks 4.7.1** (1× RTX 4090 D), **STAR_gpu CUDA** (RTX 4090 D), **STAR_gpu HIP** (RX 7900 XTX), and **STAR_gpu Metal** (Apple M1 Max).

| Dataset | Reads / Layout | STAR CPU (Linux, 16T) | STAR CPU (Mac, 10T) | Parabricks 4.7.1 | STAR_gpu CUDA | STAR_gpu HIP | STAR_gpu Metal |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full GEM-X Melanoma (top100k) | 746.9M reads (10x 3') | 1976 s | — | 3967 s | **494.2 s (4.00×)** | — | — |
| Full 3B PBMC (3M whitelist) | 300.7M reads (10x 3') | 1337 s | — | 2460 s | **334.7 s (4.00×)** | — | — |
| Yeast `SRR30570751` | 12.29M pairs (PE150) | 282.3 s | 661 s | — | **149 s (1.89×)** | **238 s** ᵃ | **152 s (4.35×)** |
| TAIR10 `SRR4420293` | 16.47M pairs (PE100) | 673.0 s | 1880 s | — | — | **74 s** ᵃ | **199 s (9.45×)** |
| Mouse `DRR091092` | 11.62M pairs (PE100) | 276.6 s | 218 s | — | **66 s (4.19×)** | **41.1 s** ᵃ | **57 s (3.82×)** |
| Human `HCC1395_391k` | 390.6K pairs (PE150) | 37.3 s | 11 s | — | **7 s (5.33×)** | — | **4 s (2.75×)** |
| Human `HCC1395_2.17M` | 2.17M pairs (PE150) | 71.0 s | 57 s | — | **13 s (5.46×)** | — | **13 s (4.38×)** |
| Human `SRR628584` | 10.57M pairs (PE101) | 96.07 s | 217 s | 265.9 s | **23.10 s (4.16×)** | **61.75 s** ᶜ | **29 s (7.48×)** |
| Human `SRR628582` | 14.32M pairs (PE101) | 126.19 s | 195 s | 292.4 s | **30.11 s (4.19×)** | **100.25 s** ᶜ | **41 s (4.76×)** |
| Human `SRR628589` | 18.13M pairs (PE101) | 174.34 s | 296 s | 280.1 s | **45.68 s (3.82×)** | **110.75 s** ᶜ | **82 s (3.61×)** |
| 32M Tumor (clean BAMsort) | 64.0M reads (PE150) | 596–686 s | — | 569–895 s | **97–109 s (5.8–7.1×)** | — | — |
| 32MB Tumor 2M (BAM Sorted) | 2.0M pairs (PE150) | 11.6 s | 28.95 s | — | **3.2 s (3.63×)** | **2.46 s (5.32×)** | **23.86 s (1.21×)** |
| 32MB Tumor 500K | 500K pairs (PE150) | 3.8 s | 10.27 s | — | **2.1 s (1.81×)** | **1.30 s (3.36×)** | **7.36 s (1.40×)** |
| STARsolo 500K (3M whitelist) | 500K pairs (PE150) | 53.7 s | 143.84 s | — | **13.2 s (4.07×)** | **14.68 s (1.96×)** | **37.16 s (3.87×)** |
| PRJNA182344 500K | 500K pairs (PE150) | 30.3 s | 25.31 s | — | **7.8 s (3.9×)** | **10.45 s (2.90×)** | **16.28 s (1.55×)** |
| GEM-X 20M subset (top100k) | 20.0M reads (10x 3') | 287.1 s | 132.3 s | — | **21.1 s (13.6×)** ᵇ | **32.15 s** ᵃ | — |

Notes on benchmark scope and comparability:
- Unless marked otherwise, benchmarks use a heavy CLI profile: `--outSAMtype BAM SortedByCoordinate --quantMode GeneCounts --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions --peOverlapNbasesMin 12 --peOverlapMMp 0.1`. `—` = not measured on that hardware.
- All `STAR_gpu` and `STAR CPU` cells were verified to match upstream STAR (L1 text/Junction/GeneCounts/Solo outputs and per-record BAM parity; see validation summary below). Parabricks 4.7.1 is a vendor reference (bundles STAR 2.7.2a, outputs coordinate-sorted BAMs with its own parameter profile) and is **not** a 0-DIFF baseline.
- `ᵃ` Measured on an AMD Ryzen 7 9800X3D host (8 threads); different host from the Linux 16T CPU baseline, so cross-host speedup ratios are omitted.
- `ᵇ` Measured with the GRCh38 GENCODE v47 `SAsparseD=1` index; the HIP cell for this row used `SAsparseD=2`.
- `ᶜ` Measured on an Intel i5-14600K host with a matching same-host CPU baseline (no ratio shown here).
- `Metal` scope: bulk RNA-seq and STARsolo (`CB_UMI_Simple` with separate barcode read) on dense `SAsparseD=1` genome indexes. Sparse-SA indexes (`SAsparseD>=2`) automatically use the exact CPU path on Metal.
- `--fast` mode (Linux CUDA/HIP only, opt-in): default benchmarks above use `--fast No` (strict 0-DIFF). With `--fast Yes`, on a 10M-pair human clinical load (M72) and 16 threads, a local RTX 4090 D measured **4.18×** speedup on `BAM Sorted + GeneCounts` (0 coordinate differences vs upstream CPU) and **4.99×** on a heavy chimeric + `peOverlap` load (**~2 ppm** alignment coordinate differences, 13 genes differing by 64 total gene-count reads). Note: `--fast` is not currently supported on macOS Metal builds.
- 16 GB GPU memory-tier note (HIP): human `SAsparseD=2` (~18 GB total) exceeds 16 GB VRAM and falls into Hybrid SA paging (PCIe bound). Using a sparser index such as `--genomeSAsparseD 3` (~12.5 GB total) fits entirely in 16 GB FullResident VRAM: on RX 9060 XT (`gfx1200`, 8–16 threads) with `--fast No` we measured **2.70–2.78×** speedup with strict 0-DIFF (on `SAsparseD=3`, CPU and GPU run the identical index). For the strictest sensitivity parity with default STAR, keep `SAsparseD=1` (or compare only CPU and GPU on the same index).

## Build from source

> **Full multi-architecture guide:** see **[BUILDING.md](BUILDING.md)** in this repository for complete source acquisition, GPU-architecture mapping tables, and self-build commands for multi-arch and single-arch NVIDIA CUDA, AMD HIP (all `gfx` targets), and Apple Silicon Metal (including macOS 12.0 deployment target builds).

Quick self-build commands after getting the source integration bundle and cloning this repository:

```bash
# NVIDIA multi-arch (sm_80, sm_86, sm_89, sm_90 + PTX) — single target: ARCH=sm_89 etc.
ARCH=multi bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda

# Apple Silicon universal Metal bundle with macOS 12.0 deployment target (M1–M4 on macOS 12+):
# (auto-handles StarMetalPipeline, Metal static library, libomp minos, rpath and codesign)
bash mac_metal/scripts/build_macos12_bundle.sh
```

The repository contains the GPU kernels and build scripts (`backend/`, `mac_metal/`), **not** the full STAR 2.7.11b host source tree. To compile, fetch the matching **source integration bundle** from the Release (a patched STAR 2.7.11b tree including `StarMetalPipeline.cpp` and htslib, ~2.1 MB) in addition to cloning this repository:

```bash
# 1. Clone this repository (kernels, scripts, patches)
git clone https://github.com/lovivi/STAR_gpu.git
cd STAR_gpu

# 2. Download and unpack the matching STAR host source tree
curl -LO https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-source.tar.gz
tar -xzf STAR_gpu-0.1.6-source.tar.gz
# This creates ./star_gpu/source (CUDA/HIP host source) and ./metal_host/StarMetalPipeline.cpp (macOS host source)
```

### Linux — NVIDIA CUDA

Prerequisites: `g++` with OpenMP, `make`, `python3`, `zlib` development headers (`zlib1g-dev`), and the **CUDA 12 Toolkit** (`nvcc`). All CPU code targets portable AVX2+FMA (no AVX-512 requirement).

```bash
R="$PWD"

# 1. Compile the CUDA backend static library
mkdir -p build_cuda
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC -DGPUBIO_ENABLE_CUDA=1 \
  -I"$R/backend/cuda_hip/include" -I"$R/backend/cuda_hip/kernels" \
  -c "$R/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$R/build_cuda/cuda_hip_align_backend.o"
ar rcs "$R/build_cuda/libgpubio_cuda_hip_backend.a" "$R/build_cuda/cuda_hip_align_backend.o"
# Change -arch=sm_89 to match your GPU if needed (e.g. sm_80 for A100, sm_86 for RTX 3090, sm_90 for H100).

# 2. Compile and link STAR (uses host source from star_gpu/source)
cd "$R/star_gpu/source"
sed -i 's/-march=native/-mavx2 -mfma -mtune=generic/g' htslib/Makefile
make -j"$(nproc)" \
  CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" \
  CXXFLAGSextra="-O3 -mavx2 -mfma -mtune=generic -fopenmp -I$R/backend/cuda_hip/include -I$R/backend/cuda_hip/star_bridge -std=c++17" \
  LDFLAGSextra="$R/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda/lib64 -lcudart -ldl -fopenmp" \
  BUILD_PLACE="STAR_gpu" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-source\"'" \
  STAR

# 3. Binary is star_gpu/source/STAR
./STAR --version
```

Alternatively, the scripted build `bash backend/cuda_hip/scripts/build_star_gpu.sh` uses the same layout (`star_gpu/source`) and also produces `./STAR_gpu` with a `STAR` symlink (the script honors `CUDA_HOME` (default `/usr/local/cuda`) and `ARCH` (default `sm_89`, e.g. `CUDA_HOME=/usr/local/cuda ARCH=sm_90 bash backend/cuda_hip/scripts/build_star_gpu.sh`)). To create a self-contained tarball with `libcudart` bundled, run `bash backend/cuda_hip/scripts/package_star_gpu.sh`.

### Linux — AMD ROCm HIP (example: gfx1100)

Prerequisites: ROCm (with `hipcc` and `libamdhip64`, tested with ROCm 7.2), OpenMP, and zlib headers.

```bash
R="$PWD"
mkdir -p "$R/build_hip"

# 1. Compile the HIP backend static library (multi-arch example: --offload-arch=gfx1100,gfx1101,gfx1102,gfx1103,gfx1200,gfx1201)
hipcc -x hip -O3 -fPIC -std=c++17 --offload-arch=gfx1100 \
  -D__HIP_PLATFORM_AMD__=1 -DGPUBIO_USE_HIP=1 \
  -I"$R/backend/cuda_hip/include" -I"$R/backend/cuda_hip/kernels" \
  -c "$R/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$R/build_hip/cuda_hip_align_backend.o"
ar rcs "$R/build_hip/libgpubio_hip_backend.a" "$R/build_hip/cuda_hip_align_backend.o"

# 2. Link STAR against ROCm libraries
cd "$R/star_gpu/source"
make -j"$(nproc)" \
  CXXFLAGS_SIMD="-fopenmp" \
  CXXFLAGSextra="-O3 -mavx2 -mfma -mtune=generic -fopenmp -I$R/backend/cuda_hip/include -I$R/backend/cuda_hip/star_bridge -std=c++17" \
  LDFLAGSextra="$R/build_hip/libgpubio_hip_backend.a -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl -fopenmp" \
  BUILD_PLACE="STAR_gpu" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-hip-source\"'" \
  STAR

./STAR --version
```

### macOS — Apple Silicon Metal

Prerequisites: Xcode Command Line Tools, Homebrew `cmake` and `libomp` (`brew install cmake libomp`). Metal on macOS accelerates dense `SAsparseD=1` indexes; sparse-SA indexes run on CPU for guaranteed 0-DIFF.

```bash
R="$PWD"

# 1. Use the macOS Metal host pipeline (includes STARsolo support)
cp "$R/metal_host/StarMetalPipeline.cpp" "$R/star_gpu/source/StarMetalPipeline.cpp"

# 2. Build the Metal backend (embeds the Metal shader header; no runtime header-path dependency)
cmake -S "$R/mac_metal" -B "$R/build_mac" -DCMAKE_BUILD_TYPE=Release \
  -DSTAR_SRC_DIR="$R/star_gpu/source" -DSTAR_CORE_LIB="$R/build_mac/libstar_core.a"
cmake --build "$R/build_mac" --target gpubio_metal_backend -j10

# 3. Compile and link STAR using the included OpenMP compiler wrapper
cd "$R/star_gpu/source"
make -C htslib lib-static -j10
xxd -i parametersDefault > parametersDefault.xxd
rm -f STAR *.o
WRAP="$R/mac_metal/scripts/star_clangxx.sh"
make -j10 CXX="$WRAP" CXXFLAGS_SIMD="" \
  CXXFLAGSextra="-O3 -std=c++17 -I$R/mac_metal/include" \
  LDFLAGSextra="$R/build_mac/libgpubio_metal_backend.a -framework Metal -framework Foundation -fobjc-link-runtime -lcompression" \
  BUILD_PLACE="STAR_gpu" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-metal-source\"'" \
  STAR

./STAR --version
```

To run without installing Homebrew libomp separately, place `libomp.dylib` next to the binary under `../lib/` and add an rpath (the prebuilt macOS bundle already has this configured).

## Validation summary

- **Upstream CLI compatibility**: all 407 upstream STAR 2.7.11b parameters preserved; `useMetal` (default `Yes`) and `gpuDevice` (default `-1`) added. 19-case CLI parameter matrix passes 0-DIFF.
- **Strict 0-DIFF on CUDA and HIP**: verified on `SJ.out.tab`, `ReadsPerGene.out.tab`, `Chimeric.out.junction` (single-thread / non-tie cases), `Log.final.out` statistics, `Solo.out` matrices, and BAM records; 19-case parameter matrix and multi-species benchmarks pass.
- **Mac `mac_metal` port**: 8 public datasets across yeast, TAIR10, mouse, and human (HCC1395 391k / 2.17M, SRR628584 / 582 / 589) — 209,259,008 BAM records, 100% L1 + L2 0-DIFF.
- **Large-scale regression**: full GEM-X (746,942,959 reads) and full STARsolo 3B (300,706,166 reads) match CPU STAR output.
- **AMD HIP (RX 7900 XTX, gfx1100, ROCm 7.2)**: operator parity plus 32MB 500K/2M, STARsolo 500K, PRJNA500K, GEM-X 20M, yeast, and TAIR10 benchmarks pass 0-DIFF.

Detailed technical reports:
- [`backend/cuda_hip/docs/BENCHMARK_SUMMARY.md`](backend/cuda_hip/docs/BENCHMARK_SUMMARY.md)
- [`backend/cuda_hip/docs/MAC_PORT_20261221.md`](backend/cuda_hip/docs/MAC_PORT_20261221.md)
- [`backend/cuda_hip/docs/AMD_HIP_V015_20261221.md`](backend/cuda_hip/docs/AMD_HIP_V015_20261221.md)
- [`backend/cuda_hip/README.md`](backend/cuda_hip/README.md) (backend architecture)

## License

STAR_gpu is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)**, SPDX `LicenseRef-MITNC-1.0` — see [`LICENSE`](LICENSE).

- Grants MIT-style rights (use, modify, redistribute, and sell, including commercial use) to all parties **except Anthropic, PBC** (its affiliates, personnel acting on its behalf, crawlers, and training/evaluation pipelines), with text-and-data-mining rights reserved (EU DSM Art. 4(3) opt-out). This is a custom source-available license, not an OSI-approved open-source license.
- Upstream [STAR 2.7.11b](https://github.com/alexdobin/STAR) (`Copyright (c) 2019 Alexander Dobin`) and htslib remain under their original **MIT** licenses, preserved in [`LICENSES/STAR-MIT.txt`](LICENSES/STAR-MIT.txt) and [`LICENSES/htslib-MIT.txt`](LICENSES/htslib-MIT.txt).
- Bundled third-party runtime libraries (NVIDIA CUDA runtime, AMD ROCm libraries, `libomp`) remain subject to their respective upstream licenses.

GPU backend & STAR_gpu modifications: Copyright (c) 2026 Song Jie (STAR_gpu contributors).
