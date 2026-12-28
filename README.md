# STAR_gpu

STAR_gpu is a GPU-accelerated build of [STAR](https://github.com/alexdobin/STAR) 2.7.11b for bulk RNA-seq and STARsolo, running on NVIDIA CUDA, AMD ROCm HIP, and Apple Silicon Metal.

It accepts the same command-line options as STAR 2.7.11b and keeps all 407 upstream parameter names and defaults. By default it matches upstream CPU STAR output on the benchmark suite below. When a read or an option cannot be handled exactly on the GPU, STAR_gpu runs that part on the upstream CPU code.

## Download

Prebuilt binaries are on the [GitHub Releases page](https://github.com/lovivi/STAR_gpu/releases/tag/v0.1.6-starsolo-gpu-stargpu):

| Bundle | Contents | Requirements |
| :--- | :--- | :--- |
| [STAR_gpu-0.1.6-linux-x86_64.tar.gz](https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-linux-x86_64.tar.gz) | Linux x86-64 package with both CUDA and HIP engines. It runs the CUDA engine on NVIDIA GPUs and the HIP engine on AMD GPUs. CUDA cubins cover `sm_80`, `sm_86`, `sm_89`, and `sm_90` plus PTX. The HIP binary covers `gfx1100`, `gfx1101`, `gfx1102`, `gfx1103`, `gfx1200`, and `gfx1201`. | NVIDIA driver (CUDA 12 compatible) or AMD `amdgpu` kernel driver, and an x86-64 CPU with AVX2 and FMA. Runtime libraries are included. |
| [STAR_gpu-0.1.6-macos-arm64-metal.tar.gz](https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-macos-arm64-metal.tar.gz) | Apple Silicon (`arm64`) binary using the Metal backend, built for macOS 12.0 and later. | Apple M1, M2, M3, or M4 Mac. `libomp.dylib` is included. Works with dense `SAsparseD=1` indexes. |
| [STAR_gpu-0.1.6-source.tar.gz](https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-source.tar.gz) | Host source bundle (`star_gpu/source` and `metal_host/StarMetalPipeline.cpp`) for building from source. | See [Build from source](#build-from-source). |

The Linux binary picks its engine from the device nodes present on the machine (`/dev/nvidiactl` for NVIDIA, `/dev/kfd` for AMD). You can force an engine by setting `STAR_GPU_BACKEND=cuda` or `STAR_GPU_BACKEND=hip`.

### Quick start

```bash
# Linux (works with either NVIDIA or AMD GPUs)
curl -LO https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-linux-x86_64.tar.gz
tar -xzf STAR_gpu-0.1.6-linux-x86_64.tar.gz
export PATH="$PWD/STAR_gpu-0.1.6-linux-x86_64/bin:$PATH"

STAR --version    # 2.7.11b (STAR_gpu)
```

Each archive contains `bin/STAR_gpu` and a `bin/STAR` symlink to it, `README.txt`, and `SHA256SUMS`, together with the runtime libraries it needs (`cuda/lib` and `hip/lib` on Linux, `lib` on macOS). You can check the files with `sha256sum -c SHA256SUMS` inside the unpacked directory. No CUDA Toolkit, ROCm userspace install, or htslib install is needed to run the prebuilt binaries.

## Quick demo benchmark (about 5 minutes)

You can verify the speedup and output parity on a GPU machine without downloading or building a large human index. The demo script downloads a small reference bundle (9 MB) and a prebuilt binary if needed, builds a 32 MB test index locally (~30 s), generates 6 million synthetic paired-end reads locally, and runs three modes side by side.

On Linux x86-64 with a working NVIDIA or AMD GPU, one command is enough:

```bash
git clone https://github.com/lovivi/STAR_gpu.git
cd STAR_gpu
bash demo/run_demo.sh
```

If you already have a `STAR_gpu` binary (for example from the macOS bundle or your own build), pass its path:

```bash
bash demo/run_demo.sh /path/to/STAR_gpu -t 16
```

By default each mode runs 3 times and reports median wall time, speedup over CPU, and a parity check comparing `Log.final` non-timing lines, `SJ.out.tab`, and `ReadsPerGene.out.tab` (implemented in `demo/check_parity.py`, standard-library Python only). Useful options: `-t N` (threads), `--repeats N`, `--pairs N` (default 6,000,000).

Reference result from an RTX 4090 D with 16 threads (`BAM SortedByCoordinate + GeneCounts`, 6M pairs; your numbers will vary by CPU and GPU):

| Mode | Median wall time | Speedup vs CPU | Parity vs CPU |
| :--- | ---: | ---: | :--- |
| CPU (`--useMetal No`) | 26.52 s | 1.00× | reference |
| GPU default (`--fast No`) | 9.64 s | 2.75× | PASS (0-DIFF) |
| GPU (`--fast Yes`) | 8.88 s | 2.99× | `SJ` and `ReadsPerGene` unchanged (0 diff); 2 statistic lines in `Log.final` differ |

## Usage

Run it with the same arguments you would pass to STAR:

```bash
STAR --runThreadN 16 \
  --genomeDir /path/to/grch38_idx \
  --readFilesIn R1.fq.gz R2.fq.gz --readFilesCommand zcat \
  --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts
```

GPU acceleration is on by default. Three additional options are available:

| Option | Default | Description |
| :--- | :--- | :--- |
| `--useMetal Yes\|No` | `Yes` | `Yes` uses the GPU. `No` uses the upstream CPU path. |
| `--gpuDevice N` | `-1` | `-1` selects the default GPU (honors `CUDA_VISIBLE_DEVICES` or `HIP_VISIBLE_DEVICES`). `N >= 0` uses GPU `N`. If the requested device does not exist, STAR exits with code 102. |
| `--fast Yes\|No` | `No` | Linux CUDA and HIP builds only. `No` keeps exact parity with upstream STAR. `Yes` lets the GPU emit alignments directly for contiguous reads, annotated-junction reads, multi-window cases, and merged pairs (`fast_ok` 1, 2, and 5). This skips some CPU stitching and changes how a small number of multimapper ties or primary/secondary (`0x100`) flags are chosen. You can also pass a bitmask from 0 to 31 to select which cases are allowed (`1` contiguous, `2` SJDB, `4` novel splice, `8` multi-window, `16` merged). Not available on macOS Metal builds. |

### When STAR_gpu falls back to CPU

| Condition | What happens |
| :--- | :--- |
| No working GPU, missing driver, or empty `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` | Prints a warning and runs the CPU code. |
| CPU without AVX2/FMA | Exits with code 102 and an error message (avoids an illegal-instruction crash). |
| Options not supported on GPU (`--var`, `--wasp`, two-pass pass 1, SuperTranscriptome, `--outFilterBySJout`, `--outSAMorder PairedKeepInputOrder`, CellRanger4, BAM input, non-10x STARsolo) | Logs the reason in `Log.out` and runs upstream CPU STAR. |
| Not enough GPU memory for the index | Tries smaller GPU memory tiers (FullResident, then Hybrid SA, then mapped SA). If preallocation still fails, it runs host-side exact alignment (`mapOneRead`) for all reads and still finishes normally. |
| Reads that fail GPU checks | Re-aligned on CPU with the standard STAR stitching and multimapper selection. |

## Benchmarks

Numbers below are warm-cache wall times in seconds, with speedup over the CPU baseline on the same machine in parentheses. CPU baselines are a Ryzen 9 9950X with 16 threads (Linux) and an M1 Max with 10 threads (macOS). GPU columns use an RTX 4090 D (`STAR_gpu CUDA`), an RX 7900 XTX (`STAR_gpu HIP`), or an M1 Max (`STAR_gpu Metal`). Parabricks 4.7.1 is included as a reference; it bundles STAR 2.7.2a and is not a 0-DIFF baseline.

| Dataset | Reads / Layout | STAR CPU (Linux, 16T) | STAR CPU (Mac, 10T) | Parabricks 4.7.1 | STAR_gpu CUDA | STAR_gpu HIP | STAR_gpu Metal |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full GEM-X Melanoma (top100k) | 746.9M reads (10x 3') | 1976 s | — | 3967 s | 494.2 s (4.00×) | — | — |
| Full 3B PBMC (3M whitelist) | 300.7M reads (10x 3') | 1337 s | — | 2460 s | 334.7 s (4.00×) | — | — |
| Yeast `SRR30570751` | 12.29M pairs (PE150) | 282.3 s | 661 s | — | 149 s (1.89×) | 238 s ᵃ | 152 s (4.35×) |
| TAIR10 `SRR4420293` | 16.47M pairs (PE100) | 673.0 s | 1880 s | — | — | 74 s ᵃ | 199 s (9.45×) |
| Mouse `DRR091092` | 11.62M pairs (PE100) | 276.6 s | 218 s | — | 66 s (4.19×) | 41.1 s ᵃ | 57 s (3.82×) |
| Human `HCC1395_391k` | 390.6K pairs (PE150) | 37.3 s | 11 s | — | 7 s (5.33×) | — | 4 s (2.75×) |
| Human `HCC1395_2.17M` | 2.17M pairs (PE150) | 71.0 s | 57 s | — | 13 s (5.46×) | — | 13 s (4.38×) |
| Human `SRR628584` | 10.57M pairs (PE101) | 96.07 s | 217 s | 265.9 s | 23.10 s (4.16×) | 61.75 s ᶜ | 29 s (7.48×) |
| Human `SRR628582` | 14.32M pairs (PE101) | 126.19 s | 195 s | 292.4 s | 30.11 s (4.19×) | 100.25 s ᶜ | 41 s (4.76×) |
| Human `SRR628589` | 18.13M pairs (PE101) | 174.34 s | 296 s | 280.1 s | 45.68 s (3.82×) | 110.75 s ᶜ | 82 s (3.61×) |
| 32M Tumor (clean BAMsort) | 64.0M reads (PE150) | 596–686 s | — | 569–895 s | 97–109 s (5.8–7.1×) | — | — |
| 32MB Tumor 2M (BAM Sorted) | 2.0M pairs (PE150) | 11.6 s | 28.95 s | — | 3.2 s (3.63×) | 2.46 s (5.32×) | 23.86 s (1.21×) |
| 32MB Tumor 500K | 500K pairs (PE150) | 3.8 s | 10.27 s | — | 2.1 s (1.81×) | 1.30 s (3.36×) | 7.36 s (1.40×) |
| STARsolo 500K (3M whitelist) | 500K pairs (PE150) | 53.7 s | 143.84 s | — | 13.2 s (4.07×) | 14.68 s (1.96×) | 37.16 s (3.87×) |
| PRJNA182344 500K | 500K pairs (PE150) | 30.3 s | 25.31 s | — | 7.8 s (3.9×) | 10.45 s (2.90×) | 16.28 s (1.55×) |
| GEM-X 20M subset (top100k) | 20.0M reads (10x 3') | 287.1 s | 132.3 s | — | 21.1 s (13.6×) ᵇ | 32.15 s ᵃ | — |

Notes on these measurements:

- Unless marked otherwise, rows use `--outSAMtype BAM SortedByCoordinate --quantMode GeneCounts --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions --peOverlapNbasesMin 12 --peOverlapMMp 0.1` with `--fast No` (the default). `—` means not measured on that hardware.
- For the `STAR_gpu` and `STAR CPU` entries above, outputs were checked against upstream STAR 2.7.11b on the non-timing `Log.final` lines, `SJ.out.tab`, `ReadsPerGene.out.tab`, `Solo.out` where applicable, and BAM alignment records.
- `ᵃ` Measured on a different host (Ryzen 7 9800X3D, 8 threads). Speedup ratios are omitted because that CPU differs from the 16-thread baseline.
- `ᵇ` Measured with a GRCh38 GENCODE v47 `SAsparseD=1` index; the HIP cell used `SAsparseD=2`.
- `ᶜ` Measured on an Intel i5-14600K host with its own matching CPU baseline (ratio not shown here).
- Metal benchmarks use `SAsparseD=1` indexes. Sparse indexes (`SAsparseD >= 2`) run on CPU on macOS.

Additional measurements with `--fast Yes` (Linux):

- On a 10M-pair human clinical sample (M72) with 16 threads on an RTX 4090 D, `--fast Yes` took 25.74 s on `BAM Sorted + GeneCounts` (4.18× over upstream CPU; 0 coordinate differences) and 30.82 s on the heavy chimeric + `peOverlap` profile above (4.99× over 153.7 s CPU, with about 2 ppm of coordinates differing and 64 gene-count reads differing across 13 genes).
- For 16 GB AMD cards, the human `SAsparseD=2` index (~18 GB) is too large for VRAM and runs in Hybrid mode. With `--genomeSAsparseD 3` (~12.5 GB index), the index fits in 16 GB VRAM. On an RX 9060 XT, using `--fast No` on the same `SAsparseD=3` index for CPU and GPU gave 2.70–2.78× speedup with exact 0-DIFF. Note that a `SAsparseD=3` index differs slightly from `SAsparseD=1` on multimapper assignments even between two CPU runs, so compare CPU and GPU on the same index.

## Build from source

See [BUILDING.md](BUILDING.md) for full instructions and GPU architecture tables (CUDA, HIP, and Metal, including macOS 12.0 deployment targets).

This repository holds the GPU kernels, build scripts, and source patches. You also need the `STAR_gpu-0.1.6-source.tar.gz` bundle from the Release, which contains the patched STAR 2.7.11b host source and htslib.

```bash
# 1. Clone this repository and unpack the host source bundle inside it
git clone https://github.com/lovivi/STAR_gpu.git
cd STAR_gpu
curl -fLO https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-source.tar.gz
tar -xzf STAR_gpu-0.1.6-source.tar.gz
# Unpacks ./star_gpu/source (CUDA/HIP) and ./metal_host/StarMetalPipeline.cpp (macOS)

# 2a. Scripted CUDA build (multi-arch; produces ./STAR_gpu)
ARCH=multi bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda
```

For manual builds, follow the sections below from inside the directory after steps 1–2 above.

### Linux: CUDA

Dependencies: `g++` with OpenMP, `make`, `python3`, `zlib1g-dev`, `xxd` (`apt install xxd` or `vim-common`), and the CUDA 12 Toolkit (`nvcc`).

```bash
R="$PWD"

# 1. Compile the CUDA backend library (-arch=sm_89 for RTX 40; change to sm_80, sm_86, or sm_90 as needed)
mkdir -p build_cuda
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC -DGPUBIO_ENABLE_CUDA=1 \
  -I"$R/backend/cuda_hip/include" -I"$R/backend/cuda_hip/kernels" \
  -c "$R/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$R/build_cuda/cuda_hip_align_backend.o"
ar rcs "$R/build_cuda/libgpubio_cuda_hip_backend.a" "$R/build_cuda/cuda_hip_align_backend.o"

# 2. Build STAR
cd "$R/star_gpu/source"
sed -i 's/-march=native/-mavx2 -mfma -mtune=generic/g' htslib/Makefile
make -j"$(nproc)" \
  CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" \
  CXXFLAGSextra="-O3 -mavx2 -mfma -mtune=generic -fopenmp -I$R/backend/cuda_hip/include -I$R/backend/cuda_hip/star_bridge -std=c++17" \
  LDFLAGSextra="$R/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda/lib64 -lcudart -ldl -fopenmp" \
  BUILD_PLACE="STAR_gpu" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-source\"'" \
  STAR

./STAR --version
```

The script `backend/cuda_hip/scripts/build_star_gpu.sh` performs the same steps (honoring `CUDA_HOME` and `ARCH`). Avoid `-march=native` if you want the binary to run on CPUs other than the build machine.

### Linux: AMD ROCm HIP (example: gfx1100)

Dependencies: ROCm 7.2 (`hipcc` and `libamdhip64`), OpenMP, zlib headers, and `xxd`.

```bash
R="$PWD"
mkdir -p "$R/build_hip"

# 1. Compile the HIP backend library (pass one or more --offload-arch targets)
hipcc -x hip -O3 -fPIC -std=c++17 --offload-arch=gfx1100 \
  -D__HIP_PLATFORM_AMD__=1 -DGPUBIO_USE_HIP=1 \
  -I"$R/backend/cuda_hip/include" -I"$R/backend/cuda_hip/kernels" \
  -c "$R/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$R/build_hip/cuda_hip_align_backend.o"
ar rcs "$R/build_hip/libgpubio_hip_backend.a" "$R/build_hip/cuda_hip_align_backend.o"

# 2. Build STAR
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

### macOS: Apple Silicon Metal

Dependencies: Xcode Command Line Tools, `cmake` and `libomp` from Homebrew (`brew install cmake libomp`), and `xxd` (included with macOS or via `vim`).

```bash
R="$PWD"

# 1. Use the Metal host pipeline
cp "$R/metal_host/StarMetalPipeline.cpp" "$R/star_gpu/source/StarMetalPipeline.cpp"

# 2. Build the Metal backend (Metal shaders are embedded in the binary)
cmake -S "$R/mac_metal" -B "$R/build_mac" -DCMAKE_BUILD_TYPE=Release \
  -DSTAR_SRC_DIR="$R/star_gpu/source" -DSTAR_CORE_LIB="$R/build_mac/libstar_core.a"
cmake --build "$R/build_mac" --target gpubio_metal_backend -j10

# 3. Build STAR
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

## Validation

- Default runs (`fast No`) were compared against upstream STAR 2.7.11b on CUDA (RTX 4090 D), HIP (RX 7900 XTX, RX 7800 XT, RX 9060 XT), and Metal (M1 Max), checking `Log.final` non-timing lines, `SJ.out.tab`, `ReadsPerGene.out.tab`, `Solo.out`, and BAM records.
- An 8-dataset suite across yeast, TAIR10, mouse, and human (HCC1395 and PRJNA182344 samples) was verified on both CUDA and Metal (209,259,008 BAM records, 0 alignment differences).
- Large STARsolo inputs (GEM-X melanoma, 746,942,959 reads, and 10x 3B PBMC, 300,706,166 reads) matched upstream CPU STAR counts and matrices.

More detail:

- [Benchmark and validation summary](backend/cuda_hip/docs/BENCHMARK_SUMMARY.md)
- [HIP verification report (RX 7900 XTX)](backend/cuda_hip/docs/AMD_HIP_V015_20261221.md)
- [Backend code overview](backend/cuda_hip/README.md)

## License

STAR_gpu is released under the [MIT License](LICENSE) (Copyright (c) 2026 Song Jie and STAR_gpu contributors).

Upstream STAR 2.7.11b (Copyright (c) 2019 Alexander Dobin) and htslib remain under their original MIT licenses, with notices kept in [LICENSES/STAR-MIT.txt](LICENSES/STAR-MIT.txt) and [LICENSES/htslib-MIT.txt](LICENSES/htslib-MIT.txt). Bundled third-party runtime libraries remain under their respective upstream licenses.
