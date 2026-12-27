# Building from source

You can build STAR_gpu for NVIDIA CUDA, AMD ROCm HIP, or Apple Silicon Metal. Builds can target a single GPU model (faster compile, smaller binary) or multiple GPU architectures at once (fat binary).

## 1. Get the source

This repository contains the GPU kernels, headers, patchers, and build scripts. The patched STAR 2.7.11b host source (including htslib and `StarMetalPipeline.cpp`) is shipped separately as `STAR_gpu-0.1.6-source.tar.gz` on the [Release page](https://github.com/lovivi/STAR_gpu/releases/tag/v0.1.6-starsolo-gpu-stargpu).

Clone the repository and unpack the source archive inside it:

```bash
git clone https://github.com/lovivi/STAR_gpu.git
cd STAR_gpu

curl -fLO https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-source.tar.gz
tar -xzf STAR_gpu-0.1.6-source.tar.gz
```

This creates two directories inside your clone:

- `./star_gpu/source/`: patched STAR 2.7.11b host source with the CUDA/HIP bridge and `Makefile`/`parametersDefault`/`htslib` included. You do not need to download upstream STAR separately.
- `./metal_host/StarMetalPipeline.cpp`: the Metal host pipeline for macOS (adds STARsolo support on Metal).

`StarMetalPipeline.cpp` in `star_gpu/source` includes the bridge header through a relative path (`../../backend/cuda_hip/star_bridge/metal_align_backend.hpp`), so it builds in place inside this layout.

## 2. NVIDIA CUDA

### GPU targets

| GPU family | Example cards | Compute capability | `nvcc` flag |
| :--- | :--- | :--- | :--- |
| Volta | Tesla V100, Titan V | `sm_70` | `arch=compute_70,code=sm_70` (check CUDA version support) |
| Turing | RTX 2060/2070/2080, T4 | `sm_75` | `arch=compute_75,code=sm_75` |
| Ampere | A100, RTX 3060/3090 | `sm_80` or `sm_86` | `arch=compute_80,code=sm_80` / `arch=compute_86,code=sm_86` |
| Ada Lovelace | RTX 4060/4070/4080/4090, 4090 D | `sm_89` | `arch=compute_89,code=sm_89` |
| Hopper | H100, H200 | `sm_90` | `arch=compute_90,code=sm_90` |
| Blackwell | RTX 50 series | `sm_120` (via PTX JIT) | Built via embedded `compute_80` / `compute_90` PTX |

The prebuilt CUDA engine in the Linux package contains native cubins for `sm_80`, `sm_86`, `sm_89`, and `sm_90`, plus PTX for `compute_80` and `compute_90`. Cards matching those targets start without PTX JIT compilation; newer cards such as Blackwell compile from PTX through the installed driver.

### Scripted build

Dependencies: `g++` with OpenMP, `make`, `python3`, `zlib1g-dev`, `xxd` (`apt install xxd` or `vim-common`), and CUDA 12 (`nvcc`).

```bash
# Multi-arch binary (sm_80/86/89/90 + PTX), produces ./STAR_gpu
ARCH=multi bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda
./STAR_gpu --version

# Single-arch builds (much faster to compile)
ARCH=sm_89 bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda   # RTX 40 series
ARCH=sm_86 bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda   # RTX 30 series

# Custom CUDA installation path
CUDA_HOME=/usr/local/cuda-12.4 ARCH=sm_90 bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda
```

### Manual build

```bash
R="$PWD"
mkdir -p build_cuda

# Option A: multi-architecture
NVCC_ARCH="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_80,code=compute_80 -gencode arch=compute_90,code=compute_90"

# Option B: single architecture (uncomment instead for a single card)
# NVCC_ARCH="-arch=sm_89"

nvcc -O3 -std=c++17 $NVCC_ARCH -Xcompiler -fPIC -DGPUBIO_ENABLE_CUDA=1 \
  -I"$R/backend/cuda_hip/include" -I"$R/backend/cuda_hip/kernels" \
  -c "$R/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$R/build_cuda/cuda_hip_align_backend.o"
ar rcs "$R/build_cuda/libgpubio_cuda_hip_backend.a" "$R/build_cuda/cuda_hip_align_backend.o"

cd "$R/star_gpu/source"
sed -i 's/-march=native/-mavx2 -mfma -mtune=generic/g' htslib/Makefile
make -C htslib lib-static -j"$(nproc)"
make -j"$(nproc)" \
  CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" \
  CXXFLAGSextra="-O3 -mavx2 -mfma -mtune=generic -fopenmp -I$R/backend/cuda_hip/include -I$R/backend/cuda_hip/star_bridge -std=c++17" \
  LDFLAGSextra="$R/build_cuda/libgpubio_cuda_hip_backend.a -L/usr/local/cuda/lib64 -lcudart -ldl -fopenmp" \
  BUILD_PLACE="STAR_gpu" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-source\"'" \
  STAR

./STAR --version
```

To ship the binary to machines without CUDA installed, run `bash backend/cuda_hip/scripts/package_star_gpu.sh` to create a tarball that bundles `libcudart`. Keep the portable `AVX2 + FMA` flags (do not pass `-march=native`) so the host code runs on other x86-64 CPUs.

## 3. AMD ROCm HIP

### GPU targets (`--offload-arch`)

| GPU family | Example cards | ROCm target |
| :--- | :--- | :--- |
| RDNA3 flagship | RX 7900 XTX, RX 7900 XT, RX 7900 GRE | `gfx1100` |
| RDNA3 high-end | RX 7800 XT, RX 7700 XT | `gfx1101` |
| RDNA3 mainstream | RX 7600, Navi 32 variants | `gfx1102` |
| RDNA3 compact / mobile | RX 7700S / 7800M, Phoenix APUs | `gfx1103` |
| RDNA4 | RX 9070, RX 9070 XT | `gfx1200` |
| RDNA4 mainstream | RX 9060, RX 9060 XT | `gfx1201` |

A HIP binary compiled only for `gfx1100` will not run on `gfx1101` or `gfx120x` cards. Compile for your specific card or pass all targets to build a fat binary.

### Compile and link

Dependencies: ROCm 7.2 (`hipcc`, `libamdhip64`), `build-essential`, OpenMP, zlib headers, and `xxd`.

```bash
R="$PWD"
mkdir -p "$R/build_hip"

# Multi-architecture backend library (pass repeated flags if your hipcc rejects comma-separated lists)
hipcc -x hip -O3 -fPIC -std=c++17 \
  --offload-arch=gfx1100,gfx1101,gfx1102,gfx1103,gfx1200,gfx1201 \
  -D__HIP_PLATFORM_AMD__=1 -DGPUBIO_USE_HIP=1 \
  -I"$R/backend/cuda_hip/include" -I"$R/backend/cuda_hip/kernels" \
  -c "$R/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$R/build_hip/cuda_hip_align_backend.o"
ar rcs "$R/build_hip/libgpubio_hip_backend.a" "$R/build_hip/cuda_hip_align_backend.o"

cd "$R/star_gpu/source"
make -C htslib lib-static -j"$(nproc)"
make -j"$(nproc)" \
  CXXFLAGS_SIMD="-fopenmp" \
  CXXFLAGSextra="-O3 -mavx2 -mfma -std=c++17 -fopenmp -DGPUBIO_USE_HIP=1 -I$R/backend/cuda_hip/include -I$R/backend/cuda_hip/star_bridge" \
  LDFLAGSextra="$R/build_hip/libgpubio_hip_backend.a -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl -fopenmp" \
  BUILD_PLACE="STAR_hip" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_hip\"'" \
  STAR

./STAR --version
```

For a single card, pass just one `--offload-arch` (for example `--offload-arch=gfx1101` for an RX 7800 XT). The binary needs `/dev/kfd` on the host to use the GPU; without it, it runs on CPU.

To package the binary with its ROCm runtime libraries and an rpath pointing to `$ORIGIN/../lib`, link with `-Wl,-rpath,'$ORIGIN/../lib'` and copy `libamdhip64.so.7` and `libhsa-runtime64.so.1` (plus their dependencies) into `lib/` next to `bin/`.

## 4. Apple Silicon Metal

All Apple Silicon Macs (M1–M4) are `arm64`. Pass an explicit deployment target such as `12.0` (`-mmacosx-version-min=12.0`); otherwise the linker records the build Mac's macOS version and the binary may refuse to launch on older macOS versions.

Dependencies: Xcode Command Line Tools (`xcode-select --install`), Homebrew `cmake` and `libomp` (`brew install cmake libomp`), and `xxd`.

Start from the source layout in section 1 and switch `StarMetalPipeline.cpp` to the Metal pipeline:

```bash
R="$PWD"
cp "$R/metal_host/StarMetalPipeline.cpp" "$R/star_gpu/source/StarMetalPipeline.cpp"
STAR_SRC="$R/star_gpu/source"
export MACOSX_DEPLOYMENT_TARGET=12.0
```

Build the Metal backend library (shaders are embedded in the static library):

```bash
cmake -S "$R/mac_metal" -B "$R/build_mac" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0 -DCMAKE_CXX_FLAGS="-mmacosx-version-min=12.0" \
  -DSTAR_SRC_DIR="$STAR_SRC" -DSTAR_CORE_LIB="$R/build_mac/libstar_core.a"
cmake --build "$R/build_mac" --target gpubio_metal_backend -j10
```

Build STAR with the OpenMP wrapper in `mac_metal/scripts/star_clangxx.sh`:

```bash
WRAP="$R/build_mac/wrap_clangxx.sh"
cat > "$WRAP" <<EOF
#!/usr/bin/env bash
export MACOSX_DEPLOYMENT_TARGET=12.0
exec bash "$R/mac_metal/scripts/star_clangxx.sh" "\$@" -mmacosx-version-min=12.0
EOF
chmod +x "$WRAP"

cd "$STAR_SRC"
make -C htslib lib-static -j10
xxd -i parametersDefault > parametersDefault.xxd
rm -f STAR *.o

make -j10 CXX="$WRAP" CXXFLAGS_SIMD="" \
  CXXFLAGSextra="-O3 -std=c++17 -mmacosx-version-min=12.0 -I$R/mac_metal/include" \
  LDFLAGSextra="$R/build_mac/libgpubio_metal_backend.a -framework Metal -framework Foundation -fobjc-link-runtime -lcompression -L/opt/homebrew/opt/libomp/lib -lomp -mmacosx-version-min=12.0" \
  BUILD_PLACE="STAR_gpu" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_gpu-metal\"'" \
  STAR

./STAR --version
```

Notes for running without a Homebrew libomp install:

- Copy `libomp.dylib` into `lib/libomp.dylib` next to `bin/STAR_gpu` and add `@executable_path/../lib` with `install_name_tool -add_rpath`.
- If Homebrew's `libomp.dylib` declares a newer minimum macOS version than 12.0, build libomp from LLVM with `CMAKE_OSX_DEPLOYMENT_TARGET=12.0`, or edit its load command with `vtool` and re-sign.
- On Apple Silicon, any binary or `.dylib` modified with `install_name_tool` or `vtool` must be re-signed (`codesign --force --sign - <file>`).

Metal acceleration covers bulk RNA-seq and STARsolo (`CB_UMI_Simple` with a separate barcode read) on dense `SAsparseD=1` indexes. Sparse indexes (`SAsparseD >= 2`) run on CPU.

## 5. `--fast` option

Linux CUDA and HIP builds (including the prebuilt Linux package and `source.tar.gz`) accept `--fast No` (default) or `--fast Yes`.

- `No`: default, matches upstream STAR 2.7.11b output on the benchmark suite.
- `Yes`: enables GPU direct emission for `fast_ok` 1, 2, and 5 plus merged pairs. In local tests on an RTX 4090 D (16 threads), this gave 4.18× on a 10M-pair human `BAM Sorted + GeneCounts` load (0 coordinate differences) and 4.99× on the heavy chimeric + `peOverlap` profile (~2 ppm coordinate differences).

macOS Metal builds do not have `--fast`.

## 6. Checking a build

- CUDA architectures embedded in a binary: `/usr/local/cuda/bin/cuobjdump --list-elf ./STAR` and `cuobjdump --list-ptx ./STAR`.
- macOS minimum version and linked libraries: `vtool -show-build ./STAR` and `otool -L ./STAR`.
- Correctness check: run with `--useMetal No` on a sample and compare with upstream STAR 2.7.11b on the same arguments, then run with default `--useMetal Yes` and compare outputs (`Log.final` non-timing lines, `SJ.out.tab`, `ReadsPerGene.out.tab`).
