# Building STAR_gpu from Source (CUDA / AMD HIP / Apple Silicon Metal)

This guide explains how to obtain the matching host source bundle and compile **STAR_gpu** yourself — either for a single GPU architecture or as a multi-architecture binary covering most NVIDIA, AMD, and Apple Silicon systems.

## 0. Get the source and scripts

STAR_gpu's GPU kernels and build scripts live in this repository (`backend/` and `mac_metal/`). The STAR 2.7.11b host source tree (including `StarMetalPipeline.cpp` and htslib) is distributed as a small **Source Integration Bundle** on GitHub Releases:

```bash
# 1. Clone this repository (kernels, headers, patchers, scripts)
git clone https://github.com/lovivi/STAR_gpu.git
cd STAR_gpu

# 2. Download and unpack the STAR 2.7.11b host source bundle
curl -fLO https://github.com/lovivi/STAR_gpu/releases/download/v0.1.6-starsolo-gpu-stargpu/STAR_gpu-0.1.6-source.tar.gz
tar -xzf STAR_gpu-0.1.6-source.tar.gz
# Creates:
#   ./star_gpu/source/               (STAR 2.7.11b host source with CUDA/HIP bridge & patches)
#   ./metal_host/StarMetalPipeline.cpp  (macOS Metal host pipeline with STARsolo support)
```

`star_gpu/source` is a self-contained patched STAR 2.7.11b tree (already includes htslib sources, `Makefile`, and `parametersDefault`). Compiling does **not** require re-downloading upstream STAR.

---

## 1. NVIDIA GPUs — CUDA builds

### Supported GPU architecture reference

| GPU family | Example GPUs | Compute capability (`sm_XX`) | Native `gencode` |
| :--- | :--- | :--- | :--- |
| Volta | Tesla V100, Titan V | `sm_70` | `arch=compute_70,code=sm_70` (requires CUDA ≥ 12.0? CUDA 12 drops Volta PTX in newer releases; check your `nvcc`) |
| Turing | RTX 2060/2070/2080, T4 | `sm_75` | `arch=compute_75,code=sm_75` |
| Ampere (datacenter) | A100, A30, A800 | `sm_80` | `arch=compute_80,code=sm_80` |
| Ampere (consumer) | RTX 3060/3070/3080/3090, A10, A40 | `sm_86` | `arch=compute_86,code=sm_86` |
| Ada Lovelace | RTX 4060/4070/4080/4090, L40S, 4090 D | `sm_89` | `arch=compute_89,code=sm_89` |
| Hopper | H100, H200, H20 | `sm_90` | `arch=compute_90,code=sm_90` |
| Blackwell (RTX 50 series) | RTX 5090 / 5080 | `sm_120` (or PTX JIT) | Embedded `compute_80`/`compute_90` PTX lets a newer NVIDIA driver JIT-compile for newer GPUs |

The published multi-arch CUDA bundle contains native **cubins for `sm_80`, `sm_86`, `sm_89`, `sm_90`** plus **PTX (`compute_80` and `compute_90`)**, so:
- A100 (`sm_80`), RTX 30 series (`sm_86`), RTX 40 series (`sm_89`), H100 (`sm_90`) load native machine code immediately (no JIT delay).
- Newer GPUs not in the list (e.g., Blackwell `sm_120`) use the embedded PTX with the installed NVIDIA driver (driver must support CUDA 12).

### 1A. Scripted build (recommended)

Prerequisites: `g++` with OpenMP, `make`, `python3`, `zlib` headers (`zlib1g-dev`), `xxd` (`vim-common` / `xxd`), and CUDA 12 Toolkit (`nvcc`).

```bash
# Multi-architecture fat binary (sm_80, sm_86, sm_89, sm_90 + PTX)
ARCH=multi bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda
./STAR_gpu --version

# Build a self-contained tarball with libcudart bundled (keeps ARCH=multi):
SKIP_BUILD=1 bash backend/cuda_hip/scripts/package_star_gpu.sh
```

Single-architecture builds (faster compile, smaller binary):

```bash
ARCH=sm_86 bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda   # RTX 30 series
ARCH=sm_90 bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda   # H100
# Or custom CUDA_HOME / ARCH:
CUDA_HOME=/usr/local/cuda ARCH=sm_80 bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda
```

### 1B. Manual build commands

```bash
R="$PWD"
mkdir -p build_cuda

# Pick ONE set of nvcc architecture flags:
# (a) Multi-arch (sm_80/86/89/90 + PTX):
NVCC_ARCH="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_80,code=compute_80 -gencode arch=compute_90,code=compute_90"
# (b) Single-arch example (RTX 4090):
# NVCC_ARCH="-arch=sm_89"

nvcc -O3 -std=c++17 $NVCC_ARCH -Xcompiler -fPIC -DGPUBIO_ENABLE_CUDA=1 \
  -I"$R/backend/cuda_hip/include" -I"$R/backend/cuda_hip/kernels" \
  -c "$R/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$R/build_cuda/cuda_hip_align_backend.o"
ar rcs "$R/build_cuda/libgpubio_cuda_hip_backend.a" "$R/build_cuda/cuda_hip_align_backend.o"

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

**Note on CPU portability**: The CUDA bundle targets portable `AVX2 + FMA` (not AVX-512). Do not use `-march=native` if you plan to run the binary on different x86-64 hosts than the build machine.

---

## 2. AMD GPUs — ROCm / HIP builds

### Supported GPU architecture reference (`--offload-arch`)

| GPU family | Example GPUs | ROCm `gfx` target |
| :--- | :--- | :--- |
| RDNA3 flagship | RX 7900 XTX, RX 7900 XT, RX 7900 GRE | `gfx1100` |
| RDNA3 high-end | RX 7800 XT, RX 7700 XT | `gfx1101` |
| RDNA3 mainstream | RX 7600 / 7600 XT (some variants), Navi 32 | `gfx1102` |
| RDNA3 compact / mobile | RX 7700S / 7800M family, Phoenix APUs | `gfx1103` |
| RDNA4 high-end | RX 9070 XT, RX 9070 | `gfx1200` |
| RDNA4 mainstream | RX 9060 XT, RX 9060 | `gfx1201` |

Note: A HIP binary compiled only for `gfx1100` will **crash or fail** on `gfx1101` / `gfx120x` cards (device ISA mismatch). Either compile for the specific target card or build a **multi-arch fat binary** as shown below.

### 2A. Multi-architecture HIP build (fat binary)

Prerequisites: ROCm 7.2 (`hipcc`, `libamdhip64`), `build-essential`, `zlib` headers, `xxd`.

```bash
R="$PWD"
mkdir -p build_hip

# Multi-arch fat binary covering RDNA3 (gfx1100/1101/1102/1103) and RDNA4 (gfx1200/1201):
hipcc -x hip -O3 -fPIC -std=c++17 \
  --offload-arch=gfx1100,gfx1101,gfx1102,gfx1103,gfx1200,gfx1201 \
  -D__HIP_PLATFORM_AMD__=1 -DGPUBIO_USE_HIP=1 \
  -I"$R/backend/cuda_hip/include" -I"$R/backend/cuda_hip/kernels" \
  -c "$R/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$R/build_hip/cuda_hip_align_backend.o"
ar rcs "$R/build_hip/libgpubio_hip_backend.a" "$R/build_hip/cuda_hip_align_backend.o"
```

(If your `hipcc` version rejects comma-separated `--offload-arch`, pass repeated flags: `--offload-arch=gfx1100 --offload-arch=gfx1101 --offload-arch=gfx1102 --offload-arch=gfx1103 --offload-arch=gfx1200 --offload-arch=gfx1201`.)

For a **single architecture**, pass just one target (e.g. `--offload-arch=gfx1100` for RX 7900 XTX or `--offload-arch=gfx1101` for RX 7800 XT).

Then link STAR (uses generic `AVX2 + FMA` CPU code so it runs on any modern x86-64 CPU):

```bash
cd "$R/star_gpu/source"
make -j"$(nproc)" \
  CXXFLAGS_SIMD="-fopenmp" \
  CXXFLAGSextra="-O3 -mavx2 -mfma -std=c++17 -fopenmp -DGPUBIO_USE_HIP=1 -I$R/backend/cuda_hip/include -I$R/backend/cuda_hip/star_bridge" \
  LDFLAGSextra="$R/build_hip/libgpubio_hip_backend.a -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl -fopenmp" \
  BUILD_PLACE="STAR_hip" \
  GIT_BRANCH_COMMIT_DIFF="-D'GIT_BRANCH_COMMIT_DIFF=\"STAR_hip\"'" \
  STAR

./STAR --version
```

The resulting binary needs the host AMD kernel driver (`/dev/kfd`) and ROCm userspace libraries (`libamdhip64`, `libhsa-runtime64`, etc.). It runs on any target ISA included in the fat binary.

Note on pre-generated sources: if `parametersDefault.xxd` is not yet present, `make` generates it with `xxd -i parametersDefault`. In the distributed source bundle `StarMetalPipeline.cpp` includes the bridge header via a repo-relative path (`../../backend/cuda_hip/star_bridge/metal_align_backend.hpp`), so it compiles in place without extra `-I` flags.

### 2B. `--fast` option availability

`--fast` (`Yes`/`No`, default `No`) is built into **Linux CUDA and Linux HIP** binaries from this repository and the latest Release source bundle. Default (`No`) preserves strict 0-DIFF with upstream STAR 2.7.11b; `Yes` allows multimapper tie / primary-secondary label differences for additional speed on fast-path eligible reads (measured ~4.2× on human L2 and ~5.0× on heavy chimeric L3 on RTX 4090 D, with 0 coordinate differences on L2 and ~2 ppm on L3). macOS Metal prebuilt bundles currently do not expose `--fast`.

---

## 3. Apple Silicon (ARM Mac) — Metal builds

All Apple Silicon Macs (M1, M2, M3, M4 series) use the **`arm64`** machine architecture. To ensure the binary runs on **older macOS versions too**, always pass an explicit deployment target such as **macOS 12.0** (`-mmacosx-version-min=12.0`) — otherwise the linker records your build Mac's macOS version as the minimum required OS, preventing users on macOS 13–15 from launching it.

Prerequisites:
- Xcode Command Line Tools (`xcode-select --install`)
- Homebrew: `cmake` and `libomp` (`brew install cmake libomp`)
- Source layout from section 0, **plus replacing `StarMetalPipeline.cpp` with the Metal host pipeline**:

```bash
R="$PWD"
cp "$R/metal_host/StarMetalPipeline.cpp" "$R/star_gpu/source/StarMetalPipeline.cpp"
STAR_SRC="$R/star_gpu/source"
export MACOSX_DEPLOYMENT_TARGET=12.0
```

1. Build the Metal backend static library (embeds Metal shader source; no external `.metal` file needed at runtime):

```bash
cmake -S "$R/mac_metal" -B "$R/build_mac" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=12.0 -DCMAKE_CXX_FLAGS="-mmacosx-version-min=12.0" \
  -DSTAR_SRC_DIR="$STAR_SRC" -DSTAR_CORE_LIB="$R/build_mac/libstar_core.a"
cmake --build "$R/build_mac" --target gpubio_metal_backend -j10
```

2. Build STAR using the OpenMP clang wrapper included in `mac_metal/scripts/star_clangxx.sh`:

```bash
# Wrapper that forces macOS 12.0 deployment target on compile and link lines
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

3. Optional self-contained bundle notes:
- If linking Homebrew's `libomp`, bundle it next to the binary (`lib/libomp.dylib`) and add rpath `@executable_path/../lib` using `install_name_tool`. Note that Homebrew bottles of `libomp` may declare a recent minimum macOS version in their `LC_BUILD_VERSION` — either build `libomp` from LLVM source with `-DCMAKE_OSX_DEPLOYMENT_TARGET=12.0`, or adjust its load-command minimum with `vtool` and re-sign (`codesign -s - -f`).
- After modifying any binary or `.dylib` with `install_name_tool`/`vtool` on Apple Silicon, re-sign it ad-hoc (`codesign --force --sign - <file>`).
- Metal acceleration covers bulk RNA-seq and STARsolo (`CB_UMI_Simple` with a separate barcode read) on dense `SAsparseD=1` indexes. Sparse-SA (`SAsparseD >= 2`) indexes automatically use the exact CPU path.

---

## 4. Verifying a build

- Architecture check (CUDA): `/usr/local/cuda/bin/cuobjdump --list-elf ./STAR` and `--list-ptx ./STAR`.
- OS / deployment check (macOS): `vtool -show-build ./STAR` and `otool -L ./STAR`.
- Quick parity check against upstream STAR 2.7.11b on the same index and arguments (`--useMetal No` forces exact CPU mode).
