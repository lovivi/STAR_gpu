# STAR_gpu backend (CUDA / AMD ROCm HIP)

Backend source, STAR 2.7.11b integration patchers, build scripts, and validation reports for [`STAR_gpu`](../../README.md).

## Architecture

- **`include/cuda_hip_compat.cuh`**: unified CUDA / HIP portability layer (`GPUBIO_USE_HIP=ON` for AMD).
- **`include/star_mmp_ops_gpu.cuh`**: device/host seed operators and exact Tier-2/3 certifiers (contig, SJDB, novel-splice, multimap).
- **`kernels/star_mmp_kernels.cuh`**: 12-mer coalesced seed search, merged-read search, warp certifiers, and compact D2H kernels.
- **`src/cuda_hip_align_backend.cu`**: 4-slot pinned async pipeline, contiguous VRAM index slab, and adaptive memory tiers:
  - **Tier 1 `FullResident`**: `G + SAi + SA + 512 MiB workspace <= free VRAM`
  - **Tier 2A `HybridPagedSA`**: `G + SAi + prefix(SA)` in VRAM, remaining SA in pinned host memory
  - **Tier 2B `ZeroCopyMappedSA`**: `G + SAi` in VRAM, 100% SA in pinned host memory
- **`star_bridge/`**: idempotent source patchers applied to `star_gpu/source/*.orig*` snapshots:
  - `apply_p2_e2e_opts.py` / `apply_stitch_opts.py`: zero-bubble pipeline, native parallel `.gz` reader, AVX2/BAMsort/GeneCounts host optimizations, and exact CPU fallback guards.
  - `apply_x86_avx2_seqfuns.py`, `apply_solo_perf.py`, `apply_solo_diag.py`
  - `apply_starcompat.py`: STAR CLI compatibility (`useMetal` default `Yes`, `--gpuDevice` pre-warmup GPU selection, `--help`/`--version` branding, upstream BAM-sort defaults, AVX2 preflight, and CPU-fallback diagnostics).

## Build

### NVIDIA CUDA

```bash
bash backend/cuda_hip/scripts/build_star_gpu.sh                 # -> ./STAR_gpu, STAR -> STAR_gpu
bash backend/cuda_hip/scripts/package_star_gpu.sh               # -> dist/STAR_gpu-0.1.6-linux-x86_64-cuda.tar.gz
```

### AMD ROCm / HIP (example: gfx1100)

```bash
hipcc -x hip -O3 -fPIC -std=c++17 --offload-arch=gfx1100 \
  -D__HIP_PLATFORM_AMD__=1 -DGPUBIO_USE_HIP=1 \
  -Ibackend/cuda_hip/include -Ibackend/cuda_hip/kernels \
  -c backend/cuda_hip/src/cuda_hip_align_backend.cu \
  -o build_hip/cuda_hip_align_backend.o
ar rcs build_hip/libgpubio_hip_backend.a build_hip/cuda_hip_align_backend.o

cd star_gpu/source
sed -i 's|/path/to/STAR_gpu/backend/cuda_hip|'"$PWD"'/../../backend/cuda_hip|g' StarMetalPipeline.cpp
rm -f StarMetalPipeline.o STAR
make -j"$(nproc)" \
  CXXFLAGSextra="-O3 -march=native -I$OLDPWD/include -I$OLDPWD/star_bridge -std=c++17" \
  LDFLAGSextra="$OLDPWD/../../build_hip/libgpubio_hip_backend.a -L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl -fopenmp" \
  STAR
cp STAR ../../STAR_gpu
```

## Runtime notes

- GPU is on by default (`--useMetal Yes`); pass `--useMetal No` for pure CPU.
- Select a GPU with `--gpuDevice N` or `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`.
- Optional memory-tier override for testing: `GPUBIO_CUDA_TIER=full|hybrid50|hybrid25|mapped`.
- All 407 upstream STAR 2.7.11b parameters are preserved; `useMetal` and `gpuDevice` are the only additive parameters (409 total).

## Reports

- [Mac port & 8-dataset 0-DIFF report](docs/MAC_PORT_20261221.md)
- [AMD HIP RX 7900 XTX verification](docs/AMD_HIP_V015_20261221.md)
- [v0.1.4 CLI compatibility audit](docs/V014_STAR_COMPAT.md)
- [Backend verification report](VERIFICATION_REPORT_CUDA_HIP.md)

## License

`MITNC-1.0` (`LicenseRef-MITNC-1.0`) — see [../LICENSE](../LICENSE) and [../LICENSES/](../LICENSES/) for upstream STAR and htslib MIT notices.
