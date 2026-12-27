# STAR_gpu backend (CUDA and HIP)

CUDA/AMD HIP GPU kernels and STAR 2.7.11b integration code for [STAR_gpu](../../README.md).

## Layout

- `include/cuda_hip_compat.cuh`: thin portability macros mapping CUDA APIs to HIP (or the reverse).
- `include/star_mmp_ops_gpu.cuh`: seed-search operators, `SeedPiece`/`ReadSeedSummary` layouts, and exact seed certifiers.
- `kernels/star_mmp_kernels.cuh`: seed search kernels, merged-pair search, and certification kernels.
- `src/cuda_hip_align_backend.cu`: async slot pipeline, VRAM index loading, and memory tiers:
  - `FullResident`: whole index in VRAM (`G + SAi + SA` plus at least 2 GiB workspace reserve fits in free VRAM).
  - `HybridPagedSA`: part of SA in VRAM and the rest in pinned host memory.
  - `ZeroCopyMappedSA`: SA read from pinned host memory.
- `star_bridge/apply_*.py`: idempotent patchers that generate `star_gpu/source` from upstream STAR 2.7.11b (`*.orig` snapshots). `apply_starcompat.py` adds CLI options (`useMetal`, `gpuDevice`, `fast`) and the exact CPU fallback guards.

## Build

From a repository root that already has `star_gpu/source` unpacked (see `BUILDING.md`):

```bash
# CUDA (honors CUDA_HOME and ARCH, default ARCH=sm_89; use ARCH=multi for multi-arch)
ARCH=multi bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda
```

For HIP compilation flags and packaging steps, see [BUILDING.md](../../BUILDING.md).

## Runtime options

- GPU is on by default. Pass `--useMetal No` to run pure CPU.
- `--gpuDevice N` selects a specific card; `--gpuDevice -1` is the default.
- `--fast Yes` (Linux only) enables extra GPU fast paths and skips a redundant zero-window CPU re-stitch pass. Default is `No`.
- For testing memory tiers manually, `GPUBIO_CUDA_TIER` accepts `full`, `hybrid50`, `hybrid25`, or `mapped`.

## Reports

- [Benchmark and validation summary](docs/BENCHMARK_SUMMARY.md)
- [HIP verification on RX 7900 XTX](docs/AMD_HIP_V015_20261221.md)

## License

`MITNC-1.0` (`LicenseRef-MITNC-1.0`), see [LICENSE](../../LICENSE). Upstream STAR and htslib remain under MIT ([LICENSES/](../../LICENSES/)).
