# STARsolo (`CB_UMI_Simple`) GPU bring-up — status, branches & measurements

- **Date**: 2026-12-16
- **Base**: tag `v0.1.0-cuda-hip-0diff-solo` (upstream commit `c5d6e9b`)
- **Safe working branch**: `feat/starsolo-gpu`
- **Experimental branch (NOT for merge)**: `exp/se-primary-certifier`

## 1. Commits on `feat/starsolo-gpu`

| Commit | Summary |
|---|---|
| `de73e19` | `feat(starsolo)`: run `CB_UMI_Simple` through the GPU pipeline |
| `a6d42b8` | `fix(gpu)`: rescue-kernel window span `600000 -> 655360` |
| `27d8766` | `test(starsolo)`: 500k GPU parity regression script |
| `f70bd98` | `perf(se)`: route primary SE `fp=14` outside-window reads into the 32-lane rescue kernel |
| `e5598cd` | `perf(se)`: raise `fp=13` rescue seed-hit limit for SE to 24576 (matches `fp=14`) |

### What is enabled

- `StarMetalPipeline::canRun()` allows only `CB_UMI_Simple` with `readNmates==1 && readNends==2`
  (single-end genome mate + separate R1 barcode read). Other solo types stay on CPU.
- `PingPongSlot` raw slabs are allocated with `P.readNends`; R1 is exposed to
  `SoloReadBarcode::getCBandUMI()` via `Read0[1]/Qual0[1]`; `readLengthOriginal[1]` is set;
  `needReadDataForOutput` is true for solo so `--outSAMtype None` still binds reads.
- R1 preprocessing mirrors CPU `readLoad/oneRead` (null termination, `outQSconversionAdd`,
  RNA `qualHist` for `Q30 Bases in RNA read`).
- Rescue kernel window bound `600000 -> 655360` (GRCh38 default CPU window span). Fixes a real
  parity miss: `SRR31868843.483785` (612 kb novel intron) was mis-certified as `7S143M`; it now
  falls back and maps to `31M612035N119M`.
- Primary SE reads with `fp=14` enter the rescue kernel, and `fp=13` SE reads may carry up to
  24576 seed hits into rescue. Both changes are exact-path only (no new alignment heuristics).
- Scripts: `scripts/build_star_gpu.sh` (reproducible patcher+build, mirrors `lan_rebuild_and_test.sh`
  flags), `scripts/solo500k_check.sh` (500k solo parity regression).
- Env-gated diagnostics: `GPUBIO_TRACE_READ=<read-name-substring>` prints per-read GPU summary
  / emitted transcript; `GPUBIO_DIAG_FAST=1` prints rejection buckets.

## 2. Verification — safe branch

500k STARsolo (`/path/to/scratch/tmp_diag_solo`, 16T, `--outSAMtype None`):

- `Solo.out/Gene/{Summary.csv, raw/*, filtered/*, Features.stats}`, `Barcodes.stats`,
  `UMIperCellSorted.txt`, `SJ.out.tab`, `Log.final.out`: **all byte-identical to vanilla STAR_cpu**.
- Tier-2/3 hits **310,874 / 500,000 (62.17%)** vs pre-rescue 303,683 (60.74%).
- `nvcc` ptxas: **0 bytes spill stores / loads**.

Bulk regressions after the SE rescue changes:

- 32MB 2M: `SJ` / `GeneCounts` / `Chimeric` identical; Tier hits **1,821,796**.
- PRJNA182344 500k PE101 (`SRR628584`): `SJ` / `GeneCounts` / `Log.final` identical; Tier hits **249,928**.

Full 3B reads `SRR31868843` (`runs/full_solo_gpu_se3`, 16T, `zcat`, `--outSAMtype None`):

- Wall **389.934 s (6m30s)** vs archived vanilla CPU **1366.82 s** → **3.50×**
  (old CPU-fallback "ours" was 1283.76 s).
- Metal tier hits **187,056,386 / 300,706,166 (62.21%)**; kernel time 126.4 s;
  phase: `mapRun=345.2s`, Solo counting **40.3 s**.
- Parity vs archived CPU is **identical to the pre-rescue GPU baseline**:
  unique mapped `270,021,607` (+32), multi mapped `11,408,393` (-32),
  splices total +29 / annotated +13 / GT-AG +29, Summary `Unique Reads in Cells` +7 /
  `UMIs in Cells` +4, `SJ.out.tab` 35 differing lines. These residuals are **pre-existing**
  (present with `a6d42b8` before the SE rescue work); rescue changes introduced none.
- No raw CPU `Solo.out` matrix was archived for the 3B run (only Summary/SJ/Log), so a strict
  full raw-matrix 0-DIFF proof still needs a CPU full rerun (~23 min).

## 3. Experimental branch: primary SE multi-window certifier

`exp/se-primary-certifier` (commits `2b233ba` + experiment commit) wires the existing
`star_mmp_certify_se_multimap_warp_kernel` into primary SE batches (it was previously used only
for peOverlap-merged SE reads), adds a `cert_flags` bit3 mode, and suppresses spliced unique
winners / unconsumed `fast_ok=5` outputs while measuring.

- 500k solo: Tier hits **338,083 (67.62%)**, 500k Solo/SJ/Log parity PASS.
- Full 3B: **377.834 s (3.62×)**, Tier hits **202,942,594 (67.48%)**.
- Full parity vs CPU **regresses**: unique `270,022,175` (+600), multi `11,408,002` (-423),
  unmapped-too-short `18,658,159` (-177), `SJ.out.tab` 101 differing lines; Summary
  `Unique Reads in Cells` -1 / `UMIs in Cells` +4.
- 10M-read subset differential (CPU vs GPU SAM, `runs/sub10m/`): 20 reads change NH (unique vs multi)
  and 6 reads appear only in GPU output (CPU unmapped); 92 primary tuples differ in total.
  Many GPU-only/better alignments are **reference-validated real alignments CPU STAR does not
  report** (e.g. `SRR31868843.4140611`: GPU `chr9:22999581 150M AS142/NM3` vs CPU best `AS124`;
  reference check confirms 3 mismatches). Others are reads where CPU finds a second/low-score
  locus that the SE certifier does not keep.
- Conclusion: the SE multi-window certifier finds extra true loci beyond CPU STAR's seed/window
  heuristics; it is not parity-safe for strict STAR 2.7.11b output. Do not merge until candidate
  generation is gated to CPU-compatible seeds/windows (or the acceptance criterion for Solo
  is relaxed).

## 4. Useful commands

```bash
# rebuild current branch from *.orig snapshots (CUDA backend + STAR)
bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda --output STAR_cuda_solo_safe

# 500k STARsolo parity regression (vs archived vanilla CPU)
bash backend/cuda_hip/scripts/solo500k_check.sh /path/to/STAR_gpu/STAR_cuda_solo_safe mytag

# full 3B (data already cached on NVMe); use GPUBIO_DIAG_FAST=1 for fast-path buckets
GPUBIO_CUDA_TIER=full ./STAR_cuda_solo_safe --runThreadN 16 --genomeDir grch38/idx \
  --readFilesIn /path/to/scratch/bench_solo_SRR31868843/fq/SRR31868843_2.fastq.gz \
                /path/to/scratch/bench_solo_SRR31868843/fq/SRR31868843_1.fastq.gz \
  --readFilesCommand zcat --soloType CB_UMI_Simple --soloCBlen 16 --soloUMIlen 12 \
  --soloBarcodeReadLength 0 --soloCBwhitelist /path/to/um_scrna/ref/3M-february-2018.txt \
  --outSAMtype None --useMetal Yes --outFileNamePrefix runs/full_solo_gpu_se3/
```

Run artifacts: `runs/full_solo_gpu1` (pre-rescue baseline, w/ telemetry),
`runs/full_solo_gpu_se3` (safe branch full), `runs/full_solo_gpu_se5`/`se6` (experimental full),
`runs/sub10m/` (10M differential CPU/GPU SAM), `runs/solo500k/` (per-iteration diagnostics).

## 5. Open follow-ups

1. Pre-existing full-3B GPU/CPU parity residuals (32 unique flips, 35 SJ lines, Summary +7/+4).
   These come from the GPU's broader alignment/seed search vs CPU STAR; same class as the
   experimental SE certifier differences, but much smaller. A full CPU raw rerun + per-read
   differential is needed for strict 0-DIFF certification.
2. Optional parity-safe variant of the primary SE certifier (filter seeds/windows to CPU-legal
   candidates) — see `exp/se-primary-certifier` and `runs/sub10m/flip_names.txt`.
3. Remaining SE hit-rate work: rescue reject codes 20/21/22 and no-anchor reads; consumer-side
   cost (`fb_pe_stitch`, RNA `qualHist`, I/O) is now the dominant wall-time component.
4. AMD HIP revalidation of the post-`c5d6e9b` changes.
