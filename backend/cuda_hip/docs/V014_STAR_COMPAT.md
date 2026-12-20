# v0.1.4 STAR CLI compatibility audit (2026-12-20)

## Scope

- Base: frozen v0.1.3 (`v0.1.3-cuda-hip-stable-4.1x-gemx90-freeze`, docs `bdfc14d`, code `4143f13`).
- Added: gate2 (`n_um1 <= 2`, branch `exp/gemx-gate2` `f128fee`), and STAR-compatible default activation.
- Branch: `release/v0.1.4-starcompat`; production tag `v0.1.3-...-freeze` unchanged.
- Rules: no new feature work, strict 0-DIFF, same STAR 2.7.11b version string.

## CLI / parameter compatibility

- Upstream STAR 2.7.11b exposes 205 parameters; this build exposes all 205, plus the single additive optional flag `useMetal` (already present in the GPU port).
- `--useMetal` default changed **No -> Yes**: an unchanged upstream STAR command runs the GPU path automatically. `--useMetal No` remains as the CPU escape hatch. Explicit `--useMetal Yes` remains accepted for backward compatibility.
- No `GPUBIO_*` environment variable is required for normal runs. `GPUBIO_CUDA_TIER` (optional, default Auto), `GPUBIO_SKIP_FREEGEN` etc. remain tuning/diagnostic only.
- `--version` remains `2.7.11b`.
- All upstream parameter names/order/defaults preserved, except the internal automatic BAM-sort tuning noted below.

## Verification matrix (all PASS, 0-DIFF vs `STAR_cpu`)

19 valid cases; every case compared outputs CPU vs GPU with identical STAR arguments (GPU invoked **without** `--useMetal` and **without** any `GPUBIO_*` env).

- 32MB 500K PE150 (12 cases): `--outSAMtype None / SAM / BAM Unsorted / BAM SortedByCoordinate`; `--outSAMattributes NH HI AS nM NM MD --outSAMunmapped Within`; `--quantMode TranscriptomeSAM`; `--twopassMode Basic`; `--outFilterMultimapNmax 5 --alignIntronMax 50000 --outFilterMismatchNmax 5`; `--winBinNbits 15 --winAnchorDistNbins 4 --seedSearchStartLmax 50`; `--chimSegmentMin 0 --peOverlapNbasesMin 0`; `--runThreadN 1`; `--readFilesCommand -` raw input.
- STARsolo 500k (4 cases): baseline with 3M whitelist; `--soloCBwhitelist None`; `--soloFeatures Gene GeneFull`; `--soloCellFilter EmptyDrops_CR`. Compared Solo.out/SJ/Log.
- PRJNA182344 500k PE101 clinical (3 cases): baseline clinical flags; modified filter thresholds; chimeric+peOverlap disabled. SJ/GeneCounts/Log compared; BAM L2 PASS.
- BAM L2 PASS for all BAM outputs (Unsorted/SortedByCoordinate/TranscriptomeSAM); SAM body/SJ/GeneCounts/Chimeric/Log compared for every applicable case.
- All cases ran GPU path (`[Metal] Completed` present); no GPU->CPU fallback observed in the matrix.

Artifacts: `/path/to/scratch/paramcompat/v014_matrix/`, `v014_matrix_extra/`, logs `/path/to/scratch/param_matrix_v014.log`, `..._extra.log`.

## Full-dataset regression with new binary (default GPU, no `--useMetal`, no env)

- GEM-X Melanoma full 746,942,959 reads (gate2 + derived top100k whitelist): mapping stats / `SJ.out.tab` / `Solo.out` **0-DIFF** vs prior gate2 reference; fast hits `252,467,639` (33.8%); wall 774s under heavy external host load (unrelated arriba/node jobs); clean reference for the same config is 494.2s.
- Full 3B 300,706,166 reads (3M whitelist): mapping stats / `SJ.out.tab` / `Solo.out` **0-DIFF** vs prior production reference; fast hits `179,513,944`; wall 481s under the same external load; clean reference is 334.65s.
- Run outputs: `/path/to/scratch/melanoma_10x/runs/v014_gate2_wl100k/`, `/path/to/scratch/realdata_validation/v014_full3b/`.

## Known differences / caveats (not correctness failures)

1. **Internal automatic BAM sort tuning** (pre-existing GPU-port tuning, not a CLI parameter change):
   - When `--outBAMsortingThreadN` is default (0): actual auto threads are `min(8, runThreadN)` vs upstream `min(6, runThreadN)`.
   - When GPU active: auto `outBAMcoordNbins` is raised to `max(threads*16, 256)` (upstream `max(threads*3, outBAMsortingBinsN)`; default `outBAMsortingBinsN=50`). This was an earlier BAM-sort throughput tuning.
   - Output BAMs are verified by canonical BAM L2 (0-DIFF); byte-level order/header is not guaranteed identical. If strict equality of effective automatic BAM bin/thread values is required, this needs a separate decision (would remove the 256-bin BAM-sort optimization).
2. **STARsolo non-default modes**: `--soloFeatures Gene GeneFull` and `--soloCellFilter EmptyDrops_CR` are 0-DIFF but not faster on GPU than CPU in the 500k matrix (GeneFull ~90s both; EmptyDrops CR ~125s CPU vs ~170s GPU). Default `--soloFeatures Gene` still gives the documented speedup.
3. Derived top100k whitelist is a benchmark dataset choice, **not** bundled/defaulted. Users must pass `--soloCBwhitelist` exactly as with upstream STAR. Official GEM-X whitelist remains unavailable.
4. Performance measurements in this run were affected by external host load; use clean reference timings for GEM-X (gate2+top100k 494.2s) and 3B (334.65s).
