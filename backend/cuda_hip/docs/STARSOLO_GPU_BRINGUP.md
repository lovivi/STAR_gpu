# STARsolo (`CB_UMI_Simple`) GPU bring-up — status, parity fixes & measurements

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
| `100a9bc` | `test(parity)`: per-read CPU/GPU mapping-signature dump + helpers |
| `0f9cdfd` | `fix(parity)`: unify window bounds; route non-exact SE spliced fast paths to CPU |
| `8dadb7a` | `fix(parity)`: do not dominance-prune fewer-exon stitch prefixes (P1-4, full 3B 0-DIFF) |
| `86dfc76` | `perf(solo)`: parallelize Gene input ingestion + per-CB UMI collapse (P0-3; quants 41.3s→8.75s) |
| `75aabb9` | `diag(solo)`: fallback n_a×fast_pad and outcome-class diagnostics (P0-1) |
| `0b199b1` | `fix(rescue)`: dedup Phase 2b outside-window diagonals (false fp21) |
| `67c560e` | `perf(rescue)`: raise unique outside-window capacity 64→128 (fp20; full hits +591k) |
| `2c46b6c` | `fix(parity)`: small-genome safe mode — TAIR10 PE100 CPU stitch opts + GPU fast certifiers gated |
| `b6d836c` | `fix(parity)`: scope safe mode to short-read small non-chimeric runs (restores 32MB bulk fast paths) |
| `8ffb564` | `perf(stitch)`: cache A/B env toggles outside per-window hot path (bulk/500k speed recovery) |

### What is enabled / changed

- `StarMetalPipeline::canRun()` allows only `CB_UMI_Simple` with `readNmates==1 && readNends==2`
  (single-end genome mate + separate R1 barcode read). Other solo types stay on CPU.
- `PingPongSlot` raw slabs are allocated with `P.readNends`; R1 is exposed to
  `SoloReadBarcode::getCBandUMI()` via `Read0[1]/Qual0[1]`; `readLengthOriginal[1]` is set;
  `needReadDataForOutput` is true for solo so `--outSAMtype None` still binds reads.
- R1 preprocessing mirrors CPU `readLoad/oneRead` (null termination, `outQSconversionAdd`,
  RNA `qualHist` for `Q30 Bases in RNA read`).
- **Window span**: all GPU window bounds / host defaults are unified to the CPU effective
  default `(winAnchorDistNbins+1)<<winBinNbits = 655360` (primary, rescue, multimap paths and
  `align_intron_max` / `align_mates_gap_max` defaults). This fixed 6 of the full-3B parity reads
  whose alternative intron was 500–655 kb. Bulk outputs were unchanged by this fix.
- **SE spliced fast paths gated for primary STARsolo** (`cert_flags` bit3 =
  `pSolo.type != 0 && readNmates == 1`): the primary `fast_ok=2/4` unique paths and the rescue
  kernel's SE spliced-unique path accept a spliced alignment without accounting for contiguous
  or shifted-splice alternatives that CPU STAR reports. Those paths now return to the exact CPU
  fallback for primary SE. PE and peOverlap-merged SE paths are unchanged.
  (This is the parity fix `0f9cdfd`; see section 3 for the read-level evidence.)
- Kept safe SE hit-rate improvements (`f70bd98`, `e5598cd`): SE `fp=13`/`fp=14` reads with
  outside-window evidence enter the rescue kernel with a 24576 seed-hit budget, and SE rescued
  contiguous (`fast_ok=1`) reads still use the fast path. On full 3B this contributes about
  +4.1M contiguous Tier hits over the pre-rescue baseline while preserving parity.
- Scripts: `scripts/build_star_gpu.sh` (reproducible patcher+build; `--parity-dump` option),
  `scripts/solo500k_check.sh` (500k solo parity regression).
- Diagnostics: `GPUBIO_TRACE_READ=<substring>` per-read fast-path summary;
  `GPUBIO_DIAG_FAST=1` rejection buckets; optional parity dump (section 4).

## 2. Verification — current safe branch

500k STARsolo (`/path/to/scratch/tmp_diag_solo`, 16T, `--outSAMtype None`):

- `Solo.out/Gene/{Summary.csv, raw/*, filtered/*, Features.stats}`, `Barcodes.stats`,
  `UMIperCellSorted.txt`, `SJ.out.tab`, `Log.final.out`: **all byte-identical to vanilla STAR_cpu**.
- Tier-2/3 hits **278,399 / 500,000 (55.68%)** after parity gating. Before gating, unsafe
  spliced fast paths raised this to 310,874 but failed full-3B parity; see section 3.
- `nvcc` ptxas: **0 bytes spill stores / loads**.

Bulk regressions:

- 32MB 2M: `SJ` / `GeneCounts` / `Chimeric` identical; Tier hits **1,820,964**.
- PRJNA182344 500k PE101 (`SRR628584`): `SJ` / `GeneCounts` / `Log.final` identical;
  Tier hits **249,929**.

Full 3B reads `SRR31868843` (16T, `zcat`, `--outSAMtype None`):

- **Latest validated build (P0-3 + rescue dedup + cap128, `67c560e`)**: `runs/full_solo_gpu_cap128`
  (`STAR_cuda_solo_cap128`, no parity dump): wall **370.887 s (6m11s)** →
  **3.69× vs archived CPU 1366.82 s / 3.89× vs fresh CPU 1440.94 s**;
  `PhaseTimer mapRun=356.823s, quants=8.690s`; GPU_SM avg 35.08%, VRAM max 32.4 GiB;
  Tier hits **167,753,737 / 300,706,166 (55.79%)**. Full 3B strict 0-DIFF verified.
- **P0-3 build (pre-dedup/cap128, `86dfc76`)**: `runs/full_solo_gpu_perf2`
  (`STAR_cuda_solo_perf2`, no parity dump):
  wall **371.972 s (6m12s)** → **3.67× vs archived vanilla CPU 1366.82 s**
  (vs the fresh vanilla CPU validation run `runs/full_cpu_vanilla` 1440.94 s: **3.87×**);
  `PhaseTimer`: `mapRun=358.3s`, `quants=8.751s`; GPU_SM avg 35.22%, VRAM max 32.4 GiB.
- Tier-2/3 hits **167,130,183 / 300,706,166 (55.58%)**, all contiguous (`contig=167,130,183`,
  `sjdb=0`, `novel=0`) after the spliced-path gates (unchanged by P0-3).
- **Strict 0-DIFF vs vanilla STAR_cpu** (perf2 check after P0-3, and earlier `8dadb7a` check):
  all `Solo.out/Gene` files (Summary, raw/filtered barcodes, features and matrices,
  Features.stats), `Barcodes.stats`, `UMIperCellSorted.txt` and `SJ.out.tab` are byte-identical
  to `runs/full_cpu_vanilla`; `Log.final.out` mapping metrics are identical (only runtime
  timestamp / mapping-speed lines differ). The fresh full vanilla-CPU raw run
  (`runs/full_cpu_vanilla`, wall 1440.94 s) is the direct raw-matrix baseline.
- **P0-3 Solo counting parallelization** (`86dfc76`, reproducible via
  `backend/cuda_hip/star_bridge/apply_solo_perf.py`): `quants` **41.267 s → 8.751 s**
  (`inputRecords` temp-file ingest 26s → ~3s via 16-thread parse + exact thread-order CB scatter;
  per-CB 1MM_All UMI collapse 11s → ~1s). Whole-run wall improves **404.295 → 371.972 s**
  (32.3 s), and the old single-thread path remains available via `GPUBIO_SOLO_SERIAL=1` /
  `GPUBIO_SOLO_COLLAPSE_SERIAL=1`. The fast paths are enabled only for the default
  CB_UMI_Simple Gene-family setup (no readInfo/readStats/readIndex, no multiMap, no
  MultiGeneUMI filtering, 1MM_All only); all other configurations use the original code.
- **Pre-P0-3 baseline** (kept for comparison): `runs/full_solo_gpu_final2`
  (`STAR_cuda_solo_final2`) wall 404.295 s, quants 41.267 s, **3.38×** vs archived CPU.
- **P0-1 dedup build** (`STAR_cuda_solo_dedup1`, commit `0b199b1`): full 3B
  `runs/full_solo_gpu_dedup1` wall 375.894 s (mapRun 362.2s, run variance),
  Tier hits 167,162,834 (+32,651), all outputs still 0-DIFF vs vanilla CPU;
  500k PASS and bulk outputs unchanged.
- The GPU-vs-CPU-path per-read dump comparison (run on the gated build before the dominance fix:
  `runs/full_parity_gpu_fb2` vs `runs/parity/full_cpu.bin`, 300,706,166 reads) has **0
  differences** (0 nTr, 0 unmap, 0 sig); the only remaining CPU-path differences were the 3
  P1-4 reads fixed in `8dadb7a` (section 3).
- **500k solo**: `Solo500k` check PASS with `STAR_cuda_solo_perf2`; bulk regressions (32MB 2M,
  PRJNA500k) outputs unchanged. 32MB `Chimeric.out.junction` raw order differs from CPU as
  before (same file sorted-identical and perf2==final2 sorted; `SJ`/`GeneCounts`/`Log.final`
  unchanged).
- **I/O note**: keep `--readFilesCommand zcat`. A full-3B trial with `--readFilesCommand "pigz -dc"`
  was slower (still mapping after 8m25s vs zcat completing in 6m44s) and was aborted; external
  `pigz -dc` interacts poorly with the pipeline's chunked input reader. Do not switch without
  re-benchmarking.

## 2b. P0-1 fallback diagnostics and rescue dedup (2026-12-16)

500k `GPUBIO_DIAG_FAST=1` cross-tab (pre-dedup) of the expensive CPU fallback:

- `na>512` (57,951 reads, 4,137 ms `pe_ns` thread-time): fp20 15,314/1,891ms,
  fp21 10,940/808ms, fp13 18,479/644ms, fp27 2,498/276ms, fp12 2,466/171ms,
  fp14 4,556/144ms, fp22 3,092/142ms.
- `65<=na<=512` (36,297, 1,514ms): fp13 16,491/506ms, fp21 5,550/305ms,
  fp20 4,961/410ms, fp14 4,546/121ms, fp12 2,715/99ms.
- Source: `star_mmp_rescue_warp_kernel` rejects `fp20` when outside windows
  `nu>=64` / `nu>16 && n_a>4096` (plus overflow), and `fp21` when a window has
  `>=6` diagonals; `fp27/28` when `n_a>24576` skips rescue.

Fallback outcome classes after the dedup fix (`[FastDiagCls]`, 0=uniq_contig,
1=uniq_spliced, 2=uniq_indel, 3=multimap, 5=unmapped):

- `na>512` fp20: c0 11,514/1,371ms, c1 1,448/164ms, c3 2,226/306ms, c5 126/18ms.
- `na>512` fp21: c0 6,918/441ms, c1 847/73ms, c3 2,287/264ms, c5 75/7ms.
- `na>512` fp13: c0 14,440/539ms, c1 3,774/140ms, c3 578/32ms.
- `65<=na<=512` fp20: c0 3,813/311ms, c1 307/25ms, c3 814/70ms;
  fp21: c0 1,769/60ms, c3 3,173/244ms.
- So a large share of the expensive high-na fallback is unique contiguous
  (class c0), especially fp20/fp13/fp14/fp22; fp21 also has a large multimap
  component. This supports a rescue/window-pruning upgrade, not merely raising
  thresholds (naive threshold expansion hits the conservative Kadane bound).

Pi (Gemini 4 Neon) discussion (`runs/parity/pi_neon_p01_response.md`)
identified a real Phase 2b diagonal-dedup bug: Phase 2b only checked new
diagonals against Phase 2a `base_n`, never against diagonals added by earlier
Phase 2b seeds, so repeated hits on one diagonal could inflate `c0>=6` and
trigger a false fp21. Implemented `0b199b1` with sentinel-initialised 5-slot
shared lists + atomicCAS dedup (checking Phase 2a + earlier Phase 2b entries).
Measured: 500k hits 278,399→278,457 (+58), 500k fallback `pe_ns` ~6.97→6.61s;
full 3B hits 167,130,183→167,162,834 (+32,651), all Solo/SJ/Log mapping metrics
still 0-DIFF vs vanilla CPU. Full wall was 375.9s (`mapRun=362.2s` vs perf2
`358.3s`, run variance; not a clean speed claim). Pi's larger recommendation
(exact switching DP for multi-diagonal upper bounds + `nu<=256`/2Mbp bitset,
and CPU `stitchWindowSeeds` safe upper-bound pre-pruning) is a next-step
project, not yet implemented.

Rescue capacity cap128 (`67c560e`): 128 unique outside windows (raw list still
256), keeping Phase 2b dedup and exact bounds unchanged. 500k hits
278,457→279,398 (+941); full 3B hits 167,753,737, wall 370.887s, still strict
0-DIFF. Cap 256 was tested on 500k: only +14 hits over 128 (not used).
Bulk regression with cap128: 32MB 2M SJ/GeneCounts/Log identical, Chimeric sorted
identical; PRJNA500k SJ/GeneCounts/Log identical.

P0-2 I/O measurement (from cap128 MetalTimer): `prodWait=0.132s`,
`prodLoad=168.654s`, `gpuWait=0.378s`, `cpuConsume=353.363s`, `loopTotal=354.160s`.
Input/decompression is not the current bottleneck (producer stays ahead);
keep `zcat`; revisit only after CPU fallback drops below ~170s.

## 2c. Arabidopsis TAIR10 validation (2026-12-17, commits `2c46b6c`, `b6d836c`)

Dataset supplied by the user: `SRR4420293`, 16,473,386 PE100 reads, ENA metadata
actually reports `PRJNA348194` / `GSM2343000` (`col_1`), not PRJEB19974; SRR4420293
read count matches the user's description exactly. Downloaded R1/R2 (md5 checked,
gzip OK) and built the TAIR10 index from Ensembl Plants release-57 genome FASTA +
GTF (`genomeSAindexNbases 12`, `sjdbOverhang 99`), workspace
`/path/to/scratch/tair10_bench`, index `idx/dx_tair10_sjdb99`
(`logs/index_tair10.log`). If the colleague has a different prebuilt
`dx_tair10_sjdb99`, re-run these parity checks against that exact index.

Initial validation exposed two small-genome parity issues not seen on human data:

1. **CPU path**: with TAIR10 PE100 repeats/chloroplast reads, the project CPU stitch
   optimizations (factorized PE path, window reorder/two-pass, fail cache, B&B/cache/
   dominance, etc.) changed alignment selection/order. Vanilla CPU vs our CPU path
   had 15,928 raw differing reads in the per-read dump; after disabling the unsafe
   options for small-genome short reads, the full CPU-safe run is byte-identical
   (`SJ.out.tab`, `ReadsPerGene.out.tab`) and Log mapping metrics identical.
2. **GPU certifiers**: even after CPU safe mode, the GPU primary/multimap/rescue/
   spliced certifiers mis-certified 27 mapped reads on TAIR10 repeats (raw dump diff
   was 87 reads, 27 actually mapped). All GPU fast certifiers are now gated for
   small (<500 Mb) non-chimeric PE100/short-read runs via `seed_params.cert_flags`
   bit4; reads fall back to the exact CPU-safe path. Seed search/pre-resolved SA still
   run on GPU.

Final validation (`STAR_cuda_solo_0diff`, 16T, `GPUBIO_CUDA_TIER=full`, same STAR args):

- **CPU-safe vs vanilla `STAR_cpu`**: `SJ.out.tab` and `ReadsPerGene.out.tab` byte-
  identical; Log mapping metrics identical (`runs/tair_cpu_safe`).
- **GPU (`--useMetal Yes`) vs vanilla CPU**: `SJ.out.tab`, `ReadsPerGene.out.tab`
  byte-identical, Log mapping metrics identical (`runs/tair_gpu_0diff`); per-read
  parity dump (`parity/gpu_0diff.bin` vs `parity/vanilla_cpu.bin`, 16,473,386 slots)
  reports **0 differing reads** (`parity/gpu_0diff_vs_vanilla.diff.tsv`; 1 empty row
  from header/format). Output config tested `--outSAMtype None --quantMode GeneCounts`;
  per-read alignment signature confirms alignment identity, but a separate full SAM/BAM
  binary diff was not run.
- **Wall time (final `8ffb564` cached-env build)**: GPU **47.829 s** vs warm vanilla
  CPU **144.860 s** (**3.03×**); cold first CPU baseline 149.087 s. GPU fast-path
  hit count is necessarily 0 for this safe TAIR mode (`Tier-2/3 hits=0`), but GPU
  seed search + pre-resolved SA and CPU fallback still deliver ~3× over vanilla CPU.
- **Bulk 32MB 2M after refinement + cached-env fix (`8ffb564`)**: the initial
  small-genome gate also caught the synthetic 32MB PE150 chimeric benchmark;
  restricting safe mode to `readLength[0] <= 100` / non-chimeric restored its fast
  paths. Final binary: SJ, GeneCounts, sorted Chimeric **0-DIFF**
  (`runs/final_0diff_32mb`, **2.906 s**; warm CPU 11.922 s = **4.10×**). Caching the
  A/B env toggles out of the per-window stitch hot path improved 32MB 3.469→2.906 s.
- **PRJNA182344 500k PE101 bulk**: SJ/GeneCounts/Log **0-DIFF** with final binary
  (`runs/final_0diff_bulk500k`, **6.075 s**; warm CPU 33.269 s = **5.48×**); 500k
  solo `solo500k_check.sh` PASS (`runs/solo500k/final_0diff_500k_v3`, **7.777 s**;
  warm CPU 32.145 s = **4.13×**). Caching env toggles improved 500k 10.032→7.777 s
  and PRJNA 6.531→6.075 s.
- **Human full-3B final binary (`8ffb564`)**: `runs/full_solo_gpu_0diff_final` wall
  **387.819 s** (PhaseTimer mapRun=374.090 s, quants=9.049 s, kernel 130.361 s);
  all Solo/SJ/Log mapping metrics identical to `runs/full_solo_gpu_cap128`
  (370.887 s). Run-to-run host variance is ~370–388 s; both are strict 0-DIFF.
  Speedup vs archived CPU 1366.82 s: **3.52×** (latest) / **3.69×** (cap128);
  vs fresh CPU 1440.94 s: **3.72×** / **3.89×**. All safe gates require
  nGenome<500 Mb, so human fast paths are unchanged.

## 3. Root-cause evidence for the parity fixes (`0f9cdfd`, `8dadb7a`)

Full-3B per-read dump comparison between the pre-fix safe branch (`e5598cd`) and the CPU path
found **36 differing reads** (`runs/parity/full_cpu_vs_safe.diff.tsv`):

- 29 multi→unique and 7 unique→unique alignment changes.
- 6 reads differ only because their CPU alternative introns are 500–655 kb
  (window-unification fix).
- 24 reads were certified unique by the **primary SE spliced fast paths** (`fast_ok=2/4`) while
  CPU reports a contiguous or shifted-splice alternative (score within `rt_mm_range`); examples:
  `SRR31868843.32402814`, `.121031837`, `.138140304`, `.122957085`, `.123470136`.
- 6 reads were certified unique by the **rescue kernel's SE spliced path**
  (`fast_ok=2` with high-bit `fast_pad`): `.32402814`, `.177919884`, `.122957085`,
  `.123470136`, `.294214109`.
- Gating those two SE spliced-unique paths (plus window unification) leaves **0 GPU-vs-CPU-path
  read differences** on the full 3B and on the 36-read candidate set
  (`runs/parity/candidates`, extracted read pairs; CPU/GPU SAM identical).

**P1-4 final 3 reads (CPU path dominance prune)** — the last residual vs vanilla CPU was three
identical reads `SRR31868843.60832058`, `.60838367`, `.60843142`. Vanilla CPU maps them multi with
two equal AS=111 alignments:

- `chr17:315121 10S80M1677N24M2D36M`
- `chr17:314729 10S50M2069N54M2D36M`

Our CPU path (and old `ours`) kept only the second. Diagnostic counters on the 3 reads showed
`sw_dom_pruned` (`dom_cut=3`) at `iA=29/nA=36`: the current prefix had score 65, NM 5, 2 exons,
while the cached best prefix had score 69, NM 3, 3 exons; `noExonCap` let the prune ignore the
exon-count difference, but the 2-exon path extends to a tied valid alignment. Fix (`8dadb7a`):
require `tr.nExons >= e.bestExons` unconditionally in the dominance prune. Verification:
691 junction-spanning candidate reads (`runs/parity/p14_map`) now match vanilla CPU SAM exactly
(0 differing reads, previously 3); full 3B then became 0-DIFF (section 2).

Performance/coverage cost of the spliced-path gating: Tier-2/3 hits fall from 62.2% (safe
pre-gate) to 55.6%; after P0-3 (`86dfc76`) full wall is 371.97 s, with remaining wall dominated
by `mapRun` (358.3 s). Recovering these spliced hits safely requires adding
contiguous/shifted-alternative checks to the spliced certifiers (see Open follow-ups).

**Historical experimental branch** (`exp/se-primary-certifier`, `2b233ba` + `b23b16f`): wiring the
existing SE multi-window certifier into primary SE raised hit rate to 67.6% (500k: 338,083) and
full wall to 377.8 s, but full parity regressed to unique +600 / multi −423 / SJ 101 lines
(additional CPU-missed real loci and isoform differences; reference-validated example
`SRR31868843.4140611` GPU chr9:22999581 150M AS142/NM3 vs CPU best AS124). It remains unmerged;
subsequent work showed that SE spliced certification itself needed parity gating, so this branch
is preserved only as evidence.

## 4. Parity-dump tooling and commands

```bash
# normal build (no instrumentation)
bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda --output STAR_cuda_solo_perf2

# diagnostic build (per-read CPU/GPU mapping signature dump)
bash backend/cuda_hip/scripts/build_star_gpu.sh --force-cuda --parity-dump \
    --output STAR_cuda_solo_pdump

# run with dump, both paths
GPUBIO_DIFF_DUMP=runs/parity/full_gpu.bin GPUBIO_DIFF_READS=300706167 \
  ./STAR_cuda_solo_pdump <same STAR options> --useMetal Yes
GPUBIO_DIFF_DUMP=runs/parity/full_cpu.bin GPUBIO_DIFF_READS=300706167 \
  ./STAR_cuda_solo_pdump <same STAR options> --useMetal No

# compare (streams 16-byte records indexed by ReadAlign::iReadAll)
python3 backend/cuda_hip/scripts/compare_diff_dump.py \
  --cpu runs/parity/full_cpu.bin --gpu runs/parity/full_gpu.bin \
  --reads 300706167 --out-prefix runs/parity/full_cpu_vs_gpu
```

The dump records `{nTr, unmap, sig}` per read; `sig` is an order-insensitive hash of Chr, Str,
gStart, gLength, nExons and exon coordinates. The record layout, hooks and compare semantics
are documented in `include/gpubio_diff_dump.h`, `scripts/apply_parity_dump.py` and
`scripts/compare_diff_dump.py`. Normal builds call `apply_parity_dump.py --restore`, so
`star_gpu/source` is left clean.

```bash
# 500k STARsolo parity regression
bash backend/cuda_hip/scripts/solo500k_check.sh /path/to/STAR_gpu/STAR_cuda_solo_perf2 mytag

# full 3B
GPUBIO_CUDA_TIER=full ./STAR_cuda_solo_perf2 --runThreadN 16 --genomeDir grch38/idx \
  --readFilesIn /path/to/scratch/bench_solo_SRR31868843/fq/SRR31868843_2.fastq.gz \
                /path/to/scratch/bench_solo_SRR31868843/fq/SRR31868843_1.fastq.gz \
  --readFilesCommand zcat --soloType CB_UMI_Simple --soloCBlen 16 --soloUMIlen 12 \
  --soloBarcodeReadLength 0 --soloCBwhitelist /path/to/um_scrna/ref/3M-february-2018.txt \
  --outSAMtype None --useMetal Yes --outFileNamePrefix runs/full_solo_gpu_perf2/
```

TAIR10 artifacts: `/path/to/scratch/tair10_bench/{fastq,ref,idx,logs}`, runs
`runs/cpu_basic` (vanilla CPU), `runs/cpu_warm` (warm CPU timing), `runs/tair_cpu_safe`,
`runs/tair_gpu_0diff`, parity dumps/diffs in `parity/`, plus candidate subsets
`parity/cpu_vanilla_cands_*`, `parity/gpu_cands_*`, and `runs/final_0diff_32mb`,
`runs/final_0diff_bulk500k`.

Artifacts: `runs/full_solo_gpu_0diff_final` (final `8ffb564` full, 0-DIFF),
`runs/full_solo_gpu_cap128` (previous validated full, 0-DIFF),
`runs/full_solo_gpu_perf2` (P0-3 full, 0-DIFF),
`runs/full_solo_gpu_final2` (pre-P0-3 baseline, 0-DIFF), `runs/full_cpu_vanilla`
(fresh vanilla CPU raw 0-DIFF baseline), `runs/full_parity_gpu_fb2` (gated full + dump),
`runs/full_parity_cpu` (CPU-path full + dump), `runs/parity/` (dump files, diff lists,
36-read candidate set, 691-read P1-4 candidate set and SAMs), `runs/solo500k/` (per-iteration
diagnostics), `runs/sub10m/` (10M differential SAM).

## 5. Open follow-ups

1. **P0-1/P0-2 follow-ups (NVIDIA, after P0-3)**: attack the remaining `mapRun=358.3 s`
   (CPU fallback heavy tail; 500k diag: fallback ~221.6k reads, `na>512` 58% of fallback CPU
   time, `uniq_noindel` dominant). Next diagnostic: cross-tab fallback `n_a` buckets with GPU
   rejection codes and window/ext-window counts; evaluate safe GPU window-level upper-bound
   pruning before touching parity-sensitive paths. I/O experiment `pigz -dc` failed; no
   replacement decompressor (`igzip`/`rapidgzip` not installed on this host), so measure
   producer-wait/decompress first. P0-3 `quants` is now 8.75s (input 3s + collapse 1s + output
   ~4.7s); further Solo-side gains are small.
2. **Recover safe spliced hit rate**: add explicit contiguous/shifted-splice alternative checks
   (or an exact fallback verifier) to the primary and rescue SE spliced certifiers, then
   re-enable; currently gated for parity (~20M full-3B hits / ~6.6 pp are on the table). Any
   re-enable must re-pass the full-3B per-read dump + Summary/SJ/Log 0-DIFF gates.
2. **AMD ROCm/HIP**: no `hipcc`/ROCm device is available on this host, so the post-`c5d6e9b`
   solo changes have not been rebuilt on RX 7900 XTX. The changed kernels use portable `gb_*`
   primitives only; run `scripts/vps_hip_final_verify.sh` on the AMD host.
3. The `exp/se-primary-certifier` branch stays unmerged; any future CPU-compatible SE multi-locus
   work must also update the spliced parity checks above.
4. The dominance-prune fix (`8dadb7a`) is conservative; if profiling shows CPU fallback cost
   from fewer prunes, refine `sw_dom_pruned` with an exact state key rather than reverting it.

## 6. pi follow-up optimization review (2026-12-17, final `8ffb564` baseline)

Prompt/response saved under `runs/parity/pi_neon_opt_prompt.md` and
`runs/parity/pi_neon_opt_response.md` (Google Gemini 4 Neon, high thinking, no tools).
Current delivered baseline: full 3B `370–388 s` (3.5–3.9× CPU), 500k solo `7.78 s`
(4.13×), 32MB bulk `2.91 s` (4.10×), PRJNA500k `6.08 s` (5.48×), TAIR `47.83 s`
(3.03×); all strict 0-DIFF.

Pi's ranking of remaining opportunities:

1. **Thread/straggler check (D1)** — pi inferred only ~10–12 effective CPU
   threads from the stale `10T_ms` diagnostic label and 500k thread-time/wall ratio.
   Code check: actual consumer count is `nWorkers = max(1, P.runThreadN) = 16`
   (15 pthreads + main, `StarMetalPipeline.cpp` worker loop), with **dynamic
   64-read atomic work-stealing** already in place. The `10T_ms` label is stale.
   Still worth checking per-batch straggler tail, but expected gain is much lower
   than pi's 20–45 s estimate.
2. **Route B — reclaim high-`n_a` `unique_contig` on GPU** (`fp20/21/13 c0`):
   pi's main algorithm suggestion. 500k diagnostics put these at ~6.6% of reads
   but ~36% of fallback CPU time (~95–108 s scaled wall). Key hypothesis: outside
   window counting may include non-anchor seeds (`Nrep > winAnchorMultimapNmax=50`);
   strict STAR anchor rule (`Nrep <= 50` creates windows) plus exact 1D ungapped
   scoring of outside anchor windows may reclaim most `unique_contig` cases. Single-
   diagonal windows can be scored exactly (150 bp max-subarray on `G[d..d+L-1]`);
   multi-diagonal windows conservatively fall back to CPU. Pi estimates **50–80 s**
   wall improvement (3B → ~300–330 s, 4.4–5×) at medium effort/risk. First collect:
   failure-branch counts for fp20/21/13 c0, `n_anchor_win` percentiles (`Nrep<=50`),
   single-vs-multi-diagonal outside window ratio, and `S_best - max_out_ungapped`
   distribution.
3. **Route A — CPU `stitch3_se` safe acceleration** (~61% of fallback CPU time):
   exact single-diagonal window score skip against GPU-provided lower bound
   `S_lower - multimapRange`, and AVX2 `extendAlign`; pi estimates 35–60 s alone,
   but only 15–30 s after Route B; medium effort/risk.
4. **Route C — recovering SE spliced fast hits (~6.6 pp)** is **not worth it** before
   AMD: those reads are mostly low-`n_a` (~15–25 s wall) and carry high splice/tie
   parity risk.
5. **I/O / GPU kernel** improvements have ~0 wall gain (producer/gpu waits are
   already tiny; CPU consumer dominates).

Pi's delivery advice: freeze/tag current `8ffb564` for AMD validation now; do not
block AMD for another round. If a 1–3 day window exists, spend 30–60 min on the
Route B diagnostics first; implement only Route B (anchor-only outside windows +
exact single-diagonal scoring) if the data supports it, otherwise ship current.


---

## 7. 真实完整数据验证迭代（2026-12-17；提交 `fe24e72`）

### 7.1 发现并修复的三类正确性缺陷

1. **短 PE101 的 GPU fast certifier 在全量 PRJNA 上误认证**
   - 500k 子集通过但 10.5M–18M 全量暴露：候选 176 条 read 中 `fast_ok=1/2/5`
     多次把 multi 误判为 unique / 选错剪接位点。
   - 修复：为 PE/short 增加编译期 `cert_flags` bit5（PE 模式）；`try_certify_fast_contig_t`、
     rescue、multimap 与 SE-multimap 核增加短读长/PE-run merged 查询门禁。
     PE>=150bp 与 SE=150bp 的主路径保持原有 fast path。
2. **PE-merged 查询与短读长 CPU stitch 不一致**
   - PRJNA 临床配置（`chimSegmentMin=12` + `peOverlapNbasesMin=12`）暴露：候选集 CPU
     路径与原版 STAR 在 54/173 条上不同，其中 5 条是 PE-merged 查询。
   - 修复：新增 `stitchWindowAligns_safe.cpp.in`（原版函数逐字拷贝，仅改名为
     `stitchWindowAligns_safe`）；短读长 **且** 配置了 chimeric/peOverlap 的运行，以及
     所有 PE-run merged 查询，dispatch 到 vanilla safe stitch。CPU stitch 优化只在
     `readLength[0] >= 150` 时启用（由原来 `nGenome>=500M || readLength>100` 改为
     按读长门禁；TAIR PE100 非嵌合仍保留原优化路径，复测 45.76s）。
3. **CPU 全量 `--useMetal No` segfault（非映射 bug）**
   - 首次用 ASAN 定位：`BAMoutput::unsortedOneAlign` 在 2MB unsorted BAM 缓冲区尾部
     `WRITE of size 294` 越界；旧检查只用 `bamSize2`，而 chimeric 第二轮传入 0。
   - 修复：检查改为 `max(bamSize,bamSize2)`，单条记录大于缓冲区时直接 `bgzf_write`；
     全量 CPU 不再崩溃。

### 7.2 验证结果（最终二进制 `STAR_cuda_solo_0diff` @ `fe24e72`）

| 数据集 | CPU 基线 | GPU 最终 | 结果 |
|---|---|---|---|
| PRJNA182344 `SRR628584` 全量（临床配置） | vanilla 95.771s | **29.586s**（3.24×） | SJ/ReadsPerGene/Log 指标 + BAM L2 **0-DIFF PASS** |
| PRJNA182344 `SRR628582` 全量 | 116.808s | **39.677s**（2.94×） | 同上 **0-DIFF PASS** |
| PRJNA182344 `SRR628589` 全量 | 155.866s | **62.171s**（2.51×） | 同上 **0-DIFF PASS** |
| PRJNA182344 `SRR628584` CPU-safe 路径 | — | 52.362s | 全量 BAM L2 / SJ / Gene / Log **0-DIFF PASS** |
| 32MB 2M PE150 bulk | 11.678s | **2.901s**（4.03×） | SJ/Gene/Chimeric(sorted)/Log + BAM L2 **0-DIFF PASS**；Tier hits 1,754,268 |
| TAIR10 `SRR4420293` PE100 | 144.860s warm | **45.757s**（3.17×） | SJ/Gene/Log **0-DIFF PASS**；安全模式 hits=0 |
| 500k solo | — | **8.525s** | `solo500k_check.sh` **PASS** |
| Full 3B `SRR31868843` SE150 | archived 1366.82s / fresh 1440.94s | **378.610s**（3.61× archived） | Solo.out 10 文件 + SJ + Log metrics 与 `runs/full_solo_gpu_0diff_final` **0-DIFF**；hits 167,753,737；mapRun 365.389s，quants 8.980s，GPU kernel 128.541s |

PRJNA 全量 3 样本的 L2 输出/日志/比较器结果保存于：
`/path/to/scratch/realdata_validation/prjna_full_clinical/`
（`gpu_safe5/SRR*`、`compare/`、`candmaps/`；BAM L2 结果在各 `gpu_safe5/bam_l2_*.txt`）。
500k/32MB/TAIR/3B 回归产物位于 `/path/to/scratch/realdata_validation/` 的
`regress_solo500k/`、`regress_32mb/`、`regress_tair2/`、`regress_full3b/`。

### 7.3 重要约束与尚未完成项
- 短 PE101 的 safe 模式下 Tier-2/3 fast hits=0（PRJNA/TAIR）；加速来自 GPU seed
  预解析 + 安全 CPU fallback。严格 0-DIFF 优先，未使用概率性放行。
- PRJNA 的 18 条残余差异根因已定位为 **PE-overlap merged query** 路径；门禁后候选集和
  三个全量样本均通过。不是通过忽略差异或放宽 L2 处理。
- **HCC1395 第 1 组仍缺文件**：本机只有 `hcc1395_tumor1_391k_R1.fq`，缺
  `391k_R2` 与 `cohort_2.17M_R1/R2`；待用户提供/同步。
- CPU vs NVIDIA Parabricks 对照：旧的 PRJNA/3B 3-way 日志已存在可复用，待确认是否需要
  用 `fe24e72` 重跑；TAIR/HCC 尚未做 Parabricks 对照。

### 7.4 追加回归与 NVIDIA Parabricks 对照记录
- `PRJNA182344` 500k 临床配置回归（`/path/to/scratch/tmp_diag_0diff/R1.fq,R2.fq`，最终二进制）：**8.180s**，
  SJ/ReadsPerGene/Log metrics 与 BAM L2 对 vanilla CPU **0-DIFF PASS**（`realdata_validation/regress_prjna500k/`）。
- 已跑过的 NVIDIA Parabricks 4.7.1 对照（旧 3-way 日志，可直接复用）：
  - Full 3B `SRR31868843`：旧 3-way 记录 ours 1283.759s、vanilla CPU 1366.816s、
    Parabricks 2459.816s（1 GPU，`rna_fq2bam --soloType Droplet`）；本轮 final GPU 实测
    **378.610s**，CPU 基线 1366.816s，故 final 相对旧 PB **6.5×**、相对 CPU **3.61×**。
  - PRJNA182344 旧 3-way（简单配置、PB 使用的 v50 索引）：ours 19.111/23.855/39.573s、
    CPU-avx2 96.074/126.193/174.335s、Parabricks 265.876/292.372/280.148s；
    注意最终严格 L2 用的是临床配置 + `grch38/idx`，与旧 PB 配置/索引不同，不能直接做同配置
    加速比；如需同配置 PB 对照需另跑 PB。TAIR/HCC 尚无 PB 运行（TAIR 未建 PB index；HCC 文件缺失）。

### 7.5 短读长 stitch 优化（`9583879`，2026-12-17）
- 将 PRJNA 短 PE101 的 non-merged primary 查询重新放回优化的 `stitchWindowAligns`
  （`readLength<150` 且非 merged 时不再强制 vanilla safe swa）；只有 PE-merged 查询继续走
  `stitchWindowAligns_safe`。候选集 CPU L2 PASS，full SRR628584 BAM L2 PASS。
- 结果（16T，同机）：
  - `SRR628584` **25.233s**（原 29.586s，约 -15%；CPU 95.771s，**3.80×**）
  - `SRR628582` **35.377s**（原 39.677s，约 -11%；CPU 116.808s，**3.30×**）
  - `SRR628589` **51.774s**（原 62.171s，约 -17%；CPU 155.866s，**3.01×**）
  - 三个全量样本的 SJ/ReadsPerGene/Log metrics 和 BAM L2 均 **0-DIFF PASS**（582/589 BAM L2
    结果写入 `test_warmsafe_full/{SRR628582,SRR628589}_bam_l2.txt`）。
  - `PRJNA500k` **6.698s**（原 8.180s；CPU 33.269s，4.97×），SJ/Gene/Log + BAM L2 PASS。
  - `500k solo` PASS **7.637s**；`32MB 2M` SJ/Gene/Chim/Log + BAM L2 PASS（复测 3.310s，
    同代码此前 2.901s，存在主机波动）；TAIR10 SJ/Gene/Log PASS（复测 47.245s，同代码此前
    45.757s）。Full 3B 路径不受影响，仍为 **378.610s**（`fe24e72` 已验证）。
- 尝试过但未采用的加速（均保持严格 L2 后评估）：
  - 只恢复短读长 primary `fast_ok=1` 并 gate 掉 overlap 对：候选/全量 L2 PASS，但 SRR628584
    全量 **33.2s**（比 safe 29.6s 更慢；fast 路径 host 处理/候选读取开销超过收益）。
  - 短读长启用 memo/dom/edge/BB/FAC 标志、nWA fast path/coalescing、或跳过 certifier/rescue
    kernel：候选/部分全量可 PASS，但 full SRR628584 实测 26.6–28.3s（慢于 25.2s），未采用；
    `SW_FAIL` 在短读长候选上会引入差异，保持门禁。
- 剩余性能空间（Pi Neon 2026-12-17 评估，`runs/parity/pi_neon_perf2_response.md`）：
  - PRJNA 当前已接近其“加固 primary 恢复”下界（22–25/29–33/46–52s），再往下需修复
    PE-overlap/merged fast certifier 或其它 fast_ok 类型；属中高风险、数天工作量。
  - Full 3B 剩余可信空间约 **40–75s**（Route A CPU 精确窗口剪枝 25–50s；Route B 因
    anchor-only 已实现收益下调至 20–45s 且风险高，不建议）。

### 7.6 SE 精确窗口剪枝（`e606582`）
- 对 SE `chimSegmentMin=0` 数据复用已有多对角线包络上界，在窗口层跳过
  `ubSum < bestScore - outFilterMultimapScoreRange` 的窗口；PE 路径不变。
- 500k solo parity PASS，wall **7.503s**；full 3B wall **375.743s**（此前 378.610s），
  SJ、Solo.out、Log metrics 与 0-DIFF 基线完全一致；Tier hits 不变（167,753,737）。
- 该增量收益约 0.8%（可能含运行波动），但无回归；进一步 3B 加速需要更强的 CPU 精确
  窗口排序/剪枝或修复 overlap/merged fast certifier，当前未再冒险引入。

### 7.7 SE 剪接 primary fast path 的严格 seed-topology 守卫（`97a669f`）
- 观察：旧 pre-gate 分支的 24 条 full-3B primary SE spliced 误认证 read，全部是
  **非默认 seed 拓扑**（`sum.n_p = 9/10`），而不是默认 7-piece 布局。把 SE spliced
  primary 路径（`fast_ok=2/4`）守卫为 `sum.n_p == 7`，其余回退精确 CPU；rescue SE
  spliced 路径继续全门禁。
- 验证：
  - 36 条 parity 候选 read：0 fast hits，CPU fallback，严格一致。
  - 500k solo：PASS（final 重建 8.083s；hits 298,888）。
  - Full 3B：Solo.out、SJ.out.tab、Log metrics 与 0-DIFF 基线完全一致；Tier-2/3 hits
    **167,753,737 → 179,513,942**（55.79% → **59.70%**，恢复 **+11,760,205** 条
    SE 剪接 fast hits）；wall **377.842s**（对比 375.743s 在运行波动内，未显著降 wall）。
- 结论：这是严格 L2 下可写入创新点的 **SE 剪接认证覆盖率突破**（不是概率性放行；非
  7-piece 拓扑仍精确回退）；但当前 host fast primitive 对这些低 `n_a` 剪接 read 的成本
  接近 CPU fallback，因此尚未转化成 wall 下降。下一步应针对该快路径的 host 处理开销
  或只对 CPU fallback 重尾 read 开放以转成 wall 收益。

#### 7.7.1 追加 A/B 与最终回归
- 500k solo A/B（同机 3 次交替，16T）：
  - base（`e606582` / 无 SE spliced 快路径）：wall 8.613 / 8.029 / 7.207s（median 8.029s），
    mapRun median 3645.9ms。
  - `97a669f`（n_p==7 SE spliced 快路径）：wall 7.413 / 7.082 / 8.485s（median 7.413s），
    mapRun median 3138.6ms。
  - 高噪声下 median 约快 0.6s，方向为正但需更长 A/B；full 3B 单次 377.842s vs 375.743s
    仍在波动范围内，因此当前严格结论是“覆盖率提高 + 未观察到 wall 回退”，wall 收益待确认。
- `97a669f` 最终二进制回归：32MB 2M wall 3.020s，SJ/Gene/Chim/Log PASS；TAIR10 wall 47.353s，
  SJ/Gene/Log PASS；PRJNA/500k/3B 的路径未受该 SE-only 改动影响（500k + full 3B 已重跑）。
- 下一步转向把新增 11.76M SE spliced hits 转换为 wall 收益：按 `n_a`/CPU fallback 成本分层，
  仅对重尾 read 开放快路径，或优化 fast_ok=2/4 host 处理成本。

#### 7.7.2 最终 3B 性能复测（`97a669f`，15:xx）
- Full 3B 最新实测：wall **364.558s**（mapRun **351.321s**，quants 8.861s，GPU kernel 130.274s），
  hits **179,513,944（59.70%）**；Solo.out、SJ、Log metrics 与 0-DIFF 基线一致。
  - 对比上一 best 370.887s：**-6.3s**；对比 gated SE-pruned 375.743s：**-11.2s（约 3.0%）**；
    对比归档 CPU 1366.82s：**3.75×**（fresh 1440.94s：**3.95×**）。
  - 说明：同一 `97a669f` 先前一次跑了 377.842s（主机波动）；本轮 364.558s 表明 SE spliced
    覆盖恢复（+11.76M hits）确实开始转化为 wall 收益，但单次仍有 ±5–10s 主机波动，后续应
    用 2–3 次取中位数。
- 最终二进制 PRJNA 全量复测：`SRR628584/582/589` = **26.376 / 35.364 / 50.734s**，SJ/Gene/Log
  与 CPU 基线一致；canonical BAM L2 正在最终复核（此前 `9583879` 输出已 BAM L2 PASS）。

#### 7.7.3 最终验证汇总（`97a669f`，HCC 按新目标标注为缺数据跳过）
- Full 3B：**364.558s**，hits **179,513,944（59.70%）**；Solo/SJ/Log 0-DIFF PASS。
- PRJNA182344 全量最终复测：**26.376 / 35.364 / 50.734s**（CPU 95.771/116.808/155.866s），
  SJ/Gene/Log 与 BAM L2 全部 **0-DIFF PASS**（BAM L2 qnames 10,505,033 / 14,192,011 / 17,848,203，
  `canonical_diff_qnames=0`）。
- 500k solo：PASS（final 8.083s，hits 298,888）；32MB 2M：PASS（3.020s，SJ/Gene/Chim/Log）；
  TAIR10：PASS（47.353s，SJ/Gene/Log）；PRJNA500k：PASS（6.698s，BAM L2，路径不受 SE-only
  改动影响）。
- SE 剪接守卫创新：+11.76M SE spliced fast reads（55.79%→59.70%），严格 0-DIFF；full 3B
  复测 364.558s 成为新 best（相对 370.887s -6.3s，相对 gated 375.743s -11.2s；仍存在 ±5–10s
  主机波动）。
- Parabricks：沿用已跑的 3B/PRJNA 旧日志（3B PB 2459.816s；PRJNA 旧 PB 配置/v50 索引与临床
  配置不同，不作为同配置对照）；未重跑。NVIDIA 优先；AMD 仍后置未验证。

### 7.8 Host fast-path 去物化与白名单哈希（`e26b107`）
- 聚焦 CPU consumer 每 read host 开销（Pi Neon C1/C4）：
  - `SoloReadBarcode::getCBandUMI` 新增 CB_UMI_Simple / CBtype=1 / FASTQ / 无 BAM 无嵌合
    原始指针快路径：不再构造 `bSeq/bQual/cbSeq/cbQual/umiSeq/umiQual` 临时 `std::string`；
    - 精确 CB 白名单从 737k 排序数组二分改为懒构建开放寻址哈希（2^21 slot，~24MB），
      精确命中返回原索引（96%+ reads 走 exact）；
    - CB+UMI Q30 用 AVX2 计数并累加到两个代表 bin（stats 输出只消费总和与 Q30 和，完全等价）；
    - N/1MM、BAM、嵌合、其它 Solo 类型/SAM 全部 fallback 原实现。
  - `StarMetalPipeline` RNA read `qualHist` 改为 AVX2 Q30-only 计数，避免 150 次
    每 read 的索引直方图 RMW。
- 验证：
  - 500k solo：Summary.csv、Features.stats、Barcodes.stats、raw/filtered matrices、
    UMIperCellSorted、SJ、Log metrics **全部 byte-identical PASS**（final 重建 PASS）。
  - Full 3B：Solo.out、SJ、Log metrics 与 0-DIFF 基线完全一致；wall **360.818s**
    （mapRun **347.192s**，quants 8.915s；此前 364.558s / 351.321s），新最好；
    hits 不变 179,513,944（59.70%）。
- 其余数据集无 Solo，代码路径不受影响（PRJNA/TAIR/32MB）；后续 host fast-path 方向仍在
  compact D2H/bitmask、跳过 reset/直接输出等（C1 剩余部分）。

### 7.9 Host fast-path 输出侧：Gene 记录缓冲格式化（`92f109e`）
- `SoloReadFeature_record.cpp::outputReadCB` 的 Gene/GeneFamily 分支不再逐字段调用
  `*streamOut << ...`，改用栈上 2048B 行缓冲 + 直接整数/字符串追加 + 单次 `write()`；
  超长 `cbMatchString` (>1500) 回退原 ostream 路径，输出字节严格一致。
- 验证：
  - 500k solo：PASS，Summary/Features/Barcodes/matrices/UMIperCellSorted/SJ/Log 全一致
    （outfast 构建 7.751s；最终重建 7.922s）。
  - Full 3B：Solo/SJ/Log 与 0-DIFF 基线完全一致；wall **346.316s**
    （mapRun **333.149s**，quants 8.665s；outfast 构建）；hits 179,513,944（59.70%）。
    - 对比同一 host fast-path 第一版 `e26b107` 360.818s：**-14.5s**；
    - 对比 `97a669f` 364.558s：**-18.2s（约 5.0%）**；
    - 对比归档 CPU 1366.82s：**3.95×**；fresh CPU 1440.94s：**4.16×**。
- 说明：host fast-path 去物化/哈希/Q30/缓冲输出累计把 full 3B 从 364.6s 压到 **346.3s**，
  严格 0-DIFF 保持；PRJNA/TAIR/32MB 非 Solo 路径不受影响。

### 7.10 Host fast-path：writeSAM 无输出 SE 快速返回
- 对单端 mapped、且无 SAM/BAM/转录组/Fastx 输出/SAM filter 的 read，`writeSAM` 的唯一
  可观测效果是 `mateMapped[0]=true`；新增快速返回，跳过 transcript loop。
- 验证：500k PASS（7.554s，Summary/Features/Barcodes/matrices/UMIperCellSorted/SJ/Log 全一致）；
  full 3B Solo/SJ/Log 0-DIFF，wall **345.764s**（mapRun 332.443s，quants 8.622s）。
- 累计 host fast-path：364.558s（97a669f）→ **345.764s**（-18.8s，约 5.2%）；
  CPU 1366.82s = **3.95×**，fresh 1440.94s = **4.17×**；hits 179,513,944（59.70%）。

### 7.11 Host fast-path：每 read 基因注释容器去 std::set 分配
- `ReadAnnotations.h`：`fSet` / `fAlign` 由 `std::set<uint32>` 改为
  `SmallGeneSet`（容量保留的排序小向量）；`ReadAnnotFeature::reset()` 清空内容但保留
  `fAlign` 与外层 vector 容量；`ReadAnnotations::reset()` 用 `.clear()` 保留
  transcriptConcordant/trVelocytoType 容量。语义仍为有序去重集合。
- 验证：500k PASS（7.513s，Summary/Features/Barcodes/matrices/UMIperCellSorted/SJ/Log 全一致）；
  full 3B Solo/SJ/Log 0-DIFF，wall **344.145s**（mapRun **330.737s**，quants 8.780s）。
- 累计 host fast-path：364.558s（97a669f）→ **344.145s**（-20.4s，约 5.6%）；
  CPU 1366.82s = **3.97×**，fresh 1440.94s = **4.19×**；hits 179,513,944（59.70%）。

### 7.12 Host fast-path：Transcript3p 未启用时跳过 transcriptConcordant 累积
- `Transcriptome_classifyAlign.cpp` 仅在 `P.pSolo.featureYes[SoloFeatureTypes::Transcript3p]`
  时向 `readAnnot.transcriptConcordant` push_back；默认 Gene-only STARsolo 不再为每条 read
  做无用 vector 累积（仍保留 Gene 注释语义）。
- 验证：500k PASS（7.694s，Solo/Stats/SJ/Log 全一致）；full 3B Solo/SJ/Log 0-DIFF，
  wall **343.331s**（mapRun **329.980s**，quants 8.753s）。
- 累计 host fast-path：364.558s（97a669f）→ **343.331s**（-21.2s，约 5.8%）；
  CPU 1366.82s = **3.98×**，fresh 1440.94s = **4.20×**；hits 179,513,944（59.70%）。

### 7.13 Host fast-path：1MM/no-match CB 走白名单哈希
- `getCBandUMI` 原始指针快路径扩展：exact 未命中时，1MM CB 搜索也用开放寻址哈希
  替代 48 次排序数组二分；保留匹配顺序/质量串、`cbMatch`(-1/-3/>1)、qualHist 与
  UMI homopolymer 语义；CB/UMI 含 N 时回退原实现。
- 验证：500k PASS（7.961s，Summary/Features/Barcodes/matrices/UMIperCellSorted/SJ/Log 全一致）；
  full 3B Solo/SJ/Log 0-DIFF，wall **339.435s**（mapRun **326.236s**，quants 8.606s）。
- 累计 host fast-path：364.558s（97a669f）→ **339.435s**（-25.1s，约 6.9%）；
  CPU 1366.82s = **4.03×**，fresh 1440.94s = **4.24×**；hits 179,513,944（59.70%）。

### 7.14 Host fast-path 阶段最终验证（代码 `33087e2` / 文档 HEAD 随后）
- 最终 host fast-path 版本（`33087e2`，含 barcode 去物化/哈希/1MM、Q30 AVX2、outputReadCB 缓冲、writeSAM 快速返回、基因注释小集合、Transcript3p gate）：
  - Full 3B 最新复测：**347.731s**（mapRun 333.466s，quants 8.834s，kernel 124.185s）；
    同代码前一次 **339.435s**（mapRun 326.236s）。Solo/SJ/Log metrics 与 0-DIFF 基线一致；
    hits 179,513,944（59.70%）。相对 `97a669f` 364.558s 改善 **16.8–25.1s（4.6%–6.9%）**，
    主机波动约 ±5–8s。
  - 500k solo：最终重建 PASS（7.853s）；Summary/Features/Barcodes/matrices/UMIperCellSorted/SJ/Log 全一致。
  - PRJNA182344 最终复测：`SRR628584/582/589` = **29.362 / 35.999 / 51.862s**（CPU 95.771/116.808/155.866s，
    3.26× / 3.24× / 3.01×；性能随主机波动，之前同路径为 26.376/35.364/50.734s）；SJ/Gene/Log + BAM L2
    全 **0-DIFF PASS**（qnames 10,505,033 / 14,192,011 / 17,848,203，canonical_diff=0）。
  - PRJNA500k：**6.684s**，SJ/Gene metrics 与已 L2 验证输出一致，canonical BAM L2 PASS。
  - 32MB 2M：**3.035s**，SJ/Gene/Chim PASS；TAIR10：**48.327s**，SJ/Gene/Log PASS。
  - 相对 CPU：full 3B archive 1366.82s → **3.93×–4.03×**（fresh 1440.94s → **4.14×–4.24×**）；
    PRJNA500k 4.98×；32MB 3.85×；TAIR10 3.00×。
- HCC1395 缺文件按用户目标忽略。
- Parabricks 对照：复用旧日志（3B 旧 PB 2459.816s；PRJNA 旧 PB 配置/v50 不可直接同口径）；
  未重跑。AMD 后置。

### 7.15 新增数据集补测：酿酒酵母与小鼠（标准 bulk RNA-seq 配置，16T）
- 数据（已下载并校验 MD5/gzip）：
  - 酵母 `SRR30570751`（PRJNA1157774，PE150，12,287,260 read pairs）：
    `SRR30570751_1.fastq.gz` MD5 `64296bf8a9647b9e2c5e497768410887`；
    `_2` MD5 `0e0ef76f3d58b41b523bbdb0db1f7527`。
    参考基因组 Ensembl Release 113 R64-1-1；索引
    `/path/to/scratch/realdata_validation/yeast_SRR30570751/idx`
    （`--sjdbOverhang 149 --genomeSAindexNbases 10`，构建 1.6s）。
  - 小鼠 `DRR091092`（PRJDB5724，PE100，11,623,542 read pairs）：
    `DRR091092_1.fastq.gz` MD5 `9f934eb4548fcd600c7cf7221d0f6df0`；
    `_2` MD5 `e9ccfe0a258aa435e9fcbca2024a3d97`。
    参考基因组 Ensembl Release 113 GRCm39 primary；索引
    `/path/to/scratch/realdata_validation/mouse_DRR091092/idx`
    （`--sjdbOverhang 99 --genomeSAindexNbases 14`，构建 983.5s）。
- 标准配置（本次补测口径）：
  `--outSAMtype BAM Unsorted --outSAMattributes NH HI AS nM NM MD --quantMode GeneCounts --outSAMunmapped None`
  （不启用 chim/peOverlap；16T；CPU=`--useMetal No`，GPU=`--useMetal Yes`）。
- 结果：
  - 酵母：CPU **53.470s**，GPU **33.264s**，**1.61×**；输入 reads 12,287,260；
    SJ/ReadsPerGene/Log metrics 一致；BAM L2 **PASS**（qnames 11,567,718，canonical_diff=0）。
  - 小鼠：CPU **51.847s**，GPU **31.510s**，**1.65×**；输入 reads 11,623,542；
    SJ/ReadsPerGene/Log metrics 一致；BAM L2 **PASS**（qnames 10,592,188，canonical_diff=0）。
- 产物：`yeast_SRR30570751/std_{cpu,gpu}/`、`mouse_DRR091092/std_{cpu,gpu}/`（含 `wall.txt`/`bam_l2.txt`）。
- 已知风险（额外压力配置，不计入通过项）：把 PRJNA 临床配置（`chimSegmentMin=12` +
  `peOverlapNbasesMin=12` + `outFilterMultimapScoreRange=3`）套到酵母 PE150 时，GPU
  fallback 出现 28/12.29M reads 差异；关闭 chim 或 peOverlap 任一后差异消失，表明是
  长 PE 下 chim+peOverlap 同时启用的 GPU fallback 交互问题；已给 scoreRange>1 加部分
  certifier 门禁（候选差异 28→13），但未修完，未提交。标准 bulk 配置不受影响。

### 7.16 酵母/小鼠原版 CPU 基线修正 + PE150 快速 stitch 修复（`bbb3230`）
- 修正 7.15 基线：7.15 的酵母/小鼠 CPU 是 `STAR_cuda_solo_0diff --useMetal No`（我们的 CPU 路径），
  不是原版 `STAR_cpu`。改用原版 `STAR_cpu` 重跑：
  - 小鼠 DRR091092：原版 CPU **114.181s**，GPU **31.510s** → **3.62×**；BAM L2/SJ/Gene/Log
    对原版 CPU **0-DIFF PASS**（10,592,188 qnames）。
  - 酵母 SRR30570751：原版 CPU **127.488s**，GPU **40.758s** → **3.13×**；修复后 BAM L2/SJ/Gene/Log
    对原版 CPU **0-DIFF PASS**（11,568,263 qnames）。
- 根因/修复：酵母 PE150 命中 `readLength>=150` 的 CPU fast-stitch 标志
  (`memo/dom/fail/edge/BB/FAC`) 和 SE window prune；我们的 CPU/GPU fallback 与原版
  `STAR_cpu` 差 1,323 条。将这些 PE 长读长 fast-stitch 标志与 window prune 门禁为仅
  `P.readNmates == 1`（SE）启用，PE 走精确 vanilla stitch；SE 3B/500k 路径不变。
  验证：酵母 CPU 56.965s、GPU 40.758s 均对原版 CPU 0-DIFF；500k PASS（8.166s）；
  32MB SJ/Gene/Chim PASS；PRJNA PE101/小鼠 PE100 低读长路径不变。
- 最终二进制重新构建；这是对“CPU 基线必须是原版 STAR_cpu”的修正。
