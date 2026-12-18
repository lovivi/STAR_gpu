# HIP mapping experiments — 2026-12-18

Base: 77b5961 (mapping code bbb3230), RTX 4090 D, --runThreadN 16, full tier. Artifacts: `/path/to/scratch/realdata_validation/hip_iter_2346/` (run.sh, experiment.patch, rescue.patch, build logs, per-run outputs and time; m5/test.sh for the larger compressed-input comparison). Both patches apply independently to the base. Neither is enabled in production.

500k uncompressed Solo: compare recursively against a fresh STAR_cpu run (Solo.out, SJ.out.tab bytewise, Log.final.out except the first four timing lines). No BAM requested. CPU startup took 63s; do not use this run to claim speedup.

| Mode | wall s | fast hits | comparison |
|---|---|---:|---|
| SA experiment 32 lanes | 8.451 / 8.118 | 298888 | pass |
| disable pre-resolution | 7.818 / 8.509 | 298888 | pass |
| SA experiment 8 lanes | 7.971 / 7.795 | 298888 | pass |
| unmodified GPU | 7.874 / 8.348 | 298888 | pass |
| SE rescue budget 8192 | 7.945 / 8.543 | 299093 | pass |

The first three modes use the same experimental binary (runtime group width); do not compare to a compile-time 32-lane baseline without a separate check. The second experiment changed only the SE work budget for >16 windows, retaining the 128-window capacity and subsequent checks. Only +205 hits, no wall gain. Clean forced rebuild recovered 298888 hits and passed again.

5M compressed SRR31868843 prefix, 16T ABBA, same SA experimental binary: 32 lanes 13.740 / 12.796 s, 8 lanes 13.656 / 13.213 s; mean loopTotal 5.656 vs 5.683 s. All four processed 5000000 reads, 2996154 fast hits each, and passed against fresh STAR_cpu (63.489 s). No reproducible advantage; retain production mapping unchanged.

## Window experiments after 1e4b7a4

Artifacts in the same directory: win1c.patch, win2.patch, win3.patch, shadow1e, shadow2, shadow3, skip2, skip3, m5/win2.sh and m5/win3.sh. Disable GPUBIO_SKIP_FREEGEN for thread-local diagnostic counters: early _exit loses the main thread's counts. 500k: 201112 fallback reads, 223412184 non-anchor hits. Single-anchor shadow checked 88 groups of 32. Multi-anchor shadow checked 16376 groups. Per-hit compaction checked 19561897 hits, kept 4089287, excluded 15472610 (6.93% of all non-anchor hits). Shadow and direct modes passed the 500k output checks for both multi-anchor variants.

5M compressed prefix, 16T, two ABBA pairs per experiment, seconds (mean of two runs per mode). All eight GPU runs passed the original CPU output checks above. CPU mapping about 34 s by whole-second timestamps; 10x requires about 3.4 s, 30x about 1.13 s. Compare to mapRun, not loopTotal.

| Runs | mapRun | idxBind | loopTotal | cpuConsume | wall |
|---|---:|---:|---:|---:|---:|
| wa baseline | 8.308 | 2.170 | 5.829 | 5.624 | 13.421 |
| wb group skip | 8.616 | 2.624 | 5.696 | 5.553 | 13.475 |
| ca baseline | 8.228 | 2.358 | 5.588 | 5.406 | 12.904 |
| cb per-hit | 7.949 | 2.131 | 5.540 | 5.445 | 12.843 |

Full 300706166-read historical comparison, same compressed inputs, 16T: runs/full_cpu_vanilla/stdout.log 17:06:07–17:28:24 = 1337 s vs final_33087e2_full3b/gpu/stdout.log 19:27:09–19:32:43 = 334 s. Mapping speedup 4.00x; 10x requires <=133.7 s and 30x <=44.57 s. The GPU run's 179.229 s cumulative prodLoad includes possible stalls; it is not an isolated decompression benchmark.

Index binding explains most of the apparent per-hit gain. No robust improvement; neither candidate promoted. Forced rebuild and postwin 500k comparison passed. Next: separate fixed setup and input supply from CPU stitch cost on a larger prefix. Do not count a warm index or excluded I/O as a same-scope speedup.

## Input and SA capacity controls (16T)

Under hip_iter_2346/m5/io3 only gpu-prefixed directories are GPU tests (the initial runs omitted --useMetal Yes). Each GPU run logged 5M queries and passed the vanilla Solo/SJ/statistics checks. Gzip vs raw means in seconds: prodLoad 3.240 vs 1.948, mapRun 8.379 vs 8.109, wall 12.827 vs 12.975. Most input time overlaps other work; raw is a diagnostic, not a new baseline.

sa16m.patch increased per-slot SA capacity from 2M to 16M words (+448 MiB each GPU and pinned host across four slots). 500k passed; 5M mapRun fell from 8.770 to 8.375 s but the 20M ABBA did not reproduce it. m20/cpu: vanilla mapping ~102 s, wall 153.775 s. m20/a1,a2 vs b1,b2: mean mapRun 24.303 vs 24.517 s, loopTotal 21.640 vs 21.249 s, wall 30.141 vs 30.122 s. All four GPU runs: 20M queries, 12015436 hits, Solo/SJ/statistics pass. Reverted; no credible wall gain. The 20M target for 10x is ~10.2 s, below even the current ~12 s producer load time. Both consumer and producer need improvement.

## Historical primary-SE failure: window membership before scoring

Reproduce from the repository root (new output directory required):

```bash
case_dir=/path/to/scratch/realdata_validation/hip_iter_2346/case4140611
python3 backend/cuda_hip/scripts/check_star_window_boundary.py "$case_dir/2.fq" "$case_dir/regression2"
```

This single RNA read is a diagnostic, not a Solo throughput test. In the instrumented vanilla copy, the same-strand anchor (39 bases, 25 hits) starts 531017 bases upstream of chr9:22999581. The three hits at offsets 74, 94 and 111 have multiplicities 138, 162 and 216. All are non-anchors eight 64 KiB bins from the anchor. In flank4/stderr they lack a window; flank10/stderr puts all three in window 22. Both runs have 25 windows. Unmodified STAR_cpu independently confirmed the transition:

| winFlankNbins | Expected alignments |
|---|---|
| default (4), 7 | chr1:236978336 130M20S and chr21:17911133 136M14S, both AS 124 |
| 8 | chr9:22999581 150M AS 142 NM 3, unique |

The latter matches the historical GPU discordance. In b23b16f, star_mmp_kernels.cuh:4537–4548 permits joining an existing window within 655360 bases, although non-anchors cannot create a new one. This explains a plausible admission path, not a replay of that binary or proof for all discordances. Do not globally shrink the radius: anchor merging and non-anchor admission are different operations. Compare exact post-flank ownership before scoring. In regression1 the current production binary logged one GPU query but zero direct hits for each case; these passes verify fallback parity only.

## GPU flank ownership replay (diagnostic only)

The instrumented vanilla source in `$case_dir/trace/source` exports META (bin count, flank width, missing ID), CHR per bin, WIN (id, strand, inclusive start/end, chromosome) before flank writes and OWNER per strand/bin afterwards. Keep the 64-bit chromosome sentinel. Only CHR, WIN and metadata are device inputs. The kernel reconstructs core ownership followed by ordered flank overwrites; this exhaustive check is not a production mapping kernel.

```bash
case_dir=/path/to/scratch/realdata_validation/hip_iter_2346/case4140611
nvcc -std=c++17 -O3 -arch=sm_89 -DGPUBIO_ENABLE_CUDA=1 -Ibackend/cuda_hip/include backend/cuda_hip/scripts/replay_star_window_owners.cu -o /tmp/star_owner_replay
/tmp/star_owner_replay "$case_dir"/owners/{4,7,8,10}/stderr
```

RTX 4090 D: 25 pre-flank windows, 100602 strand/bin entries per run. Assigned counts 225/373/422/520; zero differences across 402408 entries. Bin 23806 on strand 0 changed from 65535 to 22 at flank 8. Negative control `owners/wrong_owner.txt` changed just this entry at flank 4: exit 1 with exactly one mismatch. Only one read was tested. Anchor construction, merging, scoring, and AMD execution are not validated by this test.

## Ordered anchor replay (offline, NVIDIA)

The diagnostic copy records the resolved anchors passed to createExtendWindowsWithAlign and the original pre-flank window slots. It serializes complete records to a separate file under a mutex; do not use the earlier interleaved stderr dump. The GPU receives bin, strand, chromosome and per-read limits, not the expected windows. It preserves insertion order and dead right-hand slots after merging. Capacity exhaustion fails the replay instead of silently passing.

```bash
d=/path/to/scratch/realdata_validation/hip_iter_2346
python3 backend/cuda_hip/scripts/dump_star_anchors.py star_vanilla/source "$d/anchors8/fresh_source"
make -C "$d/anchors8/fresh_source" -j16 STAR
bash "$d/run.sh" anchors8/fresh_test "$d/anchors8/fresh_source/STAR"
nvcc -std=c++17 -O3 -arch=sm_89 -DGPUBIO_ENABLE_CUDA=1 -Ibackend/cuda_hip/include backend/cuda_hip/scripts/replay_star_anchors.cu -o "$d/anchors8/fresh_replay"
"$d/anchors8/fresh_replay" "$d/anchors8/fresh_test/anchors.txt"
```

`anchors8/test2/replay.log`: 500000 records, 9780681 anchors, 4915525 checked slots including 559 merged slots, zero overflows and zero mismatching records. The instrumented vanilla CPU matched vanilla Solo.out, SJ.out.tab and non-timing Log.final.out. Synthetic boundary cases checked strand separation, adjacent chromosomes and two-sided merges; deliberate overflow and a one-slot reference error both returned nonzero. This is not a production speed result. GPU seed resolution, post-flank assignment on these reads and scoring are not covered.

## Combined anchor and flank replay (offline, NVIDIA)

Pass `--flanks` to the preceding dump script with fresh directories. The first line carries the flank width and per-bin chromosome IDs; the CPU reference windows are now recorded after extension. The same executable accepts both formats. Under `hip_iter_2346/anchors9`, `pre_overlap.log` and `post_overlap.log` both show 500000 records, 9780681 resolved anchors, 4915525 checked slots, 559 merged slots, no overflow, no same-strand overlap and no differences. The instrumented CPU passed Solo/SJ/non-timing statistics against vanilla. A synthetic chromosome-edge case passed and changing one expected endpoint failed as intended.

On the historical single read, flanks 4 and 8 had no overlap; flank 13 triggered overlap with matching endpoints. An endpoint match alone does not certify ownership in overlap regions: preserve original flank write order or fall back. A synthetic pair sharing one bin triggered overlap only on the same strand. This test does not assign non-anchor hits or measure production throughput.

## Non-anchor lookup replay (offline, NVIDIA)

Use `dump_star_anchors.py --owners` on a fresh source copy and pass `anchors.txt owners.bin` to the replay executable. The second file is a native-endian uint32 count per record followed by (key, reference owner) pairs. The key encodes kind in bits 30–31, strand in bit 29 and the bin below that. Only job IDs and keys go to the GPU. It reconstructs core and flank intervals and prioritizes the last matching flank writer over core ownership. Missing owner is 65535 for this build.

`hip_iter_2346/anchors10/replay.log`, 500k Solo: 231490762 genomic lookups (2316762 assigned), 182151 donor and 182151 acceptor lookups (2357 assigned each), zero differences across 231855064 queries. The instrumented CPU passed Solo/SJ/non-timing statistics against vanilla. The historical read had 802 queries per run; 0/4/7 assigned for flanks 4/8/13 respectively, all matching. Synthetic overlap included flank-over-core and opposite-strand misses; changing one expected owner produced exactly one difference and nonzero exit. This tests bin lookup before window insertion, not overlap replacement, capacity eviction, stitching or production speed. Coordinates and split junction endpoints are still supplied by vanilla.

## Ordered insertion replay (offline, NVIDIA)

Run `dump_star_insert.py star_vanilla/source NEW_SOURCE`, build the copy, then pass its `insert.bin` to `replay_star_insert.cu` built with the same flags as the anchor replay. Each native 64-bit record header stores input count, capacity, read length, expected count, threshold, last anchor and reset flag, followed by input and expected entries (read start, length, genome start, multiplicity, anchor, fragment, SJ). Only the inputs, read length and capacity are sent to the device. CPU supplies window membership and event order; this is not a combined GPU pipeline.

`hip_iter_2346/insert11/test2` passed vanilla 500k Solo/SJ/non-timing statistics. `insert11/replay.log`: 4915525 windows, 12102157 events, 6774836 retained, 44783 replacements, 69615 evicted entries and 94 reset windows; zero mismatches. The original diagnostic aborted on a change in nW. The revised recorder captures the actual all-anchor capacity branch: STAR sets nW to zero for the read. A future combined implementation must propagate this beyond the local window. Synthetic equal-start ordering and reset controls passed; reversing the expected entries or clearing the expected reset bit each caused one mismatch. No production timing claim.

## Read-level reset propagation (offline, NVIDIA)

Pass `insert.bin reads.bin` to the insertion replay. The sidecar contains one native uint64 pair per record (initial window slots, final nW), serialized under the same lock. Only offsets derived from the initial counts are uploaded. Per-window reset flags persist across batches; any flagged slot zeroes the read's count, without conflating already-empty reads with resets.

`hip_iter_2346/insert12/replay.log`: 500000 records, 527 initially empty, 94 reset reads spanning 2308 slots, zero read-count differences and zero window differences. The diagnostic CPU matched vanilla Solo/SJ/non-timing statistics. Synthetic cases put a two-window read across the 131072-window batch boundary, with the reset on either side. Both passed, and a deliberately wrong final count caused exactly one read mismatch in each. This checks nW, not downstream map-marker propagation or production throughput.

## Joint GPU window preprocessing replay (offline, NVIDIA)

Run `STAR_TRACE_RAW=1 dump_star_insert.py star_vanilla/source NEW_SOURCE`, build the instrumented vanilla copy, then pass `raw.bin insert.bin reads.bin` to `replay_star_joint.cu`. The raw stream contains every resolved assign call in original order (read start, length, genome coordinate, multiplicity, anchor flag, fragment, SJ ID, strand); the first line stores winBinN, winBinNbits, winAnchorDistNbins, winFlankNbins, alignWindowsPerReadNmax and seedPerWindowNmax, followed by the per-bin chromosome table. Only raw events, read lengths, bin metadata and chromosome IDs go to the device. The reference window records are retained on the host for comparison.

`hip_iter_2346/joint13/test` passed vanilla 500k Solo/SJ/non-timing statistics. `joint13/full500k.log`: 500000 reads, 241635745 raw events, 4915525 GPU windows, 12102157 reference window events; window, read, state and candidate differences all zero. The 50k subset took 5.06 s and the full 500k took 53.71 s wall, including file I/O, host/device copies and host-side reference comparison; this is an offline validation harness, not a production mapping timing. The device performs ordered anchor window creation, chromosome-bounded flank extension, non-anchor ownership lookup, candidate insertion/replacement/eviction and read-level all-anchor capacity reset. It starts from resolved candidate coordinates; SA coordinate resolution, extension, scoring, stitching and production integration remain unvalidated.

## CPU stitch phase split (vanilla, 500k)

`time_star_stitch_phases.py star_vanilla/source NEW_SOURCE` instruments a fresh vanilla copy around the window-construction/candidate-insertion phase and the following window stitching/extension/scoring phase. `hip_iter_2346/stitchtime14/test` passed the vanilla Solo/SJ/non-timing checks.

500k calls: prep (window creation, flank extension, candidate insertion) 3095.703 ms thread-sum; after (window stitching/extension/scoring) 5618.627 ms; total 8714.330 ms. Prep is 35.5% and after is 64.5% of measured stitchPieces work. These are thread-sum values across 16 threads, not wall time, and cover all vanilla reads rather than only the production GPU fallback subset. This argues that GPU window preprocessing alone cannot close the mapping gap; window-level extension/scoring is the larger target.

## Production fallback stitch phase split (500k GPU run)

Build with `GPUBIO_BUILD_STITCH_PHASES=1` and run with `GPUBIO_SKIP_FREEGEN` unset so the process-exit report is emitted. The env-gated instrumentation is in `apply_stitch_opts.py`; default builds are unchanged. `hip_iter_2346/phase14/test` matched vanilla Solo/SJ/non-timing statistics.

Production GPU fallback path: 201112 stitchPieces calls (527 early returns), prep 2478.202 ms and after 3998.076 ms thread-sum. Prep is 38.3% and the following window stitching/extension/scoring is 61.7% of the measured fallback stitch work. This is close to the all-read vanilla split (35.5%/64.5%) and confirms that window preprocessing alone is not sufficient; GPU window-level extension/scoring remains the larger target.

## Single-candidate window scoring replay (offline, NVIDIA)

`dump_star_single_scores.py` instruments a fresh vanilla copy to record single-candidate non-SJ windows (read/window IDs, seven candidate fields, first-transcript fields and read name). `replay_star_single_scores.cu` recomputes STAR's inline nWA==1 extension/score path on the GPU using the real cDNA FASTQ and the index `Genome` bytes; expected transcript fields stay host-side. The host builds the genomic-length penalty table with libm `log2`/`ceil`, because device `log2` rounded powers of two differently and initially produced 26138 maxScore mismatches (+1).

`hip_iter_2346/single15/test3` passed vanilla Solo/SJ/non-timing statistics. `single15/replay_scores2.log`: 4125896 single-candidate non-SJ windows, zero mismatches across maxScore, rStart, gStart, rLength, gLength, nMatch, nMM, nExons, roStr, roStart, iFrag, Str, nUnique and nWinTr; zero roStr/read-length mismatches. Wall 5.26 s includes loading the 3.1 GB genome, 500k reads and 4.1M records; not a production timing. Scope is default Local, revertStrand=false, single-candidate non-SJ windows; multi-candidate, spliced windows and production integration remain open.

## Same-diagonal multi-candidate window scoring replay (offline, NVIDIA)

`dump_star_multi_scores.py` dumps same-diagonal, same-fragment, non-SJ multi-candidate windows with all candidates and the first transcript; `replay_star_multi_scores.cu` uses `star_window_score_common.cuh` to coalesce seeds with gap-match/mismatch scoring and search contiguous candidate subsequences. It enforces STAR's stitch mismatch limit (nMM <= outFilterMismatchNmaxTotal = 10) before extension. Without that limit, 1019 windows produced higher scores than vanilla; adding it removed all score differences.

`hip_iter_2346/multi16/test` passed vanilla Solo/SJ/non-timing statistics. `multi16/replay_multi9.log`: 101433 windows, 0 mismatches in maxScore, rStart, gStart, rLength, gLength, nMatch, nMM, nExons, roStr, roStart, iFrag and Str; 0 roStr/read-length mismatches. Remaining differences: nUnique 14743 and expected multi-transcript windows 814 (nWinTr not reproduced). nUnique depends on STAR's recursive inclusion order for overlapping seeds; it is not yet matched. Scope is same-diagonal non-SJ windows; cross-diagonal, SJ windows and production integration remain open. Wall 3.8 s includes genome/read loading and host comparison, not a production timing.

## Cross-diagonal window coverage check (offline, NVIDIA)

`dump_star_cross_scores.py` dumps cross-diagonal, same-fragment, non-SJ multi-candidate windows; `replay_star_cross_scores.cu` scores each candidate individually with the shared extension helper and checks whether any candidate equals the vanilla first transcript. `hip_iter_2346/cross17/test` passed vanilla Solo/SJ/non-timing statistics.

`cross17/replay_cross2.log`: 605015 cross-diagonal windows; 561591 (92.8%) have at least one candidate matching the vanilla first transcript exactly, 558306 match the best single candidate by maxScore/gLength; 43424 need multi-seed stitching and 3285 have a matching candidate that is not the best single candidate. roStr/read-length mismatches were zero. This is a coverage analysis of first transcripts, not a production selection proof: tie order, all-transcript lists and the remaining stitching cases still need validation. Combined with the single-candidate and same-diagonal sets, about 97.4% of 500k window first transcripts are explainable by the validated GPU extension/scoring component, with the stated caveats.

## GPU raw-candidate resolution and exact window build from production pieces/pre_sa

`apply_stitch_opts.py` has an env-gated `GPUBIO_DUMP_FALLBACK=N` diagnostic that writes fallback reads with `pieces`, `pre_sa`, read length and read name; default builds are unchanged. `dump_star_insert.py` also writes `insert_names.bin`, because the vanilla reference records are in thread-completion order, not input order. `make_gpu_index_meta.py` reconstructs `meta.bin`, `sjdb.bin` and `chr.bin` from the STAR index; the SJ table must apply the upstream conversion (donor minus sjdbOverhang, acceptor plus one, non-canonical shift).

`replay_star_gpu_windows.cu` resolves raw SA hits from `pieces`/`pre_sa`, splits annotated junctions, builds ordered anchor windows, extends flanks, inserts candidates and propagates read resets. `hip_iter_2346/fbdump20/replay_gpu_windows.log`: 20000 fallback reads, 334050 windows, zero window/read/state/candidate differences against the name-matched vanilla reference. The 2000-read run (`fbdump19`) also had zero differences; wall 30.10 s for 20k includes index metadata loading, host/device copies and host comparison, not production timing. This validates the GPU resolver+window preprocessor from real production GPU inputs, but only for fallback reads with pre_sa available; scoring, multi-transcript selection and production integration remain open.

## GPU resolver/window prototype timing (20k fallback reads)

The offline replay tool is a correctness prototype, not a production kernel. On 20k fallback reads: GPU kernel about 0.58 s, device allocation about 0.7-1.0 s, full 50-slot candidate D2H copy about 14.7-15.9 s, host reference comparison about 0.22 s; host loading of the 113 MB dump/40 MB reference took about 161-181 s due to the tool's small-read reference parser. Production integration needs a compact per-window entry stream (only final candidates, not 50 slots), pinned bulk transfers and a parallel per-warp/per-block window builder; the current one-thread-per-read kernel is not yet a performance win.

## GPU resolver/window prototype scale test (62k fallback reads)

A benchmark-mode run over all 62,153 fallback reads with pre_sa available (fbdump21) estimated 32,768,288 window slots from anchor-hit upper bounds and took 29.44 s in the one-thread-per-read kernel, with 3.53 s device allocation and 452 s host dump parsing. The capacity sum is a loose upper bound (actual window count is much lower), but the kernel is still far slower than the CPU fallback preprocessing (2.48 s thread-sum for 201k fallback reads, about 0.05 s wall at 16 threads). This serial GPU prototype is therefore not a production path. The next optimization must target the existing parallel fast-path certifiers (or a warp/block-parallel exact window builder) rather than integrating this prototype as-is.

## Primary-SE multi-window certifier re-enable experiment (not merged)

Branch `exp/se-primary-current`, commit `9a0c8cc`, reconnects the existing SE multi-window certifier to primary SE on the current code and routes spliced winners back to CPU. 500k Solo/SJ/Log passed and fast hits rose 298888 -> 326071 (65.2%). 5M fast hits rose 2996154 -> 3266877 (65.34%), but parity dump found 23 diffs: 15 multi->unique and 8 unique->unique. Examples include chr9 false unique due to approximate window admission, spliced/indel alignments replaced by contiguous ones, and false unique loci. This is not fixable by a single admission gate; exact multi-window/indel/spliced scoring is required. The branch is preserved as evidence and not merged; production remains at the safe 4x path.

## Conservative primary-SE multi-window gate (not merged)

Branch `exp/se-primary-current` commit `eeaf88e` adds a conservative gate on top of the re-enabled primary-SE certifier: only fallback reads with n_a <= 64 enter the SE multi-window certifier, and the certifier rejects reads whose windows contain SJ or multiple diagonals. Results: 500k fast hits 312524 (0-DIFF), 5M 3132444 (0-DIFF), 20M 12566402 (0-DIFF), full 3B 187381224 (62.31%, Solo/SJ/Log 0-DIFF) versus baseline 179513944 (59.70%). The gate is correctness-safe on these tests but not merged: under heavy host load (load average ~13 with other python/kallisto jobs) the full 3B run took 527.2 s vs the earlier 347.731 s baseline, with GPU kernel time 172.9 s vs 124.2 s and CPU consume 494.9 s vs 329.2 s; 5M ABBA under the same load showed no clear gain. The extra fast hits are mostly simple reads and the SE certifier adds GPU work; a speedup is not demonstrated. Main production stays on the safe 4x path.

## Approximate exact-admission attempt on primary-SE certifier (not merged)

Branch `exp/se-primary-current` commit `d7f58a4` removes the n_a<=64 restriction and changes the SE certifier admission to 9-bin anchor merge, 4-bin non-anchor flank and no non-anchor window expansion. 5M fast hits rise to 3168129 (63.36%), but Solo/Log still differ from vanilla: unique +16, multi -16, splices -17. The 9/4-bin approximation is insufficient; a true anchor-window gate (or a rewritten exact window builder) is required. Not merged.

## Short-PE fast-path gate removal experiment (not merged)

Branch `exp/pe-short-fast` commit `44231fd` removes the PE l_read<301 gates in the contiguous, rescue and multimap fast certifiers. On mouse DRR091092 PE100 (11,623,542 pairs) fast hits rise from 0 to 8858517 (76.2%), but BAM L2 canonical diff is 233 qnames and SJ.out.tab, ReadsPerGene.out.tab and Log.final.out differ from vanilla. Wall was 86.4 s under heavy host load versus the earlier 31.5 s safe run, so no speedup is claimed. The historical short-PE gate is necessary until PE short-read window/scoring parity is fixed; not merged.

## pre_sa coverage expansion and consumer chunk experiment

Branch `exp/presa-large` commit `a646284` raises kMaxPreSaPerSlot from 2M to 16M and the per-read pre-resolve limit from 8192 to 65536. 500k fallback dump records with pre_sa rise from 62153 to 168862 (out of 201112 fallback calls), and Solo/SJ/Log stay 0-DIFF. A 500k ABBA against the safe binary showed no CPU-consume reduction (average about 1.46 s both, host load ~25), so SA lookup is not the fallback bottleneck; not merged. The env-gated consumer chunk experiment (`GPUBIO_CONSUME_CHUNK`, default 64, commit `f4945aa`) passed 0-DIFF for chunk sizes 64/16/8/4/1, but host load ~35 made wall/CPU timings unreliable. Diagnostics show the high-cost fallback buckets are dominated by fp20/fp13/fp21 and class 0 (unique contiguous) CPU work, confirming that exact multi-window/indel/spliced scoring, not pre_sa, is the remaining lever.

## Single-candidate score-bound prune (enabled by default)

The validated single-candidate score bound is now an enabled-by-default CPU-side runtime prune for STARsolo primary SE (`readNmates==1`, `P.pSolo.type!=0`), single non-SJ candidates, default align ends, segmentMin=0 and positive winMinKeepScore. It scans up to 64 bases per side (`GPUBIO_WIN_BOUND_SCAN`, default 64), assumes an all-match tail, and skips a window only when the upper bound is strictly below winMinKeepScore. `GPUBIO_WIN_BOUND=0` disables it. The bound is safe for the single-candidate ungapped extension path (validated single-candidate scoring: 4,125,896 windows, 0 diffs).

Correctness: 500k/5M/20M and full 3B Solo/SJ/Log 0-DIFF; 100k and 500k STARsolo SE BAM L2 pass (canonical_diff_qnames=0); 500k debug counter reports >1.4M skipped windows. Single-process A/B (`GPUBIO_WIN_BOUND_AB`, prune on even or odd read indices) shows prune-on groups consistently faster; scan=0 is a no-difference control. Scan 64 is the best net setting: 500k/5M per-call gains about 3.8-5.2% (scan 8/16/24/32/64 = 1.0/2.1/4.1/3.3/5.2% on 500k mode 2).

A fair full 3B A/B at load ~7: off wall 347.02 s / mapping 334 s / cpuConsume 329.84 s; on wall 336.60 s / mapping 323 s / cpuConsume 319.86 s, both 0-DIFF (about 2.5-3.4% faster). A second low-load A/B at load ~2 gave off wall 350.64 s / mapping 337 s / cpuConsume 331.82 s and on wall 340.08 s / mapping 326 s / cpuConsume 322.49 s, both 0-DIFF (about 3.0% wall, 2.8% cpuConsume). The default production binary full 3B run gave wall 338.49 s, mapping 325 s, cpuConsume 321.62 s, 0-DIFF; fast hits remain 179,513,944. Mapping is about 4.1x versus vanilla CPU, still far from the 10x target.

## Remaining multi-candidate window structure

500k reference window distribution: single-candidate 4,127,647; multi-candidate 787,319, of which 80,374 contain SJ and 706,945 do not. Among multi-candidate non-SJ windows, 29,122 (4.1%) have >8 distinct diagonals and 15,826 (2.2%) have >16. The existing nWA>=2 envelope prune handles up to 8 diagonals. Branch `exp/prune-diag16` commit `9eb0032` extends it to 16 with a single-process A/B toggle; 500k group 16 was 32.61 us/call vs group 8 32.42 us/call, i.e. no gain (slightly slower). The remaining CPU fallback cost is dominated by class-2 multi-candidate different-diagonal windows whose upper bound is not below threshold; reducing it requires faster exact multi-seed stitching or GPU scoring, not a larger diagonal cap.

## SE GPU score lower-bound experiment (not merged)

Branch `exp/se-gpu-lb` commit `d1459f6` lets the existing consumer score-LB path apply to `P.readNmates==1` (previously only PE). 500k Solo/SJ/Log stayed 0-DIFF, but cpuConsume was 747 ms vs 738 ms for the default binary, i.e. no gain. The PE `export_contig_lb`/`export_spliced_lb` paths only populate `fast_t_span` on PE failure branches; SE fast-contig failure paths generally leave it zero, and the expensive SE fallback codes include `check_spliced_mate_mm` failures where no valid candidate lower bound exists. Reusing the existing PE LB is therefore insufficient; a verified SE LB would have to be computed in the SE fast/rescue failure paths where a valid candidate exists, or obtained from exact multi-candidate scoring. Not merged.

## Short-PE BAM diff classification (mouse)

Mouse DRR091092 PE100 short-PE run (fast hits 8,858,517, 76.2%) had 233 BAM L2 canonical diff qnames. Classification of their alignments: 98 are CPU-unmapped but GPU-mapped, 134 are both multi-mapped with different canonical sets, and 1 is GPU-unmapped but CPU-mapped. CPU alignments contain 72 reads with spliced CIGARs and 23 with indels; GPU has 51 spliced and 0 indel CIGARs. The short-PE fast certifier therefore systematically over-maps and does not model indels; the historical short-PE gate cannot be relaxed by a simple window gate. Exact short-PE scoring/window semantics are required.

## Cross-diagonal window transcript counts

Of 605,015 cross-diagonal non-SJ windows, 295,162 (48.8%) have nWinTr==1 and 309,853 have more than one transcript. The earlier coverage run found 92.8% of first transcripts match some single-candidate extension, 558,306 match the best single candidate, and 43,424 need multi-seed stitching. A safe fast path for the nWinTr==1 subset would need a proof that no other candidate combination survives the score threshold; that proof and the preservation of nWinTr/nUnique/order remain open.

## TAIR10 current production check

Default `STAR_cuda_solo_0diff` (win-bound prune enabled) on TAIR10 `SRR4420293` PE100 with `dx_tair10_sjdb99`: `SJ.out.tab`, `ReadsPerGene.out.tab` and non-timing `Log.final.out` metrics are 0-DIFF against `final_33087e2_tair`; wall 47.384 s (historical 47.829 s), GPU kernel 10.235 s, CPU consume 45.51 s, fast hits 0 (small-genome gate). The win-bound change is restricted to STARsolo primary SE, so TAIR is unaffected as expected.

## Rescue kernel SE lower-bound analysis

The rescue kernel handles SE primary reads and its failure paths set `fast_pad` codes 17/18/19/20/21/22; the high-cost SE fb=5 fp20/fp21 buckets come from these fast/rescue paths. Rescue success paths write `fast_t_span` as a span/l_read value, not a verified score lower bound, and failure paths do not write a verified LB. The PE `export_contig_lb`/`export_spliced_lb` lambdas are in PE-only branches. A safe SE score LB therefore has to be computed from a valid candidate in the SE fast/rescue failure paths, or obtained from exact multi-candidate scoring; reusing the existing PE field is insufficient.

## Consumer chunk-size tuning

At host load ~5.8, 5M runs with `GPUBIO_CONSUME_CHUNK`: 64 -> wall 12.837 s / cpuConsume 5208 ms; 8 -> 13.308 s / 5367 ms; 1 -> 13.043 s / 5326 ms; 128 -> 13.299 s / 5445 ms; 256 -> 12.924 s / 5474 ms; 512 -> 12.848 s / 5684 ms. All were Solo/SJ/Log 0-DIFF. Chunk 64 has the lowest cpuConsume and tied-best wall; smaller chunks increase atomic/scheduling overhead and larger chunks worsen balance. Default 64 stays unchanged.

## Current production regression (win-bound default)

With the default `STAR_cuda_solo_0diff` (single-candidate score-bound prune enabled): 32MB 2M PE150 bulk rerun gives SJ, GeneCounts, Log, sorted Chimeric.out.junction and BAM L2 0-DIFF, wall 3.050 s (historical 2.901 s); PRJNA182344 500k clinical PE101 rerun gives SJ, GeneCounts, Log and BAM L2 0-DIFF, wall 6.419 s (historical 6.698 s). Both are PE paths and the prune is gated to STARsolo primary SE, so outputs are unchanged as expected. Full 3B current default: wall 338.49 s, mapping 325 s, 0-DIFF; TAIR10 current: 47.384 s, 0-DIFF; 500k/5M/20M Solo/SJ/Log 0-DIFF.

## PRJNA182344 full clinical regression (win-bound default)

Current default `STAR_cuda_solo_0diff` rerun of all three PRJNA182344 clinical samples: SRR628584 wall 26.409 s, SRR628582 34.747 s, SRR628589 52.089 s. SJ.out.tab, ReadsPerGene.out.tab and non-timing Log.final.out metrics are 0-DIFF against `final_33087e2_prjna`; BAM L2 is 0 canonical diffs for all three (10,505,033 / 14,192,011 / 17,848,203 QNAMEs). These are PE paths, unaffected by the STARsolo-SE-only prune; results confirm no regression.

## Current yeast/mouse regression and stale yeast reference

Current default binary on yeast SRR30570751 matches `std_cpu_vanilla`: SJ, GeneCounts, non-timing Log and BAM L2 all 0-DIFF (11,568,263 QNAMEs); wall 42.049 s, fast hits 0 (small-genome gate). Mouse DRR091092 also matches `std_cpu_vanilla`: SJ, GeneCounts, non-timing Log and BAM L2 all 0-DIFF (10,592,188 QNAMEs); wall 29.540 s, fast hits 0 (short-PE gate). Note: the older `yeast_SRR30570751/std_gpu` artifact is stale and differs from vanilla CPU; the current `final_winbound_yeast` run is the valid reference.

## PE GPU score lower-bound sensitivity

Branch `exp/lb-sensitivity` commit `56356b0` adds `GPUBIO_DISABLE_GPU_LB` and A/B-tests the existing PE score LB on mouse DRR091092 PE100. ABBA under low load: LB on cpuConsume 14.93/14.98 s vs off 15.43/15.63 s (about 4-5% lower); wall was roughly neutral (on 20.80/21.25 s vs off 20.50/21.36 s), user time slightly lower on. This confirms that a valid per-read score lower bound is a useful CPU-pruning lever and motivates a verified SE-specific LB (not reuse of the PE `fast_t_span` semantics). The branch is diagnostic and not merged.

## SE single-candidate LB tightness

`replay_star_cross_scores.cu` now writes per-window stats with `CROSS_STATS`: reference best score, best single-candidate score, match flags, nWinTr and nUnique. It processed 605,015 cross-diagonal windows in 7.87 s wall including genome load. Joined with the 62,153 pre_sa fallback reads from fbdump21: for n_a>512 reads, 11,695 have cross windows and 86.1% have best-single score equal to the reference best cross-window score (mean ratio 0.976); for n_a 65..512, 78.9% (mean 0.950); for n_a<=64, 41.1% (mean 0.837). For n_a>512, 43,832 of 85,641 cross windows have nWinTr==1. A GPU SE LB kernel that computes the max single-candidate extension score would therefore be tight for most high-cost fallback reads and is the next implementation target.

## SE single-candidate LB kernel experiment

Branch `exp/se-lb-kernel` commit `bf8f1ca` adds a production GPU LB kernel (`star_mmp_se_lb_kernel`) using the validated single-candidate scorer, writes `fast_t_span`/`fast_g_left/right`, and enables the SE `gpu_lb` consumer path. First version tried anchor and non-anchor seed pieces: read 13806 got LB 137 vs true transcript score 126 from a non-anchor piece (nrep=310) whose locus was outside all exact STAR windows; 500k parity dump showed 34 diffs (22 reads became unmapped). Restricting to anchor pieces (nrep<=50, 4 hits/piece, 16 candidates, n_a>512) gives 500k/5M 0-DIFF; read 13806 now gets LB 124 vs true 126. A single-process 5M A/B shows LB-on 31.13 us/call vs off 31.40 us/call (about 0.9% lower), so the gain is small because anchor-only coverage is limited. Not merged; a larger LB gain requires restricting candidates to exact STAR windows (exact anchor-window membership), not just anchor pieces. Full 3B A/B at low load: LB off wall 330.27 s / cpuConsume 313.77 s; LB on 331.90 s / 313.79 s (no gain), and Log.final.out differed on 8 reads (unmapped too-short -8, other +8), so the anchor-only LB is not strict 0-DIFF at full scale. The SE LB kernel path is abandoned unless exact window membership is implemented; the current production path remains the validated win-bound 4.1x.

## Same-diagonal multi-candidate nUnique analysis

The offline same-diagonal multi-candidate replay (101,433 windows) has 0 mismatches in score, coordinates, lengths, nMatch and nMM, but 14,743 nUnique mismatches and 814 expected multi-transcript windows (73 of them also nUnique mismatches). Debug examples: record 3 has GPU nUnique 0 vs reference 1 with candidates rep 624/1 (full coalesced unique count 1); record 8 has GPU 1 vs reference 0 with candidates rep 1/711. The mismatch is caused by prefix scoring/tie-breaking between overlapping candidates with equal score/gLength and by STAR's transcript selection order, not by extension scoring. Reproducing nUnique/nWinTr requires matching STAR's equal-score transcript selection and multi-transcript enumeration; the GPU scorer is not yet a drop-in for full transcript semantics. Class 1 (same-diagonal) is also only a small share of the remaining CPU window cost; class 2 cross-diagonal windows remain the main target.

## Cross-diagonal transcript-source analysis

Per-window stats now include secondSingle and nAbove (number of single-candidate extensions within 1 of the best score) for 605,015 cross-diagonal windows. Of the 295,162 nWinTr==1 windows, 284,651 (96.4%) have only one single candidate within range; 10,511 have multiple. Of the 309,853 nWinTr>1 windows, 210,352 (67.9%) have only one single candidate within range, so their additional transcripts must come from multi-candidate stitching. Therefore a single-candidate fast path cannot reproduce nWinTr for the majority of multi-transcript cross-diagonal windows; a full GPU scorer must implement multi-seed transcript enumeration and STAR equal-score/tie selection, not just single-candidate extension.

## Small-genome PE150 fast-path experiment (yeast, not merged)

Branch `exp/yeast-pe150-fast` commit `a3f1304` narrows the small-genome gate to short/SE reads so yeast PE150 can use the fast certifiers. Full yeast SRR30570751: fast hits 9,971,941 (81.2%), wall 38.93 s vs 42.05 s current production (~7.4% faster), but BAM L2 has 17 canonical diff qnames (14 both-multi different, 3 GPU extra mappings), SJ differs on 3 lines, and GeneCounts/Log differ (unique +9, multi -6, too many -2, unmapped too-short -1). CPU has 10 spliced and 4 indel reads among the diffs; GPU has 5 spliced and 0 indel. Restricting to the fast contig certifier only (rescue/multimap still small-genome-gated) gives 8,948,482 hits (72.8%) and still fails the same SJ diff. The failures therefore come from approximate multi-mapping/indel/spliced semantics in the fast certifier itself, not just rescue/multimap; the small-genome gate remains necessary for strict 0-DIFF. Not merged.

## Safe small-genome PE150 fast path (yeast, merged)

Main commits `7467233`/`2f00a0d` enable the fast contig certifier for small-genome PE150 non-chimeric reads (rescue/multimap remain small-genome-gated), and force fallback whenever the read has any spliced candidate (`any_spliced`). Yeast SRR30570751 full: fast hits 8,714,836 (70.9%), SJ/GeneCounts/Log 0-DIFF, BAM L2 0 diffs; production binary wall 38.73 s vs same-condition baseline 40.63 s (about 4.7% faster; experiment run 39.34 s). The all-fast version (9,971,941 hits, 38.93 s) failed with 17 BAM L2 diffs; fast-contig-only still had 5 diffs, all CPU spliced alternatives, fixed by the any_spliced fallback. Regressions with the new production binary: 500k/5M Solo, 32MB 2M, TAIR10 and full 3B all 0-DIFF; full 3B wall 338.27 s, fast hits unchanged 179,513,944 (bit4=0 for GRCh38, so unaffected).

## Safe small-genome PE100 fast path (TAIR10, merged)

Main commit `71357eb` adds cert_flags bit7 for small-genome PE non-chimeric runs and enables the fast contig certifier for them (rescue/multimap remain small-genome-gated), with `any_spliced` fallback and an additional `fast_t_span > l_read` fallback for PE<150 (l_read<301). TAIR10 SRR4420293 full: fast hits 2,090,815 (12.7%), SJ/GeneCounts/Log 0-DIFF, wall 46.21 s vs baseline 46.93 s. Without the tspan gate, TAIR had 3,688,600 hits and 2 multi->unique diffs (reads 3280618/3670687; both tspan 276/1081 > read length 200, CPU had spliced transcripts), which the tspan fallback fixes. Regressions with the new production binary: yeast PE150 8,714,836 hits / 0-DIFF / BAM L2 PASS; 500k/5M Solo, 32MB 2M and full 3B all 0-DIFF; full 3B wall 334.83 s, fast hits unchanged 179,513,944.

## Safe non-chimeric PE100 fast path (mouse, merged)

Main commit `6e831b5` extends cert_flags bit7 from small-genome PE to all non-chimeric PE runs, gates rescue/multimap for bit7, and adds an `n_a > 32` fallback for large-genome PE<150. Mouse DRR091092 full: fast hits 4,331,471 (37.3%), SJ/GeneCounts/Log 0-DIFF, BAM L2 PASS; production wall 19.85 s vs previous production 27.27 s (about 27% faster); repeat run 20.62 s also 0-DIFF/BAM L2 PASS. The first mouse fast-path version (no n_a gate) had 3 BAM L2 diffs (11029515 and 5779065 missing a second locus; 2144180 missing a spliced transcript); n_a values were 124/45/50, and the n_a>32 fallback removes all three while keeping gpu_lb enabled. Regressions with the new production binary: TAIR 2,090,815 hits / 0-DIFF, yeast 8,714,836 hits / 0-DIFF / BAM L2 PASS, 500k/5M, 32MB 2M and PRJNA500k 0-DIFF, full 3B wall 334.65 s and fast hits unchanged 179,513,944.

## Clinical/chimeric PE fast-path attempt (PRJNA, abandoned)

Branch `exp/prjna-clinical-fast` commit `4ed8a7b` adds cert_flags bit8 for PE runs with chimeric/peOverlap enabled and applies the same any_spliced/tspan/n_a>32 gates with rescue/multimap gated. PRJNA500k clinical run hung in mapping (19 minutes, ~102% CPU, no progress, 4KB BAM) and was killed. The log shows alignIntronMax=100000 redefining winBinNbits=16, winFlankNbins=2 and winAnchorDistNbins=4, unlike the default window parameters under which the validated fast paths run; the fast contig path is not safe for this configuration. Valid BAM-output bounded tests: 100/1k/10k/100k reads complete with only 3/26/249/2,580 fast hits (about 1.5% at 100k), while 250k reads segfault and 500k hangs. The low coverage plus crash confirm the clinical fast path is not viable. Not merged; PRJNA clinical remains gated and the stable production path remains `bae69a5`.

## Win-bound scan length A/B (no change)

Experimental branch `exp/winbound-scan` raised the `GPUBIO_WIN_BOUND_SCAN` cap for 5M single-process A/B runs. All scan values were 0-DIFF. Win-bound on/off `stitchPieces` time ratios: scan64 ~0.949 (two interleaved runs), scan32 ~0.958, scan128 ~0.969, scan256 ~0.970; scan64 gives the largest win-bound benefit, scan256 is slower. The default scan64 remains best and production is unchanged.

## Surviving-window nWinTr distribution (5M)

Extended the local StitchDiag counters (GPUBIO_DIAG_STITCH, periodic print) to split stitched SE windows by nWA and nWinTr. In a 5M sample with default win-bound: nWA>=2 stitched windows ~3.84M, of which nWinTr==1 2.223M (57.9%) and nWinTr>1 1.617M (42.1%); nWA==1 stitched windows 6.76M, all nWinTr==1. Surviving windows are therefore enriched in single-transcript cases (all-cross-window reference had 48.8% nWinTr==1). A safe nWinTr==1 certifier for nWA>=2 could target up to ~58% of the expensive stitched windows, but the earlier cross-diagonal data showed 67.9% of nWinTr>1 windows also have only one single candidate within range, so a simple single-candidate check is insufficient; a tighter multi-candidate bound is required.

## GEM-X 10x Melanoma benchmark: 90 bp SE fast paths

Dataset: `10k Human DTC Melanoma, Chromium GEM-X Single Cell 3'` (10x; 4 lanes; R1 28 bp = 16 bp CB + 12 bp UMI, R2 90 bp cDNA; 746,942,959 reads). NVIDIA docs use this dataset for `RNA_fq2bam (STAR - Melanoma)` (Parabricks v4.8.0, internal nodes): 2/4 GPUs 6.38/6.33 min (RTX PRO 6000), 7.35/6.43 min (RTX PRO 4500), 10.42/9.72 min (L4); exact Perflab command/params are not public.

Stable production had 0 fast hits on this data: the 90 bp R2 triggers the SE `<150 bp` safe gate, so all reads use CPU fallback. Branch `exp/gemx-90bp-fast`:
- GPU fast contig/rescue enabled for STARsolo primary SE (cert_flags bit3) in `star_mmp_ops_gpu.cuh`/`star_mmp_kernels.cuh`.
- CPU `stitchWindowAligns` internal gates (memo/dominance/fail/edge/B&B) and window preprocessing (nWA==1 inline/prune, nWA>=2 coalescing, win-bound, envelope prune, win-order) allow STARsolo SE read length >=64 bp in `apply_stitch_opts.py`.
- 1M/20M (L001) parity: Solo.out/SJ/Log mapping stats 0-DIFF vs stable baseline.
- 20M timing: stable wall 24.73 s / cpuConsume 13.76 s / fast hits 0; GPU-fast-only 22.42 s / 12.22 s / 49.5%; +CPU internal 21.76 s / 11.82 s; +window preprocessing 21.66 s / 11.38 s (wall -12.4%, CPU -17.3%).
- Full 4-lane fast3: 746,942,959 reads; fast hits 369,102,329 (49.4%); mapping 13:20:45-13:28:56 = 491 s (8m11s), mapping speed 3683.55 M reads/hr, cpuConsume 483.4 s, GPU kernel 180.9 s, prodLoad 389.8 s; Solo post-map 13:28:57-13:32:55 = 238 s; total wall 732.26 s (12m12s). Solo used `--soloCBwhitelist None` (GEM-X whitelist not locally available), so Solo overhead is not Cell Ranger-equivalent; mapping alone is 8.18 min on 1x RTX 4090 D + 16T, between official 2x RTX PRO 4500 (7.35 min) and 2x L4 (10.42 min), ~28% slower than 2x RTX PRO 6000 (6.38 min). Output `--outSAMtype None` (no BAM/markdup); full stable-baseline parity run pending.

## GEM-X 90 bp fast path: full-dataset gate (0-DIFF)

Fast certifier with unrestricted SE short reads (fast3) gave 5 multi->unique diffs on the full 746,942,959-read dataset; isolating with fast1 (GPU fast only) reproduced the 5 diffs, so the GPU fast certifier (not CPU short-read optimizations) was responsible. Added a conservative gate: for STARsolo primary SE reads with l_read<150, only `sum.n_um1 == 0` reads (all seed hits unique) enter fast contig/rescue (`star_mmp_ops_gpu.cuh`, `star_mmp_kernels.cuh`).

Gate1 full 4 lanes (1x RTX 4090 D + 16T, local highspeeddata input, `--soloCBwhitelist None`): 746,942,959 reads, fast hits 229,150,747 (30.7%), mapping stats exactly match stable full run (unique 606,573,791, multi 121,719,702), Solo.out/SJ/Log full 0-DIFF. Timings: mapping 526 s (8m46s), Solo post-map 232 s (3m52s), total wall 762.6 s (12m42s), cpuConsume 520.9 s, GPU kernel 189.9 s. Stable baseline full: mapping 557 s (9m17s), Solo 247 s, total 809.4 s (13m29s), cpuConsume 551.9 s. Full-dataset net gain: mapping -31 s (5.6%), total -47 s (5.8%). Fast3 (49.4% hits) mapping 491 s / total 732.3 s but fails parity by 5 reads.

Comparison to NVIDIA docs Parabricks v4.8.0 `RNA_fq2bam (STAR - Melanoma)` on internal 2/4 GPUs: 6.38/6.33 min (RTX PRO 6000), 7.35/6.43 min (RTX PRO 4500), 10.42/9.72 min (L4). Our gate1 mapping (8m46s) is faster than 2x/4x L4 and within ~1.19x of 2x RTX PRO 4500 / ~1.37x of 2x RTX PRO 6000, despite 1x 4090 D; total wall 12m42s includes 3m52s Solo counting with `--soloCBwhitelist None` (no GEM-X whitelist) and excludes BAM/markdup output, so total is not directly comparable to `rna_fq2bam`.

## GEM-X whitelist and gate exploration (top100k, gate2/gate3)

- Derived barcode whitelists from 40M R1 reads (10M/lane; 1,245,118 distinct 16-mers): top10k/top100k/top1M. 20M L001 tests: valid barcode rates 90.6/95.7/98.6%; wall 19.44/18.38/20.03 s (None 22.01 s); mapping stats identical.
- Full 4-lane gate1 + top100k: mapping 481 s, Solo post-map 16 s, total 501.2 s (8m21s), valid barcodes 95.5%, estimated cells 1492; mapping stats and SJ 0-DIFF vs stable, Solo differs as expected from whitelist. vs gate1+None (mapping 526 s, Solo 232 s, total 762.6 s): mapping -8.6%, Solo -93%, total -34.2%. Top100k is a data-derived whitelist, not the official GEM-X whitelist.
- Gate2 (`n_um1<=2`): full fast hits 252,467,639 (33.8%) vs gate1 229,150,747; full mapping stats match stable (unique 606,573,791 / multi 121,719,702), SJ/Solo identical to gate1 with top100k; total 494.2 s (8m14s) vs gate1 501.2 s (8m21s), ~1.4% wall; 20M cpuConsume 11.37 s vs 11.63 s.
- Gate3 (`n_um1<=8`): fast hits 304,602,371 (40.8%), but 3 multi->unique diffs on full (unique 606,573,794 / multi 121,719,699); rejected. No-gate fast3 49.4% had 5 diffs.
- Production remains gate1 (`v0.1.3`); gate2 (`exp/gemx-gate2` f128fee) is a small-gain optional experimental branch; gate3 (`exp/gemx-gate3` b8e7768) rejected. Official GEM-X whitelist/Cell Ranger 8.0.0 still needed for a truly official STARsolo total; with top100k total 8m21s is within official 6.38-10.42 min range on 1x 4090D (faster than 2x/4x L4, ~1.14x of 2x RTX PRO 4500, ~1.31x of 2x RTX PRO 6000).

## Parabricks 4.7.1 local full-dataset bench (GEM-X)

Ran NVIDIA Parabricks 4.7.1 SIF on the same GEM-X Melanoma data on 1x RTX 4090 D + 16T, Droplet/STARsolo, inputs R2(cDNA)->R1(barcode), derived top100k whitelist, `--no-markdups`, 4 lanes in one run, 1 GPU.

- 1M plain paired R1/R2 (no solo): exit 0, no OOM; wall 269 s, mapping 194 s, 17.56 M reads/hr (28 bp R1 as mate -> pathological).
- 1M Droplet R2->R1: exit 0, no OOM; wall 120 s, mapping 52 s, 58.06 M reads/hr; avg length 90, unique 79.0%/multi 18.2%. R1->R2 wrong order maps 28 bp read (76% too short).
- 5M Droplet: exit 0, no OOM; wall 135 s, mapping 77 s, 204.55 M reads/hr; unique 79.0%/multi 18.3%.
- Full 4-lane Droplet: exit 0, no OOM; wall 1h06m07s (3967 s); mapping 50m22s (846.13 M reads/hr); sorting+BQSR/BAM ~15m; BAM 42 GB; max RSS 145.3 GB; input 746,942,959 reads; unique 589,691,101 (78.95%), multi 137,492,509 (18.41%), too short 16,938,985 (2.27%); Solo nCellBarcodes 96,109.
- Same data on our software: gate1+top100k total 501.2 s / mapping 481 s / Solo 16 s (no BAM/BQSR) -> mapping 6.28x, total 7.91x faster than local Parabricks 4.7.1; gate1+None total 762.6 s. Official 4.8.0 on 2/4 RTX PRO 6000/4500/L4 6.38-10.42 min; local 4.7.1/1x4090D 66 min does not reproduce official time (version/hardware/mode differ). Logs: K `parabricks_melanoma_10x/results/parabricks_4.7.1_full_solo_swap/`.

## Complete GEM-X three-way validation: CPU STAR vs our GPU vs Parabricks 4.7.1

Full GEM-X Melanoma (746,942,959 reads), 1x RTX 4090 D + 16T host, same GRCh38 GENCODEv50 index and STARsolo CB_UMI_Simple/top100k derived whitelist for CPU and GPU; all CPU/GPU use STAR 2.7.11b, outSAMtype None, no BAM/BQSR.

- CPU STAR 16T full: mapping 1828 s (30m28s), Solo post-map 102 s, real wall 1976 s (32m56s); mapping speed 1391.10 M reads/hr; unique 606,573,791 (81.21%), multi 121,719,702 (16.30%), too short 16,861,610 (2.26%).
- Our GPU gate1+top100k full: mapping 481 s (8m01s), Solo 16 s, total 501.2 s (8m21s); full Solo/SJ/Log 0-DIFF vs CPU STAR; mapping 3.80x faster and total 3.94x faster than CPU STAR.
- Parabricks 4.7.1 Droplet/top100k full (1 GPU, BAM+BQSR, 42GB BAM): mapping 3022 s (50m22s), total 3967 s (66m07s), mapping speed 846.13 M reads/hr; exit 0/no OOM; 2.01x slower total / 1.65x slower mapping than vanilla CPU STAR on the same host, and 7.91x slower total / 6.28x slower mapping than our GPU (extra sort/BAM/BQSR ~15m).
- Official 4.8.0 docs 2/4 GPU 6.38-10.42 min; STAR remains 2.7.2a; 4.8.0 release notes do not claim STAR/rna_fq2bam speedup (4.7.1 did have "rna_fq2bam performance improvement through code optimization"). 1x 4090D 48GB raw specs comparable or better than 2x L4, so local Parabricks 4.7.1 66m vs official 2xL4 10.42m is not explained by hardware alone; official mode/params/whitelist/output unknown. Results in K `results/THREE_WAY_GEMX_CPU_GPU_PB471.txt`.

## Parabricks 4.7.1 community-parameter audit (20M GEM-X subset)

GEM-X 20M subset (R2 cDNA 90bp, R1 barcode 28bp), STARsolo Droplet/top100k, 1x RTX 4090D + 32 logical CPUs (16T baseline), BAM+BQSR (`--no-markdups`), all configs exit 0/no OOM and identical mapping stats (unique 15,794,351; multi 3,668,489; too short 460,963).

- default (auto 3 streams x 4 threads): wall 241 s; mapping 171 s; 387.10 M reads/hr; max RSS 106.7 GB; sampled GPU peak <=54%.
- `--num-threads 16`: wall 224 s; mapping 151 s; 436.36 M reads/hr; RSS 110.1 GB.
- `--num-threads 16 --num-streams-per-gpu 2 --gpuwrite --gpusort`: wall 209.5 s; mapping 138 s; 480.00 M reads/hr; RSS 110.8 GB; GPU peak 70%. Best on this host: mapping -19.3%, wall -13.1%, throughput +24.0% vs default.
- `--num-threads 128 --num-streams-per-gpu 1 --gpuwrite --gpusort`: wall 911 s; mapping 706 s; 85.92 M reads/hr; RSS 154.6 GB (near host limit); GPU peak 79%. 5.1x slower mapping than best: 128 threads overload 32 logical CPUs and 1 stream underutilizes. Community 128-thread recommendations assume larger CPU hosts.
- Community tuning yields only ~13% wall gain here; does not explain official 6.38-10.42 min vs CPU STAR 32m56s / our GPU 8m21s / local 4.7.1 default 66m07s. CPU thread/RAM, mode (plain vs STARsolo), version (4.7.1 vs 4.8.0), GPU count and official Perflab parameters remain confounders. Community evidence gathered: forum 277323 default 4-GPU 45min->5-7min but pipeline flags both 1.5h; nf-core/rnaseq #1739 real data ~4 days->10h with OOM caveat; Tracer/Superfluid L40S 50-67% runtime reduction, multi-GPU no benefit; forum 267677 BQSR CPU coupling, 278918 STAR 2.7.2a, 375099 GPU-STAR illegal access at ~1M collapsed junctions. Results/logs: K `results/parabricks_tune20m_20m/`, `results/THREE_WAY_GEMX_CPU_GPU_PB471.txt`.

## Single-window score bound: shadow only

Artifacts: hip_iter_2346/wcost2.patch (timing), wcost3.patch (bound), wcost2/stderr, wcost3/stderr and m5/wcost3/stderr. Use GPUBIO_BUILD_WIN_COST=1 at build and unset GPUBIO_SKIP_FREEGEN at run to capture all 16 threads. The CPU probe observes windows after coalescing and existing pruning. No GPU scoring or pruning was enabled by this probe.

500k timing-only run: 2,555,717 of 3,533,369 windows were single non-SJ candidates with a positive prior threshold and an emitted first transcript below it. They accounted for 45.51% of timed window thread work, not of wall time. The separate bound run examines up to 32 bases per side, takes the best prefix or the observed sum plus an all-match tail, and keeps the seed score. Counts below compare the first emitted score with that bound, including conservative fallback to INT_MAX when ineligible.

| Reads | Timed windows | Compared (classes 4–7) | Bound below threshold | Score above bound |
|---|---:|---:|---:|---:|
| 500k | 3,533,369 | 2,724,840 | 1,469,382 | 0 |
| 5M | 34,661,308 | 26,669,616 | 14,328,280 | 0 |

Both shadow runs passed vanilla Solo/SJ/non-timing statistics, as did the restored 500k build. These observations do not prove safe deletion: preserve transcript capacity, mate-score updates, ordering and tie handling. No speedup inferred from counts.

The clean diagnostic shows 57769 reads with n_a>512 costing 3877.22 of 6458.87 ms cumulative CPU stitch time. Prioritize reducing CPU visits to repetitive SA hits rather than raising GPU limits. For a conservative prefilter prototype, preserve anchor and SJ entries, strand handling, original order, multiplicities and offsets. Require a shadow comparison against actual CPU window membership before enabling any filtering; ambiguous cases must fall back. Reject codes 20 and 21 each combine multiple causes; labels are not counts of a single overflow type.
