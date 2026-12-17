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

The clean diagnostic shows 57769 reads with n_a>512 costing 3877.22 of 6458.87 ms cumulative CPU stitch time. Prioritize reducing CPU visits to repetitive SA hits rather than raising GPU limits. For a conservative prefilter prototype, preserve anchor and SJ entries, strand handling, original order, multiplicities and offsets. Require a shadow comparison against actual CPU window membership before enabling any filtering; ambiguous cases must fall back. Reject codes 20 and 21 each combine multiple causes; labels are not counts of a single overflow type.
