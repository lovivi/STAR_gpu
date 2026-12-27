# Benchmark and validation summary

Test methods, datasets, and parity checks behind the numbers in the main [README](../../../README.md).

## Method

### Command line

Unless a row is marked `None` or `Unsorted`, bulk benchmarks use this heavy profile:

```bash
--outSAMtype BAM SortedByCoordinate \
--quantMode GeneCounts \
--chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions \
--peOverlapNbasesMin 12 --peOverlapMMp 0.1
```

The reference is upstream STAR 2.7.11b run with the same index, arguments, and `--runThreadN` on the same machine. STAR_gpu was tested with its default `--useMetal Yes` (and default `--fast No` for exact-parity runs).

STARsolo rows use `--soloType CB_UMI_Simple --soloCBlen 16 --soloUMIlen 12 --soloBarcodeReadLength 0` with the whitelist specified for each dataset, passing the cDNA read as mate 1 and the barcode read as mate 2. Outputs are `BAM Unsorted` (`S1`), `None` (`S2`), or `BAM Unsorted` plus chimeric detection (`S3`). These runs do not use `--outSAMtype SortedByCoordinate` unless noted.

### Parity levels

We use three levels of comparison. Reporting wall times only alongside L1/L2 parity (never GPU kernel time or fast-path hit counts alone):

| Level | What is compared | Pass criterion |
| :--- | :--- | :--- |
| L1 | Non-timing lines of `Log.final.out`, `SJ.out.tab`, `ReadsPerGene.out.tab`, sorted `Chimeric.out.junction` (when generated), and `Solo.out` matrices for STARsolo | Exact match (`diff`) |
| L2 | For each read name (`qname`), the set of BAM records compared as `(rname, pos, strand/flag bits without 0x100, CIGAR, NH, AS, NM)`. Ignores `0x100` primary/secondary choice, record order, and compression bytes. | 0 differing read names |
| L3 | Byte-for-byte BAM file comparison | Not required (multithreaded BGZF block boundaries and write order vary) |

Timings are end-to-end wall-clock time from process start to exit (including genome loading, mapping, and BAM sorting where enabled). Cold-index load costs are noted separately below.

## Datasets

| Type | Dataset | Reference / annotation | Read layout | Input size | Why it is included |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Synthetic | 32MB Tumor PE150 (500K to 32M pairs) | 32MB synthetic genome + GTF | PE150 | 0.5M–64M reads | Quick regression across memory tiers and chimeric settings |
| Yeast | `SRR30570751` (PRJNA1157774) | Ensembl 113 R64-1-1 | PE150 | 12,287,260 pairs | Repetitive rDNA and high multimapping |
| Plant | `SRR4420293` (PRJEB19974) | TAIR10 + Araport11 | PE100 | 16,473,386 pairs | 56.9% multi-locus reads, short introns |
| Mouse | `DRR091092` (PRJDB5724) | Ensembl 113 GRCm39 primary | PE100 | 11,623,542 pairs | PE100 chimeric detection and mate overlap |
| Human | HCC1395 391K and 2.17M cohort | GRCh38 + GENCODE v47 | PE150 | 390,607 / 2,167,693 pairs | 1-bp indel alternatives and GENCODE splicing |
| Human clinical | `SRR628584`, `SRR628582`, `SRR628589` (PRJNA182344) | GRCh38 full (HLA/alt/decoy) + GENCODE v50 | PE101 | 10.57M / 14.32M / 18.13M pairs | Microexons, multi-junction shifts, merged-pair overlap |
| STARsolo large | GEM-X melanoma (4 lanes) | GRCh38 + GENCODE v47 (`SAsparseD=1`) | 10x 3' (90 bp R2) | 746,942,959 reads | Full run with top-100k whitelist |
| STARsolo 3B | `SRR31868843` (10x 3B PBMC) | GRCh38 + GENCODE v47 (`SAsparseD=1`) | 10x 3' (90 bp R2) | 300,706,166 reads | Full run with 3M whitelist |

## Parity checks (default exact mode)

### 8-dataset suite (CUDA and Metal vs CPU)

Run on CPU (16T Linux / 10T M1 Max) and GPU with the heavy profile above. All eight datasets matched upstream STAR on L1 and L2 (`ReadsPerGene` diff 0, `SJ` diff 0, `Chimeric` diff 0, `Log.final` statistics equal).

| Dataset | Unique mapped | Multi-locus | Too many loci | Unmapped (mm / short / other) | BAM records compared (L2 diffs) |
| :--- | ---: | ---: | ---: | :--- | ---: |
| Yeast `SRR30570751` | 10,825,795 (88.11%) | 827,259 (6.73%) | 128,909 (1.05%) | 8,600 / 496,669 / 28 | 26,232,602 (0) |
| TAIR10 `SRR4420293` | 6,510,138 (39.52%) | 9,374,019 (56.90%) | 5,708 (0.03%) | 5,880 / 577,633 / 8 | 51,104,468 (0) |
| Mouse `DRR091092` | 10,171,829 (87.51%) | 823,696 (7.09%) | 34,593 (0.30%) | 17,026 / 510,642 / 65,756 | 24,397,936 (0) |
| Human `HCC1395_391k` | 372,043 (95.25%) | 9,554 (2.45%) | 70 (0.02%) | 1,965 / 6,970 / 5 | 792,226 (0) |
| Human `HCC1395_2.17M` | 2,040,797 (94.15%) | 47,351 (2.18%) | 347 (0.02%) | 10,502 / 68,663 / 33 | 4,320,768 (0) |
| Human `SRR628584` | 9,774,910 (92.44%) | 611,560 (5.78%) | 16,155 (0.15%) | 5,004 / 165,984 / 1,227 | 23,879,858 (0) |
| Human `SRR628582` | 13,179,358 (92.04%) | 868,924 (6.07%) | 6,244 (0.04%) | 5,204 / 257,246 / 1,502 | 32,422,606 (0) |
| Human `SRR628589` | 14,834,687 (81.84%) | 2,669,591 (14.73%) | 100,842 (0.56%) | 45,167 / 463,144 / 12,439 | 46,108,544 (0) |
| Total (8 datasets) | — | — | — | — | 209,259,008 (0) |

### Large-scale STARsolo (CUDA)

Both full-size STARsolo datasets matched upstream CPU STAR (`Log.final` mapping stats, `SJ.out.tab`, and `Solo.out` matrices at 0-DIFF):

| Dataset | Reads | L1 parity | Wall time (16T) |
| :--- | ---: | :--- | ---: |
| Full GEM-X melanoma (top 100k whitelist) | 746,942,959 | 0-DIFF | 494.2 s (main README table); a separate conservative-gate test measured 552 s under external host load |
| Full 3B PBMC (3M whitelist) | 300,706,166 | 0-DIFF | 334.7 s (main README table); conservative-gate run measured 380 s |

Cold index loading is much slower than warm-cache loading when reading a 25 GB SA from disk (e.g. HCC1395 391K cold load took 232.5 s before page-cache warming vs 37.31 s warm on CPU). All benchmark tables in `README.md` use warm page cache.

## `--fast Yes` results (relaxed mode)

With `--fast Yes` (allows multimapper tie and `0x100` label differences, while keeping novel-junction stitching on CPU):

| Workload | Platform | CPU wall (s) | `--fast Yes` wall (s) | Speedup | Difference from default S1 CPU run |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Human M72 10M, L2 (`BAM Sorted + GeneCounts`), 16T | RTX 4090 D (`SAsparseD=1` index) | 107.63 | 25.74 | 4.18× | 0 coordinate differences, 0 `ReadsPerGene` diff |
| Human M72 10M, heavy chimeric + `peOverlap` (L3 profile), 16T | RTX 4090 D | 153.67 | 30.82 (3 runs: 30.82, 31.17, 31.08) | 4.99× | ~2 ppm coordinate differences; 13 genes differ by 64 count reads total |
| Human M72 5M, L2, RX 9060 XT (`SAsparseD=3` index for both CPU and GPU), 8T | RX 9060 XT (`gfx1200`) | 68.53 | 23.49 | 2.92× | L1 (`Log` non-timing) equal to CPU on same S3 index |
| Human M72 5M, L2, RX 7800 XT (`SAsparseD=3` index for both CPU and GPU), 8T | RX 7800 XT (`gfx1101`) | 63.93 | 24.58 | 2.60× | L1 equal to CPU on same S3 index |

With default `--fast No` on the same 16 GB AMD cards and `SAsparseD=3` index (same index for CPU and GPU), exact parity holds (`0-DIFF` on `Log`/`SJ`/`ReadsPerGene`):

- RX 9060 XT: L2 24.69 s vs 68.53 s CPU (2.78×, 8 threads) and 16.54 s vs 44.65 s (2.70×, 16 threads).
- RX 7800 XT: L2 25.49 s vs 63.93 s CPU (2.51×, 8 threads) and 20.18 s vs 42.99 s (2.13×, 16 threads).
