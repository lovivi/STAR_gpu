# STAR_gpu 核心测试数据集、测试方法与完整对比总表（截至 v0.1.6）

## 1. 测试方法（统一口径）

### 1.1 标准命令行参数（全功能重负载模式）
除特别注明 `None` / `Unsorted` 外，跨物种真实数据集均开启临床与转录组最复杂的完整参数组合：

```bash
--runThreadN 16 \              # AMD 验证机为 8T（9800X3D 8C/16T）
--outSAMtype BAM SortedByCoordinate \
--quantMode GeneCounts \
--chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions \
--peOverlapNbasesMin 12 --peOverlapMMp 0.1
```
- 对照组：上游原版 STAR `2.7.11b`（同参数、同索引、同线程数）。
- 实验组：`STAR_gpu`（默认 `--useMetal Yes`），覆盖 NVIDIA CUDA（RTX 4090 D / sm_89）与 AMD HIP（RX 7900 XTX / gfx1100）。

### 1.2 一致性分层定义（严格 0-DIFF，不接受概率性/近似一致）
| 层级 | 校验内容 | 工具 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **L1（定量/统计）** | `ReadsPerGene.out.tab`、`SJ.out.tab`、排序后 `Chimeric.out.junction`、`Log.final.out` 关键映射统计 | `diff -u` 逐行精确比对 | **严格 `0-DIFF`** |
| **L2（比对集合）** | 每条 `qname` 对应的全部 BAM 记录集合 `(chr, 1-based pos, mate/strand bits, CIGAR, NH, AS, nM)`（忽略 `0x100` 主次标记、`HI` 排列次序） | `compare_bam_l2.py` / `check_l2_bam.cpp` | **`canonical_diff_qnames = 0`** |
| **L3（字节/压缩流）** | BGZF 压缩块字节、记录写出先后次序 | 二进制 `cmp` | 不要求一致（多线程压缩与次序差异） |
| **STARsolo** | `Solo.out/` 全部矩阵与统计文件、`SJ.out.tab`、`Log.final.out` | `diff -qr` | **严格 `0-DIFF`** |

### 1.3 计时口径
1. **加载基因组**（`loading genome`，大索引受磁盘/页缓存影响）；
2. **纯映射**（`started mapping` → `finished mapping`，对应 `[MetalTimer] loopTotal`）；
3. **映射+排序写盘**（`started mapping` → `finished successfully`）。
> 纪律：不用 GPU kernel 时间或 fast-hit 覆盖率冒充端到端加速比；本机 CUDA 重负载测试期间存在外部进程负载时单独注明，不与 Mac 冷/热缓存时间直接横向比较。

---

## 2. 核心测试数据集总览

| 类别 | 数据集 | 索引 / 注释 | 读长布局 | 输入规模 | 主要覆盖的边界场景 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **合成/回归** | 32MB Tumor PE150（500K / 2M / 8M / 32M reads） | 32MB 合成基因组 + GTF sjdb | PE150 | 0.5M – 64M reads | Tier 1/2A/2B 显存分档、peOverlap、Chimeric、快速回归 |
| **真菌** | `SRR30570751` / PRJNA1157774 | Ensembl 113 R64-1-1（17 chr，14 MB） | PE150 | 12,287,260 pairs | 高重复 rDNA、novel-vs-contiguous 等分多映射、too-many loci |
| **植物** | `SRR4420293` / PRJEB19974 | TAIR10 + Araport11（7 chr，140 MB） | PE100 | 16,473,386 pairs | 短读长 PE100、高比例多映射（56.9%）、小内含子 |
| **小鼠** | `DRR091092` / PRJDB5724 | Ensembl 113 GRCm39 primary（61 chr，2.7 GB） | PE100 | 11,623,542 pairs | 4-bin anchor proximity、PE100 嵌合/peOverlap |
| **人类 dev** | HCC1395_T1_391k / cohort_2.17M | GRCh38 primary + GENCODE v47（194 chr，3.1 GB） | PE150 | 390,607 / 2,167,693 pairs | 1-bp indel 备选（75M1I75M vs 151M 5MM）、GENCODE v47 剪接 |
| **人类临床** | `SRR628584` / `SRR628582` / `SRR628589` / PRJNA182344 | GRCh38 full（3366 HLA/alt/decoy，4.0 GB）+ v50 | PE101 | 10.57M / 14.32M / 18.13M pairs | 2-splice shift、微外显子、peOverlap 合并查询 window prune、read-through skip |
| **STARsolo 大规模** | GEM-X Melanoma（4 lanes） | GRCh38 + GENCODE v47（SAsparseD=1） | 10x 3' PE150 (90bp R2) | **746,942,959 reads** | 全量 GEM-X top100k whitelist、`n_um1<=2` gate2 |
| **STARsolo 3B** | `SRR31868843`（10x 3B PBMC） | 同上 | 10x 3' PE150 (90bp R2) | **300,706,166 reads** | 3M whitelist、SE spliced 7-piece gate |

---

## 3. Mac 8 数据集严格 0-DIFF 审计总表（85,961,676 reads / 209,259,008 BAM recs）

统一重负载参数（BAM Sorted + GeneCounts + Chimeric + peOverlap）。CUDA/HIP（16T）与 Mac Metal 后端均对原版 CPU STAR `2.7.11b` 参考输出达成 **L1 + L2 100% 0-DIFF**：

| # | 数据集 | Uniquely Mapped | Multi-Loci | Too Many Loci | Unmapped MM / Short / Other | `ReadsPerGene` diff | `SJ` diff | `Chimeric` diff | `Log` 统计 | **L2 BAM 记录数（diff）** |
| :-: | :--- | :---: | :---: | :---: | :---: | :-: | :-: | :-: | :-: | :---: |
| 1 | Yeast `SRR30570751` | 10,825,795 (88.11%) | 827,259 (6.73%) | 128,909 (1.05%) | 8,600 / 496,669 / 28 | **0** | **0** | **0** | 全等 | 26,232,602 (**0**) |
| 2 | TAIR10 `SRR4420293` | 6,510,138 (39.52%) | 9,374,019 (56.90%) | 5,708 (0.03%) | 5,880 / 577,633 / 8 | **0** | **0** | **0** | 全等 | 51,104,468 (**0**) |
| 3 | Mouse `DRR091092` | 10,171,829 (87.51%) | 823,696 (7.09%) | 34,593 (0.30%) | 17,026 / 510,642 / 65,756 | **0** | **0** | **0** | 全等 | 24,397,936 (**0**) |
| 4 | Human `HCC1395_391k` | 372,043 (95.25%) | 9,554 (2.45%) | 70 (0.02%) | 1,965 / 6,970 / 5 | **0** | **0** | **0** | 全等 | 792,226 (**0**) |
| 5 | Human `HCC1395_2.17M` | 2,040,797 (94.15%) | 47,351 (2.18%) | 347 (0.02%) | 10,502 / 68,663 / 33 | **0** | **0** | **0** | 全等 | 4,320,768 (**0**) |
| 6 | Human `SRR628584` | 9,774,910 (92.44%) | 611,560 (5.78%) | 16,155 (0.15%) | 5,004 / 165,984 / 1,227 | **0** | **0** | **0** | 全等 | 23,879,858 (**0**) |
| 7 | Human `SRR628582` | 13,179,358 (92.04%) | 868,924 (6.07%) | 6,244 (0.04%) | 5,204 / 257,246 / 1,502 | **0** | **0** | **0** | 全等 | 32,422,606 (**0**) |
| 8 | Human `SRR628589` | 14,834,687 (81.84%) | 2,669,591 (14.73%) | 100,842 (0.56%) | 45,167 / 463,144 / 12,439 | **0** | **0** | **0** | 全等 | 46,108,544 (**0**) |
| **总计** | **4 物种 / 8 数据集** | — | — | — | — | **0** | **0** | **0** | **全等** | **209,259,008（0）** |

---

## 4. NVIDIA CUDA（RTX 4090 D 16T）全量与回归对比表

### 4.1 Mac 8 数据集（最终保守门禁版 `STAR_gpu`）

| 数据集 | L1 / L2 | qnames 数 | L2 diff | 本地 16T Wall* | Tier-2/3 fast-hit | 说明 |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Yeast `SRR30570751` | 0-DIFF | 11,653,054 | 0 | 149 s | 7,402,249 | 高重复 read 回退 CPU 后精确一致 |
| TAIR10 `SRR4420293` | 0-DIFF | 15,884,157 | 0 | 716 s | 0（CPU chimeric） | 重嵌合配置走 CPU 精确路径 |
| Mouse `DRR091092` | 0-DIFF | 10,995,525 | 0 | 66 s | 0（CPU chimeric） | 同上 |
| HCC1395 391k | 0-DIFF | 381,597 | 0 | 7 s | 61,279 | — |
| HCC1395 2.17M | 0-DIFF | 2,088,148 | 0 | 13 s | 342,249 | direct-unique 仅允许 0-MM |
| SRR628584 | 0-DIFF | 10,386,470 | 0 | 51 s | 0（CPU chimeric） | 修复 peOverlap window prune 缺失的 11 条嵌合 |
| SRR628582 | 0-DIFF | 14,048,282 | 0 | 42 s | 0（CPU chimeric） | — |
| SRR628589 | 0-DIFF | 17,504,278 | 0 | 66 s | 0（CPU chimeric） | — |

\* 本地测试期间有外部负载，Wall 仅供记录；计数与 fast-hit 为确定性不变量。


### 4.1b Linux CPU 16T baseline fill (2026-12-22, same strict CLI)

原版 `STAR_cpu` 2.7.11b 在 9950X 16T（WSL2，32 vCPU 配置下固定 `--runThreadN 16`）补跑的同口径基线（`--limitBAMsortRAM 4000000000` 与 Mac 基准一致）；HCC/PRJNA500k 为热缓存口径：

| 数据集 | Wall (E2E map+sort) | Mapping speed | 日志目录 |
| :--- | ---: | ---: | :--- |
| Yeast `SRR30570751` (strict CLI) | 282.34 s | 157.42 M/hr | `/mnt/highspeeddata/linux_cpu_baseline_fill/yeast/` |
| TAIR10 `SRR4420293` (strict CLI) | 673.00 s | 88.38 M/hr | `/mnt/highspeeddata/linux_cpu_baseline_fill/tair/` |
| Mouse `DRR091092` (strict CLI) | 276.57 s | 410.24 M/hr | `/mnt/highspeeddata/linux_cpu_baseline_fill/mouse/` |
| HCC1395 391k (strict CLI, warm) | 37.31 s | 66.96 M/hr | `/mnt/highspeeddata/linux_cpu_baseline_fill/hcc391k_warm/` |
| HCC1395 2.17M (strict CLI, warm) | 71.01 s | 200.09 M/hr | `/mnt/highspeeddata/linux_cpu_baseline_fill/hcc217m_warm/` |
| PRJNA500k (strict CLI, warm) | 30.34 s | 163.64 M/hr | `/mnt/highspeeddata/linux_cpu_baseline_fill/prjna500k_warm/` |

冷索引首次加载额外耗时：HCC391k 冷 232.50 s vs 热 37.31 s；PRJNA500k 冷 33.29 s vs 热 30.34 s（28.6 GB 索引冷读约 143 MB/s）。

### 4.2 大规模 STARsolo 与本地回归（v0.1.6 最终门禁 vs v0.1.4 参考 / CPU）

| 数据集 | 规模 | 一致性 | v0.1.4 fast-hit | v0.1.6 fast-hit | 变化 | 耗时参考 |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| **Full GEM-X**（top100k） | 746,942,959 reads | `Log` / `SJ` / `Solo.out` **0-DIFF** | 252,467,639 | 252,467,626 | −13（≈0%） | 552 s（GPU kernel 194.3 s，外部负载下） |
| **Full 3B**（3M whitelist） | 300,706,166 reads | `Log` / `SJ` / `Solo.out` **0-DIFF** | 179,513,944 | 179,513,879 | −65（−0.00004%） | 380 s（GPU kernel 140.8 s，外部负载下） |
| 32MB 500K（None / SAM / BAMsort） | 500K pairs | CPU vs GPU L1 **0-DIFF** | 393,838 | 391,137 | −0.69% | GPU 2.1–3.1 s vs CPU 3.8–4.2 s |
| 32MB 2M（BAM Sorted） | 2M pairs | L1 + BAM L2 **0-DIFF** | 1,575,352 | 1,564,548 | −0.69% | GPU 3.2 s vs CPU 11.6 s |
| solo500k（3M whitelist） | 500K pairs | `Solo.out` / `SJ` / `Log` **0-DIFF** | 298,888 | 298,888 | 0 | GPU 13.2 s vs CPU 53.7 s |
| PRJNA500k（临床参数） | 500K pairs | L1 + BAM L2 **0-DIFF** | 0 | 0 | 0 | GPU 7.8 s |
| 32M PE150 Clean（历史无嵌合 BAMsort 场景） | 64M reads | 100% 0-DIFF + BAM_BODY DELTA=0 | — | — | — | 曾测得 E2E 11.42× / core 15.88× |

---

## 5. AMD HIP（RX 7900 XTX 24GB / gfx1100，9800X3D 8T，ROCm 7.2.4）实测对比表

人类数据使用远程构建的 GRCh38 v50 `SAsparseD=2`（19 GB，适配 24 GB 显存），CPU 与 HIP 同索引、同 8T 对比：

| 测试项 | CPU 8T Wall | HIP 8T Wall | 加速比 | 0-DIFF 证据 | HIP fast-hit |
| :--- | ---: | ---: | ---: | :--- | ---: |
| 算子 parity（sparseD=1/2 × Tier1/2A/2B + overflow） | — | — | — | 100% 0-DIFF；20,000/20,000 overflow 拦截 | 59.2% / 60.2% |
| 32MB 500K（None / SAM / BAMsort） | 4.38 / 4.28 s | 1.30 / 1.38 / 1.21 s | 3.36× / 3.10× | SJ/Gene/Chimeric/SAM body 0-DIFF | 391,137（同 CUDA） |
| 32MB 2M（None / BAMsort / Tier2A / Tier2B） | 13.06 s | 2.20 / 2.46 / 2.68 / 2.85 s | 5.95× / 5.32× / 4.88× / 4.59× | L1 + BAM L2 diff=0（499,998） | 1,564,548（同 CUDA） |
| solo500k（top 3M） | 28.74 s | 14.68 s | 1.96× | Solo/SJ/Log 0-DIFF | 266,708 |
| PRJNA500k（临床参数） | 34.08 s | 10.45 s | 3.26× | L1 + BAM L2 diff=0（496,103） | 0（CPU chimeric） |
| GEM-X 20M（top100k） | 95.53 s | 32.15 s | 2.97× | Solo/SJ/Log 0-DIFF | 7,103,171 |
| Yeast 全量（None） | 212.74 s | 60.58 s | 3.51× | SJ/Gene/Log 0-DIFF | 8,594,351 |
| **Yeast 全量（Mac 严格重负载 CLI）** | **449 s** | **238 s** | **1.89×** | **L1 + BAM L2 diff=0（11,653,054）** | **7,402,249（同 CUDA）** |
| TAIR10 全量（None） | 260 s | 74 s | 3.51× | SJ/Gene/Log 0-DIFF | 2,070,238 |

---

## 6. 附：Mac M1 Max Metal 后端原始基准（2026-12-17 报告，10T）

供跨平台参考（Apple M1 Max 64GB 统一内存，M1 Max Metal 后端，非 CUDA/HIP 数据）：

| 数据集 | Vanilla 纯映射 | Metal 纯映射 | 纯映射加速 | Vanilla 映射+排序 | Metal 映射+排序 | 映射+排序加速 | 快路径总覆盖率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Yeast `SRR30570751` | 651.0 s | 137.5 s | 4.74× | 661 s | 152 s | 4.35× | 69.16% |
| TAIR10 `SRR4420293` | 1857.0 s | 171.4 s | 10.83× | 1880 s | 199 s | 9.45× | 53.41% |
| Mouse `DRR091092` | 204.0 s | 35.8 s | 5.70× | 218 s | 57 s | 3.82× | 63.94% |
| HCC1395 391k | 9.0 s | 2.4 s | 3.78× | 11 s | 4 s | 2.75× | 50.07% |
| HCC1395 2.17M | 54.0 s | 9.3 s | 5.83× | 57 s | 13 s | 4.38× | 49.11% |
| SRR628584（热缓存） | 194.0 s | 21.5 s | 9.01× | 217 s | 29 s | 7.48× | 62.39% |
| SRR628582 | 185.0 s | 30.4 s | 6.09× | 195 s | 41 s | 4.76× | 55.56% |
| SRR628589 | 284.0 s | 69.8 s | 4.07× | 296 s | 82 s | 3.61× | 51.46% |

---

## 7. 已知边界与未覆盖项

1. **重嵌合短读长配置**：在 `--chimSegmentMin 15 --chimOutType Junctions` + PE100/PE101 的临床/TAIR/小鼠参数下，CUDA/HIP 为保护严格 0-DIFF，多数 read 自动回退 CPU 精确嵌合检测（fast-hit 可为 0），此时端到端速度接近 CPU 是预期行为。
2. **AMD 未覆盖规模**：受 24 GB 显存与 4h 窗口限制，AMD 端未传输 747M 全量 GEM-X / 3B 及 26 GB S1 索引；CDNA（MI210/MI300）与 RDNA2 未实测。
3. **19 项 CLI 参数矩阵**：覆盖 STARsolo、2-pass、BAM 排序、嵌合、`--useMetal No` 等开关，全部 L1/L2 0-DIFF。
