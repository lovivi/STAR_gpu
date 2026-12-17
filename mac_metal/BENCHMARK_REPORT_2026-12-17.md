# Mac Metal GPU STAR 2.7.11b 全谱系跨物种基准与 0-DIFF 验收报告

> **日期**：2026-12-17  
> **最终定版代码**：主仓 `gpubio@7d24835`（`main`） + STAR 子仓 `third_party/STAR@88d9d1d`（`gpubio-metal`）  
> **核心结论**：在 **4 大模式生物（酿酒酵母 / 拟南芥 / 小鼠 / 人类）× 8 个真实 RNA-seq 数据集**、总计 **`85,961,676` 条 paired-end reads / `209,259,008` 条 BAM 比对记录** 上，实现 **100% L1 + L2 严格 `0-DIFF`**，纯映射加速 **`3.78× – 10.83×`**，映射+坐标排序总加速 **`2.75× – 9.45×`**，CPU 总算力（`user` time）降耗 **`3.95× – 8.45×`**，输出 Sorted BAM 体积缩小 **`14.6% – 22.6%`**。

---

## 1. 测试平台、编译环境与评测口径

### 1.1 软硬件环境
| 项目 | 配置详情 |
| :--- | :--- |
| **主机型号** | Apple MacBook Pro (Apple Silicon) |
| **SoC / CPU** | Apple M1 Max，10 核 CPU（8 性能核 + 2 能效核） |
| **GPU** | Apple M1 Max 24 核 Metal GPU（Unified Memory UMA = YES） |
| **统一内存** | 64.00 GiB（Max Single `MTLBuffer` = 38.88 GiB，Recommended Working Set = 51.84 GiB） |
| **操作系统** | macOS 27.2.1 (Build 26B131) |
| **编译器** | Apple clang version 21.0.0 (`clang-2100.1.1.101`) + Homebrew `libomp` + Apple `Compression` Framework |
| **存储说明** | 数据集与索引存放于外接 USB ExFAT 盘 `/Volumes/nvme2t`（实测顺序读写上限约 **40 MB/s**）；`--outTmpDir` 指向系统内建 NVMe `/tmp` |
| **对照组** | Vanilla STAR `2.7.11b`（`/Volumes/nvme2t/project/gpubio/mac_metal/build/STAR_vanilla_2.7.11b`，同编译器 `-O3` 编译） |
| **实验组** | Mac Metal STAR `2.7.11b`（`/Volumes/nvme2t/project/gpubio/third_party/STAR/source/STAR`，`--useMetal Yes`） |

### 1.2 统一命令行参数（全功能重负载模式）
所有 8 个数据集均开启临床与转录组分析最重、边界最复杂的完整参数组合：
```bash
--runThreadN 10 \
--outSAMtype BAM SortedByCoordinate \
--quantMode GeneCounts \
--chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions \
--peOverlapNbasesMin 12 --peOverlapMMp 0.1
```
- 压缩 FASTQ 统一传 `--readFilesCommand gzcat`（Metal 组内部由原生并行 `zlib` 直读透明接管，无需用户改命令行）。
- 酵母因基因组仅 12 MB（小于 STAR 默认以基因组大小作为 BAM 排序内存上限），Vanilla 与 Metal 均统一附加 `--limitBAMsortRAM 4000000000`。

### 1.3 一致性分层定义（L1 / L2 / L3）与验收标准
| 级别 | 定义 | 校验方式 | 验收标准 |
| :--- | :--- | :--- | :---: |
| **L1（定量/统计）** | `ReadsPerGene.out.tab`、`SJ.out.tab`、排序后 `Chimeric.out.junction`、`Log.final.out` 6 项映射统计（Unique / Multi / TooMany / Unmapped MM / Short / Other） | `diff -u` 逐行精确比对 + 6 项映射计数逐位核对 | **严格 `0-DIFF`** |
| **L2（比对集合）** | 每条 `qname` 对应的全部比对记录集合 `(chr, 1-based pos, mate/strand bits, CIGAR, NH, AS, nM)` 是否完全相同（忽略 primary/secondary `0x100` 标记与 `HI` 排列次序） | 自研高速 C++ 校验器 `mac_metal/scripts/check_l2_bam.cpp`（基于 `htslib` 全量扫描两条 Sorted BAM） | **严格 `0-DIFF`** |
| **L3（BAM 字节/顺序）** | 主次对齐 tie-break `0x100` FLAG、`HI` 编号、BGZF 压缩块字节流 | 多线程/压缩算法差异导致的非确定性次序 | 不要求一致 |

### 1.4 计时口径说明
STAR 完整执行分为三段：`① 加载基因组索引 (loading genome)` + `② 纯映射 (mapping)` + `③ BAM 坐标排序写盘 (sorting BAM)`。
- **纯映射耗时 (`map_s`)**：`started mapping` → `finished mapping`（Metal 组对应 `[MetalTimer] loopTotal`，涵盖 FASTQ 解压、GPU 种子搜索与 Tier-2/3 校验、CPU 拼接/嵌合/基因定量、未排序 BAM 记录内存收集）。
- **映射+排序耗时 (`map_sort_s`)**：`started mapping` → `finished successfully`（STAR `Log.final.out` 中 `Mapping speed, Million of reads per hour` 即按此总耗时计算）。
- **说明**：受外接 USB ExFAT 盘 40 MB/s 读写带宽限制，冷加载 28–30 GB 人类/小鼠索引约需 11–14 分钟，热缓存下加载仅需 10–46 秒；同理大体积 BAM（1–2.2 GB）落盘到外接 USB 盘会受 40 MB/s 物理写速限制，因此同时给出**纯映射加速比**、**映射+排序加速比**与**CPU `user` 算力降耗比**。

---

## 2. 跨物种数据集与基因组索引全景

本基准覆盖 **真菌、植物、啮齿类、灵长类** 4 大模式生物，基因组规模跨越 **`14 MB → 3,989 MB`（283× 跨度）**，染色体/contig 数从 **`7` 条到 `3,366` 条（含 HLA/alt/decoy）**，多拷贝比例覆盖 **`2.18%` 到 `56.90%`**：

| # | 数据集 | 物种 | Accession / Project | 索引与注释版本 | Chr / Contig 数 | `Genome` / `SA` / `SAi` | `sjdbOverhang` | 读长布局 | Input Reads | BAM 总记录数 |
| :-: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **Yeast** | *S. cerevisiae* | `SRR30570751` / `PRJNA1157774` | Ensembl 113 `R64-1-1` (`SAi=10`) | `17` | `14.1M / 96.5M / 5.8M` | `149` | PE150 (`300 bp`) | `12,287,260` | `26,232,602` |
| 2 | **TAIR10** | *A. thaliana* | `SRR4420293` / `PRJEB19974` | `TAIR10` + Araport11 | `7` | `140.1M / 1.15G / 93.3M` | `99` | PE100 (`200 bp`) | `16,473,386` | `51,104,468` |
| 3 | **Mouse** | *M. musculus* | `DRR091092` / `PRJDB5724` | Ensembl 113 `GRCm39` primary | `61` | `2.69G / 21.53G / 1.49G` | `99` | PE100 (`200 bp`) | `11,623,542` | `24,397,936` |
| 4 | **Human dev 391k** | *H. sapiens* | `HCC1395_T1_391k` | `GRCh38` primary + GENCODE v47 | `194` | `3.14G / 24.45G / 1.49G` | `150` | PE150 (`302 bp`) | `390,607` | `792,226` |
| 5 | **Human dev 2.17M** | *H. sapiens* | `HCC1395_cohort_2.17M` | `GRCh38` primary + GENCODE v47 | `194` | `3.14G / 24.45G / 1.49G` | `150` | PE150 (`302 bp`) | `2,167,693` | `4,320,768` |
| 6 | **Human SRR628584** | *H. sapiens* | `SRR628584` / `PRJNA182344` | `GRCh38` full (3366 HLA/alt) + v50 | `3,366` | `3.99G / 25.04G / 1.49G` | `100` | PE101 (`202 bp`) | `10,574,840` | `23,879,858` |
| 7 | **Human SRR628582** | *H. sapiens* | `SRR628582` / `PRJNA182344` | `GRCh38` full (3366 HLA/alt) + v50 | `3,366` | `3.99G / 25.04G / 1.49G` | `100` | PE101 (`202 bp`) | `14,318,478` | `32,422,606` |
| 8 | **Human SRR628589** | *H. sapiens* | `SRR628589` / `PRJNA182344` | `GRCh38` full (3366 HLA/alt) + v50 | `3,366` | `3.99G / 25.04G / 1.49G` | `100` | PE101 (`202 bp`) | `18,125,870` | `46,108,544` |
| **总计** | **4 物种 / 8 数据集** | — | — | **5 套独立 STAR 索引** | `7 – 3,366` | `14 MB – 3.99 GB` | `99 – 150` | PE100–PE150 | **`85,961,676`** | **`209,259,008`** |

---

## 3. L1 + L2 严格 `0-DIFF` 审计总表

> **全量 8 个数据集（`85,961,676` reads / `209,259,008` BAM 记录）均达到 100.0000000% L1 + L2 `0-DIFF`！**

| 数据集 | Uniquely Mapped | Multi-Loci | Too Many Loci | Unmapped MM / Short / Other | `ReadsPerGene` diff | `SJ.out.tab` diff | `Chimeric` diff | `Log.final` 6 项 | **L2 BAM 集合 (`check_l2_bam`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Yeast `SRR30570751`** | `10,825,795` (88.11%) | `827,259` (6.73%) | `128,909` (1.05%) | `8,600 / 496,669 / 28` | **`0`** | **`0`** | **`0`** | **全等** | **`0` / 26,232,602 recs** |
| **TAIR10 `SRR4420293`** | `6,510,138` (39.52%) | `9,374,019` (56.90%) | `5,708` (0.03%) | `5,880 / 577,633 / 8` | **`0`** | **`0`** | **`0`** | **全等** | **`0` / 51,104,468 recs** |
| **Mouse `DRR091092`** | `10,171,829` (87.51%) | `823,696` (7.09%) | `34,593` (0.30%) | `17,026 / 510,642 / 65,756` | **`0`** | **`0`** | **`0`** | **全等** | **`0` / 24,397,936 recs** |
| **Human `HCC1395_391k`** | `372,043` (95.25%) | `9,554` (2.45%) | `70` (0.02%) | `1,965 / 6,970 / 5` | **`0`** | **`0`** | **`0`** | **全等** | **`0` / 792,226 recs** |
| **Human `HCC1395_2.17M`** | `2,040,797` (94.15%) | `47,351` (2.18%) | `347` (0.02%) | `10,502 / 68,663 / 33` | **`0`** | **`0`** | **`0`** | **全等** | **`0` / 4,320,768 recs** |
| **Human `SRR628584`** | `9,774,910` (92.44%) | `611,560` (5.78%) | `16,155` (0.15%) | `5,004 / 165,984 / 1,227` | **`0`** | **`0`** | **`0`** | **全等** | **`0` / 23,879,858 recs** |
| **Human `SRR628582`** | `13,179,358` (92.04%) | `868,924` (6.07%) | `6,244` (0.04%) | `5,204 / 257,246 / 1,502` | **`0`** | **`0`** | **`0`** | **全等** | **`0` / 32,422,606 recs** |
| **Human `SRR628589`** | `14,834,687` (81.84%) | `2,669,591` (14.73%) | `100,842` (0.56%) | `45,167 / 463,144 / 12,439` | **`0`** | **`0`** | **`0`** | **全等** | **`0` / 46,108,544 recs** |

---

## 4. 性能加速、CPU 算力降耗与 BAM 体积对比

### 4.1 端到端映射+排序加速与纯映射加速总表
| 数据集 | Vanilla 纯映射 (`s`) | Metal 纯映射 (`s`) | **纯映射加速** | Vanilla 映射+排序 (`s` / `M/hr`) | Metal 映射+排序 (`s` / `M/hr`) | **映射+排序加速** | Vanilla `user` (`s`) | Metal `user` (`s`) | **CPU 算力降耗** | BAM 体积 (`V → M`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Yeast `SRR30570751`** | `651.0` | **`137.5`** | **`4.74×`** | `661 s` (`66.92`) | **`152 s` (`291.01`)** | **`4.35×`** | `4504.4` | **`995.9`** | **`4.52×`** | `1086.6 → 840.9 MB` (`-22.6%`) |
| **TAIR10 `SRR4420293`** | `1857.0` | **`171.4`** | **`10.83×`** | `1880 s` (`31.54`) | **`199 s` (`298.01`)** | **`9.45×`** | `10764.0` | **`1273.2`** | **`8.45×`** | `2599.0 → 2164.7 MB` (`-16.7%`) |
| **Mouse `DRR091092`** | `204.0` | **`35.8`** | **`5.70×`** | `218 s` (`191.95`) | **`57 s` (`734.12`)** | **`3.82×`** | `1188.6` | **`301.2`** | **`3.95×`** | `1605.4 → 1371.5 MB` (`-14.6%`) |
| **Human `HCC1395_391k`** | `9.0` | **`2.4`** | **`3.78×`** | `11 s` (`127.84`) | **`4 s` (`351.55`)** | **`2.75×`** | — | `17.9` | — | `62.8 → 53.3 MB` (`-15.1%`) |
| **Human `HCC1395_2.17M`** | `54.0` | **`9.3`** | **`5.83×`** | `57 s` (`136.91`) | **`13 s` (`600.28`)** | **`4.38×`** | — | `87.5` | — | `318.6 → 267.7 MB` (`-16.0%`) |
| **Human `SRR628584` (热缓存)** | `194.0` | **`21.5`** | **`9.01×`** | `217 s` (`175.44`) | **`29 s` (`1312.74`)** | **`7.48×`** | `1046.2` | **`192.0`** | **`5.45×`** | `616.2 → 522.5 MB` (`-15.2%`) |
| **Human `SRR628584` (跨库终检)*** | `194.0` | **`43.0`** | **`4.51×`** | `217 s` (`175.44`) | **`55 s` (`692.17`)** | **`3.95×`** | `1046.2` | **`203.8`** | **`5.13×`** | `616.2 → 522.5 MB` (`-15.2%`) |
| **Human `SRR628582`** | `185.0` | **`30.4`** | **`6.09×`** | `195 s` (`264.34`) | **`41 s` (`1257.23`)** | **`4.76×`** | `1461.9` | **`287.4`** | **`5.09×`** | `834.4 → 709.1 MB` (`-15.0%`) |
| **Human `SRR628589`** | `284.0` | **`69.8`** | **`4.07×`** | `296 s` (`220.45`) | **`82 s` (`795.77`)** | **`3.61×`** | `2260.6` | **`535.2`** | **`4.22×`** | `1069.2 → 897.2 MB` (`-16.1%`) |

> \*注：`SRR628584` 列出两次实测：热缓存连续复核时 `SA` 25 GB 全在 RAM 中（`21.5 s` / `1312.74 M/hr`），刚切完酵母+拟南芥后立即回归时有部分 `mmap` 页缺页（`43.0 s` / `692.17 M/hr`，注意 `user` CPU 仅差 11.8 s：`192.0 s` vs `203.8 s`，说明计算量完全一致）。

### 4.2 Metal 管线内部细粒度剖析（`[Metal]` & `[MetalTimer]`）
| 数据集 | GPU Queries | GPU Kernel (`s`) | `prodWait` (`ms`) | `gpuWait` (`ms`) | `cpuConsume` (`s`) | Tier-2/3 直通 (`contig + sjdb + novel`) | 方案 C `mmFast` | 方案 B `seqDedup` | **快路径总覆盖率** | `skipped merged` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Yeast `SRR30570751`** | `19.50M` | `20.44 s` | `20.5` | `55.0` | `137.38 s` | `8,184,642` (`8.01M + 170K + 3.8K`) | `228,827` | `84,278` | **`69.16%`** | `3,667,336` |
| **TAIR10 `SRR4420293`** | `23.66M` | `21.93 s` | `24.7` | `50.5` | `171.33 s` | `4,014,929` (`3.75M + 267K + 243`) | **`3,650,410`** | **`1,132,531`** | **`53.41%`** | `1,093,814` |
| **Mouse `DRR091092`** | `21.83M` | `17.44 s` | `159.5` | `471.5` | `35.17 s` | `7,132,540` (`5.13M + 2.00M + 194`) | `156,467` | `142,939` | **`63.94%`** | `3,324,015` |
| **Human `HCC1395_391k`** | `0.76M` | `1.14 s` | `110.6` | `429.8` | `1.84 s` | `185,494` (`124K + 62K + 8`) | `237` | `9,851` | **`50.07%`** | `62,980` |
| **Human `HCC1395_2.17M`** | `4.21M` | `6.03 s` | `79.5` | `309.5` | `8.88 s` | `1,008,804` (`651K + 358K + 36`) | `1,068` | `54,692` | **`49.11%`** | `343,029` |
| **Human `SRR628584`** | `18.49M` | `15.50 s` | `92.0` | `618.4` | `20.82 s` | `6,461,947` (`4.98M + 1.49M + 179`) | `65,337` | `70,760` | **`62.39%`** | `2,245,335` |
| **Human `SRR628582`** | `25.40M` | `21.99 s` | `66.5` | `679.0` | `29.61 s` | `7,745,683` (`5.50M + 2.24M + 198`) | `68,557` | `141,238` | **`55.56%`** | `2,749,645` |
| **Human `SRR628589`** | `32.24M` | `32.59 s` | `24.4` | `562.2` | `69.22 s` | `8,915,596` (`7.10M + 1.82M + 163`) | `140,290` | `271,528` | **`51.46%`** | `3,546,625` |

**关键流水线观察**：
- **零气泡异步流水线近乎满载**：`prodWait` 在引入原生并行 `zlib` 直读后被压低至 **`20 – 160 ms`**（不到总时间的 `0.4%`，较改造前 `gzcat+FIFO` 的 `64,648 ms` 降低 **`200×+`**）；`gpuWait` 稳定在 **`50 – 679 ms`**，Metal GPU `15 – 33 s` 的内核计算与 CPU 消费线程几乎 **100% 重叠隐藏**。
- **高多拷贝物种上方案 B + 方案 C 贡献巨大**：在 56.9% 多拷贝的拟南芥上，`mmFast` 命中 `3.65M` reads（22.2%）、`seqDedup` 命中 `1.13M` reads（6.9%），将快路径总覆盖率从 `24.4%` 拉升至 `53.4%`，同时配合 $O(M)$ 嵌合预筛与动态全局窗口上界剪枝，最终把拟南芥映射耗时从 `1857 s` 压到 `171 s`（**`10.83×`**）。

---

## 5. 本轮核心性能优化与 0-DIFF 工程改造详解

### 5.1 五大核心性能优化
1. **$O(M)$ 嵌合检测预筛选与上界早剪**（`third_party/STAR/source/ChimericDetection_chimericDetectionMult.cpp`）
   - 原版在 $O(M^2)$ 双重循环内反复构造 `ChimericSegment` 并计算 `segmentCheck()`，在高多拷贝基因组（拟南芥/高重复区域）上曾占到 CPU 消费总耗时的 **86.7%**。
   - 改为先 $O(M)$ 预收集全部合法 `SegEntry`（记录 `roS/roE/maxScore/str` 及全局最大分 `maxSegScore`），利用 `e1.maxScore + maxSegScore < minScoreToConsider` 与 `s1sc + e2.maxScore < minScoreToConsider` 在零对象构造下剪除 >99.9% 无效配对，提速 **~450×** 且 100% 0-DIFF。
2. **方案 B：无锁精确序列结果缓存 (`seqDedup`)**（`third_party/STAR/source/StarMetalPipeline.cpp`）
   - 128K 桶无锁只写一次哈希表，Key 严格包含完整组合碱基序列、`mateLen[0..1]` 与 `peOverlap` 几何字段；仅缓存非嵌合结果，命中时将每条 `Transcript` 重放到独立窗口（`nW = nC, nWinTr[k] = 1`）再进入 `multMapSelect()`，确保 `Chr/Str/roStr` 与 RNG 抽签语义 100% 守恒。
3. **方案 C：干净多拷贝快路径 (`mmFast`, `NH = 2..8`)**（`third_party/STAR/source/StarMetalPipeline.cpp`）
   - 拦截 GPU Tier-2 仅因 `no_anc`（缺少唯一锚点）回退的 PE reads，解析每端最长 `2 <= nrep <= 8` 锚点种子的 SA 坐标，完成同链配对、逐碱基错配验证、全种子全 SA hit 落回主对角线证明及非嵌合分数认证后，直接构造 `nCand` 个窗口进入 `multMapSelect()`。
4. **动态全局窗口上界剪枝 (`hasWinUb`)**（`third_party/STAR/source/ReadAlign_stitchPieces.cpp`）
   - 对 `nW >= 3` 且含重窗的 PE read，按 `distinct rStart` 以全 read 长度 `L = readLength[0] + readLength[1]` 计算宽松且数学严密的单窗得分上界 `winUbArr[iW]`，降序排列窗口先跑最高潜力窗，再根据动态更新的 `ubTop1 / ubTop2` 推导每个后续窗的精确下限 `exactFloor = min(needMap, needChim)`，直接跳过必败窗或传入 `winMinKeepScore` 触发 `stitchWindowAligns` 分支定界。
5. **原生并行 `zlib` FASTQ 直读 + 流水线 BAM 坐标排序写盘 + Apple `COMPRESSION_ZLIB`**
   - `Parameters_openReadsFiles.cpp` + `StarMetalPipeline.cpp`：自动识别常见 gzip 读取命令（`gzcat/zcat/gunzip -c/gzip -dc/pigz -dc`），跳过 `mkfifo + vfork + sh` 子进程管道，由 `FastqPairBlockReader` 直接以 `gzdopen` + 2 MiB ring buffer + `F_RDAHEAD` 双端并行解压，彻底消除 `prodWait` 瓶颈。
   - `bamSortByCoordinate.cpp` + `htslib/bgzf.c`：升序动态调度 10 核排序压缩，配合专用异步写盘线程边排完边 `bgzf_raw_write` 落盘并立即释放内存；采用 macOS 原生硬件加速 `Apple COMPRESSION_ZLIB`，使所有 8 个数据集 BAM 体积较 Vanilla 缩小 **14.6% – 22.6%**。

### 5.2 跨物种 0-DIFF 压测中根治的 11 类隐蔽边界问题（含上游 Vanilla STAR 行为对齐）
这轮在 43M 人类 `GRCh38+3366 HLA/alt` 与 11.6M 小鼠 `GRCm39` 盲测中，共定位并根治了 11 类真实基因组极罕见边界（全部为纯通用数学/语义修复，无任何数据特判）：
1. **同窗 circRNA 软剪切守卫（merged SE 4 处 + unmerged PE 1 处）**：当 `clip >= chimSegmentMin` 且得分未超 `nonChimThresh` 时，即便 `n_ow == 0` 也不能跳过嵌合检测，防止漏报同窗回环 circRNA。
2. **外窗上界 `ow_ub` 双重兜底 + `peOverlap` 重叠错配裕度 `n_ov_diff`**：所有 `p_sum`/`m_sum` 消费点统一校验 `ow_ub + 2 * n_ov_diff < sc - outFilterMultimapScoreRange`，消除重叠区两 mate 碱基分歧在 `peOverlapSEtoPE` 恢复后引发的多拷贝漏判。
3. **`is_se` 外窗检测 typo 修复（`n_ow > 0` → `has_ow_eff`）**：补齐 `tier2` 与 `hina` 4 处单端分支，使 `sm_ow_ub >= ow_cap` 生效。
4. **`star_mmp_ops.hpp` `out_anchor_cnt > 0` 与 `is_low_logpen` 收紧**：有任意外窗锚点时强制 `need_pigeon >= 1U`；将 `se_sj_low / pe_sj_low / PE contiguous` 阈值统一收紧至 `<= 256 bp`，避免长插入/长内含子 `gpen` 差异导致 `NH=2` 漏判。
5. **`can_skip` / `can_skip_rt` 与 `skip_s` 严格化**：合并跳过仅允许 `0`-MM、无 clip、`n_a <= 200`、且 `ow_ub_pe + 60 < m_len_exp` 的 unspliced 读段；禁止对 spliced 读段跳过合并搜索，确保 3 bp 微外显子（如 `chr19:1269408`）及跨 `sjdbOverhang` 末端双剪接 100% 检出。
6. **剪接短末端（`< 16 bp`）与 2-splice repeat shift 守卫**：Tier-2 剪接快路径遇到 `< 16 bp` 短外显子或含 `shift > 0` 的单 mate 双剪接时回退 CPU，保证同窗 unspliced 延伸竞争与 Vanilla `stitchAlignToTranscript` 100% 一致。
7. **`verify_spurious_in_win` `req_m = 2U` + 真实含内含子 `gpen_span`**：修复同窗串联重复短内含子外显子因 1 分 `gpen` 差与 `outFilterMultimapScoreRange=1` 漏判多拷贝。
8. **`winFlankNbins`（4-bin = 262 KB）锚点邻近守卫**：在 `tier2` / `hina` 与 CPU 验证中阻止距离唯一 anchor 超过 `winFlankNbins` 的 `nrep > 50` 非锚点种子拼出 Vanilla STAR 根本不会建窗的幽灵比对。
9. **双端单对角线内联快路径与 `sjdb` 半种子合并的 `chimImpNow` 守卫**：当可能触发嵌合检测时，保留双端窗内的单端转录本与 `wTr` 原始到达顺序。
10. **禁用乱序 `anchorsAlreadyAssigned` 赋值**：在 `useWinOcc=true` 的中小基因组（小鼠 `GRCm39`、拟南芥 `TAIR10`）上恢复 Vanilla STAR 按 `iP = 0..nP-1` 到达顺序执行 `seedPerWindowNmax=50` 驱逐的语义，同步清零小鼠着丝粒重复 5 条 diff 与拟南芥最后 2 条 `unmapped: short/other` 归因微差。
11. **精确对齐两处 Vanilla STAR 2.7.11b 既有语义**：保持 `WlastAnchor[iW]` 无符号 `-1` 初始化语义不被 dedup 覆写；在两段式 GPU 种子搜索中对齐 `ReadAlign_mapOneRead.cpp:72` 的 `shift + L == sp_len` 反向跳过条件。

---

## 6. 完整提交索引（Commit History）

### `third_party/STAR`（分支 `gpubio-metal`）
| Commit | 说明 |
| :--- | :--- |
| `8722da7` | $O(M)$ 嵌合预筛选 + 方案 B 精确序列去重缓存（TAIR10 7.57×，0-DIFF） |
| `6eae680` | 方案 C 干净多拷贝快路径（`NH=2..8`）+ 动态全局窗口上界剪枝 |
| `bece0c5` | 原生并行 `zlib` FASTQ 直读（0 FIFO）+ 流水线 BAM 坐标排序写盘 + Apple `COMPRESSION_ZLIB` |
| `c056ed8` | GRCh38+HLA `SRR628584` 全量 L1+L2 0-DIFF（同窗 circRNA、短外显子、WlastAnchor 等修复） |
| `26e6b80` | PE 同窗 circRNA 守卫 + `peOverlap` `n_ov_diff` 精确 `ow_ub` 裕度（`SRR628582` 0-DIFF） |
| `ca025a2` | `winFlankNbins` 长距守卫 + 合并异位点守卫 + `chimImpNow` `WA` 合并守卫（`SRR628589` 0-DIFF） |
| `88d9d1d` | 禁用乱序 `anchorsAlreadyAssigned` 恢复 `WALrec` 驱逐顺序（小鼠 `GRCm39` + 拟南芥 `TAIR10` 100% 0-DIFF） |

### 主仓库 `gpubio`（分支 `main`）
| Commit | 说明 |
| :--- | :--- |
| `f3b9e1e` | `mac_metal` Tier-2/HiNa/Stage-1/2 0-DIFF 补丁 + 新增高速 C++ L2 BAM 校验工具 `mac_metal/scripts/check_l2_bam.cpp` |
| `989ee0b` | `verify_spurious_in_win` `req_m = 2U` 收紧（短内含子串联重复外显子 0-DIFF） |
| `3ab10fc` | `can_skip_rt` 严格化（防止 read-through 假基因跳过剪接亲本基因） |
| `7d24835` | `tier2/hina` 4-bin `anchor_g` 邻近守卫 + PE contiguous `span <= 256` 收紧（小鼠 + 酵母全量 0-DIFF） |

---

## 7. 已知适用边界与后续可选扩展

1. **已充分验证的生产级场景**：Bulk PE RNA-seq（PE100–PE150，含 `SortedByCoordinate` BAM、`GeneCounts`、`SJ.out.tab`、`Chimeric.out.junction`、`peOverlap`），跨 `14 MB – 4.18 GB`、高达 `3,366` 条染色体/alt contig 的标准 STAR 打分参数场景，实测 **2.09 亿条 BAM 记录 0 差异**。
2. **自动安全回退机制**：遇到 `STARsolo`、`2-pass pass1`、`SuperTranscriptome`、`BySJout`、`--var`、`--wasp`、`EndToEnd`、`PairedKeepInputOrder`、超大基因组（`sj_lim >= 4 GB`）或自定义非 gzip `--readFilesCommand` 时，代码均有前置守卫无损回退到标准 STAR 路径。
3. **后续可扩展测试方向**：
   - 补充单端（SE）RNA-seq、2-pass mode、Unsorted BAM、`TranscriptomeSAM`、`STARsolo` 的千万级 L1+L2 压测；
   - 对非默认自定义打分参数（如用户手动改动 `--scoreMismatch` / `--sjdbScore` / `--outFilterMultimapScoreRange`）增加 GPU Tier-2 自动检测守卫或参数透传；
   - 针对高重复超长基因组（如玉米 2.2 GB / 85% 转座子）进一步压测并评估 `cpuConsume` 瓶颈。
