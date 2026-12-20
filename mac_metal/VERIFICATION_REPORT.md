# STAR 2.7.11b Apple Silicon Metal 加速版验证与性能基准报告（至阶段 B `M11`）

## 1. 验证环境与基线配置

- **硬件平台**：Apple M1 Max（10 核 CPU：`8P + 2E`，32 核 GPU，64.00 GiB 统一内存，`400 GB/s` 内存带宽，`16 KiB` 页大小，单 `MTLBuffer` 上限 `38.88 GiB`）
- **操作系统与编译器**：macOS `arm64`，Apple Clang + Homebrew `libomp` + Metal Shading Language (`-O3 -ffast-math`)
- **对标基线**：上游未修改原生 `arm64` STAR 2.7.11b（`STAR_vanilla_2.7.11b --runThreadN 10`）
- **全功能肿瘤转录组测试参数**：
  `--runThreadN 10 --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts`
- **数据集规模**：
  1. **算子级跨分片严苛折磨测试（`verify_operators`）**：`20,000` 对 PE150（含 GT-AG / GC-AG 剪接、串联重复、`N` 间隔、SNV/Indel 与跨染色体融合转录本），强制 `512 KiB`（`sparseD=1`）与 `256 KiB`（`sparseD=2`）跨分片边界测试。
  2. **500K 端到端全模式基准**：`500,000` 对（`1,000,000` 条 PE150 读段，`379 MiB` 基因组索引），覆盖 `None`、`SAM`、`BAM Unsorted`、`BAM SortedByCoordinate` 四种输出模式。
  3. **2M 持续高吞吐多文件流式基准**：`2,000,000` 对（`4,000,000` 条 PE150 读段，4 对 FASTQ 文件连续流式输入）。

## 2. 100.000% 零误差（`0 DIFF`）精确性验证结果

所有优化里程碑（M0 $\rightarrow$ M7 $\rightarrow$ 阶段 A `M10.5` $\rightarrow$ 阶段 B `M11`）均通过逐字节/逐记录严格一致性校验：

1. **算子级位精确校验（`verify_operators`）**：
   - `sparseD=1`（`512 KiB` 分片）：`SA = 806,552` 条、`SAi = 87,380` 条跨分片解包 **`0` 误差**；`345,480` 个 MMP 种子全字段（`rStart, Length, Dir, Nrep, SAstart, SAend, iFrag`）与 `ReadSeedSummary` 对比上游 `ReadAlign::mapOneRead()` **`0` 误差**。
   - `sparseD=2`（`256 KiB` 分片）：`SA = 406,852` 条、`SAi = 87,380` 条解包 **`0` 误差**；`467,397` 个种子全字段 **`0` 误差**。
   - 溢出保护测试（`max_seeds_per_read = 3`）：`20,000 / 20,000` 多片段读段 100% 准确标记并无损回退 CPU，零截断、零崩溃。
2. **500K 四种输出模式端到端 `0 DIFF` 校验**：
   - `SJ.out.tab`（全部 4 模式）：`cmp -s` 逐字节 **`0 DIFF`**。
   - `ReadsPerGene.out.tab`（全部 4 模式 `--quantMode GeneCounts`）：`cmp -s` 逐字节 **`0 DIFF`**。
   - `Chimeric.out.junction`（全部 4 模式）：排序后 `cmp -s` **`0 DIFF`**（精确检出 **`25,001`** 条嵌合体融合记录）。
   - `Aligned.out.sam`（`outSAMtype SAM`）：去除无序线程写入顺序影响排序后，全部 **`984,130`** 行比对记录与可选标签（`NH, HI, AS, nM` 等）逐字符 **`0 DIFF`**。
   - `Aligned.out.bam`（`BAM Unsorted`）与 `Aligned.sortedByCoord.out.bam`（`BAM SortedByCoordinate`，含 `WithinBAM` 嵌合标签）：解压后校验全部 **`1,024,478`** 条二进制 BAM 记录（总计 **`302,904,032` 字节**）逐字节 **`100.000%` 完全一致（`0 DIFF`）**，且 `SortedByCoordinate` 严格满足 `(refID, pos)` 单调非降序。
3. **2M 多文件流式运行 `0 DIFF` 校验**：
   - `SJ.out.tab`、`ReadsPerGene.out.tab` 逐字节 **`0 DIFF`**，`Chimeric.out.junction` 全部 **`100,001`** 条融合记录 **`0 DIFF`**。

## 3. 物理 Apple M1 Max 端到端性能演进总表

| 测试规模与输出模式 | 上游 CPU STAR 2.7.11b (`10T`) | M7 基线 (`99aad54`) | 阶段 A `M10.5` (`98d1d37`) | 阶段 B `M11` 实测（空闲 GPU） | 阶段 B 端到端加速比（内部核心加速比） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **500K `outSAMtype None`** | `8.58 s` | `1.27 s` (`6.76×`) | `0.93 s` (`9.23×`) | **`0.93–0.94 s`** (`885.1 ms`) | **`9.13×–9.23×`**（内部 **`9.69×`**） |
| **500K `outSAMtype SAM`** | `9.20 s` | `1.82 s` (`5.05×`) | `1.07 s` (`8.60×`) | **`0.95 s`** (`905.6 ms`) | **`9.68×`**（内部 **`10.16×`**） |
| **500K `outSAMtype BAM Unsorted`** | `9.41 s` | `1.87 s` (`5.03×`) | `1.18 s` (`7.97×`) | **`1.00 s`** (`954.5 ms`) | **`9.41×`**（内部 **`9.86×`**） |
| **500K `outSAMtype BAM Sorted`** | `9.88 s` | `1.64 s` (`6.02×`) | `1.19 s` (`8.30×`) | **`1.16 s`** (`bamSort 99.1–107.1 ms`) | **`8.52×`**（`bamSort` 提速 **`2.25×`**） |
| **2M `outSAMtype None`** | `~30.1–32.8 s` | `3.82 s` | `3.81 s` | **`2.79 s`** | **`10.79×–11.77×`** |
| **2M `outSAMtype BAM Unsorted`** | `~30.1–32.8 s` | `6.04 s` | — | **`2.86 s`** (`gpu 2.35s`) | **`10.53×–11.48×`** |
| **2M `outSAMtype BAM Sorted`** | `28.53–32.83 s` | `5.52–5.87 s` (`5.5×`) | `3.89 s` (`7.74×–8.44×`) | **`2.89 s`** (`gpu 2.64s`) | **`9.87×–11.36×`** |

> **注（实时系统负载复现记录）**：在桌面交互负载并存环境下复测最终提交二进制，全部 4 模式 500K（`genomeLoad = 14.9–17.6 ms`、`gpuProbe = 0 ms`、`prodWait = 0.22–0.28 ms`、`seqCat = 1.47–1.61 ms`、`bamSort = 107.1 ms`）与 2M 仍保持 `100.000% 0 DIFF`（`984,130` 行 SAM、`1,024,478` 条二进制 BAM、`100,001` 条 2M 融合记录）。

## 4. 阶段 A (`M10.5`) 与阶段 B (`M11`) 核心技术突破汇总

1. **索引双大表零拷贝 `mmap` 与 10 核并行页表预热**：`SA`（`255 MB`）与 `SAindex`（`93 MB`，含 16 KiB 页对齐与 `sai_u64_offset` 偏移直绑）全部改为只读 `mmap` + `newBufferWithBytesNoCopy:`，并通过 10 线程 OpenMP 并行步进预触页，将 `genomeLoad` 压降至 **`15–17 ms`**、`gpuProbe` 压降至 **`0 ms`**。
2. **三阶段硬件间接稠密 GPU 流水线（`dispatchThreadgroupsWithIndirectBuffer:`）**：Pass 1 执行 128 宽低寄存器 MMP 种子搜索；Pass 2 执行单遍共线 + 注释剪接（`sjdb`）全长验证并原子压缩活跃 `peOverlap` 合并查询；Pass 3 通过硬件间接派发实现 100% SIMD 稠密执行（快路径覆盖率达 `70.1%`，自动跳过 `223,133 / 500K` 条冗余合并查询）。
3. **四槽异步环形缓冲与 Batch-0 快速点火**：`kAsyncSlots = 4` 配合首批 `8,192` 对快速切块并在初始化 Metal 后端前先行启动 `producer` 读取线程，将 `prodWait` 从 `48.8 ms` 压降至 **`0.22–0.34 ms`**。
4. **L1 热缓存流式并行 BGZF + 自研 `1,553.5 MB/s` RFC 1951 压缩器**：消除传统 `htslib` 串行写出锁瓶颈，结合自研 64-bit `XOR+ctz` LZ77 + Fixed Huffman 压缩器（`13.40×` 快于 `zlib-6`）与 Apple `<compression.h>`，将 `2M BAM Unsorted / Sorted` 全程耗时从 `5.87–6.04 s` 压降至 **`2.86–2.89 s`**，全面突破 **`10×+`** 端到端加速大关。
5. **纯内存嵌合体流合并与连续文件预分配**：在 Metal 流水线中将各线程嵌合体输出由磁盘临时文件改为内存缓冲直并，并为 `SAM` 输出启用 `36 MiB` 线程缓冲与 `F_PREALLOCATE` 连续簇预分配，`seqCat` 收尾耗时由数十毫秒降至 **`1.47–1.94 ms`**。

## 5. 阶段 C (`M12`)：三阶未注释经典 GT/AG & CT/AC 单内含子新剪接 GPU 快路径验证

### 5.1 架构与零误差（`0 DIFF`）保障机制
- **零结构体膨胀协议**：复用 `ReadSeedSummary` 既有 16-bit 对齐槽（`fast_novel_flags`）编码左右 mate 的未注释经典剪接模体（`1 = GT..AG (+)`, `2 = CT..AC (-)`），`fast_ok == 4U` 触发三阶消费路径，并复用 `fast_sj_id{0,1}` 传递精确内含子长度 `Del`（`21 <= Del <= 500,000`）。
- **单遍双偏移发现 + 严格内部边界噪声过滤**：在 Pass 2（`try_certify_fast_contig_t`）中零额外 SA 遍历跟踪每个 mate 最多 2 个共线基因组偏移 `(g_off0, g_off1)`，将种子上限由 `16` 提至 `24`，并仅跳过严格位于读段内部（距两端 `>= 16 bp`）的 `< 16 bp` 高重边界 k-mer（完整保留所有边缘短种子与唯一 `nrep == 1` 短种子以防止次优边缘剪接漏报）；在 `±12 bp` 窗口内要求唯一经典 `GT/AG` 或 `CT/AC` 且 `±6 bp` 零错配、单侧外显子错配 `<= 1`（数学上杜绝偏移与 `GC/AG (-4)` 平分）。
- **主机端 100% 原版 STAR 语义对齐**：在 `StarMetalPipeline.cpp` 中精确计算微同源重复移位 `jjL / jjR`（要求 `<= 10`）、通过 `binarySearch2` 执行强制 `sjdb` 提升校验，并严格对齐 `alignSJoverhangMin + jjL/jjR`、`alignSJstitchMismatchNmax`、`nGap / lGap`、`scoreGap` 与 `peOverlap` 合并一致性校验。

### 5.2 注释基准（含 GTF）与无 GTF 未注释新剪接基准（`idx_no_gtf`）实测结果

| 测试基准与输出模式 | 上游 CPU STAR 2.7.11b (`10T`) | 阶段 C `M12` Metal GPU (`10T`) | 端到端加速比 | GPU 快路径命中率（`contig + sjdb + novel`） | 零误差验证 (`0 DIFF`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **注释 500K — `None`** | `8.58 s` | **`0.970 s`** | **`8.85×`** | `355,976 / 500K` (**`71.2%`**, `+5,705` reads) | `SJ` / `RPG` / `Chim` **`0 DIFF`** |
| **注释 500K — `SAM`** | `9.20 s` | **`1.128 s`** | **`8.16×`** | `230,576 + 125,400 + 0` (`71.2%`) | **`984,130` 行 SAM `0 DIFF`** |
| **注释 500K — `BAM Unsorted`** | `9.41 s` | **`1.060 s`** | **`8.88×`** | `230,576 + 125,400 + 0` (`71.2%`) | **`0 DIFF`** |
| **注释 500K — `BAM Sorted` (`WithinBAM`)** | `9.88 s` | **`1.205 s`** | **`8.20×`** | `230,576 + 125,400 + 0` (`71.2%`) | **`1,024,478` 条二进制 BAM `0 DIFF`** |
| **无 GTF 未注释 500K — `None`** | `8.696 s` | **`1.061 s`** | **`8.20×`** | `230,983 + 0 + 81,322 = 312,305` (**`62.5%`**) | **`1,201 / 1,201` 未注释 `col6==0` SJ `0 DIFF`** |
| **无 GTF 未注释 500K — `SAM`** | `8.583 s` | **`1.151 s`** | **`7.46×`** | `novel = 81,322` (`62.5%`, 跳过合并 `198,237`) | **`986,632` 行 SAM `0 DIFF`** |
| **无 GTF 未注释 500K — `BAM Unsorted`** | `9.271 s` | **`1.154 s`** | **`8.04×`** | `novel = 81,322` (`62.5%`) | **`986,632` 条二进制 BAM `0 DIFF`** (`284,773,982 B`) |
| **无 GTF 未注释 500K — `BAM Sorted`** | `9.365 s` | **`1.277 s`** | **`7.34×`** | `novel = 81,322` (`62.5%`) | **`986,632` 条二进制 BAM `0 DIFF`** (`25,002` 嵌合体) |
| **无 GTF 未注释 2M — `BAM Sorted`** | `28.581 s` | **`3.752 s`** | **`7.62×`** | `923,932 + 0 + 325,288 = 1,249,220` (**`62.5%`**) | `cpuConsume` 降 **`-32.6%`** (`3,558ms -> 2,400ms`) |

## 6. 全人类 GRCh38.p14 + GENCODE v47（`28.6 GB` 索引）与真实人类乳腺癌（`HCC1395`）PE151 RNA-seq 验证

### 6.1 真实参考基因组与队列构建（已通过 `.gitignore` 排除 `data/`）
- **全人类参考与注释**：GENCODE Release 47 **GRCh38.p14** 主组装基因组（`GRCh38.primary_assembly.genome.fa`，`3.1 GB`）与全套注释（`gencode.v47.primary_assembly.annotation.gtf`，`1.7 GB`，含 `340K+` 注释剪接位点），使用原版未修改 STAR 2.7.11b 构建标准 `--genomeSAsparseD 1 --sjdbOverhang 150` 索引（`Genome` `3.1 GB` + `SA` `24 GB` + `SAindex` `1.5 GB` = **`28.6 GB`**）。
- **单缓冲区零拷贝 UMA 绑定**：在 64 GiB Apple M1 Max（`maxBufferLength = 38.88 GiB`）上，全套 `28.6 GB` GRCh38 索引通过 `mmap` + `newBufferWithBytesNoCopy:` 实现 `SA mmap=YES, SAi mmap=YES, single-buffer=YES` 原地直绑，绑定耗时仅 **`idxBind = 5.57–7.40 ms`**。
- **真实人类 Illumina HiSeq PE151 RNA-seq 队列**：采用 Griffith Lab 经典人类乳腺癌 `HCC1395`（肿瘤 3 重复）与配对正常 `HCC1395BL`（正常 3 重复）真实测序数据（`practical.tar`, `347 MB`）：
  - **单样本肿瘤 Rep1（`390,607` 对 = `781,214` reads）**：唯一比对率 `95.25%`，含完整 `GeneCounts` + `Chimeric` + `peOverlap`。
  - **完整 6 样本队列（`2,167,693` 对 = `4,335,386` reads，双端各 `718 MB`）**：唯一比对率 `94.15%`，总剪接 `2,144,847`（注释 `2,118,591`），多比对 `47,351`（`2.18%`），嵌合体 `38,401`（`1.77%`）。

### 6.2 真实人类数据中捕获并彻底根除的两类极细微 `0 DIFF` 边界
1. **高密度注释基因组内部短种子保护（`mac_metal/include/star_mmp_ops.hpp`）**：GRCh38 + GENCODE v47 存在大量紧邻剪接位点的短外显子，仅在无 GTF 索引（`meta.sjdb_n == 0U`）启用内部 `< 16 bp` 高重种子跳过，确保注释基因组所有 `sjdb` 种子 100% 完整校验。
2. **Pass 3 `peOverlap` 合并读段跳过边界收紧（`mac_metal/src/metal_align_backend.mm`）**：当剪接配对（`fast_ok == 2U`）合并后的单端序列一侧外显子超过 `sjdbOverhang`（如 `18M87N164M` 中 `164 > 150`）时，原版 STAR 在反向 MMP 扫描中可发现额外 15 bp 微外显子竞争剪接（`3M1334N15M87N133M`）。将 Pass 3 合并跳过严格限定为无剪接连续 0-MM 配对（`p_sum.fast_ok == 1U`）后，4 条（`0.00018%`）微外显子多比对差异彻底归零。

### 6.3 物理 Apple M1 Max 实测结果（`--runThreadN 10`，全参数开启）

| 真实 GRCh38 测试规模与模式 | 上游 CPU STAR 2.7.11b (`10T`) | Metal GPU STAR (`10T`) | 核内比对速度 (`M reads/hr`) | 端到端 / `mapRun` 加速比 | 零误差验证 (`0 DIFF`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **单样本 `HCC1395` Rep1 (`390,607` 对) — `None`** | `51.014 s` | **`43.710 s`** | `156.24` vs `108.17`（受 28.6GB 冷页表预热主导） | `1.17×` 端到端（GPU 核仅 `1.44 s`） | `SJ` (`5,079`) / `RPG` (`78,936`) / `Chim` (`4,839`) **`0 DIFF`** |
| **单样本 `HCC1395` Rep1 (`390,607` 对) — `SAM`** | `47.111 s` | **`39.510 s`** | — | `1.19×` 端到端（GPU 核 `2.13 s`） | **`792,226` 行 SAM `0 DIFF`** |
| **单样本 `HCC1395` Rep1 (`390,607` 对) — `BAM Sorted`** | `49.477 s` | **`40.247 s`** | `127.84` vs `127.84` | `1.23×` 端到端（GPU 核 `1.44 s`） | **`792,226` 条二进制 BAM (`256.6 MB`) `0 DIFF`** |
| **6 样本完整队列 (`2,167,693` 对) — `BAM Sorted`** | `95.962 s` (`mapRun ~57s`) | **`72.291 s`** (`mapRun 37.93s`) | **`136.91` -> `195.09` (`1.42×`)** | **`1.33×` 端到端 / `1.50×` `mapRun`**（GPU 核 **`9.56 s`**） | **`4,320,768` 条二进制 BAM (`1.40 GB`) / `9,409` SJ / `78,936` RPG / `56,267` Chim 100% `0 DIFF`** |

### 6.4 真实人类全基因组队列瓶颈量化诊断（下一阶段优化方向）
1. **真实 Illumina 末端软剪切（Soft-Clipping）占比高达 `35.2%`**：对 `390,607` 条真实人源 PE151 读段的 CIGAR 分布统计显示，**`137,453` 对（`35.2%`）** 含 5'/3' 末端软剪切（接头残余 / 低质量碱基 / SNP 邻近末端），导致当前要求全长无剪切的 Tier-2/3 快路径命中率从合成数据的 `71.2%` 降至 **`15.8%`**（`341,973 / 2.17M`），进而使 `cpuConsume`（`21.28 s`）占去 `mapRun` 的 `56.1%`。下一步在 GPU 认证器中扩展 **末端软剪切（Soft-Clipped Contig + SJDB）快路径** 可将真实人源队列快路径覆盖率从 `15.8%` 拉升至 `55%–65%+`。
2. **`28.6 GB` 全人类索引冷加载与 UAT 页表建页固定开销**：单次运行在 exFAT 外置 SSD 上的 `genomeLoad` 达 `31.6–38.0 s`，在 2M 规模下仍占总墙钟时间的 `43.7%`；在 20M–50M 真实临床大队列或配合 `--genomeLoad LoadAndKeep` 常驻内存模式下，该固定开销将被彻底摊薄，Metal GPU 算力（`4.21M` 次全人类查询仅耗时 **`9.56 s`** = `441K queries/s`）的真实加速比将充分释放。
