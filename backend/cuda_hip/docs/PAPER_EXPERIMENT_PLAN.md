# STAR_gpu 论文实验规划（Experiment & Benchmarking Plan）

> 目标期刊/会议定位：*Bioinformatics* / *BMC Bioinformatics* / *Briefings in Bioinformatics* / *IEEE/ACM TCBB* / *HPC* 应用方向。
> 核心立论：**在不改变 STAR 2.7.11b 输出（严格 L1+L2 0-DIFF）、完整兼容 CLI 的前提下，通过跨平台（NVIDIA CUDA / AMD HIP / Apple Metal）GPU 加速与宿主流水线协同，实现 bulk RNA-seq 与 STARsolo 的大幅加速与能效提升。**

---

## 0. 动笔前先统一的三条科学原则（审稿红线）

1. **宿主 CPU 优化与 GPU 加速必须分开归因**（审稿人必查）：
   - 我们的二进制在 `--useMetal No` / `--useMetal` 回退时带有宿主优化（输入零拷贝 slab 读取、OpenMP/多线程改进等）。已在测试中发现：**某些重嵌合负载（如短读 `--chimSegmentMin 15`）GPU Tier-2 fast-hit = 0，此时快下来的部分主要来自宿主流水线而非 GPU kernel**。
   - 因此论文所有加速比都同时给出 3 条线：`Vanilla STAR CPU` → `STAR_gpu CPU-only (host-optimized, GPU off)` → `STAR_gpu GPU`。只有 `STAR_gpu CPU-only` 到 `STAR_gpu GPU` 那一段才归因于 GPU。
2. **分母一致**：跨硬件比较时，分母必须是**同一台测试机、同一颗 CPU**跑出的 CPU STAR 基线；跨机绝对时间只放补充表，绝不用 A 机的 CPU 时间除以 B 机的 GPU 时间。
3. **双口径时间**：
   - `端到端 wall time`（从进程启动到退出，含索引加载、解压、BAM 排序写盘、Solo 计数）；
   - `Mapping-only 时间`（`Log.final.out` 的 mapping 阶段耗时，或管线打点中 index-ready 到 mapping-done）；
   - 另设 `--genomeLoad LoadAndKeep` 常驻索引模式（生产场景真实吞吐），需预先验证 `StarMetalPipeline` 在 `LoadAndKeep` 下的 prebind 命中与正确性。

---

## 1. 需要测哪些基线（Baselines）

| 层级 | 基线 | 版本/配置 | 对比目的 | 必要性 |
| :--- | :--- | :--- | :--- | :--- |
| **B0** | 上游原版 **STAR CPU** | 官方 2.7.11b 原版源码编译（非我们魔改版）；`--runThreadN 16`（主），附 8T/32T | 绝对基准、0-DIFF 的唯一裁判 | **P0 必做** |
| **B0b** | 上游原版 STAR CPU 的各线程扩展 | B0 在 4/8/16/24/32 线程下的时间 | 证明原版 STAR 的线程扩展曲线已饱和/收益递减，而 GPU 不依赖纯加核 | **P0 必做** |
| **B1** | **STAR_gpu CPU-only** | 同一二进制加 `--useMetal No`（CUDA 版对应参数/环境变量，如不支持 `--useMetal` 则用补丁关闭 GPU） | 剥离宿主 CPU 优化收益，单独暴露 GPU 增量 | **P0 必做** |
| **B2** | **NVIDIA Parabricks RNA** | `pbrun rna_fq2bam`（记录确切版本号与容器 digest，如 4.x） | 工业级商业 GPU 基线 | **P0 必做（仅限 NVIDIA 平台）** |
| **B3** | 学术 GPU RNA-seq 方法 | 文献调研确认真正对标物（多数 GPU 短读比对器如 GASAL2/BWA-MEM 类为 DNA 基因组学，不具备 STAR 的剪接比对 + SJ 数据库 + 嵌合检测能力；若有 STAR 专用 GPU 方法开源则纳入，若无在 Related Work 明确说明差异，不硬拉不可比工具凑数） | 避免"稻草人"基线，同时讲清学术定位 | **P1** |
| **B4** | Apple Metal 基线 | Mac 平台原版 STAR CPU（用我们同一 Mac 源码 `--useMetal No` 避免 macOS 环境差异） | Metal 后端没有 Parabricks，直接对原版 CPU 和我们的 CPU-only 比 | **P0 必做** |

**Parabricks 对比的公平性处理（关键细节）**：
- Parabricks `rna_fq2bam` 默认包含 BAM 排序、标记重复（MarkDuplicates）、可选碱基质量校正（BQSR）以及 STAR 参数封装，**直接拿它的总 wall time 比 Star 映射会有口径争议**。
- 方案：跑两套配置——
  - **配置 P-A（纯映射对齐）**：关闭 Parabricks 的 markdup/BQSR 等额外步骤（查该版本 `--help` 支持项，如 `--mark-duplicates false`），对齐 `--outFilterMultimapNmax`、剪接/比对基本参数（尽可能对齐 STAR 默认参数，并列出参数映射表），输入输出格式一致（BAM）。
  - **配置 P-B（官方默认工作流）**：各自跑推荐默认流程，报告端到端时间与资源成本，并在正文明确注明输出处理步骤差异。
- **绝不强求 Parabricks 与 STAR 0-DIFF**：正文同时给 (a) 各自原生输出的一致性指标（唯一映射率、SJ 一致性 Jaccard、基因计数 Pearson/Spearman 相关性、差异基因影响），(b) 明确写 STAR_gpu 是唯一对原版 STAR 做到 bit-exact 0-DIFF 的 GPU 方案（Parabricks 通常达不到）。

---

## 2. CPU / 内存 / GPU 在不同阶段的占用（资源剖析）

### 2.1 阶段切分（Stage Breakdown）
不能只看全程平均占用（会掩盖 CPU 回退瓶颈）。按以下阶段打点并绘制堆叠时间条 + 同步占用曲线：
1. **S1 初始化与基因组加载**（`loading genome` → `loaded genome`）
2. **S2 GPU 索引绑定与预热**（`bindMetalIndexInto` / 索引 UAT/wire 映射；冷启动一次性成本，常驻模式下摊薄）
3. **S3 读入与预处理**（reader 线程读 FASTQ/gzcat → FASTQ 解析 → 12mer 排序/微批打包）
4. **S4 GPU Seed + Tier-2 认证 kernel**（区分 GPU kernel 耗时 `Metal] Completed ... kernel time` 与 host 等待时间）
5. **S5 CPU 拼接/嵌合回退**（consumer 的 `fb_pe_stitch` / `mapOneRead` / `chimericDetection`）
6. **S6 输出与收尾**（`outputAlignments` / BAM 排序落盘 / `outputSJ` / `Solo::processAndOutput` UMI collapse 与 cell filtering / `quantMode GeneCounts`）

**需要在 pipeline 里加的开销极低的 phase 打点**：目前只有 `Log.out` 的 coarse 时间戳和 `GPUBIO_DIAG_FAST` 汇总，建议在 `--runMode alignReads` 主路径按批次记录 `seed_gpu_ms / cpu_fallback_ms / chim_ms / output_ms / bam_sort_ms`（存为纳秒计数器，退出写 `Log.gpu_profile.tsv`，默认关闭或通过环境变量 `STAR_GPU_PROFILE=1` 开启，实测开销 <0.5%）。

### 2.2 采集指标与工具

| 资源维度 | 具体指标 | 采集工具与采样率 |
| :--- | :--- | :--- |
| **CPU** | 进程 CPU%（总/user/sys/iowait 占比）、活跃线程数、上下文切换（自愿/非自愿）、IPC/cycles（微架构分析） | 复用扩展 `scripts/sys_monitor.py`（`/proc/<pid>/stat`）+ `pidstat -u -t -w 1`；微架构用 `perf stat`（抽样跑 3 次，不放进计时主集） |
| **内存** | RSS / PSS 瞬时与峰值（VmHWM）、匿名页/共享页占比、swap in/out（si/so）、内存带宽占用 | `/proc/<pid>/status`、`smaps_rollup`、`vmstat 1`、`sar -W`；**重点是区分 index 常驻内存 vs 排序缓冲内存 vs 我们 pinned/no-copy slab 内存** |
| **GPU（利用率/显存）** | GPU SM 利用率（`utilization.gpu`）、显存控制器利用率（`utilization.memory`）、VRAM 已分配量、显存带宽吞吐（DCGM `DCGM_FI_PROF_DRAM_ACTIVE` 若有） | `nvidia-smi dmon -s pucvmet -d 1`（NVIDIA） |
| **GPU（AMD）** | GPU busy %、VRAM 使用、HBM/GDDR 带宽、温度 | `rocm-smi --showuse --showmemuse --showpids` 或 `amd-smi`（ROCm 7.x 推荐）0.5s 轮询 |
| **GPU（Apple Metal）** | GPU Device/Renderer/Tiler 利用率、显存（UMA 共享内存分配）、功耗（CPU/GPU package W） | `sudo powermetrics --samplers gpu_power,cpu_power -i 500`（M1 Max 实测可用） |
| **I/O 与 PCIe** | 进程 read/write bytes（区分读盘 gzip 解压与写 BAM）、NVMe 吞吐、GPU H2D/D2H 拷贝量与带宽（CUDA Nsight Systems `nsys profile --trace=cuda,nvtx` 抽样单次） | `sys_monitor.py` 已有 `/proc/pid/io` 与 `diskstats`；PCIe 用 `nsys` 时间线展示重叠（overlap） |
| **功耗与能效** | GPU 功耗、整机/插槽功耗（若可插功率计最佳），计算指标 **Reads/kWh**、**能耗降低比（Energy-Delay Product）** | `nvidia-smi` 功率积分；AMD `rocm-smi` 功率积分；Mac `powermetrics` 积分 |

### 2.3 产出图型建议
- **阶段堆叠条形图**（Vanilla CPU / STAR_gpu CPU-only / STAR_gpu GPU 三者在 S1–S6 的墙钟占比），直观揭示瓶颈迁移（如基因组加载占比、BAM 排序占比在 GPU 快起来后变主瓶颈——Amdahl 定律分析）。
- **时间序列多轴曲线**（代表性样本 1 张 4 子图）：上行墙钟阶段阴影背景，子图分别画 CPU 核占用曲线、RSS 内存曲线、GPU SM% + VRAM 曲线、IO 吞吐 + GPU 功耗曲线。

---

## 3. 不同线程、内存设定的效率（Scalability & Sensitivity）

### 3.1 CPU 线程数扫描（`--runThreadN`）
- 取值：`{1, 2, 4, 8, 16, 24, 32}`（在 32 线程/16 核机器上 24/32 为超线程超配点，需标注物理核 vs 逻辑线程）。
- 对象：`Vanilla STAR`、`STAR_gpu CPU-only`、`STAR_gpu GPU`。
- 绑定方式：`taskset -c 0-N` 做一版纯物理核绑定（消除超线程噪声），不绑定做一版默认调度（贴近真实用户），主文选默认 + 补图给绑核。
- 指标：绝对 wall time、加速比（相对同线程 Vanilla STAR、相对 16T Vanilla STAR）、**并行效率 `E(N) = T(1)/(N·T(N))`**。
- 额外指标：**线程公平性 / 读入瓶颈**：固定消费端强算力（GPU），测试 reader 线程数与 `--readFilesCommand`（`zcat` vs `gzcat` vs 原生 zlib/pigz，pigz 多线程解压 4 线程）对端到端的影响（gzip 解压经常才是真瓶颈）。

### 3.2 BAM 排序线程与排序内存（`--outBAMsortingThreadN` × `--limitBAMsortRAM`）
- 基线配置为 `--outSAMtype BAM SortedByCoordinate`（用户真实默认场景）：
  - `--outBAMsortingThreadN`：`{0(auto), 1, 2, 4, 8}`（0 = min(6, threads) 默认）
  - `--limitBAMsortRAM`：`{0(auto), 1G, 2G, 4G, 8G, 16G, 32G}`（另测更小如 `500M` 看外排 spill 磁盘次数与时间惩罚，用 `/proc/<pid>/io` 验证磁盘写放大）
- 画出热力图（线程 × 排序内存 → wall time 与峰值 RSS），解释自动默认值在 GPU 模式下是否最优。

### 3.3 宿主内存预算约束实验（核心卖点：低内存部署）
- 用 Linux cgroup v2 硬性限制物理内存而不限 CPU 核：`systemd-run --scope -p MemoryMax=<X>G -p MemorySwapMax=0 ...`（**同时关掉 swap 或固定 swap 上限**，否则内存压限测试会被 swap 掩盖，变成测 SSD 速度）。
- 扫描 `MemoryMax`：`{12, 16, 24, 32, 48, 64} GB`（GRCh38 默认 SAsparseD=1 索引约 27–30GB RSS，Dense SA 光索引本身就要 ~27GB，因此要把 SAsparseD=1 与 SAsparseD=2/3 分开！）。
  - **SAsparseD=1（28GB 索引）**：CPU STAR 最低需要 ~30GB RAM；我们 GPU 需要额外 pinned buffer，扫描 `{32, 36, 40, 48, 64} GB` 找最小可运行内存和性能拐点。
  - **SAsparseD=2（~16GB 索引）**：内存压力小很多，适合 `{16, 20, 24, 32, 64} GB`。
  - 注意我们目前 Mac 版 S2 回退 CPU，CUDA/HIP 版在 S2 已验证 0-DIFF——报告该平台差异。
- 指标：是否成功完成（OOM kill 也算结果！对比原版 STAR 在低内存下直接 OOM 退出而 GPU 版能否完成）、完成 wall time、峰值 RSS、swap 页换出次数。

### 3.4 GPU 微批与并发参数敏感性
- 如果代码里 `micro_batch_size`、异步 slot 数（4-slot）、常驻窗口等可调（环境变量或 CLI），做一次中等规模（2–3 个代表数据集）的消融：
  - 微批大小（batch size，如 25k / 50k / 100k / 200k reads）对 kernel 效率与 host overlap 的影响；
  - Slot 数 / 流水线深度（2 / 4 / 8 slot）对"GPU 等待 CPU"空闲时间的改善；
  - 排序置换（12mer radix permutation）开关对带宽局部性与耗时影响。

---

## 4. 不同硬件的效果（Cross-Platform & Hardware Generality）

### 4.1 平台硬件矩阵

| 类别 | 目标机型 / 配置 | 来源与可得性 | 优先级 |
| :--- | :--- | :--- | :--- |
| **CPU+GPU 主平台** | AMD Ryzen 9 9950X（16C/32T）+ NVIDIA RTX 4090 D 48GB（已有） | 本机 | **P0** |
| **NVIDIA 数据中心** | A100 80GB / H100 80GB（PCIe 或 SXM） | AutoDL / RunPod / Lambda 按时租用（租 H100 80G 和 A100 80G 各 6–8 小时足够） | **P0**（审稿人必问 H100/A100） |
| **NVIDIA 中端消费** | RTX 4060 Ti / 4070（16GB）或 3090 24GB（预算显存受限案例） | 租用/借测 | **P1**（展示中端卡性价比/能效） |
| **AMD GPU** | RX 7900 XTX 24GB（gfx1100，已有） | 租用 AMD 机器 | **P0** |
| **AMD 数据中心（可选）** | MI210 / MI250 / MI300X（Instinct） | 租机（需确认 ROCm 版本与 gfx 目标编译，我们的 `hip-gfx1100` 包只含 gfx1100，需要源码编译对应 `--offload-arch` 并先验证 0-DIFF） | **P2**（时间紧可不测，正文限定消费级 ROCm 已足够） |
| **Apple Silicon** | M1 Max 64GB（已有 0-DIFF 数据） | 已有 Mac | **P0** |
| **Apple 其他代际** | M2/M3/M4 Max 或 Ultra（内存带宽翻倍平台） | 若团队/实验室可借，测一天 | **P1** |
| **不同 CPU 平台对照** | Intel i5-14600K（已测）、AMD 9800X3D（已测）、服务器级 Intel Xeon / AMD EPYC（32–64 核） | 已有多组数据，若租 H100 顺带把其宿主 CPU 数据记录 | **P0（附带）** |

### 4.2 跨硬件报告规范
- 每个硬件平台内同时报告：**该平台 Vanilla CPU 时间（秒）** 和 **该平台相对加速比（倍数）**，表格横排为 GPU 硬件，纵排为数据集。
- 分析硬件指标与加速比的相关性（如 GPU 显存带宽、FP32 TFLOPS、SM 数、CPU 核数对加速比的影响）。
- Apple Silicon UMA（统一内存，0 PCIe 拷贝开销）vs x86 独显（PCIe 拷贝与 pinned 内存）的架构差异分析——这是 Metal 后端的独特叙事点。

---

## 5. 数据集与负载（CLI）矩阵

### 5.1 数据集分层

| 类别 | 数据集 | 规模 | 参考基因组 | 代表性 |
| :--- | :--- | :--- | :--- | :--- |
| Bulk 小型/酵母 | PRJNA1157774（Yeast） | 全量（~2M） | R64-1-1（SAsparseD=1 主口径 + S2 附） | 小基因组快测，秒级 |
| Bulk 植物 | TAIR10 | 全量 | Arabidopsis TAIR10 | 高剪接密度 |
| Bulk 小鼠 | PRJDB5724 | 全量 | GRCm39 | 标准模式生物 |
| Bulk 人源标准 | SRR628584 / 582 / 589（Mac 8 数据集已测子集）或 HCC1395 391k / 2.17M / 全量 | 0.4M–100M | GRCh38 | 标准临床 RNA-seq（若重嵌合 CLI 慢，附轻 CLI 结果） |
| **STARsolo 大规模** | **10x 3' scRNA-seq**（PBMC 10k / melanoma 等） | 5M–20M 对 | GRCh38 | STARsolo 是论文亮点，权重应大于 bulk |
| **STARsolo 极限规模** | **GEM-X 20M**（已测）+ **GEM-X 全量 747M**（已验证 0-DIFF）+ **STARsolo 3B**（已验证 0-DIFF） | 20M / 300M / 747M | GRCh38 | 证明工业级海量规模可扩展性 |

### 5.2 CLI 参数负载梯度（必须正面展示，不回避 fast-hit=0 区间）
固定 `--runThreadN 16`、BAM 输出固定对比两套：
- **L1 轻载（纯比对）**：默认参数 + `--outSAMtype BAM SortedByCoordinate`。
- **L2 中载（标准分析）**：`--quantMode GeneCounts --outFilterMultimapNmax 10`。
- **L3 重载（重剪接/嵌合/融合检测）**：`--quantMode GeneCounts --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions --peOverlapNbasesMin 12`。
- **L4 STARsolo 标准**：`--soloType CB_UMI_Simple --soloCBwhitelist ... --outSAMtype BAM Unsorted`（或 Sorted，注明）。

把「参数组合 → GPU fast-hit 率」和「参数组合 → 加速比（vs Vanilla 与 vs CPU-only）」做成**二维热力图**。这能把我们目前观察到的"重嵌合下 GPU 优势收窄"转化成主动的、诚实的系统特性分析（Chimera 是分支极不规则的递归控制流，天然不适合 SIMT GPU——这是很好的 discussion 素材，审稿人会认可）。

---

## 6. 统计严谨性与实验控制（Methods 可复现性）

1. **重复次数**：每个主表单元格**独立重复 `n = 5` 次**（大型 GEM-X 747M / 3B 跑 3 次即可，注明 n）。报告中位数（Median）与四分位距（IQR）或标准差，箱线图/误差棒呈现在附录。
2. **冷热缓存分离**：
   - 默认报 **Warm page cache**（索引文件已在内存缓存，接近生产重复跑批）；
   - 补一张 **Cold page cache** 图（`sync; echo 3 > /proc/sys/vm/drop_caches` 清缓存 + 同盘同文件）——不同索引大小的 I/O 差异在冷缓存下才真实暴露。
3. **机器隔离**：主基准测试期间确保机器无外部负载（我们之前被外部负载干扰出 716s/455s 异常值，吃过亏）。测试前检查 `uptime` load average < 1，后台 kill 无关构建/下载任务，关闭桌面特效，锁定 CPU governor 为 `performance`（记录 BIOS 超频/PBO 状态）。
4. **输入与索引一致性**：统一 `.fq.gz` 输入文件（解压压缩不混入解析路径差异，统一 `--readFilesCommand "gzip -dc"` 或明确不用 command 的原生 `readFilesIn`——我们的 pipeline 支持直接读文件 slab，而原版 STAR 走自己的 readLoad；记录清楚）。索引使用官方 `genomeSAsparseD 1`、`--sjdbOverhang` 匹配读长。
5. **正确性核对自动化**：每次正式基准跑完自动执行 0-DIFF 校验脚本，任何一次不一致标红（不允许用坏结果算时间）。
   - L1：`Log.final.out`（去时间行）、`SJ.out.tab`、`ReadsPerGene.out.tab`、`Chimeric.out.junction`（排序后）；
   - L2：BAM 用 `samtools view` 解码后按 QNAME+FLAG+RNEXT+POS 排序比较全部字段（允许 `@PG` 命令行不同）；Solo 对比 `Solo.out/` 下矩阵 `sha256sum` 与 `Summary.csv`。

---

## 7. 论文图表清单（建议 8 主图 + 4 主表）

| 编号 | 内容 | 对应已有素材 |
| :--- | :--- | :--- |
| **Fig. 1** | 架构与流水线示意图：CPU reader / 12mer 排序 / GPU Seed+Tier-2 认证 / CPU stitch & chimera fallback / 异步 4-slot 重叠，标出跨平台后端（CUDA/HIP/Metal） | 新画（示意架构图，非结果图） |
| **Fig. 2** | 正确性与负载特性：CLI 参数组合 × 数据集的 0-DIFF 状态 + GPU fast-hit 率热力图 | 新测（Fig 4 也可拆进 Fig 3） |
| **Fig. 3** | 主基准结果：多数据集 ×（Vanilla CPU 多线程 / STAR_gpu CPU-only / STAR_gpu GPU / Parabricks）墙钟时间与加速比柱状图（含 n=5 误差棒），分轻/重 CLI | 重构已有 `fig4` |
| **Fig. 4** | STARsolo 专项：GEM-X 20M、全量 GEM-X 747M、3B 的吞吐（M reads/s）与加速比、Solo 输出 0-DIFF 证明，附 Parabricks RNA 对比 | 新测 |
| **Fig. 5** | 资源占用剖析：阶段堆叠时间条 + CPU% / RSS / GPU SM% / VRAM / 功耗随时间曲线（4 面板） | 复用升级已有 `fig3_system_telemetry_profiles` |
| **Fig. 6** | 扩展性与参数敏感性：(a) runThreadN 1–32 扩展曲线与并行效率；(b) limitBAMsortRAM × sortingThreadN 热力图；(c) cgroup 内存预算墙钟曲线（标出 Vanilla STAR OOM 阈值线） | 新测（最抓眼球的低内存实验放这里） |
| **Fig. 7** | 跨硬件泛化：NVIDIA 4090D / A100 / H100（+中端卡）、AMD 7900XTX、Apple M1 Max 上的加速比与能效（reads/kWh） | 新测 |
| **Fig. 8** | 优化轨迹与消融（Ablation）：从原版 STAR 到宿主 CPU 优化，再到 +零拷贝打包、+Tier-2 认证、+Chimera 快速通道、+peOverlap 逐步加速的瀑布图/轨迹图 | 升级已有 `fig1_optimization_trajectory` |
| **Tab. 1** | 平台与硬件配置表（CPU 型号/核数/内存频率/GPU 显存带宽/驱动 CUDA ROCm macOS 版本） | 整理 |
| **Tab. 2** | 精确基准数字总表（中位数 ± IQR、相对 Vanilla 加速比、相对 CPU-only 加速比、峰值 RSS） | 自动从 CSV 生成 |
| **Tab. 3** | 与 Parabricks 的功能与输出一致性对比表（是否 0-DIFF、支持平台、是否支持 STARsolo 特定模式、CLI 兼容、许可/部署成本） | 整理 |
| **Tab. 4（补表 Sx）** | 全量数据集 0-DIFF 统计（记录数、BAM 字节数或行哈希一致证明） | 已有 Mac 209M 记录数据 + CUDA/HIP 大集数据 |

> 注：之前 `fig2_gpu_cpu_equilibrium.pdf` 若对应旧的非 0-DIFF 数据或未发表测试，不要直接混用；所有入文图表必须由本次统一脚本产出，并附 CSV 原始数据与生成脚本。

---

## 8. 执行优先级与排期估算

### 阶段 0：准备与工具补齐（第 1–2 天）
- [ ] 在 pipeline 里加低开销 `Log.gpu_profile.tsv` 阶段计时打点（S3/S4/S5/S6 分项），默认关闭，`STAR_GPU_PROFILE=1` 开启；加 `LoadAndKeep` 模式正确性自测。
- [ ] 扩展 `sys_monitor.py` 支持 AMD（rocm-smi/amd-smi）和 Mac（powermetrics），统一输出 `telemetry.csv`（timestamp, rss_mb, cpu_pct, gpu_sm, vram_mb, power_w, read_mbps, write_mbps）。
- [ ] 写一套统一的 `run_paper_matrix.py` 调度器：串行执行每个 job（绝不并行跑基准），自动预热、控 cgroup、清缓存、跑 5 次、自动 0-DIFF 校验、输出 CSV。
- [ ] 确认 `--useMetal No` 在 CUDA/HIP 二进制同样有效（`P.useMetal` 是统一参数，已在 `apply_starcompat.py` 定义，默认 Yes；CUDA 版需确认 `useMetal="No"` 时确实走原版 `mapThreadsSpawn` 而不是部分走 GPU 优化路径——**这是 B1 基线成立的前提，必须先测**！）。

### 阶段 1：P0 必做核心实验（第 3–7 天，本机 + 租用算力并行推进）
1. 本机（4090D + 9950X）：`--useMetal No` 基线验证、Parabricks 安装与 P-A/P-B 配置对齐、线程/内存敏感性矩阵（本地跑不占租金）。
2. 租 H100 80GB 8 小时：跑全部主数据集（vanilla / CPU-only / GPU / Parabricks，n=5）+ 资源遥测采样。
3. 租 A100 80GB 6 小时：同上主矩阵（简化参数扫描）。
4. 租 AMD RX 7900 XTX 6–8 小时：用最新 v0.1.6 HIP 包跑主矩阵（含 B1 CPU-only 基线，补齐表格里 HIP 列缺 CPU-only 的问题）。
5. Mac M1 Max：用最新含 STARsolo 的 v0.1.6 macOS 包（注意索引必须 SAsparseD=1，提前从原始 fasta 生成 SAsparseD=1 GRCh38 索引再跑，或明确标注 Mac 索引参数）重跑 bulk 与 STARsolo 的 5 次中位数（替换当前 README 单次测量值和 S2 下回退的数值）。

### 阶段 2：P1 补强（第 2 周）
- 中端 GPU（16–24GB 显存）、Apple M3/M4 Max（若可借）、冷缓存对比、LoadAndKeep 常驻吞吐对比、Nsight Systems 时间线截图（展示 GPU/CPU overlap）。

### 阶段 3：制图与写作（第 3 周）
- 所有图统一用 `nature-figure` 规范出 PDF（矢量）+ PNG 300dpi + 对应 CSV，数据脚本归档进仓库（如 `paper/` 目录），确保审稿补材料可一键重画。

---

## 9. 最容易踩坑、提前规避的事项清单

1. **不要用 `--useMetal No` 就当它是纯原版 CPU**——先用 `diff` 和 `Log.out` 确认它跑的是否真是原版 `mapThreadsSpawn`（若内部仍走了我们的 host slab reader 或 patch，则要在文中准确称为"CPU-only host pipeline"，另以独立编译的官方 STAR 2.7.11b 为 B0）。
2. **Mac 上的索引 SAsparseD 问题**：Mac Metal 只对 `SAsparseD<=1` 走 GPU，现在 Mac 上 S2 索引会回退 CPU，做 Mac 论文数据时务必提前生成 SAsparseD=1 的 GRCh38 索引（约 28GB，Mac 64GB 内存可建），并核对 `Log.out` 里 Metal GPU 是否真运行。
3. **Parabricks 结果比对**：一定要关闭其默认 markdup 后再比映射率/基因数，否则审稿人看到计数差异会直接质疑对比方法。
4. **RAID/NVMe 与内存解压瓶颈**：STARsolo 20M 压缩读取时，CPU `zcat` 解压速度常成为 5–10s 级任务的下限。主表尽量固定统一的 `--readFilesCommand`（或不使用 command 直读未压缩/内部读取，保持三种实现输入路径完全一致）。
