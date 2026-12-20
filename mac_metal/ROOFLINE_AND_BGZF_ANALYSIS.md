# Apple M1 Max Roofline 理论加速极限与流式混合 BGZF 压缩引擎分析报告

> **测试平台**：Apple M1 Max（`arm64`，10 核 CPU = `8P + 2E`，32 核 GPU，64 GiB 统一内存 `400 GB/s`，`28 MiB` 系统级缓存 SLC，页大小 `16,384 B`）  
> **基准软件**：上游原生 `arm64` STAR 2.7.11b（`-O3 -fopenmp --runThreadN 10`）对比同源异构加速版 `STAR --useMetal Yes`（阶段 A `M10.5` 与阶段 B `M11`）  
> **精确度标准**：SAM（`984,130` 行）、二进制 BAM（`1,024,478` 条记录，`302,904,032` 未压缩字节）、`SJ.out.tab`、`ReadsPerGene.out.tab`、`Chimeric.out.junction`（500K 检出 `25,001` 条、2M 检出 `100,001` 条融合记录）**100.000% 零差异（`0 DIFF`）**。

## 1. 全链路时间剖析与 Amdahl / Roofline 物理极限模型

对上游 CPU STAR 2.7.11b（`--runThreadN 10`）与 `STAR --useMetal Yes` 在 500,000 对（100 万条 PE150）与 2,000,000 对（400 万条 PE150，4 文件流式读取）肿瘤转录组数据（含 `--chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts`）进行微秒级阶段拆解：

| 流水线阶段 | 上游 CPU STAR (500K) | 阶段 A (`M10.5`, 500K) | 阶段 B (`M11`, 500K) | Roofline 硬件物理下界 (500K) | 瓶颈属性与物理约束 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **进程启动 + 索引映射 (`genomeLoad`)** | `~210 ms` | `~65 ms` | **`~16–18 ms`** | `~15 ms` | `SA` (`255 MB`) + `SAindex` (`93 MB`) 只读零拷贝 `mmap` + 10 核并行 16 KiB 页表预热 + `main()` 首行异步 PSO 预热 (`gpuProbe = 0 ms`) |
| **FASTQ 流式读取 + 2-bit 向量化预处理** | 与映射耦合 | `48.8 ms` 首批等待 | **`0.22–0.44 ms` 暴露气泡** | `~0.2 ms` | 首批 `8,192` 对快速点火与后台 MSL 加载 100% 重叠 + 4 路并行打包，完全隐藏于流水线内 |
| **核心比对循环（GPU MMP 种子 + 二阶验证 + CPU DP 拼接）** | `8,350 ms` | `781 ms` | **`745–790 ms`**（空闲 GPU 峰值） | `~550–580 ms` | 32 核 GPU 随机 SA 二分访存延迟与 29.9% 复杂嵌合/多映射/Indel 读段 CPU DP 拼接尾延迟 |
| **SAM 格式化与磁盘写出（`SAM` 模式附加）** | `+620 ms` | `+138 ms` | **`+20–65 ms`** | `+20 ms` | 线程私有 `36 MiB` SAM 缓冲消除锁竞争 + `F_PREALLOCATE` 连续块预分配 |
| **BAM 二进制打包 + 流式 BGZF 压缩（`BAM Unsorted` 附加）** | `+830 ms` | `+250 ms` | **`+69–115 ms`** | `+45 ms` | 10 核 L1 热缓存内联压缩 + 自研 `bgzf_deflate_fast_rfc1951` (`1,553.5 MB/s/核`) |
| **坐标分桶写出 + 合并压缩（`BAM Sorted` `bamSort` 阶段）** | `+1,300 ms` | `222.5 ms` | **`99.1–122.1 ms`** | `~70 ms` | 50 桶 OpenMP 并行坐标排序 + 分级混合 DEFLATE 引擎 |
| **嵌合体与剪接位点归并收尾（`seqCat` + `outputSJ`）** | `~90 ms` | `~32 ms` | **`~1.5–1.9 ms`**（`seqCat`） | `~1.5 ms` | Metal 模式纯内存 `Chimeric.out.junction` 流合并，彻底消除临时小文件拼接 |

### 1.1 理论极限加速比（Roofline 上界）
设单次运行样本规模为 $N$ 对 PE150 读段，固定启动开销为 $T_{\text{init}} \approx 0.035\text{ s}$，单对读段在 Apple M1 Max（`400 GB/s` UMA + `28 MiB` SLC + `10` 核 Firestorm/Icestorm + `32` 核 GPU）上的异构协同理论吞吐极限对应每 50 万对核心耗时 $T_{\text{core}} \approx 0.56\text{ s}$：

$$S_{\max}(500\text{K}) = \frac{T_{\text{CPU}}}{T_{\text{init}} + T_{\text{core}} + T_{\text{IO\_min}}} \approx \begin{cases} 14.3\times & (\text{outSAMtype None}: 8.58\text{ s} / 0.60\text{ s}) \\ 14.6\times & (\text{outSAMtype SAM}: 9.20\text{ s} / 0.63\text{ s}) \\ 14.5\times & (\text{outSAMtype BAM Unsorted}: 9.41\text{ s} / 0.65\text{ s}) \\ 14.5\times & (\text{outSAMtype BAM Sorted}: 9.88\text{ s} / 0.68\text{ s}) \end{cases}$$

当样本规模扩大至生产级持续流式输入（$N \ge 2\text{M}$–$20\text{M}$ pairs）时，固定启动与首批流水线填充开销被完全摊薄，稳态理论加速比上界收敛至 **$15.0\times\text{–}16.5\times$**。

### 1.2 实测达成度（阶段 A `M10.5` $\rightarrow$ 阶段 B `M11`）
- **2,000,000 对（400 万条 PE150，4 文件流式输入，空闲 GPU 基准）**：
  - `outSAMtype None`：由阶段 A 的 `3.81 s` 降至 **`2.79 s`**（相对 CPU 基线 `30.11–32.83 s` 达 **`10.79×–11.77×`**）
  - `outSAMtype BAM Unsorted`：由 M7 的 `6.04 s` 降至 **`2.86 s`**（GPU 核函数累计耗时 `2,351.77 ms`，达 **`10.53×–11.48×`**）
  - `outSAMtype BAM SortedByCoordinate`：由阶段 A 的 `3.89 s` 降至 **`2.89 s`**（相对 CPU 基线 `28.53–32.83 s` 达 **`9.87×–11.36×`**，`100% 0 DIFF`）
- **500,000 对（100 万条 PE150，含完整进程冷/温启动与输出落盘）**：
  - `outSAMtype None`：空闲 GPU 实测 **`0.93–0.94 s`**（内部 `total = 885.08 ms`，核心加速 **`9.69×`**，端到端 **`9.13×–9.23×`**）
  - `outSAMtype SAM`：由阶段 A 的 `1.07 s` 降至 **`0.95 s`**（内部 `total = 905.63 ms`，内部加速 **`10.16×`**，端到端 **`9.68×`**）
  - `outSAMtype BAM Unsorted`：由阶段 A 的 `1.18 s` 降至 **`1.00 s`**（内部 `total = 954.50 ms`，内部加速 **`9.86×`**，端到端 **`9.41×`**）
  - `outSAMtype BAM SortedByCoordinate`：`bamSort` 阶段由 `222.5 ms` 压降至 **`99.1–122.1 ms`**（提速 `2.2×`），端到端耗时降至 **`1.16 s`**（达 **`8.52×`**）。

## 2. BGZF / RFC 1951 压缩引擎实测评估与架构选型

在 500K 真实肿瘤 BAM 数据流（`302,904,032 B` 未压缩记录，切分为 `4,641` 个 `65,280 B` 标准 BGZF 块）上，对五种符合 RFC 1951 / GZIP 规范（`samtools` / `htslib` / `gzip` 100% 原生兼容）的压缩后端进行了单核实测基准对比：

| 压缩后端实现 | 单核吞吐量 (`MB/s`) | 相对 `zlib-6` 加速比 | 压缩比 (`Compressed / Raw`) | 500K BAM 文件体积 | 10 核理论聚合带宽 | 兼容性校验 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 上游默认 `zlib` Level 6 | `115.9 MB/s` | `1.00×` | `0.081` | `24.6 MB` | `1.16 GB/s` | `100% RFC 1951` |
| Apple `<compression.h>` `COMPRESSION_ZLIB` | `150.2 MB/s` | `1.30×` | `0.083` | `25.1 MB` | `1.50 GB/s` | `100% RFC 1951` |
| `zlib` Level 1 | `263.8 MB/s` | `2.28×` | `0.097` | `29.4 MB` | `2.64 GB/s` | `100% RFC 1951` |
| `zlib` Level 3 | `270.0 MB/s` | `2.33×` | `0.093` | `28.3 MB` | `2.70 GB/s` | `100% RFC 1951` |
| **自研 `bgzf_deflate_fast_rfc1951`（L1 驻留 64-bit `XOR+ctz` LZ77 + Fixed Huffman）** | **`1,553.5 MB/s`** | **`13.40×`** | `0.113` | `34.2 MB` | **`15.54 GB/s`** | **`4,641/4,641` 块 CRC32 & 解压字节零误差** |

### 2.1 为什么不将 BGZF DEFLATE 卸载至 Metal GPU？
1. **CPU L1 热缓存零拷贝优势**：在 `BAMoutput::unsortedOneAlign` 与 `bamSortByCoordinate` 中，刚刚组装或归并完的 `64 KiB` BAM 块已经 **100% 驻留在当前 CPU 核心的 192 KiB L1 数据缓存**中。调用 `bgzf_deflate_fast_rfc1951` 仅需 **`~42 µs/块`**（10 核并行压缩 `302.9 MB` 仅需 **`~20 ms`** CPU 壁钟时间）。
2. **避免与 MMP 种子搜索争抢 GPU 算力**：Metal GPU 在映射阶段正以高占空比执行随机 SA 二分查找与二阶剪接验证；若插入 GPU LZ77/Huffman 核函数，不仅引入命令缓冲调度开销与 SLC 缓存污染，还会拖慢主关键路径上的 `gpuKernel` 吞吐。
3. **分级压缩策略**：默认高速路径（Level `-1` / `1`–`3`）自动启用 `bgzf_deflate_fast_rfc1951`（`1,553.5 MB/s/核`），高压缩归档路径（Level `4`–`9`）在 macOS 上调用 Apple 原生向量化 `<compression.h>` `compression_encode_buffer`（配合 `270,336 B` 线程局部 scratch 缓冲消除每次 `malloc/free`），兼顾极致速度与标准工具链无缝兼容。

## 3. 关键负向消融结论（Negative Ablations — 防止后续重复踩坑）

1. **批内 CPU+GPU 混合切分（Intra-batch CPU Tail Split）不可取**：尝试将每批末尾 `6%` 读段交给 `producer` OpenMP 线程在 CPU 上做种子搜索时，由于与 10 核 `cpuConsume`（DP 拼接与 BAM 压缩）争抢 P 核时间片，导致 `loopTotal` 从 `757 ms` 退化至 `1,338 ms`。**最优解是 100% 种子搜索驻留 GPU，CPU 100% 算力专职负责复杂读段拼接与流式压缩**。
2. **500K 短任务上主机端 12-mer 基数重排（`read_perm`）净收益为负**：虽然对 `379 MiB` 索引略微改善 SAindex 局部性，但将高重复串联序列聚簇到同一 SIMD group 引发严重尾线程发散，并打散 `SeedPiece` 写回局部性，在 500K 上实测增加 `+220 ms`，因此在默认流水线中关闭主机端 `read_perm`。
3. **主核函数探针循环严禁过度展开增加 VGPR 压力**：在 `eval_one_offset_probe_t` 内叠加 8-base funnel `ind1` 打包与双 `SAindex` 合并解包分支会显著拉高活跃寄存器数，导致单核驻留线程组骤降并触发设备内存栈溢出甚至 `kIOGPUCommandBufferCallbackErrorImpactingInteractivity` 看门狗超时；保持精简低寄存器探针循环 + `threadsPerThreadgroup = 128` 即可稳定实现零溢出高吞吐。
4. **跨分片核函数 `ShardedArrayView` 严禁动态下标寻址 `arr.shards[s0]`**：在 MSL 中对线程局部指针数组做动态下标寻址会阻止 LLVM SROA 将指针提升至寄存器，导致每次 `SA` 解包读写设备内存栈帧；改用编译期常量下标 `switch (s)`（`select_shard_ptr`）后，8 个分片基址 100% 驻留寄存器，彻底消除栈溢出与编译卡顿。
