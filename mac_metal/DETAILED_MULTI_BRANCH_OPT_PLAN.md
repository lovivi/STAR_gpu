# STAR 2.7.11b Apple Silicon Metal 多分支深度优化路线图与消融记录

## 1. 总体目标与完成状态

- **阶段目标**：在不破坏上游 STAR 2.7.11b 任何参数语义且保持 **100.000% 零差异（`0 DIFF`）** 的前提下，在 Apple M1 Max 物理硬件上将端到端加速比推进至 **`10×+`**（2M 持续流式吞吐突破 `10.4×–11.8×`，500K 短任务逼近 `9×–10×`）。
- **当前状态**：**阶段 A (`M10.5`) 与阶段 B (`M11`) 已全部完成并通过物理真机全量验证**。

## 2. 分阶段里程碑执行记录

### 2.1 M0–M7：异构流水线基座与一阶共线快路径（已完成，Git `99aad54` / `4b4aa9d`）
- 建立跨平台无状态 MMP 算子头文件 `star_mmp_ops.hpp`（C++20 / MSL 双目标同源编译）。
- 实现 16 KiB 页对齐 UMA 零拷贝绑定与三级流水线（FASTQ 预处理 $\rightarrow$ Metal GPU 种子搜索 $\rightarrow$ 10 核 OpenMP 消费拼接）。
- 实测：500K `5.03×–6.76×`，2M `BAM Sorted` `5.45×–5.59×`（`5.52–5.87 s`）。

### 2.2 M8–M9：启动零拷贝化与二阶注释剪接 `sjdb` 快路径（已完成）
- 修复多文件 `openReadsFiles` 串行开销（`94.7 ms -> 0.8 ms`），扁平化 `WA_flat` + 惰性 `trArray` + 并行初始化 `RAchunk`（`102.8 ms -> 9.0 ms`）。
- 扩展二阶 GPU 验证器支持注释剪接位点（`fast_ok == 2`，单对读段最多 2 个内含子）与 0 错配 `peOverlap` 合并查询剪枝（`fast_ok == 3`），快路径命中率跃升至 **`70.1%`**（`350,271 / 500,000`）。

### 2.3 阶段 A (`M10.5`)：硬件间接稠密派发 + 流式并行 BGZF + 零拷贝直绑（已完成，Git `98d1d37` / `f71efbd`）
- **GPU 侧**：引入磁盘预编译 `.metallib` + `MTLBinaryArchive` 双层缓存（热启动 `<1 ms`）；Pass 3 采用 `dispatchThreadgroupsWithIndirectBuffer:` 硬件间接稠密派发消除 85% 空转线程；恢复低寄存器探针与单遍非剪接验证。
- **主机与 I/O 侧**：`Read0/Qual0/readName` 指针零拷贝直绑；`BAMoutput` L1 热缓存流式并行 BGZF 压缩 + `bamSortByCoordinate` 未初始化输出缓冲；修复 `WithinBAM` 嵌合记录 `ATTR_NM` 标签一致性。
- **阶段 A 实测**：500K `None 0.93s (9.23×)`、`SAM 1.07s (8.60×)`、`BAM Unsorted 1.18s (7.97×)`、`BAM Sorted 1.19s (8.30×)`；2M `BAM Sorted 3.89s (7.74×–8.44×)`，`100% 0 DIFF`。

### 2.4 阶段 B (`M11`)：四重缓冲重叠 + `1.55 GB/s` 快速 RFC 1951 BGZF + `SAindex` 零拷贝 `mmap` + 内存嵌合体归并（已完成）
- **四槽异步环形缓冲（`kAsyncSlots = 4`）与 Batch-0 `8,192` 点火重叠**：先启动 `producer` 读取首批 FASTQ 再绑定 Metal 队列，`prodWait` 从 `48.8 ms` 压降至 **`0.22–0.34 ms`**。
- **`SAindex`（`93 MB`）零拷贝 `mmap` + 10 核并行 16 KiB 页表预触页**：连同 `SA`（`255 MB`）一并消除系统读拷贝与 GPU UAT 软缺页停顿，`genomeLoad` 压降至 **`15–17 ms`**、`gpuProbe = 0 ms`。
- **自研 `bgzf_deflate_fast_rfc1951` + Apple `<compression.h>` 分级混合压缩引擎**：单核吞吐达 **`1,553.5 MB/s`**（`zlib-6` 的 `13.40×`），将 500K `bamSort` 压降至 `99.1–122.1 ms`，2M `BAM Unsorted` 压至 **`2.86 s`**，`2M BAM Sorted` 压至 **`2.89 s`**（**`10.42×–11.36×`**）。
- **纯内存 `Chimeric.out.junction` 合并 + `36 MiB` 线程 SAM 缓冲 + `F_PREALLOCATE`**：500K `SAM` 压至 **`0.95 s`**（内部 `10.16×`），`2M None` 压至 **`2.79 s`**（**`10.79×–11.77×`**），`seqCat` 压降至 **`1.47–1.94 ms`**。
- **跨分片核函数零栈溢出修复**：以编译期常量下标 `select_shard_ptr` 替代动态指针数组下标，消除 LLVM SROA 失效引发的设备栈帧溢出。

## 3. 消融实验与负优化规避清单（Ablation Log）

| 实验分支 | 实测影响 | 根因诊断 | 最终决策 |
| :--- | :---: | :--- | :---: |
| 批内 CPU+GPU 6% 尾切分 (`eval_cpu_tail_read`) | `loopTotal` `757 ms -> 1,338 ms`（退化 `-77%`） | 与 10 核 `cpuConsume` 抢占 P 核并阻塞批次同步屏障 | **废弃**（保持 100% GPU 种子搜索） |
| 500K 主机端 12-mer 基数重排 (`read_perm`) | 500K 端到端慢 `+220 ms` | 聚簇高重复串联读段加剧 SIMD 尾发散，打散 `SeedPiece` 写出地址 | **默认关闭**（仅保留接口供超大索引实验） |
| 探针循环内叠加 8-base funnel `ind1` 打包 + 双 `SAindex` 合并解包 | 触发寄存器溢出与 `Impacting Interactivity` | 单核活跃寄存器超限导致线程组驻留率暴跌并触发设备内存栈溢出 | **回退并锁定精简低寄存器探针 + `tg = 128`** |
| Threadgroup SRAM 种子暂存池 (`star_mmp_direct_tgsram_kernel`) | 比 `Direct` 慢约 `8%–12%` | `20 × 16 B = 320 B/线程` 占用 `20 KiB/TG` 共享内存，限制每核驻留线程组数 | **仅保留于二级库供论文消融对比** |

### 2.5 阶段 C (`M12`)：三阶未注释经典 GT/AG & CT/AC 单内含子新剪接 GPU 快路径（已完成）
- **零结构体膨胀三阶协议（`fast_ok == 4U` + `fast_novel_flags`）**：在不触碰 Pass 1 低寄存器探针的前提下，于 Pass 2（`try_certify_fast_contig_t`）内单遍跟踪每 mate 最多 2 个共线基因组偏移 `(g_off0, g_off1)`，并在 `±12 bp` 窗口扫描唯一经典 `GT..AG (+)` / `CT..AC (-)` 剪接点（`±6 bp` 零错配，单侧外显子错配 `<= 1`）。
- **严格内部边界短重复种子过滤**：将 Pass 2 种子数上限由 `16` 提至 `24`，并仅跳过严格位于读段内部（距两端 `>= 16 bp`）的 `< 16 bp` 多重边界 k-mer（完整保留全部边缘短种子与唯一 `nrep == 1` 种子，彻底杜绝边缘 `8–10 bp` 次优剪接漏报）。
- **主机端 `jjL/jjR` 与 `binarySearch2` `sjdb` 提升对齐**：在 `StarMetalPipeline.cpp` 中精确还原 `stitchAlignToTranscript.cpp` 的微同源重复移位、注释库提升、悬垂过滤与 `peOverlap` 合并剪枝。
- **物理 M1 Max 实测结果**：
  - **注释基准（500K）**：快路径覆盖率从 `70.1%` 提升至 **`71.2%`**（`355,976 / 500K`），`SAM`（`984,130` 行）与 `WithinBAM` 二进制 `BAM Sorted`（`1,024,478` 条）均保持 **100.000% `0 DIFF`**。
  - **无 GTF 未注释新剪接基准（`idx_no_gtf`）**：三阶 `novel=` 命中 **`81,322 / 500K`**（2M 达 **`325,288`**），未注释数据快路径总覆盖率由 `45.2%` 跃升至 **`62.5%`**，`2M BAM Sorted` 的 `cpuConsume` 压缩 **`-32.6%`**（`3,558.4 ms -> 2,399.7 ms`），端到端达 **`7.34×–8.20×`**（500K `None 1.061 s = 8.20×`、`BAM Unsorted 1.154 s = 8.04×`、2M `BAM Sorted 3.752 s = 7.62×`），全部 `1,201` 条未注释 `col6 == 0` 剪接位点、`986,632` 条二进制 BAM 记录（`284,773,982` 字节）与 `25,002` 条嵌合体记录实现 **100.000% `0 DIFF`**。

## 4. 后续演进方向（阶段 D 展望：面向跨平台论文发表）

1. **CUDA / HIP 同源后端接入**：直接复用 `star_mmp_ops.hpp`（含一/二/三阶完整快路径）与 `bgzf_deflate_fast_rfc1951` 流式并行 BGZF 管线，在 NVIDIA RTX 4090 / H100（`1–3.35 TB/s` HBM）与 AMD MI300X 上验证全人类 GRCh38 + GENCODE 30–50M 真实肿瘤样本扩展性。
