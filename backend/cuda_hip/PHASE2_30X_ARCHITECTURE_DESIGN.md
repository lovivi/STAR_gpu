# Phase 2 架构设计：从 `3.2×–4.5×` 冲刺 `20×–35×`（全流水线 GPU 驻留 + 100% `0 DIFF`）

> **定位**：本文档为 `backend/cuda_hip/` 第二阶段（M5–M9）的完整技术调研、瓶颈量化、架构设计、显存规划与验收标准。  
> **核心铁律**：所有核心代码与设计均存放于本地 `backend/cuda_hip/`（不改动 `mac_metal/` 与本地 `third_party/STAR/`），保持 CUDA/HIP 单源码兼容，所有阶段均以原版 CPU STAR 2.7.11b 为金标准执行 **100% 逐位 `0 DIFF`** 校验。

---

## 1. 第一阶段瓶颈量化与阿姆达尔定律诊断

### 1.1 实测基准拆解（2,000,000 对 PE150，开启 Chimeric + `peOverlap` + `GeneCounts` + `BAM SortedByCoordinate`）

| 平台 | CPU 基线（16T / 8T） | GPU 端到端 | `idxBind` | `prodWait` | `gpuWait` | `cpuConsume` | `bamSort` | 端到端加速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RTX 4080S 32GB (CUDA)** | `17.92 s` / `21.90 s` | `5.663 s` | — | `930 ms` | `644 ms`（总核时） | **`2,390 ms` (42%)** | `550 ms` | `3.16×` / `3.87×` |
| **RX 7900 XTX 24GB (HIP)** | `9.469 s` / `13.101 s` | `2.930 s` | `96.2 ms` | `255.2 ms` | `344.3 ms` | **`1,711.3 ms` (61%)** | `204.4 ms` | `3.23×` / `4.47×` |

> **关键结论**：
> 1. **种子搜索算子本身已达 `36.14×`**（RTX 4080S `18.78 ms` vs 16T CPU `678.78 ms`，吞吐 `26.62M pairs/s`）。
> 2. **端到端受限于阿姆达尔定律**：在 Seed-Only 卸载架构下，即便 GPU 耗时降为 `0 ms`，CPU 侧残留的 `cpuConsume (1.71 s) + prodWait (0.26 s) + bamSort (0.20 s) + 启动收尾 (0.18 s) = 2.35 s` 直接把理论上限锁死在 **`4.03×`（vs 16T）/ `5.57×`（vs 8T）**。
> 3. **32 MB 基准过度偏袒 CPU**：Ryzen 7800X3D 拥有 96 MB 3D V-Cache，几乎将 `SAi`（93 MB）全部装入 L3；切换至真实 **30 GB 全人类 GRCh38** 后，CPU 随机查找 SA 退化为 100% DRAM Cache Miss，GPU 的高显存带宽优势还将额外放大 **`2×–3×`**。

---

## 2. 第二阶段目标与理论加速比路线（M5–M9）

目标：将架构从 **“GPU 种子算子加速”** 升级为 **“全流水线 GPU 驻留（GPU-Resident Aligner）”**，使 90%+ 的 reads 从 FASTQ 进显存到压缩后的有序 BAM 出显存全程零 CPU 介入，同时对 `<10%` 复杂/融合序列保留精确回退路径以守住 **100% `0 DIFF`**。

| 里程碑 | 核心改造内容 | 消灭的瓶颈 | 32 MB 2M 目标（vs 16T/8T） | 全人类 GRCh38 50M 目标（vs 16T/8T） |
| :--- | :--- | :--- | :---: | :---: |
| **M5（热身）** | 对齐 Stage C `ReadSeedSummary`：支持 5'/3' Soft-Clip + 单端双内含子 `sjdb` + Tier-3 Novel GT/AG | Tier-2/3 命中率 `70% -> 90%+`，CPU `stitchPieces` 降 `3×` | `~2.1 s`（`4.5×` / `6.2×`） | `8×–12×` / `12×–18×` |
| **M6（P0）** | **GPU 直出 BAM v1 二进制记录**（`gpu_bam_emitter.cuh`）+ Warp 聚合 `GeneCounts`/`SJ` | 砍掉 90%+ read 的 CPU `Transcript` + `alignBAM()`，`cpuConsume` `1,711ms -> <250ms` | **`~1.1–1.3 s`**（`7.5×–8.5×` / `10×–12×`） | **`15×–22×`** / **`22×–32×`** |
| **M7（P1）** | **GPU 坐标基数排序（CUB / rocPRIM）+ GPU 并行 BGZF 压缩（64 KB 块 Deflate + CRC32）** | `bamSort` `204ms -> ~15ms`；PCIe D2H 体积缩 `4×`（直接回传压缩 `.bam` 字节流） | **`~0.8–1.0 s`**（`9.5×–12×` / `13×–16×`） | **`20×–28×`** / **`30×–42×`** |
| **M8（P0b）** | **GPU `stitchPieces` 动态规划核函数**（处理剩余 ~8% indel / 多外显子 / multi-mapper） | `cpuConsume` 进一步压至 `<80 ms`（仅 `<1%` 融合/溢出回退 CPU） | **`~0.7 s`**（`13×` / `18×`） | **`25×–33×`** / **`38×–50×`** |
| **M9（P2）** | **GPU FASTQ 换行扫描 + 01234 编码 + GPU `peOverlap` 位并行检测** + 全人类 GRCh38 验收 | `prodWait` `255ms -> <50ms`，端到端全链路 GPU 化 | **`~0.6 s`**（`15×` / `21×`） | **`28×–38×`** / **`42×–55×`** |

---

## 3. 核心模块详细设计（保证 100% `0 DIFF`）

### 3.1 M6：GPU 直出 BAM v1 二进制记录（`include/gpu_bam_emitter.cuh`）

当一条 PE/SE read 满足以下安全条件时（覆盖 90%+ 常规比对），GPU 直接将其编码为标准 **BAM v1 小端二进制记录**，写入显存 Arena 缓冲 `d_bam_arena`，**彻底绕过 CPU `ReadAlign::outputAlignments()`**：
- 准入条件：`fast_ok ∈ {1, 2}`（Contig 或已注释 `sjdb` 剪接）、`overflow == 0`、`!P.var.yes && !P.wasp.yes`、`chrL == chrR`、`chim_safe == true`（比对得分高于 `nonchimScoreDropMin` 阈值，不会触发嵌合体检测）。
- **严格二进制布局（对齐 `ReadAlign_alignBAM.cpp`）**：
  1. `int32_t block_size`：记录总字节数（不含自身 4 字节）
  2. `int32_t refID`（`chrL`），`int32_t pos`（0-based `cStart`）
  3. `uint32_t bin_mq_nl`：`(reg2bin(beg, end) << 16) | (mapq << 8) | (l_read_name)`，其中唯一比对 `mapq = P.outSAMmapqUnique`（默认 `255`），`l_read_name = strlen(qname) + 1`（含 `\0`）
  4. `uint32_t flag_nc`：`(bam_flag << 16) | n_cigar_op`；PE flag 严格遵循 STAR：`0x1 | 0x2 | (is_rev ? 0x10 : 0) | (mate_rev ? 0x20 : 0) | (is_r1 ? 0x40 : 0x80)`
  5. `int32_t l_seq`，`int32_t next_refID`，`int32_t next_pos`，`int32_t tlen`（严格匹配 STAR 符号约定：`left_mate` 正值、`right_mate` 负值）
  6. `read_name[l_read_name]`（从 Pinned RAW FASTQ slab 直接拷贝，GPU 零字符串解析）
  7. `uint32_t cigar[n_cigar_op]`：支持 `[cL S] [ex0 M] [intron0 N] [ex1 M] [intron1 N] [ex2 M] [cR S]`
  8. `uint8_t seq[(l_seq + 1) / 2]`：4-bit IUPAC 压缩（`A=1, C=2, G=4, T=8, N=15`，高 4 位存偶数碱基、低 4 位存奇数碱基；反向链自动反向互补）
  9. `uint8_t qual[l_seq]`：Phred 原始值（`ASCII - 33`，反向链自动反转）
  10. **STAR 标准 Aux Tags（顺序与类型逐字节对齐）**：
      - `NH:i:1`（`int32` 或 `uint8` 严格对齐 `BAMfunctions.cpp` 中 `bam_aux_append` 最小整型编码规则：`C` for `0..255`，`i` for `int32`！）
      - `HI:i:1`
      - `AS:i:<maxScore>`
      - `nM:i:<nMM>`
      - 若含剪接且用户开启 `jM`/`jI`：`jM:B:c,...` 与 `jI:B:i,...`
- **无锁显存分配**：使用 256 线程块内 `__shared__` LDS 聚合总字节数，每块仅 1 次 `atomicAdd(d_arena_cursor, block_bytes)`，彻底避免全局原子争用。
- **排序键生成（严格对齐 `BAMbinSortByCoordinate.cpp`）**：
  每条记录同时输出一个 24 字节 `BamSortKey`：
  ```cpp
  struct BamSortKey {
      uint64_t pos_key;    // (uint64_t(refID) << 32) | uint64_t(pos)
      uint64_t iread_key;  // (iReadAll << 32) | mate_ord -> 保证同坐标 100% 确定性 tie-break!
      uint32_t rec_offset; // 指向 d_bam_arena 中的字节偏移
      uint32_t rec_bytes;  // 含 block_size 的完整记录长度
  };
  ```
- **残余 10% CPU 回退记录合流**：CPU 端消费完 `<10%` 复杂/融合 reads 后，将其少量 BAM 记录追加到同一批次的 `BamSortKey` + Arena，进入 M7 统一 GPU 排序，确保最终 BAM **100% 逐记录 `0 DIFF`**。

### 3.2 M7：GPU 坐标基数排序 + GPU 并行 BGZF 压缩

1. **坐标排序（`CUB::DeviceRadixSort` / `rocPRIM`）**：
   - 将 `(pos_key, iread_key)` 两次稳定基数排序（先按低 64 位 `iread_key`，再按高 64 位 `pos_key`），或按基因组坐标 Bin 分桶后桶内排序。
   - 在 4090 / L40S / A100 上，400 万条 `BamSortKey` 的基数排序耗时仅 **`~4–6 ms`**（CPU `std::sort` 为 `~120–200 ms`）。
2. **有序 BAM 聚集与 64 KB 切块**：
   - 依据排序后的 `rec_offset`/`rec_bytes` 做前缀和（`DeviceScan::ExclusiveSum`），由 Gather Kernel 将 BAM 记录按最终坐标顺序紧密排列到 `d_sorted_bam`，按 `65,280 B`（`BGZF_BLOCK_SIZE`）逻辑切分为 $K$ 个独立块。
3. **GPU 块级并行 BGZF（RFC1951 Deflate + CRC32）**：
   - **路径 A（NVIDIA 优先）**：直接调用 `nvCOMP` `deflate` 批压缩 API（单卡吞吐 `15–40 GB/s`），再用 1 个轻量级 CUDA Kernel 并行计算每块 CRC32 并封装 18 字节 BGZF 头（含 `BC` 子字段与 `BSIZE`）+ 8 字节尾（`CRC32 + ISIZE`）。
   - **路径 B（跨平台 CUDA/HIP 通用自研）**：每 1 个 Warp（32/64 线程）负责 1 个 64 KB 块，采用与 Stage B `htslib/bgzf.c` 同源的 **8-bit 轻量哈希 + Fixed-Huffman / Stored-Fallback RFC1951 编码器**，零外部依赖，CUDA/HIP 双端可用。
   - **落盘**：PCIe D2H 仅回传压缩后的 `.bam` 字节流（体积缩减 `~4×`），主机侧直接 `write()` 顺序写盘（零额外内存拷贝）。

### 3.3 M8 & M9：GPU `stitchPieces` DP + GPU FASTQ/`peOverlap`

- **M8（GPU `stitchPieces`）**：将未命中 Tier-2/3 的 ~8% reads 通过 `star_mmp_compact_fallback_kernel` 压缩为稠密队列，每条 read 分配 1 个 Warp（32 线程）并行计算 `SeedPiece` 间转移矩阵（基因组距离、内含子 motif、错配罚分），回溯最优路径后直接复用 M6 的 `BamRecordWriter`。
- **M9（GPU FASTQ + `peOverlap`）**：CPU 仅用双线程 `pread()` 将 20 MiB 原始 FASTQ slab 读入 `cudaHostRegister` 锁页内存；GPU Kernel 按 4 KB 切片并行查找 `\n` 偏移、做 32-byte 向量化 `01234` 编码与 `evalPackedOverlap256` 重叠检测。

---

## 4. 显存预算规划（全人类 GRCh38 30 GB 实机方案）

| 缓冲区 | 32 MB 基准（2M reads） | 全人类 GRCh38（`sparseD=1`，单批 64K reads / 窗口 2M reads） | 备注 |
| :--- | :---: | :---: | :--- |
| **基因组索引 (`G1 + SA + SAi + SJDB`)** | `0.38 GiB` | **`30.8 GiB`** | 48 GB / 80 GB 卡 Tier 1 全常驻 |
| **4 槽异步输入/种子缓冲 (`seq + pieces + sum`)** | `0.45 GiB` | `0.80 GiB` | 4 槽双缓冲隐藏 PCIe |
| **GPU BAM Arena + `BamSortKey` 排序缓冲** | `1.20 GiB` | `8.0–12.0 GiB`（按 Bin 流式刷盘） | 约 `2M` reads/窗口（~600 MB 原始 BAM） |
| **GPU BGZF 压缩输出 + CUB 临时工作区** | `0.40 GiB` | `2.0 GiB` | 压缩率 ~25% |
| **合计峰值显存** | **`~2.5 GiB`** | **`~42–46 GiB`** | **48 GB 卡（L40S / 4090 48G）刚好满血 Tier 1；80 GB 卡（A100/H100）可装更大排序窗口** |

---

## 5. 新机器上线 5 分钟冷启动验收清单（零租金浪费）

拿到新机器后，按以下顺序直接开跑：
1. **硬件与工具链探针（30 秒）**：核验 `nvidia-smi`（显存 ≥ 48 GB / 24 GB）、`nvcc --version`（CUDA ≥ 12.2）、`which nsys ncu`、`df -h`（可用空间 ≥ 120 GB）、`free -h`（内存 ≥ 64 GB）。
2. **基线回归（2 分钟）**：在 `/tmp/gpubio_run` 编译并跑通现有 M1–M4（`verify_operators` + `STAR_cuda` 2M `0 DIFF`）+ `nsys profile` 抓出精确时间线。
3. **M5 → M6 → M7 逐项推进**：
   - 每完成一个里程碑，必须通过 **独立单元测试（如 `test_gpu_bam_emitter`）+ 端到端 `samtools view` / `SJ.out.tab` / `ReadsPerGene.out.tab` / `Chimeric.out.junction` 100% `0 DIFF` 校验**。
   - M6 完成后立即压测 2M `BAM Sort`，验收目标：**`< 1.3 s`（`≥ 8×` vs 16T CPU）**。
   - M7 完成后压测 2M `BAM Sort`（目标 **`< 1.0 s`**）并切换至全人类 GRCh38 验证 **`20×–35×`** 真实吞吐。
4. **收尾铁律**：全部源码与报告同步回本地 `/Volumes/nvme2t/project/gpubio/backend/cuda_hip/`，清空远端临时目录。

---

## 6. 全人类 GRCh38.p14 实测校准与优先级重排（2026-12-08）

在 **RTX 4090 48 GB + 28.6 GB GRCh38.p14 + GENCODE v47** 上跑通 2M/8M 端到端全流程后（`STAR_cuda_s8` 稳态 **`845.2 M reads/hr`，`5.28×` vs 16T CPU**，100.000% `0 DIFF`），实测剖析对上述早期规划作出关键校准：

1. **当前第一瓶颈不是 `bamSort`（8M 仅 `1.346 s`，占比 3.2%）或 `idxBind`（`1.71 ms`），而是回退 CPU 的 `stitch3`（占 CPU 消费侧 ~75%）**；GPU kernel 在 8M 稳态仅跑 `2.700–3.071 s`（利用率 `<10%`）。
2. **回退 CPU 的 92.8% 集中在两大可迁移目标**：
   - **`uniq_noindel`（52.4%，`68.6 s` 线程时）**：核心拦截点为 `8(sj_cons)`（133.9K）、`7(nov_fail)`（116.9K）、`15(no_g0)`（72.0K）及 `CPU_rej` `m_nochim0`（43.3K）。优先在 GPU 认证器中扩展这些分支，可先把 Tier-2/3 从 `55.71%` 拉升至 `70%+`。
   - **`multimap`（40.4%，`52.9 s` 线程时）**：`na<=512`（65.3%）与 `na>512`（23.9%）占 `fb_pe` 耗时近九成。需将原 M8 细化为 **GPU Window-level 剪枝 + Top-K 窗口/对角预筛**，在送回 CPU `stitchWindowAligns` 前把大量低分/冗余窗口在显存内直接裁掉。
3. **执行顺序调整**：先闭合 `s14B` 的 `+16 B` BAM 差异 → 收编 `m_nochim0` 与 `uniq_noindel` 扩展 → 上线 GPU `multimap` 窗口剪枝 → 当 `cpuConsume` 压到 `bamSort`/写盘同一量级后，再接回 M6/M7（GPU BAM 编码与排序）。
