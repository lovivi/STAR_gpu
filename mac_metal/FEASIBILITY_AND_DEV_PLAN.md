# macOS (Apple Silicon Metal) 后端可行性分析与开发方案

> **模块目录**：`/Volumes/nvme2t/project/gpubio/mac_metal`  
> **定位**：负责 `STAR 2.7.11b` 异构加速项目在 macOS（Apple Silicon 统一内存 GPU）上的原型验证、零拷贝内存引擎、MSL 核函数实现及桌面端评测实验。

---

## 1. 本机实测硬件与开发环境盘点

通过本机探针实测，当前开发机的硬件与软件基线如下：

| 维度 | 本机实测配置 | 对 STAR 2.7.11b Metal 开发的意义 |
| :--- | :--- | :--- |
| **SoC 芯片** | **Apple M1 Max** (`arm64`) | 10 核 CPU（8 性能核 + 2 能效核）+ 高规格集成 GPU，具备 **400 GB/s** 统一内存带宽。 |
| **统一内存（UMA）** | **64 GB** (`68,719,476,736` bytes) | **重大利好**：可直接装下**未压缩全量人类基因组 GRCh38 STAR 索引（~30.2 GB）**，仍留有 >30 GB 余量给系统、批处理缓冲与 BAM 排序。 |
| **存储空间** | `/Volumes/nvme2t` 剩余 **1.8 TiB** NVMe | 足以存放全套人类参考基因组、多版本 STAR 索引（`sparseD 1` / `sparseD 2`）、肿瘤 FASTQ 测试集与基准输出。 |
| **系统与工具链** | macOS 26.6.2 + CommandLineTools (`Apple clang 21.0.0`) + Homebrew `cmake` | C++/Objective-C++ 与 `Metal.framework` 可直接编译链接；但尚未安装完整 Xcode 的离线 `xcrun metal` 编译器与 GNU OpenMP（见第 3 节解决方案）。 |

> **纠正此前的保守预期**：此前讨论担心普通基础版/Pro 版 Mac 内存不足（16–32 GB）且带宽偏低（100–200 GB/s）。但本机是 **M1 Max 64 GB（400 GB/s）**——它不仅能在本地零云端成本跑通 `chr22` 原型，甚至具备**直接跑通全量人类基因组（GRCh38）端到端测试**的物理条件。

---

## 2. 技术可行性深度评估

### 2.1 核心优势：统一内存（UMA）消除 STAR 最大的传输痛点
在传统离散显卡（PCIe GPU）上，把 STAR 卸载到 GPU 有两大开销：一是必须占用 30 GB 宝贵显存存放索引副本，二是每批数万条 reads 与海量候选种子（`SeedBatch`）必须频繁跨 PCIe 总线来回拷贝（H2D / D2H）。

在 Apple Silicon M1 Max 上：
1. **30 GB 索引零拷贝共享**：STAR 的 `genomeLoad()` 将 `G`（~3.1 GB）、`SA`（~25.6 GB）、`SAi`（~1.5 GB）读入主机内存后，Metal 后端只需按 **16 KB 页边界（`vm_page_size`）** 对齐，调用 `newBufferWithBytesNoCopy(..., MTLResourceStorageModeShared, ...)`，GPU 即可直接原地读取同一份物理内存——**拷贝耗时为 0，额外内存开销为 0**。
2. **输入/输出批处理零拷贝**：`ReadBatch` 与 `SeedBatch` 同样分配在 `StorageModeShared` 缓冲区中，CPU 打包完数据无需拷贝即可直接提交 `MTLCommandBuffer`，GPU 算完后 CPU 直接原地读取种子进入 `stitchWindowSeeds()`。
3. **带宽与并发碾压本机 CPU**：M1 Max 仅有 8 个高性能 CPU 核心，单靠 8–10 个 CPU 线程做跨 25 GB 后缀数组的随机二分查找（Pointer Chasing），受限于单核 Load/Store 队列深度，无法吃满 400 GB/s 内存控制器；而 M1 Max GPU 拥有数千个并发活跃线程（SIMD-groups），能通过海量并发访存隐藏 DRAM 延迟，压榨出显著高于本机 10 核 CPU 的种子搜索吞吐。

### 2.2 真实加速比预期（阿姆达尔定律测算）
在本机 M1 Max（10 核 CPU vs. M1 Max GPU）上：
- **仅卸载 Stage 1（MMP 种子搜索，设占 CPU 总时间 50%）**：若 GPU 将种子搜索阶段提速 4×–6×，且因 UMA 无 PCIe 拷贝损耗，本机端到端加速比预计在 **1.6×–1.8×** 左右（优于同阶段在低端 PCIe 卡上的表现）。
- **叠加 CPU-GPU 异构流水线（Chunk 并发分担）**：参考 `wgse-bwa` 在 M1 Pro 上取得 **2.26×** 端到端提速的工程经验，让 GPU 处理 Chunk 前部批次的同时，8 个性能核并行处理上一批的局部拼接（`stitchWindowSeeds`）与 BAM 压缩，本机端到端有望冲到 **2.0×–2.6×**。
- **叠加 Stage 2（局部窗口打分/拼接卸载）**：当 75%–80% 的比对热点进入 GPU 后，本机端到端加速比有望达到 **3.0×–3.8×**，足以支撑论文中“Apple Silicon 桌面工作站无需云端服务器即可高速完成全量人类肿瘤样本分析”的独立章节。

---

## 3. 五大工程暗坑与对应解法（避坑指南）

| 编号 | 风险点 | 具体表现 | 工程解法（已在架构中预留） |
| :--- | :--- | :--- | :--- |
| **坑 1** | **`maxBufferLength` 单缓冲区上限** | 即便系统有 64 GB 内存，macOS 对单个 `MTLBuffer` 的最大字节数有硬上限（通常在 M1 Max 上约为 32 GB 或 36 GB，而在 16 GB 机型上可能低至 4–8 GB）。25.6 GB 的 `SA` 表在低配 Mac 上单 Buffer 映射会直接返回 `nil`。 | 启动时实测 `device.maxBufferLength`。在 MSL 核函数中实现**逻辑定长分片寻址（Multi-Buffer Paged SA View）**：例如按每块 ≤4 GB 或 ≤8 GB 将 `SA` 映射为固定数组 `device const uint8_t* sa_shards[8]`，核函数内用一次移位 `offset >> SHARD_SHIFT` 定位分片，彻底免疫任意机型的单 Buffer 限制。 |
| **坑 2** | **16 KB 页对齐硬性要求** | Apple Silicon 页大小为 **16,384 字节（16 KB）**。`newBufferWithBytesNoCopy` 要求起始指针和字节长度都必须是 `16 KB` 的整数倍，而原生 STAR `malloc`/`new` 出来的数组不保证页对齐。 | 在改造 STAR `Genome.cpp` 分配 `G / SA / SAi` 内存时，统一改用 `posix_memalign(&ptr, 16384, aligned_size)`（或 `mmap`），从源头保证 100% 满足零拷贝对齐要求，避免退化成深拷贝。 |
| **坑 3** | **macOS 桌面 GPU Watchdog 超时** | 连接显示器日常使用时，单个 `MTLCommandBuffer` 若执行超过数秒，macOS 窗口服务会判定 `ImpactingInteractivity` 并强行 Kill 掉 Command Buffer。 | 实现**自适应微批次调度器（Adaptive Micro-Batching）**：首轮以小批次（如 16,384 reads）试跑并读取 `GPUEndTime - GPUStartTime`，动态将单次提交控制在 **50 ms – 120 ms** 安全窗口内；一旦捕获 `MTLCommandBufferStatusError`，立即将该批次无缝回退给 CPU 线程完成，保证进程永不崩溃。 |
| **坑 4** | **缺少离线 `xcrun metal` 与 OpenMP** | 本机当前仅装了 CommandLineTools，无 `xcrun metal` 命令；且 Apple Clang 默认不带 `-fopenmp` 运行库，直接编译原版 STAR 会报错。 | 1. **Metal 编译**：开发期直接采用 `newLibraryWithSource:options:error:` **运行时 JIT 编译 `.metal` 源码**（仅依赖系统自带 `Metal.framework`，零 Xcode 体积负担），发布期可选支持预编译 `.metallib`。<br>2. **STAR 编译**：通过 Homebrew 安装 `libomp`（配合 Apple Clang `-Xpreprocessor -fopenmp -lomp`）或 `gcc`（`g++-14`），使原版 STAR 与 Objective-C++ Metal 后端静态链接。 |
| **坑 5** | **AI 沙盒内 IOKit GPU 隔离** | 在受限安全沙盒内直接运行命令时，`MTLCreateSystemDefaultDevice()` 会因 IOKit 权限拦截返回空设备。 | 自动化编译、CPU 基线测试与代码静态检查可在沙盒内直接完成；需要实测物理 GPU 核函数与耗时时，在你的常规终端（或自托管测试脚本）中运行探针与 Benchmark 即可。 |

---

## 4. Mac 专项分步实施计划

### Step 1：本机基础环境与探针验证（今天即可完成）
1. 编译 `mac_metal/tools/probe_metal_device.mm`（已编写就绪），在你的常规终端运行 `./build/probe_metal_device`，记录本机 M1 Max 真实的 `maxBufferLength`、`recommendedMaxWorkingSetSize` 以及运行时 JIT Kernel 的启动延迟。
2. 通过 Homebrew 补齐 OpenMP 依赖（`brew install libomp` 或 `brew install gcc`），拉取 `STAR 2.7.11b` 源码并在 `arm64` 下编译通过原生版本（移除原 Makefile 中的 x86 `-mavx2` 硬编码）。

### Step 2：单染色体（`chr22`）最小闭环与逐字节校验（第 1 周）
1. 下载人类 `chr22` 参考序列与注释，构建 `chr22` STAR 索引（体积 < 1 GB，构建仅需数十秒），准备 10 万～50 万对真实肿瘤 PE150 测试 reads。
2. 用 macOS 自带的 `sample` / `xcrun xctrace`（Time Profiler）剖析原生 STAR 在 M1 Max 上的真实函数耗时分布，锁定 `maxMappableLength2strands` 与 `stitchWindowSeeds` 的精确占比。
3. 编写自动化校验脚本：比对 `SJ.out.tab`、`Chimeric.out.junction` 和排序去头后的 SAM 记录哈希，确立“逐字节一致”红线。

### Step 3：实现页对齐零拷贝与 MSL 种子搜索核函数（第 2–3 周）
1. 在 `Genome.cpp` 中加入 16 KB 页对齐分配器，通过 `MetalAlignBackend::load_index()` 完成 `G / SA / SAi` 零拷贝挂载与分片封装。
2. 用 MSL 编写 `mmp_search.metal`：
   - 复刻 STAR `PackedArray` 位解包逻辑（纯 64 位无符号位运算，MSL 原生支持 `ulong`）；
   - 实现 `SAi` 前缀区间窄化 + `SA` 二分查找；
   - 针对超出 128 个种子的高重复序列标记 `overflow_flags[tid] = 1`，交由 CPU 线程兜底重算。
3. 验证 `chr22` 下 `--metal` 输出与原生 CPU 100% 一致。

### Step 4：M1 Max 64GB 全量人类基因组（GRCh38）压力测试与异构调优（第 4 周）
1. 加载完整 30.2 GB 人类基因组索引，验证多分片 `SA` 零拷贝映射在 64 GB UMA 下的峰值内存（预期总内存占用与原生 CPU STAR 持平，约 32–35 GB，不触发 Swap 抖动）。
2. 引入双缓冲异步调度与动态微批次（控制在 ~80 ms/batch），让 M1 Max GPU（跑下一批 MMP 搜索）与 8 个 CPU 性能核（跑上一批 `stitchWindowSeeds` + 融合检测）并行流水线重叠。
3. 将经过逐字节验证的公共批处理层（`ReadBatch` / `SeedBatch` / 调度器）无缝复用到 Linux `cuda_hip` 后端。
