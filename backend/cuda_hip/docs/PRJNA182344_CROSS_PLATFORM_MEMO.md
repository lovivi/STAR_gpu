# PRJNA182344 Cross-Platform Benchmark & Reproducibility Memo (`cuda_hip`)

- **Date**: 2026-12-15
- **Source of Truth**: `backend/cuda_hip/` (unified HIP/CUDA backend; zero platform forks)
- **Verified Commits**:
  - `51cc7a1`: Pre-optimization baseline on RTX 4090 D (`STAR_cuda_s15`)
  - `c628dd2`: `cuda_hip: propagate runtime STAR filter/multimap params across unified HIP/CUDA kernels`
  - `1c7f0ab`: `cuda_hip: disable SAsparseD==1 pigeonhole shortcut when sa_sparse_d > 1`

---

## 1. Hardware & Toolchain Matrix

| Platform | Host / Environment | GPU | CPU & Memory | Toolchain | GRCh38 Index |
| --- | --- | --- | --- | --- | --- |
| **NVIDIA CUDA** | `song@127.0.0.1` (WSL2 Ubuntu) | RTX 4090 D (`sm_89`, 48 GB VRAM) | AMD Ryzen 9 9950X (16C/32T, 157 GiB RAM) | CUDA 12.0 (`nvcc`) | GRCh38 `SAsparseD=1` |
| **AMD ROCm/HIP** | `root@amd-hip.example.com:22` (WSL2 Ubuntu) | Radeon RX 7900 XTX (`gfx1100`, 96 CUs, 24 GB VRAM) | Intel Core i5-14600K (10C/20T, 23 GiB RAM + 7 GiB Swap) | ROCm/HIP 7.2 (`/opt/rocm/bin/hipcc`, AMD clang 22) | GRCh38 GENCODE v50 `SAsparseD=2 --sjdbOverhang 100` (~17.5 GB) |

---

## 2. Stage Comparison Data (`PRJNA182344`, PE101, 16T, Coordinate-Sorted BAM)

### 2.1 End-to-End Wall Time & Speedup

| Sample | Read Pairs | AMD RX 7900 XTX (`STAR_hip`, `1c7f0ab`) | AMD Host CPU 16T (i5-14600K) | AMD GPU vs Same-Host CPU | RTX 4090 D (`STAR_cuda_s15`, `c628dd2`) | RTX 4090 D Pre-Opt (`51cc7a1`) | 9950X CPU 16T | 4090 D vs 9950X CPU | Parabricks 4.7.1 | 4090 D vs Parabricks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `SRR628584` | 10,574,840 | **61.75 s** | 131.85 s | **2.14×** | **23.10 s** | 19.11 s | 96.07 s | **4.16×** | 265.88 s | **11.51×** |
| `SRR628582` | 14,318,478 | **100.25 s** | 189.60 s | **1.89×** | **30.11 s** | 23.86 s | 126.19 s | **4.19×** | 292.37 s | **9.71×** |
| `SRR628589` | 18,125,870 | **110.75 s** | 256.94 s | **2.32×** | **45.68 s** | 39.57 s | 174.34 s | **3.82×** | 280.15 s | **6.13×** |
| **3-Sample Mean** | **14,339,729** | **90.92 s** | **192.80 s** | **2.12×** | **32.96 s** | **27.51 s** | **132.20 s** | **4.01×** | **279.47 s** | **8.48×** |

- Against NVIDIA Parabricks 4.7.1 (`279.47 s` mean), AMD RX 7900 XTX (`90.92 s` mean) is **3.07× faster** and RTX 4090 D (`32.96 s` mean) is **8.48× faster**.
- Note on `c628dd2` vs `51cc7a1` on RTX 4090 D: propagating runtime filter/multimap thresholds (`32.96 s` vs `27.51 s`) trades ~5.5 s of mean wall time to eliminate parameter-mismatch edge diffs while keeping **0 bytes spill stores / 0 bytes spill loads** (`32MB_2M_GPU16_s15_WALL=2.513s`, `[0 DIFF]` on SJ/GeneCounts/Chimeric).

### 2.2 AMD RX 7900 XTX (`1c7f0ab`) Parity vs Same-Host CPU STAR 16T

| Sample | Unique Mapped (HIP vs CPU) | Unique Parity | Multimapped (HIP vs CPU) | Chimeric (HIP vs CPU) |
| --- | --- | ---: | --- | --- |
| `SRR628584` | `9,528,473` (90.11%) vs `9,527,185` (90.09%) | **99.988%** | `804,911` vs `806,169` | `170,894` vs `170,910` |
| `SRR628582` | `12,756,241` (89.09%) vs `12,754,592` (89.08%) | **99.988%** | `1,252,633` vs `1,254,250` | `182,025` vs `182,049` |
| `SRR628589` | `15,510,478` (85.57%) vs `15,503,286` (85.53%) | **99.960%** | `1,962,467` vs `1,969,657` | `366,722` vs `367,433` |

### 2.3 AMD RX 7900 XTX Phase Breakdown & Bottleneck Diagnosis

| Sample | `genomeLoad` | `idxBind` (WSL2 H2D) | `gpuWait` | `cpuConsume` | `bamSort` | Total Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `SRR628584` | 3.82 s | 7.70 s | 4.26 s | 37.13 s | 5.32 s | 61.75 s |
| `SRR628582` | 6.90 s | 19.53 s | 1.88 s | 66.25 s | 1.77 s | 100.25 s |
| `SRR628589` | 3.25 s | 5.22 s | 0.54 s | 88.42 s | 10.07 s | 110.75 s |

- **Primary Bottleneck**: `gpuWait` is only **0.54–4.26 s** (<5% of wall time). **75%–80%** of total wall time is CPU-side (`cpuConsume` on the 10-core i5-14600K under 23 GiB RAM + 7 GiB swap) plus WSL2 `idxBind` (`5.22–19.53 s`). The RX 7900 XTX compute pipeline itself is largely idle waiting on CPU consumption/BAM writing.

---

## 3. Parity Fixes Summary (`c628dd2` & `1c7f0ab`)

1. **Runtime Filter & Multimap Parameter Propagation (`c628dd2`)**:
   - Files: `apply_stitch_opts.py`, `apply_p2_e2e_opts.py`, `star_mmp_ops_gpu.cuh`, `star_mmp_kernels.cuh`.
   - Removed hardcoded GPU filter/multimap defaults so runtime STAR CLI thresholds propagate into unified HIP/CUDA kernels.
   - Verified 0-byte register spill (`nvcc`), `32MB_2M_GPU16_s15_WALL=2.513s` (`[0 DIFF]` on SJ/GeneCounts/Chimeric), and `SRR628584` 500k PE101 QNAME diffs dropped from `633 -> 186 / 496,214` (**99.9625%**, `Chimeric=0 DIFF`).
2. **`SAsparseD > 1` Pigeonhole Shortcut Guard (`1c7f0ab`)**:
   - File: `backend/cuda_hip/include/star_mmp_ops_gpu.cuh` (lines 2337 & 2349).
   - Added `meta.sa_sparse_d <= 1U` to `can_pigeon` and `if (meta.sa_sparse_d > 1U) return false;` to `pigeon_ok`.
   - Root cause: under `--genomeSAsparseD 2`, the `SAsparseD==1` pigeonhole shortcut caused `chr1` NUMT vs `chrM` false-unique misclassifications.
   - Impact on AMD `SRR628584`: Unique-mapping delta vs CPU dropped **43×** (`55,270 -> 1,288 / 10.57M`, raising parity to **99.988%**).

---

## 4. Public Data & Reference Download Paths (Reproducibility)

> Use public EBI/ENA endpoints only; do **not** copy private or clinical datasets. (Broad GCS returned HTTP 403 and is not used.)

### 4.1 GENCODE v50 GRCh38 Reference (EBI FTP)
- **Host / Directory**: `ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/`
- **Files**:
  - `GRCh38.primary_assembly.genome.fa.gz` (~807 MB compressed / ~3.0 GB uncompressed)
  - `gencode.v50.annotation.gtf.gz` (~119 MB compressed / ~4.4 GB uncompressed)

```bash
mkdir -p /root/work/data/ref && cd /root/work/data/ref
BASE_REF="ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50"
curl -fL -O "https://${BASE_REF}/GRCh38.primary_assembly.genome.fa.gz"
curl -fL -O "https://${BASE_REF}/gencode.v50.annotation.gtf.gz"
gunzip -f GRCh38.primary_assembly.genome.fa.gz gencode.v50.annotation.gtf.gz
```

### 4.2 ENA `PRJNA182344` FASTQ Reads (PE101)
- **Host / Directory**: `ftp.sra.ebi.ac.uk/vol1/fastq/SRR628/<ACC>/<ACC>_{1,2}.fastq.gz`
- **Accessions & Approximate Sizes**:
  - `SRR628584`: `444M + 443M` (10,574,840 pairs)
  - `SRR628582`: `600M + 600M` (14,318,478 pairs)
  - `SRR628589`: `738M + 738M` (18,125,870 pairs)

```bash
mkdir -p /root/work/data/fastq && cd /root/work/data/fastq
BASE_ENA="ftp.sra.ebi.ac.uk/vol1/fastq/SRR628"
for ACC in SRR628584 SRR628582 SRR628589; do
  curl -fL -O "https://${BASE_ENA}/${ACC}/${ACC}_1.fastq.gz"
  curl -fL -O "https://${BASE_ENA}/${ACC}/${ACC}_2.fastq.gz"
done
```

---

## 5. AMD ROCm/HIP (`gfx1100`) Build, Index & Benchmark Reproduction

### 5.1 Build `libgpubio_hip_backend.a`, `STAR_hip`, and `STAR_cpu`
1. Compile the unified HIP backend (`backend/cuda_hip/src/cuda_hip_align_backend.cu`) with zero source edits:
```bash
mkdir -p "$RDIR/build_hip"
/opt/rocm/bin/hipcc -x hip -O3 -fPIC -std=c++17 \
  --offload-arch=gfx1100 -D__HIP_PLATFORM_AMD__=1 \
  -I"$RDIR/backend/cuda_hip/include" \
  -I"$RDIR/backend/cuda_hip/kernels" \
  -c "$RDIR/backend/cuda_hip/src/cuda_hip_align_backend.cu" \
  -o "$RDIR/build_hip/cuda_hip_align_backend.o"
ar rcs "$RDIR/build_hip/libgpubio_hip_backend.a" "$RDIR/build_hip/cuda_hip_align_backend.o"
```
2. Patch a clean checkout of `third_party/STAR` (`125f538`) with:
   - `apply_x86_avx2_seqfuns.py`
   - `apply_p2_e2e_opts.py`
   - `apply_stitch_opts.py`
   Link `STAR_hip` against `libgpubio_hip_backend.a` with:
   `-L/opt/rocm/lib -Wl,-rpath,/opt/rocm/lib -lamdhip64 -ldl -fopenmp`
   (Verified output sizes: `libgpubio_hip_backend.a` ~3.2 MB, `STAR_hip` ~6.8 MB.)
3. Build vanilla CPU `STAR_cpu` from `third_party/STAR` (`b1edc12`) for same-host baseline comparisons.

### 5.2 Build GRCh38 `SAsparseD=2` Index (24 GB VRAM / 23 GiB RAM Host)
Produces a ~17.5 GB index (`SA` ~13 GB, `SAindex` ~1.5 GB, `Genome` ~3 GB):
```bash
STAR_cpu --runMode genomeGenerate \
  --runThreadN 16 \
  --genomeDir /root/work/data/idx_grch38_s2 \
  --genomeFastaFiles /root/work/data/ref/GRCh38.primary_assembly.genome.fa \
  --sjdbGTFfile /root/work/data/ref/gencode.v50.annotation.gtf \
  --sjdbOverhang 100 \
  --genomeSAsparseD 2 \
  --genomeSAindexNbases 14 \
  --limitGenomeGenerateRAM 20000000000
```

### 5.3 Exact STAR Alignment CLI Flags
Common flags across `STAR_cpu` and `STAR_hip`:
```bash
STAR_COMMON_FLAGS=(
  --runThreadN 16
  --genomeDir /root/work/data/idx_grch38_s2
  --readFilesCommand zcat
  --outSAMtype BAM SortedByCoordinate
  --limitBAMsortRAM 10000000000
  --outSAMattributes NH HI AS nM NM MD jM jI XS
  --twopassMode None
  --quantMode GeneCounts
  --chimSegmentMin 12
  --chimJunctionOverhangMin 8
  --chimOutType WithinBAM SoftClip
  --chimMultimapNmax 20
  --chimMultimapScoreRange 3
  --chimScoreJunctionNonGTAG -4
  --chimNonchimScoreDropMin 10
  --peOverlapNbasesMin 12
  --peOverlapMMp 0.1
  --alignSJDBoverhangMin 10
  --alignMatesGapMax 100000
  --alignIntronMax 100000
  --alignSJstitchMismatchNmax 5 -1 5 5
  --outSAMstrandField intronMotif
  --outFilterMultimapScoreRange 3
  --outFilterScoreMinOverLread 0.33
  --outFilterMatchNminOverLread 0.33
  --outFilterMismatchNmax 10
  --alignSplicedMateMapLminOverLmate 0.5
  --alignSplicedMateMapLmin 30
  --outSAMunmapped None
)

# HIP GPU run (RX 7900 XTX):
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 \
  STAR_hip --useMetal Yes "${STAR_COMMON_FLAGS[@]}" \
  --readFilesIn "${ACC}_1.fastq.gz" "${ACC}_2.fastq.gz" \
  --outFileNamePrefix "/root/work/out/${ACC}_hip_"

# Same-host CPU baseline:
STAR_cpu "${STAR_COMMON_FLAGS[@]}" \
  --readFilesIn "${ACC}_1.fastq.gz" "${ACC}_2.fastq.gz" \
  --outFileNamePrefix "/root/work/out/${ACC}_cpu_"
```

---

## 6. Operational & Troubleshooting Notes

- **AMD SSH Gateway**: Prints `Connecting to container ...` on stdout, which breaks `rsync`. Always transfer files via `tar czf - ... | ssh -p 22 -i ~/.ssh/id_ed25519 root@amd-hip.example.com 'tar xzf - -C <dest>'` and run remote scripts with `ssh ... 'bash -s' << 'EOF'`.
- **ROCm Telemetry on WSL2**: Do **not** run `amd-smi monitor -i 1` (hangs indefinitely in this WSL2 environment). Use `timeout 5 /opt/rocm-wsl/bin/amd-smi metric --mem-usage`.
- **Shared Bridge Caution**: Local `backend/cuda_hip/.vps_bridge` is single-threaded and shared across sessions; avoid concurrent invocations.
- **Repository Hygiene**: Keep all GPU backend changes strictly inside `backend/cuda_hip/`. Never modify or stage `mac_metal/`, `third_party/STAR/`, or `__pycache__/*.pyc`.
