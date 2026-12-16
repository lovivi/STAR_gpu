#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH

cp /tmp/gpubio_run/backend/cuda_hip/kernels/star_mmp_kernels.cuh /tmp/gpubio_run/star_mmp_kernels.cuh.bak
python3 - << 'PYEOF'
from pathlib import Path
p = Path("/tmp/gpubio_run/backend/cuda_hip/kernels/star_mmp_kernels.cuh")
s = p.read_text()

# Encode exact bail code into summaries[r_idx].fast_pad2 (unused when fast_ok==0):
# 1: tot_raw>2048, 2: c_cnt>=24, 3: state3_conflict, 4: state3_gcnt, 5: state3_geom,
# 6: state3_mm_clip, 7: n_valid==0_or_gt20, 8: best_lb_low, 9: kad_fail
s = s.replace(
    'if (nr == 0ULL || nr > 50ULL || acc + gb_u32(nr) > 2048U) { s_bail = 1U; break; }',
    'if (nr == 0ULL || nr > 50ULL || acc + gb_u32(nr) > 2048U) { s_bail = 1U; summaries[r_idx].fast_pad2 = 1U; break; }', 1)
s = s.replace(
    'if (s_c_cnt >= kMaxCand) { s_bail = 1U; break; }',
    'if (s_c_cnt >= kMaxCand) { s_bail = 1U; summaries[r_idx].fast_pad2 = 2U; break; }', 1)
s = s.replace(
    'lr.state = 3U;\n        lr.score_val = 0;',
    'lr.state = 3U;\n        lr.score_val = 30;', 1)
s = s.replace(
    'bool clean_ok = (w.conflict == 0U);',
    'bool clean_ok = (w.conflict == 0U); if (!clean_ok) lr.score_val = 31;', 1)
s = s.replace(
    'else {\n                        clean_ok = false; break;\n                    }',
    'else {\n                        clean_ok = false; lr.score_val = 32; break;\n                    }', 1)
s = s.replace(
    'if (L_beg > R_beg || L_end > R_end || R_end > sj_lim) clean_ok = false;',
    'if (L_beg > R_beg || L_end > R_end || R_end > sj_lim) { clean_ok = false; lr.score_val = 33; }', 1)
s = s.replace(
    '                } else {\n                    clean_ok = false;\n                }',
    '                } else {\n                    clean_ok = false; lr.score_val = (ok1 && (c_l0|c_r0|c_l1|c_r1)!=0U) ? 35 : 34;\n                }', 1)
s = s.replace(
    '            if (st == 3U) return;',
    '            if (st == 3U) { summaries[r_idx].fast_pad2 = gb_u32(s_res[wi].score_val); return; }', 1)
s = s.replace(
    '        if (n_valid == 0U || n_valid > 20U) return;',
    '        if (n_valid == 0U || n_valid > 20U) { summaries[r_idx].fast_pad2 = (n_valid == 0U) ? 7U : 17U; return; }', 1)
s = s.replace(
    '        if (best_lb <= int(l_m0 + l_m1) - 20) return;',
    '        if (best_lb <= int(l_m0 + l_m1) - 20) { summaries[r_idx].fast_pad2 = 8U; return; }', 1)
s = s.replace(
    '        for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {\n            if (s_res[wi].state == 2U && s_res[wi].score_val + 4 >= best_lb) return;\n        }',
    '        for (gb_u32 wi = 0U; wi < c_cnt; ++wi) {\n            if (s_res[wi].state == 2U && s_res[wi].score_val + 4 >= best_lb) { summaries[r_idx].fast_pad2 = 9U; return; }\n        }', 1)
p.write_text(s)
PYEOF

nvcc -O3 -std=c++17 -arch=sm_89 \
    -I/tmp/gpubio_run/backend/cuda_hip/include \
    -I/tmp/gpubio_run/backend/cuda_hip/kernels \
    -c /tmp/gpubio_run/backend/cuda_hip/src/cuda_hip_align_backend.cu \
    -o /tmp/gpubio_run/cuda_hip_align_backend.o
ar rcs /tmp/gpubio_run/libgpubio_cuda_hip_backend.a /tmp/gpubio_run/cuda_hip_align_backend.o

cp /tmp/gpubio_run/star_gpu/source/StarMetalPipeline.cpp /tmp/gpubio_run/StarMetalPipeline.cpp.bak2
python3 - << 'PYEOF'
from pathlib import Path
p = Path("/tmp/gpubio_run/star_gpu/source/StarMetalPipeline.cpp")
s = p.read_text()
s = s.replace(
    'std::atomic<uint64_t> diag_gpu_rej[16];',
    'std::atomic<uint64_t> diag_gpu_rej[16]; std::atomic<uint64_t> diag_mmb[40];', 1)
s = s.replace(
    'for (int i = 0; i < 16; ++i) diag_gpu_rej[i].store(0, std::memory_order_relaxed);',
    'for (int i = 0; i < 16; ++i) diag_gpu_rej[i].store(0, std::memory_order_relaxed); for (int i=0;i<40;++i) diag_mmb[i].store(0, std::memory_order_relaxed);', 1)
s = s.replace(
    'diag_gpu_rej[p_sum->fast_pad & 15U].fetch_add(1, std::memory_order_relaxed);',
    'diag_gpu_rej[p_sum->fast_pad & 15U].fetch_add(1, std::memory_order_relaxed); if (p_sum->fast_pad2 < 40U) diag_mmb[p_sum->fast_pad2].fetch_add(1, std::memory_order_relaxed);', 1)
s = s.replace(
    '<< " | mnc(0/1-14/15+)="',
    '<< " | MM_bail: 1(tot>2K)=" << diag_mmb[1].load() << " 2(c>=24)=" << diag_mmb[2].load() << " 31(conf)=" << diag_mmb[31].load() << " 32(gcnt)=" << diag_mmb[32].load() << " 33(geom)=" << diag_mmb[33].load() << " 34(mm)=" << diag_mmb[34].load() << " 35(clip)=" << diag_mmb[35].load() << " 30(oth3)=" << diag_mmb[30].load() << " 7(nv0)=" << diag_mmb[7].load() << " 17(nv>20)=" << diag_mmb[17].load() << " 8(lb)=" << diag_mmb[8].load() << " 9(kad)=" << diag_mmb[9].load() << " | mnc(0/1-14/15+)="', 1)
p.write_text(s)
PYEOF

cd /tmp/gpubio_run/star_gpu/source
make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/dev/null
cp STAR /tmp/gpubio_run/STAR_cuda_mmprof

mv /tmp/gpubio_run/star_mmp_kernels.cuh.bak /tmp/gpubio_run/backend/cuda_hip/kernels/star_mmp_kernels.cuh
mv /tmp/gpubio_run/StarMetalPipeline.cpp.bak2 /tmp/gpubio_run/star_gpu/source/StarMetalPipeline.cpp

OUT="/tmp/gpubio_run/e2e_runs/grch38_mmprof_500k"
TMP="/tmp/gpubio_run/tmp_grch38_mmprof_500k"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 GPUBIO_DIAG_FAST=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_mmprof \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
    --outFileNamePrefix "${OUT}/" \
    --outTmpDir "$TMP" \
    --outSAMtype BAM SortedByCoordinate \
    --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 \
    --limitBAMsortRAM 16000000000 >/dev/null 2>&1
grep -E "FastDiag|Tier-2/3" "${OUT}/Log.out" || true
REMOTE_EOF
