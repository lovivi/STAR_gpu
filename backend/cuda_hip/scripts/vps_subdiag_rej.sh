#!/usr/bin/env bash
set -euo pipefail

SSH="ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com"

$SSH 'bash -s' << 'REMOTE_EOF'
set -euo pipefail
export PATH=/tmp/gpubio_run/bin:/usr/local/cuda/bin:$PATH

# Temporarily tag unlabeled returns and 14(out20p) sub-reasons into fast_pad2 (on remote copy only!)
cp /tmp/gpubio_run/backend/cuda_hip/include/star_mmp_ops_gpu.cuh /tmp/gpubio_run/star_mmp_ops_gpu.cuh.bak
python3 - << 'PYEOF'
from pathlib import Path
p = Path("/tmp/gpubio_run/backend/cuda_hip/include/star_mmp_ops_gpu.cuh")
s = p.read_text()

# Tag sub-reasons into sum.fast_t_span (unused when fast_ok==0) so we can histogram them!
# 101: !has_g0 in contig PE, 102: !has_g0 in spliced PE, 103: L_beg>R_beg spliced,
# 104: t_span spliced, 105: check_spliced/contig_mm spliced, 106: mm>lim spliced,
# 107: novel clip spliced, 108: noncan+out spliced, 109: L_beg_c>R_beg_c spliced
# 201: out_dom ovf/high_nrep, 202: out_dom clip!=0, 203: out_dom mm>4, 204: out_dom multi, 205: out_dom kadane>=prim
s = s.replace(
    'if (!has_g0[0] || !has_g0[1]) return;\n            gb_u64 g_left  = m_g0[0];',
    'if (!has_g0[0] || !has_g0[1]) { sum.fast_t_span = 101U; return; }\n            gb_u64 g_left  = m_g0[0];', 1)
s = s.replace(
    'if (!has_g0[0] || !has_g0[1]) return;\n            gb_u64 L_beg = m_g0[0];',
    'if (!has_g0[0] || !has_g0[1]) { sum.fast_t_span = 102U; return; }\n            gb_u64 L_beg = m_g0[0];', 1)
s = s.replace(
    'if (L_beg > R_beg || L_end > R_end || R_end > sj_lim) return;',
    'if (L_beg > R_beg || L_end > R_end || R_end > sj_lim) { sum.fast_t_span = 103U; return; }', 1)
s = s.replace(
    'if (gb_u32(mm_l) + gb_u32(mm_r) > pair_mm_lim) return;',
    'if (gb_u32(mm_l) + gb_u32(mm_r) > pair_mm_lim) { sum.fast_t_span = 106U; return; }', 1)
s = s.replace(
    'if (any_novel_sj && (c_l0 | c_r0 | c_l1 | c_r1) != 0U) return;',
    'if (any_novel_sj && (c_l0 | c_r0 | c_l1 | c_r1) != 0U) { sum.fast_t_span = 107U; return; }', 1)
s = s.replace(
    'if ((sj_mot[0] > 2U || sj_mot[1] > 2U || sj2_mot[0] > 2U || sj2_mot[1] > 2U) && out_uniq_bases > 0U) return;',
    'if ((sj_mot[0] > 2U || sj_mot[1] > 2U || sj2_mot[0] > 2U || sj2_mot[1] > 2U) && out_uniq_bases > 0U) { sum.fast_t_span = 108U; return; }', 1)
s = s.replace(
    'if (L_beg_c > R_beg_c || L_end_c > R_end_c) return;',
    'if (L_beg_c > R_beg_c || L_end_c > R_end_c) { sum.fast_t_span = 109U; return; }', 1)
s = s.replace(
    '                sum.fast_pad = (out_max_plen >= 60U) ? 14U : 13U;\n                return;',
    '                sum.fast_pad = (out_max_plen >= 60U) ? 14U : 13U; sum.fast_t_span = had_high_nrep ? 201U : 200U;\n                return;', 1)
s = s.replace(
    'if (clip_or != 0U || mm_tot > 4U || had_high_nrep) return false;',
    'if (clip_or != 0U) { sum.fast_t_span = 202U; return false; } if (mm_tot > 4U || had_high_nrep) { sum.fast_t_span = 203U; return false; }', 1)
s = s.replace(
    'if (out_win_multi[0][i0] != 0U || out_win_multi[1][i1] != 0U) return false;',
    'if (out_win_multi[0][i0] != 0U || out_win_multi[1][i1] != 0U) { sum.fast_t_span = 204U; return false; }', 1)
s = s.replace(
    'if (b0 + b1 + 4 >= prim_lb) return false;',
    'if (b0 + b1 + 4 >= prim_lb) { sum.fast_t_span = 205U; return false; }', 1)
p.write_text(s)
PYEOF

nvcc -O3 -std=c++17 -arch=sm_89 \
    -I/tmp/gpubio_run/backend/cuda_hip/include \
    -I/tmp/gpubio_run/backend/cuda_hip/kernels \
    -c /tmp/gpubio_run/backend/cuda_hip/src/cuda_hip_align_backend.cu \
    -o /tmp/gpubio_run/cuda_hip_align_backend.o
ar rcs /tmp/gpubio_run/libgpubio_cuda_hip_backend.a /tmp/gpubio_run/cuda_hip_align_backend.o

# Also print histogram of fast_t_span when fast_ok==0 in StarMetalPipeline.cpp
cp /tmp/gpubio_run/star_gpu/source/StarMetalPipeline.cpp /tmp/gpubio_run/StarMetalPipeline.cpp.bak
python3 - << 'PYEOF'
from pathlib import Path
p = Path("/tmp/gpubio_run/star_gpu/source/StarMetalPipeline.cpp")
s = p.read_text()
s = s.replace(
    'std::atomic<uint64_t> diag_gpu_rej[16];',
    'std::atomic<uint64_t> diag_gpu_rej[16]; std::atomic<uint64_t> diag_sub[220];', 1)
s = s.replace(
    'for (int i = 0; i < 16; ++i) diag_gpu_rej[i].store(0, std::memory_order_relaxed);',
    'for (int i = 0; i < 16; ++i) diag_gpu_rej[i].store(0, std::memory_order_relaxed); for (int i=0;i<220;++i) diag_sub[i].store(0, std::memory_order_relaxed);', 1)
s = s.replace(
    'diag_gpu_rej[p_sum->fast_pad & 15U].fetch_add(1, std::memory_order_relaxed);',
    'diag_gpu_rej[p_sum->fast_pad & 15U].fetch_add(1, std::memory_order_relaxed); if (p_sum->fast_t_span < 220U) diag_sub[p_sum->fast_t_span].fetch_add(1, std::memory_order_relaxed);', 1)
s = s.replace(
    '<< " | mnc(0/1-14/15+)="',
    '<< " | Sub: 0=" << diag_sub[0].load() << " 101(c_nog0)=" << diag_sub[101].load() << " 102(s_nog0)=" << diag_sub[102].load() << " 103(s_ord)=" << diag_sub[103].load() << " 106(s_mm)=" << diag_sub[106].load() << " 107(nov_cl)=" << diag_sub[107].load() << " 108(nc_out)=" << diag_sub[108].load() << " 200(ovf)=" << diag_sub[200].load() << " 201(hnr)=" << diag_sub[201].load() << " 202(cl)=" << diag_sub[202].load() << " 203(mm4)=" << diag_sub[203].load() << " 204(multi)=" << diag_sub[204].load() << " 205(kad)=" << diag_sub[205].load() << " | mnc(0/1-14/15+)="', 1)
p.write_text(s)
PYEOF

cd /tmp/gpubio_run/star_gpu/source
make -j16 CXXFLAGS_SIMD="-mavx2 -mfma -fopenmp" LDFLAGSextra="-L/tmp/gpubio_run -lgpubio_cuda_hip_backend -L/usr/local/cuda/lib64 -lcudart -fopenmp" STAR >/dev/null
cp STAR /tmp/gpubio_run/STAR_cuda_subdiag

# Restore remote copies
mv /tmp/gpubio_run/star_mmp_ops_gpu.cuh.bak /tmp/gpubio_run/backend/cuda_hip/include/star_mmp_ops_gpu.cuh
mv /tmp/gpubio_run/StarMetalPipeline.cpp.bak /tmp/gpubio_run/star_gpu/source/StarMetalPipeline.cpp

OUT="/tmp/gpubio_run/e2e_runs/grch38_subdiag_500k"
TMP="/tmp/gpubio_run/tmp_grch38_subdiag_500k"
rm -rf "$OUT" "$TMP"; mkdir -p "$OUT"
env GPUBIO_CUDA_TIER=full GPUBIO_SKIP_FREEGEN=1 GPUBIO_DIAG_FAST=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_subdiag \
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
