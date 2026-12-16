#!/usr/bin/env bash
set -euo pipefail

ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com 'bash -s' << 'REMOTE_EOF'
echo "=== 1. Remaining S5E Diff Reads on GRCh38 2M ==="
python3 - << 'PYEOF'
import gzip, struct
def read_bam(path):
    recs = {}
    with gzip.open(path, "rb") as f:
        assert f.read(4) == b"BAM\x01"
        f.read(struct.unpack("<I", f.read(4))[0])
        n_ref = struct.unpack("<I", f.read(4))[0]
        refs = []
        for _ in range(n_ref):
            ln = struct.unpack("<I", f.read(4))[0]
            refs.append(f.read(ln).rstrip(b"\x00").decode())
            f.read(4)
        while True:
            h = f.read(4)
            if not h: break
            rec = f.read(struct.unpack("<I", h)[0])
            refID, pos, bmn, fn, ls = struct.unpack_from("<iiIII", rec, 0)
            lrn = bmn & 0xFF; flag = fn >> 16; nc = fn & 0xFFFF
            qn = rec[32:32+lrn-1].decode()
            cigs = struct.unpack_from(f"<{nc}I", rec, 32+lrn)
            ops = "MIDNSHP=X"
            cig = "".join(f"{c>>4}{ops[c&0xF]}" for c in cigs)
            recs.setdefault(qn, []).append((refs[refID], pos, flag, cig))
    return recs

c = read_bam("/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Aligned.sortedByCoord.out.bam")
g = read_bam("/tmp/gpubio_run/e2e_runs/grch38_s5e_16t_2m/Aligned.sortedByCoord.out.bam")
cnt_d = [(q, c[q], g.get(q, [])) for q in c if len(c[q]) != len(g.get(q, []))]
cig_d = [(q, c[q], g.get(q, [])) for q in c if len(c[q]) == len(g.get(q, [])) and sorted(c[q]) != sorted(g.get(q, []))]
print(f"S5E count_diffs={len(cnt_d)}, cigar_diffs={len(cig_d)}")
for q, cr, gr in cnt_d[:12]:
    print(f"  CNT {q}: CPU({len(cr)})={sorted(set(cr))[:4]} | GPU({len(gr)})={sorted(set(gr))[:4]}")
for q, cr, gr in cig_d[:12]:
    print(f"  CIG {q}: CPU={sorted(set(cr))[:4]} | GPU={sorted(set(gr))[:4]}")
PYEOF

echo "=== 2. GPUBIO_DIAG_STITCH Breakdown on 500K GRCh38 (16T NUMA0) ==="
rm -rf /tmp/gpubio_run/e2e_runs/grch38_diag500k /tmp/gpubio_run/tmp_diag500k
mkdir -p /tmp/gpubio_run/e2e_runs/grch38_diag500k
env GPUBIO_CUDA_TIER=full GPUBIO_DIAG_STITCH=1 taskset -c 0-31 /tmp/gpubio_run/STAR_cuda_s5e \
    --useMetal Yes --runThreadN 16 \
    --genomeDir /tmp/gpubio_run/grch38/idx \
    --readFilesIn /tmp/gpubio_run/grch38/reads/grch38_500k_R1.fq /tmp/gpubio_run/grch38/reads/grch38_500k_R2.fq \
    --outFileNamePrefix /tmp/gpubio_run/e2e_runs/grch38_diag500k/ \
    --outTmpDir /tmp/gpubio_run/tmp_diag500k \
    --outSAMtype BAM SortedByCoordinate --quantMode GeneCounts \
    --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM \
    --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --limitBAMsortRAM 16000000000 2>&1 | grep -E "StitchDiag|finished"
REMOTE_EOF
