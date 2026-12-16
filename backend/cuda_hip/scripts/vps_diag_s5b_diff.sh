#!/usr/bin/env bash
set -euo pipefail

ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com 'python3 - << "PYEOF"
import gzip, struct

def read_bam_records(path):
    recs = {}
    with gzip.open(path, "rb") as f:
        assert f.read(4) == b"BAM\x01"
        l_text = struct.unpack("<I", f.read(4))[0]
        f.read(l_text)
        n_ref = struct.unpack("<I", f.read(4))[0]
        refs = []
        for _ in range(n_ref):
            l_name = struct.unpack("<I", f.read(4))[0]
            name = f.read(l_name).rstrip(b"\x00").decode()
            f.read(4)
            refs.append(name)
        while True:
            hdr = f.read(4)
            if not hdr: break
            bsz = struct.unpack("<I", hdr)[0]
            rec = f.read(bsz)
            refID, pos, bin_mq_nl, flag_nc, l_seq = struct.unpack_from("<iiIII", rec, 0)
            l_rn = bin_mq_nl & 0xFF
            flag = flag_nc >> 16
            n_cig = flag_nc & 0xFFFF
            qname = rec[32:32+l_rn-1].decode()
            cigs = struct.unpack_from(f"<{n_cig}I", rec, 32+l_rn)
            ops = "MIDNSHP=X"
            cigar = "".join(f"{c>>4}{ops[c&0xF]}" for c in cigs)
            recs.setdefault(qname, []).append((refs[refID], pos, flag, cigar))
    return recs

c_recs = read_bam_records("/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Aligned.sortedByCoord.out.bam")
g_recs = read_bam_records("/tmp/gpubio_run/e2e_runs/grch38_s5b_16t_2m/Aligned.sortedByCoord.out.bam")
cnt_diff = []
cigar_diff = []
for qn in c_recs:
    cr, gr = c_recs[qn], g_recs.get(qn, [])
    if len(cr) != len(gr):
        cnt_diff.append((qn, cr, gr))
    elif sorted(cr) != sorted(gr):
        cigar_diff.append((qn, cr, gr))
print(f"count_diffs={len(cnt_diff)}, cigar_diffs={len(cigar_diff)}")
print("--- COUNT DIFFS (first 10) ---")
for qn, cr, gr in cnt_diff[:10]:
    print(f"  {qn}: CPU({len(cr)})={cr[:4]}  GPU({len(gr)})={gr[:4]}")
print("--- CIGAR DIFFS (first 10) ---")
for qn, cr, gr in cigar_diff[:10]:
    print(f"  {qn}: CPU={sorted(set(cr))[:4]}  GPU={sorted(set(gr))[:4]}")
PYEOF'
