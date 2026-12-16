#!/usr/bin/env bash
set -euo pipefail

ssh -o StrictHostKeyChecking=no -p 22 -i ~/.ssh/id_ed25519 root@vps-nvidia.example.com 'bash -s' << 'REMOTE_EOF'
for tag in s5b_16t_2m s5c_16t_2m; do
    echo "=== Verifying ${tag} vs grch38_cpu16_2m ==="
    for f in SJ.out.tab ReadsPerGene.out.tab; do
        d=$(diff -u "/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/${f}" "/tmp/gpubio_run/e2e_runs/grch38_${tag}/${f}" | wc -l || true)
        echo "${tag} DIFF ${f} = ${d}"
        if [ "$d" -gt 0 ]; then
            diff -u "/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/${f}" "/tmp/gpubio_run/e2e_runs/grch38_${tag}/${f}" | head -n 15 || true
        fi
    done
    dc=$(diff -u <(sort /tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Chimeric.out.junction) <(sort "/tmp/gpubio_run/e2e_runs/grch38_${tag}/Chimeric.out.junction") | wc -l || true)
    echo "${tag} DIFF Chimeric.out.junction(sorted) = ${dc}"
    python3 - "$tag" << 'PYEOF'
import sys, gzip, struct, hashlib
tag = sys.argv[1]
def bam_body_sha(path):
    with gzip.open(path, "rb") as f:
        assert f.read(4) == b"BAM\x01"
        l_text = struct.unpack("<I", f.read(4))[0]
        f.read(l_text)
        n_ref = struct.unpack("<I", f.read(4))[0]
        for _ in range(n_ref):
            l_name = struct.unpack("<I", f.read(4))[0]
            f.read(l_name + 4)
        h = hashlib.sha256(); n = 0
        while True:
            b = f.read(1 << 20)
            if not b: break
            h.update(b); n += len(b)
        return n, h.hexdigest()[:16]
n1, h1 = bam_body_sha("/tmp/gpubio_run/e2e_runs/grch38_cpu16_2m/Aligned.sortedByCoord.out.bam")
n2, h2 = bam_body_sha(f"/tmp/gpubio_run/e2e_runs/grch38_{tag}/Aligned.sortedByCoord.out.bam")
print(f"{tag} BAM_BODY cpu=({n1}, {h1}) gpu=({n2}, {h2}) BIT_EXACT={n1==n2 and h1==h2}")
PYEOF
done
REMOTE_EOF
