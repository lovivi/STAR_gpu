#!/bin/bash
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
METAL_BIN="$ROOT/third_party/STAR/source/STAR"
BDIR="$ROOT/mac_metal/build/e2e_32mb_bench"
R1_2M="$BDIR/tumor_500k_R1.fq,$BDIR/tumor_500k_R1.fq,$BDIR/tumor_500k_R1.fq,$BDIR/tumor_500k_R1.fq"
R2_2M="$BDIR/tumor_500k_R2.fq,$BDIR/tumor_500k_R2.fq,$BDIR/tumor_500k_R2.fq,$BDIR/tumor_500k_R2.fq"

rm -rf /tmp/prof_p1_out /tmp/prof_p1_tmp /tmp/prof_p1.sample.txt
mkdir -p /tmp/prof_p1_out

"$METAL_BIN" --useMetal Yes --runThreadN 10 --genomeDir "$BDIR/idx" \
  --readFilesIn "$R1_2M" "$R2_2M" \
  --chimSegmentMin 15 --chimMultimapNmax 20 \
  --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts \
  --outTmpDir /tmp/prof_p1_tmp --chimOutType Junctions WithinBAM \
  --outSAMtype BAM SortedByCoordinate --outFileNamePrefix /tmp/prof_p1_out/ &
SPID=$!

sleep 0.4
/usr/bin/sample "$SPID" 6 1 -file /tmp/prof_p1.sample.txt >/dev/null 2>&1 || true
wait "$SPID"

echo "=== TIMING BREAKDOWN FROM STAR LOG ==="
grep -E "started STAR|loading genome|started mapping|finished mapping|started sorting|finished successfully|\[Metal\]" /tmp/prof_p1_out/Log.out

echo ""
echo "=== TOP STACK LEAF FUNCTIONS (sample 1ms) ==="
python3 - << 'PYEOF'
import re
with open("/tmp/prof_p1.sample.txt", "r", errors="replace") as f:
    txt = f.read()
m = re.search(r"Sort by top of stack, same collapsed \(when >= 5\):(.*)", txt, re.S)
if m:
    for line in m.group(1).strip().splitlines()[:35]:
        print(line)
PYEOF

rm -rf /tmp/prof_p1_out /tmp/prof_p1_tmp /tmp/prof_p1.sample.txt
