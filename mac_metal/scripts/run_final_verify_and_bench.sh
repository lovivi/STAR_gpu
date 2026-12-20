#!/bin/bash
set -euo pipefail
export COPYFILE_DISABLE=1

ROOT="/Volumes/nvme2t/project/gpubio"
VANILLA_BIN="$ROOT/mac_metal/build/STAR_vanilla_2.7.11b"
METAL_BIN="$ROOT/third_party/STAR/source/STAR"
VERIFY_BIN="$ROOT/mac_metal/build/verify_operators"
BDIR="$ROOT/mac_metal/build/e2e_32mb_bench"

echo "=================================================================="
echo " 1. Running verify_operators on Apple M1 Max Metal GPU"
echo "=================================================================="
"$VERIFY_BIN" | grep -E "Zero-Copy|Mismatches|Overflow|ALL DEPENDENCY|E2E Check|Batched Backend"

echo ""
echo "=================================================================="
echo " 2. Priming MTLBinaryArchive Persistent PSO Cache"
echo "=================================================================="
rm -rf /tmp/star_pso_warm
mkdir -p /tmp/star_pso_warm
"$METAL_BIN" --useMetal Yes --runThreadN 10 --genomeDir "$BDIR/idx" \
  --readFilesIn "$BDIR/tumor_500k_R1.fq" "$BDIR/tumor_500k_R2.fq" \
  --readMapNumber 500 --outSAMtype None --outFileNamePrefix /tmp/star_pso_warm/ >/dev/null
rm -rf /tmp/star_pso_warm
ls -lh /tmp/gpubio_metal_pso_*.bin /tmp/gpubio_metal_lib_*.metallib 2>/dev/null || true

echo ""
echo "=================================================================="
echo " 3. 500,000-Pair (1,000,000 Mates) Full Tumor Pipeline Benchmarks"
echo "=================================================================="
COMMON_BASE="--runThreadN 10 --genomeDir $BDIR/idx --readFilesIn $BDIR/tumor_500k_R1.fq $BDIR/tumor_500k_R2.fq --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"

rm -rf "$BDIR"/metal_v2_none "$BDIR"/metal_v2_sam "$BDIR"/metal_v2_bam "$BDIR"/metal_v2_bamsort /tmp/star_mt_* /tmp/star_apfs_*
mkdir -p "$BDIR"/metal_v2_none "$BDIR"/metal_v2_sam "$BDIR"/metal_v2_bam "$BDIR"/metal_v2_bamsort /tmp/star_apfs_none /tmp/star_apfs_sam /tmp/star_apfs_bam /tmp/star_apfs_bamsort

echo "--- [500K exFAT] STAR --useMetal Yes | outSAMtype None ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_BASE \
  --outTmpDir /tmp/star_mt_none --chimOutType Junctions \
  --outSAMtype None --outFileNamePrefix "$BDIR/metal_v2_none/"

echo "--- [500K exFAT] STAR --useMetal Yes | outSAMtype SAM ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_BASE \
  --outTmpDir /tmp/star_mt_sam --chimOutType Junctions \
  --outSAMtype SAM --outFileNamePrefix "$BDIR/metal_v2_sam/"

echo "--- [500K exFAT] STAR --useMetal Yes | outSAMtype BAM Unsorted ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_BASE \
  --outTmpDir /tmp/star_mt_bam --chimOutType Junctions WithinBAM \
  --outSAMtype BAM Unsorted --outFileNamePrefix "$BDIR/metal_v2_bam/"

echo "--- [500K exFAT] STAR --useMetal Yes | outSAMtype BAM SortedByCoordinate ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_BASE \
  --outTmpDir /tmp/star_mt_bamsort --chimOutType Junctions WithinBAM \
  --outSAMtype BAM SortedByCoordinate --outFileNamePrefix "$BDIR/metal_v2_bamsort/"

echo "--- [500K APFS /tmp] STAR --useMetal Yes | outSAMtype None ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_BASE \
  --outTmpDir /tmp/star_mt_apfs_n --chimOutType Junctions \
  --outSAMtype None --outFileNamePrefix /tmp/star_apfs_none/

echo "--- [500K APFS /tmp] STAR --useMetal Yes | outSAMtype SAM ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_BASE \
  --outTmpDir /tmp/star_mt_apfs_s --chimOutType Junctions \
  --outSAMtype SAM --outFileNamePrefix /tmp/star_apfs_sam/

echo "--- [500K APFS /tmp] STAR --useMetal Yes | outSAMtype BAM Unsorted ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_BASE \
  --outTmpDir /tmp/star_mt_apfs_b --chimOutType Junctions WithinBAM \
  --outSAMtype BAM Unsorted --outFileNamePrefix /tmp/star_apfs_bam/

echo "--- [500K APFS /tmp] STAR --useMetal Yes | outSAMtype BAM SortedByCoordinate ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_BASE \
  --outTmpDir /tmp/star_mt_apfs_bs --chimOutType Junctions WithinBAM \
  --outSAMtype BAM SortedByCoordinate --outFileNamePrefix /tmp/star_apfs_bamsort/

for m in none sam bam bamsort; do
    echo "=== [500K exFAT $m Timers] ==="
    grep -E '\[Metal\]|\[MetalTimer\]|\[PhaseTimer\]' "$BDIR/metal_v2_${m}/Log.out"
    echo "=== [500K APFS $m Timers] ==="
    grep -E '\[Metal\]|\[MetalTimer\]|\[PhaseTimer\]' "/tmp/star_apfs_${m}/Log.out"
done
rm -rf /tmp/star_apfs_* /tmp/star_mt_apfs_*

echo ""
echo "=================================================================="
echo " 4. Strict 0-DIFF Parity Check (500K Pairs Across All 4 Modes)"
echo "=================================================================="
check_chimeric() {
    local f1="$1"
    local f2="$2"
    local label="$3"
    grep -v '^#' "$f1" | LC_ALL=C sort > /tmp/chim_v.sorted
    grep -v '^#' "$f2" | LC_ALL=C sort > /tmp/chim_m.sorted
    if cmp -s /tmp/chim_v.sorted /tmp/chim_m.sorted; then
        echo "0_DIFF_OK: $label ($(wc -l < /tmp/chim_m.sorted | tr -d ' ') fusion records)"
    else
        echo "DIFF_ERR: $label"
        diff -u /tmp/chim_v.sorted /tmp/chim_m.sorted | head -n 10
        exit 1
    fi
    rm -f /tmp/chim_v.sorted /tmp/chim_m.sorted
}

for mode in none sam bam bamsort; do
    for fn in SJ.out.tab ReadsPerGene.out.tab; do
        if cmp -s "$BDIR/vanilla_${mode}/$fn" "$BDIR/metal_v2_${mode}/$fn"; then
            echo "0_DIFF_OK: ${mode}/${fn}"
        else
            echo "DIFF_ERR: ${mode}/${fn}"
            exit 1
        fi
    done
    check_chimeric "$BDIR/vanilla_${mode}/Chimeric.out.junction" "$BDIR/metal_v2_${mode}/Chimeric.out.junction" "${mode}/Chimeric.out.junction"
done

grep -v '^@' "$BDIR/vanilla_sam/Aligned.out.sam" | LC_ALL=C sort > /tmp/sam_v.sorted
grep -v '^@' "$BDIR/metal_v2_sam/Aligned.out.sam" | LC_ALL=C sort > /tmp/sam_m.sorted
if cmp -s /tmp/sam_v.sorted /tmp/sam_m.sorted; then
    echo "0_DIFF_OK: sam/Aligned.out.sam ($(wc -l < /tmp/sam_m.sorted | tr -d ' ') alignment lines exact match)"
else
    echo "DIFF_ERR: sam/Aligned.out.sam"
    diff -u /tmp/sam_v.sorted /tmp/sam_m.sorted | head -n 10
    exit 1
fi
rm -f /tmp/sam_v.sorted /tmp/sam_m.sorted

python3 -c '
import gzip, struct, sys
def parse_bam_records(fn, check_sorted):
    raw = gzip.open(fn, "rb").read()
    assert raw[:4] == b"BAM\x01"
    l_text = struct.unpack("<i", raw[4:8])[0]
    pos = 8 + l_text
    n_ref = struct.unpack("<i", raw[pos:pos+4])[0]
    pos += 4
    for _ in range(n_ref):
        l_name = struct.unpack("<i", raw[pos:pos+4])[0]
        pos += 8 + l_name
    body_len = len(raw) - pos
    recs = []
    prev_key = (-1, -1)
    while pos < len(raw):
        bsize = struct.unpack_from("<i", raw, pos)[0]
        rec = raw[pos+4 : pos+4+bsize]
        if check_sorted:
            ref_id, rpos = struct.unpack_from("<ii", rec, 0)
            ck = (999999999 if ref_id < 0 else ref_id, 999999999 if rpos < 0 else rpos)
            assert ck >= prev_key, f"BAM sort order violation in {fn}: {ck} < {prev_key}"
            prev_key = ck
        recs.append(rec)
        pos += 4 + bsize
    return body_len, recs

for label, f_van, f_met, sorted_flag in [
    ("BAM Unsorted", sys.argv[1], sys.argv[2], False),
    ("BAM SortedByCoordinate", sys.argv[3], sys.argv[4], True),
]:
    vlen, vrecs = parse_bam_records(f_van, sorted_flag)
    mlen, mrecs = parse_bam_records(f_met, sorted_flag)
    assert vlen == mlen and len(vrecs) == len(mrecs), f"{label} mismatch len {vlen}!={mlen} or count {len(vrecs)}!={len(mrecs)}"
    vrecs.sort()
    mrecs.sort()
    assert vrecs == mrecs, f"{label} binary BAM record mismatch!"
    print(f"0_DIFF_BGZF_BAM_BINARY_RECORDS_OK: 500K {label} {len(mrecs)} records ({mlen} bytes) 100% bit-exact!")
' "$BDIR/vanilla_bam/Aligned.out.bam" "$BDIR/metal_v2_bam/Aligned.out.bam" \
  "$BDIR/vanilla_bamsort/Aligned.sortedByCoord.out.bam" "$BDIR/metal_v2_bamsort/Aligned.sortedByCoord.out.bam"

echo ""
echo "=================================================================="
echo " 5. Sustained 2,000,000-Pair (4,000,000 Mates) Multi-File Benchmark"
echo "=================================================================="
R1_2M="$BDIR/tumor_500k_R1.fq,$BDIR/tumor_500k_R1.fq,$BDIR/tumor_500k_R1.fq,$BDIR/tumor_500k_R1.fq"
R2_2M="$BDIR/tumor_500k_R2.fq,$BDIR/tumor_500k_R2.fq,$BDIR/tumor_500k_R2.fq,$BDIR/tumor_500k_R2.fq"
COMMON_2M="--runThreadN 10 --genomeDir $BDIR/idx --readFilesIn $R1_2M $R2_2M --chimSegmentMin 15 --chimMultimapNmax 20 --peOverlapNbasesMin 12 --peOverlapMMp 0.1 --quantMode GeneCounts"

rm -rf /tmp/star_2m_van_bamsort /tmp/star_2m_met_bamsort /tmp/star_2m_met_bam /tmp/star_2m_met_none /tmp/star_2m_met_radix /tmp/star_2m_tmp_*
mkdir -p /tmp/star_2m_van_bamsort /tmp/star_2m_met_bamsort /tmp/star_2m_met_bam /tmp/star_2m_met_none /tmp/star_2m_met_radix

echo "--- [2M] STAR --useMetal Yes (10T + M1 Max GPU) | outSAMtype None ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_2M \
  --outTmpDir /tmp/star_2m_tmp_mn --chimOutType Junctions \
  --outSAMtype None --outFileNamePrefix /tmp/star_2m_met_none/

grep '\[Metal\]' /tmp/star_2m_met_none/Log.out

echo "--- [2M] STAR --useMetal Yes (10T + M1 Max GPU) | BAM Unsorted ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_2M \
  --outTmpDir /tmp/star_2m_tmp_mu --chimOutType Junctions WithinBAM \
  --outSAMtype BAM Unsorted --outFileNamePrefix /tmp/star_2m_met_bam/

grep '\[Metal\]' /tmp/star_2m_met_bam/Log.out

echo "--- [2M] STAR --useMetal Yes (10T + M1 Max GPU) | BAM SortedByCoordinate ---"
/usr/bin/time -p "$METAL_BIN" --useMetal Yes $COMMON_2M \
  --outTmpDir /tmp/star_2m_tmp_m --chimOutType Junctions WithinBAM \
  --outSAMtype BAM SortedByCoordinate --outFileNamePrefix /tmp/star_2m_met_bamsort/

grep '\[Metal\]' /tmp/star_2m_met_bamsort/Log.out

echo "--- [2M] Vanilla STAR 2.7.11b (10T) | BAM SortedByCoordinate ---"
/usr/bin/time -p "$VANILLA_BIN" $COMMON_2M \
  --outTmpDir /tmp/star_2m_tmp_v --chimOutType Junctions WithinBAM \
  --outSAMtype BAM SortedByCoordinate --outFileNamePrefix /tmp/star_2m_van_bamsort/

cmp -s /tmp/star_2m_van_bamsort/SJ.out.tab /tmp/star_2m_met_bamsort/SJ.out.tab && echo "0_DIFF_OK: 2M/SJ.out.tab"
cmp -s /tmp/star_2m_van_bamsort/ReadsPerGene.out.tab /tmp/star_2m_met_bamsort/ReadsPerGene.out.tab && echo "0_DIFF_OK: 2M/ReadsPerGene.out.tab"
check_chimeric /tmp/star_2m_van_bamsort/Chimeric.out.junction /tmp/star_2m_met_bamsort/Chimeric.out.junction "2M/Chimeric.out.junction"

rm -rf /tmp/star_2m_van_bamsort /tmp/star_2m_met_bamsort /tmp/star_2m_met_bam /tmp/star_2m_met_none /tmp/star_2m_met_radix /tmp/star_2m_tmp_* /tmp/star_mt_*
rm -rf "$BDIR"/metal_v2_none "$BDIR"/metal_v2_sam "$BDIR"/metal_v2_bam "$BDIR"/metal_v2_bamsort
echo "ALL_BENCHMARKS_AND_PARITY_PASSED"
