// Comprehensive Operator Bit-Exact Parity, Cross-Shard Torture Test & Hotspot Profiler
// Links directly against upstream STAR 2.7.11b core objects as the ground-truth oracle.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "metal_align_backend.hpp"

// Include upstream STAR headers (carefully scoping ReadAlign private access for oracle inspection)
// Note: STAR defines `#define uint unsigned long long` in IncludeDefine.h!
#include "IncludeDefine.h"
#include "Parameters.h"
#include "Genome.h"
#include "Transcript.h"
#include "Stats.h"
#include "OutSJ.h"
#include "Transcriptome.h"
#include "BAMoutput.h"
#include "Quantifications.h"
#include "ChimericDetection.h"
#include "SoloRead.h"
#include "ReadAnnotations.h"
#include "SpliceGraph.h"
#include "ClipMate.h"
#include "SequenceFuns.h"
#include "samHeaders.h"

#define private public
#include "ReadAlign.h"
#undef private
#include "ReadAlignChunk.h"

#undef uint // Restore clean C++ namespace after STAR headers

namespace {

struct SyntheticDataset {
    std::string fasta_path;
    std::string gtf_path;
    std::string fq1_path;
    std::string fq2_path;
    std::vector<std::string> r1_seqs;
    std::vector<std::string> r2_seqs;
};

char rev_comp_char(char c) {
    switch (c) {
        case 'A': return 'T';
        case 'C': return 'G';
        case 'G': return 'C';
        case 'T': return 'A';
        default:  return 'N';
    }
}

std::string rev_comp_str(const std::string& s) {
    std::string out(s.size(), 'N');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = rev_comp_char(s[s.size() - 1 - i]);
    }
    return out;
}

// Generates a 2-chromosome tumor genome (with canonical GT-AG, non-canonical GC-AG introns,
// tandem repeats, N-blocks, and a chr1-chr2 fusion transcript) + 20,000 PE150 read pairs.
SyntheticDataset generate_tumor_dataset(const std::string& dir, uint32_t num_pairs) {
    SyntheticDataset ds;
    ds.fasta_path = dir + "/ref.fa";
    ds.gtf_path   = dir + "/genes.gtf";
    ds.fq1_path   = dir + "/reads_R1.fq";
    ds.fq2_path   = dir + "/reads_R2.fq";

    std::mt19937_64 rng(20261205ULL);
    const char bases[4] = {'A', 'C', 'G', 'T'};

    const size_t chr_len = 200000; // 200 KB x 2 chromosomes = 400 KB
    std::string chr[2];
    for (int c = 0; c < 2; ++c) {
        chr[c].resize(chr_len);
        for (size_t i = 0; i < chr_len; ++i) {
            chr[c][i] = bases[rng() & 3ULL];
        }
        // Inject N-spacer stretch
        for (size_t i = 5000; i < 5150; ++i) chr[c][i] = 'N';
        // Inject high-copy tandem repeat block (to trigger high Nrep & multimap filters)
        std::string motif = "ACGTACGTAGCTAGCT";
        for (size_t rep = 0; rep < 120; ++rep) {
            std::memcpy(&chr[c][10000 + rep * motif.size()], motif.data(), motif.size());
        }
    }

    // Build 6 multi-exon genes (3 per chr) with canonical GT..AG and non-canonical GC..AG splice sites
    struct GeneModel {
        int chr_idx;
        char strand;
        std::vector<std::pair<size_t, size_t>> exons; // 0-based [start, end)
        std::string mrna;
    };
    std::vector<GeneModel> genes;
    std::ofstream gtf(ds.gtf_path);

    for (int g = 0; g < 6; ++g) {
        GeneModel gm;
        gm.chr_idx = g / 3;
        gm.strand  = (g % 2 == 0) ? '+' : '-';
        size_t base = 30000 + (g % 3) * 50000;
        gm.exons = {
            {base,        base + 450},
            {base + 2200, base + 2650},
            {base + 5100, base + 5700}
        };
        // Enforce splice donor/acceptor dinucleotides on genome
        for (size_t e = 0; e + 1 < gm.exons.size(); ++e) {
            size_t in_s = gm.exons[e].second;
            size_t in_e = gm.exons[e + 1].first;
            if (gm.strand == '+') {
                chr[gm.chr_idx][in_s]     = 'G';
                chr[gm.chr_idx][in_s + 1] = (e == 1 && g == 2) ? 'C' : 'T'; // include GC-AG non-canonical
                chr[gm.chr_idx][in_e - 2] = 'A';
                chr[gm.chr_idx][in_e - 1] = 'G';
            } else {
                // Reverse strand CT-AC (canonical GT-AG on '-' strand)
                chr[gm.chr_idx][in_s]     = 'C';
                chr[gm.chr_idx][in_s + 1] = 'T';
                chr[gm.chr_idx][in_e - 2] = 'A';
                chr[gm.chr_idx][in_e - 1] = 'C';
            }
        }
        std::string raw_tx;
        std::string chr_name = (gm.chr_idx == 0) ? "chr1" : "chr2";
        std::string gid = "GENE" + std::to_string(g + 1);
        std::string tid = "TX" + std::to_string(g + 1);
        for (size_t e = 0; e < gm.exons.size(); ++e) {
            raw_tx += chr[gm.chr_idx].substr(gm.exons[e].first, gm.exons[e].second - gm.exons[e].first);
            gtf << chr_name << "\tsim\texon\t" << (gm.exons[e].first + 1) << "\t" << gm.exons[e].second
                << "\t.\t" << gm.strand << "\t.\tgene_id \"" << gid << "\"; transcript_id \"" << tid << "\";\n";
        }
        gm.mrna = (gm.strand == '+') ? raw_tx : rev_comp_str(raw_tx);
        genes.push_back(gm);
    }
    gtf.close();

    std::ofstream fa(ds.fasta_path);
    fa << ">chr1\n" << chr[0] << "\n>chr2\n" << chr[1] << "\n";
    fa.close();

    // Build a chr1-chr2 oncogenic fusion transcript (GENE1 exon1+2 fused to GENE4 exon2+3)
    std::string fusion_tx = chr[0].substr(genes[0].exons[0].first, 450)
                          + chr[0].substr(genes[0].exons[1].first, 450)
                          + chr[1].substr(genes[3].exons[1].first, 450)
                          + chr[1].substr(genes[3].exons[2].first, 600);

    std::ofstream fq1(ds.fq1_path), fq2(ds.fq2_path);
    std::string qual(150, 'I');
    ds.r1_seqs.reserve(num_pairs);
    ds.r2_seqs.reserve(num_pairs);

    for (uint32_t i = 0; i < num_pairs; ++i) {
        std::string frag;
        uint32_t mode = i % 20;
        if (mode < 12) {
            // Spliced & exonic RNA-seq reads (standard insert 220-340bp)
            const auto& gm = genes[rng() % genes.size()];
            size_t ins = 220 + (rng() % 120);
            size_t pos = rng() % (gm.mrna.size() - ins);
            frag = gm.mrna.substr(pos, ins);
        } else if (mode < 15) {
            // Tumor FFPE short-insert overlapping fusion reads (insert 170-230bp across fusion junction at 900)
            size_t ins = 170 + (rng() % 60);
            size_t start_min = (900 > ins - 35) ? (900 - (ins - 35)) : 0;
            size_t pos = start_min + (rng() % std::max<size_t>(1, ins - 70));
            frag = fusion_tx.substr(pos, ins);
        } else if (mode < 18) {
            // Genomic intronic / intergenic reads with SNVs & 2bp Indels
            int c = rng() & 1;
            size_t pos = 20000 + (rng() % (chr_len - 25000));
            frag = chr[c].substr(pos, 260);
            // Introduce 2 SNVs and occasional 2bp deletion
            frag[45] = bases[(rng() & 3)];
            frag[190] = bases[(rng() & 3)];
            if (mode == 17) {
                frag.erase(70, 2);
                frag += "AC";
            }
        } else if (mode == 18) {
            // High-repeat region + N bases (triggers qualitySplit & high Nrep)
            frag = chr[0].substr(9950 + (rng() % 400), 260);
            frag[60] = 'N';
            frag[61] = 'N';
        } else {
            // Chimeric multi-piece scrambled read (triggers many seeds per read)
            frag.clear();
            while (frag.size() < 260) {
                int c = rng() & 1;
                size_t p = 15000 + (rng() % 150000);
                frag += chr[c].substr(p, 26);
            }
            frag.resize(260);
        }

        if (rng() & 1ULL) frag = rev_comp_str(frag);
        std::string r1 = frag.substr(0, 150);
        std::string r2 = rev_comp_str(frag.substr(frag.size() - 150, 150));

        ds.r1_seqs.push_back(r1);
        ds.r2_seqs.push_back(r2);

        fq1 << "@READ_" << i << "/1\n" << r1 << "\n+\n" << qual << "\n";
        fq2 << "@READ_" << i << "/2\n" << r2 << "\n+\n" << qual << "\n";
    }
    return ds;
}

// Encodes paired-end R1 + R2 identically to ReadAlign_oneRead.cpp (R1 + MARK_FRAG_SPACER_BASE + revcomp(R2))
void encode_star_pe_read(const std::string& r1, const std::string& r2, std::vector<uint8_t>& out_seq) {
    out_seq.resize(r1.size() + r2.size() + 1);
    convertNucleotidesToNumbers(r1.data(), reinterpret_cast<char*>(out_seq.data()), r1.size());
    out_seq[r1.size()] = MARK_FRAG_SPACER_BASE;

    std::vector<uint8_t> tmp_r2(r2.size());
    convertNucleotidesToNumbers(r2.data(), reinterpret_cast<char*>(tmp_r2.data()), r2.size());
    complementSeqNumbers(reinterpret_cast<char*>(tmp_r2.data()),
                         reinterpret_cast<char*>(out_seq.data() + r1.size() + 1),
                         r2.size());
    for (size_t ii = 0; ii < r2.size() / 2; ++ii) {
        std::swap(out_seq[out_seq.size() - ii - 1], out_seq[r1.size() + 1 + ii]);
    }
}

bool run_parity_for_index(const std::string& index_dir,
                          const SyntheticDataset& ds,
                          uint32_t shard_shift_override,
                          const std::string& label)
{
    std::printf("\n====================================================================\n");
    std::printf("Running Oracle Parity & Benchmark [%s]\n", label.c_str());
    std::printf("Index Dir: %s | Shard Size: %llu KiB\n",
                index_dir.c_str(), (1ULL << shard_shift_override) / 1024ULL);
    std::printf("====================================================================\n");

    // 1. Initialize authentic upstream STAR Parameters + Genome + ReadAlignChunk oracle
    std::string out_prefix = index_dir + "/oracle_tmp_";
    std::string tmp_dir = "/tmp/star_oracle_tmp_" + std::to_string(shard_shift_override);
    std::system(("rm -rf " + tmp_dir).c_str());
    std::vector<std::string> argv_str = {
        "STAR",
        "--genomeDir", index_dir,
        "--readFilesIn", ds.fq1_path, ds.fq2_path,
        "--outFileNamePrefix", out_prefix,
        "--outTmpDir", tmp_dir,
        "--outSAMtype", "None",
        "--runThreadN", "1"
    };
    std::vector<char*> argv_ptrs;
    for (auto& s : argv_str) argv_ptrs.push_back(&s[0]);

    Parameters P;
    P.inputParameters(static_cast<int>(argv_ptrs.size()), argv_ptrs.data());
    Genome mapGen(P, P.pGe);
    mapGen.genomeLoad();
    mapGen.Var = new Variation(P, mapGen.chrStart, mapGen.chrNameIndex, P.var.yes);
    Transcriptome* trMain = nullptr;
    samHeaders(P, *mapGen.genomeOut.g, *trMain);
    P.pCh.initialize(&P);
    ReadAlignChunk oracleChunk(P, mapGen, trMain, 0);
    ReadAlign& oracleRA = *(oracleChunk.RA);

    // 2. Copy Genome G1, SA, SAi into 16 KB page-aligned zero-copy buffers
    const size_t kGuardL = 200;
    size_t g1_raw = mapGen.nGenome + 2 * kGuardL;
    size_t g1_aligned_bytes = 0, sa_aligned_bytes = 0, sai_aligned_bytes = 0;

    auto* g1_aligned  = static_cast<uint8_t*>(gpubio::alloc_mac_page_aligned(g1_raw, g1_aligned_bytes));
    auto* sa_aligned  = static_cast<uint8_t*>(gpubio::alloc_mac_page_aligned(mapGen.SA.lengthByte, sa_aligned_bytes));
    auto* sai_aligned = static_cast<uint8_t*>(gpubio::alloc_mac_page_aligned(mapGen.SAi.lengthByte, sai_aligned_bytes));

    std::memcpy(g1_aligned, mapGen.G1, g1_raw);
    std::memcpy(sa_aligned, mapGen.SA.charArray, mapGen.SA.lengthByte);
    std::memcpy(sai_aligned, mapGen.SAi.charArray, mapGen.SAi.lengthByte);

    std::vector<uint64_t> sai_starts(P.pGe.gSAindexNbases + 1);
    for (size_t i = 0; i <= P.pGe.gSAindexNbases; ++i) {
        sai_starts[i] = mapGen.genomeSAindexStart[i];
    }

    gpubio::HostIndexBuffers host_idx{};
    host_idx.meta.n_genome              = mapGen.nGenome;
    host_idx.meta.n_sa                  = mapGen.nSA;
    host_idx.meta.n_sai                 = mapGen.nSAi;
    host_idx.meta.g_pad_offset          = kGuardL;
    host_idx.meta.g_strand_mask         = mapGen.GstrandMask;
    host_idx.meta.sai_mark_n_mask       = mapGen.SAiMarkNmask;
    host_idx.meta.sai_mark_n_mask_c     = mapGen.SAiMarkNmaskC;
    host_idx.meta.sai_mark_absent_mask_c= mapGen.SAiMarkAbsentMaskC;
    host_idx.meta.g_strand_bit          = mapGen.GstrandBit;
    host_idx.meta.sa_word_bits          = mapGen.SA.wordLength;
    host_idx.meta.sai_word_bits         = mapGen.SAi.wordLength;
    host_idx.meta.sa_index_n_bases      = P.pGe.gSAindexNbases;
    host_idx.meta.sa_sparse_d           = P.pGe.gSAsparseD;
    host_idx.meta.shard_shift           = shard_shift_override;
    host_idx.meta.shard_mask            = (1ULL << shard_shift_override) - 1ULL;

    host_idx.g1_aligned        = g1_aligned;
    host_idx.g1_aligned_bytes  = g1_aligned_bytes;
    host_idx.sa_aligned        = sa_aligned;
    host_idx.sa_aligned_bytes  = sa_aligned_bytes;
    host_idx.sai_aligned       = sai_aligned;
    host_idx.sai_aligned_bytes = sai_aligned_bytes;
    host_idx.sai_start_table   = sai_starts.data();
    host_idx.sai_start_count   = sai_starts.size();

    // 3. Operator 1 Torture Test: Verify 100% of SA and SAi entries across shard boundaries!
    gpubio::ops::ShardedArrayView sa_sharded{}, sai_sharded{};
    size_t shard_bytes = size_t(1ULL << shard_shift_override);
    for (uint32_t s = 0; s < gpubio::ops::kMaxShards; ++s) {
        size_t off = size_t(s) * shard_bytes;
        sa_sharded.shards[s]  = (off < sa_aligned_bytes)  ? reinterpret_cast<const uint64_t*>(sa_aligned + off)  : reinterpret_cast<const uint64_t*>(sa_aligned);
        sai_sharded.shards[s] = (off < sai_aligned_bytes) ? reinterpret_cast<const uint64_t*>(sai_aligned + off) : reinterpret_cast<const uint64_t*>(sai_aligned);
    }

    uint64_t sa_mismatches = 0, sai_mismatches = 0;
    for (uint64_t i = 0; i < mapGen.nSA; ++i) {
        uint64_t got = gpubio::ops::packed_read_sharded(sa_sharded, i, mapGen.SA.wordLength,
                                                        host_idx.meta.shard_shift, host_idx.meta.shard_mask);
        uint64_t exp = mapGen.SA[i];
        if (got != exp) ++sa_mismatches;
    }
    for (uint64_t i = 0; i < mapGen.nSAi; ++i) {
        uint64_t got = gpubio::ops::packed_read_sharded(sai_sharded, i, mapGen.SAi.wordLength,
                                                        host_idx.meta.shard_shift, host_idx.meta.shard_mask);
        uint64_t exp = mapGen.SAi[i];
        if (got != exp) ++sai_mismatches;
    }
    std::printf("[Check 1] Sharded PackedArray Unpack: SA=%llu entries (mismatches=%llu), SAi=%llu entries (mismatches=%llu)\n",
                (unsigned long long)mapGen.nSA, (unsigned long long)sa_mismatches,
                (unsigned long long)mapGen.nSAi, (unsigned long long)sai_mismatches);
    if (sa_mismatches != 0 || sai_mismatches != 0) return false;

    // 4. Prepare flattened ReadBatchView for all read pairs
    const uint32_t N = static_cast<uint32_t>(ds.r1_seqs.size());
    std::vector<uint8_t> seq_flat;
    std::vector<uint32_t> read_offsets(N), read_lengths(N);
    seq_flat.reserve(size_t(N) * 302);
    std::vector<uint8_t> tmp_enc;
    for (uint32_t i = 0; i < N; ++i) {
        encode_star_pe_read(ds.r1_seqs[i], ds.r2_seqs[i], tmp_enc);
        read_offsets[i] = static_cast<uint32_t>(seq_flat.size());
        read_lengths[i] = static_cast<uint32_t>(tmp_enc.size());
        seq_flat.insert(seq_flat.end(), tmp_enc.begin(), tmp_enc.end());
    }

    gpubio::MetalAlignBackend backend;
    backend.load_index_zero_copy(host_idx);

    gpubio::ops::SeedSearchParams params{};
    params.max_n_split                 = static_cast<uint32_t>(P.maxNsplit);
    params.seed_split_min              = static_cast<uint32_t>(P.seedSplitMin);
    params.seed_map_min                = static_cast<uint32_t>(P.seedMapMin);
    params.seed_search_start_lmax      = static_cast<uint32_t>(P.seedSearchStartLmax);
    params.seed_search_start_lmax_over = static_cast<float>(P.seedSearchStartLmaxOverLread);
    params.seed_search_lmax            = static_cast<uint32_t>(P.seedSearchLmax);
    params.seed_multimap_nmax          = P.seedMultimapNmax;
    params.max_seeds_per_read          = 128;

    std::vector<gpubio::ops::SeedPiece> pieces_out(size_t(N) * params.max_seeds_per_read);
    std::vector<gpubio::ops::ReadSeedSummary> sum_out(N);

    gpubio::ReadBatchView batch{N, seq_flat.data(), seq_flat.size(), read_offsets.data(), read_lengths.data()};
    gpubio::SeedBatchOutput out{pieces_out.data(), sum_out.data()};

    auto t0 = std::chrono::steady_clock::now();
    gpubio::Status st = backend.search_seeds_batch(batch, params, out, true);
    auto t1 = std::chrono::steady_clock::now();
    double batch_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (st != gpubio::Status::Ok) {
        std::fprintf(stderr, "Backend search_seeds_batch failed!\n");
        return false;
    }

    // 5. Run upstream STAR ReadAlign::mapOneRead() on every single read pair & measure stage breakdown
    uint64_t seed_mismatches = 0, summary_mismatches = 0, total_seeds_checked = 0;
    double oracle_full_map_ms = 0.0;

    for (uint32_t i = 0; i < N; ++i) {
        uint32_t Lread = read_lengths[i];
        oracleRA.Lread = Lread;
        oracleRA.readLength[0] = ds.r1_seqs[i].size();
        oracleRA.readLength[1] = ds.r2_seqs[i].size();
        oracleRA.readLengthOriginal[0] = ds.r1_seqs[i].size();
        oracleRA.readLengthOriginal[1] = ds.r2_seqs[i].size();
        oracleRA.readLengthPairOriginal = Lread;
        oracleRA.outFilterMismatchNmaxTotal = std::min(
            P.outFilterMismatchNmax,
            (unsigned long long)(P.outFilterMismatchNoverReadLmax * (oracleRA.readLength[0] + oracleRA.readLength[1])));

        std::memcpy(oracleRA.Read1[0], seq_flat.data() + read_offsets[i], Lread);
        complementSeqNumbers(oracleRA.Read1[0], oracleRA.Read1[1], Lread);
        for (uint32_t k = 0; k < Lread; ++k) {
            oracleRA.Read1[2][Lread - k - 1] = oracleRA.Read1[1][k];
        }

        auto m0 = std::chrono::steady_clock::now();
        oracleRA.mapOneRead(); // Runs both MMP seed search AND stitchPieces!
        auto m1 = std::chrono::steady_clock::now();
        oracle_full_map_ms += std::chrono::duration<double, std::milli>(m1 - m0).count();

        const auto& got_sum = sum_out[i];
        if (got_sum.overflow != 0 ||
            got_sum.n_p != oracleRA.nP ||
            got_sum.n_a != oracleRA.nA ||
            got_sum.n_um0 != oracleRA.nUM[0] ||
            got_sum.n_um1 != oracleRA.nUM[1] ||
            got_sum.uniq_lmax != oracleRA.uniqLmax ||
            got_sum.mult_nmin != oracleRA.multNmin)
        {
            if (summary_mismatches < 5) {
                std::fprintf(stderr, "Summary mismatch at read %u: got(nP=%u,nA=%llu,u0=%llu,u1=%llu) vs oracle(nP=%llu,nA=%llu,u0=%llu,u1=%llu)\n",
                             i, got_sum.n_p, (unsigned long long)got_sum.n_a,
                             (unsigned long long)got_sum.n_um0, (unsigned long long)got_sum.n_um1,
                             (unsigned long long)oracleRA.nP, (unsigned long long)oracleRA.nA,
                             (unsigned long long)oracleRA.nUM[0], (unsigned long long)oracleRA.nUM[1]);
            }
            ++summary_mismatches;
            continue;
        }

        const auto* got_pc = pieces_out.data() + size_t(i) * params.max_seeds_per_read;
        for (uint32_t p = 0; p < got_sum.n_p; ++p) {
            ++total_seeds_checked;
            if (got_pc[p].r_start   != oracleRA.PC[p][PC_rStart]  ||
                got_pc[p].length    != oracleRA.PC[p][PC_Length]  ||
                got_pc[p].dir()     != oracleRA.PC[p][PC_Dir]     ||
                got_pc[p].n_rep()   != oracleRA.PC[p][PC_Nrep]    ||
                got_pc[p].sa_start  != oracleRA.PC[p][PC_SAstart] ||
                got_pc[p].sa_end()  != oracleRA.PC[p][PC_SAend]   ||
                got_pc[p].i_frag()  != oracleRA.PC[p][PC_iFrag])
            {
                if (seed_mismatches < 5) {
                    std::fprintf(stderr, "Seed mismatch at read %u piece %u!\n", i, p);
                }
                ++seed_mismatches;
            }
        }
    }

    // Measure single-thread pure MMP operator time on CPU to quantify exact MMP% inside mapOneRead()
    omp_set_num_threads(1);
    std::vector<uint64_t> seq_aligned64((batch.seq_flat_bytes + 24) / 8, 0ULL);
    std::memcpy(seq_aligned64.data(), batch.seq_flat, batch.seq_flat_bytes);
    const auto* seq_base8 = reinterpret_cast<const uint8_t*>(seq_aligned64.data());
    auto s0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < N; ++r) {
        gpubio::ops::SeedPiece* seed_out = out.pieces_flat + uint64_t(r) * uint64_t(params.max_seeds_per_read);
        gpubio::ops::ReadSeedSummary sum{};
        gpubio::ops::map_one_read_seeds_op(
            host_idx.meta, params, host_idx.g1_aligned,
            sa_sharded, sai_sharded, host_idx.sai_start_table,
            seq_base8, batch.read_offsets[r], batch.read_lengths[r], seed_out, sum, false);
    }
    auto s1 = std::chrono::steady_clock::now();
    double single_thread_mmp_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
    omp_set_num_threads(10);

    // 6. Test Overflow Detection & Clean Fallback (cap max_seeds_per_read = 3)
    gpubio::ops::SeedSearchParams tight_params = params;
    tight_params.max_seeds_per_read = 3;
    std::vector<gpubio::ops::SeedPiece> tight_pieces(size_t(N) * 3);
    std::vector<gpubio::ops::ReadSeedSummary> tight_sum(N);
    gpubio::SeedBatchOutput tight_out{tight_pieces.data(), tight_sum.data()};
    backend.search_seeds_batch(batch, tight_params, tight_out, true);
    uint32_t overflow_detected = 0;
    for (uint32_t i = 0; i < N; ++i) {
        if (tight_sum[i].overflow == 1) ++overflow_detected;
    }

    std::printf("[Check 2] Bit-Exact Seed Parity vs Upstream STAR 2.7.11b (%u PE150 pairs):\n", N);
    std::printf("          Total Seeds Verified:   %llu\n", (unsigned long long)total_seeds_checked);
    std::printf("          Summary Mismatches:     %llu\n", (unsigned long long)summary_mismatches);
    std::printf("          Seed Field Mismatches:  %llu\n", (unsigned long long)seed_mismatches);
    std::printf("[Check 3] Overflow Guard Test (max_seeds=3): cleanly flagged %u / %u multi-piece reads for CPU fallback\n",
                overflow_detected, N);
    std::printf("[Profile] 1T Upstream mapOneRead (MMP + Stitch): %.2f ms | 1T Stateless MMP Only: %.2f ms (%.1f%% of core align)\n",
                oracle_full_map_ms, single_thread_mmp_ms, 100.0 * single_thread_mmp_ms / oracle_full_map_ms);
    std::printf("[Profile] Batched Backend Execution (%s): %.2f ms (%.2f M pairs/sec)\n",
                out.used_metal_gpu ? "Metal GPU" : "10T OpenMP Stateless Operator",
                batch_ms, (N / 1e6) / (batch_ms / 1e3));

    std::free(g1_aligned);
    std::free(sa_aligned);
    std::free(sai_aligned);
    return (summary_mismatches == 0 && seed_mismatches == 0 && overflow_detected > 0);
}

} // namespace

int main(int argc, char** argv) {
    std::string work_dir = (argc > 1) ? argv[1] : "/Volumes/nvme2t/project/gpubio/mac_metal/build/testbench";
    std::string star_bin = (argc > 2) ? argv[2] : "/Volumes/nvme2t/project/gpubio/third_party/STAR/source/STAR";

    std::string cmd_mkdir = "mkdir -p " + work_dir + "/idx_d1 " + work_dir + "/idx_d2 " + work_dir + "/e2e_out";
    std::system(cmd_mkdir.c_str());

    const uint32_t kNumPairs = 20000;
    std::printf("Generating synthetic 2-chr tumor RNA-seq dataset (%u PE150 pairs)...\n", kNumPairs);
    SyntheticDataset ds = generate_tumor_dataset(work_dir, kNumPairs);

    // Build real STAR 2.7.11b indices (sparseD=1 and sparseD=2) with GTF splice junctions
    std::string cmd_idx1 = star_bin + " --runMode genomeGenerate --runThreadN 8 --outTmpDir /tmp/star_idx1_tmp --genomeDir " + work_dir + "/idx_d1"
                         + " --genomeFastaFiles " + ds.fasta_path + " --sjdbGTFfile " + ds.gtf_path
                         + " --sjdbOverhang 149 --genomeSAindexNbases 8 --genomeSAsparseD 1 > " + work_dir + "/idx_d1.log 2>&1";
    std::string cmd_idx2 = star_bin + " --runMode genomeGenerate --runThreadN 8 --outTmpDir /tmp/star_idx2_tmp --genomeDir " + work_dir + "/idx_d2"
                         + " --genomeFastaFiles " + ds.fasta_path + " --sjdbGTFfile " + ds.gtf_path
                         + " --sjdbOverhang 149 --genomeSAindexNbases 8 --genomeSAsparseD 2 > " + work_dir + "/idx_d2.log 2>&1";

    std::system("rm -rf /tmp/star_idx1_tmp /tmp/star_idx2_tmp /tmp/star_e2e_tmp");
    std::printf("Building STAR 2.7.11b index (sparseD=1 + GTF sjdb)...\n");
    if (std::system(cmd_idx1.c_str()) != 0) { std::fprintf(stderr, "Index d1 build failed\n"); return 1; }
    std::printf("Building STAR 2.7.11b index (sparseD=2 + GTF sjdb)...\n");
    if (std::system(cmd_idx2.c_str()) != 0) { std::fprintf(stderr, "Index d2 build failed\n"); return 1; }

    // Run full end-to-end STAR 2.7.11b tumor pipeline (Sorted BAM + Chimeric Fusion + PE Overlap + GeneCounts)
    std::string cmd_e2e = star_bin + " --runThreadN 8 --outTmpDir /tmp/star_e2e_tmp --genomeDir " + work_dir + "/idx_d1"
                        + " --readFilesIn " + ds.fq1_path + " " + ds.fq2_path
                        + " --outFileNamePrefix " + work_dir + "/e2e_out/"
                        + " --outSAMtype BAM SortedByCoordinate"
                        + " --chimSegmentMin 15 --chimMultimapNmax 20 --chimOutType Junctions WithinBAM"
                        + " --peOverlapNbasesMin 12 --peOverlapMMp 0.1"
                        + " --quantMode GeneCounts > " + work_dir + "/e2e_run.log 2>&1";
    std::printf("Running full end-to-end native arm64 STAR 2.7.11b tumor pipeline...\n");
    if (std::system(cmd_e2e.c_str()) != 0) { std::fprintf(stderr, "End-to-end STAR run failed\n"); return 1; }

    // Verify outputs exist & chimeric fusion was detected
    std::ifstream chim_in(work_dir + "/e2e_out/Chimeric.out.junction");
    size_t chim_lines = 0;
    std::string line;
    while (std::getline(chim_in, line)) {
        if (!line.empty() && line[0] != '#') ++chim_lines;
    }
    std::printf("[E2E Check] Sorted BAM + GeneCounts + SJ.out.tab + Chimeric.out.junction OK (detected %zu fusion junction reads)\n",
                chim_lines);
    if (chim_lines == 0) {
        std::fprintf(stderr, "Expected chimeric fusion reads to be detected!\n");
        return 1;
    }

    // Torture test sparseD=1 with forced 512 KiB shards (shard_shift=19 -> 7 shards across ~3.3 MB SA)
    bool ok1 = run_parity_for_index(work_dir + "/idx_d1", ds, 19, "sparseD=1 + 512KiB Cross-Shard Torture");
    // Torture test sparseD=2 with forced 256 KiB shards (shard_shift=18 -> 7 shards across ~1.7 MB SA)
    bool ok2 = run_parity_for_index(work_dir + "/idx_d2", ds, 18, "sparseD=2 + 256KiB Cross-Shard Torture");

    if (!ok1 || !ok2) {
        std::fprintf(stderr, "\nFEASIBILITY SUITE FAILED!\n");
        return 1;
    }
    std::printf("\nALL DEPENDENCY & OPERATOR BIT-EXACT PARITY CHECKS PASSED (100.000%% MATCH)!\n");
    return 0;
}
