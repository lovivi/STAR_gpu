// DRAM-Scale Multi-Branch Ablation & Throughput Benchmark (32 MB genome -> 376 MiB index >> 28 MiB M1 Max SLC)
// Evaluates CPU (1T scalar, 10T scalar, 10T vec64) vs Metal GPU across Branches 1A, 1B, 2A, and 2C with bit-exact parity checks.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include <omp.h>

#include "metal_align_backend.hpp"
#include "IncludeDefine.h"
#include "Parameters.h"
#include "Genome.h"
#include "SequenceFuns.h"
#undef uint

static char rc_base(char c) {
    switch (c) { case 'A': return 'T'; case 'C': return 'G'; case 'G': return 'C'; case 'T': return 'A'; default: return 'N'; }
}

int main(int argc, char** argv) {
    std::string work_dir = (argc > 1) ? argv[1] : "/Volumes/nvme2t/project/gpubio/mac_metal/build/chr22_sim_bench";
    std::string star_bin = (argc > 2) ? argv[2] : "/Volumes/nvme2t/project/gpubio/mac_metal/build/STAR_vanilla_2.7.11b";
    uint32_t genome_mb   = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 32;
    uint32_t num_pairs   = (argc > 4) ? static_cast<uint32_t>(std::atoi(argv[4])) : 100000;

    std::string idx_dir = work_dir + "/idx_" + std::to_string(genome_mb) + "mb";
    std::string fa_path = work_dir + "/ref_" + std::to_string(genome_mb) + "mb.fa";
    std::system(("mkdir -p " + idx_dir).c_str());

    const size_t g_len = size_t(genome_mb) * 1000000ULL;
    std::string genome(g_len, 'A');
    std::mt19937_64 rng(42);
    const char bases[4] = {'A', 'C', 'G', 'T'};
    for (size_t i = 0; i < g_len; ++i) genome[i] = bases[rng() & 3ULL];

    std::ifstream check_sa(idx_dir + "/SA");
    if (!check_sa.good()) {
        std::printf("Generating %u MB reference genome & building STAR 2.7.11b index...\n", genome_mb);
        {
            std::ofstream fa(fa_path);
            fa << ">chr22_sim\n";
            for (size_t pos = 0; pos < g_len; pos += 80) {
                fa.write(&genome[pos], std::min<size_t>(80, g_len - pos));
                fa << "\n";
            }
        }
        std::system("rm -rf /tmp/star_chr22_bench_tmp");
        std::string cmd = star_bin + " --runMode genomeGenerate --runThreadN 10 --outTmpDir /tmp/star_chr22_bench_tmp"
                        + " --genomeDir " + idx_dir + " --genomeFastaFiles " + fa_path
                        + " --genomeSAindexNbases 12 --genomeSAsparseD 1 > " + work_dir + "/build_idx.log 2>&1";
        if (std::system(cmd.c_str()) != 0) {
            std::fprintf(stderr, "Failed to build %u MB STAR index!\n", genome_mb);
            return 1;
        }
    }

    std::printf("Synthesizing %u PE150 read pairs (spliced + SNV + normal) across %u MB genome...\n", num_pairs, genome_mb);
    std::vector<uint8_t> seq_vec;
    std::vector<uint32_t> off_vec(num_pairs), len_vec(num_pairs);
    seq_vec.reserve(size_t(num_pairs) * 301);

    std::vector<uint8_t> enc_buf(301), tmp_r2(150);
    for (uint32_t i = 0; i < num_pairs; ++i) {
        size_t p1 = 1000 + (rng() % (g_len - 20000));
        std::string r1, r2_fwd;
        if (i % 3 == 0) {
            r1 = genome.substr(p1, 85) + genome.substr(p1 + 4500, 65);
            r2_fwd = genome.substr(p1 + 4620, 150);
        } else {
            r1 = genome.substr(p1, 150);
            r2_fwd = genome.substr(p1 + 130, 150);
            if (i % 5 == 0) r1[75] = bases[(rng() & 3ULL)];
        }
        std::string r2(150, 'N');
        for (int k = 0; k < 150; ++k) r2[k] = rc_base(r2_fwd[149 - k]);

        convertNucleotidesToNumbers(r1.data(), reinterpret_cast<char*>(enc_buf.data()), 150);
        enc_buf[150] = MARK_FRAG_SPACER_BASE;
        convertNucleotidesToNumbers(r2.data(), reinterpret_cast<char*>(tmp_r2.data()), 150);
        complementSeqNumbers(reinterpret_cast<char*>(tmp_r2.data()), reinterpret_cast<char*>(enc_buf.data() + 151), 150);
        for (size_t k = 0; k < 75; ++k) std::swap(enc_buf[300 - k], enc_buf[151 + k]);

        off_vec[i] = static_cast<uint32_t>(seq_vec.size());
        len_vec[i] = 301;
        seq_vec.insert(seq_vec.end(), enc_buf.begin(), enc_buf.end());
    }

    // Load STAR index
    std::string dummy_fq = work_dir + "/dummy.fq";
    { std::ofstream df(dummy_fq); df << "@r\nACGT\n+\nIIII\n"; }
    std::system("rm -rf /tmp/star_bench_load_tmp");
    std::vector<std::string> args = {
        "STAR", "--genomeDir", idx_dir, "--readFilesIn", dummy_fq,
        "--outFileNamePrefix", work_dir + "/load_", "--outTmpDir", "/tmp/star_bench_load_tmp",
        "--outSAMtype", "None"
    };
    std::vector<char*> argv_p;
    for (auto& s : args) argv_p.push_back(&s[0]);

    Parameters P;
    P.inputParameters(static_cast<int>(argv_p.size()), argv_p.data());
    Genome mapGen(P, P.pGe);
    mapGen.genomeLoad();
    std::system("rm -rf /tmp/star_bench_load_tmp");

    const size_t kGuardL = 200;
    size_t g1_bytes = 0, sa_bytes = 0, sai_bytes = 0;
    auto* g1_al  = static_cast<uint8_t*>(gpubio::alloc_mac_page_aligned(mapGen.nGenome + 2 * kGuardL, g1_bytes));
    auto* sa_al  = static_cast<uint8_t*>(gpubio::alloc_mac_page_aligned(mapGen.SA.lengthByte, sa_bytes));
    auto* sai_al = static_cast<uint8_t*>(gpubio::alloc_mac_page_aligned(mapGen.SAi.lengthByte, sai_bytes));
    std::memcpy(g1_al, mapGen.G1, mapGen.nGenome + 2 * kGuardL);
    std::memcpy(sa_al, mapGen.SA.charArray, mapGen.SA.lengthByte);
    std::memcpy(sai_al, mapGen.SAi.charArray, mapGen.SAi.lengthByte);

    std::vector<uint64_t> sai_starts(P.pGe.gSAindexNbases + 1);
    for (size_t i = 0; i <= P.pGe.gSAindexNbases; ++i) sai_starts[i] = mapGen.genomeSAindexStart[i];

    gpubio::HostIndexBuffers host_idx{};
    host_idx.meta.n_genome               = mapGen.nGenome;
    host_idx.meta.n_sa                   = mapGen.nSA;
    host_idx.meta.n_sai                  = mapGen.nSAi;
    host_idx.meta.g_pad_offset           = kGuardL;
    host_idx.meta.g_strand_mask          = mapGen.GstrandMask;
    host_idx.meta.sai_mark_n_mask        = mapGen.SAiMarkNmask;
    host_idx.meta.sai_mark_n_mask_c      = mapGen.SAiMarkNmaskC;
    host_idx.meta.sai_mark_absent_mask_c = mapGen.SAiMarkAbsentMaskC;
    host_idx.meta.g_strand_bit           = mapGen.GstrandBit;
    host_idx.meta.sa_word_bits           = mapGen.SA.wordLength;
    host_idx.meta.sai_word_bits          = mapGen.SAi.wordLength;
    host_idx.meta.sa_index_n_bases       = P.pGe.gSAindexNbases;
    host_idx.meta.sa_sparse_d            = P.pGe.gSAsparseD;
    host_idx.meta.shard_shift            = 35;
    host_idx.meta.shard_mask             = (1ULL << 35) - 1ULL;

    host_idx.g1_aligned = g1_al; host_idx.g1_aligned_bytes = g1_bytes;
    host_idx.sa_aligned = sa_al; host_idx.sa_aligned_bytes = sa_bytes;
    host_idx.sai_aligned = sai_al; host_idx.sai_aligned_bytes = sai_bytes;
    host_idx.sai_start_table = sai_starts.data(); host_idx.sai_start_count = sai_starts.size();

    std::printf("\n=== Loaded DRAM-Scale Index ===\n");
    std::printf("Genome: %.2f MiB | SA: %.2f MiB | SAi: %.2f MiB (Total: %.2f MiB >> 28 MiB M1 Max SLC)\n",
                g1_bytes / 1048576.0, sa_bytes / 1048576.0, sai_bytes / 1048576.0,
                (g1_bytes + sa_bytes + sai_bytes) / 1048576.0);

    gpubio::ops::SeedSearchParams params{10, 12, 5, 50, 1.0f, 0, 10000, 64};

    // Allocate 16KB page-aligned UMA input & output buffers for zero-copy evaluation
    size_t seq_al_bytes = 0, off_al_bytes = 0, len_al_bytes = 0, pieces_al_bytes = 0, sum_al_bytes = 0;
    auto* seq_al = static_cast<uint8_t*>(gpubio::alloc_mac_page_aligned(seq_vec.size(), seq_al_bytes));
    auto* off_al = static_cast<uint32_t*>(gpubio::alloc_mac_page_aligned(num_pairs * sizeof(uint32_t), off_al_bytes));
    auto* len_al = static_cast<uint32_t*>(gpubio::alloc_mac_page_aligned(num_pairs * sizeof(uint32_t), len_al_bytes));
    std::memcpy(seq_al, seq_vec.data(), seq_vec.size());
    std::memcpy(off_al, off_vec.data(), num_pairs * sizeof(uint32_t));
    std::memcpy(len_al, len_vec.data(), num_pairs * sizeof(uint32_t));

    auto* pieces_ref = static_cast<gpubio::ops::SeedPiece*>(
        gpubio::alloc_mac_page_aligned(size_t(num_pairs) * params.max_seeds_per_read * sizeof(gpubio::ops::SeedPiece), pieces_al_bytes));
    auto* sum_ref = static_cast<gpubio::ops::ReadSeedSummary*>(
        gpubio::alloc_mac_page_aligned(size_t(num_pairs) * sizeof(gpubio::ops::ReadSeedSummary), sum_al_bytes));

    auto* pieces_out = static_cast<gpubio::ops::SeedPiece*>(
        gpubio::alloc_mac_page_aligned(size_t(num_pairs) * params.max_seeds_per_read * sizeof(gpubio::ops::SeedPiece), pieces_al_bytes));
    auto* sum_out = static_cast<gpubio::ops::ReadSeedSummary*>(
        gpubio::alloc_mac_page_aligned(size_t(num_pairs) * sizeof(gpubio::ops::ReadSeedSummary), sum_al_bytes));

    gpubio::ops::ShardedArrayView sa_v{}, sai_v{};
    for (uint32_t s = 0; s < gpubio::ops::kMaxShards; ++s) {
        sa_v.shards[s]  = reinterpret_cast<const uint64_t*>(sa_al);
        sai_v.shards[s] = reinterpret_cast<const uint64_t*>(sai_al);
    }

    auto run_cpu_omp = [&](int nthreads, bool vec64, gpubio::ops::SeedPiece* p_dst, gpubio::ops::ReadSeedSummary* s_dst) {
        omp_set_num_threads(nthreads);
        auto c0 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(dynamic, 64)
        for (uint32_t r = 0; r < num_pairs; ++r) {
            gpubio::ops::ReadSeedSummary s{};
            gpubio::ops::map_one_read_seeds_op(
                host_idx.meta, params, g1_al, sa_v, sai_v, sai_starts.data(),
                seq_al, off_al[r], len_al[r],
                p_dst + size_t(r) * params.max_seeds_per_read, s, vec64);
            s_dst[r] = s;
        }
        auto c1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(c1 - c0).count();
    };

    double cpu_1t_scalar_ms  = run_cpu_omp(1,  false, pieces_ref, sum_ref); // Ground truth reference!
    double cpu_10t_scalar_ms = run_cpu_omp(10, false, pieces_out, sum_out);
    double cpu_10t_vec64_ms  = run_cpu_omp(10, true,  pieces_out, sum_out);

    std::printf("\n=== CPU Baselines (%u PE150 pairs = %u mates) ===\n", num_pairs, num_pairs * 2);
    std::printf("CPU  1-Thread  (Scalar v1):      %8.2f ms (%6.2f K pairs/s)\n", cpu_1t_scalar_ms,  num_pairs / cpu_1t_scalar_ms);
    std::printf("CPU 10-Thread  (Scalar v1):      %8.2f ms (%6.2f K pairs/s) | %.2fx vs 1T\n",
                cpu_10t_scalar_ms, num_pairs / cpu_10t_scalar_ms, cpu_1t_scalar_ms / cpu_10t_scalar_ms);
    std::printf("CPU 10-Thread  (Vec64 XOR+ctz):  %8.2f ms (%6.2f K pairs/s) | %.2fx vs 10T Scalar\n",
                cpu_10t_vec64_ms, num_pairs / cpu_10t_vec64_ms, cpu_10t_scalar_ms / cpu_10t_vec64_ms);

    gpubio::MetalAlignBackend backend;
    backend.load_index_zero_copy(host_idx);

    struct AblationCase {
        const char* name;
        bool zc_io;
        gpubio::MetalOptConfig cfg;
    };
    AblationCase cases[] = {
        {"B0: Copy-IO + Sharded View + Scalar",       false, {false, false, false, false}},
        {"B1A: + Zero-Copy Pinned Cache + 24B Seed",  true,  {false, false, false, false}},
        {"B1C: + Direct Single-Buffer (0 Spill)",     true,  {true,  false, false, false}},
        {"B2A: + 64-Bit XOR+ctz Vec Sequence Cmp",    true,  {true,  true,  false, false}},
        {"B1B: [Ablation] + 20KiB Threadgroup SRAM",  true,  {true,  true,  true,  false}},
        {"B2C: [Ablation] + 12-Mer Radix Perm",       true,  {true,  true,  false, true }}
    };

    std::printf("\n=== Metal GPU Multi-Branch Ablation Study (vs 10T CPU Scalar = %.2f ms) ===\n", cpu_10t_scalar_ms);
    for (const auto& ac : cases) {
        backend.set_opt_config(ac.cfg);
        gpubio::ReadBatchView batch{
            num_pairs, seq_al, seq_vec.size(), off_al, len_al,
            ac.zc_io ? seq_al_bytes : 0,
            ac.zc_io ? off_al_bytes : 0,
            ac.zc_io ? len_al_bytes : 0
        };
        gpubio::SeedBatchOutput out{
            pieces_out, sum_out,
            ac.zc_io ? pieces_al_bytes : 0,
            ac.zc_io ? sum_al_bytes : 0,
            0.0, 0.0, false
        };

        // Warmup
        backend.search_seeds_batch(batch, params, out, false);

        double best_wall = 1e9, best_gpu = 1e9, best_sort = 0.0;
        for (int it = 0; it < 4; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            backend.search_seeds_batch(batch, params, out, false);
            auto t1 = std::chrono::steady_clock::now();
            double w = std::chrono::duration<double, std::milli>(t1 - t0).count();
            if (w < best_wall) {
                best_wall = w;
                best_gpu  = out.last_gpu_ms;
                best_sort = out.last_sort_ms;
            }
        }

        // Bit-exact verification against CPU 1T Scalar reference!
        uint64_t mm = 0;
        for (uint32_t r = 0; r < num_pairs; ++r) {
            if (sum_out[r].n_p != sum_ref[r].n_p || sum_out[r].n_a != sum_ref[r].n_a) { ++mm; continue; }
            for (uint32_t p = 0; p < sum_out[r].n_p; ++p) {
                const auto& a = pieces_out[size_t(r) * params.max_seeds_per_read + p];
                const auto& b = pieces_ref[size_t(r) * params.max_seeds_per_read + p];
                if (a.sa_start != b.sa_start ||
                    a.nrep_flags != b.nrep_flags || a.r_start != b.r_start || a.length != b.length) {
                    ++mm;
                }
            }
        }
        std::printf("%-41s | Kernel: %6.2f ms (%5.2fx) | E2E: %6.2f ms (%5.2fx, sort=%.2fms) | Mismatches: %llu\n",
                    ac.name,
                    best_gpu,  cpu_10t_scalar_ms / best_gpu,
                    best_wall, cpu_10t_scalar_ms / best_wall,
                    best_sort, (unsigned long long)mm);
        if (mm != 0) return 2;
    }

    std::free(g1_al); std::free(sa_al); std::free(sai_al);
    std::free(seq_al); std::free(off_al); std::free(len_al);
    std::free(pieces_ref); std::free(sum_ref);
    std::free(pieces_out); std::free(sum_out);
    return 0;
}
