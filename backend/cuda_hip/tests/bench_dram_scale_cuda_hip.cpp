// DRAM-Scale Throughput, 4-Slot Async Overlap, Compact D2H & Tier 1/2 Memory-Adaptive Benchmark
// Evaluates Linux multi-thread CPU vs CUDA/HIP GPU across FullResident, Compact D2H,
// HybridPagedSA, and ZeroCopyMappedSA with 100% 0-DIFF parity checks.

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "cuda_hip_align_backend.hpp"
#include "IncludeDefine.h"
#include "Parameters.h"
#include "Genome.h"
#include "SequenceFuns.h"
#undef uint

static char rc_base(char c) {
    switch (c) { case 'A': return 'T'; case 'C': return 'G'; case 'G': return 'C'; case 'T': return 'A'; default: return 'N'; }
}

int main(int argc, char** argv) {
    std::string work_dir = (argc > 1) ? argv[1] : "/tmp/gpubio_run/dram_bench";
    std::string star_bin = (argc > 2) ? argv[2] : "/tmp/gpubio_run/STAR_cpu";
    uint32_t genome_mb   = (argc > 3) ? static_cast<uint32_t>(std::atoi(argv[3])) : 32;
    uint32_t num_pairs   = (argc > 4) ? static_cast<uint32_t>(std::atoi(argv[4])) : 500000;

    std::string idx_dir = work_dir + "/idx_" + std::to_string(genome_mb) + "mb";
    std::string fa_path = work_dir + "/ref_" + std::to_string(genome_mb) + "mb.fa";
    (void)std::system(("mkdir -p " + idx_dir).c_str());

    const size_t g_len = size_t(genome_mb) * 1000000ULL;
    std::string genome(g_len, 'A');
    std::mt19937_64 rng(42);
    const char bases[4] = {'A', 'C', 'G', 'T'};
    for (size_t i = 0; i < g_len; ++i) genome[i] = bases[rng() & 3ULL];

    std::ifstream check_sa(idx_dir + "/SA");
    if (!check_sa.good()) {
        std::printf("Generating %u MB genome & building STAR 2.7.11b index...\n", genome_mb);
        {
            std::ofstream fa(fa_path);
            fa << ">chr22_sim\n";
            for (size_t pos = 0; pos < g_len; pos += 80) {
                fa.write(&genome[pos], std::min<size_t>(80, g_len - pos));
                fa << "\n";
            }
        }
        (void)std::system("rm -rf /tmp/gpubio_run/star_dram_idx_tmp");
        std::string cmd = star_bin + " --runMode genomeGenerate --runThreadN 32 --outTmpDir /tmp/gpubio_run/star_dram_idx_tmp"
                        + " --genomeDir " + idx_dir + " --genomeFastaFiles " + fa_path
                        + " --genomeSAindexNbases 12 --genomeSAsparseD 1 > " + work_dir + "/build_idx.log 2>&1";
        if (std::system(cmd.c_str()) != 0) {
            std::fprintf(stderr, "Failed to build %u MB STAR index!\n", genome_mb);
            return 1;
        }
    }

    std::printf("Synthesizing %u PE150 pairs (%u mates) across %u MB genome...\n", num_pairs, num_pairs * 2, genome_mb);
    size_t total_seq_bytes = size_t(num_pairs) * 301ULL;
    auto* seq_pin = static_cast<uint8_t*>(gpubio::cuda_hip::alloc_pinned_host(total_seq_bytes + 64));
    auto* off_pin = static_cast<uint32_t*>(gpubio::cuda_hip::alloc_pinned_host(size_t(num_pairs) * sizeof(uint32_t)));
    auto* len_pin = static_cast<uint32_t*>(gpubio::cuda_hip::alloc_pinned_host(size_t(num_pairs) * sizeof(uint32_t)));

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

        uint32_t off = i * 301U;
        off_pin[i] = off;
        len_pin[i] = (150U << 16U) | 301U;
        std::memcpy(seq_pin + off, enc_buf.data(), 301);
    }
    std::memset(seq_pin + total_seq_bytes, 0, 64);

    std::string dummy_fq = work_dir + "/dummy.fq";
    { std::ofstream df(dummy_fq); df << "@r\nACGT\n+\nIIII\n"; }
    (void)std::system("rm -rf /tmp/gpubio_run/star_bench_load_tmp");
    std::vector<std::string> args = {
        "STAR", "--genomeDir", idx_dir, "--readFilesIn", dummy_fq,
        "--outFileNamePrefix", work_dir + "/load_", "--outTmpDir", "/tmp/gpubio_run/star_bench_load_tmp",
        "--outSAMtype", "None"
    };
    std::vector<char*> argv_p;
    for (auto& s : args) argv_p.push_back(&s[0]);

    Parameters P;
    P.inputParameters(static_cast<int>(argv_p.size()), argv_p.data());
    Genome mapGen(P, P.pGe);
    mapGen.genomeLoad();
    (void)std::system("rm -rf /tmp/gpubio_run/star_bench_load_tmp");

    const size_t kGuardL = 200;
    std::vector<uint64_t> sai_starts(P.pGe.gSAindexNbases + 1);
    for (size_t i = 0; i <= P.pGe.gSAindexNbases; ++i) sai_starts[i] = mapGen.genomeSAindexStart[i];

    gpubio::cuda_hip::HostIndexBuffers host_idx{};
    host_idx.meta.n_genome               = mapGen.nGenome;
    host_idx.meta.n_sa                   = mapGen.nSA;
    host_idx.meta.n_sai                  = mapGen.nSAi;
    host_idx.meta.sj_g_start             = mapGen.sjGstart;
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

    host_idx.g1_base         = reinterpret_cast<const uint8_t*>(mapGen.G1);
    host_idx.g1_bytes        = mapGen.nGenome + 2 * kGuardL;
    host_idx.sa_base         = reinterpret_cast<const uint8_t*>(mapGen.SA.charArray);
    host_idx.sa_bytes        = mapGen.SA.lengthByte;
    host_idx.sai_base        = reinterpret_cast<const uint8_t*>(mapGen.SAi.charArray);
    host_idx.sai_bytes       = mapGen.SAi.lengthByte;
    host_idx.sai_start_table = sai_starts.data();
    host_idx.sai_start_count = sai_starts.size();

    gpubio::ops::SeedSearchParams params{10, 12, 5, 50, 1.0f, 0, 10000, 64};

    std::printf("\n=== Loaded Index: G1=%.2f MiB | SA=%.2f MiB | SAi=%.2f MiB (Total=%.2f MiB) ===\n",
                host_idx.g1_bytes / 1048576.0, host_idx.sa_bytes / 1048576.0, host_idx.sai_bytes / 1048576.0,
                (host_idx.g1_bytes + host_idx.sa_bytes + host_idx.sai_bytes) / 1048576.0);

    size_t pieces_bytes = size_t(num_pairs) * params.max_seeds_per_read * sizeof(gpubio::ops::SeedPiece);
    size_t sum_bytes    = size_t(num_pairs) * sizeof(gpubio::ops::ReadSeedSummary);
    auto* pieces_ref = static_cast<gpubio::ops::SeedPiece*>(std::malloc(pieces_bytes));
    auto* sum_ref    = static_cast<gpubio::ops::ReadSeedSummary*>(std::malloc(sum_bytes));
    auto* pieces_pin = static_cast<gpubio::ops::SeedPiece*>(gpubio::cuda_hip::alloc_pinned_host(pieces_bytes));
    auto* sum_pin    = static_cast<gpubio::ops::ReadSeedSummary*>(gpubio::cuda_hip::alloc_pinned_host(sum_bytes));
    auto* coff_pin   = static_cast<uint32_t*>(gpubio::cuda_hip::alloc_pinned_host(size_t(num_pairs) * sizeof(uint32_t)));

    gpubio::ops::DirectArrayView sa_v{reinterpret_cast<const uint64_t*>(host_idx.sa_base)};
    gpubio::ops::DirectArrayView sai_v{reinterpret_cast<const uint64_t*>(host_idx.sai_base)};

    auto run_cpu = [&](int nthreads, bool vec64, gpubio::ops::SeedPiece* pd, gpubio::ops::ReadSeedSummary* sd) {
        #ifdef _OPENMP
        omp_set_num_threads(nthreads);
        #endif
        auto c0 = std::chrono::steady_clock::now();
        #pragma omp parallel for schedule(dynamic, 64)
        for (uint32_t r = 0; r < num_pairs; ++r) {
            gpubio::ops::ReadSeedSummary s{};
            gpubio::ops::map_one_read_seeds_ex_t(
                host_idx.meta, params, host_idx.g1_base, sa_v, sai_v, sai_starts.data(),
                seq_pin, off_pin[r], len_pin[r], vec64,
                pd + size_t(r) * params.max_seeds_per_read, s, true, nullptr);
            sd[r] = s;
        }
        auto c1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(c1 - c0).count();
    };

    double cpu_8t_ms  = run_cpu(8,  true, pieces_ref, sum_ref);
    double cpu_16t_ms = run_cpu(16, true, pieces_pin, sum_pin);
    double cpu_32t_ms = run_cpu(32, true, pieces_pin, sum_pin);
    std::printf("\n=== Linux CPU Baselines (%u PE150 pairs = %u mates, Vec64 + Tier-2 Certify) ===\n",
                num_pairs, num_pairs * 2);
    std::printf("CPU  8-Thread: %8.2f ms (%7.2f K pairs/s)\n", cpu_8t_ms,  num_pairs / cpu_8t_ms);
    std::printf("CPU 16-Thread: %8.2f ms (%7.2f K pairs/s)\n", cpu_16t_ms, num_pairs / cpu_16t_ms);
    std::printf("CPU 32-Thread: %8.2f ms (%7.2f K pairs/s)\n", cpu_32t_ms, num_pairs / cpu_32t_ms);

    struct BenchCase {
        const char* name;
        gpubio::cuda_hip::ExecTier tier;
        size_t vram_budget;
        bool async_4slot;
        bool compact_d2h;
        bool skip_cert_d2h;
    };
    size_t g1_sai = host_idx.g1_bytes + host_idx.sai_bytes + 1024 * 1024;
    BenchCase cases[] = {
        {"Tier 1: FullResident (1-Slot Raw D2H)",      gpubio::cuda_hip::ExecTier::FullResident,     0, false, false, false},
        {"Tier 1: FullResident (4-Slot Raw D2H)",      gpubio::cuda_hip::ExecTier::FullResident,     0, true,  false, false},
        {"Tier 1: FullResident (4-Slot Compact D2H)",  gpubio::cuda_hip::ExecTier::FullResident,     0, true,  true,  false},
        {"Tier 1: FullRes (4-Slot Compact+SkipCert)",  gpubio::cuda_hip::ExecTier::FullResident,     0, true,  true,  true },
        {"Tier 2A: HybridPagedSA (50% SA, Compact)",   gpubio::cuda_hip::ExecTier::HybridPagedSA,    g1_sai + host_idx.sa_bytes / 2, true, true, true},
        {"Tier 2A: HybridPagedSA (25% SA, Compact)",   gpubio::cuda_hip::ExecTier::HybridPagedSA,    g1_sai + host_idx.sa_bytes / 4, true, true, true},
        {"Tier 2B: ZeroCopyMappedSA (0% SA, Compact)", gpubio::cuda_hip::ExecTier::ZeroCopyMappedSA, 0, true, true, true}
    };

    const uint32_t kChunk = 32768;
    const uint32_t n_chunks = (num_pairs + kChunk - 1) / kChunk;

    std::printf("\n=== RTX 4080 SUPER 32GB CUDA/HIP Benchmark (vs 16T CPU = %.2f ms) ===\n", cpu_16t_ms);
    for (const auto& bc : cases) {
        gpubio::cuda_hip::CudaHipAlignBackend backend;
        gpubio::cuda_hip::BackendConfig cfg{};
        cfg.tier = bc.tier;
        cfg.vram_budget_bytes = bc.vram_budget;
        cfg.use_vec64_compare = true;
        cfg.enable_tier2_certify = true;
        cfg.compact_d2h_pieces = bc.compact_d2h;
        cfg.skip_certified_d2h = bc.skip_cert_d2h;
        backend.set_config(cfg);

        if (backend.load_index(host_idx) != gpubio::cuda_hip::Status::Ok) {
            std::fprintf(stderr, "load_index failed for %s\n", bc.name);
            return 1;
        }

        auto run_once = [&](double& out_h2d, double& out_kern, double& out_d2h, uint64_t& out_cseeds) -> double {
            out_h2d = out_kern = out_d2h = 0.0;
            out_cseeds = 0;
            auto t0 = std::chrono::steady_clock::now();
            if (!bc.async_4slot) {
                gpubio::cuda_hip::ReadBatchView b{};
                b.num_reads = num_pairs; b.seq_flat = seq_pin; b.seq_flat_bytes = total_seq_bytes;
                b.read_offsets = off_pin; b.read_lengths = len_pin; b.host_pinned = true;
                gpubio::cuda_hip::SeedBatchOutput o{};
                o.pieces_flat = pieces_pin; o.summaries = sum_pin;
                o.compact_pieces = pieces_pin; o.compact_offsets = coff_pin;
                o.host_pinned = true;
                backend.search_seeds_batch(b, params, o, false);
                out_h2d = o.last_h2d_ms; out_kern = o.last_kernel_ms; out_d2h = o.last_d2h_ms;
                out_cseeds = o.last_compact_seeds;
            } else {
                std::vector<gpubio::cuda_hip::SeedBatchOutput> slot_out(gpubio::cuda_hip::CudaHipAlignBackend::kAsyncSlots);
                std::vector<bool> slot_busy(gpubio::cuda_hip::CudaHipAlignBackend::kAsyncSlots, false);

                for (uint32_t c = 0; c < n_chunks; ++c) {
                    uint32_t sid = c % gpubio::cuda_hip::CudaHipAlignBackend::kAsyncSlots;
                    if (slot_busy[sid]) {
                        backend.wait_async_slot(sid, slot_out[sid]);
                        out_h2d += slot_out[sid].last_h2d_ms;
                        out_kern += slot_out[sid].last_kernel_ms;
                        out_d2h += slot_out[sid].last_d2h_ms;
                        out_cseeds += slot_out[sid].last_compact_seeds;
                        slot_busy[sid] = false;
                    }
                    uint32_t r0 = c * kChunk;
                    uint32_t rn = std::min(kChunk, num_pairs - r0);
                    uint32_t base_off = off_pin[r0];
                    size_t chunk_seq_bytes = size_t(rn) * 301ULL;

                    gpubio::cuda_hip::ReadBatchView b{};
                    b.num_reads = rn; b.seq_flat = seq_pin + base_off; b.seq_flat_bytes = chunk_seq_bytes;
                    b.read_offsets = off_pin; b.read_lengths = len_pin + r0; b.host_pinned = true;
                    slot_out[sid] = {};
                    slot_out[sid].pieces_flat     = pieces_pin + size_t(r0) * params.max_seeds_per_read;
                    slot_out[sid].compact_pieces  = pieces_pin + size_t(r0) * params.max_seeds_per_read;
                    slot_out[sid].compact_offsets = coff_pin + r0;
                    slot_out[sid].summaries       = sum_pin + r0;
                    slot_out[sid].host_pinned     = true;
                    backend.submit_seeds_batch_async(sid, b, params, slot_out[sid]);
                    slot_busy[sid] = true;
                }
                for (uint32_t sid = 0; sid < gpubio::cuda_hip::CudaHipAlignBackend::kAsyncSlots; ++sid) {
                    if (slot_busy[sid]) {
                        backend.wait_async_slot(sid, slot_out[sid]);
                        out_h2d += slot_out[sid].last_h2d_ms;
                        out_kern += slot_out[sid].last_kernel_ms;
                        out_d2h += slot_out[sid].last_d2h_ms;
                        out_cseeds += slot_out[sid].last_compact_seeds;
                    }
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        double h2d = 0, kern = 0, d2h = 0;
        uint64_t cseeds = 0;
        run_once(h2d, kern, d2h, cseeds);
        double best_wall = 1e9, best_h2d = 0, best_kern = 0, best_d2h = 0;
        uint64_t best_cseeds = 0;
        for (int it = 0; it < 3; ++it) {
            double w = run_once(h2d, kern, d2h, cseeds);
            if (w < best_wall) { best_wall = w; best_h2d = h2d; best_kern = kern; best_d2h = d2h; best_cseeds = cseeds; }
        }

        uint64_t mm = 0;
        for (uint32_t r = 0; r < num_pairs; ++r) {
            if (sum_pin[r].n_p != sum_ref[r].n_p || sum_pin[r].n_a != sum_ref[r].n_a ||
                sum_pin[r].fast_ok != sum_ref[r].fast_ok || sum_pin[r].fast_g_left != sum_ref[r].fast_g_left) {
                ++mm; continue;
            }
            if (bc.compact_d2h && bc.skip_cert_d2h && sum_pin[r].fast_ok != 0U) continue;
            const gpubio::ops::SeedPiece* p_got = bc.compact_d2h
                ? (pieces_pin + size_t((r / kChunk) * kChunk) * params.max_seeds_per_read + coff_pin[r])
                : (pieces_pin + size_t(r) * params.max_seeds_per_read);
            for (uint32_t p = 0; p < sum_pin[r].n_p; ++p) {
                const auto& a = p_got[p];
                const auto& b = pieces_ref[size_t(r) * params.max_seeds_per_read + p];
                if (a.sa_start != b.sa_start || a.nrep_flags != b.nrep_flags ||
                    a.r_start != b.r_start || a.length != b.length) ++mm;
            }
        }
        std::printf("%-43s | Wall:%6.2fms (%5.2fx vs 16T, %7.0f K/s) | H2D:%4.1f Kern:%6.1f D2H:%5.1f | CSeeds:%7llu | MM:%llu\n",
                    bc.name, best_wall, cpu_16t_ms / best_wall, (num_pairs / best_wall),
                    best_h2d, best_kern, best_d2h, (unsigned long long)best_cseeds, (unsigned long long)mm);
        if (mm != 0) return 2;
    }

    std::free(pieces_ref); std::free(sum_ref);
    gpubio::cuda_hip::free_pinned_host(seq_pin);
    gpubio::cuda_hip::free_pinned_host(off_pin);
    gpubio::cuda_hip::free_pinned_host(len_pin);
    gpubio::cuda_hip::free_pinned_host(pieces_pin);
    gpubio::cuda_hip::free_pinned_host(sum_pin);
    gpubio::cuda_hip::free_pinned_host(coff_pin);
    return 0;
}
