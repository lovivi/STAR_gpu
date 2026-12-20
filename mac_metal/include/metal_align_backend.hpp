#pragma once

#include <cstddef>
#include <cstdint>
#include "star_mmp_ops.hpp"

namespace gpubio {

enum class Status {
    Ok = 0,
    FallbackToCpu = 1,
    InvalidArgument = 2,
    DeviceError = 3
};

struct DeviceCaps {
    bool available = false;
    bool is_unified_memory = false;
    size_t total_memory_bytes = 0;
    size_t recommended_working_set_bytes = 0;
    size_t max_single_buffer_bytes = 0;
    uint32_t max_threads_per_threadgroup = 0;
};

struct MetalOptConfig {
    bool use_singlebuf_direct = true;  // Branch 1C: Direct single-buffer SA/SAi view (0 ShardedArrayView spill, 100% occupancy)
    bool use_vec64_compare    = true;  // Branch 2A: 64-bit aligned funnel XOR+ctz sequence compare (8 bp/step)
    bool use_tg_sram          = false; // Branch 1B (ablation): 20 KiB threadgroup SRAM staging (trades occupancy for SRAM)
    bool use_radix_sort       = false; // Branch 2C (ablation): 12-mer prefix radix schedule
};

struct HostIndexBuffers {
    ops::IndexMeta meta{};
    const uint8_t* g1_aligned = nullptr;       // 16KB page-aligned G1 (includes L=200 guard prefix/suffix)
    size_t g1_aligned_bytes = 0;
    const uint8_t* sa_aligned = nullptr;       // 16KB page-aligned SA
    size_t sa_aligned_bytes = 0;
    const uint8_t* sai_aligned = nullptr;      // 16KB page-aligned SAi
    size_t sai_aligned_bytes = 0;
    const uint64_t* sai_start_table = nullptr; // genomeSAindexStart[0 .. gSAindexNbases]
    size_t sai_start_count = 0;
    const ops::SjdbEntry* sjdb_table = nullptr; // optional sjdb descriptors [0 .. sjdb_n - 1]
    size_t sjdb_count = 0;
};

struct ReadBatchView {
    uint32_t num_reads = 0;
    const uint8_t* seq_flat = nullptr;
    size_t seq_flat_bytes = 0;
    const uint32_t* read_offsets = nullptr;
    const uint32_t* read_lengths = nullptr;
    size_t seq_aligned_bytes = 0;
    size_t offsets_aligned_bytes = 0;
    size_t lengths_aligned_bytes = 0;
    uint32_t num_primary_reads = 0;            // if >0 and merged queries present, [0..num_primary_reads) run in Pass 1/2
    const uint32_t* merged_parents = nullptr;  // packed (parent_r | (mLen << 16) | (can_skip << 31))
    size_t parents_aligned_bytes = 0;
    uint32_t merged_query_offset = 0;          // start index of merged queries (defaults to num_primary_reads if 0)
    const uint32_t* read_perm = nullptr;       // optional 16KB-aligned 12-mer prefix permutation for Encoder 1 SIMD coalescing
    size_t perm_aligned_bytes = 0;
};

struct SeedBatchOutput {
    ops::SeedPiece* pieces_flat = nullptr;       // size = num_reads * params.max_seeds_per_read
    ops::ReadSeedSummary* summaries = nullptr;   // size = num_reads
    size_t pieces_aligned_bytes = 0;             // non-zero when pieces_flat is 16KB page-aligned UMA memory
    size_t summaries_aligned_bytes = 0;          // non-zero when summaries is 16KB page-aligned UMA memory
    double last_gpu_ms = 0.0;
    double last_sort_ms = 0.0;
    bool used_metal_gpu = false;
};

class MetalAlignBackend {
public:
    static constexpr size_t kMacPageSize = 16384; // Apple Silicon 16 KB page boundary
    static constexpr uint32_t kAsyncSlots = 12;   // 12-slot deep async ring: absorbs first-half/second-half GPU-CPU rate skew (~500 ms gpuWait eliminated!)

    static void warmup_async();

    MetalAlignBackend();
    ~MetalAlignBackend();

    DeviceCaps query_caps() const;
    bool is_gpu_ready() const;

    void set_opt_config(const MetalOptConfig& cfg);
    MetalOptConfig get_opt_config() const;

    Status load_index_zero_copy(const HostIndexBuffers& index);
    void prewire_slot_buffers(uint32_t slot_id, uint32_t merged_cap,
                              const void* const* nocopy_ptrs, const size_t* nocopy_bytes, size_t count);
    void prewire_uat_async();
    void wait_prewire_uat();

    Status search_seeds_batch(const ReadBatchView& batch,
                              const ops::SeedSearchParams& params,
                              SeedBatchOutput& out,
                              bool allow_cpu_fallback = true);

    Status submit_seeds_batch_async(uint32_t slot_id,
                                    const ReadBatchView& batch,
                                    const ops::SeedSearchParams& params,
                                    SeedBatchOutput& out);

    Status wait_async_slot(uint32_t slot_id, SeedBatchOutput& out);

    void release();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

void* alloc_mac_page_aligned(size_t raw_bytes, size_t& out_aligned_bytes);
void* alloc_mac_page_aligned_nozero(size_t raw_bytes, size_t& out_aligned_bytes);

} // namespace gpubio
