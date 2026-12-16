#pragma once

#include <cstddef>
#include <cstdint>
#include "star_mmp_ops_gpu.cuh"

namespace gpubio {
namespace cuda_hip {

enum class Status {
    Ok = 0,
    FallbackToCpu = 1,
    InvalidArgument = 2,
    DeviceError = 3
};

enum class ExecTier {
    Auto = 0,
    FullResident = 1,      // Tier 1: G + SA + SAi fully resident in VRAM
    HybridPagedSA = 2,     // Tier 2A: G + SAi in VRAM + budgeted SA prefix in VRAM + pinned zero-copy host tail
    ZeroCopyMappedSA = 3   // Tier 2B: G + SAi in VRAM + 100% SA in pinned host-mapped memory (zero SA VRAM)
};

struct DeviceCaps {
    bool available = false;
    bool is_hip = false;
    char name[128] = {};
    int compute_major = 0;
    int compute_minor = 0;
    int multiprocessor_count = 0;
    int warp_size = 32;
    size_t total_vram_bytes = 0;
    size_t free_vram_bytes = 0;
};

struct BackendConfig {
    ExecTier tier = ExecTier::Auto;
    size_t vram_budget_bytes = 0;     // 0 = auto; set >0 to cap VRAM and exercise Tier 2 on 32GB+ GPUs
    uint32_t block_size_mmp = 128;
    uint32_t block_size_cert = 256;
    bool use_vec64_compare = true;
    bool use_radix_perm = false;
    bool enable_tier2_certify = true;
    bool compact_d2h_pieces = false;  // When true, compact active seeds into compact_pieces/compact_offsets over PCIe
    bool skip_certified_d2h = false;  // When compact_d2h_pieces=true, also skip D2H of pieces for fast_ok!=0 reads
};

struct HostIndexBuffers {
    ops::IndexMeta meta{};
    const uint8_t* g1_base = nullptr;
    size_t g1_bytes = 0;
    const uint8_t* sa_base = nullptr;
    size_t sa_bytes = 0;
    const uint8_t* sai_base = nullptr;
    size_t sai_bytes = 0;
    const uint64_t* sai_start_table = nullptr;
    size_t sai_start_count = 0;
    const ops::SjdbEntry* sjdb_table = nullptr;
    size_t sjdb_count = 0;
};

struct ReadBatchView {
    uint32_t num_reads = 0;
    const uint8_t* seq_flat = nullptr;
    size_t seq_flat_bytes = 0;
    const uint32_t* read_offsets = nullptr;
    const uint32_t* read_lengths = nullptr;
    uint32_t num_primary_reads = 0;
    const uint32_t* merged_parents = nullptr;
    uint32_t merged_query_offset = 0;
    const uint32_t* read_perm = nullptr;
    bool host_pinned = false;
};

struct SeedBatchOutput {
    ops::SeedPiece* pieces_flat = nullptr;
    ops::ReadSeedSummary* summaries = nullptr;
    ops::SeedPiece* compact_pieces = nullptr;
    uint32_t* compact_offsets = nullptr;
    ops::FastMultimapLocus* mm_loci = nullptr;
    uint32_t mm_loci_cap = 0;
    uint64_t* pre_sa = nullptr;
    uint32_t* pre_sa_offsets = nullptr;
    uint32_t pre_sa_cap = 0;
    bool host_pinned = false;
    double last_h2d_ms = 0.0;
    double last_kernel_ms = 0.0;
    double last_d2h_ms = 0.0;
    double last_total_gpu_ms = 0.0;
    double last_sort_ms = 0.0;
    uint32_t last_active_merged = 0;
    uint32_t last_compact_seeds = 0;
    uint32_t last_mm_loci = 0;
    uint32_t last_pre_sa = 0;
    bool used_gpu = false;
};

static constexpr uint32_t kMaxPreSaPerSlot = 2U << 20; // 2M uint64_t = 16 MiB per slot (s143: 3x headroom over ~600K actual, saves 384 MiB alloc)

struct IndexLoadStats {
    ExecTier active_tier = ExecTier::FullResident;
    size_t vram_used_bytes = 0;
    size_t sa_vram_bytes = 0;
    size_t sa_host_mapped_bytes = 0;
    double load_ms = 0.0;
};

class CudaHipAlignBackend {
public:
    static constexpr uint32_t kAsyncSlots = 4;

    CudaHipAlignBackend();
    ~CudaHipAlignBackend();

    DeviceCaps query_caps() const;
    bool is_gpu_ready() const;

    void set_config(const BackendConfig& cfg);
    BackendConfig get_config() const;
    IndexLoadStats get_index_stats() const;

    Status load_index(const HostIndexBuffers& index);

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

void* alloc_pinned_host(size_t bytes);
void  free_pinned_host(void* ptr);
bool  register_host_memory(void* ptr, size_t bytes);
void  unregister_host_memory(void* ptr);

} // namespace cuda_hip
} // namespace gpubio
