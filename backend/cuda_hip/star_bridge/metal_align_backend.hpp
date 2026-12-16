#pragma once

// =============================================================================
// Drop-in Adapter: Maps STAR's StarMetalPipeline.cpp interface cleanly onto
// gpubio::cuda_hip::CudaHipAlignBackend on Linux (CUDA / AMD HIP).
// Uses Compact+SkipCert D2H to cut PCIe D2H traffic by >30x while keeping 100%
// drop-in SeedPiece layout compatibility with StarMetalPipeline.cpp.
// Supports runtime tier selection via GPUBIO_CUDA_TIER=full|hybrid50|hybrid25|mapped
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include "../include/cuda_hip_align_backend.hpp"

namespace gpubio {

using Status = cuda_hip::Status;

struct DeviceCaps {
    bool available = false;
    bool is_unified_memory = false;
    size_t total_memory_bytes = 0;
    size_t recommended_working_set_bytes = 0;
    size_t max_single_buffer_bytes = 0;
    uint32_t max_threads_per_threadgroup = 0;
};

struct MetalOptConfig {
    bool use_singlebuf_direct = true;
    bool use_vec64_compare    = true;
    bool use_tg_sram          = false;
    bool use_radix_sort       = false;
};

struct HostIndexBuffers {
    ops::IndexMeta meta{};
    const uint8_t* g1_aligned = nullptr;
    size_t g1_aligned_bytes = 0;
    const uint8_t* sa_aligned = nullptr;
    size_t sa_aligned_bytes = 0;
    const uint8_t* sai_aligned = nullptr;
    size_t sai_aligned_bytes = 0;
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
    size_t seq_aligned_bytes = 0;
    size_t offsets_aligned_bytes = 0;
    size_t lengths_aligned_bytes = 0;
    uint32_t num_primary_reads = 0;
    const uint32_t* merged_parents = nullptr;
    size_t parents_aligned_bytes = 0;
    uint32_t merged_query_offset = 0;
    const uint32_t* read_perm = nullptr;
    size_t perm_aligned_bytes = 0;
};

struct SeedBatchOutput {
    ops::SeedPiece* pieces_flat = nullptr;
    ops::ReadSeedSummary* summaries = nullptr;
    size_t pieces_aligned_bytes = 0;
    size_t summaries_aligned_bytes = 0;
    double last_gpu_ms = 0.0;
    double last_sort_ms = 0.0;
    bool used_metal_gpu = false;
};

inline void* alloc_mac_page_aligned(size_t raw_bytes, size_t& out_aligned_bytes) {
    constexpr size_t kPage = 16384;
    size_t needed = raw_bytes + 64;
    out_aligned_bytes = ((needed + kPage - 1) / kPage) * kPage;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kPage, out_aligned_bytes) != 0) return nullptr;
    std::memset(ptr, 0, out_aligned_bytes);
    return ptr;
}

inline void* alloc_mac_page_aligned_nozero(size_t raw_bytes, size_t& out_aligned_bytes) {
    constexpr size_t kPage = 16384;
    size_t needed = raw_bytes + 64;
    out_aligned_bytes = ((needed + kPage - 1) / kPage) * kPage;
    void* ptr = nullptr;
    if (posix_memalign(&ptr, kPage, out_aligned_bytes) != 0) return nullptr;
    if (out_aligned_bytes >= 128) {
        std::memset(static_cast<char*>(ptr) + out_aligned_bytes - 128, 0, 128);
    }
    return ptr;
}

class MetalAlignBackend {
public:
    static constexpr size_t kMacPageSize = 4096; // Linux x86_64 4KB page -> avoids useless 376MB SA/SAi host copy!
    static constexpr uint32_t kAsyncSlots = cuda_hip::CudaHipAlignBackend::kAsyncSlots;

    // Strike 168B-v2: Pre-allocated contiguous pinned host slab per async slot (overlapped with load_index!)
    struct PreallocSlotBuffers {
        void* slab = nullptr;
        size_t slab_bytes = 0;
        bool is_registered = false;
        uint8_t* seq_flat = nullptr;               size_t seq_al_bytes = 0;
        uint32_t* read_offsets = nullptr;          size_t off_al_bytes = 0;
        uint32_t* read_lengths = nullptr;          size_t len_al_bytes = 0;
        uint32_t* merged_parents = nullptr;        size_t parents_al_bytes = 0;
        uint32_t* read_perm = nullptr;             size_t perm_al_bytes = 0;
        ops::SeedPiece* pieces_flat = nullptr;     size_t pieces_al_bytes = 0;
        ops::ReadSeedSummary* summaries = nullptr; size_t sum_al_bytes = 0;
    };

    const PreallocSlotBuffers* get_prealloc_slot(uint32_t slot_id) const {
        return (slot_id < kAsyncSlots && prealloc_slots_[slot_id].slab != nullptr) ? &prealloc_slots_[slot_id] : nullptr;
    }

    static void warmup_async() {
        static bool started = false;
        if (!started) {
            started = true;
            std::thread([]() {
                cuda_hip::CudaHipAlignBackend probe;
                (void)probe.query_caps();
            }).detach();
        }
    }

    void prewire_uat_async() {}
    void wait_prewire_uat() {}

    MetalAlignBackend() = default;
    ~MetalAlignBackend() { release(); }

    DeviceCaps query_caps() const {
        auto c = inner_.query_caps();
        DeviceCaps out{};
        out.available = c.available;
        out.is_unified_memory = false;
        out.total_memory_bytes = c.total_vram_bytes;
        out.recommended_working_set_bytes = c.free_vram_bytes;
        out.max_single_buffer_bytes = (64ULL << 30);
        out.max_threads_per_threadgroup = 1024;
        return out;
    }

    bool is_gpu_ready() const { return inner_.is_gpu_ready(); }

    void set_opt_config(const MetalOptConfig& cfg) {
        opt_ = cfg;
        auto bc = inner_.get_config();
        bc.use_vec64_compare = cfg.use_vec64_compare;
        bc.use_radix_perm    = cfg.use_radix_sort;
        inner_.set_config(bc);
    }
    MetalOptConfig get_opt_config() const { return opt_; }

    Status load_index_zero_copy(const HostIndexBuffers& index) {
        auto bc = inner_.get_config();
        bc.tier = cuda_hip::ExecTier::Auto;
        bc.vram_budget_bytes = 0;
        bc.compact_d2h_pieces = false; // With in-place gpuHostRegister, Raw D2H overlaps at 25 GB/s with zero CPU scatter!
        bc.skip_certified_d2h = false;
        if (const char* env_cmp = std::getenv("GPUBIO_CUDA_COMPACT")) {
            bc.compact_d2h_pieces = (std::strcmp(env_cmp, "1") == 0);
        }
        if (const char* env_bs = std::getenv("GPUBIO_BLOCK_MMP")) {
            uint32_t bs = static_cast<uint32_t>(std::atoi(env_bs));
            if (bs == 64U || bs == 128U || bs == 256U) bc.block_size_mmp = bs;
        }
        if (const char* env_tier = std::getenv("GPUBIO_CUDA_TIER")) {
            size_t fixed = index.g1_aligned_bytes + index.sai_aligned_bytes + (1ULL << 20);
            if (std::strcmp(env_tier, "full") == 0) {
                bc.tier = cuda_hip::ExecTier::FullResident;
            } else if (std::strcmp(env_tier, "hybrid50") == 0) {
                bc.tier = cuda_hip::ExecTier::HybridPagedSA;
                bc.vram_budget_bytes = fixed + index.sa_aligned_bytes / 2;
            } else if (std::strcmp(env_tier, "hybrid25") == 0) {
                bc.tier = cuda_hip::ExecTier::HybridPagedSA;
                bc.vram_budget_bytes = fixed + index.sa_aligned_bytes / 4;
            } else if (std::strcmp(env_tier, "mapped") == 0) {
                bc.tier = cuda_hip::ExecTier::ZeroCopyMappedSA;
            }
        }
        inner_.set_config(bc);

        cuda_hip::HostIndexBuffers hi{};
        hi.meta            = index.meta;
        hi.g1_base         = index.g1_aligned;
        size_t exact_g1    = size_t(index.meta.n_genome + 2ULL * index.meta.g_pad_offset);
        size_t exact_sa    = size_t((index.meta.n_sa * uint64_t(index.meta.sa_word_bits) + 7ULL) / 8ULL);
        size_t exact_sai   = size_t((index.meta.n_sai * uint64_t(index.meta.sai_word_bits) + 7ULL) / 8ULL)
                           + size_t(index.meta.sai_u64_offset) * sizeof(uint64_t);
        hi.g1_bytes        = std::min(index.g1_aligned_bytes, exact_g1);
        hi.sa_base         = index.sa_aligned;
        hi.sa_bytes        = std::min(index.sa_aligned_bytes, exact_sa);
        hi.sai_base        = index.sai_aligned;
        hi.sai_bytes       = std::min(index.sai_aligned_bytes, exact_sai);
        hi.sai_start_table = index.sai_start_table;
        hi.sai_start_count = index.sai_start_count;
        hi.sjdb_table      = index.sjdb_table;
        hi.sjdb_count      = index.sjdb_count;
        // Strike 168B-v2: Overlap slot host buffer allocation & pinning with inner_.load_index(hi) H2D DMA!
        std::thread prealloc_th([this]() {
            for (uint32_t s = 0; s < kAsyncSlots; ++s) {
                auto& stmp = slot_tmp_[s];
                if (!stmp.mm_loci) {
                    stmp.mm_loci = static_cast<ops::FastMultimapLocus*>(
                        cuda_hip::alloc_pinned_host(size_t(ops::kMaxMultimapLociPerSlot) * sizeof(ops::FastMultimapLocus)));
                }
                if (!stmp.pre_sa) {
                    stmp.pre_sa = static_cast<uint64_t*>(
                        cuda_hip::alloc_pinned_host(size_t(cuda_hip::kMaxPreSaPerSlot) * sizeof(uint64_t)));
                }
                if (stmp.pre_sa_reads_cap < 65536U) {
                    cuda_hip::free_pinned_host(stmp.pre_sa_off);
                    stmp.pre_sa_reads_cap = 65536U;
                    stmp.pre_sa_off = static_cast<uint32_t*>(
                        cuda_hip::alloc_pinned_host(size_t(stmp.pre_sa_reads_cap) * sizeof(uint32_t)));
                }
                auto& ps = prealloc_slots_[s];
                if (!ps.slab) {
                    constexpr size_t kMaxQ = 49152ULL;
                    constexpr size_t kSeqStride = 640ULL;
                    constexpr size_t kMaxSeeds = 64ULL;
                    constexpr size_t kPage = 16384ULL;
                    auto align_up = [](size_t raw) -> size_t {
                        return ((raw + 64ULL + kPage - 1ULL) / kPage) * kPage;
                    };
                    ps.seq_al_bytes     = align_up(kMaxQ * kSeqStride);
                    ps.off_al_bytes     = align_up(kMaxQ * sizeof(uint32_t));
                    ps.len_al_bytes     = align_up(kMaxQ * sizeof(uint32_t));
                    ps.parents_al_bytes = align_up(kMaxQ * sizeof(uint32_t));
                    ps.perm_al_bytes    = align_up(kMaxQ * sizeof(uint32_t));
                    ps.pieces_al_bytes  = align_up(kMaxQ * kMaxSeeds * sizeof(ops::SeedPiece));
                    ps.sum_al_bytes     = align_up(kMaxQ * sizeof(ops::ReadSeedSummary));
                    ps.slab_bytes = ps.seq_al_bytes + ps.off_al_bytes + ps.len_al_bytes +
                                    ps.parents_al_bytes + ps.perm_al_bytes + ps.pieces_al_bytes + ps.sum_al_bytes;
                    void* raw_slab = nullptr;
                    if (posix_memalign(&raw_slab, kPage, ps.slab_bytes) == 0 && raw_slab != nullptr) {
                        if (cuda_hip::register_host_memory(raw_slab, ps.slab_bytes)) {
                            ps.slab = raw_slab;
                            ps.is_registered = true;
                        } else {
                            std::free(raw_slab);
                        }
                    }
                    if (ps.slab) {
                        uint8_t* base = static_cast<uint8_t*>(ps.slab);
                        auto slice_tail = [&](size_t sz) -> uint8_t* {
                            uint8_t* p = base;
                            if (sz >= 128ULL) std::memset(p + sz - 128ULL, 0, 128ULL);
                            base += sz;
                            return p;
                        };
                        ps.seq_flat       = slice_tail(ps.seq_al_bytes);
                        ps.read_offsets   = reinterpret_cast<uint32_t*>(slice_tail(ps.off_al_bytes));
                        ps.read_lengths   = reinterpret_cast<uint32_t*>(slice_tail(ps.len_al_bytes));
                        ps.merged_parents = reinterpret_cast<uint32_t*>(slice_tail(ps.parents_al_bytes));
                        ps.read_perm      = reinterpret_cast<uint32_t*>(slice_tail(ps.perm_al_bytes));
                        ps.pieces_flat    = reinterpret_cast<ops::SeedPiece*>(slice_tail(ps.pieces_al_bytes));
                        ps.summaries      = reinterpret_cast<ops::ReadSeedSummary*>(slice_tail(ps.sum_al_bytes));
                    } else {
                        ps = PreallocSlotBuffers{};
                    }
                }
            }
        });
        Status st = inner_.load_index(hi);
        prealloc_th.join();
        return st;
    }

    Status submit_seeds_batch_async(uint32_t slot_id,
                                    const ReadBatchView& batch,
                                    const ops::SeedSearchParams& params,
                                    SeedBatchOutput& out) {
        auto& st = slot_tmp_[slot_id];
        const bool use_compact = inner_.get_config().compact_d2h_pieces;

        // Pin StarMetalPipeline's persistent slot buffers in-place once (eliminates ALL per-batch host memcpy!).
        auto try_reg = [&](const void* ptr, size_t bytes) -> bool {
            if (!ptr || bytes == 0) return true;
            if (cuda_hip::register_host_memory(const_cast<void*>(ptr), bytes)) {
                st.reg_ptrs[st.reg_count++] = const_cast<void*>(ptr);
                return true;
            }
            return false;
        };
        if (!st.reg_attempted) {
            st.reg_attempted = true;
            const auto& ps = prealloc_slots_[slot_id];
            if (ps.slab != nullptr &&
                batch.seq_flat == ps.seq_flat &&
                batch.read_offsets == ps.read_offsets &&
                batch.read_lengths == ps.read_lengths &&
                batch.merged_parents == ps.merged_parents &&
                out.summaries == ps.summaries &&
                (use_compact || out.pieces_flat == ps.pieces_flat) &&
                (!batch.read_perm || batch.read_perm == ps.read_perm)) {
                st.perm_reg_done = true;
                st.in_pinned  = true;
                st.out_pinned = true;
                if (slot_id == 0 && std::getenv("GPUBIO_HIP_PROFILE")) {
                    std::fprintf(stderr, "[HipProfile] slot0 prealloc pinned slab active (0ms hostRegister)\n");
                }
            } else {
                bool ok_in = try_reg(batch.seq_flat, batch.seq_aligned_bytes) &&
                             try_reg(batch.read_offsets, batch.offsets_aligned_bytes) &&
                             try_reg(batch.read_lengths, batch.lengths_aligned_bytes) &&
                             try_reg(batch.merged_parents, batch.parents_aligned_bytes);
                if (batch.read_perm && batch.perm_aligned_bytes > 0) {
                    st.perm_reg_done = true;
                    ok_in = ok_in && try_reg(batch.read_perm, batch.perm_aligned_bytes);
                }
                bool ok_out = try_reg(out.summaries, out.summaries_aligned_bytes) &&
                              (use_compact ? true : try_reg(out.pieces_flat, out.pieces_aligned_bytes));
                st.in_pinned  = ok_in;
                st.out_pinned = ok_out;
                if (slot_id == 0 && std::getenv("GPUBIO_HIP_PROFILE")) {
                    std::fprintf(stderr, "[HipProfile] slot0 hostRegister: in_pinned=%d out_pinned=%d\n", int(ok_in), int(ok_out));
                }
            }
        } else if (!st.perm_reg_done && batch.read_perm && batch.perm_aligned_bytes > 0) {
            st.perm_reg_done = true;
            if (!try_reg(batch.read_perm, batch.perm_aligned_bytes)) {
                st.in_pinned = false;
            }
        }

        if (use_compact) {
            if (batch.num_reads > st.reads_cap) {
                cuda_hip::free_pinned_host(st.coff);
                st.reads_cap = std::max<uint32_t>(batch.num_reads, 65536U);
                st.coff = static_cast<uint32_t*>(cuda_hip::alloc_pinned_host(size_t(st.reads_cap) * sizeof(uint32_t)));
            }
            size_t max_cp = size_t(batch.num_reads) * size_t(params.max_seeds_per_read);
            if (max_cp > st.pieces_cap) {
                cuda_hip::free_pinned_host(st.cpieces);
                st.pieces_cap = std::max<size_t>(max_cp, 1024ULL * 1024ULL);
                st.cpieces = static_cast<ops::SeedPiece*>(cuda_hip::alloc_pinned_host(st.pieces_cap * sizeof(ops::SeedPiece)));
            }
        }
        if (!st.mm_loci) {
            st.mm_loci = static_cast<ops::FastMultimapLocus*>(
                cuda_hip::alloc_pinned_host(size_t(ops::kMaxMultimapLociPerSlot) * sizeof(ops::FastMultimapLocus)));
        }
        if (!st.pre_sa) {
            st.pre_sa = static_cast<uint64_t*>(
                cuda_hip::alloc_pinned_host(size_t(cuda_hip::kMaxPreSaPerSlot) * sizeof(uint64_t)));
        }
        if (batch.num_reads > st.pre_sa_reads_cap) {
            cuda_hip::free_pinned_host(st.pre_sa_off);
            st.pre_sa_reads_cap = std::max<uint32_t>(batch.num_reads, 65536U);
            st.pre_sa_off = static_cast<uint32_t*>(
                cuda_hip::alloc_pinned_host(size_t(st.pre_sa_reads_cap) * sizeof(uint32_t)));
        }
        st.num_reads = batch.num_reads;
        st.max_seeds = params.max_seeds_per_read;

        cuda_hip::ReadBatchView rb{};
        rb.num_reads           = batch.num_reads;
        rb.seq_flat            = batch.seq_flat;
        rb.seq_flat_bytes      = batch.seq_flat_bytes;
        rb.read_offsets        = batch.read_offsets;
        rb.read_lengths        = batch.read_lengths;
        rb.num_primary_reads   = batch.num_primary_reads;
        rb.merged_parents      = batch.merged_parents;
        rb.merged_query_offset = batch.merged_query_offset;
        rb.read_perm           = batch.read_perm;
        rb.host_pinned         = st.in_pinned;

        slot_out_[slot_id] = {};
        slot_out_[slot_id].pieces_flat     = out.pieces_flat;
        slot_out_[slot_id].summaries       = out.summaries;
        slot_out_[slot_id].compact_pieces  = use_compact ? st.cpieces : nullptr;
        slot_out_[slot_id].compact_offsets = use_compact ? st.coff : nullptr;
        slot_out_[slot_id].mm_loci         = st.mm_loci;
        slot_out_[slot_id].mm_loci_cap     = st.mm_loci ? ops::kMaxMultimapLociPerSlot : 0U;
        slot_out_[slot_id].pre_sa          = st.pre_sa;
        slot_out_[slot_id].pre_sa_offsets  = st.pre_sa_off;
        slot_out_[slot_id].pre_sa_cap      = (st.pre_sa && st.pre_sa_off) ? cuda_hip::kMaxPreSaPerSlot : 0U;
        slot_out_[slot_id].host_pinned     = st.out_pinned && (!use_compact || (st.coff && st.cpieces));
        return inner_.submit_seeds_batch_async(slot_id, rb, params, slot_out_[slot_id]);
    }

    const ops::FastMultimapLocus* get_slot_mm_loci(uint32_t slot_id) const {
        return (slot_id < kAsyncSlots) ? slot_tmp_[slot_id].mm_loci : nullptr;
    }

    uint32_t get_slot_mm_loci_count(uint32_t slot_id) const {
        return (slot_id < kAsyncSlots) ? slot_out_[slot_id].last_mm_loci : 0U;
    }

    const uint64_t* get_slot_pre_sa(uint32_t slot_id) const {
        return (slot_id < kAsyncSlots) ? slot_tmp_[slot_id].pre_sa : nullptr;
    }

    const uint32_t* get_slot_pre_sa_off(uint32_t slot_id) const {
        return (slot_id < kAsyncSlots) ? slot_tmp_[slot_id].pre_sa_off : nullptr;
    }

    Status wait_async_slot(uint32_t slot_id, SeedBatchOutput& out) {
        Status st = inner_.wait_async_slot(slot_id, slot_out_[slot_id]);
        if (st == Status::Ok) {
            if (inner_.get_config().compact_d2h_pieces) {
                const auto& tmp = slot_tmp_[slot_id];
                const uint32_t N = tmp.num_reads;
                const uint32_t M = tmp.max_seeds;
                for (uint32_t r = 0; r < N; ++r) {
                    const auto& s = out.summaries[r];
                    if (s.overflow == 0U && s.n_p > 0U && s.n_p <= M) {
                        std::memcpy(out.pieces_flat + size_t(r) * M,
                                    tmp.cpieces + tmp.coff[r],
                                    size_t(s.n_p) * sizeof(ops::SeedPiece));
                    }
                }
            }
            out.used_metal_gpu = slot_out_[slot_id].used_gpu;
            out.last_gpu_ms    = slot_out_[slot_id].last_total_gpu_ms;
            out.last_sort_ms   = slot_out_[slot_id].last_sort_ms;
        }
        return st;
    }

    Status search_seeds_batch(const ReadBatchView& batch,
                              const ops::SeedSearchParams& params,
                              SeedBatchOutput& out,
                              bool allow_cpu_fallback = true) {
        Status st = submit_seeds_batch_async(0, batch, params, out);
        if (st == Status::Ok) st = wait_async_slot(0, out);
        if (st == Status::Ok || !allow_cpu_fallback) return st;
        cuda_hip::ReadBatchView rb{};
        rb.num_reads = batch.num_reads; rb.seq_flat = batch.seq_flat; rb.seq_flat_bytes = batch.seq_flat_bytes;
        rb.read_offsets = batch.read_offsets; rb.read_lengths = batch.read_lengths;
        cuda_hip::SeedBatchOutput co{};
        co.pieces_flat = out.pieces_flat; co.summaries = out.summaries;
        return inner_.search_seeds_batch(rb, params, co, true);
    }

    void release() {
        inner_.release();
        for (uint32_t i = 0; i < kAsyncSlots; ++i) {
            for (int j = 0; j < slot_tmp_[i].reg_count; ++j) {
                cuda_hip::unregister_host_memory(slot_tmp_[i].reg_ptrs[j]);
            }
            slot_tmp_[i].reg_count = 0;
            slot_tmp_[i].reg_attempted = false;
            slot_tmp_[i].perm_reg_done = false;
            slot_tmp_[i].in_pinned = false;
            slot_tmp_[i].out_pinned = false;
            cuda_hip::free_pinned_host(slot_tmp_[i].coff); slot_tmp_[i].coff = nullptr;
            cuda_hip::free_pinned_host(slot_tmp_[i].cpieces); slot_tmp_[i].cpieces = nullptr;
            cuda_hip::free_pinned_host(slot_tmp_[i].mm_loci); slot_tmp_[i].mm_loci = nullptr;
            cuda_hip::free_pinned_host(slot_tmp_[i].pre_sa); slot_tmp_[i].pre_sa = nullptr;
            cuda_hip::free_pinned_host(slot_tmp_[i].pre_sa_off); slot_tmp_[i].pre_sa_off = nullptr;
            slot_tmp_[i].reads_cap = 0; slot_tmp_[i].pieces_cap = 0; slot_tmp_[i].pre_sa_reads_cap = 0;
            if (prealloc_slots_[i].slab) {
                if (prealloc_slots_[i].is_registered) {
                    cuda_hip::unregister_host_memory(prealloc_slots_[i].slab);
                    std::free(prealloc_slots_[i].slab);
                } else {
                    cuda_hip::free_pinned_host(prealloc_slots_[i].slab);
                }
                prealloc_slots_[i] = PreallocSlotBuffers{};
            }
        }
    }

private:
    struct SlotCompactTmp {
        uint32_t* coff = nullptr;
        ops::SeedPiece* cpieces = nullptr;
        ops::FastMultimapLocus* mm_loci = nullptr;
        uint64_t* pre_sa = nullptr;
        uint32_t* pre_sa_off = nullptr;
        uint32_t pre_sa_reads_cap = 0;
        uint32_t reads_cap = 0;
        size_t pieces_cap = 0;
        uint32_t num_reads = 0;
        uint32_t max_seeds = 0;
        bool reg_attempted = false;
        bool perm_reg_done = false;
        bool in_pinned = false;
        bool out_pinned = false;
        int reg_count = 0;
        void* reg_ptrs[8] = {};
    };

    cuda_hip::CudaHipAlignBackend inner_;
    MetalOptConfig opt_{};
    cuda_hip::SeedBatchOutput slot_out_[kAsyncSlots];
    SlotCompactTmp slot_tmp_[kAsyncSlots];
    PreallocSlotBuffers prealloc_slots_[kAsyncSlots];
};

} // namespace gpubio
