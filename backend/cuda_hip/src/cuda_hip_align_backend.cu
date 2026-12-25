#include "cuda_hip_align_backend.hpp"
#include "cuda_hip_compat.cuh"
#include "star_mmp_kernels.cuh"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <unistd.h>
#include <sys/types.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace gpubio {
namespace cuda_hip {

void* alloc_pinned_host(size_t bytes) {
    void* ptr = nullptr;
    size_t alloc_bytes = std::max<size_t>(bytes + 64, 64);
    if (gpuHostMalloc(&ptr, alloc_bytes, gpuHostMallocDefault) != gpuSuccess) {
        return nullptr;
    }
    return ptr;
}

void free_pinned_host(void* ptr) {
    if (ptr) {
        (void)gpuHostFree(ptr);
    }
}

bool register_host_memory(void* ptr, size_t bytes) {
    if (!ptr || bytes == 0) return false;
    return gpuHostRegister(ptr, bytes, gpuHostRegisterDefault) == gpuSuccess;
}

void unregister_host_memory(void* ptr) {
    if (ptr) {
        (void)gpuHostUnregister(ptr);
    }
}

static void build_12mer_radix_perm(const ReadBatchView& batch, uint32_t count,
                                   uint32_t* out_perm, std::vector<uint16_t>& keys_scratch) {
    constexpr uint32_t kNumBuckets = 4097;
    uint32_t counts[kNumBuckets];
    std::memset(counts, 0, sizeof(counts));

    if (keys_scratch.size() < count) keys_scratch.resize(count);
    uint16_t* keys = keys_scratch.data();

    const uint8_t* seq = batch.seq_flat;
    const uint32_t* offs = batch.read_offsets;
    const uint32_t* lens = batch.read_lengths;

    for (uint32_t r = 0; r < count; ++r) {
        const uint8_t* p = seq + offs[r];
        uint32_t L = lens[r] & 0xFFFFU;
        uint16_t key = 4096;
        if (L >= 6) {
            uint8_t b0 = p[0], b1 = p[1], b2 = p[2], b3 = p[3], b4 = p[4], b5 = p[5];
            if (((b0 | b1 | b2 | b3 | b4 | b5) & 0xFCU) == 0U) {
                key = static_cast<uint16_t>((b0 << 10) | (b1 << 8) | (b2 << 6) | (b3 << 4) | (b4 << 2) | b5);
            }
        }
        keys[r] = key;
        counts[key]++;
    }

    uint32_t prefix = 0;
    for (uint32_t b = 0; b < kNumBuckets; ++b) {
        uint32_t c = counts[b];
        counts[b] = prefix;
        prefix += c;
    }
    for (uint32_t r = 0; r < count; ++r) {
        out_perm[counts[keys[r]]++] = r;
    }
}

struct AsyncSlotState {
    gpuStream_t stream = nullptr;
    gpuEvent_t ev_start = nullptr;
    gpuEvent_t ev_h2d_done = nullptr;
    gpuEvent_t ev_kern_start = nullptr;
    gpuEvent_t ev_kernel_done = nullptr;
    gpuEvent_t ev_d2h_done = nullptr;
    gpuEvent_t ev_d2h2_done = nullptr;

    // Device buffers
    uint8_t*  d_seq = nullptr;
    size_t    d_seq_cap = 0;
    uint32_t* d_off = nullptr;
    uint32_t* d_len = nullptr;
    uint32_t* d_parents = nullptr;
    uint32_t* d_perm = nullptr;
    uint32_t* d_active_merged = nullptr;
    uint32_t* d_active_count = nullptr;
    uint32_t* d_compact_count = nullptr;
    uint32_t* d_compact_off = nullptr;
    uint32_t* d_mm_counter = nullptr;
    uint32_t* d_mm_cand_cnt = nullptr;
    uint32_t* d_mm_cand_ids = nullptr;
    uint32_t* d_rescue_cnt = nullptr;
    uint32_t* d_rescue_ids = nullptr;
    ops::FastMultimapLocus* d_mm_loci = nullptr;
    uint32_t* d_pre_sa_count = nullptr;
    uint32_t* d_pre_sa_off = nullptr;
    uint64_t* d_pre_sa = nullptr;
    ops::ReadSeedSummary* d_sum = nullptr;
    size_t    d_reads_cap = 0;
    ops::SeedPiece* d_pieces = nullptr;
    ops::SeedPiece* d_compact_pieces = nullptr;
    size_t    d_pieces_cap = 0;

    // Pinned host staging buffers
    uint8_t*  h_seq = nullptr;
    size_t    h_seq_cap = 0;
    uint32_t* h_off = nullptr;
    uint32_t* h_len = nullptr;
    uint32_t* h_parents = nullptr;
    uint32_t* h_perm = nullptr;
    uint32_t* h_active_count = nullptr;
    uint32_t* h_compact_count = nullptr;
    uint32_t* h_compact_off = nullptr;
    uint32_t* h_mm_counter = nullptr;
    ops::FastMultimapLocus* h_mm_loci = nullptr;
    uint32_t* h_pre_sa_count = nullptr;
    ops::ReadSeedSummary* h_sum = nullptr;
    size_t    h_reads_cap = 0;
    ops::SeedPiece* h_pieces = nullptr;
    size_t    h_pieces_cap = 0;

    std::vector<uint16_t> keys_scratch;

    bool in_flight = false;
    bool caller_out_pinned = false;
    bool used_merged_split = false;
    bool used_compact_d2h = false;
    bool used_mm_loci = false;
    bool used_pre_sa = false;
    uint32_t active_num_reads = 0;
    uint32_t active_max_seeds = 0;
    uint32_t active_spec_seeds = 0;
    uint32_t active_mm_cap = 0;
    uint32_t active_spec_mm_loci = 0;
    uint32_t active_pre_sa_cap = 0;
    uint32_t active_spec_pre_sa = 0;
    double active_sort_ms = 0.0;

    Status init() {
        if (!stream) {
            GPUBIO_GPU_CHECK(gpuStreamCreateWithFlags(&stream, gpuStreamNonBlocking));
            GPUBIO_GPU_CHECK(gpuEventCreate(&ev_start));
            GPUBIO_GPU_CHECK(gpuEventCreate(&ev_h2d_done));
            GPUBIO_GPU_CHECK(gpuEventCreate(&ev_kern_start));
            GPUBIO_GPU_CHECK(gpuEventCreate(&ev_kernel_done));
            GPUBIO_GPU_CHECK(gpuEventCreate(&ev_d2h_done));
            GPUBIO_GPU_CHECK(gpuEventCreate(&ev_d2h2_done));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_active_count, sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_compact_count, sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_mm_counter, sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_mm_cand_cnt, 2 * sizeof(uint32_t))); // [0]=count, [1]=work-stealing cursor (s169E)
            GPUBIO_GPU_CHECK(gpuMalloc(&d_rescue_cnt, 2 * sizeof(uint32_t)));  // [0]=count, [1]=work-stealing cursor (s169E)
            GPUBIO_GPU_CHECK(gpuMalloc(&d_mm_loci, size_t(ops::kMaxMultimapLociPerSlot) * sizeof(ops::FastMultimapLocus)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_pre_sa_count, sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_pre_sa, size_t(kMaxPreSaPerSlot) * sizeof(uint64_t)));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_active_count, sizeof(uint32_t), gpuHostMallocDefault));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_compact_count, sizeof(uint32_t), gpuHostMallocDefault));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_mm_counter, sizeof(uint32_t), gpuHostMallocDefault));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_pre_sa_count, sizeof(uint32_t), gpuHostMallocDefault));
        }
        return Status::Ok;
    }

    Status ensure_capacity(size_t seq_bytes, uint32_t num_reads, size_t pieces_bytes,
                           bool need_host_in, bool need_host_out, bool need_perm, bool need_compact) {
        size_t seq_need = seq_bytes + 64;
        if (seq_need > d_seq_cap) {
            if (d_seq) (void)gpuFree(d_seq);
            d_seq_cap = std::max<size_t>(seq_need, 32ULL << 20);
            GPUBIO_GPU_CHECK(gpuMalloc(&d_seq, d_seq_cap));
        }
        if (need_host_in && seq_need > h_seq_cap) {
            if (h_seq) (void)gpuHostFree(h_seq);
            h_seq_cap = std::max<size_t>(seq_need, 32ULL << 20);
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_seq, h_seq_cap, gpuHostMallocDefault));
        }

        if (num_reads > d_reads_cap) {
            if (d_off) (void)gpuFree(d_off);
            if (d_len) (void)gpuFree(d_len);
            if (d_parents) (void)gpuFree(d_parents);
            if (d_perm) (void)gpuFree(d_perm);
            if (d_active_merged) (void)gpuFree(d_active_merged);
            if (d_compact_off) (void)gpuFree(d_compact_off);
            if (d_mm_cand_ids) (void)gpuFree(d_mm_cand_ids);
            if (d_rescue_ids) (void)gpuFree(d_rescue_ids);
            if (d_pre_sa_off) (void)gpuFree(d_pre_sa_off);
            if (d_sum) (void)gpuFree(d_sum);
            d_reads_cap = std::max<size_t>(num_reads, 65536);
            GPUBIO_GPU_CHECK(gpuMalloc(&d_off, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_len, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_parents, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_perm, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_active_merged, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_compact_off, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_mm_cand_ids, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_rescue_ids, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_pre_sa_off, d_reads_cap * sizeof(uint32_t)));
            GPUBIO_GPU_CHECK(gpuMalloc(&d_sum, d_reads_cap * sizeof(ops::ReadSeedSummary)));
        }

        if ((need_host_in || need_host_out || need_perm) && num_reads > h_reads_cap) {
            if (h_off) (void)gpuHostFree(h_off);
            if (h_len) (void)gpuHostFree(h_len);
            if (h_parents) (void)gpuHostFree(h_parents);
            if (h_perm) (void)gpuHostFree(h_perm);
            if (h_compact_off) (void)gpuHostFree(h_compact_off);
            if (h_sum) (void)gpuHostFree(h_sum);
            h_reads_cap = std::max<size_t>(num_reads, 65536);
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_off, h_reads_cap * sizeof(uint32_t), gpuHostMallocDefault));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_len, h_reads_cap * sizeof(uint32_t), gpuHostMallocDefault));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_parents, h_reads_cap * sizeof(uint32_t), gpuHostMallocDefault));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_perm, h_reads_cap * sizeof(uint32_t), gpuHostMallocDefault));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_compact_off, h_reads_cap * sizeof(uint32_t), gpuHostMallocDefault));
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_sum, h_reads_cap * sizeof(ops::ReadSeedSummary), gpuHostMallocDefault));
        }

        if (pieces_bytes > d_pieces_cap) {
            if (d_pieces) (void)gpuFree(d_pieces);
            if (d_compact_pieces) { (void)gpuFree(d_compact_pieces); d_compact_pieces = nullptr; }
            d_pieces_cap = std::max<size_t>(pieces_bytes, 80ULL << 20);
            GPUBIO_GPU_CHECK(gpuMalloc(&d_pieces, d_pieces_cap));
        }
        if (need_compact && !d_compact_pieces) {
            GPUBIO_GPU_CHECK(gpuMalloc(&d_compact_pieces, d_pieces_cap));
        }
        if (need_host_out && pieces_bytes > h_pieces_cap) {
            if (h_pieces) (void)gpuHostFree(h_pieces);
            h_pieces_cap = std::max<size_t>(pieces_bytes, 80ULL << 20);
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_pieces, h_pieces_cap, gpuHostMallocDefault));
        }
        if (need_host_out && !h_mm_loci) {
            GPUBIO_GPU_CHECK(gpuHostMalloc(&h_mm_loci, size_t(ops::kMaxMultimapLociPerSlot) * sizeof(ops::FastMultimapLocus), gpuHostMallocDefault));
        }
        return Status::Ok;
    }

    void destroy() {
        if (stream) {
            (void)gpuStreamSynchronize(stream);
            (void)gpuStreamDestroy(stream);
            stream = nullptr;
        }
        if (ev_start) { (void)gpuEventDestroy(ev_start); ev_start = nullptr; }
        if (ev_h2d_done) { (void)gpuEventDestroy(ev_h2d_done); ev_h2d_done = nullptr; }
        if (ev_kern_start) { (void)gpuEventDestroy(ev_kern_start); ev_kern_start = nullptr; }
        if (ev_kernel_done) { (void)gpuEventDestroy(ev_kernel_done); ev_kernel_done = nullptr; }
        if (ev_d2h_done) { (void)gpuEventDestroy(ev_d2h_done); ev_d2h_done = nullptr; }
        if (ev_d2h2_done) { (void)gpuEventDestroy(ev_d2h2_done); ev_d2h2_done = nullptr; }

        if (d_seq) { (void)gpuFree(d_seq); d_seq = nullptr; }
        if (d_off) { (void)gpuFree(d_off); d_off = nullptr; }
        if (d_len) { (void)gpuFree(d_len); d_len = nullptr; }
        if (d_parents) { (void)gpuFree(d_parents); d_parents = nullptr; }
        if (d_perm) { (void)gpuFree(d_perm); d_perm = nullptr; }
        if (d_active_merged) { (void)gpuFree(d_active_merged); d_active_merged = nullptr; }
        if (d_active_count) { (void)gpuFree(d_active_count); d_active_count = nullptr; }
        if (d_compact_count) { (void)gpuFree(d_compact_count); d_compact_count = nullptr; }
        if (d_compact_off) { (void)gpuFree(d_compact_off); d_compact_off = nullptr; }
        if (d_mm_counter) { (void)gpuFree(d_mm_counter); d_mm_counter = nullptr; }
        if (d_mm_cand_cnt) { (void)gpuFree(d_mm_cand_cnt); d_mm_cand_cnt = nullptr; }
        if (d_mm_cand_ids) { (void)gpuFree(d_mm_cand_ids); d_mm_cand_ids = nullptr; }
        if (d_rescue_cnt) { (void)gpuFree(d_rescue_cnt); d_rescue_cnt = nullptr; }
        if (d_rescue_ids) { (void)gpuFree(d_rescue_ids); d_rescue_ids = nullptr; }
        if (d_mm_loci) { (void)gpuFree(d_mm_loci); d_mm_loci = nullptr; }
        if (d_pre_sa_count) { (void)gpuFree(d_pre_sa_count); d_pre_sa_count = nullptr; }
        if (d_pre_sa_off) { (void)gpuFree(d_pre_sa_off); d_pre_sa_off = nullptr; }
        if (d_pre_sa) { (void)gpuFree(d_pre_sa); d_pre_sa = nullptr; }
        if (d_sum) { (void)gpuFree(d_sum); d_sum = nullptr; }
        if (d_pieces) { (void)gpuFree(d_pieces); d_pieces = nullptr; }
        if (d_compact_pieces) { (void)gpuFree(d_compact_pieces); d_compact_pieces = nullptr; }

        if (h_seq) { (void)gpuHostFree(h_seq); h_seq = nullptr; }
        if (h_off) { (void)gpuHostFree(h_off); h_off = nullptr; }
        if (h_len) { (void)gpuHostFree(h_len); h_len = nullptr; }
        if (h_parents) { (void)gpuHostFree(h_parents); h_parents = nullptr; }
        if (h_perm) { (void)gpuHostFree(h_perm); h_perm = nullptr; }
        if (h_active_count) { (void)gpuHostFree(h_active_count); h_active_count = nullptr; }
        if (h_compact_count) { (void)gpuHostFree(h_compact_count); h_compact_count = nullptr; }
        if (h_compact_off) { (void)gpuHostFree(h_compact_off); h_compact_off = nullptr; }
        if (h_mm_counter) { (void)gpuHostFree(h_mm_counter); h_mm_counter = nullptr; }
        if (h_mm_loci) { (void)gpuHostFree(h_mm_loci); h_mm_loci = nullptr; }
        if (h_pre_sa_count) { (void)gpuHostFree(h_pre_sa_count); h_pre_sa_count = nullptr; }
        if (h_sum) { (void)gpuHostFree(h_sum); h_sum = nullptr; }
        if (h_pieces) { (void)gpuHostFree(h_pieces); h_pieces = nullptr; }

        d_seq_cap = d_reads_cap = d_pieces_cap = 0;
        h_seq_cap = h_reads_cap = h_pieces_cap = 0;
        in_flight = false;
    }
};

struct CudaHipAlignBackend::Impl {
    bool gpu_available = false;
    DeviceCaps caps{};
    BackendConfig cfg{};
    IndexLoadStats idx_stats{};
    bool index_loaded = false;

    HostIndexBuffers host_idx{};
    std::vector<ops::SjdbEntry> host_sjdb_copy;

    uint8_t*        d_idx_slab = nullptr;
    uint8_t*        d_g1 = nullptr;
    uint64_t*       d_sa_vram = nullptr;
    uint64_t*       d_sai = nullptr;
    uint64_t*       d_sai_starts = nullptr;
    ops::SjdbEntry* d_sjdb = nullptr;

    uint64_t*       h_sa_mapped = nullptr;
    uint64_t*       d_sa_mapped_ptr = nullptr;
    uint64_t        sa_vram_u64_count = 0;
    bool            use_hybrid_sa = false;
    bool            ipc_attached = false;

    // s173A: Compute-phase stream ordering (H2D/D2H stay overlapped across slots, kernels run FIFO without SM/L2 thrashing)
    gpuEvent_t      last_submitted_kernel_ev = nullptr;
    std::atomic<uint32_t> hwm_compact_seeds{0U};
    std::atomic<uint32_t> hwm_mm_loci{0U};
    std::atomic<uint32_t> hwm_pre_sa{0U};

    AsyncSlotState slots[CudaHipAlignBackend::kAsyncSlots];
};

CudaHipAlignBackend::CudaHipAlignBackend() : impl_(new Impl()) {
    int count = 0;
    if (gpuGetDeviceCount(&count) == gpuSuccess && count > 0) {
        if (gpuSetDevice(0) == gpuSuccess) {
            gpuDeviceProp_t prop{};
            if (gpuGetDeviceProperties(&prop, 0) == gpuSuccess) {
                impl_->gpu_available = true;
                impl_->caps.available = true;
                impl_->caps.is_hip = (GPUBIO_BACKEND_HIP != 0);
                std::snprintf(impl_->caps.name, sizeof(impl_->caps.name), "%.127s", prop.name);
                impl_->caps.compute_major = prop.major;
                impl_->caps.compute_minor = prop.minor;
                impl_->caps.multiprocessor_count = prop.multiProcessorCount;
                impl_->caps.warp_size = prop.warpSize;
                impl_->caps.total_vram_bytes = prop.totalGlobalMem;
                size_t free_b = 0, total_b = 0;
                if (gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
                    impl_->caps.free_vram_bytes = free_b;
                    impl_->caps.total_vram_bytes = total_b;
                }
            }
        }
    }
}

CudaHipAlignBackend::~CudaHipAlignBackend() {
    release();
    delete impl_;
}

DeviceCaps CudaHipAlignBackend::query_caps() const {
    if (impl_->gpu_available) {
        size_t free_b = 0, total_b = 0;
        if (gpuMemGetInfo(&free_b, &total_b) == gpuSuccess) {
            impl_->caps.free_vram_bytes = free_b;
            impl_->caps.total_vram_bytes = total_b;
        }
    }
    return impl_->caps;
}

bool CudaHipAlignBackend::is_gpu_ready() const { return impl_->gpu_available; }
void CudaHipAlignBackend::set_config(const BackendConfig& cfg) { impl_->cfg = cfg; }
BackendConfig CudaHipAlignBackend::get_config() const { return impl_->cfg; }
IndexLoadStats CudaHipAlignBackend::get_index_stats() const { return impl_->idx_stats; }

// Triple-buffered 64 MiB pinned staging H2D copy with 8 persistent worker threads:
// eliminates 10,725+ per-chunk pthread spawns and saturates PCIe Gen4/5 H2D bandwidth.
static Status h2d_copy_pinned_ring(void* dst_dev, const void* src_host, size_t bytes,
                                   uint8_t* stage[3], gpuEvent_t ev[3], size_t chunk_bytes,
                                   gpuStream_t stream) {
    if (bytes == 0) return Status::Ok;
    const auto* src = static_cast<const uint8_t*>(src_host);
    auto* dst = static_cast<uint8_t*>(dst_dev);
    if (bytes <= chunk_bytes) {
        GPUBIO_GPU_CHECK(gpuEventSynchronize(ev[0]));
        std::memcpy(stage[0], src, bytes);
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(dst, stage[0], bytes, gpuMemcpyHostToDevice, stream));
        GPUBIO_GPU_CHECK(gpuEventRecord(ev[0], stream));
        return Status::Ok;
    }

    constexpr int kWorkers = 8;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> done_cnt{0};
    std::atomic<bool> stop_flag{false};
    uint8_t* cur_dst = nullptr;
    const uint8_t* cur_src = nullptr;
    size_t cur_n = 0;

    std::thread workers[kWorkers - 1];
    for (int t = 1; t < kWorkers; ++t) {
        workers[t - 1] = std::thread([&, t]() {
            uint64_t seen = 0;
            while (true) {
                uint64_t g = job_gen.load(std::memory_order_acquire);
                while (g == seen) {
                    if (stop_flag.load(std::memory_order_relaxed)) return;
                    std::this_thread::yield();
                    g = job_gen.load(std::memory_order_acquire);
                }
                seen = g;
                size_t slice = (cur_n / kWorkers) & ~63ULL;
                size_t s0 = size_t(t) * slice;
                size_t s1 = (t == kWorkers - 1) ? cur_n : (s0 + slice);
                if (s1 > s0) std::memcpy(cur_dst + s0, cur_src + s0, s1 - s0);
                done_cnt.fetch_add(1, std::memory_order_release);
            }
        });
    }

    Status st = Status::Ok;
    int cur = 0;
    size_t off = 0;
    uint64_t gen = 0;
    while (off < bytes) {
        size_t n = std::min(chunk_bytes, bytes - off);
        if (gpuEventSynchronize(ev[cur]) != gpuSuccess) { st = Status::DeviceError; break; }
        cur_dst = stage[cur];
        cur_src = src + off;
        cur_n   = n;
        done_cnt.store(0, std::memory_order_relaxed);
        job_gen.store(++gen, std::memory_order_release);
        size_t slice = (n / kWorkers) & ~63ULL;
        if (slice > 0) std::memcpy(cur_dst, cur_src, slice);
        while (done_cnt.load(std::memory_order_acquire) < (kWorkers - 1)) {
            std::this_thread::yield();
        }
        if (gpuMemcpyAsync(dst + off, stage[cur], n, gpuMemcpyHostToDevice, stream) != gpuSuccess ||
            gpuEventRecord(ev[cur], stream) != gpuSuccess) {
            st = Status::DeviceError;
            break;
        }
        off += n;
        cur = (cur + 1) % 3;
    }

    stop_flag.store(true, std::memory_order_release);
    for (int t = 1; t < kWorkers; ++t) workers[t - 1].join();
    return st;
}


namespace {

struct GpuIpcIndexDesc {
    uint64_t magic;
    uint32_t version;
    uint32_t device_id;
    int32_t  owner_pid;
    uint32_t pad;
    uint64_t g1_bytes;
    uint64_t sa_bytes;
    uint64_t sai_bytes;
    uint64_t sai_start_bytes;
    uint64_t sjdb_bytes;
    uint64_t fingerprint;
    gpuIpcMemHandle_t h_g1;
    gpuIpcMemHandle_t h_sa;
    gpuIpcMemHandle_t h_sai;
    gpuIpcMemHandle_t h_sai_starts;
    gpuIpcMemHandle_t h_sjdb;
};

constexpr uint64_t kGpuIpcMagic = 0x47505542494F4950ULL; // "GPUBIOIP"
constexpr uint32_t kGpuIpcVersion = 1U;

static uint64_t fnv1a_update(uint64_t h, const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t compute_index_fingerprint(const HostIndexBuffers& idx, size_t sjdb_count) {
    uint64_t h = 14695981039346656037ULL;
    h = fnv1a_update(h, &idx.g1_bytes, sizeof(idx.g1_bytes));
    h = fnv1a_update(h, &idx.sa_bytes, sizeof(idx.sa_bytes));
    h = fnv1a_update(h, &idx.sai_bytes, sizeof(idx.sai_bytes));
    h = fnv1a_update(h, &idx.sai_start_count, sizeof(idx.sai_start_count));
    h = fnv1a_update(h, &sjdb_count, sizeof(sjdb_count));
    auto mix_edges = [&](const void* ptr, size_t bytes) {
        if (!ptr || bytes == 0) return;
        const uint8_t* p = static_cast<const uint8_t*>(ptr);
        size_t head = (bytes < 64) ? bytes : 64;
        h = fnv1a_update(h, p, head);
        if (bytes > 64) h = fnv1a_update(h, p + (bytes - 64), 64);
    };
    mix_edges(idx.g1_base, idx.g1_bytes);
    mix_edges(idx.sa_base, idx.sa_bytes);
    mix_edges(idx.sai_base, idx.sai_bytes);
    mix_edges(idx.sai_start_table, idx.sai_start_count * sizeof(uint64_t));
    if (idx.sjdb_table && sjdb_count > 0) {
        mix_edges(idx.sjdb_table, sjdb_count * sizeof(ops::SjdbEntry));
    }
    return h;
}

static volatile sig_atomic_t g_ipc_stop_flag = 0;
static void gpubio_ipc_sig_handler(int) { g_ipc_stop_flag = 1; }

} // namespace

Status CudaHipAlignBackend::load_index(const HostIndexBuffers& index) {
    if (!index.g1_base || !index.sa_base || !index.sai_base || !index.sai_start_table) {
        return Status::InvalidArgument;
    }
    release();

    auto t0 = std::chrono::steady_clock::now();
    impl_->host_idx = index;
    if (index.sjdb_table && index.sjdb_count > 0) {
        impl_->host_sjdb_copy.assign(index.sjdb_table, index.sjdb_table + index.sjdb_count);
        impl_->host_idx.sjdb_table = impl_->host_sjdb_copy.data();
    } else {
        impl_->host_sjdb_copy.clear();
        impl_->host_idx.sjdb_table = nullptr;
        impl_->host_idx.sjdb_count = 0;
        impl_->host_idx.meta.sjdb_n = 0;
    }
    impl_->index_loaded = true;

    if (!impl_->gpu_available) return Status::FallbackToCpu;

    size_t g1_alloc  = ((index.g1_bytes + 64 + 7) / 8) * 8;
    size_t sa_alloc  = ((index.sa_bytes + 64 + 7) / 8) * 8;
    size_t sai_alloc = ((index.sai_bytes + 64 + 7) / 8) * 8;
    size_t sai_start_bytes = index.sai_start_count * sizeof(uint64_t);
    size_t sjdb_bytes = std::max<size_t>(impl_->host_sjdb_copy.size(), 1) * sizeof(ops::SjdbEntry);

    size_t free_vram = 0, total_vram = 0;
    GPUBIO_GPU_CHECK(gpuMemGetInfo(&free_vram, &total_vram));
    size_t effective_budget = (impl_->cfg.vram_budget_bytes > 0)
        ? std::min(impl_->cfg.vram_budget_bytes, free_vram)
        : free_vram;

    const size_t kWorkspaceReserve = (effective_budget > (2ULL << 30)) ? std::max<size_t>(2ULL << 30, effective_budget / 8) : (effective_budget / 4);
    size_t fixed_idx_bytes = g1_alloc + sai_alloc + sai_start_bytes + sjdb_bytes;

    ExecTier chosen = impl_->cfg.tier;
    size_t sa_vram_bytes = 0;
    if (chosen == ExecTier::Auto) {
        if (fixed_idx_bytes + sa_alloc + kWorkspaceReserve <= effective_budget) {
            chosen = ExecTier::FullResident;
            sa_vram_bytes = sa_alloc;
        } else if (fixed_idx_bytes + kWorkspaceReserve + (16ULL << 20) <= effective_budget) {
            chosen = ExecTier::HybridPagedSA;
            sa_vram_bytes = ((effective_budget - fixed_idx_bytes - kWorkspaceReserve) / 8) * 8;
            if (sa_vram_bytes > sa_alloc) sa_vram_bytes = sa_alloc;
        } else {
            chosen = ExecTier::ZeroCopyMappedSA;
            sa_vram_bytes = 0;
        }
    } else if (chosen == ExecTier::FullResident) {
        sa_vram_bytes = sa_alloc;
    } else if (chosen == ExecTier::HybridPagedSA) {
        if (impl_->cfg.vram_budget_bytes > 0) {
            size_t avail = (impl_->cfg.vram_budget_bytes > fixed_idx_bytes)
                ? (impl_->cfg.vram_budget_bytes - fixed_idx_bytes)
                : 0;
            sa_vram_bytes = std::min(sa_alloc, (avail / 8) * 8);
        } else {
            sa_vram_bytes = ((sa_alloc / 2) / 8) * 8;
        }
    } else {
        sa_vram_bytes = 0;
    }

    // Step 3 (Strike 129): Cross-platform CUDA/HIP Persistent VRAM Index (IPC Attach)
    const char* ipc_cache_env = std::getenv("GPUBIO_IPC_CACHE");
    const char* ipc_keep_env  = std::getenv("GPUBIO_IPC_KEEP");
    const bool  ipc_keep_mode = (ipc_keep_env && std::atoi(ipc_keep_env) != 0);
    const uint64_t idx_fp = compute_index_fingerprint(index, impl_->host_sjdb_copy.size());
    if (ipc_cache_env && ipc_cache_env[0] != '\0' && !ipc_keep_mode) {
        FILE* f = std::fopen(ipc_cache_env, "rb");
        if (f) {
            GpuIpcIndexDesc desc{};
            size_t nread = std::fread(&desc, sizeof(desc), 1, f);
            std::fclose(f);
            if (nread == 1 && desc.magic == kGpuIpcMagic && desc.version == kGpuIpcVersion &&
                desc.device_id == 0U && desc.owner_pid > 0 && ::kill(desc.owner_pid, 0) == 0 &&
                desc.g1_bytes == index.g1_bytes && desc.sa_bytes == index.sa_bytes &&
                desc.sai_bytes == index.sai_bytes && desc.sai_start_bytes == sai_start_bytes &&
                desc.sjdb_bytes == sjdb_bytes && desc.fingerprint == idx_fp) {
                void *p_g1 = nullptr, *p_sa = nullptr, *p_sai = nullptr, *p_sais = nullptr, *p_sj = nullptr;
                bool ok = (gpuIpcOpenMemHandle(&p_g1,   desc.h_g1,         gpuIpcMemLazyEnablePeerAccess) == gpuSuccess) &&
                          (gpuIpcOpenMemHandle(&p_sa,   desc.h_sa,         gpuIpcMemLazyEnablePeerAccess) == gpuSuccess) &&
                          (gpuIpcOpenMemHandle(&p_sai,  desc.h_sai,        gpuIpcMemLazyEnablePeerAccess) == gpuSuccess) &&
                          (gpuIpcOpenMemHandle(&p_sais, desc.h_sai_starts, gpuIpcMemLazyEnablePeerAccess) == gpuSuccess) &&
                          (gpuIpcOpenMemHandle(&p_sj,   desc.h_sjdb,       gpuIpcMemLazyEnablePeerAccess) == gpuSuccess);
                if (ok) {
                    impl_->d_g1 = static_cast<uint8_t*>(p_g1);
                    impl_->d_sa_vram = static_cast<uint64_t*>(p_sa);
                    impl_->d_sai = static_cast<uint64_t*>(p_sai);
                    impl_->d_sai_starts = static_cast<uint64_t*>(p_sais);
                    impl_->d_sjdb = static_cast<ops::SjdbEntry*>(p_sj);
                    impl_->use_hybrid_sa = false;
                    impl_->sa_vram_u64_count = sa_alloc / 8;
                    impl_->ipc_attached = true;
                    auto t1 = std::chrono::steady_clock::now();
                    impl_->idx_stats.active_tier = ExecTier::FullResident;
                    impl_->idx_stats.sa_vram_bytes = sa_alloc;
                    impl_->idx_stats.sa_host_mapped_bytes = 0;
                    impl_->idx_stats.vram_used_bytes = fixed_idx_bytes + sa_alloc;
                    impl_->idx_stats.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    std::fprintf(stderr, "[GPUBIO_IPC] Attached resident VRAM index in %.2f ms (pid=%d, vram=%.1f MB)\n",
                                 impl_->idx_stats.load_ms, desc.owner_pid,
                                 double(impl_->idx_stats.vram_used_bytes) / (1024.0 * 1024.0));
                    return Status::Ok;
                } else {
                    if (p_g1)   (void)gpuIpcCloseMemHandle(p_g1);
                    if (p_sa)   (void)gpuIpcCloseMemHandle(p_sa);
                    if (p_sai)  (void)gpuIpcCloseMemHandle(p_sai);
                    if (p_sais) (void)gpuIpcCloseMemHandle(p_sais);
                    if (p_sj)   (void)gpuIpcCloseMemHandle(p_sj);
                    (void)gpuGetLastError();
                }
            }
        }
    }

    auto t_st0 = std::chrono::steady_clock::now();
    gpuStream_t load_stream = nullptr;
    GPUBIO_GPU_CHECK(gpuStreamCreateWithFlags(&load_stream, gpuStreamNonBlocking));
    constexpr size_t kStageChunk = 4ULL << 20; // Strike 169B: 3 x 4 MiB (12 MiB) pinned ring cuts WSL2 host alloc while saturating 14 GB/s DMA
    uint8_t* stage[3] = {nullptr, nullptr, nullptr};
    gpuEvent_t ev[3] = {nullptr, nullptr, nullptr};
    for (int i = 0; i < 3; ++i) {
        GPUBIO_GPU_CHECK(gpuHostMalloc(&stage[i], kStageChunk, gpuHostMallocWriteCombined));
        GPUBIO_GPU_CHECK(gpuEventCreate(&ev[i]));
    }
    auto t_st1 = std::chrono::steady_clock::now();

    auto cleanup_stage = [&]() {
        (void)gpuStreamSynchronize(load_stream);
        for (int i = 0; i < 3; ++i) {
            if (ev[i]) (void)gpuEventDestroy(ev[i]);
            if (stage[i]) (void)gpuHostFree(stage[i]);
        }
        if (load_stream) (void)gpuStreamDestroy(load_stream);
    };

    // Strike 169B: Single contiguous VRAM slab allocation for FullResident (1 D3DKMTCreateAllocation2 instead of 5)
    if (chosen == ExecTier::FullResident && !ipc_keep_mode) {
        auto align256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
        size_t off_g1   = 0;
        size_t off_sai  = align256(off_g1 + g1_alloc);
        size_t off_sais = align256(off_sai + sai_alloc);
        size_t off_sjdb = align256(off_sais + sai_start_bytes);
        size_t off_sa   = align256(off_sjdb + sjdb_bytes);
        size_t slab_sz  = align256(off_sa + sa_alloc);
        GPUBIO_GPU_CHECK(gpuMalloc(&impl_->d_idx_slab, slab_sz));
        impl_->d_g1         = impl_->d_idx_slab + off_g1;
        impl_->d_sai        = reinterpret_cast<uint64_t*>(impl_->d_idx_slab + off_sai);
        impl_->d_sai_starts = reinterpret_cast<uint64_t*>(impl_->d_idx_slab + off_sais);
        impl_->d_sjdb       = reinterpret_cast<ops::SjdbEntry*>(impl_->d_idx_slab + off_sjdb);
        impl_->d_sa_vram    = reinterpret_cast<uint64_t*>(impl_->d_idx_slab + off_sa);
        impl_->use_hybrid_sa = false;
        impl_->sa_vram_u64_count = sa_alloc / 8;
    } else {
        GPUBIO_GPU_CHECK(gpuMalloc(&impl_->d_g1, g1_alloc));
        GPUBIO_GPU_CHECK(gpuMalloc(&impl_->d_sai, sai_alloc));
        GPUBIO_GPU_CHECK(gpuMalloc(&impl_->d_sai_starts, sai_start_bytes));
        GPUBIO_GPU_CHECK(gpuMalloc(&impl_->d_sjdb, sjdb_bytes));
        if (chosen == ExecTier::FullResident) {
            impl_->use_hybrid_sa = false;
            impl_->sa_vram_u64_count = sa_alloc / 8;
            GPUBIO_GPU_CHECK(gpuMalloc(&impl_->d_sa_vram, sa_alloc));
        }
    }
    auto t_mal1 = std::chrono::steady_clock::now();

    if (h2d_copy_pinned_ring(impl_->d_g1, index.g1_base, index.g1_bytes, stage, ev, kStageChunk, load_stream) != Status::Ok) {
        cleanup_stage(); return Status::DeviceError;
    }
    GPUBIO_GPU_CHECK(gpuMemsetAsync(impl_->d_g1 + index.g1_bytes, 0, g1_alloc - index.g1_bytes, load_stream));

    if (h2d_copy_pinned_ring(impl_->d_sai, index.sai_base, index.sai_bytes, stage, ev, kStageChunk, load_stream) != Status::Ok) {
        cleanup_stage(); return Status::DeviceError;
    }
    GPUBIO_GPU_CHECK(gpuMemsetAsync(reinterpret_cast<uint8_t*>(impl_->d_sai) + index.sai_bytes, 0, sai_alloc - index.sai_bytes, load_stream));

    GPUBIO_GPU_CHECK(gpuMemcpyAsync(impl_->d_sai_starts, index.sai_start_table, sai_start_bytes, gpuMemcpyHostToDevice, load_stream));

    if (!impl_->host_sjdb_copy.empty()) {
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(impl_->d_sjdb, impl_->host_sjdb_copy.data(), sjdb_bytes, gpuMemcpyHostToDevice, load_stream));
    } else {
        ops::SjdbEntry dummy{};
        GPUBIO_GPU_CHECK(gpuMemcpy(impl_->d_sjdb, &dummy, sizeof(ops::SjdbEntry), gpuMemcpyHostToDevice));
    }
    auto t_g1sai1 = std::chrono::steady_clock::now();

    if (chosen == ExecTier::FullResident) {
        if (h2d_copy_pinned_ring(impl_->d_sa_vram, index.sa_base, index.sa_bytes, stage, ev, kStageChunk, load_stream) != Status::Ok) {
            cleanup_stage(); return Status::DeviceError;
        }
        GPUBIO_GPU_CHECK(gpuMemsetAsync(reinterpret_cast<uint8_t*>(impl_->d_sa_vram) + index.sa_bytes, 0, sa_alloc - index.sa_bytes, load_stream));
    } else {
        impl_->use_hybrid_sa = true;
        impl_->sa_vram_u64_count = sa_vram_bytes / 8;
        GPUBIO_GPU_CHECK(gpuHostMalloc(&impl_->h_sa_mapped, sa_alloc, gpuHostMallocMapped));
        std::memcpy(impl_->h_sa_mapped, index.sa_base, index.sa_bytes);
        if (sa_alloc > index.sa_bytes) {
            std::memset(reinterpret_cast<uint8_t*>(impl_->h_sa_mapped) + index.sa_bytes, 0, sa_alloc - index.sa_bytes);
        }
        GPUBIO_GPU_CHECK(gpuHostGetDevicePointer(reinterpret_cast<void**>(&impl_->d_sa_mapped_ptr), impl_->h_sa_mapped, 0));

        if (sa_vram_bytes > 0) {
            GPUBIO_GPU_CHECK(gpuMalloc(&impl_->d_sa_vram, sa_vram_bytes));
            size_t copy_bytes = std::min(sa_vram_bytes, index.sa_bytes);
            GPUBIO_GPU_CHECK(gpuMemcpyAsync(impl_->d_sa_vram, impl_->h_sa_mapped, copy_bytes, gpuMemcpyHostToDevice, load_stream));
            if (sa_vram_bytes > copy_bytes) {
                GPUBIO_GPU_CHECK(gpuMemsetAsync(reinterpret_cast<uint8_t*>(impl_->d_sa_vram) + copy_bytes, 0, sa_vram_bytes - copy_bytes, load_stream));
            }
        }
    }

    cleanup_stage();
    auto t_dma1 = std::chrono::steady_clock::now();
    // Strike 160A: Pre-warm all 4 async slot streams/events/device buffers during background load_index
    // to eliminate the ~450ms lazy allocation bubble on Batches 0..3 inside loopTotal!
    if (std::getenv("GPUBIO_TEST_FORCE_OOM")) { (void)gpuGetLastError(); return Status::DeviceError; }
    for (uint32_t s = 0; s < kAsyncSlots; ++s) {
        if (impl_->slots[s].init() != Status::Ok) { (void)gpuGetLastError(); return Status::DeviceError; }
        if (impl_->slots[s].ensure_capacity(64ULL << 20, 65536U, 80ULL << 20,
                                            true, true, true, impl_->cfg.compact_d2h_pieces) != Status::Ok) {
            (void)gpuGetLastError(); return Status::DeviceError;
        }
    }
    auto t1 = std::chrono::steady_clock::now();

    impl_->idx_stats.active_tier = chosen;
    impl_->idx_stats.sa_vram_bytes = sa_vram_bytes;
    impl_->idx_stats.sa_host_mapped_bytes = (chosen == ExecTier::FullResident) ? 0 : (sa_alloc - sa_vram_bytes);
    impl_->idx_stats.vram_used_bytes = fixed_idx_bytes + sa_vram_bytes;
    impl_->idx_stats.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (ipc_cache_env && ipc_cache_env[0] != '\0' && ipc_keep_mode && chosen == ExecTier::FullResident) {
        GpuIpcIndexDesc desc{};
        desc.magic = kGpuIpcMagic;
        desc.version = kGpuIpcVersion;
        desc.device_id = 0U;
        desc.owner_pid = static_cast<int32_t>(::getpid());
        desc.g1_bytes = index.g1_bytes;
        desc.sa_bytes = index.sa_bytes;
        desc.sai_bytes = index.sai_bytes;
        desc.sai_start_bytes = sai_start_bytes;
        desc.sjdb_bytes = sjdb_bytes;
        desc.fingerprint = idx_fp;
        bool ok = (gpuIpcGetMemHandle(&desc.h_g1, impl_->d_g1) == gpuSuccess) &&
                  (gpuIpcGetMemHandle(&desc.h_sa, impl_->d_sa_vram) == gpuSuccess) &&
                  (gpuIpcGetMemHandle(&desc.h_sai, impl_->d_sai) == gpuSuccess) &&
                  (gpuIpcGetMemHandle(&desc.h_sai_starts, impl_->d_sai_starts) == gpuSuccess) &&
                  (gpuIpcGetMemHandle(&desc.h_sjdb, impl_->d_sjdb) == gpuSuccess);
        if (ok) {
            std::string tmp_path = std::string(ipc_cache_env) + ".tmp";
            FILE* f = std::fopen(tmp_path.c_str(), "wb");
            if (f) {
                std::fwrite(&desc, sizeof(desc), 1, f);
                std::fclose(f);
                ::rename(tmp_path.c_str(), ipc_cache_env);
                std::fprintf(stderr, "[GPUBIO_IPC] Exported resident VRAM index: pid=%d path=%s vram=%.1f MB (load=%.2f ms)\n",
                             desc.owner_pid, ipc_cache_env,
                             double(impl_->idx_stats.vram_used_bytes) / (1024.0 * 1024.0),
                             impl_->idx_stats.load_ms);
                std::fflush(stderr);
                const char* hold_env = std::getenv("GPUBIO_IPC_HOLD_ONLY");
                if (hold_env && std::atoi(hold_env) != 0) {
                    std::signal(SIGTERM, gpubio_ipc_sig_handler);
                    std::signal(SIGINT, gpubio_ipc_sig_handler);
                    while (!g_ipc_stop_flag) { ::pause(); }
                    ::unlink(ipc_cache_env);
                    release();
                    std::_Exit(0);
                }
            }
        } else {
            std::fprintf(stderr, "[GPUBIO_IPC] Export unavailable on this driver/OS (%s); continuing without IPC cache\n",
                         gpuGetErrorString(gpuGetLastError()));
        }
    }

    if (std::getenv("GPUBIO_HIP_PROFILE")) {
        auto ms_diff = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        std::fprintf(stderr, "[HipProfile] load_index total=%.2fms (stage=%.1fms vramAlloc=%.1fms g1+sai=%.1fms sa+sync=%.1fms slots=%.1fms | tier=%d, g1=%.1fM, sa=%.1fM, sai=%.1fM)\n",
                     impl_->idx_stats.load_ms,
                     ms_diff(t_st0, t_st1), ms_diff(t_st1, t_mal1),
                     ms_diff(t_mal1, t_g1sai1), ms_diff(t_g1sai1, t_dma1), ms_diff(t_dma1, t1),
                     int(chosen),
                     double(index.g1_bytes) / (1024.0 * 1024.0),
                     double(index.sa_bytes) / (1024.0 * 1024.0),
                     double(index.sai_bytes) / (1024.0 * 1024.0));
    }
    return Status::Ok;
}

struct GpuKDiag {
    bool enabled = false;
    bool inited = false;
    static constexpr int kN = 12;
    gpuEvent_t ev[kN + 1]{};
    double ms[kN]{};
    uint64_t calls = 0;
    unsigned long long last_mp[8]{};
    const char* names[kN] = {
        "mmp_direct", "cert_contig", "rescue_prim", "mm_prim",
        "compact_mrg", "mmp_merged", "cert_dense", "rescue_mrg",
        "mm_mrg", "compact_pcs", "preresolve_sa", "other"
    };
    GpuKDiag() { enabled = (std::getenv("GPUBIO_GPU_KDIAG") != nullptr); }
    void ensure() {
        if (!inited) {
            for (int i = 0; i <= kN; ++i) (void)gpuEventCreate(&ev[i]);
#if GPUBIO_BACKEND_CUDA
            uint32_t one = 1U;
            (void)cudaMemcpyToSymbol(kernels::g_mm_prof_en, &one, sizeof(one));
#endif
            inited = true;
        }
    }
    ~GpuKDiag() {
        if (!enabled || calls == 0) return;
        double tot = 0.0;
        for (int i = 0; i < kN; ++i) tot += ms[i];
        std::fprintf(stderr, "[GpuKDiag] batches=%llu total=%.2fms |", (unsigned long long)calls, tot);
        for (int i = 0; i < kN; ++i) {
            if (ms[i] > 0.01) std::fprintf(stderr, " %s=%.1fms(%.1f%%)", names[i], ms[i], tot > 0 ? 100.0 * ms[i] / tot : 0.0);
        }
        std::fprintf(stderr, "\n");
        if (last_mp[0] > 0ULL) {
            double ctot = (double)(last_mp[3] + last_mp[4] + last_mp[5] + last_mp[6] + last_mp[7]);
            if (ctot < 1.0) ctot = 1.0;
            std::fprintf(stderr,
                "[MmPrimProf] cand=%llu avg_raw=%.1f avg_win=%.2f | P0_bloom=%.1f%% P1_sa=%.1f%% P1_clust=%.1f%% P2_score=%.1f%% P3_final=%.1f%%\n",
                last_mp[0], (double)last_mp[1] / (double)last_mp[0], (double)last_mp[2] / (double)last_mp[0],
                100.0 * last_mp[3] / ctot, 100.0 * last_mp[4] / ctot, 100.0 * last_mp[5] / ctot,
                100.0 * last_mp[6] / ctot, 100.0 * last_mp[7] / ctot);
        }
    }
};
static GpuKDiag g_gpu_kdiag;

template <typename SaView, bool kSparseD1>
static void dispatch_slot_kernels_impl(
    gpuStream_t stream,
    const ops::IndexMeta& meta,
    const ops::SeedSearchParams& params,
    const BackendConfig& cfg,
    const uint64_t* d_sai_starts,
    const uint8_t* d_g1,
    const uint64_t* d_sai,
    const ops::SjdbEntry* d_sjdb,
    SaView sa_view,
    AsyncSlotState& sl,
    uint32_t num_reads,
    uint32_t prim_n,
    uint32_t merged_off,
    uint32_t merged_n,
    bool split_merged,
    bool use_perm,
    bool do_compact_d2h)
{
    const uint32_t bs_mmp  = cfg.block_size_mmp;
    const uint32_t bs_cert = cfg.block_size_cert;
    const uint32_t v64     = cfg.use_vec64_compare ? 1U : 0U;
#if GPUBIO_BACKEND_CUDA
    static bool s_carveout_set = false;
    if (__builtin_expect(!s_carveout_set, 0)) {
        s_carveout_set = true;
        int carve = cudaSharedmemCarveoutMaxShared;
        if (const char* cv = std::getenv("GPUBIO_MM_CARVEOUT")) {
            int v = std::atoi(cv);
            if (v >= 0 && v <= 100) carve = v;
        }
        (void)cudaFuncSetAttribute(
            (const void*)kernels::star_mmp_certify_multimap_warp_kernel<SaView>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            carve);
        (void)cudaFuncSetAttribute(
            (const void*)kernels::star_mmp_certify_se_multimap_warp_kernel<SaView>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            carve);
        (void)cudaFuncSetAttribute(
            (const void*)kernels::star_mmp_rescue_warp_kernel<SaView>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            carve);
    }
#endif
    const bool kdiag       = __builtin_expect(g_gpu_kdiag.enabled && split_merged, 0);
    if (kdiag) { g_gpu_kdiag.ensure(); (void)gpuEventRecord(g_gpu_kdiag.ev[0], stream); }

    if (split_merged) {
        kernels::KernelDispatchFlags kf1{0U, prim_n, v64, use_perm ? 1U : 0U};
        uint32_t grid1 = (prim_n + bs_mmp - 1U) / bs_mmp;
        kernels::star_mmp_direct_kernel<SaView, kSparseD1><<<grid1, bs_mmp, 0, stream>>>(
            meta, params, d_sai_starts, d_g1,
            sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
            kf1, sl.d_perm, sa_view, d_sai);
        if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[1], stream);

        if (cfg.enable_tier2_certify) {
            (void)gpuMemsetAsync(sl.d_rescue_cnt, 0, 2 * sizeof(uint32_t), stream);
            if (sl.used_mm_loci) {
                (void)gpuMemsetAsync(sl.d_mm_counter, 0, sizeof(uint32_t), stream);
                (void)gpuMemsetAsync(sl.d_mm_cand_cnt, 0, 2 * sizeof(uint32_t), stream);
            }
            kernels::KernelDispatchFlags kf2{0U, prim_n, v64, 0U};
            uint32_t grid2 = (prim_n + bs_cert - 1U) / bs_cert;
            kernels::star_mmp_certify_contig_kernel<<<grid2, bs_cert, 0, stream>>>(
                meta, params, d_g1,
                sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                kf2, sa_view, d_sjdb,
                sl.used_mm_loci ? sl.d_mm_cand_ids : nullptr,
                sl.used_mm_loci ? sl.d_mm_cand_cnt : nullptr,
                sl.d_rescue_ids, sl.d_rescue_cnt);
            if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[2], stream);
            uint32_t grid_res = std::min<uint32_t>(prim_n, 2048U);
            kernels::star_mmp_rescue_warp_kernel<<<grid_res, 32U, 0, stream>>>(
                meta, params, d_g1,
                sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                kf2, sl.d_rescue_cnt, sl.d_rescue_ids, sa_view, d_sjdb);
            if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[3], stream);
            if (sl.used_mm_loci) {
                kernels::star_mmp_compact_mm_cands_kernel<<<grid2, bs_cert, 0, stream>>>(
                    sl.d_len, sl.d_sum, kf2, sl.d_mm_cand_ids, sl.d_mm_cand_cnt);
                uint32_t grid_mm = std::min<uint32_t>(prim_n, 2048U);
                kernels::star_mmp_certify_multimap_warp_kernel<<<grid_mm, 32U, 0, stream>>>(
                    meta, params, d_g1,
                    sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                    kf2, sl.d_mm_cand_cnt, sl.d_mm_cand_ids, sa_view, d_sjdb,
                    sl.d_mm_loci, sl.d_mm_counter, sl.active_mm_cap);
            }
            if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[4], stream);
        } else if (kdiag) {
            for (int k = 2; k <= 4; ++k) (void)gpuEventRecord(g_gpu_kdiag.ev[k], stream);
        }

        (void)gpuMemsetAsync(sl.d_active_count, 0, sizeof(uint32_t), stream);
        kernels::KernelDispatchFlags kf_cmp{merged_off, merged_n, v64, 0U};
        uint32_t grid_cmp = (merged_n + bs_cert - 1U) / bs_cert;
        kernels::star_mmp_compact_merged_kernel<<<grid_cmp, bs_cert, 0, stream>>>(
            params, sl.d_sum, sl.d_parents, kf_cmp, sl.d_active_count, sl.d_active_merged);
        if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[5], stream);

        kernels::KernelDispatchFlags kf3{0U, merged_n, v64, 0U};
        uint32_t grid3 = (merged_n + bs_mmp - 1U) / bs_mmp;
        kernels::star_mmp_merged_dense_kernel<SaView, kSparseD1><<<grid3, bs_mmp, 0, stream>>>(
            meta, params, d_sai_starts, d_g1,
            sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
            kf3, sl.d_active_count, sl.d_active_merged, sa_view, d_sai);
        if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[6], stream);

        if (cfg.enable_tier2_certify) {
            (void)gpuMemsetAsync(sl.d_rescue_cnt, 0, 2 * sizeof(uint32_t), stream);
            uint32_t grid3c = (merged_n + bs_cert - 1U) / bs_cert;
            kernels::star_mmp_certify_dense_kernel<<<grid3c, bs_cert, 0, stream>>>(
                meta, params, d_g1,
                sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                kf3, sl.d_active_count, sl.d_active_merged, sa_view, d_sjdb,
                sl.d_rescue_ids, sl.d_rescue_cnt);
            if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[7], stream);
            uint32_t grid_res3 = std::min<uint32_t>(merged_n, 2048U);
            kernels::star_mmp_rescue_warp_kernel<<<grid_res3, 32U, 0, stream>>>(
                meta, params, d_g1,
                sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                kf3, sl.d_rescue_cnt, sl.d_rescue_ids, sa_view, d_sjdb);
            if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[8], stream);
            if (sl.used_mm_loci) {
                (void)gpuMemsetAsync(sl.d_mm_cand_cnt, 0, 2 * sizeof(uint32_t), stream);
                kernels::star_mmp_compact_se_mm_cands_kernel<<<grid3c, bs_cert, 0, stream>>>(
                    sl.d_active_count, sl.d_active_merged, sl.d_len, sl.d_sum,
                    sl.d_mm_cand_ids, sl.d_mm_cand_cnt);
                uint32_t grid_mm3 = std::min<uint32_t>(merged_n, 2048U);
                kernels::star_mmp_certify_se_multimap_warp_kernel<<<grid_mm3, 32U, 0, stream>>>(
                    meta, params, d_g1,
                    sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                    kf3, sl.d_mm_cand_cnt, sl.d_mm_cand_ids, sa_view, d_sjdb,
                    sl.d_mm_loci, sl.d_mm_counter, sl.active_mm_cap);
            }
            if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[9], stream);
        } else if (kdiag) {
            for (int k = 7; k <= 9; ++k) (void)gpuEventRecord(g_gpu_kdiag.ev[k], stream);
        }
    } else {
        kernels::KernelDispatchFlags kf1{0U, num_reads, v64, use_perm ? 1U : 0U};
        uint32_t grid1 = (num_reads + bs_mmp - 1U) / bs_mmp;
        kernels::star_mmp_direct_kernel<SaView, kSparseD1><<<grid1, bs_mmp, 0, stream>>>(
            meta, params, d_sai_starts, d_g1,
            sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
            kf1, sl.d_perm, sa_view, d_sai);

        if (cfg.enable_tier2_certify) {
            (void)gpuMemsetAsync(sl.d_rescue_cnt, 0, 2 * sizeof(uint32_t), stream);
            if (sl.used_mm_loci) {
                (void)gpuMemsetAsync(sl.d_mm_counter, 0, sizeof(uint32_t), stream);
                (void)gpuMemsetAsync(sl.d_mm_cand_cnt, 0, 2 * sizeof(uint32_t), stream);
            }
            kernels::KernelDispatchFlags kf2{0U, num_reads, v64, 0U};
            uint32_t grid2 = (num_reads + bs_cert - 1U) / bs_cert;
            kernels::star_mmp_certify_contig_kernel<<<grid2, bs_cert, 0, stream>>>(
                meta, params, d_g1,
                sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                kf2, sa_view, d_sjdb,
                sl.used_mm_loci ? sl.d_mm_cand_ids : nullptr,
                sl.used_mm_loci ? sl.d_mm_cand_cnt : nullptr,
                sl.d_rescue_ids, sl.d_rescue_cnt);
            uint32_t grid_res = std::min<uint32_t>(num_reads, 2048U);
            kernels::star_mmp_rescue_warp_kernel<<<grid_res, 32U, 0, stream>>>(
                meta, params, d_g1,
                sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                kf2, sl.d_rescue_cnt, sl.d_rescue_ids, sa_view, d_sjdb);
            if (sl.used_mm_loci) {
                kernels::star_mmp_compact_mm_cands_kernel<<<grid2, bs_cert, 0, stream>>>(
                    sl.d_len, sl.d_sum, kf2, sl.d_mm_cand_ids, sl.d_mm_cand_cnt);
                uint32_t grid_mm = std::min<uint32_t>(num_reads, 2048U);
                kernels::star_mmp_certify_multimap_warp_kernel<<<grid_mm, 32U, 0, stream>>>(
                    meta, params, d_g1,
                    sl.d_seq, sl.d_off, sl.d_len, sl.d_pieces, sl.d_sum,
                    kf2, sl.d_mm_cand_cnt, sl.d_mm_cand_ids, sa_view, d_sjdb,
                    sl.d_mm_loci, sl.d_mm_counter, sl.active_mm_cap);
            }
        }
    }

    if (do_compact_d2h) {
        (void)gpuMemsetAsync(sl.d_compact_count, 0, sizeof(uint32_t), stream);
        uint32_t grid_c = (num_reads + bs_cert - 1U) / bs_cert;
        uint32_t gap_s = split_merged ? prim_n : num_reads;
        uint32_t gap_e = split_merged ? merged_off : num_reads;
        kernels::star_mmp_compact_pieces_kernel<<<grid_c, bs_cert, 0, stream>>>(
            sl.d_pieces, sl.d_sum, num_reads, params.max_seeds_per_read,
            cfg.skip_certified_d2h ? 1U : 0U, gap_s, gap_e,
            sl.d_compact_count, sl.d_compact_off, sl.d_compact_pieces);
    }
    if (kdiag) (void)gpuEventRecord(g_gpu_kdiag.ev[10], stream);
    if (sl.used_pre_sa) {
        (void)gpuMemsetAsync(sl.d_pre_sa_count, 0, sizeof(uint32_t), stream);
        uint32_t grid_p = (num_reads + bs_cert - 1U) / bs_cert;
        uint32_t gap_s = split_merged ? prim_n : num_reads;
        uint32_t gap_e = split_merged ? merged_off : num_reads;
        kernels::star_mmp_preresolve_sa_kernel<<<grid_p, bs_cert, 0, stream>>>(
            meta, sl.d_pieces, sl.d_sum, num_reads, params.max_seeds_per_read,
            gap_s, gap_e, sa_view,
            sl.d_pre_sa_count, sl.d_pre_sa_off, sl.d_pre_sa, sl.active_pre_sa_cap);
    }
    if (kdiag) {
        (void)gpuEventRecord(g_gpu_kdiag.ev[11], stream);
        (void)gpuEventSynchronize(g_gpu_kdiag.ev[11]);
        for (int k = 0; k < 11; ++k) {
            float dt = 0.0f;
            (void)gpuEventElapsedTime(&dt, g_gpu_kdiag.ev[k], g_gpu_kdiag.ev[k + 1]);
            g_gpu_kdiag.ms[k] += (double)dt;
        }
#if GPUBIO_BACKEND_CUDA
        (void)cudaMemcpyFromSymbol(g_gpu_kdiag.last_mp, kernels::g_mm_prof, sizeof(g_gpu_kdiag.last_mp));
#endif
        g_gpu_kdiag.calls++;
    }
}

template <typename SaView>
static void dispatch_slot_kernels(
    gpuStream_t stream,
    const ops::IndexMeta& meta,
    const ops::SeedSearchParams& params,
    const BackendConfig& cfg,
    const uint64_t* d_sai_starts,
    const uint8_t* d_g1,
    const uint64_t* d_sai,
    const ops::SjdbEntry* d_sjdb,
    SaView sa_view,
    AsyncSlotState& sl,
    uint32_t num_reads,
    uint32_t prim_n,
    uint32_t merged_off,
    uint32_t merged_n,
    bool split_merged,
    bool use_perm,
    bool do_compact_d2h)
{
    if (meta.sa_sparse_d <= 1U) {
        dispatch_slot_kernels_impl<SaView, true>(
            stream, meta, params, cfg, d_sai_starts, d_g1, d_sai, d_sjdb,
            sa_view, sl, num_reads, prim_n, merged_off, merged_n, split_merged, use_perm, do_compact_d2h);
    } else {
        dispatch_slot_kernels_impl<SaView, false>(
            stream, meta, params, cfg, d_sai_starts, d_g1, d_sai, d_sjdb,
            sa_view, sl, num_reads, prim_n, merged_off, merged_n, split_merged, use_perm, do_compact_d2h);
    }
}

Status CudaHipAlignBackend::submit_seeds_batch_async(uint32_t slot_id,
                                                     const ReadBatchView& batch,
                                                     const ops::SeedSearchParams& params,
                                                     SeedBatchOutput& out) {
    if (!impl_->index_loaded || slot_id >= kAsyncSlots) return Status::InvalidArgument;
    if (batch.num_reads == 0) return Status::Ok;
    if (!impl_->gpu_available) return Status::FallbackToCpu;

    AsyncSlotState& sl = impl_->slots[slot_id];
    Status st = sl.init();
    if (st != Status::Ok) { sl.in_flight = false; (void)gpuGetLastError(); return st; }

    const size_t pieces_bytes = size_t(batch.num_reads) * size_t(params.max_seeds_per_read) * sizeof(ops::SeedPiece);
    const size_t sum_bytes    = size_t(batch.num_reads) * sizeof(ops::ReadSeedSummary);
    const size_t u32_bytes    = size_t(batch.num_reads) * sizeof(uint32_t);

    const uint32_t m_off_cand = (batch.merged_query_offset > 0) ? batch.merged_query_offset : batch.num_primary_reads;
    const bool split_merged = (batch.num_primary_reads > 0) &&
                              (m_off_cand >= batch.num_primary_reads) &&
                              (m_off_cand < batch.num_reads) &&
                              (batch.merged_parents != nullptr);
    const uint32_t prim_n   = split_merged ? batch.num_primary_reads : batch.num_reads;
    const uint32_t merged_n = split_merged ? (batch.num_reads - m_off_cand) : 0U;

    const bool has_ext_perm   = (batch.read_perm != nullptr);
    const bool do_int_perm    = !has_ext_perm && impl_->cfg.use_radix_perm && (prim_n >= 2048);
    const bool use_perm       = has_ext_perm || do_int_perm;
    const bool do_compact_d2h = impl_->cfg.compact_d2h_pieces &&
                                (out.compact_pieces != nullptr) &&
                                (out.compact_offsets != nullptr);

    st = sl.ensure_capacity(batch.seq_flat_bytes, batch.num_reads, pieces_bytes,
                            !batch.host_pinned, !out.host_pinned, do_int_perm, do_compact_d2h);
    if (st != Status::Ok) { sl.in_flight = false; (void)gpuGetLastError(); return st; }

    sl.active_sort_ms = 0.0;
    const uint8_t*  src_seq     = batch.seq_flat;
    const uint32_t* src_off     = batch.read_offsets;
    const uint32_t* src_len     = batch.read_lengths;
    const uint32_t* src_parents = batch.merged_parents;
    const uint32_t* src_perm    = batch.read_perm;

    if (!batch.host_pinned) {
        std::memcpy(sl.h_seq, batch.seq_flat, batch.seq_flat_bytes);
        std::memset(sl.h_seq + batch.seq_flat_bytes, 0, 16);
        std::memcpy(sl.h_off, batch.read_offsets, u32_bytes);
        std::memcpy(sl.h_len, batch.read_lengths, u32_bytes);
        src_seq = sl.h_seq;
        src_off = sl.h_off;
        src_len = sl.h_len;
        if (split_merged) {
            std::memcpy(sl.h_parents, batch.merged_parents, u32_bytes);
            src_parents = sl.h_parents;
        }
        if (has_ext_perm) {
            std::memcpy(sl.h_perm, batch.read_perm, size_t(prim_n) * sizeof(uint32_t));
            src_perm = sl.h_perm;
        }
    }

    if (do_int_perm) {
        auto s0 = std::chrono::steady_clock::now();
        build_12mer_radix_perm(batch, prim_n, sl.h_perm, sl.keys_scratch);
        auto s1 = std::chrono::steady_clock::now();
        sl.active_sort_ms = std::chrono::duration<double, std::milli>(s1 - s0).count();
        src_perm = sl.h_perm;
    }

    GPUBIO_GPU_CHECK(gpuEventRecord(sl.ev_start, sl.stream));
    GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.d_seq, src_seq, batch.seq_flat_bytes + 16, gpuMemcpyHostToDevice, sl.stream));
    GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.d_off, src_off, u32_bytes, gpuMemcpyHostToDevice, sl.stream));
    GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.d_len, src_len, u32_bytes, gpuMemcpyHostToDevice, sl.stream));
    if (split_merged) {
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.d_parents, src_parents, u32_bytes, gpuMemcpyHostToDevice, sl.stream));
    }
    if (use_perm) {
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.d_perm, src_perm, size_t(prim_n) * sizeof(uint32_t), gpuMemcpyHostToDevice, sl.stream));
    }
    GPUBIO_GPU_CHECK(gpuEventRecord(sl.ev_h2d_done, sl.stream));

    // s173A: Serialize only compute phases across slots (H2D of slot N+1 and D2H of slot N still overlap compute!)
    static const bool unordered_streams = (std::getenv("GPUBIO_UNORDERED_STREAMS") != nullptr);
    if (!unordered_streams && impl_->last_submitted_kernel_ev != nullptr && impl_->last_submitted_kernel_ev != sl.ev_kernel_done) {
        GPUBIO_GPU_CHECK(gpuStreamWaitEvent(sl.stream, impl_->last_submitted_kernel_ev, 0));
    }
    GPUBIO_GPU_CHECK(gpuEventRecord(sl.ev_kern_start, sl.stream));

    sl.used_mm_loci      = (out.mm_loci != nullptr && out.mm_loci_cap > 0U);
    sl.active_mm_cap     = sl.used_mm_loci ? std::min<uint32_t>(out.mm_loci_cap, ops::kMaxMultimapLociPerSlot) : 0U;
    sl.used_pre_sa       = (out.pre_sa != nullptr && out.pre_sa_offsets != nullptr && out.pre_sa_cap > 0U);
    sl.active_pre_sa_cap = sl.used_pre_sa ? std::min<uint32_t>(out.pre_sa_cap, kMaxPreSaPerSlot) : 0U;

    if (!impl_->use_hybrid_sa) {
        ops::DirectArrayView sa_view{impl_->d_sa_vram};
        dispatch_slot_kernels(
            sl.stream, impl_->host_idx.meta, params, impl_->cfg,
            impl_->d_sai_starts, impl_->d_g1, impl_->d_sai, impl_->d_sjdb,
            sa_view, sl, batch.num_reads, prim_n, m_off_cand, merged_n, split_merged, use_perm, do_compact_d2h);
    } else {
        ops::HybridSaArrayView sa_view{impl_->d_sa_vram, impl_->d_sa_mapped_ptr, impl_->sa_vram_u64_count};
        dispatch_slot_kernels(
            sl.stream, impl_->host_idx.meta, params, impl_->cfg,
            impl_->d_sai_starts, impl_->d_g1, impl_->d_sai, impl_->d_sjdb,
            sa_view, sl, batch.num_reads, prim_n, m_off_cand, merged_n, split_merged, use_perm, do_compact_d2h);
    }
    GPUBIO_GPU_CHECK(gpuGetLastError());
    GPUBIO_GPU_CHECK(gpuEventRecord(sl.ev_kernel_done, sl.stream));
    impl_->last_submitted_kernel_ev = sl.ev_kernel_done;

    ops::ReadSeedSummary* dst_sum = out.host_pinned ? out.summaries : sl.h_sum;
    GPUBIO_GPU_CHECK(gpuMemcpyAsync(dst_sum, sl.d_sum, sum_bytes, gpuMemcpyDeviceToHost, sl.stream));
    uint32_t spec_mm_loci = 0U;
    if (sl.used_mm_loci) {
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.h_mm_counter, sl.d_mm_counter, sizeof(uint32_t), gpuMemcpyDeviceToHost, sl.stream));
        uint32_t hwm_mm = impl_->hwm_mm_loci.load(std::memory_order_relaxed);
        uint32_t want_mm = (hwm_mm > 0U) ? (hwm_mm + (hwm_mm >> 3) + 2048U) : 32768U;
        spec_mm_loci = std::min<uint32_t>(sl.active_mm_cap, want_mm);
        if (spec_mm_loci > 0U) {
            ops::FastMultimapLocus* dst_mm = out.host_pinned ? out.mm_loci : sl.h_mm_loci;
            GPUBIO_GPU_CHECK(gpuMemcpyAsync(dst_mm, sl.d_mm_loci,
                                            size_t(spec_mm_loci) * sizeof(ops::FastMultimapLocus),
                                            gpuMemcpyDeviceToHost, sl.stream));
        }
    }
    uint32_t spec_pre_sa = 0U;
    if (sl.used_pre_sa) {
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.h_pre_sa_count, sl.d_pre_sa_count, sizeof(uint32_t), gpuMemcpyDeviceToHost, sl.stream));
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(out.pre_sa_offsets, sl.d_pre_sa_off, u32_bytes, gpuMemcpyDeviceToHost, sl.stream));
        uint32_t hwm_ps = impl_->hwm_pre_sa.load(std::memory_order_relaxed);
        uint32_t want_ps = (hwm_ps > 0U) ? (hwm_ps + (hwm_ps >> 3) + 16384U) : 1000000U;
        spec_pre_sa = std::min<uint32_t>(sl.active_pre_sa_cap, want_ps);
        if (spec_pre_sa > 0U) {
            GPUBIO_GPU_CHECK(gpuMemcpyAsync(out.pre_sa, sl.d_pre_sa,
                                            size_t(spec_pre_sa) * sizeof(uint64_t),
                                            gpuMemcpyDeviceToHost, sl.stream));
        }
    }
    if (split_merged) {
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.h_active_count, sl.d_active_count, sizeof(uint32_t), gpuMemcpyDeviceToHost, sl.stream));
    }
    uint32_t spec_seeds = 0U;
    if (do_compact_d2h) {
        uint32_t* dst_coff = out.host_pinned ? out.compact_offsets : sl.h_compact_off;
        ops::SeedPiece* dst_cp = out.host_pinned ? out.compact_pieces : sl.h_pieces;
        uint64_t max_total = uint64_t(batch.num_reads) * uint64_t(params.max_seeds_per_read);
        uint32_t hwm_cs = impl_->hwm_compact_seeds.load(std::memory_order_relaxed);
        uint64_t spec_cap  = (hwm_cs > 0U) ? (uint64_t(hwm_cs) + uint64_t(hwm_cs >> 3) + 8192ULL)
                                           : (uint64_t(batch.num_reads) * (impl_->cfg.skip_certified_d2h ? 10ULL : 18ULL));
        spec_seeds = static_cast<uint32_t>(std::min(max_total, spec_cap));
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(dst_coff, sl.d_compact_off, u32_bytes, gpuMemcpyDeviceToHost, sl.stream));
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(sl.h_compact_count, sl.d_compact_count, sizeof(uint32_t), gpuMemcpyDeviceToHost, sl.stream));
        if (spec_seeds > 0U) {
            GPUBIO_GPU_CHECK(gpuMemcpyAsync(dst_cp, sl.d_compact_pieces,
                                            size_t(spec_seeds) * sizeof(ops::SeedPiece),
                                            gpuMemcpyDeviceToHost, sl.stream));
        }
    } else {
        ops::SeedPiece* dst_pcs = out.host_pinned ? out.pieces_flat : sl.h_pieces;
        GPUBIO_GPU_CHECK(gpuMemcpyAsync(dst_pcs, sl.d_pieces, pieces_bytes, gpuMemcpyDeviceToHost, sl.stream));
    }
    GPUBIO_GPU_CHECK(gpuEventRecord(sl.ev_d2h_done, sl.stream));

    sl.active_num_reads   = batch.num_reads;
    sl.active_max_seeds   = params.max_seeds_per_read;
    sl.active_spec_seeds   = spec_seeds;
    sl.active_spec_mm_loci = spec_mm_loci;
    sl.active_spec_pre_sa  = spec_pre_sa;
    sl.caller_out_pinned  = out.host_pinned;
    sl.used_merged_split  = split_merged;
    sl.used_compact_d2h   = do_compact_d2h;
    sl.in_flight          = true;
    return Status::Ok;
}

Status CudaHipAlignBackend::wait_async_slot(uint32_t slot_id, SeedBatchOutput& out) {
    if (slot_id >= kAsyncSlots) return Status::InvalidArgument;
    AsyncSlotState& sl = impl_->slots[slot_id];
    if (!sl.in_flight) return Status::FallbackToCpu;

    GPUBIO_GPU_CHECK(gpuEventSynchronize(sl.ev_d2h_done));

    uint32_t compact_n = 0;
    uint32_t mm_n = 0;
    bool need_d2h2 = false;
    if (sl.used_compact_d2h) {
        compact_n = *sl.h_compact_count;
        if (compact_n > sl.active_spec_seeds) {
            ops::SeedPiece* dst_cp = sl.caller_out_pinned ? out.compact_pieces : sl.h_pieces;
            uint32_t extra = compact_n - sl.active_spec_seeds;
            GPUBIO_GPU_CHECK(gpuMemcpyAsync(dst_cp + sl.active_spec_seeds,
                                            sl.d_compact_pieces + sl.active_spec_seeds,
                                            size_t(extra) * sizeof(ops::SeedPiece),
                                            gpuMemcpyDeviceToHost, sl.stream));
            need_d2h2 = true;
        }
    }
    uint32_t pre_sa_n = 0;
    if (sl.used_mm_loci) {
        mm_n = std::min<uint32_t>(*sl.h_mm_counter, sl.active_mm_cap);
        if (mm_n > sl.active_spec_mm_loci) {
            ops::FastMultimapLocus* dst_mm = sl.caller_out_pinned ? out.mm_loci : sl.h_mm_loci;
            uint32_t extra = mm_n - sl.active_spec_mm_loci;
            GPUBIO_GPU_CHECK(gpuMemcpyAsync(dst_mm + sl.active_spec_mm_loci,
                                            sl.d_mm_loci + sl.active_spec_mm_loci,
                                            size_t(extra) * sizeof(ops::FastMultimapLocus),
                                            gpuMemcpyDeviceToHost, sl.stream));
            need_d2h2 = true;
        }
    }
    if (sl.used_pre_sa) {
        pre_sa_n = std::min<uint32_t>(*sl.h_pre_sa_count, sl.active_pre_sa_cap);
        if (pre_sa_n > sl.active_spec_pre_sa) {
            uint32_t extra = pre_sa_n - sl.active_spec_pre_sa;
            GPUBIO_GPU_CHECK(gpuMemcpyAsync(out.pre_sa + sl.active_spec_pre_sa,
                                            sl.d_pre_sa + sl.active_spec_pre_sa,
                                            size_t(extra) * sizeof(uint64_t),
                                            gpuMemcpyDeviceToHost, sl.stream));
            need_d2h2 = true;
        }
    }
    if (need_d2h2) {
        GPUBIO_GPU_CHECK(gpuEventRecord(sl.ev_d2h2_done, sl.stream));
        GPUBIO_GPU_CHECK(gpuEventSynchronize(sl.ev_d2h2_done));
    }
    sl.in_flight = false;

    // s173A: Update adaptive D2H high-water marks to eliminate need_d2h2 & excess PCIe traffic
    auto bump_hwm = [](std::atomic<uint32_t>& hwm, uint32_t v) {
        uint32_t cur = hwm.load(std::memory_order_relaxed);
        while (v > cur && !hwm.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
    };
    if (sl.used_compact_d2h) bump_hwm(impl_->hwm_compact_seeds, compact_n);
    if (sl.used_mm_loci)     bump_hwm(impl_->hwm_mm_loci, mm_n);
    if (sl.used_pre_sa)      bump_hwm(impl_->hwm_pre_sa, pre_sa_n);

    float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f, tot_ms = 0.0f;
    (void)gpuEventElapsedTime(&h2d_ms, sl.ev_start, sl.ev_h2d_done);
    (void)gpuEventElapsedTime(&kern_ms, sl.ev_kern_start, sl.ev_kernel_done);
    (void)gpuEventElapsedTime(&d2h_ms, sl.ev_kernel_done, sl.ev_d2h_done);
    (void)gpuEventElapsedTime(&tot_ms, sl.ev_start, sl.ev_d2h_done);

    if (!sl.caller_out_pinned) {
        std::memcpy(out.summaries, sl.h_sum, sl.active_num_reads * sizeof(ops::ReadSeedSummary));
        if (sl.used_compact_d2h) {
            std::memcpy(out.compact_offsets, sl.h_compact_off, sl.active_num_reads * sizeof(uint32_t));
            if (compact_n > 0) {
                std::memcpy(out.compact_pieces, sl.h_pieces, size_t(compact_n) * sizeof(ops::SeedPiece));
            }
        } else {
            for (uint32_t r = 0; r < sl.active_num_reads; ++r) {
                uint32_t np = sl.h_sum[r].n_p;
                if (np > 0) {
                    std::memcpy(out.pieces_flat + size_t(r) * sl.active_max_seeds,
                                sl.h_pieces + size_t(r) * sl.active_max_seeds,
                                size_t(np) * sizeof(ops::SeedPiece));
                }
            }
        }
        if (sl.used_mm_loci && mm_n > 0U) {
            std::memcpy(out.mm_loci, sl.h_mm_loci, size_t(mm_n) * sizeof(ops::FastMultimapLocus));
        }
    }

    out.used_gpu           = true;
    out.last_h2d_ms        = double(h2d_ms);
    out.last_kernel_ms     = double(kern_ms);
    out.last_d2h_ms        = double(d2h_ms);
    out.last_total_gpu_ms  = double(tot_ms);
    out.last_sort_ms       = sl.active_sort_ms;
    out.last_active_merged = sl.used_merged_split ? *sl.h_active_count : 0U;
    out.last_compact_seeds = compact_n;
    out.last_mm_loci       = mm_n;
    out.last_pre_sa        = pre_sa_n;
    return Status::Ok;
}

Status CudaHipAlignBackend::search_seeds_batch(const ReadBatchView& batch,
                                               const ops::SeedSearchParams& params,
                                               SeedBatchOutput& out,
                                               bool allow_cpu_fallback) {
    if (!impl_->index_loaded) return Status::InvalidArgument;
    if (batch.num_reads == 0) return Status::Ok;

    Status st = submit_seeds_batch_async(0, batch, params, out);
    if (st == Status::Ok) {
        st = wait_async_slot(0, out);
        if (st == Status::Ok) return Status::Ok;
    }
    if (!allow_cpu_fallback) return Status::FallbackToCpu;

    out.used_gpu = false;
    std::vector<uint64_t> cpu_seq((batch.seq_flat_bytes + 24) / 8, 0ULL);
    std::memcpy(cpu_seq.data(), batch.seq_flat, batch.seq_flat_bytes);
    const auto* seq_base = reinterpret_cast<const uint8_t*>(cpu_seq.data());

    ops::DirectArrayView sa_v{reinterpret_cast<const uint64_t*>(impl_->host_idx.sa_base)};
    ops::DirectArrayView sai_v{reinterpret_cast<const uint64_t*>(impl_->host_idx.sai_base) + impl_->host_idx.meta.sai_u64_offset};

    #pragma omp parallel for schedule(dynamic, 64)
    for (uint32_t r = 0; r < batch.num_reads; ++r) {
        ops::SeedPiece* seed_out = out.pieces_flat + uint64_t(r) * uint64_t(params.max_seeds_per_read);
        ops::ReadSeedSummary sum{};
        ops::map_one_read_seeds_ex_t(
            impl_->host_idx.meta, params, impl_->host_idx.g1_base,
            sa_v, sai_v, impl_->host_idx.sai_start_table,
            seq_base, batch.read_offsets[r], batch.read_lengths[r],
            impl_->cfg.use_vec64_compare, seed_out, sum,
            impl_->cfg.enable_tier2_certify, impl_->host_idx.sjdb_table);
        out.summaries[r] = sum;
    }
    return Status::Ok;
}

void CudaHipAlignBackend::release() {
    impl_->last_submitted_kernel_ev = nullptr;
    impl_->hwm_compact_seeds.store(0U, std::memory_order_relaxed);
    impl_->hwm_mm_loci.store(0U, std::memory_order_relaxed);
    impl_->hwm_pre_sa.store(0U, std::memory_order_relaxed);
    for (uint32_t i = 0; i < kAsyncSlots; ++i) {
        impl_->slots[i].destroy();
    }
    if (impl_->d_idx_slab) {
        (void)gpuFree(impl_->d_idx_slab);
        impl_->d_idx_slab = nullptr;
        impl_->d_g1 = nullptr;
        impl_->d_sa_vram = nullptr;
        impl_->d_sai = nullptr;
        impl_->d_sai_starts = nullptr;
        impl_->d_sjdb = nullptr;
    } else {
        auto release_dev = [&](void* ptr) {
            if (!ptr) return;
            if (impl_->ipc_attached) (void)gpuIpcCloseMemHandle(ptr);
            else (void)gpuFree(ptr);
        };
        release_dev(impl_->d_g1); impl_->d_g1 = nullptr;
        release_dev(impl_->d_sa_vram); impl_->d_sa_vram = nullptr;
        release_dev(impl_->d_sai); impl_->d_sai = nullptr;
        release_dev(impl_->d_sai_starts); impl_->d_sai_starts = nullptr;
        release_dev(impl_->d_sjdb); impl_->d_sjdb = nullptr;
    }
    impl_->ipc_attached = false;
    if (impl_->h_sa_mapped) { (void)gpuHostFree(impl_->h_sa_mapped); impl_->h_sa_mapped = nullptr; }
    impl_->d_sa_mapped_ptr = nullptr;
    impl_->sa_vram_u64_count = 0;
    impl_->use_hybrid_sa = false;
    impl_->index_loaded = false;
}

} // namespace cuda_hip
} // namespace gpubio
