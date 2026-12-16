#ifndef GPUBIO_DIFF_DUMP_H
#define GPUBIO_DIFF_DUMP_H

// Optional per-read mapping-signature dump for CPU-vs-GPU parity debugging.
//
// Build with:  backend/cuda_hip/scripts/build_star_gpu.sh --parity-dump ...
// Run with:    GPUBIO_DIFF_DUMP=/path/SRR.bin GPUBIO_DIFF_READS=<input_reads+2>
//              (works with --useMetal Yes = GPU path and --useMetal No = CPU path)
//
// The file is an array indexed by ReadAlign::iReadAll; each slot is a 16-byte
// record {uint32 nTr; int32 unmapType; uint64 sig}. Slots are pre-filled with
// 0xFF so unwritten entries are visible. Compare with compare_diff_dump.py.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

struct GpubioDiffRecord {
    uint32_t nTr;
    int32_t  unmap;
    uint64_t sig;
};
static_assert(sizeof(GpubioDiffRecord) == 16, "GpubioDiffRecord must be 16 bytes");

struct GpubioDiffState {
    uint8_t* base = nullptr;
    uint64_t cap = 0;
};

static inline const GpubioDiffState& gpubio_diff_state() {
    static GpubioDiffState st;
    static std::once_flag once;
    std::call_once(once, [&]() {
        const char* path = std::getenv("GPUBIO_DIFF_DUMP");
        if (path == nullptr || path[0] == '\0') return;
        const char* cap_env = std::getenv("GPUBIO_DIFF_READS");
        if (cap_env == nullptr || cap_env[0] == '\0') {
            std::fprintf(stderr, "[DiffDump] GPUBIO_DIFF_READS is required with GPUBIO_DIFF_DUMP\n");
            return;
        }
        char* endp = nullptr;
        const unsigned long long cap = std::strtoull(cap_env, &endp, 10);
        if (endp == cap_env || *endp != '\0' || cap == 0ULL) {
            std::fprintf(stderr, "[DiffDump] invalid GPUBIO_DIFF_READS='%s'\n", cap_env);
            return;
        }
        if (cap > (SIZE_MAX / sizeof(GpubioDiffRecord))) {
            std::fprintf(stderr, "[DiffDump] capacity too large: %llu\n", cap);
            return;
        }
        const size_t bytes = static_cast<size_t>(cap) * sizeof(GpubioDiffRecord);
        const int fd = ::open(path, O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) {
            std::perror("[DiffDump] open");
            return;
        }
        if (::ftruncate(fd, static_cast<off_t>(bytes)) != 0) {
            std::perror("[DiffDump] ftruncate");
            ::close(fd);
            return;
        }
        void* map = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (map == MAP_FAILED) {
            std::perror("[DiffDump] mmap");
            return;
        }
        std::memset(map, 0xFF, bytes);
        st.base = static_cast<uint8_t*>(map);
        st.cap = static_cast<uint64_t>(cap);
        std::fprintf(stderr, "[DiffDump] enabled path=%s slots=%llu rec=%zu\n",
                     path, cap, sizeof(GpubioDiffRecord));
    });
    return st;
}

static inline uint64_t gpubio_diff_mix(uint64_t h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

static inline void gpubio_diff_write_record(uint64_t idx, uint32_t nTr,
                                            int32_t unmap, uint64_t sig) {
    const GpubioDiffState& st = gpubio_diff_state();
    if (st.base == nullptr || idx >= st.cap) return;
    GpubioDiffRecord rec{nTr, unmap, sig};
    std::memcpy(st.base + idx * sizeof(GpubioDiffRecord), &rec, sizeof(GpubioDiffRecord));
}

#endif // GPUBIO_DIFF_DUMP_H
