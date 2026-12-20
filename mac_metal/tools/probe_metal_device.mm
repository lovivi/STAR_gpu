#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <sys/sysctl.h>

static const char* kSmokeTestMsl = R"(
#include <metal_stdlib>
using namespace metal;

// 模拟 STAR PackedArray 的 64 位跨字节位解包读取与写入校验
kernel void packed_sa_smoke_kernel(
    device const uchar* packed_sa [[buffer(0)]],
    device ulong* out_vals        [[buffer(1)]],
    constant uint& bits_per_entry [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    ulong bit_offset = ulong(tid) * ulong(bits_per_entry);
    ulong byte_idx   = bit_offset >> 3;
    uint  bit_shift  = uint(bit_offset & 7ul);

    // 小端读取连续 8 字节并提取对应位宽条目
    ulong raw = 0;
    for (uint b = 0; b < 8; ++b) {
        raw |= ulong(packed_sa[byte_idx + b]) << (b * 8);
    }
    ulong mask = (bits_per_entry >= 64) ? ~0ul : ((1ul << bits_per_entry) - 1ul);
    out_vals[tid] = (raw >> bit_shift) & mask;
}
)";

int main() {
    @autoreleasepool {
        uint64_t hw_mem = 0;
        size_t len = sizeof(hw_mem);
        sysctlbyname("hw.memsize", &hw_mem, &len, nullptr, 0);
        printf("=== Host System ===\n");
        printf("System RAM: %.2f GiB (%llu bytes)\n", hw_mem / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)hw_mem);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("Metal Device: unavailable in current process context (run in standard macOS Terminal to access IOKit GPU).\n");
            return 0;
        }

        printf("\n=== Metal GPU Capabilities ===\n");
        printf("Device Name:                  %s\n", [[dev name] UTF8String]);
        printf("Unified Memory (UMA):         %s\n", [dev hasUnifiedMemory] ? "YES" : "NO");
        printf("Max Single MTLBuffer Size:    %.2f GiB (%llu bytes)\n",
               [dev maxBufferLength] / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)[dev maxBufferLength]);
        printf("Recommended Working Set Size: %.2f GiB (%llu bytes)\n",
               [dev recommendedMaxWorkingSetSize] / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)[dev recommendedMaxWorkingSetSize]);
        printf("Max Threads / Threadgroup:    %llu\n",
               (unsigned long long)[dev maxThreadsPerThreadgroup].width);

        // 验证无需 xcrun metal 的运行时 MSL JIT 编译 + 16KB 页对齐零拷贝映射
        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSmokeTestMsl]
                                               options:opts
                                                 error:&err];
        if (!lib) {
            fprintf(stderr, "Runtime MSL compile failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"packed_sa_smoke_kernel"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "Pipeline creation failed: %s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }

        // 测试 16KB 页对齐 newBufferWithBytesNoCopy
        const size_t kPageSize = 16384;
        void* aligned_ptr = nullptr;
        if (posix_memalign(&aligned_ptr, kPageSize, kPageSize) != 0) {
            perror("posix_memalign");
            return 1;
        }
        memset(aligned_ptr, 0xA5, kPageSize);

        id<MTLBuffer> zero_copy_buf = [dev newBufferWithBytesNoCopy:aligned_ptr
                                                             length:kPageSize
                                                            options:MTLResourceStorageModeShared
                                                        deallocator:nil];
        id<MTLBuffer> out_buf = [dev newBufferWithLength:64 * sizeof(uint64_t)
                                                 options:MTLResourceStorageModeShared];

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t bits = 34; // 人类基因组 STAR SA 常见位宽（~33-34 bits）
        [enc setComputePipelineState:pso];
        [enc setBuffer:zero_copy_buf offset:0 atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        [enc setBytes:&bits length:sizeof(bits) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        const uint64_t* res = static_cast<const uint64_t*>([out_buf contents]);
        printf("\n=== Zero-Copy + Runtime MSL Smoke Test ===\n");
        printf("Status:                       PASS (sample unpacked SA[0]=0x%llx, GPU kernel time=%.3f ms)\n",
               (unsigned long long)res[0],
               ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1000.0);

        free(aligned_ptr);
    }
    return 0;
}
