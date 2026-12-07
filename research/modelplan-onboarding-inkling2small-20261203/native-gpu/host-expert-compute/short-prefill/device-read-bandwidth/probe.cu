#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t result, const char *operation) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
        std::exit(1);
    }
}
#define CUDA(call) check((call), #call)

constexpr unsigned threads = 256;
constexpr unsigned salt = 0xbed43615u;

__global__ void initialize(uint4 *data, unsigned vectors) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < vectors; i += blockDim.x * gridDim.x) {
        unsigned base = 4 * i + salt;
        data[i] = make_uint4(base, base + 1, base + 2, base + 3);
    }
}

__global__ void stream_read(const uint4 *__restrict__ data, unsigned vectors, unsigned *partials) {
    const unsigned stride = blockDim.x * gridDim.x;
    unsigned sums[4] = {};
    for (unsigned start = blockIdx.x * blockDim.x + threadIdx.x; start < vectors; start += 4 * stride) {
        #pragma unroll
        for (unsigned j = 0; j < 4; ++j) {
            unsigned index = start + j * stride;
            if (index < vectors) {
                const uint4 x = data[index];
                sums[j] += (x.x + x.y) + (x.z + x.w);
            }
        }
    }
    unsigned sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (unsigned distance = 16; distance; distance /= 2) {
        sum += __shfl_down_sync(0xffffffff, sum, distance);
    }
    if (threadIdx.x % 32 == 0) partials[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = sum;
}

int main() {
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p, 0));
    std::printf("device\t%s\t%d\t%d\t%d\t%d\n", p.name, p.multiProcessorCount, p.l2CacheSize, p.major, p.minor);
    const unsigned mib[] = {768, 1536};
    uint4 *data = nullptr;
    unsigned *partials = nullptr;
    CUDA(cudaMalloc(&data, size_t(mib[1]) << 20));
    CUDA(cudaMalloc(&partials, p.multiProcessorCount * 8 * threads / 32 * sizeof(unsigned)));
    initialize<<<p.multiProcessorCount * 8, threads>>>(data, (mib[1] << 20) / sizeof(uint4));
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
    cudaEvent_t start, end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    for (int round = -1; round < 10; ++round) {
        for (unsigned j = 0; j < 4; ++j) {
            // Cross the two problem sizes and both grids, then reverse the order.
            const unsigned arm = (round & 1) ? 3 - j : j;
            const unsigned bytes = mib[arm / 2] << 20;
            const unsigned blocks = (arm % 2 ? 8 : 4) * p.multiProcessorCount;
            const unsigned vectors = bytes / sizeof(uint4);
            CUDA(cudaEventRecord(start));
            stream_read<<<blocks, threads>>>(data, vectors, partials);
            CUDA(cudaGetLastError());
            CUDA(cudaEventRecord(end));
            CUDA(cudaEventSynchronize(end));
            float ms = 0;
            CUDA(cudaEventElapsedTime(&ms, start, end));
            std::vector<unsigned> host(blocks * threads / 32);
            CUDA(cudaMemcpy(host.data(), partials, host.size() * sizeof(unsigned), cudaMemcpyDeviceToHost));
            unsigned sum = 0;
            for (unsigned partial : host) sum += partial;
            const uint64_t words = uint64_t(vectors) * 4;
            const unsigned expected = static_cast<unsigned>(words * (words - 1) / 2 + words * salt);
            if (sum != expected || ms <= 0 || bytes < 4u * p.l2CacheSize) {
                std::fprintf(stderr, "Invalid checksum, timing, or working set: %u %u %.6f\n", sum, expected, ms);
                return 2;
            }
            if (round >= 0) std::printf("trial\t%d\t%u\t%u\t%.9f\t%u\n", round, bytes, blocks, ms, sum);
        }
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(partials));
    CUDA(cudaFree(data));
}
