#include <cuda_runtime_api.h>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Resources {
    std::array<void*, 2> arenas{};
    void* device{};
    cudaStream_t upload{};
    std::array<cudaEvent_t, 3> used{};
    ~Resources() {
        if (upload) cudaStreamSynchronize(upload);
        for (auto event : used) if (event) cudaEventDestroy(event);
        if (device) cudaFree(device);
        if (upload) cudaStreamDestroy(upload);
        for (void* memory : arenas) if (memory) cudaFreeHost(memory);
    }
};

int main(int argc, char** argv) {
    try {
        if (argc != 6) throw std::runtime_error("expected two banks, two slot counts and device index");
        check(cudaSetDevice(std::stoi(argv[5])));
        const std::array<size_t, 2> sizes{11985408, 15966720};
        const std::array<size_t, 2> counts{std::stoul(argv[3]), std::stoul(argv[4])};
        if (counts[0] < 3 || counts[1] < 3) throw std::runtime_error("three distinct slots required");
        std::array<size_t, 2> stride{}, length{};
        Resources res;
        check(cudaStreamCreateWithFlags(&res.upload, cudaStreamNonBlocking));
        check(cudaMalloc(&res.device, 6 * sizes.back()));
        for (auto& event : res.used) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
        auto begin = Clock::now();
        for (int c = 0; c < 2; ++c) {
            stride[c] = (sizes[c] + 4095) & ~size_t(4095);
            length[c] = stride[c] * counts[c];
            cudaError_t status = cudaHostAlloc(&res.arenas[c], length[c], cudaHostAllocDefault);
            if (status != cudaSuccess) {
                std::cout << "{\"allocated\":false,\"failed_class\":" << c
                          << ",\"failed_bytes\":" << length[c] << ",\"cuda_error\":\""
                          << cudaGetErrorName(status) << "\"}\n";
                return 0;
            }
        }
        const double allocate_ms = ms_since(begin);
        begin = Clock::now();
        for (int c = 0; c < 2; ++c) std::memset(res.arenas[c], 0xa5, length[c]);
        const double touch_ms = ms_since(begin);
        unsigned ready_while_pending = 0;
        std::array<double, 2> wait_ms{};
        unsigned verified = 0;
        for (int c = 0; c < 2; ++c) {
            const size_t size = sizes[c];
            std::vector<unsigned char> weights(4 * size), readback(size);
            std::ifstream source(argv[c + 1], std::ios::binary);
            if (!source.read(reinterpret_cast<char*>(weights.data()), weights.size()) || source.peek() != EOF)
                throw std::runtime_error("incorrect weight bank size");
            auto arena = static_cast<unsigned char*>(res.arenas[c]);
            std::array<unsigned char*, 3> slots{arena, arena + (counts[c] / 2) * stride[c],
                                                arena + (counts[c] - 1) * stride[c]};
            auto device = static_cast<unsigned char*>(res.device);
            const std::array<int, 6> expected{0, 1, 2, 0, 3, 3};
            auto submit = [&](int slot, int target) {
                check(cudaMemcpyAsync(device + target * size, slots[slot], size, cudaMemcpyHostToDevice, res.upload));
                check(cudaEventRecord(res.used[slot], res.upload));
            };
            for (int i = 0; i < 3; ++i) {
                std::memcpy(slots[i], weights.data()+i*size, size);
                submit(i, i);
            }
            // Keep a real hit outstanding when the host reuses that physical slot.
            for (int repeat = 0; repeat < 16; ++repeat) submit(0, 3);
            const auto status = cudaEventQuery(res.used[0]);
            if (status == cudaErrorNotReady) ++ready_while_pending;
            else check(status);
            begin = Clock::now();
            check(cudaEventSynchronize(res.used[0]));
            wait_ms[c] = ms_since(begin);
            std::memcpy(slots[0], weights.data()+3*size, size);
            submit(0, 4);
            submit(0, 5);
            check(cudaStreamSynchronize(res.upload));
            for (int i = 0; i < 6; ++i) {
                check(cudaMemcpy(readback.data(), device + i*size, size, cudaMemcpyDeviceToHost));
                if (std::memcmp(readback.data(), weights.data()+expected[i]*size, size) != 0)
                    throw std::runtime_error("device bytes differ from their checkpoint weight bank");
                ++verified;
            }
        }
        std::cout << "{\"allocated\":true,\"bytes\":" << length[0]+length[1]
                  << ",\"allocation_ms\":" << allocate_ms << ",\"touch_ms\":" << touch_ms
                  << ",\"pending_before_eviction\":" << ready_while_pending
                  << ",\"eviction_wait_ms\":[" << wait_ms[0] << ',' << wait_ms[1]
                  << "],\"verified_complete_outputs\":" << verified << "}\n";
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
