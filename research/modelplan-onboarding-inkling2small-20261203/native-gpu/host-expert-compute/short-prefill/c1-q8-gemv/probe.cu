#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "inkling2_bf16_blocks.cuh"
#include "solo_gemv_control.cuh"
#include "solo_gemv_trial.cuh"

namespace {
void check(cudaError_t rc, const char* op) {
  if (rc != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(rc));
}
struct Buffer {
  void* ptr{};
  explicit Buffer(size_t size) { check(cudaMalloc(&ptr, size), "allocate"); }
  Buffer(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
  ~Buffer() {
    if (ptr) cudaFree(ptr);
  }
  void upload(const void* data, size_t bytes) {
    check(cudaMemcpy(ptr, data, bytes, cudaMemcpyHostToDevice), "upload");
  }
};
struct Events {
  cudaEvent_t start{}, end{};
  Events() {
    check(cudaEventCreate(&start), "create event");
    check(cudaEventCreate(&end), "create event");
  }
  ~Events() {
    cudaEventDestroy(start);
    cudaEventDestroy(end);
  }
};
__global__ void read_cache(const uint4* data, uint32_t* out, size_t count) {
  uint32_t sum = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const uint4 v = data[i];
    sum += v.x + v.y + v.z + v.w;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

template <int Iterations, int Rows, int Warps, bool Transpose, bool Pair>
void launch_trial(Ink2gBlockJobs jobs, int k, bool setup) {
  int blocks = 0;
  for (int j = 0; j < jobs.count; ++j) {
    jobs.first[j] = blocks;
    blocks += (jobs.n[j] + Rows - 1) / Rows;
  }
  jobs.first[jobs.count] = blocks;
  const int groups = k / 16;
  const int words = (Transpose ? 16 * ((groups + 31) / 32 * 32 + 2) : k) + Rows * (groups + 1);
  auto fn = solo_gemv_trial<Iterations, Rows, Warps, Transpose, Pair>;
  if (setup) {
    if (words * sizeof(float) > 48 * 1024)
      check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, words * sizeof(float)),
            "dynamic smem");
  } else {
    fn<<<blocks, 256, words * sizeof(float)>>>(jobs, k);
    check(cudaGetLastError(), "trial launch");
  }
}

constexpr int Arms = 7;
template <int I, int StockRows>
void dispatch(int arm, Ink2gBlockJobs& jobs, int k, bool setup) {
  switch (arm) {
    case 0: {
      if (setup) return;
      const void *weights[8]{}, *blocks[8]{};
      for (int j = 0; j < jobs.count; ++j) {
        weights[j] = jobs.w[j];
        blocks[j] = jobs.blocks[j];
      }
      const int rc =
          ink2g_gemv_jobs<true>(jobs.x, weights, jobs.y, jobs.n, jobs.count, k, nullptr, blocks);
      if (rc) throw std::runtime_error("production dispatch " + std::to_string(rc));
      return;
    }
    case 1:
      return launch_trial<I, StockRows, 1, false, false>(jobs, k, setup);
    case 2:
      return launch_trial<I, StockRows, 1, true, false>(jobs, k, setup);
    case 3:
      return launch_trial<I, StockRows, 1, false, true>(jobs, k, setup);
    case 4:
      return launch_trial<I, StockRows, 1, true, true>(jobs, k, setup);
    case 5:
      return launch_trial<I, 4, 2, true, true>(jobs, k, setup);
    case 6:
      return launch_trial<I, 2, 4, true, true>(jobs, k, setup);
    default:
      throw std::runtime_error("unknown arm");
  }
}
}  // namespace

// Returns every timed kernel interval and all eight control outputs. The Python driver
// independently authenticates the payload and compares the GPU control to CPU FMA results.
extern "C" int measure_solo(int jobs_count, int k, const int* rows, const size_t* sizes,
                            const void* const* data, const void* const* tables, const float* inputs,
                            int histories, int rounds, int cold, float* milliseconds,
                            float* control_output) {
  if (jobs_count < 1 || jobs_count > 8 || (k != 4608 && k != 6144) || histories != 8 || rounds < 1)
    return -1;
  try {
    Ink2gBlockJobs jobs{};
    jobs.count = jobs_count;
    std::vector<Buffer> weights, maps;
    int total_rows = 0;
    std::vector<int> offsets;
    for (int j = 0; j < jobs_count; ++j) {
      if (rows[j] <= 0 || sizes[j] == 0) throw std::runtime_error("invalid projection");
      offsets.push_back(total_rows);
      total_rows += rows[j];
      jobs.n[j] = rows[j];
      weights.emplace_back(sizes[j]);
      weights.back().upload(data[j], sizes[j]);
      jobs.w[j] = static_cast<const uint16_t*>(weights.back().ptr);
      const size_t table_size = size_t(rows[j]) * k / 256 * sizeof(Ink2gBf16Block);
      maps.emplace_back(table_size);
      maps.back().upload(tables[j], table_size);
      jobs.blocks[j] = static_cast<const Ink2gBf16Block*>(maps.back().ptr);
    }
    Buffer input(size_t(histories) * jobs_count * k * sizeof(float)), output(total_rows * sizeof(float));
    input.upload(inputs, size_t(histories) * jobs_count * k * sizeof(float));
    for (int j = 0; j < jobs_count; ++j) jobs.y[j] = static_cast<float*>(output.ptr) + offsets[j];
    int l2 = 0, device = 0;
    check(cudaGetDevice(&device), "get device");
    check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device), "L2 size");
    const size_t sweep = std::max<size_t>(size_t(l2) * 3, 128ULL << 20);
    Buffer evict(sweep), sink(1024 * 256 * sizeof(uint32_t));
    check(cudaMemset(evict.ptr, 0x5a, sweep), "init eviction");
    Events events;
    auto run = [&](int arm, bool setup) {
      if (k == 4608)
        dispatch<9, 32>(arm, jobs, k, setup);
      else
        dispatch<12, 8>(arm, jobs, k, setup);
    };
    std::vector<float> verify(total_rows);
    for (int arm = 0; arm < Arms; ++arm) run(arm, true);
    for (int h = 0; h < histories; ++h) {
      for (int j = 0; j < jobs_count; ++j)
        jobs.x[j] = static_cast<const float*>(input.ptr) + (h * jobs_count + j) * k;
      run(0, false);
      check(cudaMemcpy(control_output + h * total_rows, output.ptr, total_rows * sizeof(float),
                       cudaMemcpyDeviceToHost),
            "oracle");
      for (int arm = 1; arm < Arms; ++arm) {
        check(cudaMemset(output.ptr, 0xff, total_rows * sizeof(float)), "poison");
        run(arm, false);
        check(cudaMemcpy(verify.data(), output.ptr, total_rows * sizeof(float), cudaMemcpyDeviceToHost),
              "verify");
        if (std::memcmp(verify.data(), control_output + h * total_rows, total_rows * sizeof(float)))
          throw std::runtime_error("FP32 output differs for arm " + std::to_string(arm));
      }
    }
    for (int trial = -1; trial < rounds; ++trial) {
      const int h = (trial + histories) % histories;
      for (int j = 0; j < jobs_count; ++j)
        jobs.x[j] = static_cast<const float*>(input.ptr) + (h * jobs_count + j) * k;
      for (int order = 0; order < Arms; ++order) {
        const int shift = std::max(trial, 0);
        const int arm = (shift + (shift / Arms % 2 ? Arms - 1 - order : order)) % Arms;
        if (cold)
          read_cache<<<1024, 256>>>(static_cast<const uint4*>(evict.ptr),
                                    static_cast<uint32_t*>(sink.ptr), sweep / sizeof(uint4));
        else
          run(arm, false);
        check(cudaMemsetAsync(output.ptr, 0xff, total_rows * sizeof(float)), "poison");
        check(cudaEventRecord(events.start), "start");
        run(arm, false);
        check(cudaEventRecord(events.end), "end");
        check(cudaEventSynchronize(events.end), "sync");
        if (trial >= 0)
          check(cudaEventElapsedTime(milliseconds + trial * Arms + arm, events.start, events.end),
                "elapsed");
        check(cudaMemcpy(verify.data(), output.ptr, total_rows * sizeof(float), cudaMemcpyDeviceToHost),
              "read timed outputs");
        if (std::memcmp(verify.data(), control_output + h * total_rows, total_rows * sizeof(float)))
          throw std::runtime_error("timed output differs");
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -2;
  }
}
