#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "inkling2_bf16_blocks.cuh"
#include "inkling2_bf16_shared_rows.cuh"
#include "register_rows.cuh"

namespace {
#include "probe_util.cuh"
constexpr int Arms = 6;

template <int Warps, int Columns>
void run_register(const float* x, const uint8_t* weights, const Ink2gBf16Block* table, float* out, int n, int k) {
  const int blocks = (n + Warps * Columns - 1) / (Warps * Columns);
  register_rows<Warps,Columns><<<blocks, Warps * 32>>>(x, weights, table, out, n, k);
}

void launch(int arm, const float* x, const uint8_t* weights, const Ink2gBf16Block* table,
            float* out, int n, int k) {
  switch (arm) {
    case 0: ink2g_bf16_shared_rows_kernel<4,0,false><<<(n+7)/8,256>>>(x,weights,table,out,4,n,k); break;
    case 1: ink2g_bf16_shared_rows_kernel<4,0,true><<<(n+7)/8,256>>>(x,weights,table,out,4,n,k); break;
    case 2: run_register<8,1>(x,weights,table,out,n,k); break;
    case 3: run_register<8,2>(x,weights,table,out,n,k); break;
    case 4: run_register<4,1>(x,weights,table,out,n,k); break;
    case 5: run_register<4,2>(x,weights,table,out,n,k); break;
    default: throw std::runtime_error("unknown four-row kernel");
  }
  check(cudaGetLastError(), "four-row launch");
}
}

extern "C" int measure_four(int n, int k, size_t bytes, size_t table_bytes,
                            const void* packed, const void* blocks, const float* inputs,
                            int rounds, int cold, float* ms, float* control_output) {
  if (n <= 0 || (k != 4608 && k != 6144) || bytes == 0 ||
      table_bytes != size_t(n) * k / 256 * sizeof(Ink2gBf16Block) || rounds != 4 * Arms ||
      !packed || !blocks || !inputs || !ms || !control_output) return -1;
  try {
    const size_t outputs = size_t(n) * 4, output_bytes = outputs * sizeof(float);
    Buffer data(bytes), descriptors(table_bytes), x(8 * k * sizeof(float)), y(output_bytes);
    data.upload(packed, bytes);
    descriptors.upload(blocks, table_bytes);
    x.upload(inputs, 8 * k * sizeof(float));
    int gpu = 0, l2 = 0;
    check(cudaGetDevice(&gpu), "device");
    check(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, gpu), "L2 size");
    const size_t sweep = std::max<size_t>(3 * size_t(l2), 128ULL << 20);
    Buffer flush(sweep), sink(1024 * 256 * sizeof(uint32_t));
    check(cudaMemset(flush.ptr, 0x5a, sweep), "eviction initialization");
    Events events;
    std::vector<float> output(outputs);
    auto run = [&](int arm, int batch) {
      launch(arm, static_cast<const float*>(x.ptr) + batch*4*k,
             static_cast<const uint8_t*>(data.ptr), static_cast<const Ink2gBf16Block*>(descriptors.ptr),
             static_cast<float*>(y.ptr), n, k);
    };
    for (int batch = 0; batch < 2; ++batch) {
      run(0, batch);
      check(cudaMemcpy(control_output + batch*outputs, y.ptr, output_bytes, cudaMemcpyDeviceToHost), "control");
    }
    for (int trial = -1; trial < rounds; ++trial) {
      const int shift = std::max(0, trial);
      // Each order position sees each candidate once in both directions.
      const int batch = (shift + shift / Arms) % 2;
      for (int i = 0; i < Arms; ++i) {
        const int arm = (shift + (shift / Arms % 2 ? Arms-1-i : i)) % Arms;
        if (cold) {
          read_cache<<<1024,256>>>(static_cast<const uint4*>(flush.ptr), static_cast<uint32_t*>(sink.ptr), sweep / sizeof(uint4));
          check(cudaGetLastError(), "cache eviction");
        } else {
          run(arm, batch);
        }
        check(cudaMemsetAsync(y.ptr, 0xff, output_bytes), "poison");
        check(cudaEventRecord(events.start), "start");
        run(arm, batch);
        check(cudaEventRecord(events.end), "end");
        check(cudaEventSynchronize(events.end), "timed completion");
        if (trial >= 0) check(cudaEventElapsedTime(ms + trial*Arms + arm, events.start, events.end), "elapsed");
        check(cudaMemcpy(output.data(), y.ptr, output_bytes, cudaMemcpyDeviceToHost), "timed output");
        if (std::memcmp(output.data(), control_output + batch*outputs, output_bytes))
          throw std::runtime_error("full four-row output differs on arm " + std::to_string(arm));
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return -2;
  }
}
