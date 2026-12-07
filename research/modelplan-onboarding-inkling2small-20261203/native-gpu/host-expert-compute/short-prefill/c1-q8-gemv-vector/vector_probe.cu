#include "common_setup.cuh"
#include "vector_input.cuh"

constexpr int Arms = 5;
template <int I, int Rows, int Warps>
void launch_vector(Ink2gBlockJobs jobs, int k, bool setup) {
  int blocks = 0;
  for (int j = 0; j < jobs.count; ++j) {
    jobs.first[j] = blocks;
    blocks += (jobs.n[j] + Rows - 1) / Rows;
  }
  jobs.first[jobs.count] = blocks;
  int groups = k / 16;
  size_t bytes = (16 * ((groups + 7) / 8 * 8 + 2) + Rows * (groups + 1)) * sizeof(float);
  auto fn = solo_gemv_vector<I, Rows, Warps>;
  if (setup) {
    if (bytes > 48 * 1024)
      check(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes),
            "vector shared memory");
  } else {
    fn<<<blocks, 256, bytes>>>(jobs, k);
    check(cudaGetLastError(), "vector launch");
  }
}

template <int I, int StockRows>
void dispatch(int arm, Ink2gBlockJobs& jobs, int k, bool setup) {
  switch (arm) {
    case 0: {
      if (setup) return;
      const void* weights[8]{};
      const void* tables[8]{};
      for (int j = 0; j < jobs.count; ++j) {
        weights[j] = jobs.w[j];
        tables[j] = jobs.blocks[j];
      }
      if (ink2g_gemv_jobs<true>(jobs.x, weights, jobs.y, jobs.n, jobs.count, k, nullptr, tables))
        throw std::runtime_error("production launch");
      return;
    }
    case 1:
      return launch_trial<I, StockRows, 1, true, true>(jobs, k, setup);
    case 2:
      return launch_vector<I, StockRows, 1>(jobs, k, setup);
    case 3:
      return launch_vector<I, 4, 2>(jobs, k, setup);
    case 4:
      return launch_vector<I, 2, 4>(jobs, k, setup);
    default:
      throw std::runtime_error("unknown vector arm");
  }
}
}  // namespace
#include "common_timing.cuh"
