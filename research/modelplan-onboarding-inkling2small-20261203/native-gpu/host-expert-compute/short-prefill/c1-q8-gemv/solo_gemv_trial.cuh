// Each lane evaluates the same ordered 16-input FMA chain as the native packed GEMV.
// The final row sum still visits every group in increasing input order.
template <int Iterations, int Rows, int WarpsPerRow, bool Transpose, bool PairedLoad>
__global__ void __launch_bounds__(256) solo_gemv_trial(const Ink2gBlockJobs jobs, int k) {
  static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4);
  static_assert(Rows % (8 / WarpsPerRow) == 0);
  extern __shared__ float shared[];
  const int groups = k / 16;
  const int pitch = ((groups + 31) / 32) * 32 + 2;
  float* partials = shared + (Transpose ? 16 * pitch : k);
  int job = 0;
  while (job + 1 < jobs.count && int(blockIdx.x) >= jobs.first[job + 1]) ++job;
  const int first_row = (int(blockIdx.x) - jobs.first[job]) * Rows;
  for (int p = threadIdx.x; p < k; p += blockDim.x) {
    const int slot = Transpose ? (p % 16) * pitch + p / 16 : p;
    shared[slot] = jobs.x[job][p];
  }
  __syncthreads();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr int chunks = (Iterations + WarpsPerRow - 1) / WarpsPerRow;
  for (int local_row = warp / WarpsPerRow; local_row < Rows; local_row += 8 / WarpsPerRow) {
    const int row = first_row + local_row;
    if (row >= jobs.n[job]) break;
    uint4 lower[chunks], upper[chunks];
#pragma unroll
    for (int t = 0; t < chunks; ++t) {
      const int group = (t * WarpsPerRow + warp % WarpsPerRow) * 32 + lane;
      if (group >= groups) continue;
      const int64_t offset = int64_t(row) * k + 16 * group;
      if (jobs.blocks[job]) {
        const auto* data = reinterpret_cast<const uint8_t*>(jobs.w[job]);
        if constexpr (PairedLoad) {
          ink2g_block_load16(data, jobs.blocks[job], offset, lower[t], upper[t]);
        } else {
          lower[t] = ink2g_block_load8(data, jobs.blocks[job], offset);
          upper[t] = ink2g_block_load8(data, jobs.blocks[job], offset + 8);
        }
      } else {
        const auto* raw = reinterpret_cast<const uint4*>(jobs.w[job] + offset);
        lower[t] = __ldcs(raw);
        upper[t] = __ldcs(raw + 1);
      }
    }
#pragma unroll
    for (int t = 0; t < chunks; ++t) {
      const int group = (t * WarpsPerRow + warp % WarpsPerRow) * 32 + lane;
      if (group >= groups) continue;
      const uint32_t words[8] = {lower[t].x, lower[t].y, lower[t].z, lower[t].w,
                                 upper[t].x, upper[t].y, upper[t].z, upper[t].w};
      float part = 0.0f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int x0 = Transpose ? (2 * i) * pitch + group : group * 16 + 2 * i;
        const int x1 = x0 + (Transpose ? pitch : 1);
        part = fmaf(shared[x0], __uint_as_float(words[i] << 16), part);
        part = fmaf(shared[x1], __uint_as_float(words[i] & 0xffff0000u), part);
      }
      partials[local_row * (groups + 1) + group] = part;
    }
  }
  __syncthreads();
  if (threadIdx.x < Rows && first_row + int(threadIdx.x) < jobs.n[job]) {
    const float* row = partials + threadIdx.x * (groups + 1);
    float sum = 0.0f;
    for (int g = 0; g < groups; ++g) sum = __fadd_rn(sum, row[g]);
    jobs.y[job][first_row + threadIdx.x] = sum;
  }
}
