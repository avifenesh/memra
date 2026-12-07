// Four adjacent inputs stay in one aligned 128-bit load. For each component quartet,
// consecutive lanes read consecutive float4s. The two-vector padding interleaves the
// banks when a warp scatters contiguous input vectors during staging.
__device__ __forceinline__ float4 read_input_quartet(const float4* shared_address) {
  float4 result;
  const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(shared_address));
  asm("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
      : "=f"(result.x), "=f"(result.y), "=f"(result.z), "=f"(result.w)
      : "r"(addr));
  return result;
}

template <int Iterations, int Rows, int WarpsPerRow>
__global__ void __launch_bounds__(256) solo_gemv_vector(const Ink2gBlockJobs jobs, int k) {
  extern __shared__ __align__(16) unsigned char vector_scratch[];
  const int groups = k / 16, pitch = (groups + 7) / 8 * 8 + 2;
  auto* sx = reinterpret_cast<float4*>(vector_scratch);
  float* partials = reinterpret_cast<float*>(sx + 4 * pitch);
  int job = 0;
  while (job + 1 < jobs.count && int(blockIdx.x) >= jobs.first[job + 1]) ++job;
  const int first = (int(blockIdx.x) - jobs.first[job]) * Rows;
  const float4* input = reinterpret_cast<const float4*>(jobs.x[job]);
  for (int v = threadIdx.x; v < 4 * groups; v += blockDim.x) sx[(v % 4) * pitch + v / 4] = input[v];
  __syncthreads();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr int chunks = (Iterations + WarpsPerRow - 1) / WarpsPerRow;
  for (int r = warp / WarpsPerRow; r < Rows; r += 8 / WarpsPerRow) {
    const int row = first + r;
    if (row >= jobs.n[job]) break;
    uint4 lo[chunks], hi[chunks];
#pragma unroll
    for (int t = 0; t < chunks; ++t) {
      const int g = (t * WarpsPerRow + warp % WarpsPerRow) * 32 + lane;
      if (g >= groups) continue;
      const int64_t p = int64_t(row) * k + g * 16;
      if (jobs.blocks[job]) {
        ink2g_block_load16(reinterpret_cast<const uint8_t*>(jobs.w[job]), jobs.blocks[job], p, lo[t],
                           hi[t]);
      } else {
        const auto* raw = reinterpret_cast<const uint4*>(jobs.w[job] + p);
        lo[t] = __ldcs(raw);
        hi[t] = __ldcs(raw + 1);
      }
    }
#pragma unroll
    for (int t = 0; t < chunks; ++t) {
      const int g = (t * WarpsPerRow + warp % WarpsPerRow) * 32 + lane;
      if (g >= groups) continue;
      const uint32_t words[8] = {lo[t].x, lo[t].y, lo[t].z, lo[t].w, hi[t].x, hi[t].y, hi[t].z, hi[t].w};
      float part = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 x = read_input_quartet(sx + q * pitch + g);
        const uint32_t a = words[2 * q], b = words[2 * q + 1];
        part = fmaf(x.x, __uint_as_float(a << 16), part);
        part = fmaf(x.y, __uint_as_float(a & 0xffff0000u), part);
        part = fmaf(x.z, __uint_as_float(b << 16), part);
        part = fmaf(x.w, __uint_as_float(b & 0xffff0000u), part);
      }
      partials[r * (groups + 1) + g] = part;
    }
  }
  __syncthreads();
  if (threadIdx.x < Rows && first + int(threadIdx.x) < jobs.n[job]) {
    float sum = 0.f;
    const float* row = partials + threadIdx.x * (groups + 1);
    for (int g = 0; g < groups; ++g) sum = __fadd_rn(sum, row[g]);
    jobs.y[job][first + threadIdx.x] = sum;
  }
}
