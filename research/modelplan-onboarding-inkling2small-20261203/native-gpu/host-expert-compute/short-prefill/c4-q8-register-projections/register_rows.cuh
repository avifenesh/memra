// Four independent activation rows share each packed 16-weight group.
// A warp owns its output columns across all inputs. Other warps never read its partials.
template <int Warps, int Columns>
__global__ void register_rows(const float* __restrict__ x, const uint8_t* __restrict__ data,
                              const Ink2gBf16Block* __restrict__ table, float* __restrict__ out,
                              int n, int k) {
  __shared__ float partials[Warps][Columns][4][33];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int first = (blockIdx.x * Warps + warp) * Columns;
  if (first >= n) return;
  float sum[Columns]{};
  for (int start = 0; start < k; start += 512) {
    const int group = start + 16 * lane;
    uint32_t words[Columns][8];
#pragma unroll
    for (int c = 0; c < Columns; ++c) {
      uint4 a{}, b{};
      if (first + c < n) {
        ink2g_block_load16(data, table, int64_t(first + c) * k + group, a, b);
      }
      words[c][0] = a.x; words[c][1] = a.y; words[c][2] = a.z; words[c][3] = a.w;
      words[c][4] = b.x; words[c][5] = b.y; words[c][6] = b.z; words[c][7] = b.w;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float dot[Columns]{};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const float4 v = __ldg(reinterpret_cast<const float4*>(x + r * k + group + q * 4));
#pragma unroll
        for (int c = 0; c < Columns; ++c) {
          const uint32_t lo = words[c][2*q], hi = words[c][2*q+1];
          dot[c] = __fmaf_rn(v.x, __uint_as_float(lo << 16), dot[c]);
          dot[c] = __fmaf_rn(v.y, __uint_as_float(lo & 0xffff0000u), dot[c]);
          dot[c] = __fmaf_rn(v.z, __uint_as_float(hi << 16), dot[c]);
          dot[c] = __fmaf_rn(v.w, __uint_as_float(hi & 0xffff0000u), dot[c]);
        }
      }
#pragma unroll
      for (int c = 0; c < Columns; ++c) partials[warp][c][r][lane] = dot[c];
    }
    __syncwarp();
    if (lane < 4) {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
#pragma unroll
        for (int c = 0; c < Columns; ++c) sum[c] = __fadd_rn(sum[c], partials[warp][c][lane][i]);
      }
    }
    __syncwarp();
  }
  if (lane < 4) {
#pragma unroll
    for (int c = 0; c < Columns; ++c)
      if (first + c < n) out[lane * n + first + c] = sum[c];
  }
}
