// EXL3 MCG and MUL1 projections in the source tile layout. All operations use the
// caller's CUDA stream. The two rotations include padded channels, even for a
// truncated output head.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>

struct Exl3Plane {
  const uint32_t *raw;
  const __half *su;
  const __half *sv;
  int bits;
  int reserved;
};
static_assert(sizeof(Exl3Plane) == 32);
namespace {
template <bool Input, bool Group = false, bool GateUp = false, bool Mapped = false>
__global__ void rotate(const float *x, const __half *scale, float *y,
                       int src_stride, int dst_stride, int logical,
                       int elem_stride, const Exl3Plane *selection = nullptr,
                       int part = 0, int repeat = 1,
                       const uint32_t *ids = nullptr, const uint32_t *pair_map = nullptr) {
  __shared__ float v0[128], v1[128];
  const unsigned lane = threadIdx.x, col = blockIdx.x * 128 + lane,
                 row = blockIdx.y;
  if constexpr (GateUp) {
    part = blockIdx.z;
    if constexpr (Input)
      y += static_cast<size_t>(part) * gridDim.y * dst_stride;
    else {
      x += static_cast<size_t>(part) * gridDim.y * src_stride;
      y += part;
    }
  }
  if constexpr (Group) {
    const auto &plane = selection[3 * (ids ? ids[row] : row) + part];
    scale = Input ? plane.su : plane.sv;
  }
  // Gate/up reads the original token row; down writes the original router rank.
  unsigned src_row = row / repeat, dst_row = row;
  if constexpr (Mapped && Input) {
    if (part < 2) src_row = pair_map[row] / repeat;
  }
  if constexpr (Mapped && !Input) {
    if (part == 2) dst_row = pair_map[row];
  }
  float cur;
  if constexpr (Input)
    cur = col < logical
              ? x[static_cast<size_t>(src_row) * src_stride + col] *
                    __half2float(scale[col])
              : 0.f;
  else
    cur = x[static_cast<size_t>(row) * src_stride + col];
#pragma unroll
  for (unsigned stride = 1; stride < 32; stride <<= 1) {
    float peer = __shfl_xor_sync(0xffffffff, cur, stride);
    cur = (lane & stride) ? (peer - cur) : (cur + peer);
  }
  v0[lane] = cur;
  __syncthreads();
  {
    float peer = v0[lane ^ 32];
    cur = (lane & 32) ? (peer - cur) : (cur + peer);
  }
  v1[lane] = cur;
  __syncthreads();
  {
    float peer = v1[lane ^ 64];
    cur = (lane & 64) ? (peer - cur) : (cur + peer);
  }
  float value = cur * 0.08838834764831845f;
  if constexpr (Input)
    y[static_cast<size_t>(row) * dst_stride + col] = value;
  else if (col < logical)
    y[static_cast<size_t>(dst_row) * dst_stride + col * elem_stride] =
        value * __half2float(scale[col]);
}

template <bool Mul1>
__device__ __forceinline__ float decode_codeword(uint32_t bits) {
  if constexpr (Mul1) {
    const uint32_t hash = bits * 0x83dcd12dU;
    // Sum the four unsigned bytes and apply the publisher's single binary16 FMA.
    const __half h = __ushort_as_half(0x6400U + __vsadu4(hash, 0U));
    return __half2float(__hfma(h, __ushort_as_half(0x1eee), __ushort_as_half(0xc931)));
  } else {
    const uint32_t pair = ((bits * 0xcbac1fedU) & 0x8fff8fffU) ^ 0x3b603b60U;
    return __half2float(__hadd(__ushort_as_half(pair & 0xffffU), __ushort_as_half(pair >> 16)));
  }
}

template <int B, bool Mul1>
__device__ __forceinline__ float weight(const uint32_t *tile, unsigned r,
                                        unsigned c) {
  unsigned thread = (r % 8 / 2) + 4 * (c % 8),
           elem = (r & 1) + (r / 8) * 2 + (c / 8) * 4;
  unsigned start = ((thread * 8 + elem + 1) * B + 256 * B - 16) % (256 * B),
           w = start / 32;
  uint32_t shifted =
      __funnelshift_l(tile[(w + 1) % (8 * B)], tile[w], start % 32);
  return decode_codeword<Mul1>(shifted >> 16);
}

// Each lane reads the two packed words containing all eight of its native EXL3
// states. Even at K3, the largest bit offset is 48, including the last step
// at circular tile boundaries. The FP32 accumulation covers two output columns and four K elements
// per lane.
template <int B, bool Mul1>
__device__ __forceinline__ void product_warp_layout(const uint32_t *raw,
                                                    const float *x, float *y,
                                                    int k, int n, unsigned row_index,
                                                    unsigned col_tile) {
  static_assert(B >= 1 && B <= 4);
  __shared__ float partial[8][16];
  __shared__ uint32_t wbuf[8][32];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned output_pair = lane / 4, input_pair = 2 * (lane % 4);
  const unsigned start = ((8 * lane + 1) * B + 256 * B - 16) % (256 * B);
  const unsigned word = start / 32, offset = start % 32;
  const unsigned next_word = (word + 1) % (8 * B);
  const float *input = x + static_cast<size_t>(row_index) * k;
  float sum[2] = {0.f, 0.f};
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const uint32_t *packed =
        raw + (static_cast<size_t>(tile) * (n / 16) + col_tile) * (8 * B);
    if (lane < 8 * B) wbuf[warp][lane] = __ldcs(&packed[lane]);
    const float *xt = input + tile * 16 + input_pair;
    const float2 x01 = *reinterpret_cast<const float2 *>(xt);
    const float2 x23 = *reinterpret_cast<const float2 *>(xt + 8);
    const float xv[4] = {x01.x, x01.y, x23.x, x23.y};
    __syncwarp();
    const uint32_t hi = wbuf[warp][word], lo = wbuf[warp][next_word];
#pragma unroll
    for (unsigned out = 0; out < 2; ++out) {
#pragma unroll
      for (unsigned elem = 0; elem < 4; ++elem) {
        const unsigned shift = offset + (out * 4 + elem) * B;
        const uint32_t bits = shift < 32 ? __funnelshift_l(lo, hi, shift) >> 16
                                         : (lo << (shift - 32)) >> 16;
        const float w = decode_codeword<Mul1>(bits);
        sum[out] = fmaf(w, xv[elem], sum[out]);
      }
    }
  }
#pragma unroll
  for (unsigned out = 0; out < 2; ++out) {
    float v = sum[out];
    v += __shfl_down_sync(0xffffffff, v, 2);
    v += __shfl_down_sync(0xffffffff, v, 1);
    if ((lane & 3) == 0)
      partial[warp][output_pair + 8 * out] = v;
  }
  __syncthreads();
  if (tid < 16) {
    float acc = 0.f;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w)
      acc += partial[w][tid];
    y[static_cast<size_t>(row_index) * n + col_tile * 16 + tid] = acc;
  }
}


// Same arithmetic and accumulation order as product_warp_layout; loads for four tiles are
// issued before any of them is decoded (latency hiding for single-row decode).
template <int B, bool Mul1>
__device__ __forceinline__ void product_warp_layout_ilp(const uint32_t *raw,
                                                        const float *x, float *y,
                                                        int k, int n, unsigned row_index,
                                                        unsigned col_tile) {
  static_assert(B >= 1 && B <= 4);
  __shared__ float partial[8][16];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned output_pair = lane / 4, input_pair = 2 * (lane % 4);
  const unsigned start = ((8 * lane + 1) * B + 256 * B - 16) % (256 * B);
  const unsigned word = start / 32, offset = start % 32;
  const unsigned next_word = (word + 1) % (8 * B);
  const float *input = x + static_cast<size_t>(row_index) * k;
  float sum[2] = {0.f, 0.f};
  const unsigned tiles = k / 16;
  for (unsigned base = warp; base < tiles; base += 32) {
    uint32_t hi[4], lo[4];
    float xv[4][4];
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      const unsigned tile = base + 8 * j;
      if (tile < tiles) {
        const uint32_t *packed = raw + (static_cast<size_t>(tile) * (n / 16) + col_tile) * (8 * B);
        hi[j] = __ldcs(&packed[word]);
        lo[j] = __ldcs(&packed[next_word]);
        const float *xt = input + tile * 16 + input_pair;
        const float2 x01 = *reinterpret_cast<const float2 *>(xt);
        const float2 x23 = *reinterpret_cast<const float2 *>(xt + 8);
        xv[j][0] = x01.x; xv[j][1] = x01.y; xv[j][2] = x23.x; xv[j][3] = x23.y;
      }
    }
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      if (base + 8 * j >= tiles) break;
#pragma unroll
      for (unsigned out = 0; out < 2; ++out) {
#pragma unroll
        for (unsigned elem = 0; elem < 4; ++elem) {
          const unsigned shift = offset + (out * 4 + elem) * B;
          const uint32_t bits = shift < 32 ? __funnelshift_l(lo[j], hi[j], shift) >> 16
                                           : (lo[j] << (shift - 32)) >> 16;
          const float w = decode_codeword<Mul1>(bits);
          sum[out] = fmaf(w, xv[j][elem], sum[out]);
        }
      }
    }
  }
#pragma unroll
  for (unsigned out = 0; out < 2; ++out) {
    float v = sum[out];
    v += __shfl_down_sync(0xffffffff, v, 2);
    v += __shfl_down_sync(0xffffffff, v, 1);
    if ((lane & 3) == 0)
      partial[warp][output_pair + 8 * out] = v;
  }
  __syncthreads();
  if (tid < 16) {
    float acc = 0.f;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w)
      acc += partial[w][tid];
    y[static_cast<size_t>(row_index) * n + col_tile * 16 + tid] = acc;
  }
}

template <int B, bool Mul1>
__device__ __forceinline__ void product_warp_layout_4x(const uint32_t *raw,
                                                       const float *x, float *y,
                                                       int k, int n, unsigned row_index) {
  static_assert(B == 3 || B == 4);
  __shared__ float partial[8][64];
  __shared__ uint32_t wbuf[8][32 * B];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned output_pair = lane / 4, input_pair = 2 * (lane % 4);
  const unsigned start = ((8 * lane + 1) * B + 256 * B - 16) % (256 * B);
  const unsigned word = start / 32, offset = start % 32;
  const unsigned next_word = (word + 1) % (8 * B);
  const float *input = x + static_cast<size_t>(row_index) * k;
  float sum[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
  const unsigned base_col_tile = blockIdx.x * 4;
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const uint32_t *packed_base =
        raw + (static_cast<size_t>(tile) * (n / 16) + base_col_tile) * (8 * B);
#pragma unroll
    for (int i = 0; i < B; ++i)
      wbuf[warp][i * 32 + lane] = __ldcs(&packed_base[i * 32 + lane]);
    const float *xt = input + tile * 16 + input_pair;
    const float2 x01 = *reinterpret_cast<const float2 *>(xt);
    const float2 x23 = *reinterpret_cast<const float2 *>(xt + 8);
    const float xv[4] = {x01.x, x01.y, x23.x, x23.y};
    __syncwarp();
#pragma unroll
    for (unsigned c = 0; c < 4; ++c) {
      const uint32_t *wp = &wbuf[warp][c * (8 * B)];
      const uint32_t hi = wp[word], lo = wp[next_word];
#pragma unroll
      for (unsigned out = 0; out < 2; ++out) {
#pragma unroll
        for (unsigned elem = 0; elem < 4; ++elem) {
          const unsigned shift = offset + (out * 4 + elem) * B;
          const uint32_t bits = shift < 32 ? __funnelshift_l(lo, hi, shift) >> 16
                                           : (lo << (shift - 32)) >> 16;
          const float w = decode_codeword<Mul1>(bits);
          sum[c][out] = fmaf(w, xv[elem], sum[c][out]);
        }
      }
    }
  }
#pragma unroll
  for (unsigned c = 0; c < 4; ++c) {
#pragma unroll
    for (unsigned out = 0; out < 2; ++out) {
      float v = sum[c][out];
      v += __shfl_down_sync(0xffffffff, v, 2);
      v += __shfl_down_sync(0xffffffff, v, 1);
      if ((lane & 3) == 0)
        partial[warp][c * 16 + output_pair + 8 * out] = v;
    }
  }
  __syncthreads();
  if (tid < 64) {
    float acc = 0.f;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w)
      acc += partial[w][tid];
    y[static_cast<size_t>(row_index) * n + base_col_tile * 16 + tid] = acc;
  }
}

template <int B, bool Mul1>
__device__ __forceinline__ void product_body(const uint32_t *raw,
                                             const float *x, float *y, int k,
                                             int n, bool warp_layout, unsigned row_index,
                                             unsigned col_tile = blockIdx.x) {
  if constexpr (B >= 1 && B <= 4) {
    if (warp_layout) {
      product_warp_layout_ilp<B, Mul1>(raw, x, y, k, n, row_index, col_tile);
      return;
    }
  }
  __shared__ float partial[8][16];
  unsigned thread = threadIdx.x, warp = thread / 32, lane = thread % 32,
           col = lane % 16;
  float acc = 0;
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const uint32_t *packed =
        raw + (static_cast<size_t>(tile) * (n / 16) + col_tile) * (8 * B);
    for (unsigned row = (lane / 16) * 8; row < (lane / 16) * 8 + 8; ++row)
      acc = fmaf(weight<B, Mul1>(packed, row, col),
                 x[static_cast<size_t>(row_index) * k + tile * 16 + row], acc);
  }
  acc += __shfl_xor_sync(0xffffffff, acc, 16);
  if (lane < 16)
    partial[warp][col] = acc;
  __syncthreads();
  if (thread < 16) {
    float sum = 0;
    for (unsigned w = 0; w < 8; ++w)
      sum += partial[w][thread];
    y[static_cast<size_t>(row_index) * n + col_tile * 16 + thread] = sum;
  }
}
template <int B, bool Mul1>
__global__ void __launch_bounds__(256, 4) product(const uint32_t *raw, const float *x, float *y, int k,
                        int n, bool warp_layout) {
  product_body<B, Mul1>(raw, x, y, k, n, warp_layout, blockIdx.y);
}
template <bool GateUp, bool Mul1>
__global__ void __launch_bounds__(256, 4) selected_product_4x(const Exl3Plane *selection,
                                    const uint32_t *ids, int part, const float *x,
                                    float *y, int k, int n) {
  const unsigned row = blockIdx.y;
  if constexpr (GateUp) {
    part = blockIdx.z;
    x += static_cast<size_t>(part) * gridDim.y * k;
    y += static_cast<size_t>(part) * gridDim.y * n;
  }
  const auto &plane = selection[3 * (ids ? ids[row] : row) + part];
  if (plane.bits == 3) {
    product_warp_layout_4x<3, Mul1>(plane.raw, x, y, k, n, row);
    return;
  }
  if (plane.bits == 4) {
    product_warp_layout_4x<4, Mul1>(plane.raw, x, y, k, n, row);
    return;
  }
  for (unsigned c = 0; c < 4; ++c) {
    const unsigned ct = blockIdx.x * 4 + c;
#define RATE4(B) case B: product_body<B, Mul1>(plane.raw, x, y, k, n, true, row, ct); break
    switch (plane.bits) {
      RATE4(1); RATE4(2); RATE4(5); RATE4(6); RATE4(7); RATE4(8);
    }
#undef RATE4
    if (c + 1 < 4) __syncthreads();
  }
}

template <bool GateUp, bool Mul1>
__global__ void __launch_bounds__(256, 4) selected_product(const Exl3Plane *selection,
                                 const uint32_t *ids, int part, const float *x,
                                 float *y, int k, int n, bool warp_layout) {
  if constexpr (GateUp) {
    part = blockIdx.z;
    x += static_cast<size_t>(part) * gridDim.y * k;
    y += static_cast<size_t>(part) * gridDim.y * n;
  }
  const auto &plane =
      selection[3 * (ids ? ids[blockIdx.y] : blockIdx.y) + part];
#define SELECTED_RATE(B)                                                       \
  case B:                                                                      \
    product_body<B, Mul1>(plane.raw, x, y, k, n, warp_layout, blockIdx.y);     \
    break
  switch (plane.bits) {
    SELECTED_RATE(1);
    SELECTED_RATE(2);
    SELECTED_RATE(3);
    SELECTED_RATE(4);
    SELECTED_RATE(5);
    SELECTED_RATE(6);
    SELECTED_RATE(7);
    SELECTED_RATE(8);
  }
#undef SELECTED_RATE
}

// Share the eight decoded weights per lane across prompt rows using the same trunk.
// Each output uses the single-row kernel's FMA, warp and cross-warp reduction order.
template <int B, int Rows, bool Mul1>
__device__ __forceinline__ void grouped_product_rows(const uint32_t *raw, const float *input,
                                float *output, int k, int n, unsigned first_row, unsigned end_row,
                                float partial[][8][16]) {
  static_assert(B >= 1 && B <= 4);
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned out_pair = lane / 4, in_pair = 2 * (lane % 4);
  const unsigned start = ((8 * lane + 1) * B + 256 * B - 16) % (256 * B);
  const unsigned word = start / 32, offset = start % 32;
  float sum[Rows][2] = {};
  __shared__ uint32_t wbuf[8][32];
  const unsigned next_word = (word + 1) % (8 * B);
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const uint32_t *packed = raw + (static_cast<size_t>(tile) * (n / 16) + blockIdx.x) * (8 * B);
    if (lane < 8 * B) wbuf[warp][lane] = __ldcs(&packed[lane]);
    float xv[Rows][4];
#pragma unroll
    for (unsigned row = 0; row < Rows; ++row) {
      if (first_row + row < end_row) {
        const float *xt = input + static_cast<size_t>(first_row + row) * k + tile * 16 + in_pair;
        const float2 x01 = *reinterpret_cast<const float2 *>(xt);
        const float2 x23 = *reinterpret_cast<const float2 *>(xt + 8);
        xv[row][0] = x01.x; xv[row][1] = x01.y; xv[row][2] = x23.x; xv[row][3] = x23.y;
      } else {
#pragma unroll
        for (unsigned elem = 0; elem < 4; ++elem) xv[row][elem] = 0.f;
      }
    }
    __syncwarp();
    const uint32_t hi = wbuf[warp][word], lo = wbuf[warp][next_word];
#pragma unroll
    for (unsigned out = 0; out < 2; ++out) {
#pragma unroll
      for (unsigned elem = 0; elem < 4; ++elem) {
        const unsigned shift = offset + (4 * out + elem) * B;
        const uint32_t bits = shift < 32 ? __funnelshift_l(lo, hi, shift) >> 16 : (lo << (shift - 32)) >> 16;
        const float w = decode_codeword<Mul1>(bits);
#pragma unroll
        for (unsigned row = 0; row < Rows; ++row) sum[row][out] = fmaf(w, xv[row][elem], sum[row][out]);
      }
    }
  }
#pragma unroll
  for (unsigned row = 0; row < Rows; ++row) {
#pragma unroll
    for (unsigned out = 0; out < 2; ++out) {
      float v = sum[row][out];
      v += __shfl_down_sync(0xffffffff, v, 2);
      v += __shfl_down_sync(0xffffffff, v, 1);
      if ((lane & 3) == 0) partial[row][warp][out_pair + 8 * out] = v;
    }
  }
  __syncthreads();
  if (tid < 16 * Rows) {
    const unsigned row = tid / 16, col = tid % 16;
    if (first_row + row < end_row) {
      float acc = 0.f;
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) acc += partial[row][w][col];
      output[static_cast<size_t>(first_row + row) * n + blockIdx.x * 16 + col] = acc;
    }
  }
}

// Same accumulation order as grouped_product_rows; two tiles' loads are issued before decoding.
template <int B, int Rows, bool Mul1>
__device__ __forceinline__ void grouped_product_rows_ilp(const uint32_t *raw, const float *input,
                                float *output, int k, int n, unsigned first_row, unsigned end_row,
                                float partial[][8][16]) {
  static_assert(B >= 1 && B <= 4);
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned out_pair = lane / 4, in_pair = 2 * (lane % 4);
  const unsigned start = ((8 * lane + 1) * B + 256 * B - 16) % (256 * B);
  const unsigned word = start / 32, offset = start % 32;
  const unsigned next_word = (word + 1) % (8 * B);
  float sum[Rows][2] = {};
  const unsigned tiles = k / 16;
  constexpr unsigned D = 2;
  for (unsigned base = warp; base < tiles; base += 8 * D) {
    uint32_t hi[D], lo[D];
    float xv[D][Rows][4];
#pragma unroll
    for (unsigned j = 0; j < D; ++j) {
      const unsigned tile = base + 8 * j;
      if (tile < tiles) {
        const uint32_t *packed = raw + (static_cast<size_t>(tile) * (n / 16) + blockIdx.x) * (8 * B);
        hi[j] = __ldcs(&packed[word]);
        lo[j] = __ldcs(&packed[next_word]);
#pragma unroll
        for (unsigned row = 0; row < Rows; ++row) {
          if (first_row + row < end_row) {
            const float *xt = input + static_cast<size_t>(first_row + row) * k + tile * 16 + in_pair;
            const float2 x01 = *reinterpret_cast<const float2 *>(xt);
            const float2 x23 = *reinterpret_cast<const float2 *>(xt + 8);
            xv[j][row][0] = x01.x; xv[j][row][1] = x01.y; xv[j][row][2] = x23.x; xv[j][row][3] = x23.y;
          } else {
#pragma unroll
            for (unsigned elem = 0; elem < 4; ++elem) xv[j][row][elem] = 0.f;
          }
        }
      }
    }
#pragma unroll
    for (unsigned j = 0; j < D; ++j) {
      if (base + 8 * j >= tiles) break;
#pragma unroll
      for (unsigned out = 0; out < 2; ++out) {
#pragma unroll
        for (unsigned elem = 0; elem < 4; ++elem) {
          const unsigned shift = offset + (4 * out + elem) * B;
          const uint32_t bits = shift < 32 ? __funnelshift_l(lo[j], hi[j], shift) >> 16 : (lo[j] << (shift - 32)) >> 16;
          const float w = decode_codeword<Mul1>(bits);
#pragma unroll
          for (unsigned row = 0; row < Rows; ++row) sum[row][out] = fmaf(w, xv[j][row][elem], sum[row][out]);
        }
      }
    }
  }
#pragma unroll
  for (unsigned row = 0; row < Rows; ++row) {
#pragma unroll
    for (unsigned out = 0; out < 2; ++out) {
      float v = sum[row][out];
      v += __shfl_down_sync(0xffffffff, v, 2);
      v += __shfl_down_sync(0xffffffff, v, 1);
      if ((lane & 3) == 0) partial[row][warp][out_pair + 8 * out] = v;
    }
  }
  __syncthreads();
  if (tid < 16 * Rows) {
    const unsigned row = tid / 16, col = tid % 16;
    if (first_row + row < end_row) {
      float acc = 0.f;
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) acc += partial[row][w][col];
      output[static_cast<size_t>(first_row + row) * n + blockIdx.x * 16 + col] = acc;
    }
  }
}

template <int B, int Rows, bool Mul1>
__global__ void __launch_bounds__(256, 4) grouped_product(const uint32_t *raw, const float *input, float *output,
                                int k, int n, int total_rows) {
  __shared__ float partial[Rows][8][16];
  grouped_product_rows<B, Rows, Mul1>(raw, input, output, k, n, blockIdx.y * Rows, total_rows, partial);
}

template <int B, bool Mul1>
__device__ __forceinline__ void routed_product_rows(const Exl3Plane &plane,
    const float *input, float *output, int k, int n, unsigned first, unsigned count,
    float partial[][8][16]) {
  if constexpr (B == 3 || B == 4) {
    if (count == 2) {
      grouped_product_rows_ilp<B, 2, Mul1>(plane.raw, input, output, k, n, first, first + count, partial);
      return;
    }
    if (count >= 3) {
      grouped_product_rows_ilp<B, 4, Mul1>(plane.raw, input, output, k, n, first, first + count, partial);
      return;
    }
  }
  for (unsigned row = first; row < first + count; ++row) {
    product_body<B, Mul1>(plane.raw, input, output, k, n, true, row);
    if (row + 1 < first + count) __syncthreads();
  }
}

// Every group resides in the current descriptor subtile and names one physical expert.
// Only the product is shared. Rotations and down scatter keep each pair's original rank.
template <bool Mul1>
__device__ __forceinline__ void routed_group_body(const Exl3Plane *selection,
    int part, const float *input, float *output, int k, int n) {
  __shared__ float partial[4][8][16];
  const uint32_t group = static_cast<uint32_t>(selection[3 * blockIdx.y].reserved);
  const unsigned first = group & 0xffffu, count = (group >> 16) + 1;
  const auto &plane = selection[3 * first + part];
#define ROUTED_RATE(B) case B: routed_product_rows<B, Mul1>(plane, input, output, k, n, first, count, partial); break
  switch (plane.bits) {
    ROUTED_RATE(1); ROUTED_RATE(2); ROUTED_RATE(3); ROUTED_RATE(4);
    ROUTED_RATE(5); ROUTED_RATE(6); ROUTED_RATE(7); ROUTED_RATE(8);
  }
#undef ROUTED_RATE
}

template <bool Mul1>
__global__ void __launch_bounds__(256, 4) routed_group_product(const Exl3Plane *selection,
    int part, const float *input, float *output, int k, int n) {
  routed_group_body<Mul1>(selection, part, input, output, k, n);
}

template <bool Mul1>
__global__ void __launch_bounds__(256, 4) routed_gate_up_product(const Exl3Plane *selection, int pairs,
    const float *input, float *output, int k, int n) {
  const int part = blockIdx.z;
  // gridDim.y counts groups. Each scratch panel contains all routed pairs.
  const size_t panel = static_cast<size_t>(part) * pairs;
  routed_group_body<Mul1>(selection, part, input + panel * k, output + panel * n, k, n);
}


// ---- Tensor-core routed group product (prefill) -------------------------------------------------
// One block: one expert group (consecutive pairs) x 64 output columns. Each warp owns one 16-column
// tile. The EXL3 lane layout equals the m16n8k16 B fragment: a lane decodes its 8 states straight
// into two B fragments (n0-7, n8-15). Activations (rotated, f32) are rounded to f16 in shared
// memory; accumulation is f32. Used only for multi-row prefill groups.
static int g_exl3_mma = 0;
extern "C" void memra_exl3_set_mma(int enabled) { g_exl3_mma = enabled; }

template <bool Mul1>
__device__ __forceinline__ __half decode_codeword_h(uint32_t bits) {
  if constexpr (Mul1) {
    const uint32_t hash = bits * 0x83dcd12dU;
    const __half h = __ushort_as_half(0x6400U + __vsadu4(hash, 0U));
    return __hfma(h, __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
  } else {
    const uint32_t pair = ((bits * 0xcbac1fedU) & 0x8fff8fffU) ^ 0x3b603b60U;
    return __hadd(__ushort_as_half(pair & 0xffffU), __ushort_as_half(pair >> 16));
  }
}

template <int B, bool Mul1>
__device__ __forceinline__ void decode_b_frags(const uint32_t *packed, unsigned lane, uint32_t b[2][2]) {
  __half v[8];
  if constexpr (B <= 4) {
    const unsigned start = ((8 * lane + 1) * B + 256 * B - 16) % (256 * B);
    const unsigned word = start / 32, offset = start % 32, next_word = (word + 1) % (8 * B);
    const uint32_t hi = __ldg(&packed[word]), lo = __ldg(&packed[next_word]);
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned shift = offset + i * B;
      const uint32_t bits = shift < 32 ? __funnelshift_l(lo, hi, shift) >> 16 : (lo << (shift - 32)) >> 16;
      v[i] = decode_codeword_h<Mul1>(bits);
    }
  } else {
    const unsigned kq = lane % 4, nn = lane / 4;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned r = 2 * kq + (i & 1) + 8 * ((i >> 1) & 1), c = nn + 8 * (i >> 2);
      v[i] = __float2half(weight<B, Mul1>(packed, r, c));
    }
  }
#pragma unroll
  for (unsigned out = 0; out < 2; ++out) {
    __half2 b0 = __halves2half2(v[out * 4 + 0], v[out * 4 + 1]);
    __half2 b1 = __halves2half2(v[out * 4 + 2], v[out * 4 + 3]);
    b[out][0] = *reinterpret_cast<uint32_t *>(&b0);
    b[out][1] = *reinterpret_cast<uint32_t *>(&b1);
  }
}

__device__ __forceinline__ void mma_16816(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

constexpr int MMA_MT = 64;   // rows per pass
constexpr int MMA_KC = 64;   // k per shared stage
constexpr int MMA_LD = MMA_KC + 8;

template <int B, bool Mul1>
__device__ __forceinline__ void routed_group_mma_rows(const uint32_t *raw, const float *input, float *output,
    int k, int n, unsigned first, unsigned count, __half (*As)[MMA_LD]) {
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned col_tile = blockIdx.x * 4 + warp;
  for (unsigned m0 = 0; m0 < count; m0 += MMA_MT) {
    const unsigned rows = min((unsigned)MMA_MT, count - m0);
    float acc[MMA_MT / 16][2][4] = {};
    for (int kc = 0; kc < k; kc += MMA_KC) {
      __syncthreads();
      // 64 x 64 f32 -> f16: 1024 float4, 8 per thread.
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int e = (tid + i * 128) * 4, r = e / MMA_KC, c = e % MMA_KC;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (r < (int)rows)
          v = *reinterpret_cast<const float4 *>(input + static_cast<size_t>(first + m0 + r) * k + kc + c);
        __half2 h01 = __floats2half2_rn(v.x, v.y), h23 = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<__half2 *>(&As[r][c]) = h01;
        *reinterpret_cast<__half2 *>(&As[r][c + 2]) = h23;
      }
      __syncthreads();
#pragma unroll
      for (int ks = 0; ks < MMA_KC / 16; ++ks) {
        const unsigned tile = (kc / 16) + ks;
        const uint32_t *packed = raw + (static_cast<size_t>(tile) * (n / 16) + col_tile) * (8 * B);
        uint32_t b[2][2];
        decode_b_frags<B, Mul1>(packed, lane, b);
#pragma unroll
        for (int mt = 0; mt < MMA_MT / 16; ++mt) {
          if (mt * 16 >= (int)rows) break;
          uint32_t a[4];
          const __half *p = &As[mt * 16 + (lane % 16)][ks * 16 + (lane / 16) * 8];
          const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
          mma_16816(acc[mt][0], a, b[0]);
          mma_16816(acc[mt][1], a, b[1]);
        }
      }
    }
    const unsigned g = lane / 4, t = lane % 4;
#pragma unroll
    for (int mt = 0; mt < MMA_MT / 16; ++mt) {
#pragma unroll
      for (int nb = 0; nb < 2; ++nb) {
        const unsigned col = col_tile * 16 + nb * 8 + 2 * t;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const unsigned r = mt * 16 + g + 8 * half;
          if (r < rows) {
            float2 v = make_float2(acc[mt][nb][2 * half], acc[mt][nb][2 * half + 1]);
            *reinterpret_cast<float2 *>(output + static_cast<size_t>(first + m0 + r) * n + col) = v;
          }
        }
      }
    }
  }
}

template <bool Mul1, bool GateUp>
__global__ void __launch_bounds__(128) routed_group_mma(const Exl3Plane *selection, int part, int pairs,
    const float *input, float *output, int k, int n) {
  __shared__ __align__(16) __half As[MMA_MT][MMA_LD];
  if constexpr (GateUp) {
    part = blockIdx.z;
    const size_t panel = static_cast<size_t>(part) * pairs;
    input += panel * k;
    output += panel * n;
  }
  const uint32_t group = static_cast<uint32_t>(selection[3 * blockIdx.y].reserved);
  const unsigned first = group & 0xffffu, count = (group >> 16) + 1;
  const auto &plane = selection[3 * first + part];
#define MMA_RATE(B) case B: routed_group_mma_rows<B, Mul1>(plane.raw, input, output, k, n, first, count, As); break
  switch (plane.bits) {
    MMA_RATE(1); MMA_RATE(2); MMA_RATE(3); MMA_RATE(4);
    MMA_RATE(5); MMA_RATE(6); MMA_RATE(7); MMA_RATE(8);
  }
#undef MMA_RATE
}

// K6/K8 MUL1 verifier: stage each packed tile once and share the eight weights
// across target rows. Match product_body's two half-column sums bit for bit.
template <int Bits, int Rows>
__global__ void exl3_head_rows(const uint32_t *raw, const float *x, float *y,
                               int k, int n) {
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned col = lane % 16, base = (lane / 16) * 8;
  constexpr int words = Bits * 8;
  __shared__ uint32_t buf[8][words];
  __shared__ float partial[Rows][8][16];
  float sum[Rows] = {};
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const auto src = raw + (static_cast<size_t>(tile) * (n / 16) + blockIdx.x) * words;
#pragma unroll
    for (int j = lane; j < words; j += 32) buf[warp][j] = __ldcs(src + j);
    // The lane's eight inputs per row are contiguous: two 16-byte loads per row instead of
    // eight scalar ones. Same products, same order.
    float xv[Rows][8];
#pragma unroll
    for (int r = 0; r < Rows; r++) {
      const float4 *p = reinterpret_cast<const float4 *>(x + r * k + tile * 16 + base);
      const float4 lo = __ldg(p), hi = __ldg(p + 1);
      xv[r][0] = lo.x; xv[r][1] = lo.y; xv[r][2] = lo.z; xv[r][3] = lo.w;
      xv[r][4] = hi.x; xv[r][5] = hi.y; xv[r][6] = hi.z; xv[r][7] = hi.w;
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const float a = weight<Bits, true>(buf[warp], base + j, col);
#pragma unroll
      for (int r = 0; r < Rows; r++)
        sum[r] = fmaf(a, xv[r][j], sum[r]);
    }
    __syncwarp();
  }
#pragma unroll
  for (int r = 0; r < Rows; r++) {
    sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 16);
    if (lane < 16) partial[r][warp][col] = sum[r];
  }
  __syncthreads();
  if (tid < 16 * Rows) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 8; w++) a += partial[tid / 16][w][col];
    y[(tid / 16) * n + blockIdx.x * 16 + col] = a;
  }
}

template <bool Mul1>
int apply_rows(int bits, int rows, int k, int n,
                                    int logical_k, int emit, int dst_stride,
                                    int elem_stride, const uint32_t *raw,
                                    const __half *su, const __half *sv,
                                    const float *x, float *xh, float *yh,
                                    float *y, void *stream_ptr,
                                    int warp_layout, int grouped_rows) {
  if (rows <= 0 || rows > 65535 || k <= 0 || n <= 0 || k % 128 || n % 128 ||
      logical_k <= 0 || logical_k > k || emit <= 0 || emit > n ||
      elem_stride <= 0 || dst_stride < (int64_t)(emit - 1) * elem_stride + 1 ||
      bits < 1 || bits > 8 || !raw || !su || !sv || !x || !xh || !yh || !y)
    return cudaErrorInvalidValue;
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  rotate<true><<<dim3(k / 128, rows), 128, 0, stream>>>(x, su, xh, logical_k, k,
                                                        logical_k, 1);
  if (auto err = cudaGetLastError(); err != cudaSuccess)
    return err;
#define EXL3_RATE(B)                                                           \
  case B:                                                                      \
    product<B, Mul1><<<dim3(n / 16, rows), 256, 0, stream>>>(raw, xh, yh, k, n,      \
                                                       warp_layout != 0);      \
    break
  if (Mul1 && grouped_rows == 2 && rows >= 2 && rows <= 9 && (bits == 6 || bits == 8)) {
#define HEAD_ROWS(B, R) case B * 10 + R: exl3_head_rows<B, R><<<n / 16, 256, 0, stream>>>(raw, xh, yh, k, n); break
    switch (bits * 10 + rows) {
      HEAD_ROWS(6, 2); HEAD_ROWS(6, 3); HEAD_ROWS(6, 4);
      HEAD_ROWS(6, 5); HEAD_ROWS(6, 6); HEAD_ROWS(6, 7); HEAD_ROWS(6, 8); HEAD_ROWS(6, 9);
      HEAD_ROWS(8, 2); HEAD_ROWS(8, 3); HEAD_ROWS(8, 4);
      HEAD_ROWS(8, 5); HEAD_ROWS(8, 6); HEAD_ROWS(8, 7); HEAD_ROWS(8, 8); HEAD_ROWS(8, 9);
    }
#undef HEAD_ROWS
  } else if (grouped_rows == 1 && warp_layout && rows >= 2 && (bits == 3 || bits == 4)) {
    constexpr int group = 4;
    const dim3 grid(n / 16, (rows + group - 1) / group);
    if (bits == 3) {
      grouped_product<3, group, Mul1><<<grid, 256, 0, stream>>>(raw, xh, yh, k, n, rows);
    } else {
      grouped_product<4, group, Mul1><<<grid, 256, 0, stream>>>(raw, xh, yh, k, n, rows);
    }
  } else {
    switch (bits) {
      EXL3_RATE(1);
      EXL3_RATE(2);
      EXL3_RATE(3);
      EXL3_RATE(4);
      EXL3_RATE(5);
      EXL3_RATE(6);
      EXL3_RATE(7);
      EXL3_RATE(8);
    }
  }
#undef EXL3_RATE
  if (auto err = cudaGetLastError(); err != cudaSuccess)
    return err;
  rotate<false><<<dim3(n / 128, rows), 128, 0, stream>>>(
      yh, sv, y, n, dst_stride, emit, elem_stride);
  return cudaGetLastError();
}

// Each entry describes gate, up and down. A resident bank is indexed with the
// device router IDs. The paged path already arranged entries in routed-pair
// order and passes null IDs.
template <bool Mul1, bool Mapped = false>
int apply_selected(const Exl3Plane *selection,
                                       const uint32_t *ids, int part, int pairs,
                                       int repeat, int k, int n, int logical_k,
                                       int logical_n, int elem_stride,
                                       const float *x, float *xh, float *yh,
                                       float *y, void *stream_ptr,
                                       int warp_layout, const uint32_t *pair_map = nullptr,
                                       int group_count = 0) {
  if (!selection || part < 0 || part > 3 || pairs <= 0 || pairs > 65535 ||
      repeat <= 0 || (!Mapped && pairs % repeat) || (Mapped && !pair_map) || k <= 0 || n <= 0 || k % 128 || n % 128 ||
      logical_k <= 0 || logical_k > k || logical_n <= 0 || logical_n > n ||
      (elem_stride != 1 && elem_stride != 2) || !x || !xh || !yh || !y)
    return cudaErrorInvalidValue;
  auto stream = static_cast<cudaStream_t>(stream_ptr);
  if (part == 3) {
    // Both matrices retain their own scales and rotation panel. Mapped pairs
    // read the original token row and write alternating local SwiGLU entries.
    if (elem_stride != 2 || (!Mapped && repeat != pairs))
      return cudaErrorInvalidValue;
    rotate<true, true, true, Mapped><<<dim3(k / 128, pairs, 2), 128, 0, stream>>>(
        x, nullptr, xh, logical_k, k, logical_k, 1, selection, 0, repeat, ids, pair_map);
    if (auto err = cudaGetLastError(); err != cudaSuccess)
      return err;
    if (group_count && g_exl3_mma) {
      routed_group_mma<Mul1, true><<<dim3(n / 64, group_count, 2), 128, 0, stream>>>(
          selection, 0, pairs, xh, yh, k, n);
    } else if (group_count) {
      routed_gate_up_product<Mul1><<<dim3(n / 16, group_count, 2), 256, 0, stream>>>(
          selection, pairs, xh, yh, k, n);
    } else {
      if (warp_layout && pairs >= 4) {
        selected_product_4x<true, Mul1><<<dim3(n / 64, pairs, 2), 256, 0, stream>>>(
            selection, ids, 0, xh, yh, k, n);
      } else {
        selected_product<true, Mul1><<<dim3(n / 16, pairs, 2), 256, 0, stream>>>(
            selection, ids, 0, xh, yh, k, n, warp_layout != 0);
      }
    }
    if (auto err = cudaGetLastError(); err != cudaSuccess)
      return err;
    rotate<false, true, true, Mapped><<<dim3(n / 128, pairs, 2), 128, 0, stream>>>(
        yh, nullptr, y, n, logical_n * elem_stride, logical_n, elem_stride,
        selection, 0, 1, ids, pair_map);
    return cudaGetLastError();
  }
  rotate<true, true, false, Mapped><<<dim3(k / 128, pairs), 128, 0, stream>>>(
      x, nullptr, xh, logical_k, k, logical_k, 1, selection, part, repeat, ids, pair_map);
  if (auto err = cudaGetLastError(); err != cudaSuccess)
    return err;
  if (group_count && g_exl3_mma) {
    routed_group_mma<Mul1, false><<<dim3(n / 64, group_count), 128, 0, stream>>>(
        selection, part, pairs, xh, yh, k, n);
  } else if (group_count) {
    routed_group_product<Mul1><<<dim3(n / 16, group_count), 256, 0, stream>>>(
        selection, part, xh, yh, k, n);
  } else {
    if (warp_layout && pairs >= 4) {
      selected_product_4x<false, Mul1><<<dim3(n / 64, pairs), 256, 0, stream>>>(
          selection, ids, part, xh, yh, k, n);
    } else {
      selected_product<false, Mul1><<<dim3(n / 16, pairs), 256, 0, stream>>>(
          selection, ids, part, xh, yh, k, n, warp_layout != 0);
    }
  }
  if (auto err = cudaGetLastError(); err != cudaSuccess)
    return err;
  rotate<false, true, false, Mapped><<<dim3(n / 128, pairs), 128, 0, stream>>>(
      yh, nullptr, y, n, logical_n * elem_stride, logical_n, elem_stride,
      selection, part, 1, ids, pair_map);
  return cudaGetLastError();
}

} // namespace

extern "C" int memra_exl3_apply_rows(uint32_t multiplier, int bits, int rows, int k, int n,
                                    int logical_k, int emit, int dst_stride, int elem_stride,
                                    const uint32_t *raw, const __half *su, const __half *sv,
                                    const float *x, float *xh, float *yh, float *y,
                                    void *stream_ptr, int warp_layout, int grouped_rows) {
  if (multiplier == 0x83dcd12dU)
    return apply_rows<true>(bits, rows, k, n, logical_k, emit, dst_stride, elem_stride,
                            raw, su, sv, x, xh, yh, y, stream_ptr, warp_layout, grouped_rows);
  if (multiplier == 0xcbac1fedU)
    return apply_rows<false>(bits, rows, k, n, logical_k, emit, dst_stride, elem_stride,
                             raw, su, sv, x, xh, yh, y, stream_ptr, warp_layout, grouped_rows);
  return cudaErrorInvalidValue;
}

extern "C" int memra_exl3_selected(uint32_t multiplier, const Exl3Plane *selection,
                                   const uint32_t *ids, int part, int pairs, int repeat,
                                   int k, int n, int logical_k, int logical_n, int elem_stride,
                                   const float *x, float *xh, float *yh, float *y,
                                   void *stream_ptr, int warp_layout) {
  if (multiplier == 0x83dcd12dU)
    return apply_selected<true>(selection, ids, part, pairs, repeat, k, n, logical_k, logical_n,
                                elem_stride, x, xh, yh, y, stream_ptr, warp_layout);
  if (multiplier == 0xcbac1fedU)
    return apply_selected<false>(selection, ids, part, pairs, repeat, k, n, logical_k, logical_n,
                                 elem_stride, x, xh, yh, y, stream_ptr, warp_layout);
  return cudaErrorInvalidValue;
}

extern "C" int memra_exl3_selected_mapped(uint32_t multiplier, const Exl3Plane *selection,
                                          const uint32_t *pairs_map, int part, int pairs, int repeat,
                                          int k, int n, int logical_k, int logical_n, int elem_stride,
                                          const float *x, float *xh, float *yh, float *y,
                                          void *stream_ptr, int warp_layout) {
  if (multiplier == 0x83dcd12dU)
    return apply_selected<true, true>(selection, nullptr, part, pairs, repeat, k, n, logical_k,
        logical_n, elem_stride, x, xh, yh, y, stream_ptr, warp_layout, pairs_map);
  if (multiplier == 0xcbac1fedU)
    return apply_selected<false, true>(selection, nullptr, part, pairs, repeat, k, n, logical_k,
        logical_n, elem_stride, x, xh, yh, y, stream_ptr, warp_layout, pairs_map);
  return cudaErrorInvalidValue;
}

extern "C" int memra_exl3_routed(uint32_t multiplier, const Exl3Plane *selection,
                                 const uint32_t *ids_or_pair_map, int part, int pairs, int repeat,
                                 int k, int n, int logical_k, int logical_n, int elem_stride,
                                 const float *x, float *xh, float *yh, float *y, void *stream_ptr,
                                 int warp_layout, int mapped, int group_count) {
  if (group_count == 0) {
    auto baseline = mapped ? memra_exl3_selected_mapped : memra_exl3_selected;
    return baseline(multiplier, selection, ids_or_pair_map, part, pairs, repeat, k, n,
                    logical_k, logical_n, elem_stride, x, xh, yh, y, stream_ptr, warp_layout);
  }
  if (!mapped || !warp_layout || group_count <= 0 || group_count > pairs)
    return cudaErrorInvalidValue;
  if (multiplier == 0x83dcd12dU)
    return apply_selected<true, true>(selection, nullptr, part, pairs, repeat, k, n, logical_k,
        logical_n, elem_stride, x, xh, yh, y, stream_ptr, warp_layout, ids_or_pair_map, group_count);
  if (multiplier == 0xcbac1fedU)
    return apply_selected<false, true>(selection, nullptr, part, pairs, repeat, k, n, logical_k,
        logical_n, elem_stride, x, xh, yh, y, stream_ptr, warp_layout, ids_or_pair_map, group_count);
  return cudaErrorInvalidValue;
}

// Uniform projection rate per bank, in half bits. Each warp consumes a 16x16
// tile. A 3.5-bit tile appends 3,4,3,4,... bits; the 16-bit state ends at
// floor((position+1)*rate2/2), including across the circular tile boundary.
namespace {
// Load four tiles before consuming any. Align the incoming state and its
// following 4*R bits in two registers; wrap the ring at the word loads.
// The caller checks k % (128*ILP) == 0 before launching.
template<int R, int ILP>
__device__ __forceinline__ void exl3_bank_tiles(const Exl3Plane *planes, const uint32_t *ids,
                                                int part, const float *x, float *y, int k, int n) {
  static_assert(R == 7 || R == 8 || R == 10);
  constexpr unsigned words = 4 * R;
  __shared__ float partial[8][16];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned row = blockIdx.y, col = blockIdx.x;
  const auto raw = planes[3 * ids[row] + part].raw;
  const unsigned start = (lane * words + words * 32 - 16) % (words * 32);
  const unsigned w0 = start / 32, w1 = (w0 + 1) % words, w2 = (w0 + 2) % words;
  float sum[2] = {};
  for (unsigned base = warp; base < k / 16; base += 8 * ILP) {
    uint32_t hi[ILP], mid[ILP], lo[ILP];
    float2 a[ILP], b[ILP];
#pragma unroll
    for (unsigned j = 0; j < ILP; ++j) {
      unsigned i = base + 8 * j;
      const auto p = raw + (static_cast<size_t>(i) * (n / 16) + col) * words;
      const auto v = x + row * k + i * 16 + 2 * (lane % 4);
      hi[j] = __ldcs(p + w0);
      mid[j] = __ldcs(p + w1);
      if constexpr (R != 8) lo[j] = __ldcs(p + w2);
      a[j] = *reinterpret_cast<const float2 *>(v);
      b[j] = *reinterpret_cast<const float2 *>(v + 8);
    }
#pragma unroll
    for (unsigned j = 0; j < ILP; ++j) {
      unsigned u = __funnelshift_l(mid[j], hi[j], start % 32);
      unsigned v;
      if constexpr (R == 8) v = mid[j] << 16;
      else v = __funnelshift_l(lo[j], mid[j], start % 32);
      const float xv[] = {a[j].x, a[j].y, b[j].x, b[j].y};
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned shift = (i + 1) * R / 2;
        uint32_t code = shift < 32 ? __funnelshift_l(v, u, shift) >> 16 : (v << (shift - 32)) >> 16;
        sum[i / 4] = fmaf(decode_codeword<true>(code), xv[i % 4], sum[i / 4]);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < 2; ++j) {
    float a = sum[j];
    a += __shfl_down_sync(0xffffffff, a, 2);
    a += __shfl_down_sync(0xffffffff, a, 1);
    if (!(lane & 3)) partial[warp][lane / 4 + 8 * j] = a;
  }
  __syncthreads();
  if (tid < 16) {
    float a = 0.f;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) a += partial[w][tid];
    y[row * n + col * 16 + tid] = a;
  }
}


// Prefill: pairs sorted by expert, grouped in runs of up to EXL3_G rows of the same expert, so
// (EXL3_G * 16 must not exceed the 256-thread block: the final write uses one thread per value)
//
// each trellis tile is decoded once per group instead of once per pair. Per row the arithmetic
// is exl3_bank_tiles' exactly (warp/lane split, ILP order, fmaf chain, shuffles, cross-warp
// sum), so outputs are bit-identical to the per-pair kernel.
#define EXL3_G 16
__global__ void exl3_group_build(const uint32_t *ids, int pairs, int experts, uint32_t *order,
                                 uint2 *groups, uint32_t *ngroups) {
  extern __shared__ uint32_t sm[];
  uint32_t *cnt = sm, *off = sm + experts, *gof = sm + 2 * experts, *fill = sm + 3 * experts;
  const int tid = threadIdx.x, nt = blockDim.x;
  for (int e = tid; e < experts; e += nt) { cnt[e] = 0; fill[e] = 0; }
  __syncthreads();
  for (int p = tid; p < pairs; p += nt) atomicAdd(&cnt[ids[p]], 1u);
  __syncthreads();
  if (tid == 0) {
    uint32_t o = 0, g = 0;
    for (int e = 0; e < experts; ++e) {
      off[e] = o; gof[e] = g;
      o += cnt[e]; g += (cnt[e] + EXL3_G - 1) / EXL3_G;
    }
    *ngroups = g;
  }
  __syncthreads();
  for (int e = tid; e < experts; e += nt) {
    const uint32_t c = cnt[e];
    for (uint32_t j = 0; j * EXL3_G < c; ++j)
      groups[gof[e] + j] = make_uint2(off[e] + j * EXL3_G, min((uint32_t)EXL3_G, c - j * EXL3_G));
  }
  for (int p = tid; p < pairs; p += nt) {
    const uint32_t e = ids[p];
    order[off[e] + atomicAdd(&fill[e], 1u)] = p;
  }
}

template<int R, int ILP>
__global__ void exl3_bank_grouped(const Exl3Plane *planes, const uint32_t *ids,
                                  const uint32_t *order, const uint2 *groups,
                                  const uint32_t *ngroups, int part, const float *x, float *y,
                                  int k, int n) {
  static_assert(R == 7 || R == 8 || R == 10);
  if (blockIdx.y >= *ngroups) return;
  constexpr unsigned words = 4 * R;
  __shared__ float partial[EXL3_G][8][16];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned col = blockIdx.x;
  const uint2 gr = groups[blockIdx.y];
  const unsigned cnt = gr.y;
  unsigned rows[EXL3_G];
#pragma unroll
  for (unsigned r = 0; r < EXL3_G; ++r) rows[r] = order[gr.x + (r < cnt ? r : 0)];
  const auto raw = planes[3 * ids[rows[0]] + part].raw;
  const unsigned start = (lane * words + words * 32 - 16) % (words * 32);
  const unsigned w0 = start / 32, w1 = (w0 + 1) % words, w2 = (w0 + 2) % words;
  float sum[EXL3_G][2];
#pragma unroll
  for (unsigned r = 0; r < EXL3_G; ++r) { sum[r][0] = 0.f; sum[r][1] = 0.f; }
  for (unsigned base = warp; base < k / 16; base += 8 * ILP) {
    uint32_t hi[ILP], mid[ILP], lo[ILP];
#pragma unroll
    for (unsigned j = 0; j < ILP; ++j) {
      unsigned i = base + 8 * j;
      const auto p = raw + (static_cast<size_t>(i) * (n / 16) + col) * words;
      hi[j] = __ldcs(p + w0);
      mid[j] = __ldcs(p + w1);
      if constexpr (R != 8) lo[j] = __ldcs(p + w2);
    }
    float wv[ILP][8];
#pragma unroll
    for (unsigned j = 0; j < ILP; ++j) {
      unsigned u = __funnelshift_l(mid[j], hi[j], start % 32);
      unsigned v;
      if constexpr (R == 8) v = mid[j] << 16;
      else v = __funnelshift_l(lo[j], mid[j], start % 32);
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned shift = (i + 1) * R / 2;
        uint32_t code = shift < 32 ? __funnelshift_l(v, u, shift) >> 16 : (v << (shift - 32)) >> 16;
        wv[j][i] = decode_codeword<true>(code);
      }
    }
#pragma unroll
    for (unsigned r = 0; r < EXL3_G; ++r) {
      if (r >= cnt) break;
#pragma unroll
      for (unsigned j = 0; j < ILP; ++j) {
        unsigned i = base + 8 * j;
        const auto v = x + rows[r] * k + i * 16 + 2 * (lane % 4);
        const float2 a = *reinterpret_cast<const float2 *>(v);
        const float2 b = *reinterpret_cast<const float2 *>(v + 8);
        const float xv[] = {a.x, a.y, b.x, b.y};
#pragma unroll
        for (unsigned q = 0; q < 8; ++q) sum[r][q / 4] = fmaf(wv[j][q], xv[q % 4], sum[r][q / 4]);
      }
    }
  }
#pragma unroll
  for (unsigned r = 0; r < EXL3_G; ++r) {
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
      float a = sum[r][j];
      a += __shfl_down_sync(0xffffffff, a, 2);
      a += __shfl_down_sync(0xffffffff, a, 1);
      if (!(lane & 3)) partial[r][warp][lane / 4 + 8 * j] = a;
    }
  }
  __syncthreads();
  if (tid < 16 * EXL3_G) {
    const unsigned r = tid / 16, c = tid % 16;
    if (r < cnt) {
      float a = 0.f;
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) a += partial[r][w][c];
      y[rows[r] * n + col * 16 + c] = a;
    }
  }
}


// Tensor-core variant of exl3_bank_grouped (MEMRA_EXL3_GROUPED_TC): the trellis tile's lane
// layout is the m16n8k16 B fragment (lane holds k = 2*(lane%4)+{0,1,8,9}, n = lane/4 and +8),
// so a warp decodes its tile, packs the codewords to fp16 and issues two mma.sync for up to
// 16 rows of the group. Codewords are exact binary16 values; the rows' rotated inputs go in as
// two fp16 terms (hi + lo), accumulated in fp32, so the result differs from the scalar kernel
// only by summation order (KL at the chunk-size reorder floor).
template<int R, int ILP>
__global__ void exl3_bank_grouped_tc(const Exl3Plane *planes, const uint32_t *ids,
                                     const uint32_t *order, const uint2 *groups,
                                     const uint32_t *ngroups, int part, const float *x, float *y,
                                     int k, int n) {
  static_assert(R == 7 || R == 8 || R == 10);
  if (blockIdx.y >= *ngroups) return;
  constexpr unsigned words = 4 * R;
  __shared__ float partial[8][16][16];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned col = blockIdx.x;
  const uint2 gr = groups[blockIdx.y];
  const unsigned cnt = gr.y;
  const unsigned r0 = lane / 4, r1 = r0 + 8;
  const unsigned row0 = order[gr.x + (r0 < cnt ? r0 : 0)];
  const unsigned row1 = order[gr.x + (r1 < cnt ? r1 : 0)];
  const bool v0 = r0 < cnt, v1 = r1 < cnt;
  const auto raw = planes[3 * ids[order[gr.x]] + part].raw;
  const unsigned start = (lane * words + words * 32 - 16) % (words * 32);
  const unsigned w0 = start / 32, w1 = (w0 + 1) % words, w2 = (w0 + 2) % words;
  float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
  const unsigned kk = 2 * (lane % 4);
  for (unsigned base = warp; base < k / 16; base += 8 * ILP) {
    uint32_t hi[ILP], mid[ILP], lo[ILP];
#pragma unroll
    for (unsigned j = 0; j < ILP; ++j) {
      unsigned i = base + 8 * j;
      const auto p = raw + (static_cast<size_t>(i) * (n / 16) + col) * words;
      hi[j] = __ldcs(p + w0);
      mid[j] = __ldcs(p + w1);
      if constexpr (R != 8) lo[j] = __ldcs(p + w2);
    }
#pragma unroll
    for (unsigned j = 0; j < ILP; ++j) {
      const unsigned i = base + 8 * j;
      unsigned u = __funnelshift_l(mid[j], hi[j], start % 32);
      unsigned v;
      if constexpr (R == 8) v = mid[j] << 16;
      else v = __funnelshift_l(lo[j], mid[j], start % 32);
      float w[8];
#pragma unroll
      for (unsigned q = 0; q < 8; ++q) {
        const unsigned shift = (q + 1) * R / 2;
        uint32_t code = shift < 32 ? __funnelshift_l(v, u, shift) >> 16 : (v << (shift - 32)) >> 16;
        w[q] = decode_codeword<true>(code);
      }
      // B fragments: n8 block 0 (cols lane/4) = w[0..4), block 1 (cols lane/4 + 8) = w[4..8)
      const __half2 b00 = __floats2half2_rn(w[0], w[1]), b01 = __floats2half2_rn(w[2], w[3]);
      const __half2 b10 = __floats2half2_rn(w[4], w[5]), b11 = __floats2half2_rn(w[6], w[7]);
      // A fragment: rows r0/r1, k = kk, kk+1 and kk+8, kk+9 of this 16-wide k tile
      const float *x0 = x + (size_t)row0 * k + i * 16 + kk, *x1 = x + (size_t)row1 * k + i * 16 + kk;
      const float2 a00 = v0 ? *reinterpret_cast<const float2 *>(x0) : make_float2(0.f, 0.f);
      const float2 a10 = v1 ? *reinterpret_cast<const float2 *>(x1) : make_float2(0.f, 0.f);
      const float2 a01 = v0 ? *reinterpret_cast<const float2 *>(x0 + 8) : make_float2(0.f, 0.f);
      const float2 a11 = v1 ? *reinterpret_cast<const float2 *>(x1 + 8) : make_float2(0.f, 0.f);
      // A = hi + lo (two fp16 terms): fp16-exact codewords times a near-fp32 input.
      const __half2 A0 = __floats2half2_rn(a00.x, a00.y), A1 = __floats2half2_rn(a10.x, a10.y);
      const __half2 A2 = __floats2half2_rn(a01.x, a01.y), A3 = __floats2half2_rn(a11.x, a11.y);
      const float2 f0 = __half22float2(A0), f1 = __half22float2(A1), f2 = __half22float2(A2), f3 = __half22float2(A3);
      const __half2 L0 = __floats2half2_rn(a00.x - f0.x, a00.y - f0.y), L1 = __floats2half2_rn(a10.x - f1.x, a10.y - f1.y);
      const __half2 L2 = __floats2half2_rn(a01.x - f2.x, a01.y - f2.y), L3 = __floats2half2_rn(a11.x - f3.x, a11.y - f3.y);
      const uint32_t ra0 = *reinterpret_cast<const uint32_t *>(&A0), ra1 = *reinterpret_cast<const uint32_t *>(&A1);
      const uint32_t ra2 = *reinterpret_cast<const uint32_t *>(&A2), ra3 = *reinterpret_cast<const uint32_t *>(&A3);
      const uint32_t rl0 = *reinterpret_cast<const uint32_t *>(&L0), rl1 = *reinterpret_cast<const uint32_t *>(&L1);
      const uint32_t rl2 = *reinterpret_cast<const uint32_t *>(&L2), rl3 = *reinterpret_cast<const uint32_t *>(&L3);
      const uint32_t rb00 = *reinterpret_cast<const uint32_t *>(&b00), rb01 = *reinterpret_cast<const uint32_t *>(&b01);
      const uint32_t rb10 = *reinterpret_cast<const uint32_t *>(&b10), rb11 = *reinterpret_cast<const uint32_t *>(&b11);
#define EXL3_MMA(C, A0r, A1r, A2r, A3r, B0r, B1r)                                                      \
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n" \
               : "+f"(C[0]), "+f"(C[1]), "+f"(C[2]), "+f"(C[3])                                     \
               : "r"(A0r), "r"(A1r), "r"(A2r), "r"(A3r), "r"(B0r), "r"(B1r))
      EXL3_MMA(c0, rl0, rl1, rl2, rl3, rb00, rb01);
      EXL3_MMA(c1, rl0, rl1, rl2, rl3, rb10, rb11);
      EXL3_MMA(c0, ra0, ra1, ra2, ra3, rb00, rb01);
      EXL3_MMA(c1, ra0, ra1, ra2, ra3, rb10, rb11);
#undef EXL3_MMA
    }
  }
  // C fragment: c[0], c[1] at (row lane/4, col 2*(lane%4) + {0,1}); c[2], c[3] at row + 8.
  const unsigned cc = 2 * (lane % 4);
  partial[warp][r0][cc] = c0[0]; partial[warp][r0][cc + 1] = c0[1];
  partial[warp][r1][cc] = c0[2]; partial[warp][r1][cc + 1] = c0[3];
  partial[warp][r0][8 + cc] = c1[0]; partial[warp][r0][8 + cc + 1] = c1[1];
  partial[warp][r1][8 + cc] = c1[2]; partial[warp][r1][8 + cc + 1] = c1[3];
  __syncthreads();
  const unsigned r = tid / 16, c = tid % 16;
  if (r < cnt) {
    float a = 0.f;
#pragma unroll
    for (unsigned w2i = 0; w2i < 8; ++w2i) a += partial[w2i][r][c];
    y[order[gr.x + r] * n + col * 16 + c] = a;
  }
}

template<int R, int ILP>
__global__ void exl3_bank_ilp(const Exl3Plane *planes, const uint32_t *ids,
                              int part, const float *x, float *y, int k, int n) {
  exl3_bank_tiles<R, ILP>(planes, ids, part, x, y, k, n);
}

#ifdef MEMRA_ADA_MMA
// Each projection has its own signs and scales. Preserve the butterfly
// order and FP32 round points of rotate, including the normalization.
__device__ __forceinline__ float exl3_rotate_128(float v, float *a, float *b) {
  const unsigned i = threadIdx.x;
#pragma unroll
  for (unsigned s = 1; s < 32; s <<= 1) {
    const float peer = __shfl_xor_sync(0xffffffff, v, s);
    v = (i & s) ? (peer - v) : (v + peer);
  }
  a[i] = v;
  __syncthreads();
  const float lo = a[i ^ 32];
  v = (i & 32) ? (lo - v) : (v + lo);
  b[i] = v;
  __syncthreads();
  const float hi = b[i ^ 64];
  return __fmul_rn((i & 64) ? (hi - v) : (v + hi), 0.08838834764831845f);
}

__global__ void exl3_gu_inputs(const Exl3Plane *planes, const uint32_t *ids,
                               const float *x, float *gate, float *up) {
  __shared__ float g0[128], g1[128], u0[128], u1[128];
  const unsigned row = blockIdx.y, col = 128 * blockIdx.x + threadIdx.x;
  const auto p = planes + 3 * ids[row];
  const float a = x[(row / 8) * 2048 + col];
  const float g = __fmul_rn(a, __half2float(p[0].su[col]));
  const float u = __fmul_rn(a, __half2float(p[1].su[col]));
  gate[row * 2048 + col] = exl3_rotate_128(g, g0, g1);
  up[row * 2048 + col] = exl3_rotate_128(u, u0, u1);
}

template<int R>
__global__ void exl3_gu_tiles(const Exl3Plane *planes, const uint32_t *ids,
                              const float *gate, const float *up, float *both) {
  const unsigned part = blockIdx.z;
  exl3_bank_tiles<R, 4>(planes, ids, part, part ? up : gate,
                        both + part * gridDim.y * 512, 2048, 512);
}

// One CTA owns the same 128 channels through both output rotations, the
// original silu_mul_f32 arithmetic, and the down input rotation.
__global__ void exl3_glu_rotate(const Exl3Plane *planes, const uint32_t *ids,
                                const float *both, float *down) {
  __shared__ float g0[128], g1[128], u0[128], u1[128], d0[128], d1[128];
  const unsigned row = blockIdx.y, col = 128 * blockIdx.x + threadIdx.x;
  const unsigned i = row * 512 + col;
  const auto p = planes + 3 * ids[row];
  const float a = both[i], b = both[gridDim.y * 512 + i];
  const float gs = __half2float(p[0].sv[col]), us = __half2float(p[1].sv[col]);
  const float ds = __half2float(p[2].su[col]);
  const float g = __fmul_rn(exl3_rotate_128(a, g0, g1), gs);
  const float u = __fmul_rn(exl3_rotate_128(b, u0, u1), us);
  const float act = (g / (1.0f + expf(-g))) * u;
  down[i] = exl3_rotate_128(__fmul_rn(act, ds), d0, d1);
}
#endif

template<int Rate2>
__global__ void exl3_bank_product(const Exl3Plane *planes, const uint32_t *ids,
                                  int part, const float *x, float *y, int k, int n) {
  constexpr unsigned words = 4 * Rate2;
  __shared__ uint32_t data[8][words];
  __shared__ float partial[8][16];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned row = blockIdx.y, col = blockIdx.x;
  const auto raw = planes[3 * ids[row] + part].raw;
  float sum[2] = {};
  for (unsigned i = warp; i < k / 16; i += 8) {
    const auto tile = raw + (static_cast<size_t>(i) * (n / 16) + col) * words;
    #pragma unroll
    for (unsigned j = lane; j < words; j += 32) data[warp][j] = __ldcs(tile + j);
    const auto v = x + row * k + i * 16 + 2 * (lane % 4);
    __syncwarp();
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      unsigned start = (((lane * 8 + j + 1) * Rate2) / 2 + words * 32 - 16) % (words * 32);
      unsigned w = start / 32;
      uint32_t code = __funnelshift_l(data[warp][(w + 1) % words], data[warp][w], start % 32) >> 16;
      sum[j / 4] = fmaf(decode_codeword<true>(code), v[(j & 1) + 4 * (j & 2)], sum[j / 4]);
    }
    __syncwarp();
  }
  #pragma unroll
  for (unsigned j = 0; j < 2; ++j) {
    float a = sum[j];
    a += __shfl_down_sync(0xffffffff, a, 2);
    a += __shfl_down_sync(0xffffffff, a, 1);
    if (!(lane & 3)) partial[warp][lane / 4 + 8 * j] = a;
  }
  __syncthreads();
  if (tid < 16) {
    float a = 0.f;
    #pragma unroll
    for (unsigned w = 0; w < 8; ++w) a += partial[w][tid];
    y[row * n + col * 16 + tid] = a;
  }
}

__global__ void exl3_sum_rows(const float *rows, const float *weights, float *out,
                               int width, int selected) {
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= width) return;
  int base = blockIdx.y * selected;
  float acc = 0.f;
  for (int i = 0; i < selected; ++i)
    acc = fmaf(weights[base+i], rows[(base+i)*width + col], acc);
  out[blockIdx.y * width + col] = acc;
}
}

extern "C" int memra_exl3_bank(const Exl3Plane *planes, const uint32_t *ids,
    int part, int pairs, int repeat, int k, int n, int rate2, const float *x,
    float *xh, float *yh, float *y, void *stream_ptr) {
  if (!planes || !ids || part < 0 || part > 2 || pairs < 1 || pairs > 65535 ||
      repeat < 1 || pairs % repeat || k < 1 || n < 1 || k % 128 || n % 128 ||
      !x || !xh || !yh || !y) return cudaErrorInvalidValue;
  auto s = static_cast<cudaStream_t>(stream_ptr);
  rotate<true, true><<<dim3(k/128, pairs), 128, 0, s>>>(
      x, nullptr, xh, k, k, k, 1, planes, part, repeat, ids);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  // Prefill-sized calls: group pairs by expert (same bits, one tile decode per group).
  static const bool grouped_on = [] {
    const char *v = getenv("MEMRA_EXL3_GROUPED");
    return !(v && v[0] == '0');
  }();
  if (grouped_on && pairs >= 512 && k % 512 == 0 && (rate2 == 7 || rate2 == 8 || rate2 == 10)) {
    const int experts = 1024;  // table capacity (ids index it)
    uint32_t *order = nullptr, *ng = nullptr; uint2 *groups = nullptr;
    const int max_groups = pairs / EXL3_G + experts;
    if (cudaMallocAsync(&order, sizeof(uint32_t) * pairs, s) != cudaSuccess ||
        cudaMallocAsync(&groups, sizeof(uint2) * max_groups, s) != cudaSuccess ||
        cudaMallocAsync(&ng, sizeof(uint32_t), s) != cudaSuccess) return cudaGetLastError();
    exl3_group_build<<<1, 1024, 4 * experts * sizeof(uint32_t), s>>>(ids, pairs, experts, order, groups, ng);
    const dim3 grid(n / 16, max_groups);
    static const bool tc_on = [] {
      const char *v = getenv("MEMRA_EXL3_GROUPED_TC");
      return !(v && v[0] == '0');
    }();
    if (tc_on) switch (rate2) {
      case 7: exl3_bank_grouped_tc<7, 4><<<grid, 256, 0, s>>>(planes, ids, order, groups, ng, part, xh, yh, k, n); break;
      case 8: exl3_bank_grouped_tc<8, 4><<<grid, 256, 0, s>>>(planes, ids, order, groups, ng, part, xh, yh, k, n); break;
      case 10: exl3_bank_grouped_tc<10, 4><<<grid, 256, 0, s>>>(planes, ids, order, groups, ng, part, xh, yh, k, n); break;
    } else switch (rate2) {
      case 7: exl3_bank_grouped<7, 4><<<grid, 256, 0, s>>>(planes, ids, order, groups, ng, part, xh, yh, k, n); break;
      case 8: exl3_bank_grouped<8, 4><<<grid, 256, 0, s>>>(planes, ids, order, groups, ng, part, xh, yh, k, n); break;
      case 10: exl3_bank_grouped<10, 4><<<grid, 256, 0, s>>>(planes, ids, order, groups, ng, part, xh, yh, k, n); break;
    }
    cudaFreeAsync(order, s); cudaFreeAsync(groups, s); cudaFreeAsync(ng, s);
  } else if (k % 512 == 0 && (rate2 == 7 || rate2 == 8 || rate2 == 10)) {
    const dim3 grid(n / 16, pairs);
    switch (rate2) {
      case 7: exl3_bank_ilp<7, 4><<<grid, 256, 0, s>>>(planes, ids, part, xh, yh, k, n); break;
      case 8: exl3_bank_ilp<8, 4><<<grid, 256, 0, s>>>(planes, ids, part, xh, yh, k, n); break;
      case 10: exl3_bank_ilp<10, 4><<<grid, 256, 0, s>>>(planes, ids, part, xh, yh, k, n); break;
    }
  } else switch (rate2) {
#define BANK_RATE(R) case R: exl3_bank_product<R><<<dim3(n/16,pairs),256,0,s>>>(planes, ids, part, xh, yh, k, n); break
    BANK_RATE(6); BANK_RATE(7); BANK_RATE(8); BANK_RATE(9); BANK_RATE(10);
    BANK_RATE(11); BANK_RATE(12); BANK_RATE(13); BANK_RATE(14); BANK_RATE(16);
    default: return cudaErrorInvalidValue;
#undef BANK_RATE
  }
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  rotate<false, true><<<dim3(n/128, pairs), 128, 0, s>>>(
      yh, nullptr, y, n, n, n, 1, planes, part, 1, ids);
  return cudaGetLastError();
}

extern "C" int memra_exl3_sum_rows(const float *rows, const float *weights, float *out,
    int t, int width, int selected, void *stream_ptr) {
  exl3_sum_rows<<<dim3((width+255)/256,t),256,0,static_cast<cudaStream_t>(stream_ptr)>>>(
      rows, weights, out, width, selected);
  return cudaGetLastError();
}

#ifdef MEMRA_ADA_MMA
// Reuse all three [pairs,2048] buffers after their last read on this stream.
// gx: gate -> rotated activation; rows: up -> down result; work: both -> down.
extern "C" int memra_exl3_verify_glu(const Exl3Plane *planes, const uint32_t *ids,
    int pairs, int gu, int down, const float *x, float *gx, float *work,
    float *rows, void *stream_ptr) {
  if (!planes || !ids || !x || !gx || !work || !rows || pairs < 16 ||
      pairs > 72 || pairs % 8 || (down != 8 && down != 10) ||
      (gu != 7 && gu != 8 && gu != 10)) return cudaErrorInvalidValue;
  const auto s = static_cast<cudaStream_t>(stream_ptr);
  exl3_gu_inputs<<<dim3(16, pairs), 128, 0, s>>>(planes, ids, x, gx, rows);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  const dim3 grid(32, pairs, 2);
  switch (gu) {
    case 7: exl3_gu_tiles<7><<<grid, 256, 0, s>>>(planes, ids, gx, rows, work); break;
    case 8: exl3_gu_tiles<8><<<grid, 256, 0, s>>>(planes, ids, gx, rows, work); break;
    case 10: exl3_gu_tiles<10><<<grid, 256, 0, s>>>(planes, ids, gx, rows, work); break;
  }
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  exl3_glu_rotate<<<dim3(4, pairs), 128, 0, s>>>(planes, ids, work, gx);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  if (down == 8)
    exl3_bank_ilp<8, 4><<<dim3(128, pairs), 256, 0, s>>>(planes, ids, 2, gx, work, 512, 2048);
  else
    exl3_bank_ilp<10, 4><<<dim3(128, pairs), 256, 0, s>>>(planes, ids, 2, gx, work, 512, 2048);
  if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
  rotate<false, true><<<dim3(16, pairs), 128, 0, s>>>(
      work, nullptr, rows, 2048, 2048, 2048, 1, planes, 2, 1, ids);
  return cudaGetLastError();
}
#endif

extern "C" int memra_exl3_mcg_apply_rows(int bits, int rows, int k, int n, int logical_k,
                                        int emit, int dst_stride, int elem_stride, const uint32_t *raw,
                                        const __half *su, const __half *sv, const float *x,
                                        float *xh, float *yh, float *y, void *stream_ptr,
                                        int warp_layout, int grouped_rows) {
  return apply_rows<false>(bits, rows, k, n, logical_k, emit, dst_stride, elem_stride,
                           raw, su, sv, x, xh, yh, y, stream_ptr, warp_layout, grouped_rows);
}

extern "C" int memra_exl3_mcg_selected(const Exl3Plane *selection, const uint32_t *ids,
                                       int part, int pairs, int repeat, int k, int n,
                                       int logical_k, int logical_n, int elem_stride,
                                       const float *x, float *xh, float *yh, float *y,
                                       void *stream_ptr, int warp_layout) {
  return apply_selected<false>(selection, ids, part, pairs, repeat, k, n, logical_k, logical_n,
                               elem_stride, x, xh, yh, y, stream_ptr, warp_layout);
}

extern "C" int memra_exl3_mcg_apply(int bits, int rows, int k, int n,
                                    int logical_k, int emit, int dst_stride, int elem_stride,
                                    const uint32_t* raw, const __half* su, const __half* sv,
                                    const float* x, float* xh, float* yh, float* y,
                                    void* stream_ptr, int warp_layout) {
  return memra_exl3_mcg_apply_rows(bits, rows, k, n, logical_k, emit, dst_stride, elem_stride,
                                   raw, su, sv, x, xh, yh, y, stream_ptr, warp_layout, 0);
}
