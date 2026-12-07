#include "packed_tile_index.cuh"
// EXL3 MCG and MUL1 projections in the source tile layout. All operations use the
// caller's CUDA stream. The two rotations include padded channels, even for a
// truncated output head.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
  __shared__ float v[128];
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
  if constexpr (Input)
    v[lane] = col < logical
                  ? x[static_cast<size_t>(src_row) * src_stride + col] *
                        __half2float(scale[col])
                  : 0.f;
  else
    v[lane] = x[static_cast<size_t>(row) * src_stride + col];
  __syncthreads();
  for (unsigned stride = 1; stride < 128; stride *= 2) {
    float own = v[lane], peer = v[lane ^ stride];
    __syncthreads();
    v[lane] = (lane & stride) ? peer - own : own + peer;
    __syncthreads();
  }
  float value = v[lane] * 0.08838834764831845f;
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
template <int B, bool Mul1, unsigned Group = 0>
__device__ __forceinline__ void product_warp_layout(const uint32_t *raw,
                                                    const float *x, float *y,
                                                    int k, int n, unsigned row_index) {
  static_assert(B >= 1 && B <= 4);
  __shared__ float partial[8][16];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned output_pair = lane / 4, input_pair = 2 * (lane % 4);
  const unsigned start = ((8 * lane + 1) * B + 256 * B - 16) % (256 * B);
  const unsigned word = start / 32, offset = start % 32;
  const float *input = x + static_cast<size_t>(row_index) * k;
  float sum[2] = {0.f, 0.f};
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const uint32_t *packed =
        raw + packed_tile_index<Group>(tile, blockIdx.x, k / 16, n / 16) * (8 * B);
    const uint32_t hi = packed[word], lo = packed[(word + 1) % (8 * B)];
    const float *xt = input + tile * 16 + input_pair;
    const float xv[4] = {xt[0], xt[1], xt[8], xt[9]};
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
    y[static_cast<size_t>(row_index) * n + blockIdx.x * 16 + tid] = acc;
  }
}

template <int B, bool Mul1>
__device__ __forceinline__ void product_body(const uint32_t *raw,
                                             const float *x, float *y, int k,
                                             int n, bool warp_layout, unsigned row_index) {
  if constexpr (B >= 1 && B <= 4) {
    if (warp_layout) {
      product_warp_layout<B, Mul1>(raw, x, y, k, n, row_index);
      return;
    }
  }
  __shared__ float partial[8][16];
  unsigned thread = threadIdx.x, warp = thread / 32, lane = thread % 32,
           col = lane % 16;
  float acc = 0;
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const uint32_t *packed =
        raw + (static_cast<size_t>(tile) * (n / 16) + blockIdx.x) * (8 * B);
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
    y[static_cast<size_t>(row_index) * n + blockIdx.x * 16 + thread] = sum;
  }
}
template <int B, bool Mul1>
__global__ void product(const uint32_t *raw, const float *x, float *y, int k,
                        int n, bool warp_layout) {
  product_body<B, Mul1>(raw, x, y, k, n, warp_layout, blockIdx.y);
}
template <bool GateUp, bool Mul1>
__global__ void selected_product(const Exl3Plane *selection,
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
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const uint32_t *packed = raw + (static_cast<size_t>(tile) * (n / 16) + blockIdx.x) * (8 * B);
    const uint32_t hi = packed[word], lo = packed[(word + 1) % (8 * B)];
    float xv[Rows][4];
#pragma unroll
    for (unsigned row = 0; row < Rows; ++row) {
      if (first_row + row < end_row) {
        const float *xt = input + static_cast<size_t>(first_row + row) * k + tile * 16 + in_pair;
        xv[row][0] = xt[0]; xv[row][1] = xt[1]; xv[row][2] = xt[8]; xv[row][3] = xt[9];
      } else {
#pragma unroll
        for (unsigned elem = 0; elem < 4; ++elem) xv[row][elem] = 0.f;
      }
    }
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

template <int B, int Rows, bool Mul1>
__global__ void grouped_product(const uint32_t *raw, const float *input, float *output,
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
      grouped_product_rows<B, 2, Mul1>(plane.raw, input, output, k, n, first, first + count, partial);
      return;
    }
    if (count >= 3) {
      grouped_product_rows<B, 4, Mul1>(plane.raw, input, output, k, n, first, first + count, partial);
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
__global__ void routed_group_product(const Exl3Plane *selection,
    int part, const float *input, float *output, int k, int n) {
  routed_group_body<Mul1>(selection, part, input, output, k, n);
}

template <bool Mul1>
__global__ void routed_gate_up_product(const Exl3Plane *selection, int pairs,
    const float *input, float *output, int k, int n) {
  const int part = blockIdx.z;
  // gridDim.y counts groups. Each scratch panel contains all routed pairs.
  const size_t panel = static_cast<size_t>(part) * pairs;
  routed_group_body<Mul1>(selection, part, input + panel * k, output + panel * n, k, n);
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
  if (grouped_rows && warp_layout && rows >= 16 && (bits == 3 || bits == 4)) {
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
    if (group_count) {
      routed_gate_up_product<Mul1><<<dim3(n / 16, group_count, 2), 256, 0, stream>>>(
          selection, pairs, xh, yh, k, n);
    } else {
      selected_product<true, Mul1><<<dim3(n / 16, pairs, 2), 256, 0, stream>>>(
          selection, ids, 0, xh, yh, k, n, warp_layout != 0);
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
  if (group_count) {
    routed_group_product<Mul1><<<dim3(n / 16, group_count), 256, 0, stream>>>(
        selection, part, xh, yh, k, n);
  } else {
    selected_product<false, Mul1><<<dim3(n / 16, pairs), 256, 0, stream>>>(
        selection, ids, part, xh, yh, k, n, warp_layout != 0);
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
