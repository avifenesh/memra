#pragma once
#include <cstdint>
#include <cuda_fp16.h>

enum class WeightDecode { packed_half, lookup };

__device__ __forceinline__ __half encoded_sum(unsigned code) {
  return __ushort_as_half(0x6400U + __vsadu4(code * 0x83dcd12dU, 0U));
}

__device__ __forceinline__ float2 paired_weights(unsigned lo, unsigned hi) {
  const __half2 inputs = __halves2half2(encoded_sum(lo), encoded_sum(hi));
  const __half2 multiplier = __half2half2(__ushort_as_half(0x1eee));
  const __half2 bias = __half2half2(__ushort_as_half(0xc931));
  return __half22float2(__hfma2(inputs, multiplier, bias));
}

__device__ __forceinline__ unsigned code_at(unsigned lo, unsigned hi,
                                            unsigned shift) {
  return shift < 32 ? __funnelshift_l(lo, hi, shift) >> 16
                    : (lo << (shift - 32)) >> 16;
}

// Preserve the native order of the four FP32 fused accumulations per output
// lane. Pair the two output columns for binary16 decode before the FP32
// products.
template <WeightDecode mode>
__global__ void decode_product(const Exl3Plane *planes, int part,
                               const float *x, float *y, int k, int n,
                               const __half *table) {
  __shared__ float partial[8][16];
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const unsigned in_pair = 2 * (lane % 4), out_pair = lane / 4;
  const unsigned start = ((8 * lane + 1) * 3 + 768 - 16) % 768;
  const uint32_t *raw = planes[3 * blockIdx.y + part].raw;
  const float *input = x + size_t(blockIdx.y) * k;
  float first = 0.f, second = 0.f;
  for (unsigned tile = warp; tile < k / 16; tile += 8) {
    const uint32_t *packed = raw + (size_t(tile) * (n / 16) + blockIdx.x) * 24;
    const unsigned hi = packed[start / 32], lo = packed[(start / 32 + 1) % 24];
    const float *xt = input + tile * 16 + in_pair;
    const float xv[4] = {xt[0], xt[1], xt[8], xt[9]};
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      const unsigned shift = start % 32 + 3 * i;
      const unsigned a = code_at(lo, hi, shift),
                     b = code_at(lo, hi, shift + 12);
      float2 values;
      if constexpr (mode == WeightDecode::packed_half)
        values = paired_weights(a, b);
      else
        values = make_float2(__half2float(table[a]), __half2float(table[b]));
      first = fmaf(values.x, xv[i], first);
      second = fmaf(values.y, xv[i], second);
    }
  }
  float sums[2] = {first, second};
#pragma unroll
  for (unsigned out = 0; out < 2; ++out) {
    float v = sums[out];
    v += __shfl_down_sync(0xffffffff, v, 2);
    v += __shfl_down_sync(0xffffffff, v, 1);
    if ((lane & 3) == 0)
      partial[warp][out_pair + 8 * out] = v;
  }
  __syncthreads();
  if (threadIdx.x < 16) {
    float total = 0.f;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w)
      total += partial[w][threadIdx.x];
    y[size_t(blockIdx.y) * n + blockIdx.x * 16 + threadIdx.x] = total;
  }
}

__global__ void check_all_codewords(const __half *table, unsigned *errors) {
  const unsigned a = blockIdx.x * blockDim.x + threadIdx.x,
                 b = (40503U * a + 1U) & 65535U;
  const float2 pair = paired_weights(a, b);
  const float x = decode_codeword<true>(a), y = decode_codeword<true>(b);
  if (__float_as_uint(pair.x) != __float_as_uint(x) ||
      __float_as_uint(pair.y) != __float_as_uint(y) ||
      __float_as_uint(__half2float(table[a])) != __float_as_uint(x) ||
      __float_as_uint(__half2float(table[b])) != __float_as_uint(y))
    atomicAdd(errors, 1U);
}
