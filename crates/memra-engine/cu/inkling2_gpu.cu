#include <climits>
#include <cstdlib>
#include <type_traits>
// Inkling 2 Mini on one sm_120a card: the kernels of the native GPU route (crate::inkling2_gpu,
// binary ink2-gpu). The program is the typed plan's (memra_gguf::model_plan::inkling2) and the
// reference is memra_reference::inkling2, operation for operation.
//
// Numeric class of this file: activations are f32 on the device between operations. Weights stay
// in the bytes the checkpoint stores (BF16, NVFP4 codes with e4m3 block scales and a per-expert
// amax, MXFP8 values with ue8m0 row scales) and a dequantized weight is never formed and rounded:
// codes multiply the inputs, a block scale multiplies each partial sum and the per-expert factor
// amax / denominator is applied once, in f64, to the finished sum. Reductions that decide a norm,
// a clip, a softmax or a mix run in f64 and round once to f32.
//
// The explicitly selected online Q8 rewrite uses FP32 score and value partials with an FP64 merge.
// Every kernel computes a row from that row alone and in one fixed order, so a row's bits do not
// depend on how many rows the call holds: a prefill chunk and a decode step are the same program.
//
// The float expert path here (memra_ink2g_gemm with INK2G_W_NVFP4 / INK2G_W_MXFP8 on f32 inputs)
// is the BRING-UP class: it is the oracle step toward the checkpoint's declared act-quant class,
// whose kernels are cu/inkling2_actq.cu. It is never the default.
//
// The tile GEMM is the layout of cu/hy4f_gpu.cu's hy4f_gemm_kernel (perf/hy4flash-decode-20261120),
// kept because its per-output sequential sum is what makes rows independent; the formats, the
// expert tiles, the explicit fused multiply-adds and the f64 epilogue are this program's.
//
// Return codes: 0 ok, 10000 + cudaError_t, 45xxx for a refused contract.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math.h>
#include <float.h>
#include <stdint.h>

#define INK2G_W_BF16 0
#define INK2G_W_NVFP4 1
#define INK2G_W_MXFP8 2
#define INK2G_W_F32 3

#define TILE_M 64
#define TILE_N 64
#define TILE_K 16
#define INK2G_TILE_WORDS (2 + TILE_M)
#define INK2G_MAX_STATES 16  // Small mixes up to eight block boundaries and its current stream.
#define INK2G_MAX_EXTENT 1024
// keys one attention tile holds (shared f64 scores)
#define INK2G_ATTN_TILE 1024
#define INK2G_MAX_KERNEL 8

namespace {

__device__ __forceinline__ float ink2g_bf16(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }

// fp32 -> bf16 -> fp32, round to nearest even
__device__ __forceinline__ float ink2g_bf16_round(float x) {
  uint32_t b = __float_as_uint(x);
  b += 0x7fffu + ((b >> 16) & 1u);
  return __uint_as_float(b & 0xffff0000u);
}

// e4m3 to fp32, exactly (the NaN codes are refused at load)
__device__ __forceinline__ float ink2g_e4m3(uint8_t b) {
  const uint32_t e = (b >> 3) & 15u, m = b & 7u;
  const float mag = e == 0 ? (float)m * 0x1p-9f : (float)(8u + m) * __uint_as_float((e + 117u) << 23);
  return (b & 0x80) ? -mag : mag;
}

__device__ __forceinline__ float ink2g_e2m1(uint8_t nib) {
  const float t[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
  return t[nib & 15];
}

// Sum of one value per thread over the block, in a fixed order: lanes inside a warp by the shuffle
// tree, warps in ascending order. sh holds one slot per warp.
__device__ __forceinline__ double ink2g_block_sum(double v, double* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  double t = 0.0;
  const int nw = (blockDim.x + 31) >> 5;
  for (int w = 0; w < nw; w++) t += sh[w];
  __syncthreads();
  return t;
}

__device__ __forceinline__ double ink2g_block_max(double v, double* sh) {
  for (int o = 16; o > 0; o >>= 1) v = fmax(v, __shfl_down_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  double t = -INFINITY;
  const int nw = (blockDim.x + 31) >> 5;
  for (int w = 0; w < nw; w++) t = fmax(t, sh[w]);
  __syncthreads();
  return t;
}

__device__ __forceinline__ float ink2g_block_sum_f32(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.f;
  const int nw = (blockDim.x + 31) >> 5;
  for (int w = 0; w < nw; w++) t += sh[w];
  __syncthreads();
  return t;
}

__device__ __forceinline__ float ink2g_block_max_f32(float v, float* sh) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = -INFINITY;
  const int nw = (blockDim.x + 31) >> 5;
  for (int w = 0; w < nw; w++) t = fmaxf(t, sh[w]);
  __syncthreads();
  return t;
}

// ---- tile GEMM ---------------------------------------------------------------------------------
// Y[row, n] = sum_k X[xrow, k] * W[e][n, k]. One 64x64 output tile per block, 16x16 threads, 4x4
// outputs a thread, K 16 at a time. Each output is one thread's sequential fused multiply-add
// chain over k, folded into the accumulator at every 16-input scale boundary.
// tiles == nullptr: rows 0..m of x and y, expert 0. Otherwise blockIdx.y names a record
// {expert, count, pair[64]}: output row = pair, input row = pair / xdiv.
__global__ void ink2g_gemm_kernel(const float* __restrict__ x, int64_t ldx, const uint8_t* __restrict__ w,
                                  const uint8_t* __restrict__ sc, int64_t wstride, int64_t sstride,
                                  const float* __restrict__ amax, float denom, int fmt, int round_bf16,
                                  const uint32_t* __restrict__ tiles, int xdiv, float* __restrict__ y, int64_t ldy,
                                  int m, int n, int k) {
  __shared__ float xs[TILE_K][TILE_M + 1];
  __shared__ float wt[TILE_K][TILE_N + 1];
  __shared__ float ws[TILE_N];
  __shared__ int rx[TILE_M];
  __shared__ int ry[TILE_M];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  const int n0 = blockIdx.x * TILE_N;
  int expert = 0;
  if (tiles) {
    const uint32_t* rec = tiles + (int64_t)blockIdx.y * INK2G_TILE_WORDS;
    expert = (int)rec[0];
    const int count = (int)rec[1];
    if (tid < TILE_M) {
      const int p = tid < count ? (int)rec[2 + tid] : -1;
      ry[tid] = p;
      rx[tid] = p < 0 ? -1 : p / xdiv;
    }
  } else if (tid < TILE_M) {
    const int gm = blockIdx.y * TILE_M + tid;
    rx[tid] = ry[tid] = gm < m ? gm : -1;
  }
  __syncthreads();
  const uint8_t* we = w + (int64_t)expert * wstride;
  const uint8_t* se = sc ? sc + (int64_t)expert * sstride : nullptr;
  const double scale2 = fmt == INK2G_W_NVFP4 ? (double)amax[expert] : 1.0;
  const bool plain = fmt == INK2G_W_BF16 || fmt == INK2G_W_F32 || round_bf16;
  float acc[4][4], part[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) acc[i][j] = part[i][j] = 0.0f;

  for (int k0 = 0; k0 < k; k0 += TILE_K) {
    for (int e = tid; e < TILE_M * TILE_K; e += 256) {
      const int r = e / TILE_K, c = e % TILE_K;
      const int gm = rx[r], gk = k0 + c;
      xs[c][r] = (gm >= 0 && gk < k) ? x[(int64_t)gm * ldx + gk] : 0.0f;
    }
    for (int e = tid; e < TILE_N * TILE_K; e += 256) {
      const int r = e / TILE_K, c = e % TILE_K;
      const int gn = n0 + r, gk = k0 + c;
      float v = 0.0f;
      if (gn < n && gk < k) {
        if (fmt == INK2G_W_BF16) {
          v = ink2g_bf16(((const uint16_t*)we)[(int64_t)gn * k + gk]);
        } else if (fmt == INK2G_W_F32) {
          v = ((const float*)we)[(int64_t)gn * k + gk];
        } else if (fmt == INK2G_W_MXFP8) {
          v = ink2g_e4m3(we[(int64_t)gn * k + gk]);
        } else {
          const uint8_t b = we[(int64_t)gn * (k / 2) + gk / 2];
          v = ink2g_e2m1((gk & 1) ? (b >> 4) : b);
        }
        if (round_bf16 && fmt == INK2G_W_NVFP4) {
          // RED ARM: the weight a BF16 loader holds, bf16(code * scale * amax / denominator)
          const float cs = v * ink2g_e4m3(se[(int64_t)gn * (k / 16) + gk / 16]);
          v = ink2g_bf16_round((float)((double)cs * scale2 / (double)denom));
        } else if (round_bf16 && fmt == INK2G_W_MXFP8) {
          v = ink2g_bf16_round(scalbnf(v, (int)se[(int64_t)gn * (k / 32) + gk / 32] - 127));
        }
      }
      wt[c][r] = v;
    }
    if (tid < TILE_N) {
      const int gn = n0 + tid;
      float s = 1.0f;
      if (gn < n && !plain) {
        if (fmt == INK2G_W_NVFP4) {
          s = ink2g_e4m3(se[(int64_t)gn * (k / 16) + k0 / 16]);
        } else {
          s = scalbnf(1.0f, (int)se[(int64_t)gn * (k / 32) + k0 / 32] - 127);
        }
      }
      ws[tid] = s;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < TILE_K; kk++) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; i++) a[i] = xs[kk][ty * 4 + i];
#pragma unroll
      for (int j = 0; j < 4; j++) b[j] = wt[kk][tx * 4 + j];
#pragma unroll
      for (int i = 0; i < 4; i++)
#pragma unroll
        for (int j = 0; j < 4; j++) part[i][j] = fmaf(a[i], b[j], part[i][j]);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float s = ws[tx * 4 + j];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        acc[i][j] = plain ? acc[i][j] + part[i][j] : fmaf(part[i][j], s, acc[i][j]);
        part[i][j] = 0.0f;
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int gm = ry[ty * 4 + i];
    if (gm < 0) continue;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int gn = n0 + tx * 4 + j;
      if (gn >= n) continue;
      float v = acc[i][j];
      if (fmt == INK2G_W_NVFP4 && !round_bf16) v = (float)((double)v * scale2 / (double)denom);
      y[(int64_t)gm * ldy + gn] = v;
    }
  }
}

// ---- decode GEMV -------------------------------------------------------------------------------
// The same function as ink2g_gemm_kernel for calls of one input row per tile (a decode step): one
// thread per output, the same fused multiply-add chain over k and the same folds, so its bits equal
// the tile kernel's. What changes is the work: no 64-row tile is staged for one row, and each
// thread streams its own weight row once. blockIdx.y names the row (tiles == nullptr: row 0) or a
// tile record of count 1.
#define INK2G_GEMV_MAX_K 4096
__global__ void ink2g_gemv_kernel(const float* __restrict__ x, int64_t ldx, const uint8_t* __restrict__ w,
                                  const uint8_t* __restrict__ sc, int64_t wstride, int64_t sstride,
                                  const float* __restrict__ amax, float denom, int fmt, int round_bf16,
                                  const uint32_t* __restrict__ tiles, int xdiv, float* __restrict__ y, int64_t ldy,
                                  int n, int k) {
  __shared__ float xs[INK2G_GEMV_MAX_K];
  int expert = 0, xrow = 0, yrow = 0;
  if (tiles) {
    const uint32_t* rec = tiles + (int64_t)blockIdx.y * INK2G_TILE_WORDS;
    expert = (int)rec[0];
    yrow = (int)rec[2];
    xrow = yrow / xdiv;
  }
  for (int i = threadIdx.x; i < k; i += blockDim.x) xs[i] = x[(int64_t)xrow * ldx + i];
  __syncthreads();
  const int gn = blockIdx.x * blockDim.x + threadIdx.x;
  if (gn >= n) return;
  const uint8_t* we = w + (int64_t)expert * wstride;
  const uint8_t* se = sc ? sc + (int64_t)expert * sstride : nullptr;
  const double scale2 = fmt == INK2G_W_NVFP4 ? (double)amax[expert] : 1.0;
  const bool plain = fmt == INK2G_W_BF16 || fmt == INK2G_W_F32 || round_bf16;
  float acc = 0.0f;
  for (int k0 = 0; k0 < k; k0 += TILE_K) {
    float part = 0.0f;
    float s = 1.0f;
    if (fmt == INK2G_W_NVFP4) {
      s = ink2g_e4m3(se[(int64_t)gn * (k / 16) + k0 / 16]);
    } else if (fmt == INK2G_W_MXFP8) {
      s = scalbnf(1.0f, (int)se[(int64_t)gn * (k / 32) + k0 / 32] - 127);
    }
#pragma unroll
    for (int kk = 0; kk < TILE_K; kk++) {
      const int gk = k0 + kk;
      float v = 0.0f;
      if (gk < k) {
        if (fmt == INK2G_W_BF16) {
          v = ink2g_bf16(((const uint16_t*)we)[(int64_t)gn * k + gk]);
        } else if (fmt == INK2G_W_F32) {
          v = ((const float*)we)[(int64_t)gn * k + gk];
        } else if (fmt == INK2G_W_MXFP8) {
          v = ink2g_e4m3(we[(int64_t)gn * k + gk]);
        } else {
          const uint8_t b = we[(int64_t)gn * (k / 2) + gk / 2];
          v = ink2g_e2m1((gk & 1) ? (b >> 4) : b);
        }
        if (round_bf16 && fmt == INK2G_W_NVFP4) {
          v = ink2g_bf16_round((float)((double)(v * s) * scale2 / (double)denom));
        } else if (round_bf16 && fmt == INK2G_W_MXFP8) {
          v = ink2g_bf16_round(v * s);
        }
      }
      part = fmaf(gk < k ? xs[gk] : 0.0f, v, part);
    }
    acc = plain ? acc + part : fmaf(part, s, acc);
  }
  if (fmt == INK2G_W_NVFP4 && !round_bf16) acc = (float)((double)acc * scale2 / (double)denom);
  y[(int64_t)yrow * ldy + gn] = acc;
}

// ---- prefill GEMM, BF16 weights --------------------------------------------------------------------
// The same function as ink2g_gemm_kernel for BF16 weights and no expert tiles: each output is a
// fused multiply-add chain from 0 over each 16-input group in input order, the group partials added
// from 0 in group order, so its bits equal it. What changes is the tiling: 128 x 128 outputs a block,
// 8 x 8 a thread, the next K step staged in registers while the current one computes.
#include "inkling2_bf16_blocks.cuh"

#define INK2G_SG_BM 128
#define INK2G_SG_BN 128
#define INK2G_SG_BK 16
template <bool packed = false>
__global__ void __launch_bounds__(256) ink2g_sgemm_bf16_kernel(const float* __restrict__ x, int64_t ldx,
                                                              const uint16_t* __restrict__ w, float* __restrict__ y,
                                                              int64_t ldy, int m, int n, int k,
                                                              const Ink2gBf16Block* blocks) {
#define INK2G_COLUMN_TILE blockIdx.x
#include "inkling2_bf16_sgemm_tile.inc"
#undef INK2G_COLUMN_TILE
}

// ---- decode GEMV, BF16, at the read bandwidth --------------------------------------------------
// The same function as ink2g_gemv_kernel (and the tile GEMM) for BF16 weights: for each output,
// per 16-input group, a fused multiply-add chain from 0 in input order, and the groups' partials
// added from 0 in group order. Its bits equal theirs. What changes is who computes what: a lane
// computes one group's partial from a 32-byte slice of the row, so a warp reads a weight row
// with coalesced 16-byte loads, and one thread per row adds the row's partials in order after.
// Several matrices that read inputs of the same width run in one launch (one job each).
#define INK2G_JOBS 8
#define INK2G_GV_ROWS 8
#define INK2G_GV_THREADS 256
#define INK2G_GV_MAX_K 4608
#define INK2G_GV_WIDE_ROWS 8
#define INK2G_GV_WIDE_MAX_K 6144
struct Ink2gJobs {
  const float* x[INK2G_JOBS];
  const uint16_t* w[INK2G_JOBS];
  float* y[INK2G_JOBS];
  int n[INK2G_JOBS];
  int first[INK2G_JOBS + 1];  // the first block of each job; first[count] = the grid
  int count;
};

struct Ink2gBlockJobs : Ink2gJobs {
  const Ink2gBf16Block* blocks[INK2G_JOBS];
};
template <bool packed>
using Ink2gWeightJobs = std::conditional_t<packed, Ink2gBlockJobs, Ink2gJobs>;

// One grid spans disjoint output planes. Every CTA uses the ordinary packed SGEMM tile.
__global__ void __launch_bounds__(256) ink2g_grouped_bf16_tiles_kernel(
    const __grid_constant__ Ink2gBlockJobs jobs, int m, int k) {
  int j = 0;
  while (j + 1 < jobs.count && (int)blockIdx.x >= jobs.first[j + 1]) ++j;
  constexpr bool packed = true;
  const float* __restrict__ x = jobs.x[j];
  const uint16_t* __restrict__ w = jobs.w[j];
  float* __restrict__ y = jobs.y[j];
  const Ink2gBf16Block* blocks = jobs.blocks[j];
  const int n = jobs.n[j];
  const int64_t ldx = k, ldy = n;
#define INK2G_COLUMN_TILE ((int)blockIdx.x - jobs.first[j])
#include "inkling2_bf16_sgemm_tile.inc"
#undef INK2G_COLUMN_TILE
}

template <int ITERS, bool packed = false>
__global__ void __launch_bounds__(INK2G_GV_THREADS) ink2g_gemv_bf16_kernel(const Ink2gWeightJobs<packed> jobs, int k) {
  extern __shared__ float ink2g_gv[];
  constexpr int rows = ITERS > INK2G_GV_MAX_K / 512 ? INK2G_GV_WIDE_ROWS : INK2G_GV_ROWS;
  const int groups = k >> 4;
  float* xs = ink2g_gv;
  int j = 0;
  while (j + 1 < jobs.count && (int)blockIdx.x >= jobs.first[j + 1]) j++;
  const int r0 = ((int)blockIdx.x - jobs.first[j]) * rows;
  const int n = jobs.n[j];
  const float* x = jobs.x[j];
  for (int i = threadIdx.x; i < k; i += INK2G_GV_THREADS) xs[i] = x[i];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  for (int rl = warp; rl < rows; rl += INK2G_GV_THREADS / 32) {
    const int row = r0 + rl;
    if (row >= n) break;
    const int64_t row_offset = (int64_t)row * k;
    float acc = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; it++) {
      const int g = it * 32 + lane;
      if (g < groups) {
        const int64_t pos = row_offset + 16 * g;
        uint4 lo, hi;
        if constexpr (packed) {
          if (jobs.blocks[j]) {
            const auto* data = reinterpret_cast<const uint8_t*>(jobs.w[j]);
            ink2g_block_load16(data, jobs.blocks[j], pos, lo, hi);
          } else {
            const auto* wr = reinterpret_cast<const uint4*>(jobs.w[j] + pos);
            lo = __ldcs(wr);
            hi = __ldcs(wr + 1);
          }
        } else {
          const auto* wr = reinterpret_cast<const uint4*>(jobs.w[j] + pos);
          lo = __ldcs(wr);
          hi = __ldcs(wr + 1);
        }
        const uint32_t wv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const float4* xg4 = reinterpret_cast<const float4*>(xs + g * 16);
#pragma unroll
        for (int c = 0; c < 4; c++) {
          const float4 v = xg4[c];
          const uint32_t w0 = wv[2 * c], w1 = wv[2 * c + 1];
          acc = fmaf(v.x, __uint_as_float(w0 << 16), acc);
          acc = fmaf(v.y, __uint_as_float(w0 & 0xffff0000u), acc);
          acc = fmaf(v.z, __uint_as_float(w1 << 16), acc);
          acc = fmaf(v.w, __uint_as_float(w1 & 0xffff0000u), acc);
        }
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) jobs.y[j][row] = acc;
  }
}

template <bool packed = false>
__global__ void __launch_bounds__(128) ink2g_gemv_bf16_small_kernel(const Ink2gWeightJobs<packed> jobs, int k) {
  __shared__ float wsum[4];
  const int groups = k >> 4;
  int j = 0;
  while (j + 1 < jobs.count && (int)blockIdx.x >= jobs.first[j + 1]) j++;
  const int row = (int)blockIdx.x - jobs.first[j];
  const int n = jobs.n[j];
  if (row >= n) return;
  const float* x = jobs.x[j];
  const int64_t row_offset = (int64_t)row * k;
  float acc = 0.0f;
  for (int g = threadIdx.x; g < groups; g += 128) {
    const int64_t pos = row_offset + 16 * g;
    uint4 lo, hi;
    if constexpr (packed) {
      if (jobs.blocks[j]) {
        const auto* data = reinterpret_cast<const uint8_t*>(jobs.w[j]);
        ink2g_block_load16(data, jobs.blocks[j], pos, lo, hi);
      } else {
        const auto* wr = reinterpret_cast<const uint4*>(jobs.w[j] + pos);
        lo = __ldcs(wr);
        hi = __ldcs(wr + 1);
      }
    } else {
      const auto* wr = reinterpret_cast<const uint4*>(jobs.w[j] + pos);
      lo = __ldcs(wr);
      hi = __ldcs(wr + 1);
    }
    const uint32_t wv[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    const float4* xg4 = reinterpret_cast<const float4*>(x + g * 16);
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const float4 v = __ldg(xg4 + c);
      const uint32_t w0 = wv[2 * c], w1 = wv[2 * c + 1];
      acc = fmaf(v.x, __uint_as_float(w0 << 16), acc);
      acc = fmaf(v.y, __uint_as_float(w0 & 0xffff0000u), acc);
      acc = fmaf(v.z, __uint_as_float(w1 << 16), acc);
      acc = fmaf(v.w, __uint_as_float(w1 & 0xffff0000u), acc);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) wsum[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) jobs.y[j][row] = wsum[0] + wsum[1] + wsum[2] + wsum[3];
}

#include "inkling2_bf16_shared_rows.cuh"

template <int rows>
__global__ void ink2g_grouped_shared_rows_kernel(const __grid_constant__ Ink2gBlockJobs jobs, int m, int k) {
  int j = 0;
  while (j + 1 < jobs.count && int(blockIdx.x) >= jobs.first[j + 1]) ++j;
  const float* x = jobs.x[j];
  const uint8_t* w = reinterpret_cast<const uint8_t*>(jobs.w[j]);
  const Ink2gBf16Block* table = jobs.blocks[j];
  float* y = jobs.y[j];
  const int n = jobs.n[j], column_block = int(blockIdx.x) - jobs.first[j];
  constexpr int layout = 0;
  constexpr bool paired_load = false;
#include "inkling2_bf16_shared_rows.inc"
}


// ---- embedding ---------------------------------------------------------------------------------
// out[r] = norm_w * e * rsqrt(mean(e^2) + eps), e the BF16 row ids[r] of the table.
template <bool packed = false>
__global__ void ink2g_embed_kernel(const uint16_t* __restrict__ table, const uint32_t* __restrict__ ids,
                                   const float* __restrict__ nw, double eps, float* __restrict__ out, int H,
                                   const Ink2gBf16Block* blocks) {
  __shared__ double sh[8];
  const int r = blockIdx.x;
  const int64_t offset = (int64_t)ids[r] * H;
  auto read = [&](int j) {
    if constexpr (packed) return ink2g_block_word(reinterpret_cast<const uint8_t*>(table), blocks, offset + j);
    else return table[offset + j];
  };
  double ss = 0.0;
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    const double v = (double)ink2g_bf16(read(j));
    ss += v * v;
  }
  ss = ink2g_block_sum(ss, sh);
  const double f = 1.0 / sqrt(ss / (double)H + eps);
  for (int j = threadIdx.x; j < H; j += blockDim.x)
    out[(int64_t)r * H + j] = (float)((double)nw[j] * ((double)ink2g_bf16(read(j)) * f));
}

// y[r] = w * x[r] * rsqrt(mean(x[r]^2) + eps)
__global__ void ink2g_norm_kernel(const float* __restrict__ x, const float* __restrict__ nw, double eps,
                                  float* __restrict__ y, int H) {
  __shared__ float sh[8];
  const int r = blockIdx.x;
  const float* row = x + (int64_t)r * H;
  float* out = y + (int64_t)r * H;
  float ss = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    const float v = row[j];
    ss = fmaf(v, v, ss);
  }
  ss = ink2g_block_sum_f32(ss, sh);
  const float f = rsqrtf(ss / (float)H + (float)eps);
  for (int j = threadIdx.x; j < H; j += blockDim.x)
    out[j] = nw[j] * (row[j] * f);
}

// ---- depth mix ---------------------------------------------------------------------------------
struct Ink2gStates {
  const float* p[INK2G_MAX_STATES];
};

// For each query q: softmax(q . rms(s) / sqrt(H)) over the states, summing the RMS-normalized
// states. out[q] is [R, H] at out + q * out_stride.
__global__ void ink2g_mix_kernel(Ink2gStates st, int ns, const float* __restrict__ queries, int nq, double eps,
                                 float* __restrict__ out, int64_t out_stride, int H) {
  __shared__ double sh[8];
  __shared__ double inv[INK2G_MAX_STATES];
  __shared__ double prob[INK2G_MAX_STATES];
  const int r = blockIdx.x;
  for (int s = 0; s < ns; s++) {
    const float* row = st.p[s] + (int64_t)r * H;
    double ss = 0.0;
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
      const double v = (double)row[j];
      ss += v * v;
    }
    ss = ink2g_block_sum(ss, sh);
    if (threadIdx.x == 0) inv[s] = 1.0 / sqrt(ss / (double)H + eps);
    __syncthreads();
  }
  const double scale = 1.0 / sqrt((double)H);
  for (int q = 0; q < nq; q++) {
    const float* qr = queries + (int64_t)q * H;
    double top = -INFINITY;
    for (int s = 0; s < ns; s++) {
      const float* row = st.p[s] + (int64_t)r * H;
      double d = 0.0;
      for (int j = threadIdx.x; j < H; j += blockDim.x) d += (double)qr[j] * ((double)row[j] * inv[s]);
      d = ink2g_block_sum(d, sh) * scale;
      if (threadIdx.x == 0) prob[s] = d;
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      for (int s = 0; s < ns; s++) top = fmax(top, prob[s]);
      double den = 0.0;
      for (int s = 0; s < ns; s++) {
        prob[s] = exp(prob[s] - top);
        den += prob[s];
      }
      for (int s = 0; s < ns; s++) prob[s] /= den;
    }
    __syncthreads();
    float* o = out + (int64_t)q * out_stride + (int64_t)r * H;
    for (int j = threadIdx.x; j < H; j += blockDim.x) {
      double a = 0.0;
      for (int s = 0; s < ns; s++) a += prob[s] * ((double)st.p[s][(int64_t)r * H + j] * inv[s]);
      o[j] = (float)a;
    }
    __syncthreads();
  }
}

// ---- loop controller ---------------------------------------------------------------------------
// g = down . cat(rms(x), rms(m)); out = (1 - tanh(forget . g)) * x + tanh(gain . g) * m.
// out may be x.
__global__ void ink2g_controller_kernel(const float* x, const float* __restrict__ msg,
                                        const uint16_t* __restrict__ down, const uint16_t* __restrict__ forget,
                                        const uint16_t* __restrict__ gain, double eps, float* out, int H, int rank) {
  __shared__ double sh[8];
  __shared__ double g[128];
  const int r = blockIdx.x;
  const float* xr = x + (int64_t)r * H;
  const float* mr = msg + (int64_t)r * H;
  double sx = 0.0, sm = 0.0;
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    sx += (double)xr[j] * (double)xr[j];
    sm += (double)mr[j] * (double)mr[j];
  }
  sx = ink2g_block_sum(sx, sh);
  sm = ink2g_block_sum(sm, sh);
  const double fx = 1.0 / sqrt(sx / (double)H + eps), fm = 1.0 / sqrt(sm / (double)H + eps);
  for (int o = 0; o < rank; o++) {
    const uint16_t* dr = down + (int64_t)o * 2 * H;
    double d = 0.0;
    for (int j = threadIdx.x; j < H; j += blockDim.x)
      d += (double)ink2g_bf16(dr[j]) * ((double)xr[j] * fx) + (double)ink2g_bf16(dr[H + j]) * ((double)mr[j] * fm);
    d = ink2g_block_sum(d, sh);
    if (threadIdx.x == 0) g[o] = d;
    __syncthreads();
  }
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    double f = 0.0, a = 0.0;
    for (int o = 0; o < rank; o++) {
      f += (double)ink2g_bf16(forget[(int64_t)j * rank + o]) * g[o];
      a += (double)ink2g_bf16(gain[(int64_t)j * rank + o]) * g[o];
    }
    out[(int64_t)r * H + j] = (float)((1.0 - tanh(f)) * (double)xr[j] + tanh(a) * (double)mr[j]);
  }
}

// ---- loop controller, split over blocks ----------------------------------------------------------
// The same function as ink2g_controller_kernel, with the same per-thread orders and the same block
// reductions (256 threads, ink2g_block_sum), so its bits equal it. Phase 1 runs one block per
// (rank output, row): each block repeats the row's two RMS sums and forms its own g[o] into
// scratch. Phase 2 runs the forget / gain projections with one thread per output channel.
__global__ void __launch_bounds__(256) ink2g_ctrl_down_kernel(const float* __restrict__ x, const float* __restrict__ msg,
                                                             const uint16_t* __restrict__ down, double eps,
                                                             double* __restrict__ g, int H, int rank) {
  __shared__ float sh[8];
  const int o = blockIdx.x, r = blockIdx.y;
  const float* xr = x + (int64_t)r * H;
  const float* mr = msg + (int64_t)r * H;
  float sx = 0.f, sm = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    const float xv = xr[j], mv = mr[j];
    sx = fmaf(xv, xv, sx);
    sm = fmaf(mv, mv, sm);
  }
  sx = ink2g_block_sum_f32(sx, sh);
  sm = ink2g_block_sum_f32(sm, sh);
  const float fx = rsqrtf(sx / (float)H + (float)eps), fm = rsqrtf(sm / (float)H + (float)eps);
  const uint16_t* dr = down + (int64_t)o * 2 * H;
  float d = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x)
    d = fmaf(ink2g_bf16(dr[j]), xr[j] * fx, fmaf(ink2g_bf16(dr[H + j]), mr[j] * fm, d));
  d = ink2g_block_sum_f32(d, sh);
  if (threadIdx.x == 0) g[(int64_t)r * rank + o] = (double)d;
}

__global__ void ink2g_ctrl_up_kernel(const float* x, const float* __restrict__ msg,
                                     const uint16_t* __restrict__ forget, const uint16_t* __restrict__ gain,
                                     const double* __restrict__ gin, float* out, int H, int rank) {
  __shared__ float g[128];
  const int r = blockIdx.y;
  for (int o = threadIdx.x; o < rank; o += blockDim.x) g[o] = (float)gin[(int64_t)r * rank + o];
  __syncthreads();
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= H) return;
  const float* xr = x + (int64_t)r * H;
  const float* mr = msg + (int64_t)r * H;
  float f = 0.f, a = 0.f;
  for (int o = 0; o < rank; o++) {
    f = fmaf(ink2g_bf16(forget[(int64_t)j * rank + o]), g[o], f);
    a = fmaf(ink2g_bf16(gain[(int64_t)j * rank + o]), g[o], a);
  }
  out[(int64_t)r * H + j] = fmaf(1.f - tanhf(f), xr[j], tanhf(a) * mr[j]);
}

// ---- depth mix, split over blocks ----------------------------------------------------------------
// The same function as ink2g_mix_kernel, the same orders and block reductions, so the same bits.
// Phase 1: one block per (state, query, row) forms the state's RMS factor and the scaled score
// into scratch [row][query][state][2]. Phase 2: one thread per output channel; each block repeats
// the softmax over the states on thread 0.
__global__ void __launch_bounds__(256) ink2g_mix_dot_kernel(Ink2gStates st, int ns, const float* __restrict__ queries,
                                                           int nq, double eps, double* __restrict__ scr, int H) {
  __shared__ float sh[8];
  const int s = blockIdx.x, q = blockIdx.y, r = blockIdx.z;
  const float* row = st.p[s] + (int64_t)r * H;
  const float* qr = queries + (int64_t)q * H;
  float ss = 0.f, d = 0.f;
  for (int j = threadIdx.x; j < H; j += blockDim.x) {
    const float v = row[j];
    ss = fmaf(v, v, ss);
    d = fmaf(qr[j], v, d);
  }
  ss = ink2g_block_sum_f32(ss, sh);
  const float inv = rsqrtf(ss / (float)H + (float)eps);
  const float scale = rsqrtf((float)H);
  d = ink2g_block_sum_f32(d, sh) * (inv * scale);
  if (threadIdx.x == 0) {
    double* o = scr + (((int64_t)r * nq + q) * ns + s) * 2;
    o[0] = (double)d;
    o[1] = (double)inv;
  }
}

__global__ void ink2g_mix_out_kernel(Ink2gStates st, int ns, int nq, const double* __restrict__ scr,
                                     float* __restrict__ out, int64_t out_stride, int H) {
  __shared__ float w_s[INK2G_MAX_STATES];
  const int q = blockIdx.y, r = blockIdx.z;
  if (threadIdx.x == 0) {
    const double* p = scr + ((int64_t)r * nq + q) * ns * 2;
    float prob[INK2G_MAX_STATES], inv[INK2G_MAX_STATES];
    float top = -INFINITY;
    for (int s = 0; s < ns; s++) {
      prob[s] = (float)p[2 * s];
      inv[s] = (float)p[2 * s + 1];
      top = fmaxf(top, prob[s]);
    }
    float den = 0.f;
    for (int s = 0; s < ns; s++) {
      prob[s] = expf(prob[s] - top);
      den += prob[s];
    }
    const float inv_den = 1.f / den;
    for (int s = 0; s < ns; s++) w_s[s] = prob[s] * inv_den * inv[s];
  }
  __syncthreads();
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= H) return;
  float a = 0.f;
  for (int s = 0; s < ns; s++) a = fmaf(w_s[s], st.p[s][(int64_t)r * H + j], a);
  out[(int64_t)q * out_stride + (int64_t)r * H + j] = a;
}

// ---- head epilogues: clip / tau / value norm ------------------------------------------------------
// One block per (row, head). mode 0: v = x * scale (optional); v *= min(1, thr / (|v| + eps)); v *= tau.
// mode 1: v = x * rsqrt(mean(x^2) + eps). tau = 1 + alpha * ln(max(1, (pos + 1) / floor)) when
// log_floor > 0. The row lands at dst row (pos0 + r) % cap when cap > 0 (a cache ring), else r.
// dst may be x (a block reads its head before it writes it).
__global__ void ink2g_heads_kernel(int mode, const float* x, const float* __restrict__ scale, double thr,
                                   double eps, const int64_t* __restrict__ posd, int64_t pos0, int log_floor,
                                   double alpha, float* dst, int64_t cap, int heads, int width) {
  __shared__ float sh[8];
  const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
  const int64_t pos = (posd ? *posd : pos0) + r;
  const int64_t drow = cap > 0 ? pos % cap : (int64_t)r;
  float v = 0.f;
  if (t < width) {
    v = x[((int64_t)r * heads + h) * width + t];
    if (scale) v *= scale[h * width + t];
  }
  const float ss = ink2g_block_sum_f32(v * v, sh);
  float f;
  if (mode == 0) {
    f = fminf((float)thr / (sqrtf(ss) + (float)eps), 1.f);
    if (log_floor > 0) f *= 1.f + (float)alpha * logf(fmaxf((float)(pos + 1) / (float)log_floor, 1.f));
  } else {
    f = rsqrtf(ss / (float)width + (float)eps);
  }
  if (t < width) dst[(drow * heads + h) * width + t] = v * f;
}

// ---- short convolution with carried state --------------------------------------------------------
// One thread owns one channel and walks the rows in order, so the state it reads is the state it
// wrote. state [K - 1, C], oldest first; inputs before position 0 are zero.
// mode 0 (static): taps [C, K], oldest input first; out = (x + sum) / sqrt(K + 1).
// mode 1 (dynamic): taps [K, C] and dyn [R, groups, K], both by lag with the current token first;
//   out = (x + sum_lag (taps[lag, c] + dyn[r, group(c), lag]) * x[t - lag]) / sqrt(2K + 1).
// add (nullable): out = add + conv. carry == 0 leaves the state untouched (the gate's red arm).
template <bool save_prefix, bool tiled>
__global__ void ink2g_conv_kernel(int mode, const float* __restrict__ x, const float* __restrict__ state_in,
                                  float* __restrict__ state_out, const float* __restrict__ taps,
                                  const float* __restrict__ dyn, int groups, const float* add, float* out, int R,
                                  int C, int K, float* __restrict__ prefix, int row_tile) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int start = tiled ? (int)blockIdx.y * row_tile : 0;
  const int end = tiled && R - start > row_tile ? start + row_tile : R;
  float hist[INK2G_MAX_KERNEL];
  for (int l = 1; l < K; l++) {
    const int row = start - l;
    hist[l] = row >= 0 ? x[(int64_t)row * C + c] : state_in[(int64_t)(K - 1 + row) * C + c];
  }
  if (save_prefix && start == 0)
    for (int t = 0; t < K - 1; t++) prefix[(int64_t)t * C + c] = state_in[(int64_t)t * C + c];
  float tp[INK2G_MAX_KERNEL];
  for (int j = 0; j < K; j++) tp[j] = mode == 0 ? taps[(int64_t)c * K + j] : taps[(int64_t)j * C + c];
  const int group = mode == 1 ? c / (C / groups) : 0;
  const float inv_div = rsqrtf(mode == 0 ? (float)(K + 1) : (float)(2 * K + 1));
  for (int r = start; r < end; r++) {
    const float cur = x[(int64_t)r * C + c];
    if (save_prefix) prefix[(int64_t)(K - 1 + r) * C + c] = cur;
    float sum = 0.f;
    if (mode == 0) {
      for (int tap = 0; tap < K; tap++) {
        const int lag = K - 1 - tap;
        sum = fmaf(tp[tap], lag == 0 ? cur : hist[lag], sum);
      }
    } else {
      const float* dr = dyn + ((int64_t)r * groups + group) * K;
      for (int lag = 0; lag < K; lag++) sum = fmaf(lag == 0 ? cur : hist[lag], tp[lag] + dr[lag], sum);
    }
    float o = (sum + cur) * inv_div;
    if (add) o += add[(int64_t)r * C + c];
    out[(int64_t)r * C + c] = o;
    for (int l = K - 1; l > 1; l--) hist[l] = hist[l - 1];
    hist[1] = cur;
  }
  if (state_out && end == R)
    for (int l = 1; l < K; l++) state_out[(int64_t)(K - 1 - l) * C + c] = hist[l];
}

// ---- relative-bias attention with the per-query sink ---------------------------------------------
// One block per (row, head). The query at position pos = pos0 + row attends the keys at distance
// d = 0 .. nkeys - 1 back (nkeys = pos + 1, or min(pos + 1, window)); the key at position p is cache
// row p % cap. score = q . k / sqrt(dim) + bias[d], bias[d] = rel . table[:, d] for d < extent; a
// key at d >= extent is masked or takes a zero bias. The sink is one more logit of the softmax
// denominator and has no value: p_d = exp(s_d) / (exp(sink) + sum exp(s)). It is never folded into
// the bias, so every attended key, the zero-bias ones included, sits under it.
// The general path recomputes f64 scores for the maximum, denominator and oldest-first value
// fold. When every row fits one shared tile, prefill can retain the scores there and overwrite
// them with probabilities after the maximum reduction. Both paths use the same reduction order.
#include "inkling2_packed_kv.cuh"

template <typename Cache>
__device__ __forceinline__ double ink2g_attn_score(const float* qs, const Cache* kc, int64_t cap, int64_t pos,
                                                   int64_t d, int kvw, int kvh, int dim, int extent,
                                                   int mask_beyond, const double* bias, double scale) {
  if (d >= extent && mask_beyond) return -INFINITY;
  const int64_t start = ((pos - d) % cap) * kvw + kvh * dim;
  float dot = 0.f;
  if constexpr (std::is_same_v<Cache, Ink2gQ8Group>) {
    const int ng = dim >> 5;
    const int64_t g0 = start >> 5;
    for (int g = 0; g < ng; ++g) {
      const Ink2gQ8Group& grp = kc[g0 + g];
      const float sc = __half2float(grp.scale);
      const float* qg = qs + (g << 5);
      float gd = 0.f;
#pragma unroll
      for (int i = 0; i < 32; ++i) gd = fmaf(qg[i], (float)grp.codes[i], gd);
      dot = fmaf(sc, gd, dot);
    }
  } else {
    for (int i = 0; i < dim; i++) dot = fmaf(qs[i], ink2g_cache_value(kc, start + i), dot);
  }
  return (double)fmaf(dot, (float)scale, d < extent ? (float)bias[d] : 0.f);
}

template <bool CacheScores>
__global__ void ink2g_attn_kernel(const float* __restrict__ q, const float* __restrict__ rel,
                                  const float* __restrict__ table, const float* __restrict__ sink,
                                  const float* __restrict__ kc, const float* __restrict__ vc, int64_t cap, int64_t pos0,
                                  int window, int extent, int mask_beyond, float* __restrict__ out, int heads,
                                  int kv_heads, int dim, int rank) {
  __shared__ double sh[8];
  __shared__ double bias[INK2G_MAX_EXTENT];
  __shared__ double tile[INK2G_ATTN_TILE];
  __shared__ float qs[256];
  const int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x, nt = blockDim.x;
  const int64_t pos = pos0 + r;
  const int64_t nkeys = window > 0 ? (pos + 1 < window ? pos + 1 : window) : pos + 1;
  const int kvh = h / (heads / kv_heads);
  const int kvw = kv_heads * dim;
  const float* relr = rel + ((int64_t)r * heads + h) * rank;
  for (int d = t; d < extent && d < nkeys; d += nt) {
    double b = 0.0;
    for (int i = 0; i < rank; i++) b += (double)relr[i] * (double)table[(int64_t)i * extent + d];
    bias[d] = b;
  }
  if (t < dim) qs[t] = q[((int64_t)r * heads + h) * dim + t];
  __syncthreads();
  const double scale = 1.0 / sqrt((double)dim);
  const double sk = (double)sink[(int64_t)r * heads + h];
  double top = -INFINITY;
  for (int64_t d = t; d < nkeys; d += nt) {
    const double score = ink2g_attn_score(qs, kc, cap, pos, d, kvw, kvh, dim, extent, mask_beyond, bias, scale);
    if constexpr (CacheScores) tile[d] = score;
    top = fmax(top, score);
  }
  top = fmax(ink2g_block_max(top, sh), sk);
  double den = 0.0;
  for (int64_t d = t; d < nkeys; d += nt) {
    const double score = CacheScores ? tile[d] :
        ink2g_attn_score(qs, kc, cap, pos, d, kvw, kvh, dim, extent, mask_beyond, bias, scale);
    const double probability = exp(score - top);
    if constexpr (CacheScores) tile[d] = probability;
    den += probability;
  }
  den = ink2g_block_sum(den, sh) + exp(sk - top);
  double a = 0.0;
  for (int64_t hi = nkeys - 1; hi >= 0; hi -= INK2G_ATTN_TILE) {
    const int64_t lo = hi - INK2G_ATTN_TILE + 1 > 0 ? hi - INK2G_ATTN_TILE + 1 : 0;
    if constexpr (!CacheScores) {
      __syncthreads();  // the previous tile is folded
      for (int64_t d = lo + t; d <= hi; d += nt)
        tile[d - lo] =
            exp(ink2g_attn_score(qs, kc, cap, pos, d, kvw, kvh, dim, extent, mask_beyond, bias, scale) - top);
      __syncthreads();
    }
    if (t < dim)
      for (int64_t d = hi; d >= lo; d--)  // oldest key first, as the reference sums
        a += tile[d - lo] * (double)vc[((pos - d) % cap) * kvw + kvh * dim + t];
  }
  if (t < dim) out[((int64_t)r * heads + h) * dim + t] = (float)(a / den);
}


// ---- decode attention, split over blocks ----------------------------------------------------------
// The same function as ink2g_attn_kernel for a call of one row: every score is the same f64
// expression (ink2g_attn_score), the maximum and the denominator run with the same 256-thread
// mapping and block reductions, and the output sums the same exp(score - max) terms in the same
// oldest-first order, so the bits are equal. Phase 1 spreads the scores over blocks of
// INK2G_SC_KEYS keys into f64 scratch [heads][ld]; phase 2 runs one block per head. pos is read from
// posd when it is set (a graph replays one step at every position).
#include "inkling2_score_passes.cuh"
#define INK2G_SC_KEYS 256
template <bool Batched = false, typename Cache = float, bool Compact = false>
__global__ void __launch_bounds__(INK2G_SC_KEYS) ink2g_attn_scores_kernel(
    const float* __restrict__ q, const float* __restrict__ rel, const float* __restrict__ table,
    const Cache* __restrict__ kc, int64_t cap, const int64_t* __restrict__ posd, int64_t pos0, int window, int extent,
    int mask_beyond, double* __restrict__ scr, int64_t ld, int heads, int kv_heads, int dim, int rank, int first_head = 0) {
  __shared__ double bias[INK2G_SC_KEYS];
  __shared__ float qs[256];
  const int t = threadIdx.x;
  const int base_row = Batched ? (int)blockIdx.z : 0;
  const auto index = Compact ? ink2g_score_passes::compact_index(blockIdx.y, first_head, heads)
      : ink2g_score_passes::QueryHead{base_row, (int)blockIdx.y, (int64_t)base_row * heads + blockIdx.y};
  const int h = index.head;
  const int64_t row = index.row;
  const int64_t pos = posd ? *posd : pos0 + row;
  const int64_t nkeys = window > 0 ? (pos + 1 < window ? pos + 1 : window) : pos + 1;
  const int64_t d0 = (int64_t)blockIdx.x * INK2G_SC_KEYS;
  if (d0 >= nkeys) return;
  const int kvh = h / (heads / kv_heads);
  const int kvw = kv_heads * dim;
  const float* relr = rel + (row * heads + h) * rank;
  const int64_t d = d0 + t;
  if (d < extent && d < nkeys) {
    float b = 0.f;
    for (int i = 0; i < rank; i++) b = fmaf(relr[i], table[(int64_t)i * extent + d], b);
    bias[t] = (double)b;
  }
  for (int i = t; i < dim; i += blockDim.x) qs[i] = q[(row * heads + h) * dim + i];
  __syncthreads();
  if (d >= nkeys) return;
  const double scale = 1.0 / sqrt((double)dim);
  scr[index.slot * ld + d] = ink2g_attn_score(qs, kc, cap, pos, d, kvw, kvh, dim, extent, mask_beyond, bias - d0, scale);
}

__device__ __forceinline__ double ink2g_attn_normalize(double* sc, int64_t nkeys, double sk, double* sh) {
  const int t = threadIdx.x, nt = blockDim.x;
  float* shf = reinterpret_cast<float*>(sh);
  float top = -INFINITY;
  for (int64_t d = t; d < nkeys; d += nt) top = fmaxf(top, (float)sc[d]);
  top = fmaxf(ink2g_block_max_f32(top, shf), (float)sk);
  float den = 0.f;
  for (int64_t d = t; d < nkeys; d += nt) {
    const float e = expf((float)sc[d] - top);
    sc[d] = (double)e;
    den += e;
  }
  return (double)(ink2g_block_sum_f32(den, shf) + expf((float)sk - top));
}

template <typename Cache>
__device__ __forceinline__ double ink2g_ordered_value_sum(const double* scores, const Cache* values,
    int64_t cap, int64_t pos, int64_t keys, int width, int channel) {
  const int64_t oldest = pos - (keys - 1);
  int64_t slot = oldest < cap ? oldest : oldest % cap;
  float sum = 0.f;
  for (int64_t remaining = keys; remaining > 0; slot = 0) {
    const int64_t count = min(remaining, cap - slot);
    for (int64_t i = 0; i < count; ++i) {
      const int64_t index = (slot + i) * width + channel;
      sum = fmaf((float)scores[remaining - 1 - i], ink2g_cache_value(values, index), sum);
    }
    remaining -= count;
  }
  return (double)sum;
}

template <bool Batched = false, typename Cache = float, bool Compact = false>
__global__ void ink2g_attn_fold_kernel(const float* __restrict__ sink, const Cache* __restrict__ vc, int64_t cap,
                                       const int64_t* __restrict__ posd, int64_t pos0, int window,
                                       double* __restrict__ scr, int64_t ld, float* __restrict__ out, int heads,
                                       int kv_heads, int dim, int first_head = 0) {
  __shared__ double sh[8];
  const int t = threadIdx.x;
  const int base_row = Batched ? (int)blockIdx.z : 0;
  const auto index = Compact ? ink2g_score_passes::compact_index(blockIdx.y, first_head, heads)
      : ink2g_score_passes::QueryHead{base_row, (int)blockIdx.y, (int64_t)base_row * heads + blockIdx.y};
  const int h = index.head;
  const int64_t row = index.row;
  const int64_t pos = posd ? *posd : pos0 + row;
  const int64_t nkeys = window > 0 ? (pos + 1 < window ? pos + 1 : window) : pos + 1;
  const int kvh = h / (heads / kv_heads);
  const int kvw = kv_heads * dim;
  double* sc = scr + index.slot * ld;
  const double den = ink2g_attn_normalize(sc, nkeys, sink[row * heads + h], sh);
  if (t < dim) {
    const double a = ink2g_ordered_value_sum(sc, vc, cap, pos, nkeys, kvw, kvh * dim + t);
    out[(row * heads + h) * dim + t] = (float)(a / den);
  }
}

#include "inkling2_value_fold.cuh"

// y *= sigmoid(g)
__global__ void ink2g_gate_kernel(float* __restrict__ y, const float* __restrict__ g, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = y[i] / (1.f + expf(-g[i]));
}

// ---- router ------------------------------------------------------------------------------------
// One block per row. score = sigmoid(logit); the top_k experts by score + bias, a tie going to the
// lower expert (tie_high: the gate's red arm, to the higher), in rank order; weight =
// score / (sum of the selected scores) * scale. margin (nullable) = key of rank top_k - 1 minus key
// of rank top_k.
__device__ __forceinline__ void ink2g_route_rank(const double* key, const double* score,
                                                int E, int top_k, int tie_high, double scale,
                                                uint32_t* ids, float* wts, float* margin) {
  __shared__ double sel[64];
  __shared__ double edge[2];
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < E; i += blockDim.x) {
    int rank = 0;
    const double ki = key[i];
    for (int j = 0; j < E; j++) {
      const double kj = key[j];
      const bool first = tie_high ? j > i : j < i;
      rank += (kj > ki || (kj == ki && first)) ? 1 : 0;
    }
    if (rank < top_k) {
      ids[(int64_t)r * top_k + rank] = (uint32_t)i;
      sel[rank] = score[i];
    }
    if (rank == top_k - 1) edge[0] = ki;
    if (rank == top_k) edge[1] = ki;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    double total = 0.0;
    for (int j = 0; j < top_k; j++) total += sel[j];
    for (int j = 0; j < top_k; j++) wts[(int64_t)r * top_k + j] = (float)(sel[j] / total * scale);
    if (margin) margin[r] = E > top_k ? (float)(edge[0] - edge[1]) : 0.0f;
  }
}

__global__ void ink2g_route_kernel(const float* __restrict__ logits, const float* __restrict__ bias, double scale,
                                   int top_k, int tie_high, uint32_t* __restrict__ ids, float* __restrict__ wts,
                                   float* __restrict__ margin, int E) {
  __shared__ double key[1024];
  __shared__ double score[1024];
  const int r = blockIdx.x;
  for (int i = threadIdx.x; i < E; i += blockDim.x) {
    const double s = 1.0 / (1.0 + exp(-(double)logits[(int64_t)r * E + i]));
    score[i] = s;
    key[i] = bias ? s + (double)bias[i] : s;
  }
  __syncthreads();
  ink2g_route_rank(key, score, E, top_k, tie_high, scale, ids, wts, margin);
}

namespace ink2g_shortlist {
struct InklingRouterPick {
  float key;
  int expert;
};

__device__ __forceinline__ InklingRouterPick inkling_better_pick(
    InklingRouterPick a, InklingRouterPick b, int tie_high) {
  if (b.expert < 0) return a;
  if (a.expert < 0 || b.key > a.key ||
      (b.key == a.key && (tie_high ? b.expert > a.expert : b.expert < a.expert))) return b;
  return a;
}

__device__ __forceinline__ InklingRouterPick inkling_warp_pick(InklingRouterPick pick, int tie_high) {
  for (int step = 16; step; step >>= 1) {
    InklingRouterPick other{__shfl_down_sync(0xffffffffu, pick.key, step),
                            __shfl_down_sync(0xffffffffu, pick.expert, step)};
    if ((threadIdx.x & 31) + step < 32) pick = inkling_better_pick(pick, other, tie_high);
  }
  return pick;
}

// Each round selects a single stable maximum. Scores, normalization order,
// margin and expert-ID tie breaking match the exhaustive rank kernel.
template <int Threads>
__global__ void inkling_router_topk(const float* logits, const float* bias, double scale,
                                    int top_k, int tie_high, uint32_t* ids, float* weights,
                                    float* margin, int experts) {
  constexpr int Warps = Threads / 32;
  __shared__ float key[512], score[512];
  __shared__ bool removed[512];
  __shared__ InklingRouterPick winners[Warps];
  const int row = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x / 32;
  for (int id = threadIdx.x; id < experts; id += Threads) {
    const float value = 1.f / (1.f + expf(-logits[(int64_t)row * experts + id]));
    score[id] = value;
    key[id] = bias ? value + bias[id] : value;
    removed[id] = false;
  }
  __syncthreads();
  const int count = top_k + (margin && top_k < experts);
  float edge = 0.f;
  for (int rank = 0; rank < count; ++rank) {
    InklingRouterPick pick{0.f, -1};
    for (int id = threadIdx.x; id < experts; id += Threads)
      if (!removed[id]) pick = inkling_better_pick(pick, {key[id], id}, tie_high);
    pick = inkling_warp_pick(pick, tie_high);
    if constexpr (Warps > 1) {
      if (lane == 0) winners[warp] = pick;
      __syncthreads();
      if (warp == 0) {
        pick = lane < Warps ? winners[lane] : InklingRouterPick{0.f, -1};
        pick = inkling_warp_pick(pick, tie_high);
      }
    }
    if (threadIdx.x == 0) {
      removed[pick.expert] = true;
      if (rank < top_k) ids[(int64_t)row * top_k + rank] = (uint32_t)pick.expert;
      if (rank == top_k - 1) edge = pick.key;
      if (rank == top_k) margin[row] = edge - pick.key;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const auto anchor = (int64_t)row * top_k;
    float total = 0.f;
    for (int rank = 0; rank < top_k; ++rank) total += score[ids[anchor + rank]];
    const float inv_total = (float)scale / total;
    for (int rank = 0; rank < top_k; ++rank) weights[anchor + rank] = score[ids[anchor + rank]] * inv_total;
    if (margin && top_k == experts) margin[row] = 0.0f;
  }
}
}  // namespace ink2g_shortlist

// act[p, j] = softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap) (* wts[p]) over interleaved
// (g, u) = gu[p, 2j], gu[p, 2j + 1]. softcap(x, c) = c * tanh(x / c); the sigmoid reads the raw gate.
template <bool Mapped = false>
__global__ void ink2g_swiglu_kernel(const float* __restrict__ gu, const float* __restrict__ wts, double gate_cap,
                                    double up_cap, float* __restrict__ act, int64_t n, int F, const uint32_t* pairs = nullptr) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double g = (double)gu[2 * i], u = (double)gu[2 * i + 1];
  double v = (tanh(g / gate_cap) * gate_cap) * (1.0 / (1.0 + exp(-g))) * (tanh(u / up_cap) * up_cap);
  if (wts) v *= (double)wts[Mapped ? pairs[i / F] : i / F];
  act[i] = (float)v;
}

// out[r, j] = sum over the row's top_k routed rows, in rank order, of dn[r * top_k + s, j] (* wts).
__global__ void ink2g_sum_kernel(const float* __restrict__ dn, const float* __restrict__ wts,
                                 float* __restrict__ out, int64_t n, int top_k, int H) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t r = i / H, j = i % H;
  double a = 0.0;
  for (int s = 0; s < top_k; s++) {
    const double v = (double)dn[(r * top_k + s) * H + j];
    a += wts ? v * (double)wts[r * top_k + s] : v;
  }
  out[i] = (float)a;
}

// One block row per completed token. Its FP32 projections can occupy nonadjacent slots.
__global__ void ink2g_sum_indexed_kernel(const float* __restrict__ dn, const float* __restrict__ wts,
                                         float* __restrict__ out, const uint32_t* __restrict__ records,
                                         int top, int H) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= H) return;
  const uint32_t* record = records + (size_t)blockIdx.y * (top + 1);
  const uint32_t row = record[0];
  double sum = 0.0;
  for (int rank = 0; rank < top; ++rank) {
    const double v = (double)dn[(size_t)record[1 + rank] * H + j];
    sum += wts ? v * (double)wts[(size_t)row * top + rank] : v;
  }
  out[(size_t)row * H + j] = (float)sum;
}

// The declared class's combine: the routed bf16 rows summed in fp32 in rank order, rounded once to
// bf16 (memra_reference::inkling2_actquant::combine).
__global__ void ink2g_sum_bf16_kernel(const uint16_t* __restrict__ dn, const float* __restrict__ wts,
                                      float* __restrict__ out, int64_t n, int top_k, int H) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t r = i / H, j = i % H;
  float a = 0.0f;
  for (int s = 0; s < top_k; s++) {
    const float v = ink2g_bf16(dn[(r * top_k + s) * H + j]);
    a = __fadd_rn(a, wts ? __fmul_rn(v, wts[r * top_k + s]) : v);  // wts: the gate's red arm only
  }
  out[i] = ink2g_bf16_round(a);
}

// y[p, j] = bf16(x[p / rep, j]) for p < rows * rep: the declared class's MoE input, one copy per
// routed pair. The act-quant GEMM indexes its input row and its output row with the same id, and
// lane D's quantizer writes the row it reads (Rows selects, it does not gather), so each routed pair
// owns a quantized copy of its token row. The copies are bit-identical (one row, one quantizer).
__global__ void ink2g_to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n, int H,
                                     int rep) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int64_t p = i / H, j = i % H;
  y[i] = (uint16_t)(__float_as_uint(ink2g_bf16_round(x[(p / rep) * H + j])) >> 16);
}

// logits = cap * tanh(logits / cap)
__global__ void ink2g_softcap_kernel(float* __restrict__ y, double cap, int64_t n) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (float)(tanh((double)y[i] / cap) * cap);
}

// The first of the equal maxima of each row, as torch.argmax.
__global__ void ink2g_argmax_kernel(const float* __restrict__ y, uint32_t* __restrict__ best, int n) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const int r = blockIdx.x;
  const float* row = y + (int64_t)r * n;
  float v = -INFINITY;
  int at = 0x7fffffff;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    const float c = row[j];
    if (c > v || (c == v && j < at)) {
      v = c;
      at = j;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, v, o);
    const int oi = __shfl_down_sync(0xffffffffu, at, o);
    if (ov > v || (ov == v && oi < at)) {
      v = ov;
      at = oi;
    }
  }
  if ((threadIdx.x & 31) == 0) {
    bv[threadIdx.x >> 5] = v;
    bi[threadIdx.x >> 5] = at;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = (blockDim.x + 31) >> 5;
    for (int w = 1; w < nw; w++)
      if (bv[w] > v || (bv[w] == v && bi[w] < at)) {
        v = bv[w];
        at = bi[w];
      }
    best[r] = (uint32_t)at;
  }
}

// The decode step's expert tiles, built on the device from the router's picks: one tile per routed
// row (count 1), so a decode step needs no host round trip between the router and the experts.
__global__ void ink2g_tiles_kernel(const uint32_t* __restrict__ ids, uint32_t* __restrict__ tiles, int pairs) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  uint32_t* rec = tiles + (int64_t)p * INK2G_TILE_WORDS;
  rec[0] = ids[p];
  rec[1] = 1;
  rec[2] = (uint32_t)p;
}

// Same, for the act-quant expert GEMM's group records {expert, count, row[8]} (nb = 1). The GEMM
// reads its act row and writes its out row at the same index, so a record names the routed pair.
__global__ void ink2g_groups_kernel(const uint32_t* __restrict__ ids, uint32_t* __restrict__ groups, int pairs) {
  const int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pairs) return;
  uint32_t* rec = groups + (int64_t)p * 10;
  rec[0] = ids[p];
  rec[1] = 1;
  rec[2] = (uint32_t)p;
  for (int i = 3; i < 10; i++) rec[i] = 0;
}

int ink2g_rc() {
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? 0 : 10000 + (int)e;
}

// Launch the BF16 decode GEMV over jobs. 0 when launched, -1 when a job does not fit its form
// (the caller then runs the generic GEMV), else an error code.
template <bool packed = false>
int ink2g_gemv_jobs(const float* const* xs, const void* const* ws, float* const* ys, const int* ns, int count, int k,
                    cudaStream_t stream, const void* const* block_tables = nullptr) {
  if (count <= 0 || count > INK2G_JOBS || k <= 0 || (k % 16) != 0 || k > INK2G_GV_WIDE_MAX_K) return -1;
  int total_n = 0;
  for (int j = 0; j < count; j++) total_n += ns[j];
  const bool small_n = (total_n <= 1024 && k <= INK2G_GV_MAX_K);
  const int rows = small_n ? 1 : (k > INK2G_GV_MAX_K ? INK2G_GV_WIDE_ROWS : INK2G_GV_ROWS);
  Ink2gWeightJobs<packed> jobs;
  int blocks = 0;
  for (int j = 0; j < INK2G_JOBS; j++) {
    const bool on = j < count;
    jobs.x[j] = on ? xs[j] : nullptr;
    jobs.w[j] = on ? (const uint16_t*)ws[j] : nullptr;
    if constexpr (packed) {
      jobs.blocks[j] = on && block_tables ? static_cast<const Ink2gBf16Block*>(block_tables[j]) : nullptr;
    }
    jobs.y[j] = on ? ys[j] : nullptr;
    jobs.n[j] = on ? ns[j] : 0;
    jobs.first[j] = blocks;
    if (on) {
      if (!xs[j] || !ws[j] || !ys[j] || ns[j] <= 0 || ((uintptr_t)ws[j] & 15) != 0) return -1;
      blocks += (ns[j] + rows - 1) / rows;
    }
  }
  jobs.first[INK2G_JOBS] = blocks;
  jobs.count = count;
  const int iters = (k / 16 + 31) / 32;
  const size_t smem = (size_t)k * 4;
  auto go = [&](auto kern, int threads) -> int {
    if (smem > 48 * 1024) {
      const cudaError_t e = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
      if (e != cudaSuccess) return 10000 + (int)e;
    }
    kern<<<blocks, threads, smem, stream>>>(jobs, k);
    return ink2g_rc();
  };
  if (small_n) {
    ink2g_gemv_bf16_small_kernel<packed><<<blocks, 128, 0, stream>>>(jobs, k);
    return ink2g_rc();
  }
  switch (iters) {
    case 1: return go(ink2g_gemv_bf16_kernel<1, packed>, INK2G_GV_THREADS);
    case 2: return go(ink2g_gemv_bf16_kernel<2, packed>, INK2G_GV_THREADS);
    case 3: return go(ink2g_gemv_bf16_kernel<3, packed>, INK2G_GV_THREADS);
    case 4: return go(ink2g_gemv_bf16_kernel<4, packed>, INK2G_GV_THREADS);
    case 5: return go(ink2g_gemv_bf16_kernel<5, packed>, INK2G_GV_THREADS);
    case 6: return go(ink2g_gemv_bf16_kernel<6, packed>, INK2G_GV_THREADS);
    case 7: return go(ink2g_gemv_bf16_kernel<7, packed>, INK2G_GV_THREADS);
    case 8: return go(ink2g_gemv_bf16_kernel<8, packed>, INK2G_GV_THREADS);
    case 9: return go(ink2g_gemv_bf16_kernel<9, packed>, INK2G_GV_THREADS);
    case 10: return go(ink2g_gemv_bf16_kernel<10, packed>, INK2G_GV_THREADS);
    case 11: return go(ink2g_gemv_bf16_kernel<11, packed>, INK2G_GV_THREADS);
    case 12: return go(ink2g_gemv_bf16_kernel<12, packed>, INK2G_GV_THREADS);
    default: return -1;
  }
}

}  // namespace


// The native plain GEMM rounds a 16-element FMA chain to FP32, then adds groups
// in increasing K order. Independent groups can run in parallel without changing either order.
template <int Rows>
__global__ void ink2g_f16_matrix(const float *x, const uint16_t *weight, float *y,
                                 int rows, int n, int k) {
  extern __shared__ float partial[];
  const int output = blockIdx.x, first = blockIdx.y * Rows, groups = k / 16;
  const uint16_t *wrow = weight + (int64_t)output * k;
  for (int group = threadIdx.x; group < groups; group += blockDim.x) {
    const uint4 *wp = reinterpret_cast<const uint4 *>(wrow + group * 16);
    const uint4 lo = wp[0], hi = wp[1];
    const uint32_t words[8] = {lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
    float weights[16];
#pragma unroll
    for (int j=0; j<8; ++j) {
      weights[2*j] = __half2float(__ushort_as_half((unsigned short)words[j]));
      weights[2*j+1] = __half2float(__ushort_as_half((unsigned short)(words[j] >> 16)));
    }
#pragma unroll
    for (int r=0; r<Rows; ++r) {
      if (first+r<rows) {
        const float4 *input = reinterpret_cast<const float4 *>(x + (int64_t)(first+r)*k + group*16);
        float value=0.f;
#pragma unroll
        for (int j=0; j<4; ++j) {
          const float4 v=input[j];
          value=fmaf(v.x,weights[4*j],value); value=fmaf(v.y,weights[4*j+1],value);
          value=fmaf(v.z,weights[4*j+2],value); value=fmaf(v.w,weights[4*j+3],value);
        }
        partial[r*groups+group]=value;
      }
    }
  }
  __syncthreads();
  const int r=threadIdx.x;
  if (r<Rows && first+r<rows) {
    float total=0.f;
    for (int group=0; group<groups; ++group) total+=partial[r*groups+group];
    y[(int64_t)(first+r)*n + output]=total;
  }
}

#include "inkling2_q8_online.cuh"
#include "inkling2_q8_integer_score.cuh"

template <bool Batched, typename Cache>
void ink2g_launch_scores(const float* q, const float* rel, const float* table, const Cache* keys,
    int64_t cap, const int64_t* posd, int64_t pos0, int window, int extent, int masked,
    double* scratch, int64_t ld, int heads, int kv_heads, int dim, int rank, int rows,
    int64_t launch_keys, bool integer_scores, cudaStream_t stream) {
  if constexpr (std::is_same_v<Cache, Ink2gQ8Group>) {
    if (integer_scores && dim == 128 && heads == 48 && kv_heads == 8) {
      const int64_t oldest = window && pos0 >= window ? pos0 - window + 1 : 0;
      const int64_t span = posd ? launch_keys : pos0 - oldest + rows;
      const int64_t tiles = (span - 1) / 128 + 1;
      if (tiles <= INT32_MAX) {
        const dim3 grid((unsigned)tiles, kv_heads, (rows * 6 + 15) / 16);
        ink2g_attn_integer_scores_kernel<<<grid, 256, 0, stream>>>(q, rel, table, keys, cap, posd, pos0,
            window, extent, masked, scratch, ld, heads, kv_heads, rank, rows);
        return;
      }
    }
  }
  const dim3 grid((unsigned)((launch_keys - 1) / INK2G_SC_KEYS + 1), heads, rows);
  ink2g_attn_scores_kernel<Batched><<<grid, INK2G_SC_KEYS, 0, stream>>>(q, rel, table, keys,
      cap, posd, pos0, window, extent, masked, scratch, ld, heads, kv_heads, dim, rank);
}

static bool ink2g_value_chunk_valid(int chunk) {
  return chunk == 0 || chunk == 64 || chunk == 128 || chunk == 512 || chunk == 1024;
}

template <bool Batched = false, typename KeyGroup, typename ValueGroup>
int ink2g_attn_decode(const float* q, const float* rel, const float* table, const float* sink,
                      const KeyGroup* kc, const ValueGroup* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                      int window, int extent, int mask_beyond, float* out, int heads, int kv_heads, int dim,
                      int rank, double* scr, int64_t scr_ld, size_t scratch_words, int64_t launch_keys,
                      int value_chunk, void* stream, int rows = 1, bool integer_scores = false, bool split_value_signs = false) {
  if (!ink2g_value_chunk_valid(value_chunk)) return 45026;
  // A captured graph launches for the maximum capacity; only active segments read or write data.
  if (launch_keys < 1 || (launch_keys - 1) / INK2G_SC_KEYS >= INT32_MAX) return 45026;
  int segments = 0;
  size_t den_start = 0, partial_start = 0;
  const size_t queries = (size_t)heads * rows;
  if (value_chunk) {
    if (reinterpret_cast<uintptr_t>(scr) % alignof(double2) != 0) return 45026;
    if ((launch_keys - 1) / value_chunk >= INT32_MAX || (uint64_t)scr_ld > scratch_words / queries) return 45026;
    segments = (int)((launch_keys - 1) / value_chunk + 1);
    den_start = queries * (size_t)scr_ld;
    if (scratch_words - den_start < queries) return 45026;
    partial_start = den_start + queries;
    if (partial_start & 1) {
      if (partial_start == scratch_words) return 45026;
      ++partial_start;
    }
    if ((size_t)segments > (scratch_words - partial_start) / (2ULL * queries * dim)) return 45026;
  }
  ink2g_launch_scores<Batched>(q, rel, table, kc, cap, posd, pos0, window, extent, mask_beyond,
      scr, scr_ld, heads, kv_heads, dim, rank, rows, launch_keys, integer_scores, (cudaStream_t)stream);
  if (value_chunk) {
    if (int rc = ink2g_rc()) return rc;
    double* denominators = scr + den_start;
    double2* partials = reinterpret_cast<double2*>(scr + partial_start);
    ink2g_attn_normalize_kernel<Batched><<<dim3(1, heads, rows), 256, 0, (cudaStream_t)stream>>>(sink, posd, pos0, window, scr, scr_ld, denominators);
    if (int rc = ink2g_rc()) return rc;
    auto segments_for = [&](auto mode) {
      ink2g_attn_value_segments<Batched, decltype(mode)::value><<<dim3(segments, heads, rows), dim, 0, (cudaStream_t)stream>>>(
          scr, vc, cap, posd, pos0, window, scr_ld, heads, kv_heads, dim, value_chunk, partials);
    };
    if constexpr (std::is_same_v<ValueGroup, Ink2gQ8Group>) {
      if (split_value_signs) segments_for(std::true_type{});
      else segments_for(std::false_type{});
    } else {
      segments_for(std::false_type{});
    }
    if (int rc = ink2g_rc()) return rc;
    ink2g_attn_join_segments<Batched><<<dim3(1, heads, rows), dim, 0, (cudaStream_t)stream>>>(
        scr, vc, cap, posd, pos0, window, scr_ld, heads, kv_heads, dim, value_chunk, segments, partials, denominators, out);
    return ink2g_rc();
  }
  ink2g_attn_fold_kernel<Batched><<<dim3(1, heads, rows), 256, 0, (cudaStream_t)stream>>>(sink, vc, cap, posd, pos0, window, scr,
                                                                         scr_ld, out, heads, kv_heads, dim);
  return ink2g_rc();
}

template <class KeyGroup, class ValueGroup>
int ink2g_attn_quant_launch(const float* q, const float* rel, const float* table, const float* sink,
                            const KeyGroup* keys, const ValueGroup* values, int64_t cap, const int64_t* posd, int64_t pos0,
                            int window, int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, int64_t live, int value_chunk, void* stream, bool integer_scores, bool split_value_signs) {
  // Reuse the score buffer between batches of rows. Each fold keeps the float route's
  // reduction order and reads packed V directly, including when only one score row fits.
  size_t row_words = (size_t)heads * live;
  if (value_chunk) {
    const size_t segments = (size_t)((live - 1) / value_chunk + 1);
    if (scratch_words - row_words < (size_t)heads) return 45026;
    row_words += (size_t)heads;
    if ((row_words & 1) && row_words == scratch_words) return 45026;
    row_words += row_words & 1;
    const size_t segment_words = 2ULL * heads * dim;
    if (segments > (scratch_words - row_words) / segment_words) return 45026;
    row_words += segments * segment_words;
  }
  const int batch = (int)min((size_t)min(rows, 65535), scratch_words / row_words);
  for (int start = 0; start < rows; start += batch) {
    const int count = min(batch, rows - start);
    const int64_t last = posd ? live : min(live, pos0 + start + count);
    const int64_t head = (int64_t)start * heads;
    if (value_chunk) {
      int rc = ink2g_attn_decode<true>(q + head * dim, rel + head * rank, table, sink + head,
          keys, values, cap, posd, pos0 + start, window, extent, mask_beyond, out + head * dim,
          heads, kv_heads, dim, rank, scratch, live, scratch_words, last, value_chunk, stream, count, integer_scores, split_value_signs);
      if (rc) return rc;
      continue;
    }
    ink2g_launch_scores<true>(q + head * dim, rel + head * rank, table, keys,
        cap, posd, pos0 + start, window, extent, mask_beyond, scratch, live, heads, kv_heads, dim, rank,
        count, last, integer_scores, (cudaStream_t)stream);
    if (int rc = ink2g_rc()) return rc;
    ink2g_attn_fold_kernel<true><<<dim3(1, heads, count), 256, 0, (cudaStream_t)stream>>>(
        sink + head, values, cap, posd, pos0 + start, window, scratch, live, out + head * dim, heads, kv_heads, dim);
    if (int rc = ink2g_rc()) return rc;
  }
  return 0;
}

#include "inkling2_ragged_q8.cuh"

template <class Launch>
static int ink2g_with_cache_planes(int key_bits, int value_bits, int invalid, Launch launch) {
  if (key_bits == 4 && value_bits == 4) return launch((Ink2gQ4Group*)nullptr, (Ink2gQ4Group*)nullptr);
  if (key_bits == 4 && value_bits == 5) return launch((Ink2gQ4Group*)nullptr, (Ink2gQ5Group*)nullptr);
  if (key_bits == 5 && value_bits == 4) return launch((Ink2gQ5Group*)nullptr, (Ink2gQ4Group*)nullptr);
  if (key_bits == 8 && value_bits == 5) return launch((Ink2gQ8Group*)nullptr, (Ink2gQ5Group*)nullptr);
  if (key_bits == 8 && value_bits == 8) return launch((Ink2gQ8Group*)nullptr, (Ink2gQ8Group*)nullptr);
  return invalid;
}

template <int MAX_M>
__global__ void __launch_bounds__(256) ink2g_gemv_f32_kernel(
    const float* __restrict__ x, int64_t ldx, const float* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int m, int n, int k) {
  __shared__ float sh[MAX_M][8];
  const int row = blockIdx.x;
  if (row >= n) return;
  const int k4 = k >> 2;
  const float4* __restrict__ wr = reinterpret_cast<const float4*>(w + (int64_t)row * k);
  float acc[MAX_M];
#pragma unroll
  for (int r = 0; r < MAX_M; ++r) acc[r] = 0.0f;
  for (int i = threadIdx.x; i < k4; i += 256) {
    const float4 wv = __ldcs(wr + i);
#pragma unroll
    for (int r = 0; r < MAX_M; ++r) {
      if (r < m) {
        const float4 xv = reinterpret_cast<const float4*>(x + (int64_t)r * ldx)[i];
        acc[r] = fmaf(xv.x, wv.x, acc[r]);
        acc[r] = fmaf(xv.y, wv.y, acc[r]);
        acc[r] = fmaf(xv.z, wv.z, acc[r]);
        acc[r] = fmaf(xv.w, wv.w, acc[r]);
      }
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int r = 0; r < MAX_M; ++r) {
    if (r < m) {
      float v = acc[r];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
      if (lane == 0) sh[r][warp] = v;
    }
  }
  __syncthreads();
  if (warp == 0 && lane < m) {
    float total = 0.0f;
#pragma unroll
    for (int u = 0; u < 8; ++u) total += sh[lane][u];
    y[(int64_t)lane * ldy + row] = total;
  }
}

template <int rows>
__global__ void __launch_bounds__(128) ink2g_bf16_shared_rows_small_kernel(
    const float* x, const uint8_t* w, const Ink2gBf16Block* table, float* y, int m, int n, int k) {
  __shared__ float wsum[rows][4];
  const int col = blockIdx.x;
  if (col >= n) return;
  const int groups = k >> 4;
  float acc[rows];
#pragma unroll
  for (int r = 0; r < rows; ++r) acc[r] = 0.f;
  for (int g = threadIdx.x; g < groups; g += 128) {
    const int64_t pos = int64_t(col) * k + 16 * g;
    uint4 a, b;
    if (table) {
      ink2g_block_load16(w, table, pos, a, b);
    } else {
      const auto* wr = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w) + pos);
      a = __ldcs(wr);
      b = __ldcs(wr + 1);
    }
    const uint32_t words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int r = 0; r < rows; ++r) {
      if (r < m) {
        float part = acc[r];
        const float4* xr = reinterpret_cast<const float4*>(x + int64_t(r) * k + 16 * g);
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
          const float4 v = __ldg(xr + chunk);
          const uint32_t lo = words[2 * chunk], hi = words[2 * chunk + 1];
          part = fmaf(v.x, __uint_as_float(lo << 16), part);
          part = fmaf(v.y, __uint_as_float(lo & 0xffff0000u), part);
          part = fmaf(v.z, __uint_as_float(hi << 16), part);
          part = fmaf(v.w, __uint_as_float(hi & 0xffff0000u), part);
        }
        acc[r] = part;
      }
    }
  }
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int r = 0; r < rows; ++r) {
    float sum = acc[r];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
    if (lane == 0) wsum[r][warp] = sum;
  }
  __syncthreads();
  if (threadIdx.x < m) {
    const int r = threadIdx.x;
    y[int64_t(r) * n + col] = wsum[r][0] + wsum[r][1] + wsum[r][2] + wsum[r][3];
  }
}


// ---- Tensor-core prefill attention over Q8 KV (FlashAttention-2 style) ---------------------------
// Block: 64 query rows x one query head, 4 warps (16 rows each). Keys/values are dequantized from
// Ink2gQ8Group into f16 shared tiles; S = Q K^T and O += P V run on mma.m16n8k16 with f32 accumulation.
// Same function as ink2g_attn_kernel: score = q.k/sqrt(d) + rel.table[d] (d < extent; masked or zero
// beyond), causal and windowed keys, a per-query sink logit in the denominator only.
#define FA_BR 64
#define FA_BC 64
#define FA_D 128
#define FA_LD (FA_D + 8)

__device__ __forceinline__ void fa_mma(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t fa_pack(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ void fa_load_q8_tile(__half (*dst)[FA_LD], const Ink2gQ8Group* plane, int64_t cap,
                                                int64_t j0, int64_t jlo, int64_t jhi, int kvh) {
  // 64 keys x 4 groups of 32 channels; 128 threads x 2 groups.
  for (int i = threadIdx.x; i < FA_BC * 4; i += blockDim.x) {
    const int key = i >> 2, grp = i & 3;
    const int64_t j = j0 + key;
    __half* row = &dst[key][grp * 32];
    if (j < jlo || j > jhi) {
#pragma unroll
      for (int c = 0; c < 32; c += 2) *reinterpret_cast<__half2*>(row + c) = __floats2half2_rn(0.f, 0.f);
      continue;
    }
    const Ink2gQ8Group& g = plane[(j % cap) * 32 + kvh * 4 + grp];
    const float sc = __half2float(g.scale);
    const uint16_t* codes = reinterpret_cast<const uint16_t*>(g.codes);
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      const uint16_t two = codes[c];
      const float a = (float)(int8_t)(two & 0xff) * sc, b = (float)(int8_t)(two >> 8) * sc;
      *reinterpret_cast<__half2*>(row + 2 * c) = __floats2half2_rn(a, b);
    }
  }
}

__global__ void __launch_bounds__(128) ink2g_fa_q8_prefill(
    const float* __restrict__ q, const float* __restrict__ rel, const float* __restrict__ table,
    const float* __restrict__ sink, const Ink2gQ8Group* __restrict__ keys, const Ink2gQ8Group* __restrict__ values,
    int64_t cap, int64_t pos0, int window, int extent, int mask_beyond, float* __restrict__ out,
    int rows, int heads, int kv_heads, int rank) {
#if defined(MEMRA_ADA_MMA)  // static shared memory past sm_89's 48 KB: fail closed (Inkling 2 is not an Ada route)
  __trap();
#else
  __shared__ __align__(16) __half Qs[FA_BR][FA_LD];
  __shared__ __align__(16) __half Ks[FA_BC][FA_LD];
  __shared__ __align__(16) __half Vs[FA_BC][FA_LD];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int h = blockIdx.y, kvh = h / (heads / kv_heads);
  const int r0 = blockIdx.x * FA_BR;
  const float scale = rsqrtf((float)FA_D);
  // Q tile, pre-scaled.
  for (int i = tid; i < FA_BR * FA_D / 4; i += blockDim.x) {
    const int r = (i * 4) / FA_D, c = (i * 4) % FA_D;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (r0 + r < rows) v = *reinterpret_cast<const float4*>(q + ((int64_t)(r0 + r) * heads + h) * FA_D + c);
    *reinterpret_cast<__half2*>(&Qs[r][c]) = __floats2half2_rn(v.x * scale, v.y * scale);
    *reinterpret_cast<__half2*>(&Qs[r][c + 2]) = __floats2half2_rn(v.z * scale, v.w * scale);
  }
  const int g = lane >> 2, t = lane & 3;
  const int wr = warp * 16;  // warp's first row in the tile
  // Two rows per lane: wr+g and wr+g+8.
  int64_t pos[2];
  float m[2], l[2], rl[2][16];
  bool live[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r = r0 + wr + g + 8 * i;
    live[i] = r < rows;
    pos[i] = pos0 + (live[i] ? r : 0);
    m[i] = live[i] ? sink[(int64_t)r * heads + h] : 0.f;
    l[i] = 1.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) rl[i][k] = (live[i] && k < rank) ? rel[((int64_t)r * heads + h) * rank + k] : 0.f;
  }
  float o[FA_D / 8][4];
#pragma unroll
  for (int n = 0; n < FA_D / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
  const int last_row = min(rows, r0 + FA_BR) - 1;
  const int64_t pmin = pos0 + r0, pmax = pos0 + last_row;
  const int64_t jlo = window ? max((int64_t)0, pmin - window + 1) : 0;
  __syncthreads();
  // Q fragments for this warp: 8 k16 steps x 4 regs.
  uint32_t qa[FA_D / 16][4];
#pragma unroll
  for (int ks = 0; ks < FA_D / 16; ++ks) {
    const __half* p = &Qs[wr + (lane % 16)][ks * 16 + (lane / 16) * 8];
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(qa[ks][0]), "=r"(qa[ks][1]), "=r"(qa[ks][2]), "=r"(qa[ks][3]) : "r"(addr));
  }
  for (int64_t j0 = (jlo / FA_BC) * FA_BC; j0 <= pmax; j0 += FA_BC) {
    __syncthreads();
    fa_load_q8_tile(Ks, keys, cap, j0, jlo, pmax, kvh);
    fa_load_q8_tile(Vs, values, cap, j0, jlo, pmax, kvh);
    __syncthreads();
    float s[FA_BC / 8][4];
#pragma unroll
    for (int n = 0; n < FA_BC / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.f;
#pragma unroll
    for (int ks = 0; ks < FA_D / 16; ++ks) {
#pragma unroll
      for (int n = 0; n < FA_BC / 8; n += 2) {
        // B = K^T: rows of Ks are keys; ldmatrix x4 gives two n8 tiles.
        uint32_t b[4];
        const __half* p = &Ks[n * 8 + (lane & 7) + ((lane >> 4) << 3)][ks * 16 + ((lane >> 3) & 1) * 8];
        const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
        fa_mma(s[n], qa[ks], b[0], b[1]);
        fa_mma(s[n + 1], qa[ks], b[2], b[3]);
      }
    }
    // Bias, masks, online softmax.
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float mx = m[i];
#pragma unroll
      for (int n = 0; n < FA_BC / 8; ++n) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int64_t j = j0 + n * 8 + 2 * t + e;
          const int64_t d = pos[i] - j;
          float v = s[n][2 * i + e];
          if (!live[i] || d < 0 || (window && d >= window) || j < 0) v = -INFINITY;
          else if (d < extent) {
            float b = 0.f;
#pragma unroll
            for (int k = 0; k < 16; ++k) if (k < rank) b = fmaf(rl[i][k], __ldg(&table[(int64_t)k * extent + d]), b);
            v += b;
          } else if (mask_beyond) v = -INFINITY;
          s[n][2 * i + e] = v;
          mx = fmaxf(mx, v);
        }
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
      const float corr = __expf(m[i] - mx);
      float sum = 0.f;
#pragma unroll
      for (int n = 0; n < FA_BC / 8; ++n) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float p = __expf(s[n][2 * i + e] - mx);
          s[n][2 * i + e] = p;
          sum += p;
        }
      }
      sum += __shfl_xor_sync(0xffffffff, sum, 1);
      sum += __shfl_xor_sync(0xffffffff, sum, 2);
      l[i] = l[i] * corr + sum;
      m[i] = mx;
#pragma unroll
      for (int n = 0; n < FA_D / 8; ++n) { o[n][2 * i] *= corr; o[n][2 * i + 1] *= corr; }
    }
    // O += P V. P (16 x 64) from accumulators: k16 step kk uses s[2kk], s[2kk+1].
#pragma unroll
    for (int kk = 0; kk < FA_BC / 16; ++kk) {
      uint32_t pa[4];
      pa[0] = fa_pack(s[2 * kk][0], s[2 * kk][1]);
      pa[1] = fa_pack(s[2 * kk][2], s[2 * kk][3]);
      pa[2] = fa_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]);
      pa[3] = fa_pack(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
      for (int n = 0; n < FA_D / 8; n += 2) {
        // B = V[key][dim] (k = key). ldmatrix.trans x4: two n8 (dim) tiles for this k16.
        uint32_t b[4];
        const __half* p = &Vs[kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3)][n * 8 + ((lane >> 4) << 3)];
        const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(p));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr));
        fa_mma(o[n], pa, b[0], b[1]);
        fa_mma(o[n + 1], pa, b[2], b[3]);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (!live[i]) continue;
    const int r = r0 + wr + g + 8 * i;
    const float inv = 1.f / l[i];
    float* dst = out + ((int64_t)r * heads + h) * FA_D;
#pragma unroll
    for (int n = 0; n < FA_D / 8; ++n)
      *reinterpret_cast<float2*>(dst + n * 8 + 2 * t) = make_float2(o[n][2 * i] * inv, o[n][2 * i + 1] * inv);
  }
#endif
}


// ---- Split-K flash decoding over Q8 KV (one query row, full-attention layers) -----------------------
// Block: one KV head x one key split. The G query heads that share the KV head reuse each dequantized
// K/V tile from shared memory. Partials (max, mass, value sums) merge in ink2g_fd_q8_combine with
// the sink logit. Same function as the reference decode attention (f32 accumulation).
#define FD_T 128
#define FD_MAXG 8
__global__ void __launch_bounds__(256) ink2g_fd_q8_partial(
    const float* __restrict__ q, const float* __restrict__ rel, const float* __restrict__ table,
    const Ink2gQ8Group* __restrict__ keys, const Ink2gQ8Group* __restrict__ values, int64_t cap,
    const int64_t* __restrict__ posd, int64_t pos0,
    int extent, int mask_beyond, int heads, int kv_heads, int rank, int64_t per_split, float* __restrict__ part) {
#if defined(MEMRA_ADA_MMA)  // static shared memory past sm_89's 48 KB: fail closed (Inkling 2 is not an Ada route)
  __trap();
#else
  const int G = heads / kv_heads;
  const int kvh = blockIdx.y, split = blockIdx.x, tid = threadIdx.x;
  const int64_t pos = posd ? *posd : pos0;
  const int64_t nkeys = pos + 1;
  const int64_t j0 = (int64_t)split * per_split, j1 = min(nkeys, j0 + per_split);
  if (j0 >= j1) {
    float* empty = part + ((int64_t)split * kv_heads + kvh) * G * 130;
    if (tid < G) { empty[tid * 130] = -INFINITY; empty[tid * 130 + 1] = 0.f; }
    return;
  }
  __shared__ float qs[FD_MAXG][128];
  __shared__ float relh[FD_MAXG][16];
  __shared__ float ks[FD_T][129];
  __shared__ float sc[FD_MAXG][FD_T];
  __shared__ float mrow[FD_MAXG], lrow[FD_MAXG], corr[FD_MAXG];
  const float scale = rsqrtf(128.f);
  for (int i = tid; i < G * 128; i += blockDim.x) qs[i / 128][i % 128] = q[(int64_t)(kvh * G + i / 128) * 128 + i % 128] * scale;
  for (int i = tid; i < G * 16; i += blockDim.x) relh[i / 16][i % 16] = (i % 16) < rank ? rel[(int64_t)(kvh * G + i / 16) * rank + i % 16] : 0.f;
  if (tid < FD_MAXG) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  // Each thread owns up to 3 (head, dim) accumulators of G*128 outputs.
  float acc[3] = {0.f, 0.f, 0.f};
  __syncthreads();
  for (int64_t t0 = j0; t0 < j1; t0 += FD_T) {
    const int nt = (int)min((int64_t)FD_T, j1 - t0);
    // K tile: FD_T keys x 4 groups, dequant to f32.
    for (int i = tid; i < FD_T * 4; i += blockDim.x) {
      const int key = i >> 2, grp = i & 3;
      float* row = &ks[key][grp * 32];
      if (key < nt) {
        const Ink2gQ8Group& gk = keys[((t0 + key) % cap) * 32 + kvh * 4 + grp];
        const float s = __half2float(gk.scale);
#pragma unroll
        for (int c = 0; c < 32; ++c) row[c] = s * gk.codes[c];
      }
    }
    __syncthreads();
    // Scores: thread -> one key x half of the heads; each K value feeds several heads.
    {
      const int key = tid & (FD_T - 1), half = tid >> 7, hn = (G + 1) / 2, h0 = half * hn, h1 = min(G, h0 + hn);
      if (key < nt && h0 < h1) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int c = 0; c < 128; ++c) {
          const float kv = ks[key][c];
#pragma unroll
          for (int j = 0; j < 4; ++j) if (h0 + j < h1) s[j] = fmaf(qs[h0 + j][c], kv, s[j]);
        }
        const int64_t d = pos - (t0 + key);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (h0 + j >= h1) break;
          float v = s[j];
          if (d < extent) {
            float b = 0.f;
            for (int r = 0; r < rank; ++r) b = fmaf(relh[h0 + j][r], __ldg(&table[(int64_t)r * extent + d]), b);
            v += b;
          } else if (mask_beyond) v = -INFINITY;
          sc[h0 + j][key] = v;
        }
      }
    }
    __syncthreads();
    // Per-head tile max and rescale (one warp per head).
    const int warp = tid >> 5, lane = tid & 31;
    if (warp < G) {
      float mx = -INFINITY;
      for (int k = lane; k < nt; k += 32) mx = fmaxf(mx, sc[warp][k]);
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
      const float mnew = fmaxf(mrow[warp], mx);
      float sum = 0.f;
      for (int k = lane; k < nt; k += 32) { const float p = mnew == -INFINITY ? 0.f : __expf(sc[warp][k] - mnew); sc[warp][k] = p; sum += p; }
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
      if (lane == 0) {
        const float c = mrow[warp] == -INFINITY ? 0.f : __expf(mrow[warp] - mnew);
        corr[warp] = c; lrow[warp] = lrow[warp] * c + sum; mrow[warp] = mnew;
      }
    }
    __syncthreads();
    // V tile into the same buffer.
    for (int i = tid; i < FD_T * 4; i += blockDim.x) {
      const int key = i >> 2, grp = i & 3;
      float* row = &ks[key][grp * 32];
      if (key < nt) {
        const Ink2gQ8Group& gv = values[((t0 + key) % cap) * 32 + kvh * 4 + grp];
        const float s = __half2float(gv.scale);
#pragma unroll
        for (int c = 0; c < 32; ++c) row[c] = s * gv.codes[c];
      }
    }
    __syncthreads();
    {
      // tid -> channel c and heads h = tid/128 + 2a; one V load feeds up to four heads.
      const int c = tid & 127, hb = tid >> 7;
      float v0 = acc[0] * (hb < G ? corr[hb] : 0.f), v1 = acc[1] * (hb + 2 < G ? corr[hb + 2] : 0.f),
            v2 = acc[2] * (hb + 4 < G ? corr[hb + 4] : 0.f);
      for (int k = 0; k < nt; ++k) {
        const float x = ks[k][c];
        if (hb < G) v0 = fmaf(sc[hb][k], x, v0);
        if (hb + 2 < G) v1 = fmaf(sc[hb + 2][k], x, v1);
        if (hb + 4 < G) v2 = fmaf(sc[hb + 4][k], x, v2);
      }
      acc[0] = v0; acc[1] = v1; acc[2] = v2;
    }
    __syncthreads();
  }
  // part layout: [split][kvh][G] x (m, l, 128 values)
  float* base = part + ((int64_t)split * kv_heads + kvh) * G * 130;
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const int h = (tid >> 7) + 2 * a;
    if (h < G) base[h * 130 + 2 + (tid & 127)] = acc[a];
  }
  if (tid < G) { base[tid * 130] = mrow[tid]; base[tid * 130 + 1] = lrow[tid]; }
#endif
}

__global__ void ink2g_fd_q8_combine(const float* __restrict__ part, const float* __restrict__ sink, int splits,
                                    int heads, int kv_heads, float* __restrict__ out) {
  const int h = blockIdx.x, c = threadIdx.x, G = heads / kv_heads, kvh = h / G, g = h % G;
  float m = sink[h];
  for (int s = 0; s < splits; ++s) m = fmaxf(m, part[((int64_t)s * kv_heads + kvh) * G * 130 + g * 130]);
  float l = __expf(sink[h] - m), v = 0.f;
  for (int s = 0; s < splits; ++s) {
    const float* p = part + ((int64_t)s * kv_heads + kvh) * G * 130 + g * 130;
    if (p[0] == -INFINITY) continue;
    const float w = __expf(p[0] - m);
    l += w * p[1];
    v += w * p[2 + c];
  }
  out[(int64_t)h * 128 + c] = v / l;
}

// Variant with raw Q8 tiles in shared memory (codes + scales, ~17 KB per tile): several blocks per SM.
__global__ void __launch_bounds__(256) ink2g_fd_q8_partial_raw(
    const float* __restrict__ q, const float* __restrict__ rel, const float* __restrict__ table,
    const Ink2gQ8Group* __restrict__ keys, const Ink2gQ8Group* __restrict__ values, int64_t cap,
    const int64_t* __restrict__ posd, int64_t pos0,
    int extent, int mask_beyond, int heads, int kv_heads, int rank, int64_t per_split, float* __restrict__ part,
    int window = 0) {
  const int G = heads / kv_heads;
  const int kvh = blockIdx.y, split = blockIdx.x, tid = threadIdx.x;
  const int64_t pos = posd ? *posd : pos0;
  const int64_t nkeys = pos + 1;
  const int64_t jlo = window ? max((int64_t)0, pos - window + 1) : 0;
  const int64_t j0 = jlo + (int64_t)split * per_split, j1 = min(nkeys, j0 + per_split);
  float* base = part + ((int64_t)split * kv_heads + kvh) * G * 130;
  if (j0 >= j1) {
    if (tid < G) { base[tid * 130] = -INFINITY; base[tid * 130 + 1] = 0.f; }
    return;
  }
  __shared__ float qs[FD_MAXG][128];
  __shared__ float relh[FD_MAXG][16];
  __shared__ __align__(16) int8_t codes[FD_T][128 + 16];
  __shared__ float scl[FD_T][4];
  __shared__ float sc[FD_MAXG][FD_T];
  __shared__ float mrow[FD_MAXG], lrow[FD_MAXG], corr[FD_MAXG];
  const float scale = rsqrtf(128.f);
  for (int i = tid; i < G * 128; i += blockDim.x) qs[i / 128][i % 128] = q[(int64_t)(kvh * G + i / 128) * 128 + i % 128] * scale;
  for (int i = tid; i < G * 16; i += blockDim.x) relh[i / 16][i % 16] = (i % 16) < rank ? rel[(int64_t)(kvh * G + i / 16) * rank + i % 16] : 0.f;
  if (tid < FD_MAXG) { mrow[tid] = -INFINITY; lrow[tid] = 0.f; }
  float acc[3] = {0.f, 0.f, 0.f};
  auto load_tile = [&](const Ink2gQ8Group* plane, int64_t t0, int nt) {
    // 128 keys x 4 groups x 17 u16 words; each thread copies whole groups (u16 loads, 2-byte aligned).
    for (int i = tid; i < FD_T * 4; i += blockDim.x) {
      const int key = i >> 2, grp = i & 3;
      if (key >= nt) continue;
      const uint16_t* src = reinterpret_cast<const uint16_t*>(&plane[((t0 + key) % cap) * 32 + kvh * 4 + grp]);
      scl[key][grp] = __half2float(__ushort_as_half(src[0]));
      uint16_t* dst = reinterpret_cast<uint16_t*>(&codes[key][grp * 32]);
#pragma unroll
      for (int c = 0; c < 16; ++c) dst[c] = src[1 + c];
    }
  };
  __syncthreads();
  for (int64_t t0 = j0; t0 < j1; t0 += FD_T) {
    const int nt = (int)min((int64_t)FD_T, j1 - t0);
    load_tile(keys, t0, nt);
    __syncthreads();
    {
      const int key = tid & (FD_T - 1), half = tid >> 7, hn = (G + 1) / 2, h0 = half * hn, h1 = min(G, h0 + hn);
      if (key < nt && h0 < h1) {
        float s[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          float p[4] = {0.f, 0.f, 0.f, 0.f};
          const int* cw = reinterpret_cast<const int*>(&codes[key][g * 32]);
#pragma unroll
          for (int w = 0; w < 8; ++w) {
            const int four = cw[w];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
              const float kv = (float)(int8_t)(four >> (8 * b));
              const int c = g * 32 + w * 4 + b;
#pragma unroll
              for (int j = 0; j < 4; ++j) if (h0 + j < h1) p[j] = fmaf(qs[h0 + j][c], kv, p[j]);
            }
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) s[j] = fmaf(scl[key][g], p[j], s[j]);
        }
        const int64_t d = pos - (t0 + key);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if (h0 + j >= h1) break;
          float v = s[j];
          if (d < extent) {
            float b = 0.f;
            for (int r = 0; r < rank; ++r) b = fmaf(relh[h0 + j][r], __ldg(&table[(int64_t)r * extent + d]), b);
            v += b;
          } else if (mask_beyond) v = -INFINITY;
          sc[h0 + j][key] = v;
        }
      }
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    if (warp < G) {
      float mx = -INFINITY;
      for (int k = lane; k < nt; k += 32) mx = fmaxf(mx, sc[warp][k]);
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, o));
      const float mnew = fmaxf(mrow[warp], mx);
      float sum = 0.f;
      for (int k = lane; k < nt; k += 32) { const float p = mnew == -INFINITY ? 0.f : __expf(sc[warp][k] - mnew); sc[warp][k] = p; sum += p; }
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
      if (lane == 0) {
        const float c = mrow[warp] == -INFINITY ? 0.f : __expf(mrow[warp] - mnew);
        corr[warp] = c; lrow[warp] = lrow[warp] * c + sum; mrow[warp] = mnew;
      }
    }
    __syncthreads();
    load_tile(values, t0, nt);
    __syncthreads();
    {
      const int c = tid & 127, hb = tid >> 7, g = c >> 5;
      float v0 = acc[0] * (hb < G ? corr[hb] : 0.f), v1 = acc[1] * (hb + 2 < G ? corr[hb + 2] : 0.f),
            v2 = acc[2] * (hb + 4 < G ? corr[hb + 4] : 0.f);
      for (int k = 0; k < nt; ++k) {
        const float x = scl[k][g] * (float)codes[k][c];
        if (hb < G) v0 = fmaf(sc[hb][k], x, v0);
        if (hb + 2 < G) v1 = fmaf(sc[hb + 2][k], x, v1);
        if (hb + 4 < G) v2 = fmaf(sc[hb + 4][k], x, v2);
      }
      acc[0] = v0; acc[1] = v1; acc[2] = v2;
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const int h = (tid >> 7) + 2 * a;
    if (h < G) base[h * 130 + 2 + (tid & 127)] = acc[a];
  }
  if (tid < G) { base[tid * 130] = mrow[tid]; base[tid * 130 + 1] = lrow[tid]; }
}

static int ink2g_fd_decode_enabled() {
  static int on = -1;
  if (on < 0) { const char* v = getenv("MEMRA_INKLING_FD_DECODE"); on = v && v[0] == '1'; }
  return on;
}

static int ink2g_fa_prefill_enabled() {
  static int on = -1;
  if (on < 0) {
    const char* v = getenv("MEMRA_INKLING_FA_PREFILL");
    on = v && v[0] == '1';
  }
  return on;
}

extern "C" {

int memra_ink2g_f16_matrix(const float* x, const uint16_t* weight, float* y, int rows, int n, int k,
                           void* stream) {
  if (!x || !weight || !y || rows <= 0 || rows > 65535 || n <= 0 ||
      k < 16 || k > 32768 || (k % 16) != 0) return 45001;
  const size_t group_bytes = size_t(k / 16) * sizeof(float);
  if (rows < 8) {
    ink2g_f16_matrix<1><<<dim3(n, rows), 256, group_bytes, (cudaStream_t)stream>>>(x, weight, y, rows, n, k);
  } else {
    ink2g_f16_matrix<2><<<dim3(n, (rows + 1) / 2), 256, 2 * group_bytes, (cudaStream_t)stream>>>(
        x, weight, y, rows, n, k);
  }
  return ink2g_rc();
}

int memra_ink2g_tile_words() { return INK2G_TILE_WORDS; }

// fmt: INK2G_W_*. w / scales point at expert 0; wstride / sstride are the bytes of one expert.
// amax [experts] and denom are NVFP4's. tiles (nullable): ntiles records for the stacked formats.
// single != 0: the call holds one input row (m == 1) or every tile holds one pair; it runs the
// decode GEMV. The caller states it because the tile records live on the device.
int memra_ink2g_bf16_shared_rows_layout(const float* x, const void* weight, const void* blocks, float* y, int m, int n, int k, int layout, void* stream);

int memra_ink2g_gemm(const void* x, int64_t ldx, const void* w, const void* scales, int64_t wstride, int64_t sstride,
                     const float* amax, float denom, int fmt, int round_bf16, const uint32_t* tiles, int ntiles,
                     int xdiv, int single, void* y, int64_t ldy, int m, int n, int k, void* stream) {
  if (single && !tiles && m != 1) return 45006;
  if (!x || !w || !y || n <= 0 || k <= 0 || fmt < 0 || fmt > 3) return 45001;
  if (fmt == INK2G_W_NVFP4 && ((k % 16) != 0 || !scales || !amax || !(denom > 0.0f))) return 45002;
  if (fmt == INK2G_W_MXFP8 && ((k % 32) != 0 || !scales)) return 45003;
  if (tiles ? (ntiles <= 0 || xdiv <= 0) : m <= 0) return 45004;
  if (!tiles && fmt == 3 && !round_bf16 && m >= 1 && m <= 8 && (k & 3) == 0 && (ldx & 3) == 0 &&
      ((uintptr_t)x & 15) == 0 && ((uintptr_t)w & 15) == 0) {
    if (m == 1) {
      ink2g_gemv_f32_kernel<1><<<n, 256, 0, (cudaStream_t)stream>>>(
          (const float*)x, ldx, (const float*)w, (float*)y, ldy, m, n, k);
    } else if (m <= 4) {
      ink2g_gemv_f32_kernel<4><<<n, 256, 0, (cudaStream_t)stream>>>(
          (const float*)x, ldx, (const float*)w, (float*)y, ldy, m, n, k);
    } else {
      ink2g_gemv_f32_kernel<8><<<n, 256, 0, (cudaStream_t)stream>>>(
          (const float*)x, ldx, (const float*)w, (float*)y, ldy, m, n, k);
    }
    return ink2g_rc();
  }
  if (single && !tiles && fmt == INK2G_W_BF16 && !round_bf16 && ldx >= k) {
    // one BF16 input row: the bandwidth GEMV (the same bits, see the kernel)
    const float* xs[1] = {(const float*)x};
    const void* ws[1] = {w};
    float* ys[1] = {(float*)y};
    const int ns[1] = {n};
    const int rc = ink2g_gemv_jobs(xs, ws, ys, ns, 1, k, (cudaStream_t)stream);
    if (rc != -1) return rc;
  }
  if (single && k <= INK2G_GEMV_MAX_K) {
    // one input row a tile: the decode GEMV (the same bits, see the kernel)
    const dim3 grid((n + 255) / 256, tiles ? ntiles : 1);
    if (grid.y > 65535) return 45005;
    ink2g_gemv_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const float*)x, ldx, (const uint8_t*)w, (const uint8_t*)scales, wstride, sstride, amax, denom, fmt,
        round_bf16, tiles, xdiv, (float*)y, ldy, n, k);
    return ink2g_rc();
  }
  if (!tiles && fmt == INK2G_W_BF16 && !round_bf16 && m >= 2 && m <= 8 && ldx == k && ldy == n &&
      k >= 16 && k <= INK2G_GV_WIDE_MAX_K && (k % 16) == 0) {
    return memra_ink2g_bf16_shared_rows_layout((const float*)x, w, nullptr, (float*)y, m, n, k, 0, stream);
  }
  if (!tiles && fmt == INK2G_W_BF16 && !round_bf16 && (k % 16) == 0 && (ldx % 4) == 0 && ((uintptr_t)x & 15) == 0 &&
      ((uintptr_t)w & 15) == 0 && (m + INK2G_SG_BM - 1) / INK2G_SG_BM <= 65535) {
    // the prefill GEMM over BF16 weights (the same bits, see the kernel)
    const dim3 g((n + INK2G_SG_BN - 1) / INK2G_SG_BN, (m + INK2G_SG_BM - 1) / INK2G_SG_BM);
    ink2g_sgemm_bf16_kernel<false><<<g, 256, 0, (cudaStream_t)stream>>>((const float*)x, ldx, (const uint16_t*)w, (float*)y,
                                                                 ldy, m, n, k, nullptr);
    return ink2g_rc();
  }
  const dim3 block(16, 16);
  const dim3 grid((n + TILE_N - 1) / TILE_N, tiles ? ntiles : (m + TILE_M - 1) / TILE_M);
  if (grid.y > 65535) return 45005;
  ink2g_gemm_kernel<<<grid, block, 0, (cudaStream_t)stream>>>(
      (const float*)x, ldx, (const uint8_t*)w, (const uint8_t*)scales, wstride, sstride, amax, denom, fmt,
      round_bf16, tiles, xdiv, (float*)y, ldy, m, n, k);
  return ink2g_rc();
}

// Several BF16 decode GEMVs (one input row each, the same input width k) in one launch: job j is
// y[j][0..n[j]) = W[j] x[j]. Bits equal memra_ink2g_gemm's for each job alone.
int memra_ink2g_gemv_jobs(const float* const* xs, const void* const* ws, float* const* ys, const int* ns, int count,
                          int k, void* stream) {
  if (!xs || !ws || !ys || !ns) return 45041;
  const int rc = ink2g_gemv_jobs(xs, ws, ys, ns, count, k, (cudaStream_t)stream);
  return rc == -1 ? 45042 : rc;
}

// Exact BF16 stored in blocks, including mixed flat/encoded jobs at decode.
int memra_ink2g_bf16_block_jobs(const float* const* xs, const void* const* ws, const void* const* tables,
                               float* const* ys, const int* ns, int count, int k, void* stream) {
  if (!xs || !ws || !tables || !ys || !ns) return 45041;
  int rc = ink2g_gemv_jobs<true>(xs, ws, ys, ns, count, k, (cudaStream_t)stream, tables);
  return rc == -1 ? 45042 : rc;
}

int memra_ink2g_grouped_bf16_jobs(const float* const* xs, const void* const* ws, const void* const* tables,
                                  float* const* ys, const int* ns, int count, int m, int k, int shared_rows, void* stream) {
  if (!xs || !ws || !tables || !ys || !ns || count < 1 || count > INK2G_JOBS ||
      m < 2 || m > 8 || k <= 0 || k % 16) return 45001;
  if ((shared_rows != 0 && shared_rows != 1) || (shared_rows && k > INK2G_GV_WIDE_MAX_K)) return 45001;
  const int columns_per_block = shared_rows ? 8 : INK2G_SG_BN;
  Ink2gBlockJobs jobs{};
  jobs.count = count;
  for (int j = 0; j < count; ++j) {
    if (!xs[j] || !ws[j] || (!shared_rows && !tables[j]) || !ys[j] || ns[j] <= 0 || (uintptr_t)xs[j] % 16) return 45001;
    jobs.x[j] = xs[j];
    jobs.w[j] = static_cast<const uint16_t*>(ws[j]);
    jobs.blocks[j] = static_cast<const Ink2gBf16Block*>(tables[j]);
    jobs.y[j] = ys[j];
    jobs.n[j] = ns[j];
    const int blocks = (ns[j] - 1) / columns_per_block + 1;
    if (jobs.first[j] > INT_MAX - blocks) return 45001;
    jobs.first[j + 1] = jobs.first[j] + blocks;
  }
  const int grid = jobs.first[count];
  if (!shared_rows) {
    ink2g_grouped_bf16_tiles_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(jobs, m, k);
  } else if (m <= 2) {
    ink2g_grouped_shared_rows_kernel<2><<<grid, 256, 0, (cudaStream_t)stream>>>(jobs, m, k);
  } else if (m <= 4) {
    ink2g_grouped_shared_rows_kernel<4><<<grid, 256, 0, (cudaStream_t)stream>>>(jobs, m, k);
  } else {
    ink2g_grouped_shared_rows_kernel<8><<<grid, 256, 0, (cudaStream_t)stream>>>(jobs, m, k);
  }
  return ink2g_rc();
}

int memra_ink2g_grouped_bf16_tiles(const float* const* xs, const void* const* ws, const void* const* tables,
                                  float* const* ys, const int* ns, int count, int m, int k, void* stream) {
  return memra_ink2g_grouped_bf16_jobs(xs, ws, tables, ys, ns, count, m, k, 0, stream);
}

int memra_ink2g_bf16_block_matrix(const float* x, const void* w, const void* table, float* y,
                                 int m, int n, int k, void* stream) {
  if (!x || !w || !table || !y || m <= 0 || n <= 0 || k <= 0 || (k % 16) != 0) return 45001;
  if (m == 1 && k <= INK2G_GV_MAX_K) {
    return memra_ink2g_bf16_block_jobs(&x, &w, &table, &y, &n, 1, k, stream);
  }
  if (m == 1 && k <= INK2G_GV_WIDE_MAX_K) {
    int rc = ink2g_gemv_jobs<true>(&x, &w, &y, &n, 1, k, (cudaStream_t)stream, &table);
    if (rc != -1) return rc;
  }
  if ((uintptr_t)x % 16 != 0 || (m - 1) / INK2G_SG_BM >= 65535) return 45005;
  const dim3 grid((n - 1) / INK2G_SG_BN + 1, (m - 1) / INK2G_SG_BM + 1);
  ink2g_sgemm_bf16_kernel<true><<<grid, 256, 0, (cudaStream_t)stream>>>(x, k, (const uint16_t*)w, y, n, m, n, k,
                                                                       (const Ink2gBf16Block*)table);
  return ink2g_rc();
}

int memra_ink2g_bf16_shared_rows_layout(const float* x, const void* weight, const void* blocks,
                                 float* y, int m, int n, int k, int layout, void* stream) {
  if (!x || !weight || !y || m < 2 || m > 8 || n <= 0 ||
      (layout < 0 || layout > 4) || k < 16 || k > INK2G_GV_WIDE_MAX_K || k % 16) return 45001;
  if (n <= 1024 && layout == 0) {
    if (m <= 2) ink2g_bf16_shared_rows_small_kernel<2><<<n, 128, 0, (cudaStream_t)stream>>>(x, (const uint8_t*)weight, (const Ink2gBf16Block*)blocks, y, m, n, k);
    else if (m <= 4) ink2g_bf16_shared_rows_small_kernel<4><<<n, 128, 0, (cudaStream_t)stream>>>(x, (const uint8_t*)weight, (const Ink2gBf16Block*)blocks, y, m, n, k);
    else ink2g_bf16_shared_rows_small_kernel<8><<<n, 128, 0, (cudaStream_t)stream>>>(x, (const uint8_t*)weight, (const Ink2gBf16Block*)blocks, y, m, n, k);
    return ink2g_rc();
  }
  const int grid = (n - 1) / 8 + 1;
  auto launch = [&](auto kernel) {
    kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(x, (const uint8_t*)weight,
                                                   (const Ink2gBf16Block*)blocks, y, m, n, k);
    return ink2g_rc();
  };
  auto select_rows = [&](auto mode, auto paired) {
    if (m <= 2) return launch(ink2g_bf16_shared_rows_kernel<2, decltype(mode)::value, decltype(paired)::value>);
    if (m <= 4) return launch(ink2g_bf16_shared_rows_kernel<4, decltype(mode)::value, decltype(paired)::value>);
    return launch(ink2g_bf16_shared_rows_kernel<8, decltype(mode)::value, decltype(paired)::value>);
  };
  if (layout == 4) return select_rows(std::integral_constant<int, 2>{}, std::true_type{});
  if (layout == 3) return select_rows(std::integral_constant<int, 0>{}, std::true_type{});
  if (layout == 2) return select_rows(std::integral_constant<int, 2>{}, std::false_type{});
  if (layout == 1) return select_rows(std::integral_constant<int, 1>{}, std::false_type{});
  return select_rows(std::integral_constant<int, 0>{}, std::false_type{});
}

int memra_ink2g_bf16_shared_rows(const float* x, const void* weight, const void* blocks,
                                 float* y, int m, int n, int k, void* stream) {
  return memra_ink2g_bf16_shared_rows_layout(x, weight, blocks, y, m, n, k, 0, stream);
}

// The #1397 tile GEMM over BF16 weights, rows 0..m: the gate's oracle for the prefill GEMM's bits.
int memra_ink2g_gemm_tile_v0(const void* x, int64_t ldx, const void* w, void* y, int64_t ldy, int m, int n, int k,
                             void* stream) {
  if (!x || !w || !y || m <= 0 || n <= 0 || k <= 0) return 45045;
  const dim3 block(16, 16);
  const dim3 grid((n + TILE_N - 1) / TILE_N, (m + TILE_M - 1) / TILE_M);
  ink2g_gemm_kernel<<<grid, block, 0, (cudaStream_t)stream>>>((const float*)x, ldx, (const uint8_t*)w, nullptr, 0, 0,
                                                              nullptr, 1.0f, INK2G_W_BF16, 0, nullptr, 1, (float*)y,
                                                              ldy, m, n, k);
  return ink2g_rc();
}

int memra_ink2g_embed(const void* table, const uint32_t* ids, const float* norm_w, double eps, float* out, int R,
                      int H, void* stream) {
  if (!table || !ids || !norm_w || !out || R <= 0 || H <= 0) return 45011;
  ink2g_embed_kernel<false><<<R, 256, 0, (cudaStream_t)stream>>>((const uint16_t*)table, ids, norm_w, eps, out, H, nullptr);
  return ink2g_rc();
}

int memra_ink2g_bf16_block_embed(const void* table, const void* blocks, const uint32_t* ids, const float* norm_w,
                                double eps, float* out, int rows, int hidden, void* stream) {
  if (!blocks) return memra_ink2g_embed(table, ids, norm_w, eps, out, rows, hidden, stream);
  if (!table || !ids || !norm_w || !out || rows <= 0 || hidden <= 0) return 45011;
  ink2g_embed_kernel<true><<<rows, 256, 0, (cudaStream_t)stream>>>((const uint16_t*)table, ids, norm_w, eps, out,
                                                                hidden, (const Ink2gBf16Block*)blocks);
  return ink2g_rc();
}

int memra_ink2g_norm(const float* x, const float* norm_w, double eps, float* y, int R, int H, void* stream) {
  if (!x || !norm_w || !y || R <= 0 || H <= 0) return 45012;
  ink2g_norm_kernel<<<R, 256, 0, (cudaStream_t)stream>>>(x, norm_w, eps, y, H);
  return ink2g_rc();
}

// scratch: at least R * nq * ns * 2 doubles.
int memra_ink2g_mix(const float* const* states, int ns, const float* queries, int nq, double eps, float* out,
                    int64_t out_stride, int R, int H, double* scratch, int64_t scratch_len, void* stream) {
  if (!states || ns <= 0 || ns > INK2G_MAX_STATES || !queries || nq <= 0 || !out || R <= 0 || H <= 0) return 45013;
  if (!scratch || (int64_t)R * nq * ns * 2 > scratch_len || nq > 65535 || R > 65535) return 45043;
  Ink2gStates st;
  for (int s = 0; s < INK2G_MAX_STATES; s++) st.p[s] = s < ns ? states[s] : nullptr;
  ink2g_mix_dot_kernel<<<dim3(ns, nq, R), 256, 0, (cudaStream_t)stream>>>(st, ns, queries, nq, eps, scratch, H);
  ink2g_mix_out_kernel<<<dim3((H + 127) / 128, nq, R), 128, 0, (cudaStream_t)stream>>>(st, ns, nq, scratch, out,
                                                                                    out_stride, H);
  return ink2g_rc();
}

// The #1397 form of the mix (one block per row): the gate's oracle for the split form's bits.
int memra_ink2g_mix_v0(const float* const* states, int ns, const float* queries, int nq, double eps, float* out,
                       int64_t out_stride, int R, int H, void* stream) {
  if (!states || ns <= 0 || ns > INK2G_MAX_STATES || !queries || nq <= 0 || !out || R <= 0 || H <= 0) return 45013;
  Ink2gStates st;
  for (int s = 0; s < INK2G_MAX_STATES; s++) st.p[s] = s < ns ? states[s] : nullptr;
  ink2g_mix_kernel<<<R, 256, 0, (cudaStream_t)stream>>>(st, ns, queries, nq, eps, out, out_stride, H);
  return ink2g_rc();
}

// scratch: at least R * rank doubles. out may be x.
int memra_ink2g_controller(const float* x, const float* msg, const void* down, const void* forget, const void* gain,
                           double eps, float* out, int R, int H, int rank, double* scratch, int64_t scratch_len,
                           void* stream) {
  if (!x || !msg || !down || !forget || !gain || !out || R <= 0 || H <= 0 || rank <= 0 || rank > 128) return 45014;
  if (!scratch || (int64_t)R * rank > scratch_len || R > 65535) return 45044;
  ink2g_ctrl_down_kernel<<<dim3(rank, R), 256, 0, (cudaStream_t)stream>>>(x, msg, (const uint16_t*)down, eps, scratch,
                                                                         H, rank);
  ink2g_ctrl_up_kernel<<<dim3((H + 63) / 64, R), 64, 0, (cudaStream_t)stream>>>(
      x, msg, (const uint16_t*)forget, (const uint16_t*)gain, scratch, out, H, rank);
  return ink2g_rc();
}

// The #1397 form of the controller (one block per row): the gate's oracle for the split form's bits.
int memra_ink2g_controller_v0(const float* x, const float* msg, const void* down, const void* forget, const void* gain,
                              double eps, float* out, int R, int H, int rank, void* stream) {
  if (!x || !msg || !down || !forget || !gain || !out || R <= 0 || H <= 0 || rank <= 0 || rank > 128) return 45014;
  ink2g_controller_kernel<<<R, 256, 0, (cudaStream_t)stream>>>(
      x, msg, (const uint16_t*)down, (const uint16_t*)forget, (const uint16_t*)gain, eps, out, H, rank);
  return ink2g_rc();
}

// posd (nullable): the device copy of pos0, read by the kernel (a graph replays one step at every
// position); pos0 must still be the call's position.
int memra_ink2g_heads(int mode, const float* x, const float* scale, double thr, double eps, const int64_t* posd,
                      int64_t pos0, int log_floor, double alpha, float* dst, int64_t cap, int R, int heads,
                      int width, void* stream) {
  if ((mode != 0 && mode != 1) || !x || !dst || R <= 0 || heads <= 0 || width <= 0 || width > 256) return 45015;
  if (heads > 65535) return 45016;
  const int threads = ((width + 31) / 32) * 32;
  ink2g_heads_kernel<<<dim3(R, heads), threads, 0, (cudaStream_t)stream>>>(mode, x, scale, thr, eps, posd, pos0,
                                                                         log_floor, alpha, dst, cap, heads, width);
  return ink2g_rc();
}

// state_in: the history before the call; state_out (nullable): the history after it, a different
// buffer, so a call that fails later leaves the caller's committed history untouched. A null
// state_out drops the history (the gate's red arm).
int memra_ink2g_conv_tiled(int mode, const float* x, const float* state_in, float* state_out, const float* taps,
                          const float* dyn, int groups, const float* add, float* out, int R, int C, int K,
                          float* prefix, int row_tile, void* stream) {
  if ((mode != 0 && mode != 1) || !x || !state_in || !taps || !out || R <= 0 || C <= 0) return 45017;
  if (state_out == state_in) return 45041;
  if (K < 2 || K > INK2G_MAX_KERNEL) return 45018;
  if (mode == 1 && (!dyn || groups <= 0 || C % groups != 0)) return 45019;
  if (x == out) return 45020;
  if (row_tile < 0) return 45018;
  const int blocks = 1 + (C - 1) / 256;
  if (row_tile > 0 && row_tile < R) {
    const int tiles = 1 + (R - 1) / row_tile;
    if (tiles <= 65535) {
      dim3 grid(blocks, tiles);
      if (prefix)
        ink2g_conv_kernel<true, true><<<grid, 256, 0, (cudaStream_t)stream>>>(
            mode, x, state_in, state_out, taps, dyn, groups, add, out, R, C, K, prefix, row_tile);
      else
        ink2g_conv_kernel<false, true><<<grid, 256, 0, (cudaStream_t)stream>>>(
            mode, x, state_in, state_out, taps, dyn, groups, add, out, R, C, K, nullptr, row_tile);
      return ink2g_rc();
    }
  }
  if (prefix)
    ink2g_conv_kernel<true, false><<<blocks, 256, 0, (cudaStream_t)stream>>>(
        mode, x, state_in, state_out, taps, dyn, groups, add, out, R, C, K, prefix, 0);
  else
    ink2g_conv_kernel<false, false><<<blocks, 256, 0, (cudaStream_t)stream>>>(
        mode, x, state_in, state_out, taps, dyn, groups, add, out, R, C, K, nullptr, 0);
  return ink2g_rc();
}

int memra_ink2g_conv_prefix(int mode, const float* x, const float* state_in, float* state_out, const float* taps,
                           const float* dyn, int groups, const float* add, float* out, int R, int C, int K,
                           float* prefix, void* stream) {
  return memra_ink2g_conv_tiled(mode, x, state_in, state_out, taps, dyn, groups, add, out, R, C, K, prefix, 0, stream);
}

int memra_ink2g_conv(int mode, const float* x, const float* state_in, float* state_out, const float* taps,
                     const float* dyn, int groups, const float* add, float* out, int R, int C, int K, void* stream) {
  return memra_ink2g_conv_prefix(mode, x, state_in, state_out, taps, dyn, groups, add, out, R, C, K, nullptr, stream);
}
// posd (nullable): the device copy of pos0. scr (nullable): f64 scratch [heads][scr_ld] with scr_ld at
// least the keys a row attends (the window, or the context); with it a call of one row runs the split
// form (the same bits).
int memra_ink2g_attn_planned(const float* q, const float* rel, const float* table, const float* sink, const float* kc,
                     const float* vc, int64_t cap, const int64_t* posd, int64_t pos0, int window, int extent,
                     int mask_beyond, float* out, int R, int heads, int kv_heads, int dim, int rank, double* scr,
                     int64_t scr_ld, int cache_short_prefill, int value_chunk, size_t scratch_words, int stripe_prefill, void* stream) {
  if (!q || !rel || !table || !sink || !kc || !vc || !out) return 45021;
  if (R <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads != 0 || dim <= 0 || dim > 256 || rank <= 0)
    return 45022;
  if (extent <= 0 || extent > INK2G_MAX_EXTENT || heads > 65535) return 45023;
  if (pos0 < 0 || pos0 > INT64_MAX - R) return 45024;
  const int64_t last = pos0 + R - 1;
  // every key a row of this call reads is still in the cache: the ring holds the window of its
  // oldest row and the rows of the call
  const int64_t prior = window > 0 ? (posd ? (int64_t)window - 1 : min(pos0, (int64_t)window - 1)) : pos0;
  if (cap < R || prior > cap - R) return 45024;
  if (R == 1 && scr) {
    const int64_t most = window > 0 ? (int64_t)window : cap;
    if (scr_ld < most || dim > 256) return 45025;
    const int64_t launch_keys = value_chunk && !posd ? min(most, pos0 + 1) : most;
    return ink2g_attn_decode(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent, mask_beyond,
                             out, heads, kv_heads, dim, rank, scr, scr_ld, scratch_words, launch_keys, value_chunk, stream);
  }
  // The 16-row experiment measured this geometry at full attention and at the 1K sliding window.
  // Each row owns only its live scores until the ordered fold finishes on this stream.
  const int64_t live_keys = window > 0 ? min((int64_t)window, last + 1) : last + 1;
  if (stripe_prefill && !posd && scr && R == 16 && heads == 48 && kv_heads == 8 && dim == 128 &&
      rank == 16 && extent == 1024 && (window == 0 || window == 1024) && live_keys >= 1024) {
    if ((uint64_t)live_keys > scratch_words / ((size_t)heads * R) ||
        (live_keys - 1) / INK2G_SC_KEYS >= INT32_MAX) return 45026;
    const unsigned tiles = (unsigned)((live_keys - 1) / INK2G_SC_KEYS + 1);
    ink2g_attn_scores_kernel<true><<<dim3(tiles, heads, R), INK2G_SC_KEYS, 0, (cudaStream_t)stream>>>(
        q, rel, table, kc, cap, nullptr, pos0, window, extent, mask_beyond, scr, live_keys, heads, kv_heads, dim, rank);
    if (int rc = ink2g_rc()) return rc;
    ink2g_attn_fold_kernel<true><<<dim3(1, heads, R), 256, 0, (cudaStream_t)stream>>>(
        sink, vc, cap, nullptr, pos0, window, scr, live_keys, out, heads, kv_heads, dim);
    return ink2g_rc();
  }
  if (cache_short_prefill && R > 1 && (last < INK2G_ATTN_TILE || (window > 0 && window <= INK2G_ATTN_TILE))) {
    ink2g_attn_kernel<true><<<dim3(R, heads), 256, 0, (cudaStream_t)stream>>>(
        q, rel, table, sink, kc, vc, cap, pos0, window, extent, mask_beyond, out, heads, kv_heads, dim, rank);
  } else {
    ink2g_attn_kernel<false><<<dim3(R, heads), 256, 0, (cudaStream_t)stream>>>(
        q, rel, table, sink, kc, vc, cap, pos0, window, extent, mask_beyond, out, heads, kv_heads, dim, rank);
  }
  return ink2g_rc();
}

int memra_ink2g_pack_kv_planes(const float* key, const float* value, void* keys, void* values, int64_t ring, int64_t pos0,
                             const int64_t* posd, int rows, int width, int key_bits, int value_bits, void* stream) {
  if (!key || !value || !keys || !values || rows <= 0 || width <= 0 || width % 32 || pos0 < 0 ||
      (posd && rows != 1) || ring < 0 || (ring && rows > ring)) return 45028;
  return ink2g_with_cache_planes(key_bits, value_bits, 45028, [&](auto* kt, auto* vt) {
    ink2g_pack_full_kv<<<dim3(width / 32, rows, 2), 32, 0, (cudaStream_t)stream>>>(
        key, value, static_cast<decltype(kt)>(keys), static_cast<decltype(vt)>(values), ring, pos0, posd, width / 32);
    return ink2g_rc();
  });
}

int memra_ink2g_pack_quant_kv(const float* key, const float* value, void* keys, void* values, int64_t ring, int64_t pos0,
                             const int64_t* posd, int rows, int width, int bits, void* stream) {
  return memra_ink2g_pack_kv_planes(key, value, keys, values, ring, pos0, posd, rows, width, bits, bits, stream);
}

int memra_ink2g_attn_kv_planes_scheduled(const float* q, const float* rel, const float* table, const float* sink,
                            const void* kc, const void* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                            int window, int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, int key_bits, int value_bits, int value_chunk, int online_q8, int integer_scores, int split_value_signs, int compact_heads, void* stream) {
  if (!q || !rel || !table || !sink || !kc || !vc || !out || !scratch || rows <= 0 || heads <= 0 ||
      kv_heads <= 0 || heads % kv_heads || dim <= 0 || dim > 256 || ((int64_t)kv_heads * dim) % 32 || extent <= 0 ||
      extent > INK2G_MAX_EXTENT || rank <= 0 || pos0 < 0 || cap < rows || pos0 > INT64_MAX - rows ||
      (posd && rows != 1) || window < 0) return 45029;
  if (!ink2g_value_chunk_valid(value_chunk) || heads > 65535) return 45026;
  const int64_t prior = window ? (posd ? (int64_t)window - 1 : min(pos0, (int64_t)window - 1)) : pos0;
  if (ink2g_fd_decode_enabled() && rows == 1 && dim == 128 && key_bits == 8 && value_bits == 8 &&
      heads % kv_heads == 0 && heads / kv_heads <= 6 && rank <= 16 && extent <= INK2G_MAX_EXTENT) {
    const int G = heads / kv_heads;
    // A graph replays at any position: full layers size by capacity, windows by their width.
    const int64_t span = window ? min((int64_t)window, cap) : cap;
    int64_t splits = window ? max((int64_t)1, (span + FD_T - 1) / FD_T)
                            : min((int64_t)256, max((int64_t)1, (span + 1023) / 1024));
    const int64_t room = (int64_t)(scratch_words * 2 / ((size_t)kv_heads * G * 130));
    if (room >= 1) {
      splits = min(splits, room);
      const int64_t per = ((span + splits - 1) / splits + FD_T - 1) / FD_T * FD_T;
      splits = (span + per - 1) / per;
      float* part = reinterpret_cast<float*>(scratch);
      ink2g_fd_q8_partial_raw<<<dim3((unsigned)splits, kv_heads), 256, 0, (cudaStream_t)stream>>>(q, rel, table,
          static_cast<const Ink2gQ8Group*>(kc), static_cast<const Ink2gQ8Group*>(vc), cap, posd, pos0, extent,
          mask_beyond, heads, kv_heads, rank, per, part, window);
      if (int rc = ink2g_rc()) return rc;
      ink2g_fd_q8_combine<<<heads, 128, 0, (cudaStream_t)stream>>>(part, sink, (int)splits, heads, kv_heads, out);
      return ink2g_rc();
    }
  }
  if (ink2g_fa_prefill_enabled() && !posd && rows >= 16 && dim == FA_D && key_bits == 8 && value_bits == 8 &&
      rank <= 16 && extent <= INK2G_MAX_EXTENT && prior <= cap - rows) {
    const dim3 grid((rows + FA_BR - 1) / FA_BR, heads);
    ink2g_fa_q8_prefill<<<grid, 128, 0, (cudaStream_t)stream>>>(q, rel, table, sink,
        static_cast<const Ink2gQ8Group*>(kc), static_cast<const Ink2gQ8Group*>(vc), cap, pos0, window, extent,
        mask_beyond, out, rows, heads, kv_heads, rank);
    return ink2g_rc();
  }
  if (prior > cap - rows) return 45029;
  const int64_t bound = window ? window : cap;
  const int64_t live = posd ? bound : min(bound, pos0 + rows);
  if ((uint64_t)live > scratch_words / (size_t)heads || (live - 1) / INK2G_SC_KEYS >= INT32_MAX) return 45029;
  if (online_q8 && key_bits == 8 && value_bits == 8 && !window && live >= INK2G_ONLINE_KEYS) {
    auto online = [&](auto width) {
      return ink2g_q8_online<decltype(width)::value>(q, rel, table, sink, kc, vc, posd, pos0,
          extent, mask_beyond, out, rows, heads, kv_heads, rank, scratch, scratch_words, live, (cudaStream_t)stream);
    };
    if (dim == 16) return online(std::integral_constant<int, 16>{});
    if (dim == 32) return online(std::integral_constant<int, 32>{});
    if (dim == 64) return online(std::integral_constant<int, 64>{});
    if (dim == 128) return online(std::integral_constant<int, 128>{});
  }
  return ink2g_with_cache_planes(key_bits, value_bits, 45029, [&](auto* kt, auto* vt) {
    using KeyGroup = std::remove_pointer_t<decltype(kt)>;
    using ValueGroup = std::remove_pointer_t<decltype(vt)>;
    const auto* keys = static_cast<const KeyGroup*>(kc);
    const auto* values = static_cast<const ValueGroup*>(vc);
    if (rows == 1 && value_chunk) {
      return ink2g_attn_decode(q, rel, table, sink, keys, values,
          cap, posd, pos0, window, extent, mask_beyond, out, heads, kv_heads, dim, rank, scratch, live,
          scratch_words, live, value_chunk, stream, 1, integer_scores, split_value_signs);
    }
    // Long packed prefill can share the decode allocation across row stripes. The
    // small decode-only modes and short attention retain the ordered batched fold.
    const int prefill_chunk = value_chunk >= 512 && !window && live >= 4096 ? value_chunk : 0;
    if (compact_heads && !integer_scores && !prefill_chunk && !posd) {
      const int width = ink2g_score_passes::compact_width(rows, heads, live, scratch_words);
      if (width) {
        const int64_t total = (int64_t)rows * heads;
        for (int64_t start = 0; start < total; start += width) {
          const int count = (int)min((int64_t)width, total - start);
          const int64_t first_row = start / heads;
          const int first_head = (int)(start % heads);
          const int64_t base = first_row * heads;
          const int64_t last = min(live, pos0 + 1 + (start + count - 1) / heads);
          ink2g_attn_scores_kernel<true, KeyGroup, true><<<dim3((last - 1) / INK2G_SC_KEYS + 1, count),
              INK2G_SC_KEYS, 0, (cudaStream_t)stream>>>(q + base * dim, rel + base * rank, table,
              keys, cap, nullptr, pos0 + first_row, window, extent, mask_beyond,
              scratch, live, heads, kv_heads, dim, rank, first_head);
          if (int rc = ink2g_rc()) return rc;
          ink2g_attn_fold_kernel<true, ValueGroup, true><<<dim3(1, count), 256, 0, (cudaStream_t)stream>>>(
              sink + base, values, cap, nullptr, pos0 + first_row, window,
              scratch, live, out + base * dim, heads, kv_heads, dim, first_head);
          if (int rc = ink2g_rc()) return rc;
        }
        return 0;
      }
    }
    return ink2g_attn_quant_launch(q, rel, table, sink, keys, values,
        cap, posd, pos0, window, extent, mask_beyond, out, rows, heads, kv_heads, dim, rank, scratch, scratch_words, live, prefill_chunk, stream, integer_scores, split_value_signs);
  });
}

int memra_ink2g_attn_quant_kv_scheduled(const float* q, const float* rel, const float* table, const float* sink,
                            const void* kc, const void* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                            int window, int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, int bits, int value_chunk, int online_q8, int integer_scores, int split_value_signs, int compact_heads, void* stream) {
  return memra_ink2g_attn_kv_planes_scheduled(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent,
      mask_beyond, out, rows, heads, kv_heads, dim, rank, scratch, scratch_words, bits, bits, value_chunk,
      online_q8, integer_scores, split_value_signs, compact_heads, stream);
}

int memra_ink2g_attn_quant_kv_features(const float* q, const float* rel, const float* table, const float* sink,
                            const void* kc, const void* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                            int window, int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, int bits, int value_chunk, int online_q8,
                            int integer_scores, int split_value_signs, void* stream) {
  return memra_ink2g_attn_quant_kv_scheduled(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent,
      mask_beyond, out, rows, heads, kv_heads, dim, rank, scratch, scratch_words, bits, value_chunk, online_q8,
      integer_scores, split_value_signs, 0, stream);
}

int memra_ink2g_attn_quant_kv_options(const float* q, const float* rel, const float* table, const float* sink,
                            const void* kc, const void* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                            int window, int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, int bits, int value_chunk, int online_q8, int integer_scores, void* stream) {
  return memra_ink2g_attn_quant_kv_features(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent,
      mask_beyond, out, rows, heads, kv_heads, dim, rank, scratch, scratch_words, bits, value_chunk, online_q8, integer_scores, 0, stream);
}

int memra_ink2g_attn_quant_kv_mode(const float* q, const float* rel, const float* table, const float* sink,
                            const void* kc, const void* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                            int window, int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, int bits, int value_chunk, int online_q8, void* stream) {
  return memra_ink2g_attn_quant_kv_options(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent,
      mask_beyond, out, rows, heads, kv_heads, dim, rank, scratch, scratch_words, bits, value_chunk, online_q8, 0, stream);
}

int memra_ink2g_attn_quant_kv_planned(const float* q, const float* rel, const float* table, const float* sink,
                            const void* kc, const void* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                            int window, int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, int bits, int value_chunk, void* stream) {
  return memra_ink2g_attn_quant_kv_mode(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent,
      mask_beyond, out, rows, heads, kv_heads, dim, rank, scratch, scratch_words, bits, value_chunk, 0, stream);
}

int memra_ink2g_attn_quant_kv(const float* q, const float* rel, const float* table, const float* sink,
                            const void* kc, const void* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                            int window, int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, int bits, void* stream) {
  return memra_ink2g_attn_quant_kv_planned(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent,
      mask_beyond, out, rows, heads, kv_heads, dim, rank, scratch, scratch_words, bits, 0, stream);
}

int memra_ink2g_pack_full_kv(const float* key, const float* value, void* keys, void* values, int64_t pos0,
                             const int64_t* posd, int rows, int width, void* stream) {
  return memra_ink2g_pack_quant_kv(key, value, keys, values, 0, pos0, posd, rows, width, 4, stream);
}

int memra_ink2g_attn_q4_full(const float* q, const float* rel, const float* table, const float* sink,
                            const void* kc, const void* vc, int64_t cap, const int64_t* posd, int64_t pos0,
                            int extent, int mask_beyond, float* out, int rows, int heads, int kv_heads, int dim,
                            int rank, double* scratch, size_t scratch_words, void* stream) {
  return memra_ink2g_attn_quant_kv(q, rel, table, sink, kc, vc, cap, posd, pos0, 0, extent, mask_beyond, out,
                                  rows, heads, kv_heads, dim, rank, scratch, scratch_words, 4, stream);
}

int memra_ink2g_attn_workspace(const float* q, const float* rel, const float* table, const float* sink, const float* kc,
                     const float* vc, int64_t cap, const int64_t* posd, int64_t pos0, int window, int extent,
                     int mask_beyond, float* out, int R, int heads, int kv_heads, int dim, int rank, double* scr,
                     int64_t scr_ld, int cache_short_prefill, int value_chunk, size_t scratch_words, void* stream) {
  return memra_ink2g_attn_planned(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent, mask_beyond, out,
      R, heads, kv_heads, dim, rank, scr, scr_ld, cache_short_prefill, value_chunk, scratch_words, 0, stream);
}

int memra_ink2g_attn_ex(const float* q, const float* rel, const float* table, const float* sink, const float* kc,
                     const float* vc, int64_t cap, const int64_t* posd, int64_t pos0, int window, int extent,
                     int mask_beyond, float* out, int R, int heads, int kv_heads, int dim, int rank, double* scr,
                     int64_t scr_ld, int cache_short_prefill, void* stream) {
  return memra_ink2g_attn_workspace(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent, mask_beyond, out,
                                    R, heads, kv_heads, dim, rank, scr, scr_ld, cache_short_prefill, 0, 0, stream);
}

int memra_ink2g_attn(const float* q, const float* rel, const float* table, const float* sink, const float* kc,
                     const float* vc, int64_t cap, const int64_t* posd, int64_t pos0, int window, int extent,
                     int mask_beyond, float* out, int R, int heads, int kv_heads, int dim, int rank, double* scr,
                     int64_t scr_ld, void* stream) {
  return memra_ink2g_attn_ex(q, rel, table, sink, kc, vc, cap, posd, pos0, window, extent, mask_beyond, out,
                             R, heads, kv_heads, dim, rank, scr, scr_ld, 0, stream);
}

int memra_ink2g_gate(float* y, const float* g, int64_t n, void* stream) {
  if (!y || !g || n <= 0) return 45031;
  ink2g_gate_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(y, g, n);
  return ink2g_rc();
}

int memra_ink2g_route_ex(const float* logits, const float* bias, double scale, int top_k, int tie_high, uint32_t* ids,
                      float* wts, float* margin, int R, int E, int shortlist, void* stream) {
  if (!logits || !ids || !wts || R <= 0 || E <= 0 || E > 1024 || top_k <= 0 || top_k > 64 || top_k > E)
    return 45032;
  if (E == 384 && top_k == 8) {
    ink2g_shortlist::inkling_router_topk<128><<<R, 128, 0, (cudaStream_t)stream>>>(
        logits, bias, scale, top_k, tie_high, ids, wts, margin, E);
    return ink2g_rc();
  }
  ink2g_route_kernel<<<R, 128, 0, (cudaStream_t)stream>>>(logits, bias, scale, top_k, tie_high, ids, wts, margin,
                                                        E);
  return ink2g_rc();
}

int memra_ink2g_route(const float* logits, const float* bias, double scale, int top_k, int tie_high, uint32_t* ids,
                      float* wts, float* margin, int R, int E, void* stream) {
  return memra_ink2g_route_ex(logits, bias, scale, top_k, tie_high, ids, wts, margin, R, E, 0, stream);
}

int memra_ink2g_swiglu(const float* gu, const float* wts, double gate_cap, double up_cap, float* act, int P, int F,
                       void* stream) {
  if (!gu || !act || P <= 0 || F <= 0) return 45033;
  const int64_t n = (int64_t)P * F;
  ink2g_swiglu_kernel<><<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(gu, wts, gate_cap, up_cap, act,
                                                                                    n, F);
  return ink2g_rc();
}

int memra_ink2g_swiglu_mapped(const float* gu, const float* wts, double gate_cap, double up_cap, float* act,
                              int P, int F, void* stream, const uint32_t* pairs) {
  if (!gu || !pairs || !act || P <= 0 || F <= 0) return 45033;
  const int64_t n = (int64_t)P * F;
  ink2g_swiglu_kernel<true><<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
      gu, wts, gate_cap, up_cap, act, n, F, pairs);
  return ink2g_rc();
}

int memra_ink2g_sum(const float* dn, const float* wts, float* out, int R, int top_k, int H, void* stream) {
  if (!dn || !out || R <= 0 || top_k <= 0 || H <= 0) return 45034;
  const int64_t n = (int64_t)R * H;
  ink2g_sum_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(dn, wts, out, n, top_k, H);
  return ink2g_rc();
}

int memra_ink2g_sum_indexed(const float* dn, const float* wts, float* out, const uint32_t* records,
                            int rows, int top, int H, void* stream) {
  if (!dn || !out || !records || rows <= 0 || rows > 65535 || top <= 0 || H <= 0) return 45034;
  ink2g_sum_indexed_kernel<<<dim3(((unsigned)H + 255) / 256, rows), 256, 0, (cudaStream_t)stream>>>(
      dn, wts, out, records, top, H);
  return ink2g_rc();
}

// wts (nullable): the routing weight applied after the down projection, a red arm of the gate; the
// declared program folds it into SiTU before the down quantization.
int memra_ink2g_sum_bf16(const void* dn, const float* wts, float* out, int R, int top_k, int H, void* stream) {
  if (!dn || !out || R <= 0 || top_k <= 0 || H <= 0) return 45035;
  const int64_t n = (int64_t)R * H;
  ink2g_sum_bf16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const uint16_t*)dn, wts, out,
                                                                                      n, top_k, H);
  return ink2g_rc();
}

// rows source rows of H, each written rep times (rep 1: a plain convert).
int memra_ink2g_to_bf16(const float* x, void* y, int rows, int H, int rep, void* stream) {
  if (!x || !y || rows <= 0 || H <= 0 || rep <= 0) return 45036;
  const int64_t n = (int64_t)rows * rep * H;
  ink2g_to_bf16_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, (uint16_t*)y, n, H, rep);
  return ink2g_rc();
}

// softcap (cap > 0) in place, then the argmax of each row (best nullable).
int memra_ink2g_head(float* logits, double cap, uint32_t* best, int R, int n, void* stream) {
  if (!logits || R <= 0 || n <= 0) return 45037;
  const int64_t total = (int64_t)R * n;
  if (cap > 0.0)
    ink2g_softcap_kernel<<<(unsigned)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(logits, cap, total);
  if (best) ink2g_argmax_kernel<<<R, 1024, 0, (cudaStream_t)stream>>>(logits, best, n);
  return ink2g_rc();
}

int memra_ink2g_tiles(const uint32_t* ids, uint32_t* tiles, int pairs, void* stream) {
  if (!ids || !tiles || pairs <= 0) return 45038;
  ink2g_tiles_kernel<<<(pairs + 63) / 64, 64, 0, (cudaStream_t)stream>>>(ids, tiles, pairs);
  return ink2g_rc();
}

int memra_ink2g_groups(const uint32_t* ids, uint32_t* groups, int pairs, void* stream) {
  if (!ids || !groups || pairs <= 0) return 45039;
  ink2g_groups_kernel<<<(pairs + 63) / 64, 64, 0, (cudaStream_t)stream>>>(ids, groups, pairs);
  return ink2g_rc();
}

int memra_ink2g_copy(void* dst, const void* src, int64_t bytes, void* stream) {
  if (!dst || !src || bytes <= 0) return 45040;
  const cudaError_t e = cudaMemcpyAsync(dst, src, (size_t)bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream);
  return e == cudaSuccess ? 0 : 10000 + (int)e;
}

}  // extern "C"
