// memra engine Stage-1 kernels: correctness-first, all f32, no tensor cores.
#include <cuda_fp16.h>
#include <cuda_bf16.h>
// Math matches llama.cpp ggml CUDA ops node-for-node (norm.cu, rope.cu).
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

// PDL entry hook (SOTA item 2, 2026-07-13). Under a plain launch this is a documented
// no-op (grid dependencies are complete before any block starts). Under a PROGRAMMATIC
// graph edge (the MEMRA_PDL post-capture rewrite) it orders this kernel's global reads
// after the producer kernel's writes while still letting the grid launch overlap the
// producer's drain (~120ns/kernel on sm_120, pdl_probe). sm_90+ only, keyed on the arch
// alone like memra_pdl_chain.cuh: portable 90a launches these PDL too and keeps the wait.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define MEMRA_PDL_ENTRY() cudaGridDependencySynchronize()
#else
#define MEMRA_PDL_ENTRY()
#endif

// ---- PARALLEL argmax (2-pass, multi-CTA). RANK1 LEVER: a single-CTA argmax scanned the full
// 248320-vocab logits with ONE 256-thread block on ONE SM — memory-starved, ~426us/token. This pair
// fans the scan across NB blocks so HBM is saturated, then a 1-block final reduce picks the winner.
// BIT-IDENTICAL to host `argmax` (forward.rs `v>bv`): strictly-greater takes the new value, ties
// keep the SMALLEST index. Pass 1 -> (part_v[NB], part_i[NB]); pass 2 reduces those NB partials
// into token_out[0]. Both passes are plain launches (graph-capturable).
//
// Greedy-token softmax probability, pass 1: partial sums of exp(logit - max) where max =
// logits[tok] (tok = the argmax token, already on device). p(tok) = 1 / sum. Feeds the
// spec-decode p-min confidence gate (stop drafting when the head is unsure — the mechanism
// behind the serve script's --spec-draft-p-min): one extra ~1-4MB logits read per draft token.
// A tok at or past n_vocab (the argmax's no-candidate id) reads nothing and gives p = 0: every
// partial is +inf, so 1 / sum is 0 and a p-min gate cuts the draft there.
extern "C" __global__ void prob_of_token_partial_f32(
        const float* __restrict__ logits, const uint32_t* __restrict__ tok,
        float* __restrict__ part_s, int n_vocab) {
    const uint32_t t0 = tok[0];
    if (t0 >= (uint32_t)n_vocab) {
        if (threadIdx.x == 0) part_s[blockIdx.x] = __int_as_float(0x7f800000);
        return;
    }
    const float mx = logits[t0];
    int tid = threadIdx.x;
    int gtid = blockIdx.x * blockDim.x + tid;
    int gstride = gridDim.x * blockDim.x;
    float sum = 0.0f;
    for (int i = gtid; i < n_vocab; i += gstride) sum += expf(logits[i] - mx);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    __shared__ float ss[32];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) ss[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        sum = (lane < nwarps) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
        if (lane == 0) part_s[blockIdx.x] = sum;
    }
}
// pass 2: p = 1 / sum(partials).
extern "C" __global__ void prob_of_token_final_f32(
        const float* __restrict__ part_s, float* __restrict__ p_out, int nb) {
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < nb; i += blockDim.x) sum += part_s[i];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    __shared__ float ss[32];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) ss[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        sum = (lane < nwarps) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
        if (lane == 0) p_out[0] = 1.0f / sum;
    }
}

// Pass 1: block b, thread tid scans logits[b*blockDim + tid : n_vocab : NB*blockDim] keeping
// (best_v, smallest best_i), block-reduces, writes part_v[b]/part_i[b].
extern "C" __global__ void argmax_partial_f32(
        const float* __restrict__ logits, float* __restrict__ part_v, int* __restrict__ part_i,
        int n_vocab) {
    int tid = threadIdx.x;
    int gtid = blockIdx.x * blockDim.x + tid;
    int gstride = gridDim.x * blockDim.x;
    float best_v = -3.402823466e38f;
    int   best_i = 0x7fffffff;
    for (int i = gtid; i < n_vocab; i += gstride) {
        float v = logits[i];
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        int   oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[32];
    __shared__ int   si[32];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        best_v = (lane < nwarps) ? sv[lane] : -3.402823466e38f;
        best_i = (lane < nwarps) ? si[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_v, off);
            int   oi = __shfl_xor_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { part_v[blockIdx.x] = best_v; part_i[blockIdx.x] = best_i; }
    }
}

// Pass 2: ONE block reduces the NB partials into token_out[0]. Same tie-break (smallest index).
// nb = number of pass-1 blocks. Launch with block_dim >= 32 (256 used); strided over nb.
extern "C" __global__ void argmax_final_f32(
        const float* __restrict__ part_v, const int* __restrict__ part_i,
        uint32_t* __restrict__ token_out, int nb) {
    int tid = threadIdx.x;
    float best_v = -3.402823466e38f;
    int   best_i = 0x7fffffff;
    for (int i = tid; i < nb; i += blockDim.x) {
        float v = part_v[i];
        int   id = part_i[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, best_v, off);
        int   oi = __shfl_xor_sync(0xffffffff, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[32];
    __shared__ int   si[32];
    int warp = tid >> 5, lane = tid & 31;
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        best_v = (lane < nwarps) ? sv[lane] : -3.402823466e38f;
        best_i = (lane < nwarps) ? si[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffff, best_v, off);
            int   oi = __shfl_xor_sync(0xffffffff, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) token_out[0] = (uint32_t)best_i;
    }
}

// ---- RMSNorm: one block per row. y = x / sqrt(mean(x^2) + eps) * weight ----
// x: [ncols, nrows] row-major (row stride = ncols). weight: [ncols]. dst same shape as x.
extern "C" __global__ void rms_norm_f32(const float* __restrict__ x, const float* __restrict__ w,
                                        float* __restrict__ dst, int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;

    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = xr[i]; sum += v * v; }
    // block reduce
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    // A family that has NO norm for this segment passes a NULL weight (dense llama/mistral
    // has no per-head QK norm). Null means pass the row through untouched: an all-ones weight
    // would NOT be the identity, because RMSNorm still rescales the vector.
    const bool do_norm = (w != nullptr);
    float scale = do_norm ? rsqrtf(s[0] / ncols + eps) : 1.0f;
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = do_norm ? (xr[i] * scale * w[i]) : xr[i];
}

// rms_norm + fused fp16 twin emission (task #14 launch diet, 2026-07-26): on the prefill
// path the f32 output feeds nothing but the f16-mirror GEMM group, so emit the fp16 copy
// here and kill the standalone memra_f16_cvt launch (+ its full re-read of dst). The f32
// math and store are VERBATIM rms_norm_f32 (same reduction tree); the fp16 value is the
// same __float2half of the same f32 -> end-to-end BIT-IDENTICAL to norm-then-convert.
extern "C" __global__ void rms_norm_f16out_f32(const float* __restrict__ x, const float* __restrict__ w,
                                               float* __restrict__ dst, __half* __restrict__ dst16,
                                               int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;
    __half* hr = dst16 + (size_t)row * ncols;

    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = xr[i]; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    for (int i = tid; i < ncols; i += blockDim.x) {
        float o = xr[i] * scale * w[i];
        dr[i] = o;
        hr[i] = __float2half(o);
    }
}

// f16out twin of add_rms_norm_f32 (round 28): the prefill trunk's residual+norm pair
// in ONE kernel, norm epilogue also emitting the fp16 GEMM operand (task-#17 class).
// BIT-IDENTICAL to add_f32 -> rms_norm_f16out_f32: same IEEE add, same reduction order,
// same __float2half twin.
extern "C" __global__ void add_rms_norm_f16out_f32(const float* __restrict__ a, const float* __restrict__ b,
                                                   const float* __restrict__ w, float* __restrict__ res,
                                                   float* __restrict__ dst, __half* __restrict__ dst16,
                                                   int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;
    __half* hr = dst16 + (size_t)row * ncols;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = ar[i] + br[i]; rr[i] = v; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    for (int i = tid; i < ncols; i += blockDim.x) {
        float o = rr[i] * scale * w[i];
        dr[i] = o;
        hr[i] = __float2half(o);
    }
}

// ---- TRUNK-KERNELS ILP TWIN (lane/dspark-trunk-kernels-20260820): rms_norm_f32 with the
// strided element loop unrolled 4-deep. The verify T-row norms launch grid=T (3..8 blocks on a
// 188-SM card) x block=256: 20 strided scalar iterations whose load->fma chain is pure serial
// DRAM latency (measured 11.8us/inst for a 20KB row read — nsys-B verify scope, 130 inst/rd
// = 1.51 ms/rd for the norm pair). Unrolling issues 4 independent loads per round; the
// ACCUMULATION ORDER IS UNCHANGED — each thread still consumes elements i, i+b, i+2b, i+3b in
// that exact sequence into ONE accumulator (same fma(v,v,sum) chain), and the block reduce is
// VERBATIM rms_norm_f32 -> BIT-IDENTICAL for every (ncols, blockDim). The epilogue keeps the
// exact per-element expression xr[i] * scale * w[i]. MEMRA_NORM_ILP=0 reverts to the v1 names.
extern "C" __global__ void rms_norm_f32_v2(const float* __restrict__ x, const float* __restrict__ w,
                                           float* __restrict__ dst, int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int bd = blockDim.x;
    const float* xr = x + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;

    float sum = 0.0f;
    int i = tid;
    for (; i + 3 * bd < ncols; i += 4 * bd) {
        float v0 = xr[i];
        float v1 = xr[i + bd];
        float v2 = xr[i + 2 * bd];
        float v3 = xr[i + 3 * bd];
        sum += v0 * v0; sum += v1 * v1; sum += v2 * v2; sum += v3 * v3;
    }
    for (; i < ncols; i += bd) { float v = xr[i]; sum += v * v; }
    // block reduce — VERBATIM rms_norm_f32
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (bd + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    i = tid;
    for (; i + 3 * bd < ncols; i += 4 * bd) {
        float o0 = xr[i] * scale * w[i];
        float o1 = xr[i + bd] * scale * w[i + bd];
        float o2 = xr[i + 2 * bd] * scale * w[i + 2 * bd];
        float o3 = xr[i + 3 * bd] * scale * w[i + 3 * bd];
        dr[i] = o0; dr[i + bd] = o1; dr[i + 2 * bd] = o2; dr[i + 3 * bd] = o3;
    }
    for (; i < ncols; i += bd) dr[i] = xr[i] * scale * w[i];
}

// ILP twin of add_rms_norm_f32 (same lane): r = a[i]+b[i] is the same IEEE add per element,
// written to res in the same positions; the sum-of-squares consumes the same r values in the
// same per-thread strided order into one accumulator; reduce VERBATIM -> BIT-IDENTICAL.
extern "C" __global__ void add_rms_norm_f32_v2(const float* __restrict__ a, const float* __restrict__ b,
                                               const float* __restrict__ w, float* __restrict__ res,
                                               float* __restrict__ dst, int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int bd = blockDim.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;
    float sum = 0.0f;
    int i = tid;
    for (; i + 3 * bd < ncols; i += 4 * bd) {
        float a0 = ar[i], a1 = ar[i + bd], a2 = ar[i + 2 * bd], a3 = ar[i + 3 * bd];
        float b0 = br[i], b1 = br[i + bd], b2 = br[i + 2 * bd], b3 = br[i + 3 * bd];
        float v0 = a0 + b0, v1 = a1 + b1, v2 = a2 + b2, v3 = a3 + b3;
        rr[i] = v0; rr[i + bd] = v1; rr[i + 2 * bd] = v2; rr[i + 3 * bd] = v3;
        sum += v0 * v0; sum += v1 * v1; sum += v2 * v2; sum += v3 * v3;
    }
    for (; i < ncols; i += bd) { float v = ar[i] + br[i]; rr[i] = v; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (bd + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    i = tid;
    for (; i + 3 * bd < ncols; i += 4 * bd) {
        float o0 = rr[i] * scale * w[i];
        float o1 = rr[i + bd] * scale * w[i + bd];
        float o2 = rr[i + 2 * bd] * scale * w[i + 2 * bd];
        float o3 = rr[i + 3 * bd] * scale * w[i + 3 * bd];
        dr[i] = o0; dr[i + bd] = o1; dr[i + 2 * bd] = o2; dr[i + 3 * bd] = o3;
    }
    for (; i < ncols; i += bd) dr[i] = rr[i] * scale * w[i];
}

// ---- add_rms_norm_f32_v2 + the F8F4 v2 activation quantize in ONE kernel (GB10 prefill lane,
// 2026-11-07). The residual res = a + b and the norm value o = res[i] * scale * w[i] are the
// add_rms_norm_f32_v2 values (same IEEE add, same per-thread strided sum-of-squares order into one
// accumulator, the verbatim block reduce, the same per-element expression). `dst` (nullable)
// receives o in f32 when a consumer still reads it. The quantize is
// memra_mmq_nvfp4_f8f4_v2_quantize_act's per-element math on the same values: per 32-element
// group (one warp, one element per lane: needs ncols % 32 == 0 and blockDim % 32 == 0) amax is
// the max of |o| (a max, so the reduction order cannot change it), d_inv = 448 / amax, the byte is
// cvt.rn.satfinite e4m3 of o * d_inv, the scale amax / 448 lands in the k-major lane-permuted
// plane. Same bytes, same scales; the f32 norm output is neither re-read nor (dst null) written.
// q8 / q8d (nullable): the quantize_q8_1 pair of the same values (the dp4a projections' input).
static __device__ __forceinline__ uint8_t memra_cvt_e4m3(float v) {
    uint16_t r;
    asm("{\n\t.reg .b16 t;\n\tcvt.rn.satfinite.e4m3x2.f32 t, %2, %1;\n\tmov.b16 %0, t;\n}"
        : "=h"(r) : "f"(v), "f"(0.0f));
    return (uint8_t)(r & 0xff);
}
static __device__ __forceinline__ long long memra_f8f4v2_act_slot(long long t) {
    const int lt = (int)(t & 63), p = lt >> 3, r8 = lt & 7;
    return (t & ~(long long)63) + ((p >> 1) * 4 + (r8 >> 1)) * 4 + (p & 1) * 2 + (r8 & 1);
}
// ADD false (rms_norm_e4m3v2_f32): the residual is already in `a` (the GEMM's residual epilogue
// wrote it): the same per-thread strided sum of the same values, no add and no res store, and
// the second pass reads a[i] where the ADD body reads back its own res[i] store.
template <bool ADD>
static __device__ __forceinline__ void add_rms_norm_e4m3v2_body(
        const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ w,
        float* __restrict__ res, float* __restrict__ dst, uint8_t* __restrict__ vy,
        signed char* __restrict__ q8, float* __restrict__ q8d, int ncols, int nrows, long long tp,
        float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int bd = blockDim.x;
    const float* ar = a + (size_t)row * ncols;
    float* rr = ADD ? res + (size_t)row * ncols : nullptr;
    float sum = 0.0f;
    int i = tid;
    if constexpr (ADD) {
        const float* br = b + (size_t)row * ncols;
        for (; i + 3 * bd < ncols; i += 4 * bd) {
            float a0 = ar[i], a1 = ar[i + bd], a2 = ar[i + 2 * bd], a3 = ar[i + 3 * bd];
            float b0 = br[i], b1 = br[i + bd], b2 = br[i + 2 * bd], b3 = br[i + 3 * bd];
            float v0 = a0 + b0, v1 = a1 + b1, v2 = a2 + b2, v3 = a3 + b3;
            rr[i] = v0; rr[i + bd] = v1; rr[i + 2 * bd] = v2; rr[i + 3 * bd] = v3;
            sum += v0 * v0; sum += v1 * v1; sum += v2 * v2; sum += v3 * v3;
        }
        for (; i < ncols; i += bd) { float v = ar[i] + br[i]; rr[i] = v; sum += v * v; }
    } else {
        for (; i + 3 * bd < ncols; i += 4 * bd) {
            float v0 = ar[i], v1 = ar[i + bd], v2 = ar[i + 2 * bd], v3 = ar[i + 3 * bd];
            sum += v0 * v0; sum += v1 * v1; sum += v2 * v2; sum += v3 * v3;
        }
        for (; i < ncols; i += bd) { float v = ar[i]; sum += v * v; }
    }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (bd + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    float* dr = dst != nullptr ? dst + (size_t)row * ncols : nullptr;
    uint8_t* vals = vy + (size_t)row * ncols;
    float* sc = (float*)(vy + (size_t)nrows * ncols);
    const long long slot = memra_f8f4v2_act_slot(row);
    // every lane of a warp runs the same trip count (ncols and bd are multiples of 32)
    for (i = tid; i < ncols; i += bd) {
        // the thread's own res[i] store above: read back exactly as add_rms_norm_f32_v2 does
        // (ADD false: the residual it would have stored, already in a)
        float o;
        if constexpr (ADD) {
            o = rr[i] * scale * w[i];
        } else {
            o = ar[i] * scale * w[i];
        }
        if (dr != nullptr) dr[i] = o;
        float amax = fabsf(o);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        const float d_inv = amax == 0.0f ? 0.0f : 448.0f / amax;
        vals[i] = memra_cvt_e4m3(o * d_inv);
        if ((tid & 31) == 0) sc[(long long)(i / 32) * tp + slot] = amax == 0.0f ? 0.0f : amax / 448.0f;
        if (q8 != nullptr) {
            // quantize_q8_1's program on the same 32-group (the same amax): d = amax / 127,
            // id = 1 / d (0 for an all-zero group), q = round-to-nearest-even of o * id
            const float d = amax / 127.0f;
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            q8[(size_t)row * ncols + i] = (signed char)__float2int_rn(o * id);
            if ((tid & 31) == 0) q8d[(size_t)row * (ncols / 32) + i / 32] = d;
        }
    }
}
extern "C" __global__ void add_rms_norm_e4m3v2_f32(const float* __restrict__ a,
                                                   const float* __restrict__ b,
                                                   const float* __restrict__ w,
                                                   float* __restrict__ res, float* __restrict__ dst,
                                                   uint8_t* __restrict__ vy,
                                                   signed char* __restrict__ q8,
                                                   float* __restrict__ q8d, int ncols, int nrows,
                                                   long long tp, float eps) {
    MEMRA_PDL_ENTRY();
    add_rms_norm_e4m3v2_body<true>(a, b, w, res, dst, vy, q8, q8d, ncols, nrows, tp, eps);
}
// The same norm, quantize and optional dst / q8 outputs on a residual x another kernel already
// wrote (the v2 GEMM's residual epilogue): bit-identical to add_rms_norm_e4m3v2_f32 on any
// (a, b) whose IEEE sum is x.
extern "C" __global__ void rms_norm_e4m3v2_f32(const float* __restrict__ x,
                                               const float* __restrict__ w,
                                               float* __restrict__ dst, uint8_t* __restrict__ vy,
                                               signed char* __restrict__ q8,
                                               float* __restrict__ q8d, int ncols, int nrows,
                                               long long tp, float eps) {
    MEMRA_PDL_ENTRY();
    add_rms_norm_e4m3v2_body<false>(x, nullptr, w, nullptr, dst, vy, q8, q8d, ncols, nrows, tp,
                                    eps);
}

// ---- RANK3 LEVER (add+rmsnorm fuse): residual-add THEN RMSNorm in ONE kernel. ----
// res = a + b  (the residual, written out for the next residual-add); dst = rms_norm(res) * w.
// Fuses e.add(a,b,res) + e.rms_norm(res,w,dst) — removes one launch + one HBM read of `res` per
// residual+norm pair. BIT-IDENTICAL to add_f32 then rms_norm_f32: r=a[i]+b[i] is the same IEEE add,
// and the sum-of-squares reduction reads the same r values in the same per-thread/strided order.
// One block per row (row stride = ncols). a,b,res,dst: [ncols, nrows]; w: [ncols].
// O-PROJ TAIL FUSION M2: the direct-join add (mixed = a0 + a1) folded into the
// residual+post-norm — the body below is add_rms_norm_f32 VERBATIM with the b-operand
// composed as (a0[i] + a1[i]) in a register (plain adds, no contraction possible), so the
// values are BIT-IDENTICAL to add_f32 then add_rms_norm_f32.
extern "C" __global__ void join_add_rms_norm_f32(
        const float* __restrict__ a0, const float* __restrict__ a1,
        const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ res,
        float* __restrict__ dst, int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float m = a0[i] + a1[i];
        float v = xr[i] + m;
        rr[i] = v;
        sum += v * v;
    }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = rr[i] * scale * w[i];
}

extern "C" __global__ void add_rms_norm_f32(const float* __restrict__ a, const float* __restrict__ b,
                                            const float* __restrict__ w, float* __restrict__ res,
                                            float* __restrict__ dst, int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = ar[i] + br[i]; rr[i] = v; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = rr[i] * scale * w[i];
}

// ---- E4B glue fusion: rms(a, wa) prologue + the add_rms_norm_f32 program — folds the
// per-layer post-attn rms_norm_f32(o) into the tail's residual-add+ffn-norm launch. ----
extern "C" __global__ void rms_pre_add_rms_norm_f32(
        const float* __restrict__ a, const float* __restrict__ wa,
        const float* __restrict__ b,
        const float* __restrict__ w, float* __restrict__ res,
        float* __restrict__ dst, int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;
    __shared__ float s[128];
    // SINGLE-PHASE (parity with the q8z twin — verify t>1 and decode t=1 must share the
    // reduction algebra bit-for-bit; the 31B depth-spec 45/128 was this mismatch).
    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float a0 = ar[i]; float b0 = br[i]; float awa = a0 * wa[i];
        s1 += a0 * a0; s2 += awa * awa; s3 += awa * b0; s4 += b0 * b0;
    }
    for (int o = 16; o > 0; o >>= 1) {
        s1 += __shfl_down_sync(0xffffffff, s1, o);
        s2 += __shfl_down_sync(0xffffffff, s2, o);
        s3 += __shfl_down_sync(0xffffffff, s3, o);
        s4 += __shfl_down_sync(0xffffffff, s4, o);
    }
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s[wid] = s1; s[32 + wid] = s2; s[64 + wid] = s3; s[96 + wid] = s4; }
    __syncthreads();
    if (tid < 32) {
        int nw = (blockDim.x + 31) / 32;
        float v1 = (tid < nw) ? s[tid] : 0.0f;
        float v2 = (tid < nw) ? s[32 + tid] : 0.0f;
        float v3 = (tid < nw) ? s[64 + tid] : 0.0f;
        float v4 = (tid < nw) ? s[96 + tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            v1 += __shfl_down_sync(0xffffffff, v1, o);
            v2 += __shfl_down_sync(0xffffffff, v2, o);
            v3 += __shfl_down_sync(0xffffffff, v3, o);
            v4 += __shfl_down_sync(0xffffffff, v4, o);
        }
        if (tid == 0) { s[0] = v1; s[1] = v2; s[2] = v3; s[3] = v4; }
    }
    __syncthreads();
    float ascale = rsqrtf(s[0] / ncols + eps);
    float sumv2 = ascale * ascale * s[1] + 2.0f * ascale * s[2] + s[3];
    float scale = rsqrtf(sumv2 / ncols + eps);
    for (int i = tid; i < ncols; i += blockDim.x) {
        float v = (ar[i] * ascale) * wa[i] + br[i];
        rr[i] = v;
        dr[i] = v * scale * w[i];
    }
}

// ---- E4B glue fusion wave 2: the two tail-entry programs with the ffn-norm output zsh
// ALSO emitted q8_1 (fused2 gate/up consume only the quantized pair at t=1; the f32 zsh
// stays written for the off-class fallbacks). Epilogue = quantize_q8_1's program verbatim. ----
extern "C" __global__ void rms_pre_add_rms_norm_q8z_f32(
        const float* __restrict__ a, const float* __restrict__ wa,
        const float* __restrict__ b,
        const float* __restrict__ w, float* __restrict__ res,
        float* __restrict__ dst,
        signed char* __restrict__ out_q, float* __restrict__ out_d,
        int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;
    int nblk = ncols / 32;
    __shared__ float s[128];
    // SINGLE-PHASE (wave 4, same algebra as the closing emit; c == 1 here):
    // sum(v^2) with v = a*ascale*wa + b  ==  ascale^2*S2 + 2*ascale*S3 + S4.
    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float a0 = ar[i]; float b0 = br[i]; float awa = a0 * wa[i];
        s1 += a0 * a0; s2 += awa * awa; s3 += awa * b0; s4 += b0 * b0;
    }
    for (int o = 16; o > 0; o >>= 1) {
        s1 += __shfl_down_sync(0xffffffff, s1, o);
        s2 += __shfl_down_sync(0xffffffff, s2, o);
        s3 += __shfl_down_sync(0xffffffff, s3, o);
        s4 += __shfl_down_sync(0xffffffff, s4, o);
    }
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s[wid] = s1; s[32 + wid] = s2; s[64 + wid] = s3; s[96 + wid] = s4; }
    __syncthreads();
    if (tid < 32) {
        int nw = (blockDim.x + 31) / 32;
        float v1 = (tid < nw) ? s[tid] : 0.0f;
        float v2 = (tid < nw) ? s[32 + tid] : 0.0f;
        float v3 = (tid < nw) ? s[64 + tid] : 0.0f;
        float v4 = (tid < nw) ? s[96 + tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            v1 += __shfl_down_sync(0xffffffff, v1, o);
            v2 += __shfl_down_sync(0xffffffff, v2, o);
            v3 += __shfl_down_sync(0xffffffff, v3, o);
            v4 += __shfl_down_sync(0xffffffff, v4, o);
        }
        if (tid == 0) { s[0] = v1; s[1] = v2; s[2] = v3; s[3] = v4; }
    }
    __syncthreads();
    float ascale = rsqrtf(s[0] / ncols + eps);
    float sumv2 = ascale * ascale * s[1] + 2.0f * ascale * s[2] + s[3];
    float scale = rsqrtf(sumv2 / ncols + eps);
    for (int i = tid; i < ncols; i += blockDim.x) {
        rr[i] = (ar[i] * ascale) * wa[i] + br[i];
    }
    __syncthreads();
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    int lane = tid & 31;
    const float4* x4 = (const float4*)rr;
    const float4* w4 = (const float4*)w;
    float4* d4 = (float4*)dr;
    for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
        int i4 = quad * 32 + lane;
        float4 xv = x4[i4];
        float4 wv = w4[i4];
        float4 v = make_float4((xv.x * scale) * wv.x, (xv.y * scale) * wv.y,
                               (xv.z * scale) * wv.z, (xv.w * scale) * wv.w);
        d4[i4] = v;
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        char4 qv = make_char4((signed char)__float2int_rn(v.x * id), (signed char)__float2int_rn(v.y * id),
                              (signed char)__float2int_rn(v.z * id), (signed char)__float2int_rn(v.w * id));
        ((char4*)base_q)[i4] = qv;
        if ((lane & 7) == 0) base_d[quad * 4 + (lane >> 3)] = d;
    }
}

// ---- E4B FFN-tail EXIT fusion (glue wave 5): resid = attn_out + rms(f0, post_ffw), ----
// emitted f32 + q8_1 pair in ONE launch — replaces rms_norm_f32(f0 -> sn) + an add-and-q8_1
// launch over (sn, attn_out). BIT-IDENTITY: the rms reduction reads f0 in rms_norm_f32's exact strided order
// (same single sum, same block reduce); the per-element value is ((f0[i]*s)*w[i]) + b[i] — the
// identical op chain of the two-kernel pair (the f32 round-trip of sn is exact, removing it
// changes no bits); the quantize section is a float4-quad walk with quantize_q8_1's per-32-block
// amax, d = amax/127 and __float2int_rn rounding.
extern "C" __global__ void rms_pre_add_q8_1_f32(
        const float* __restrict__ a,   // f0 (ffn_down output)
        const float* __restrict__ wa,  // post_ffw_norm weight
        const float* __restrict__ b,   // attn_out (the residual carry)
        float* __restrict__ res,       // resid f32 out
        signed char* __restrict__ out_q, float* __restrict__ out_d,
        int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    int nblk = ncols / 32;

    // phase 1: rms_norm_f32's reduction, verbatim.
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = ar[i]; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);

    // phase 2: the float4-quad add + q8_1 walk, with v = ((a*scale)*wa) + b inline.
    int lane = tid & 31;
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    const float* war = wa;
    for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
        int i4 = quad * 32 + lane;
        const float4 a4 = ((const float4*)ar)[i4];
        const float4 w4 = ((const float4*)war)[i4];
        const float4 b4 = ((const float4*)br)[i4];
        float4 v = make_float4(a4.x * scale * w4.x + b4.x, a4.y * scale * w4.y + b4.y,
                               a4.z * scale * w4.z + b4.z, a4.w * scale * w4.w + b4.w);
        ((float4*)rr)[i4] = v;
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        char4 qv = make_char4((signed char)__float2int_rn(v.x * id), (signed char)__float2int_rn(v.y * id),
                              (signed char)__float2int_rn(v.z * id), (signed char)__float2int_rn(v.w * id));
        ((char4*)base_q)[i4] = qv;
        if ((lane & 7) == 0) base_d[quad * 4 + (lane >> 3)] = d;
    }
}

// ---- RMSNorm with FUSED q8_1 quantize epilogue (decode glue-fusion lever). ----
// Computes z = rms_norm(x)*w THEN emits z directly as q8_1 (out_q int8 + out_d f32 per-32 scale),
// so the standalone `quantize_q8_1` launch + the f32 `z` HBM round-trip are removed. The normed
// activation has exactly the matvec(s) as consumers, all on the q8_1 fast path — so producing it
// pre-quantized is free (rms_norm already touches every element). BIT-IDENTICAL to
// rms_norm_f32(x,w,z) then quantize_q8_1(z): the scale `s = rsqrt(mean(x^2)+eps)` reduction reads
// the same x in the same strided order; the normed value is the SAME (x[i]*s)*w[i] association;
// the per-32-block amax/d=amax/127/id=1/d/__float2int_rn rounding is quantize_q8_1's exactly.
// One block per row (decode: nrows=1). ncols must be a multiple of 32 (n_embd always is).
extern "C" __global__ void rms_norm_q8_1(const float* __restrict__ x, const float* __restrict__ w,
                                         signed char* __restrict__ out_q, float* __restrict__ out_d,
                                         int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols;
    int nblk = ncols / 32;
    // pass 1: sum of squares -> scale (identical reduction to rms_norm_f32)
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = xr[i]; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    // pass 2, WARP-PER-4-BLOCKS float4 (ncu 2026-07-03): lane j reads float4 -> a warp covers 128
    // elements = FOUR 32-blocks per iteration (512B coalesced x/w reads, char4 writes). Each block
    // maps to an 8-lane group; amax reduces within the group (3 shfl_xor steps, width 8). Order of
    // max over the same 32 values is irrelevant -> q8_1 output BIT-IDENTICAL to quantize_q8_1.
    // (Plain warp-per-block regressed here: single-CTA kernel, 8 warps -> too little MLP.)
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    int lane = tid & 31;
    const float4* x4 = (const float4*)xr;
    const float4* w4 = (const float4*)w;
    for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
        int i4 = quad * 32 + lane;               // float4 index; 32 lanes * 4 = 128 elems = 4 blocks
        float4 xv = x4[i4];
        float4 wv = w4[i4];
        float4 v = make_float4((xv.x * scale) * wv.x, (xv.y * scale) * wv.y,
                               (xv.z * scale) * wv.z, (xv.w * scale) * wv.w);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        char4 qv = make_char4((signed char)__float2int_rn(v.x * id), (signed char)__float2int_rn(v.y * id),
                              (signed char)__float2int_rn(v.z * id), (signed char)__float2int_rn(v.w * id));
        ((char4*)base_q)[i4] = qv;
        if ((lane & 7) == 0) base_d[quad * 4 + (lane >> 3)] = d;
    }
    // tail (nblk % 4 != 0): scalar warp-per-block for the last <4 blocks.
    for (int blk = (nblk & ~3) + (tid >> 5); blk < nblk; blk += blockDim.x >> 5) {
        int i = blk * 32 + lane;
        float v = (xr[i] * scale) * w[i];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        base_q[i] = (signed char)__float2int_rn(v * id);
        if (lane == 0) base_d[blk] = d;
    }
}

// ---- RMSNorm with BOTH the f32 normed row AND a fused q8_1 quantize output (door
// MEMRA_GLM5_Q8_FUSE, lane/b200-q8-fuse-20260902). Computes z = rms_norm(x)*w and writes it
// out in f32 (a caller downstream may still need the un-quantized row — e.g. the MoE router
// logits GEMV, or a gate/up pair whose fused2 kernel does not consume a pre-quantized
// operand) AND its q8_1 quantization (out_q int8 + out_d f32 per-32 scale) in ONE launch, so
// a caller that needs both views no longer pays a standalone `quantize_q8_1` launch plus a
// second HBM read of `z`. BIT-IDENTICAL to rms_norm_f32(x,w,z) then quantize_q8_1(z,...):
// the scale `s = rsqrt(mean(x^2)+eps)` reduction reads x in the same strided order as
// rms_norm_f32/rms_norm_q8_1 (VERBATIM pass 1); the normed value z[i] = (x[i]*s)*w[i] is the
// SAME association rms_norm_f32 stores; the per-32-block amax/d=amax/127/id=1/d/
// __float2int_rn rounding is quantize_q8_1's exactly (a warp-per-block form of quantize_q8_1's
// per-32-block epilogue: one warp per 32-wide block, the same xor-shuffle amax). One block per
// row (decode: nrows=1). ncols must be a multiple of 32 (n_embd always is).
extern "C" __global__ void rms_norm_zq8_f32(const float* __restrict__ x, const float* __restrict__ w,
                                            float* __restrict__ z,
                                            signed char* __restrict__ out_q, float* __restrict__ out_d,
                                            int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols;
    float* zr = z + (size_t)row * ncols;
    int nblk = ncols / 32;
    // pass 1: sum of squares -> scale (identical reduction to rms_norm_f32 / rms_norm_q8_1)
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = xr[i]; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    // pass 2: z = x*scale*w (VERBATIM rms_norm_f32's epilogue expression), then quantize_q8_1's
    // exact per-32-block amax/127/round epilogue over the SAME z values, one warp per block.
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    int lane = tid & 31;
    for (int blk = tid >> 5; blk < nblk; blk += blockDim.x >> 5) {
        int i = blk * 32 + lane;
        float v = (xr[i] * scale) * w[i];
        zr[i] = v;
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        base_q[i] = (signed char)__float2int_rn(v * id);
        if (lane == 0) base_d[blk] = d;
    }
}

// ---- ILP twin of rms_norm_zq8_f32 (lane/glm5-norm-zq8-ilp-20260904, rides MEMRA_NORM_ILP).
// WHY: the door-ON kernel census of a plain glm5_next t=1 token on the 2x B200 pair (2026-09-04,
// nsys, 96 tokens) reads rms_norm_zq8_f32 at 46 launches/token x 13.8 us mean (11.1 us min) =
// 0.64 ms of a ~13.7 ms token, on ONE block of 256 threads: pass 1 is 16 serial dependent
// scalar loads per thread and pass 2 is 16 serial (load, load, shuffle-tree, store) rounds
// per warp, both latency chains, while rms_norm_f32_v2 (the same shape, unrolled) measures
// 4.1 us in the same census. This twin is rms_norm_f32_v2's transformation applied to both
// passes. EXACTNESS, by construction: pass 1 keeps the SAME per-thread element order
// (i, i+bd, i+2bd, i+3bd, ...) into ONE accumulator with the same `sum += v*v` statements
// (same fma chain), and the block reduce is VERBATIM; pass 2's per-32-block epilogue is
// independent per block (its own warp amax tree over its own 32 values), so hoisting four
// blocks' loads ahead of their math moves no bits: every `(xr[i] * scale) * w[i]`, every
// amax tree, every `__float2int_rn(v * id)` and `base_d[blk] = d` is the exact expression
// on the exact operands rms_norm_zq8_f32 evaluates for that block. Gate:
// tests/norm_zq8_ilp_gpu.rs (z, q and d bitwise vs the v1 kernel at several ncols and at
// both 256- and 1024-thread blocks).
__device__ __forceinline__ void rms_zq8_emit_block(float v, int i, int blk, int lane,
                                                   float* __restrict__ zr,
                                                   signed char* __restrict__ base_q,
                                                   float* __restrict__ base_d) {
    zr[i] = v;
    float amax = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float d = amax / 127.0f;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    base_q[i] = (signed char)__float2int_rn(v * id);
    if (lane == 0) base_d[blk] = d;
}
// ---------------------------------------------------------------- hc mixes GEMV (native)
// y[r] = sum_k W[r*in_f + k] * x[k] for r < out_f: the hyper-connection "mixes" projection at
// t=1 (out_f = (2+hc)*hc = 24, in_f = hc*hidden = 16384 on GLM-5.3-Flash). Served through
// cuBLASLt as `dot_kernel` + `reduce_1Block_kernel`, 3.3 + 1.8 us plus ~9 us of host latency
// where the walk is eager (the 90 pre sites per token + their MLA-layer gaps, trace
// 2026-09-05). One block per output row, 1024 threads x 16 contiguous elements (4 float4
// loads of W and of x per thread), pinned `__fmaf_rn` accumulation in a fixed per-thread order,
// then a fixed reduction tree (warp shuffle-down 16..1, shared across warps, warp 0 tree).
// DETERMINISTIC run to run; NOT bit-identical to cuBLAS (its order is its own): numeric class,
// gated by tolerance + determinism (`tests/hc_mixes_gemv_gpu.rs`). Requires in_f == 16 * B.
extern "C" __global__ void __launch_bounds__(1024) hc_mixes_gemv_f32(
        const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
        int in_f, int out_f) {
    const int r = blockIdx.x;
    if (r >= out_f) return;
    const int t = threadIdx.x;
    const int B = blockDim.x;
    const float* wr = w + (long)r * in_f;
    const int base = t * 16;
    const float4* w4 = reinterpret_cast<const float4*>(wr + base);
    const float4* x4 = reinterpret_cast<const float4*>(x + base);
    float4 a0 = w4[0], a1 = w4[1], a2 = w4[2], a3 = w4[3];
    float4 b0 = x4[0], b1 = x4[1], b2 = x4[2], b3 = x4[3];
    float acc = 0.0f;
    acc = __fmaf_rn(a0.x, b0.x, acc); acc = __fmaf_rn(a0.y, b0.y, acc);
    acc = __fmaf_rn(a0.z, b0.z, acc); acc = __fmaf_rn(a0.w, b0.w, acc);
    acc = __fmaf_rn(a1.x, b1.x, acc); acc = __fmaf_rn(a1.y, b1.y, acc);
    acc = __fmaf_rn(a1.z, b1.z, acc); acc = __fmaf_rn(a1.w, b1.w, acc);
    acc = __fmaf_rn(a2.x, b2.x, acc); acc = __fmaf_rn(a2.y, b2.y, acc);
    acc = __fmaf_rn(a2.z, b2.z, acc); acc = __fmaf_rn(a2.w, b2.w, acc);
    acc = __fmaf_rn(a3.x, b3.x, acc); acc = __fmaf_rn(a3.y, b3.y, acc);
    acc = __fmaf_rn(a3.z, b3.z, acc); acc = __fmaf_rn(a3.w, b3.w, acc);
    // fixed tree: shuffle-down 16..1 (lane l adds lane l+off), then warp partials in smem
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float sw[32];
    const int lane = t & 31, wid = t >> 5;
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        const int nw = B >> 5;
        float v = (lane < nw) ? sw[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[r] = v;
    }
}

// gemv_f32_rows (lane/f32-gemv-rows-20260905): y[j][r] = dot(w[r, :], x[j, :]) for an f32-RESIDENT
// weight [out_f, in_f] and up to a handful of x rows (grid.y = m, the decode/verify tier). One block
// per (row, token): each thread walks float4 chunks of the row at stride 4*B in ONE accumulator
// (`__fmaf_rn`, no register array: a runtime-strided array would spill), then the same fixed
// reduction tree as hc_mixes_gemv_f32 (shuffle-down 16..1, warp partials in smem, warp 0 tree).
// Replaces cuBLASLt's `dot_kernel` + `reduce_1Block_kernel` pair (two launches, ~9 us of host
// latency each on the eager MLA layers: the DSA indexer's wk / kpool_gate / weights_proj at t=1).
// DETERMINISTIC run to run and IDENTICAL per row whatever m is (each (row, token) block is the
// same program), so verify == decode bit-for-bit by construction; NOT bit-identical to cuBLAS
// (its split is its own): numeric class, gated by tolerance + determinism + the m-identity
// (`tests/f32_gemv_rows_gpu.rs`). Requires in_f % (4 * B) == 0 and 16-byte aligned rows.
extern "C" __global__ void __launch_bounds__(256) gemv_f32_rows(
        const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
        int in_f, int out_f) {
    const int r = blockIdx.x;
    const int j = blockIdx.y;
    if (r >= out_f) return;
    const int t = threadIdx.x;
    const int B = blockDim.x;
    const float4* w4 = reinterpret_cast<const float4*>(w + (long)r * in_f);
    const float4* x4 = reinterpret_cast<const float4*>(x + (long)j * in_f);
    const int n4 = in_f >> 2;
    float acc = 0.0f;
    for (int i = t; i < n4; i += B) {
        const float4 a = __ldg(w4 + i);
        const float4 b = __ldg(x4 + i);
        acc = __fmaf_rn(a.x, b.x, acc); acc = __fmaf_rn(a.y, b.y, acc);
        acc = __fmaf_rn(a.z, b.z, acc); acc = __fmaf_rn(a.w, b.w, acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float sw[32];
    const int lane = t & 31, wid = t >> 5;
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        const int nw = B >> 5;
        float v = (lane < nw) ? sw[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) y[(long)j * out_f + r] = v;
    }
}

extern "C" __global__ void rms_norm_zq8_f32_v2(const float* __restrict__ x, const float* __restrict__ w,
                                               float* __restrict__ z,
                                               signed char* __restrict__ out_q, float* __restrict__ out_d,
                                               int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int bd = blockDim.x;
    const float* xr = x + (size_t)row * ncols;
    float* zr = z + (size_t)row * ncols;
    int nblk = ncols / 32;
    // pass 1: sum of squares, four independent loads per round, SAME per-thread order into
    // ONE accumulator (rms_norm_f32_v2's form); block reduce VERBATIM rms_norm_zq8_f32.
    float sum = 0.0f;
    int i = tid;
    for (; i + 3 * bd < ncols; i += 4 * bd) {
        float v0 = xr[i];
        float v1 = xr[i + bd];
        float v2 = xr[i + 2 * bd];
        float v3 = xr[i + 3 * bd];
        sum += v0 * v0; sum += v1 * v1; sum += v2 * v2; sum += v3 * v3;
    }
    for (; i < ncols; i += bd) { float v = xr[i]; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    // pass 2: four blocks' (x, w) loads in flight per warp round, then the v1 epilogue per
    // block in the v1 order (blk, blk+nw, blk+2nw, blk+3nw).
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    int lane = tid & 31;
    int nw = bd >> 5;
    int blk = tid >> 5;
    for (; blk + 3 * nw < nblk; blk += 4 * nw) {
        int i0 = blk * 32 + lane;
        int i1 = (blk + nw) * 32 + lane;
        int i2 = (blk + 2 * nw) * 32 + lane;
        int i3 = (blk + 3 * nw) * 32 + lane;
        float x0 = xr[i0], x1 = xr[i1], x2 = xr[i2], x3 = xr[i3];
        float w0 = w[i0], w1 = w[i1], w2 = w[i2], w3 = w[i3];
        rms_zq8_emit_block((x0 * scale) * w0, i0, blk, lane, zr, base_q, base_d);
        rms_zq8_emit_block((x1 * scale) * w1, i1, blk + nw, lane, zr, base_q, base_d);
        rms_zq8_emit_block((x2 * scale) * w2, i2, blk + 2 * nw, lane, zr, base_q, base_d);
        rms_zq8_emit_block((x3 * scale) * w3, i3, blk + 3 * nw, lane, zr, base_q, base_d);
    }
    for (; blk < nblk; blk += nw) {
        int i0 = blk * 32 + lane;
        rms_zq8_emit_block((xr[i0] * scale) * w[i0], i0, blk, lane, zr, base_q, base_d);
    }
}

extern "C" __global__ void add_rms_norm_q8_1(const float* __restrict__ a, const float* __restrict__ b,
                                             const float* __restrict__ w, float* __restrict__ res,
                                             signed char* __restrict__ out_q, float* __restrict__ out_d,
                                             int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    int nblk = ncols / 32;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = ar[i] + br[i]; rr[i] = v; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    // pass 2, WARP-PER-4-BLOCKS float4: same coalesced form as rms_norm_q8_1 (see comment there).
    // Reads the just-written `res` row (rr) — bit-identical (same IEEE values back from cache/HBM).
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    int lane = tid & 31;
    const float4* r4 = (const float4*)rr;
    const float4* w4 = (const float4*)w;
    for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
        int i4 = quad * 32 + lane;
        float4 xv = r4[i4];
        float4 wv = w4[i4];
        float4 v = make_float4((xv.x * scale) * wv.x, (xv.y * scale) * wv.y,
                               (xv.z * scale) * wv.z, (xv.w * scale) * wv.w);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        char4 qv = make_char4((signed char)__float2int_rn(v.x * id), (signed char)__float2int_rn(v.y * id),
                              (signed char)__float2int_rn(v.z * id), (signed char)__float2int_rn(v.w * id));
        ((char4*)base_q)[i4] = qv;
        if ((lane & 7) == 0) base_d[quad * 4 + (lane >> 3)] = d;
    }
    for (int blk = (nblk & ~3) + (tid >> 5); blk < nblk; blk += blockDim.x >> 5) {
        int i = blk * 32 + lane;
        float v = (rr[i] * scale) * w[i];
        float amax = fabsf(v);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        base_q[i] = (signed char)__float2int_rn(v * id);
        if (lane == 0) base_d[blk] = d;
    }
}

// ---- L2 norm per head_dim (no weight). y = x / sqrt(sum(x^2)+eps). one block per row ----
extern "C" __global__ void l2_norm_f32(const float* __restrict__ x, float* __restrict__ dst,
                                       int ncols, float eps) {
    int row = blockIdx.x; int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols; float* dr = dst + (size_t)row * ncols;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = xr[i]; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] + eps);
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = xr[i] * scale;
}

// l2_norm_f32 for TWO tensors in one launch (lane/launch-collapse-20260906): the KDA core's q and
// k L2 norms are the same kernel on two contiguous buffers, launched back to back (34 launch
// pairs per token on GLM-5.3-Flash, in-graph). blockIdx.y picks the pair; the per-row body below
// is l2_norm_f32's character for character at the same blockDim, so every row's bytes are the
// ones the two launches produced. Gate: tests/kda_small_folds_gpu.rs.
extern "C" __global__ void l2_norm2_f32(const float* __restrict__ x0, float* __restrict__ dst0,
                                        const float* __restrict__ x1, float* __restrict__ dst1,
                                        int ncols, float eps) {
    const float* x = blockIdx.y ? x1 : x0;
    float* dst = blockIdx.y ? dst1 : dst0;
    int row = blockIdx.x; int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols; float* dr = dst + (size_t)row * ncols;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = xr[i]; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] + eps);
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = xr[i] * scale;
}

// l2_norm PREFILL v2 (round 27): warp-per-row float4 — d_state=128 cols = exactly one
// float4 per lane, warp-shuffle reduce, float4 store. The 256-block strided kernel ran
// at 918GB/s (half the threads idle on 128-col rows). NUMERIC CONFIG (explicit+gated,
// the GDN-chunked/mma precedent): the reduction tree order differs from
// l2_norm_f32 — arbitration = greedy-stream/argmax battery, not bit-identity. The same
// values feed K2/K4 either way at ~1e-7 relative. PREFILL-ONLY: decode keeps
// l2_norm_decode (decode==verify law untouched).
// dst16 (nullable): the bf16 twin of the row — the K4 kb16 mirror emitted in-epilogue
// (same __float2bfloat16 values the standalone mirror pass would produce).
extern "C" __global__ void l2_norm_pp_v2_f32(const float* __restrict__ x, float* __restrict__ dst,
                                             __nv_bfloat16* __restrict__ dst16,
                                             int ncols, int nrows, float eps) {
    int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= nrows) return;
    int lane = threadIdx.x & 31;
    const float* xr = x + (size_t)row * ncols;
    float4 v = *(const float4*)(xr + lane * 4);
    float sum = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    float scale = rsqrtf(sum + eps);
    float4 o4 = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    *(float4*)(dst + (size_t)row * ncols + lane * 4) = o4;
    if (dst16 != nullptr) {
        __nv_bfloat16* h = dst16 + (size_t)row * ncols + lane * 4;
        h[0] = __float2bfloat16(o4.x); h[1] = __float2bfloat16(o4.y);
        h[2] = __float2bfloat16(o4.z); h[3] = __float2bfloat16(o4.w);
    }
}

// ---- RoPE NEOX (full or partial). Pairs x[i] with x[i+n_dims/2]; dims >= n_dims copied. ----
// data layout: [head_dim, n_heads, n_tokens] (head_dim fastest). pos: [n_tokens].
// One thread per (pair i0/2, head, token). grid.x = n_heads*n_tokens, threads = head_dim/2.
extern "C" __global__ void rope_neox_f32(float* __restrict__ x, const int* __restrict__ pos,
                                         int head_dim, int n_dims, int n_heads,
                                         float theta_scale, float freq_scale) {
    int hd2 = head_dim / 2;
    int j = threadIdx.x;                 // pair index within head, 0..hd2-1
    if (j >= hd2) return;
    int hr = blockIdx.x;                 // head*token flattened
    int head = hr % n_heads;
    int tok = hr / n_heads;
    (void)head;
    float* base = x + (size_t)hr * head_dim;
    int half = n_dims / 2;
    if (j >= half) {
        // dims >= n_dims are untouched (copy-through is a no-op since in-place)
        return;
    }
    float theta = (float)pos[tok] * powf(theta_scale, (float)j) * freq_scale;
    float c = cosf(theta), s = sinf(theta);
    float x0 = base[j];
    float x1 = base[j + half];
    base[j]        = x0 * c - x1 * s;
    base[j + half] = x0 * s + x1 * c;
}

// Interleaved multimodal NeoX RoPE (qwen4_moe image and video prompts): rope_neox_f32 with three
// positions per token, [t, h, w] at pos3[3 * tok]; pair j takes h when j % 3 == 1 and j < lim_h,
// w when j % 3 == 2 and j < lim_w, else t (vLLM apply_interleaved_rope, mrope_section [11, 11, 10]
// -> lim_h 33, lim_w 30). A token with three equal positions rotates exactly as rope_neox_f32.
extern "C" __global__ void rope_neox_mrope_f32(float* __restrict__ x, const int* __restrict__ pos3,
                                               int head_dim, int n_dims, int n_heads,
                                               float theta_scale, float freq_scale,
                                               int lim_h, int lim_w) {
    int hd2 = head_dim / 2;
    int j = threadIdx.x;
    if (j >= hd2) return;
    int hr = blockIdx.x;
    int tok = hr / n_heads;
    float* base = x + (size_t)hr * head_dim;
    int half = n_dims / 2;
    if (j >= half) return;
    int axis = (j % 3 == 1 && j < lim_h) ? 1 : ((j % 3 == 2 && j < lim_w) ? 2 : 0);
    float theta = (float)pos3[3 * tok + axis] * powf(theta_scale, (float)j) * freq_scale;
    float c = cosf(theta), s = sinf(theta);
    float x0 = base[j];
    float x1 = base[j + half];
    base[j]        = x0 * c - x1 * s;
    base[j + half] = x0 * s + x1 * c;
}

// The gated-attention q path in one kernel (GB10 prefill lane, 2026-11-07): q_gate_split_f32, then
// rms_norm_f32_v2 over each q head row, then rope_neox_f32 on the first n_dims dims. One block of
// blockDim = the rms_norm block per (token, head) row reads the fused [q | gate] head block once:
// the sum of squares is rms_norm_f32_v2's (the same per-thread strided order into one accumulator,
// the verbatim block reduce, rsqrtf(s / ncols + eps)), the norm values its x * scale * w, staged in
// shared memory so the rotation pairs (d, d + n_dims / 2) meet; the rotation is rope_neox_f32's
// (theta = pos * theta_scale^d * freq_scale, the same cos/sin and products); dims past n_dims pass
// through. gate is copied as the split copies it. Bit-identical to the three kernels (kernel-check
// Q-SPLIT-NORM-ROPE). Dynamic shared memory: head_dim floats.
extern "C" __global__ void q_split_norm_rope_f32(const float* __restrict__ qf, const float* __restrict__ w,
                                                 const int* __restrict__ pos, float* __restrict__ q_out,
                                                 float* __restrict__ gate_out, int head_dim, int n_head,
                                                 int n_dims, float theta_scale, float freq_scale,
                                                 float eps) {
    MEMRA_PDL_ENTRY();
    extern __shared__ float qsnr_buf[];
    const int row = blockIdx.x;
    const int hh = row % n_head, tok = row / n_head;
    const int tid = threadIdx.x, bd = blockDim.x;
    const int ncols = head_dim;
    const float* xr = qf + (size_t)tok * n_head * 2 * head_dim + (size_t)hh * 2 * head_dim;
    const float* gr = xr + head_dim;
    float* qo = q_out + (size_t)row * head_dim;
    float* go = gate_out + (size_t)row * head_dim;
    float sum = 0.0f;
    int i = tid;
    for (; i + 3 * bd < ncols; i += 4 * bd) {
        float v0 = xr[i];
        float v1 = xr[i + bd];
        float v2 = xr[i + 2 * bd];
        float v3 = xr[i + 3 * bd];
        sum += v0 * v0; sum += v1 * v1; sum += v2 * v2; sum += v3 * v3;
    }
    for (; i < ncols; i += bd) { float v = xr[i]; sum += v * v; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (bd + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    i = tid;
    for (; i + 3 * bd < ncols; i += 4 * bd) {
        float o0 = xr[i] * scale * w[i];
        float o1 = xr[i + bd] * scale * w[i + bd];
        float o2 = xr[i + 2 * bd] * scale * w[i + 2 * bd];
        float o3 = xr[i + 3 * bd] * scale * w[i + 3 * bd];
        qsnr_buf[i] = o0; qsnr_buf[i + bd] = o1; qsnr_buf[i + 2 * bd] = o2; qsnr_buf[i + 3 * bd] = o3;
    }
    for (; i < ncols; i += bd) qsnr_buf[i] = xr[i] * scale * w[i];
    for (int d = tid; d < ncols; d += bd) go[d] = gr[d];
    __syncthreads();
    const int half = n_dims / 2;
    for (int d = tid; d < ncols; d += bd) {
        if (d < half) {
            float theta = (float)pos[tok] * powf(theta_scale, (float)d) * freq_scale;
            float c = cosf(theta), sn = sinf(theta);
            float x0 = qsnr_buf[d];
            float x1 = qsnr_buf[d + half];
            qo[d]        = x0 * c - x1 * sn;
            qo[d + half] = x0 * sn + x1 * c;
        } else if (d >= n_dims) {
            qo[d] = qsnr_buf[d];
        }
    }
}

// ---- gemma4: q/k/v head norms in ONE launch — 3 (src,dst,rows) segments of the same width
// (q_norm rows=nh, k_norm rows=nkv, weightless-V rows=nkv). Segment picked by row index;
// per-row chain = rms_norm_f32 verbatim. ----
extern "C" __global__ void rms_norm_qkv_f32(const float* __restrict__ q, const float* __restrict__ k,
                                            const float* __restrict__ v,
                                            const float* __restrict__ wq, const float* __restrict__ wk,
                                            const float* __restrict__ wv,
                                            float* __restrict__ dq, float* __restrict__ dk,
                                            float* __restrict__ dv,
                                            int ncols, int rq, int rk, float eps) {
    int row = blockIdx.x;
    const float* xr; const float* w; float* dr;
    if (row < rq)           { xr = q + (size_t)row * ncols;        w = wq; dr = dq + (size_t)row * ncols; }
    else if (row < rq + rk) { int r = row - rq; xr = k + (size_t)r * ncols; w = wk; dr = dk + (size_t)r * ncols; }
    else                    { int r = row - rq - rk; xr = v + (size_t)r * ncols; w = wv; dr = dv + (size_t)r * ncols; }
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float x = xr[i]; sum += x * x; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v2 = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, o);
        if (tid == 0) s[0] = v2;
    }
    __syncthreads();
    // A family that has NO norm for this segment passes a NULL weight (dense llama/mistral
    // has no per-head QK norm). Null means pass the row through untouched: an all-ones weight
    // would NOT be the identity, because RMSNorm still rescales the vector.
    const bool do_norm = (w != nullptr);
    float scale = do_norm ? rsqrtf(s[0] / ncols + eps) : 1.0f;
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = do_norm ? (xr[i] * scale * w[i]) : xr[i];
}

// ---- warp-per-row twin of rms_norm_qkv_f32 (prefill T>=16): the block-per-row form runs
// 17k+ tiny blocks of rms_block() threads over 512-col head rows at ~92GB/s (launch/reduce
// latency dominates the 2KB/row payload). Here: 8 warps/block, one ROW per warp, float4
// loads, warp-shuffle reduce only. OWN NUMERIC CONFIG (float4-lane partial sums reduce in a
// different order than the block tree) — battery-gated, MEMRA_QKVNORM_W=0 reverts. ----
extern "C" __global__ void rms_norm_qkv_w4_f32(const float* __restrict__ q, const float* __restrict__ k,
                                               const float* __restrict__ v,
                                               const float* __restrict__ wq, const float* __restrict__ wk,
                                               const float* __restrict__ wv,
                                               float* __restrict__ dq, float* __restrict__ dk,
                                               float* __restrict__ dv,
                                               int ncols, int rq, int rk, int rv, float eps) {
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rq + rk + rv) return;
    const float* xr; const float* w; float* dr;
    if (row < rq)           { xr = q + (size_t)row * ncols;              w = wq; dr = dq + (size_t)row * ncols; }
    else if (row < rq + rk) { int r = row - rq;      xr = k + (size_t)r * ncols; w = wk; dr = dk + (size_t)r * ncols; }
    else                    { int r = row - rq - rk; xr = v + (size_t)r * ncols; w = wv; dr = dv + (size_t)r * ncols; }
    const int nc4 = ncols >> 2;
    const float4* x4 = (const float4*)xr;
    float sum = 0.0f;
    for (int i = lane; i < nc4; i += 32) {
        float4 xv = x4[i];
        sum += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    // Null weight = this family has no norm for this segment (dense llama/mistral has no
    // per-head QK norm): pass the row through. An all-ones weight is NOT the identity.
    const bool do_norm = (w != nullptr);
    const float scale = do_norm ? rsqrtf(sum / ncols + eps) : 1.0f;
    const float4* w4 = (const float4*)w;
    float4* d4 = (float4*)dr;
    for (int i = lane; i < nc4; i += 32) {
        float4 xv = x4[i];
        float4 wv4 = do_norm ? w4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 ov;
        ov.x = xv.x * scale * wv4.x; ov.y = xv.y * scale * wv4.y;
        ov.z = xv.z * scale * wv4.z; ov.w = xv.w * scale * wv4.w;
        d4[i] = ov;
    }
}

extern "C" __global__ void rms_norm_qkv_w4b_f32(const float* __restrict__ q, const float* __restrict__ k,
                                               const float* __restrict__ v,
                                               const float* __restrict__ wq, const float* __restrict__ wk,
                                               const float* __restrict__ wv,
                                               float* __restrict__ dq, float* __restrict__ dk,
                                               float* __restrict__ dv,
                                               __nv_bfloat16* __restrict__ dvb,
                                               int ncols, int rq, int rk, int rv, float eps,
                                               int vf16) {
    const int row  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= rq + rk + rv) return;
    const float* xr; const float* w; float* dr;
    if (row < rq)           { xr = q + (size_t)row * ncols;              w = wq; dr = dq + (size_t)row * ncols; }
    else if (row < rq + rk) { int r = row - rq;      xr = k + (size_t)r * ncols; w = wk; dr = dk + (size_t)r * ncols; }
    else                    { int r = row - rq - rk; xr = v + (size_t)r * ncols; w = wv; dr = dv + (size_t)r * ncols; }
    const int nc4 = ncols >> 2;
    const float4* x4 = (const float4*)xr;
    float sum = 0.0f;
    for (int i = lane; i < nc4; i += 32) {
        float4 xv = x4[i];
        sum += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, o);
    // Null weight = this family has no norm for this segment (dense llama/mistral has no
    // per-head QK norm): pass the row through. An all-ones weight is NOT the identity.
    const bool do_norm = (w != nullptr);
    const float scale = do_norm ? rsqrtf(sum / ncols + eps) : 1.0f;
    const float4* w4 = (const float4*)w;
    float4* d4 = (float4*)dr;
    // v rows also emit bf16 (the FA V operand; q/k get theirs post-rope).
    __nv_bfloat16* db = (row >= rq + rk) ? dvb + (size_t)(row - rq - rk) * ncols : nullptr;
    for (int i = lane; i < nc4; i += 32) {
        float4 xv = x4[i];
        float4 wv4 = do_norm ? w4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 ov;
        ov.x = xv.x * scale * wv4.x; ov.y = xv.y * scale * wv4.y;
        ov.z = xv.z * scale * wv4.z; ov.w = xv.w * scale * wv4.w;
        d4[i] = ov;
        if (db) {
            if (vf16) {   // f16-P/V door: V operand consumed as __half by the h2/sp16 stamps
                __half* dh = (__half*)db;
                dh[4*i+0] = __float2half(ov.x); dh[4*i+1] = __float2half(ov.y);
                dh[4*i+2] = __float2half(ov.z); dh[4*i+3] = __float2half(ov.w);
            } else {
                db[4*i+0] = __float2bfloat16(ov.x); db[4*i+1] = __float2bfloat16(ov.y);
                db[4*i+2] = __float2bfloat16(ov.z); db[4*i+3] = __float2bfloat16(ov.w);
            }
        }
    }
}

// ---- E4B glue fusion wave 3: rms_norm_qkv + rope_neox2 in ONE launch. Row segments as in
// rms_norm_qkv_f32; after the norm store, q rows (seg 0) and k rows (seg 1) rope in-block
// (rope_neox math verbatim on the normed row; barrier between store and rope read). ----
// cat twin (wave 4b): the q|k|v input is ONE contiguous buffer (the qkv_cat matvec output),
// so the three input segments collapse to base + row*ncols. Outputs stay separate.
extern "C" __global__ void rms_norm_qkv_rope_cat_f32(
        const float* __restrict__ qkv,
        const float* __restrict__ wq, const float* __restrict__ wk, const float* __restrict__ wv,
        float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
        int ncols, int rq, int rk,
        const int* __restrict__ pos, int nh_q, int nh_k,
        float theta_scale, float freq_scale, const float* __restrict__ ff,
        float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    const float* xr = qkv + (size_t)row * ncols;
    const float* w; float* dr;
    int seg; int seg_r;
    if (row < rq)           { seg = 0; seg_r = row;           w = wq; dr = dq + (size_t)row * ncols; }
    else if (row < rq + rk) { seg = 1; seg_r = row - rq;      w = wk; dr = dk + (size_t)seg_r * ncols; }
    else                    { seg = 2; seg_r = row - rq - rk; w = wv; dr = dv + (size_t)seg_r * ncols; }
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float x = xr[i]; sum += x * x; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v2 = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, o);
        if (tid == 0) s[0] = v2;
    }
    __syncthreads();
    // A family that has NO norm for this segment passes a NULL weight (dense llama/mistral
    // has no per-head QK norm). Null means pass the row through untouched: an all-ones weight
    // would NOT be the identity, because RMSNorm still rescales the vector.
    const bool do_norm = (w != nullptr);
    float scale = do_norm ? rsqrtf(s[0] / ncols + eps) : 1.0f;
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = do_norm ? (xr[i] * scale * w[i]) : xr[i];
    if (seg == 2) return;
    __syncthreads();
    int half = ncols / 2;
    int j = tid;
    if (j >= half) return;
    int tok = (seg == 0) ? seg_r / nh_q : seg_r / nh_k;
    float theta = (float)pos[tok] * powf(theta_scale, (float)j) * freq_scale;
    if (ff) theta = (float)pos[tok] * powf(theta_scale, (float)j) / ff[j] * freq_scale;
    float c = cosf(theta), sn = sinf(theta);
    float x0 = dr[j];
    float x1 = dr[j + half];
    dr[j]        = x0 * c - x1 * sn;
    dr[j + half] = x0 * sn + x1 * c;
}

extern "C" __global__ void rms_norm_qkv_rope_f32(
        const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
        const float* __restrict__ wq, const float* __restrict__ wk, const float* __restrict__ wv,
        float* __restrict__ dq, float* __restrict__ dk, float* __restrict__ dv,
        int ncols, int rq, int rk,
        const int* __restrict__ pos, int nh_q, int nh_k,
        float theta_scale, float freq_scale, const float* __restrict__ ff,
        float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    const float* xr; const float* w; float* dr;
    int seg; int seg_r;
    if (row < rq)           { seg = 0; seg_r = row;           xr = q + (size_t)row * ncols;   w = wq; dr = dq + (size_t)row * ncols; }
    else if (row < rq + rk) { seg = 1; seg_r = row - rq;      xr = k + (size_t)seg_r * ncols; w = wk; dr = dk + (size_t)seg_r * ncols; }
    else                    { seg = 2; seg_r = row - rq - rk; xr = v + (size_t)seg_r * ncols; w = wv; dr = dv + (size_t)seg_r * ncols; }
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float x = xr[i]; sum += x * x; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v2 = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, o);
        if (tid == 0) s[0] = v2;
    }
    __syncthreads();
    // A family that has NO norm for this segment passes a NULL weight (dense llama/mistral
    // has no per-head QK norm). Null means pass the row through untouched: an all-ones weight
    // would NOT be the identity, because RMSNorm still rescales the vector.
    const bool do_norm = (w != nullptr);
    float scale = do_norm ? rsqrtf(s[0] / ncols + eps) : 1.0f;
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = do_norm ? (xr[i] * scale * w[i]) : xr[i];
    if (seg == 2) return;                   // V: norm only, never roped
    __syncthreads();                        // normed row visible before the rope read
    // rope_neox on the normed row (n_dims == ncols == head_dim here; math verbatim).
    int half = ncols / 2;
    int j = tid;
    if (j >= half) return;
    int tok = (seg == 0) ? seg_r / nh_q : seg_r / nh_k;
    float theta = (float)pos[tok] * powf(theta_scale, (float)j) * freq_scale;
    if (ff) theta = (float)pos[tok] * powf(theta_scale, (float)j) / ff[j] * freq_scale;
    float c = cosf(theta), sn = sinf(theta);
    float x0 = dr[j];
    float x1 = dr[j + half];
    dr[j]        = x0 * c - x1 * sn;
    dr[j + half] = x0 * sn + x1 * c;
}

// ---- gemma4: two rms_norms of two DIFFERENT inputs, same width, one launch
// (post_ffw_norm_1(mlp0) + post_ffw_norm_2(moe0)). grid.x = 2*nrows; per-row verbatim. ----
extern "C" __global__ void rms_norm2x_f32(const float* __restrict__ a, const float* __restrict__ b,
                                          const float* __restrict__ wa, const float* __restrict__ wb,
                                          float* __restrict__ da, float* __restrict__ db,
                                          int ncols, int nrows, float eps) {
    int row = blockIdx.x;
    const float* xr; const float* w; float* dr;
    if (row < nrows) { xr = a + (size_t)row * ncols; w = wa; dr = da + (size_t)row * ncols; }
    else { int r = row - nrows; xr = b + (size_t)r * ncols; w = wb; dr = db + (size_t)r * ncols; }
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float x = xr[i]; sum += x * x; }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v2 = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v2 += __shfl_down_sync(0xffffffff, v2, o);
        if (tid == 0) s[0] = v2;
    }
    __syncthreads();
    // A family that has NO norm for this segment passes a NULL weight (dense llama/mistral
    // has no per-head QK norm). Null means pass the row through untouched: an all-ones weight
    // would NOT be the identity, because RMSNorm still rescales the vector.
    const bool do_norm = (w != nullptr);
    float scale = do_norm ? rsqrtf(s[0] / ncols + eps) : 1.0f;
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = do_norm ? (xr[i] * scale * w[i]) : xr[i];
}

// ---- gemma4: dst = (a + b) * c — the layer-tail residual add + layer_output_scale in one
// launch. Same IEEE add-then-multiply as add_f32 followed by scale_f32. ----
extern "C" __global__ void add_scale_f32(const float* __restrict__ a, const float* __restrict__ b,
                                         float c, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = (a[i] + b[i]) * c;
}

// ---- gemma4 R4: final-logit softcap, y = cap * tanh(y / cap), in place. ----
extern "C" __global__ void softcap_f32(float* __restrict__ y, float cap, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = cap * tanhf(y[i] / cap);
}

// ---- gemma4: suppress-token mask — y[row][ids[j]] = -inf for every logits row, so every
// downstream consumer (host/device argmax, sampler) inherits the model card's forbidden ids. ----
extern "C" __global__ void mask_ids_rows_f32(float* __restrict__ y, const int* __restrict__ ids,
                                             int n_ids, int n_vocab, int t) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_ids * t) y[(size_t)(i / n_ids) * n_vocab + ids[i % n_ids]] = -INFINITY;
}

// ---- gemma4: residual add + layer scale + NEXT layer's attn_norm in one launch.
// res = (a+b)*c (add_scale_f32 verbatim); dst = rms_norm(res, w) (rms_norm_f32 verbatim). ----
extern "C" __global__ void add_scale_rms_norm_f32(const float* __restrict__ a, const float* __restrict__ b,
                                                  float c, const float* __restrict__ w,
                                                  float* __restrict__ res, float* __restrict__ dst,
                                                  int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float v = (ar[i] + br[i]) * c;
        rr[i] = v;
        sum += v * v;
    }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    for (int i = tid; i < ncols; i += blockDim.x) dr[i] = rr[i] * scale * w[i];
}

// ---- gemma4: residual add + the THREE attn_out norms in one launch. Per row: res = a + b
// (stored), s = rsqrtf(sum(res^2) / ncols + eps) from one strided sum and a two-level warp
// shuffle reduction, then d_k[i] = (res[i] * s) * w_k[i] for k = 0, 1, 2. ----
extern "C" __global__ void add_rms_norm3_f32(const float* __restrict__ a, const float* __restrict__ b,
                                             const float* __restrict__ w0, const float* __restrict__ w1,
                                             const float* __restrict__ w2,
                                             float* __restrict__ res,
                                             float* __restrict__ d0, float* __restrict__ d1,
                                             float* __restrict__ d2, int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float v = ar[i] + br[i];
        rr[i] = v;
        sum += v * v;
    }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    float* o0 = d0 + (size_t)row * ncols;
    float* o1 = d1 + (size_t)row * ncols;
    float* o2 = d2 + (size_t)row * ncols;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float xh = rr[i] * scale;
        o0[i] = xh * w0[i];
        o1[i] = xh * w1[i];
        o2[i] = xh * w2[i];
    }
}

// ---- gemma4: residual add + layer scale + next attn_norm EMITTED q8_1 (the mixer input is
// consumed only by quantized matmuls). res = (a+b)*c; norm chain = rms_norm_f32; quantize
// epilogue = rms_norm_q8_1's warp-per-4-blocks float4 form (bit-identical to quantize_q8_1). ----
extern "C" __global__ void add_scale_rms_norm_q8_1(const float* __restrict__ a, const float* __restrict__ b,
                                                   float c, const float* __restrict__ w,
                                                   float* __restrict__ res,
                                                   signed char* __restrict__ out_q, float* __restrict__ out_d,
                                                   int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    int nblk = ncols / 32;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float v = (ar[i] + br[i]) * c;
        rr[i] = v;
        sum += v * v;
    }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    int lane = tid & 31;
    const float4* x4 = (const float4*)rr;
    const float4* w4 = (const float4*)w;
    for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
        int i4 = quad * 32 + lane;
        float4 xv = x4[i4];
        float4 wv = w4[i4];
        float4 v = make_float4((xv.x * scale) * wv.x, (xv.y * scale) * wv.y,
                               (xv.z * scale) * wv.z, (xv.w * scale) * wv.w);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        char4 qv = make_char4((signed char)__float2int_rn(v.x * id), (signed char)__float2int_rn(v.y * id),
                              (signed char)__float2int_rn(v.z * id), (signed char)__float2int_rn(v.w * id));
        ((char4*)base_q)[i4] = qv;
        if ((lane & 7) == 0) base_d[quad * 4 + (lane >> 3)] = d;
    }
}

// ---- E4B glue fusion (2026-07-12): rms-normalize `a` FIRST (the PLE tail's post_norm of y),
// then the add_scale_rms_norm_q8_1 program verbatim on (a_normed, b). Replaces the separate
// rms_norm_f32(y) launch per layer. Two full-row reductions, one launch. ----
extern "C" __global__ void rms_pre_add_scale_rms_norm_q8_1(
        const float* __restrict__ a, const float* __restrict__ wa,
        const float* __restrict__ b,
        float c, const float* __restrict__ w,
        float* __restrict__ res,
        signed char* __restrict__ out_q, float* __restrict__ out_d,
        int ncols, float eps) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    int nblk = ncols / 32;
    __shared__ float s[128];
    // SINGLE-PHASE reductions (wave 4): four simultaneous sums in one pass —
    //   S1 = sum(a^2)            -> ascale
    //   S2 = sum((a*wa)^2), S3 = sum(a*wa*b), S4 = sum(b^2)
    // then sum(v^2) with v = (a*ascale*wa + b)*c expands ALGEBRAICALLY to
    //   c^2 * (ascale^2*S2 + 2*ascale*S3 + S4)
    // — one barrier round instead of two full reduction phases. FP-order differs from the
    // sequential two-phase form (expansion rounding); the argmax/chat gates arbitrate.
    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f, s4 = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float a0 = ar[i]; float b0 = br[i]; float awa = a0 * wa[i];
        s1 += a0 * a0; s2 += awa * awa; s3 += awa * b0; s4 += b0 * b0;
    }
    for (int o = 16; o > 0; o >>= 1) {
        s1 += __shfl_down_sync(0xffffffff, s1, o);
        s2 += __shfl_down_sync(0xffffffff, s2, o);
        s3 += __shfl_down_sync(0xffffffff, s3, o);
        s4 += __shfl_down_sync(0xffffffff, s4, o);
    }
    int wid = tid >> 5;
    if ((tid & 31) == 0) { s[wid] = s1; s[32 + wid] = s2; s[64 + wid] = s3; s[96 + wid] = s4; }
    __syncthreads();
    if (tid < 32) {
        int nw = (blockDim.x + 31) / 32;
        float v1 = (tid < nw) ? s[tid] : 0.0f;
        float v2 = (tid < nw) ? s[32 + tid] : 0.0f;
        float v3 = (tid < nw) ? s[64 + tid] : 0.0f;
        float v4 = (tid < nw) ? s[96 + tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) {
            v1 += __shfl_down_sync(0xffffffff, v1, o);
            v2 += __shfl_down_sync(0xffffffff, v2, o);
            v3 += __shfl_down_sync(0xffffffff, v3, o);
            v4 += __shfl_down_sync(0xffffffff, v4, o);
        }
        if (tid == 0) { s[0] = v1; s[1] = v2; s[2] = v3; s[3] = v4; }
    }
    __syncthreads();
    float ascale = rsqrtf(s[0] / ncols + eps);
    float sumv2 = c * c * (ascale * ascale * s[1] + 2.0f * ascale * s[2] + s[3]);
    float scale = rsqrtf(sumv2 / ncols + eps);
    // store pass: rr written here (the reduction pass no longer writes it).
    for (int i = tid; i < ncols; i += blockDim.x) {
        float an = (ar[i] * ascale) * wa[i];
        rr[i] = (an + br[i]) * c;
    }
    __syncthreads();
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    int lane = tid & 31;
    const float4* x4 = (const float4*)rr;
    const float4* w4 = (const float4*)w;
    for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
        int i4 = quad * 32 + lane;
        float4 xv = x4[i4];
        float4 wv = w4[i4];
        float4 v = make_float4((xv.x * scale) * wv.x, (xv.y * scale) * wv.y,
                               (xv.z * scale) * wv.z, (xv.w * scale) * wv.w);
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        char4 qv = make_char4((signed char)__float2int_rn(v.x * id), (signed char)__float2int_rn(v.y * id),
                              (signed char)__float2int_rn(v.z * id), (signed char)__float2int_rn(v.w * id));
        ((char4*)base_q)[i4] = qv;
        if ((lane & 7) == 0) base_d[quad * 4 + (lane >> 3)] = d;
    }
}

// ---- gemma4: residual add + the three attn_out norms with TWO outputs emitted q8_1
// (zsh -> the quantized gate/up pair input; moe_in -> the quantized expert input) and the
// router input f32. Per row: res = a + b and s exactly as add_rms_norm3_f32 computes them;
// out1[i] = (res[i] * s) * w1[i] in f32; outputs 0 and 2 quantize v = (res[i] * s) * w_k[i]
// with quantize_q8_1's per-32-block arithmetic (amax over the block, d = amax / 127,
// id = d > 0 ? 1 / d : 0, q = __float2int_rn(v * id)), one warp per four blocks. ----
extern "C" __global__ void add_rms_norm3_q8z_f32(const float* __restrict__ a, const float* __restrict__ b,
                                                 const float* __restrict__ w0, const float* __restrict__ w1,
                                                 const float* __restrict__ w2,
                                                 float* __restrict__ res,
                                                 signed char* __restrict__ q0, float* __restrict__ d0,
                                                 float* __restrict__ out1,
                                                 signed char* __restrict__ q2, float* __restrict__ d2,
                                                 int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* ar = a + (size_t)row * ncols;
    const float* br = b + (size_t)row * ncols;
    float* rr = res + (size_t)row * ncols;
    int nblk = ncols / 32;
    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) {
        float v = ar[i] + br[i];
        rr[i] = v;
        sum += v * v;
    }
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    // f32 router output (plain rms_norm write)
    float* o1 = out1 + (size_t)row * ncols;
    for (int i = tid; i < ncols; i += blockDim.x) o1[i] = rr[i] * scale * w1[i];
    // q8 outputs: the rms_norm_q8_1 warp-per-4-blocks float4 epilogue, once per weight vector.
    int lane = tid & 31;
    const float4* x4 = (const float4*)rr;
    {
        signed char* bq = q0 + (size_t)row * ncols;
        float* bd = d0 + (size_t)row * nblk;
        const float4* w4 = (const float4*)w0;
        for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
            int i4 = quad * 32 + lane;
            float4 xv = x4[i4];
            float4 wv = w4[i4];
            float4 v = make_float4((xv.x * scale) * wv.x, (xv.y * scale) * wv.y,
                                   (xv.z * scale) * wv.z, (xv.w * scale) * wv.w);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            float d = amax / 127.0f;
            float id = d > 0.0f ? 1.0f / d : 0.0f;
            char4 qv = make_char4((signed char)__float2int_rn(v.x * id), (signed char)__float2int_rn(v.y * id),
                                  (signed char)__float2int_rn(v.z * id), (signed char)__float2int_rn(v.w * id));
            ((char4*)bq)[i4] = qv;
            if ((lane & 7) == 0) bd[quad * 4 + (lane >> 3)] = d;
        }
    }
    {
        signed char* bq = q2 + (size_t)row * ncols;
        float* bd = d2 + (size_t)row * nblk;
        const float4* w4 = (const float4*)w2;
        for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
            int i4 = quad * 32 + lane;
            float4 xv = x4[i4];
            float4 wv = w4[i4];
            float4 v = make_float4((xv.x * scale) * wv.x, (xv.y * scale) * wv.y,
                                   (xv.z * scale) * wv.z, (xv.w * scale) * wv.w);
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            float d = amax / 127.0f;
            float id = d > 0.0f ? 1.0f / d : 0.0f;
            char4 qv = make_char4((signed char)__float2int_rn(v.x * id), (signed char)__float2int_rn(v.y * id),
                                  (signed char)__float2int_rn(v.z * id), (signed char)__float2int_rn(v.w * id));
            ((char4*)bq)[i4] = qv;
            if ((lane & 7) == 0) bd[quad * 4 + (lane >> 3)] = d;
        }
    }
}

// ---- gemma4: q AND k roped in ONE launch (two segments on grid.x; per-row math =
// rope_neox_f32 / rope_neox_ff_f32 verbatim; ff = nullptr -> plain). ----
extern "C" __global__ void rope_neox2_f32(float* __restrict__ q, float* __restrict__ k,
                                          const int* __restrict__ pos,
                                          int head_dim, int n_dims, int nh_q, int nh_k,
                                          int n_tokens, float theta_scale, float freq_scale,
                                          const float* __restrict__ ff) {
    int hd2 = head_dim / 2;
    int j = threadIdx.x;
    if (j >= hd2) return;
    int hr = blockIdx.x;
    int total_q = nh_q * n_tokens;
    float* base; int tok;
    if (hr < total_q) { base = q + (size_t)hr * head_dim; tok = hr / nh_q; }
    else { int r = hr - total_q; base = k + (size_t)r * head_dim; tok = r / nh_k; }
    int half = n_dims / 2;
    if (j >= half) return;
    float theta = (float)pos[tok] * powf(theta_scale, (float)j) * freq_scale;
    if (ff) theta = (float)pos[tok] * powf(theta_scale, (float)j) / ff[j] * freq_scale;
    float c = cosf(theta), sn = sinf(theta);
    float x0 = base[j];
    float x1 = base[j + half];
    base[j]        = x0 * c - x1 * sn;
    base[j + half] = x0 * sn + x1 * c;
}

// bf16-emit twin (31B glue lane 2026-07-23): identical rope math + stores, ALSO emits the
// post-rope values as bf16 (the exact __float2bfloat16 the FA pre-converter applied) — the FA
// operands come out of this launch, killing the separate q/k f32->bf16 convert + re-read.
extern "C" __global__ void rope_neox2_bf16e_f32(float* __restrict__ q, float* __restrict__ k,
                                          __nv_bfloat16* __restrict__ qb, __nv_bfloat16* __restrict__ kb,
                                          const int* __restrict__ pos,
                                          int head_dim, int n_dims, int nh_q, int nh_k,
                                          int n_tokens, float theta_scale, float freq_scale,
                                          const float* __restrict__ ff) {
    int hd2 = head_dim / 2;
    int j = threadIdx.x;
    if (j >= hd2) return;
    int hr = blockIdx.x;
    int total_q = nh_q * n_tokens;
    float* base; __nv_bfloat16* baseb; int tok;
    if (hr < total_q) { base = q + (size_t)hr * head_dim; baseb = qb + (size_t)hr * head_dim; tok = hr / nh_q; }
    else { int r = hr - total_q; base = k + (size_t)r * head_dim; baseb = kb + (size_t)r * head_dim; tok = r / nh_k; }
    int half = n_dims / 2;
    if (j >= half) return;
    float theta = (float)pos[tok] * powf(theta_scale, (float)j) * freq_scale;
    if (ff) theta = (float)pos[tok] * powf(theta_scale, (float)j) / ff[j] * freq_scale;
    float c = cosf(theta), sn = sinf(theta);
    float x0 = base[j];
    float x1 = base[j + half];
    float y0 = x0 * c - x1 * sn;
    float y1 = x0 * sn + x1 * c;
    base[j]        = y0;
    base[j + half] = y1;
    baseb[j]        = __float2bfloat16(y0);
    baseb[j + half] = __float2bfloat16(y1);
}

// ---- tiny async setters/packers (gemma spec round: zero host-memory transfers) ----
// gemma4-E4B: gather layer il's per-layer-input rows out of the [t][n_layer][n_epl] prologue
// buffer into a dense [t][n_epl] operand (row t at src offset (t*stride + off)).
extern "C" __global__ void copy_rows_strided_f32(
        const float* __restrict__ src, float* __restrict__ dst,
        int row_elems, int n_rows, long src_stride, long src_off) {
    int r = blockIdx.y;
    if (r >= n_rows) return;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < row_elems; j += gridDim.x * blockDim.x)
        dst[(size_t)r * row_elems + j] = src[(size_t)r * src_stride + src_off + j];
}

// Place dense [row][row_elems] source rows into one column range of a strided destination.
// This is the byte-preserving inverse of copy_rows_strided_f32 and performs no arithmetic.
extern "C" __global__ void place_rows_strided_f32(
        const float* __restrict__ src, float* __restrict__ dst,
        int row_elems, int n_rows, long dst_stride, long dst_off) {
    int r = blockIdx.y;
    if (r >= n_rows) return;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < row_elems; j += gridDim.x * blockDim.x)
        dst[(size_t)r * dst_stride + dst_off + j] = src[(size_t)r * row_elems + j];
}

extern "C" __global__ void u32_set_k(unsigned int* __restrict__ dst, unsigned int v, int idx) {
    dst[idx] = v;
}

// FR-Spec trim id translate (gemma async draft round): buf[idx] holds a TRIM-space argmax --
// map it to the full-vocab token id in place (d2t = ranked-id table). Single-slot, async.
// An id at or past the table (the argmax's no-candidate id) maps to that id, 0x7fffffff.
extern "C" __global__ void u32_map_k(unsigned int* __restrict__ buf,
                                     const unsigned int* __restrict__ map, int idx, int map_len) {
    const unsigned int v = buf[idx];
    buf[idx] = v < (unsigned int)map_len ? map[v] : 0x7fffffffu;
}

// pos-row fill from a device counter: dst[i] = ctr[0] + i (verify-stream rope positions —
// no host pos value; one launch per verify).
extern "C" __global__ void i32_iota_from(const int* __restrict__ ctr, int* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = ctr[0] + i;
}

// i32 twin (device-len counters, graph arc): async single-slot store, value rides the arg.
extern "C" __global__ void i32_set_k(int* dst, int v, int idx) {
    if (threadIdx.x == 0 && blockIdx.x == 0) dst[idx] = v;
}
// pack: out[0..n1) = a[off_a..], out[n1..n1+n2) = b[0..n2) (single dtoh follows).
extern "C" __global__ void u32_pack2(const unsigned int* __restrict__ a, int off_a, int n1,
                                     const unsigned int* __restrict__ b, int n2,
                                     unsigned int* __restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n1) out[i] = a[off_a + i];
    else if (i < n1 + n2) out[i] = b[i - n1];
}

// ---- gemma4 R1: GELU(tanh approx) * up GLU epilogue. Constants = ggml's GELU_COEF_A /
// SQRT_2_OVER_PI so the activation matches llama.cpp's CUDA gelu op float-for-float. ----
extern "C" __global__ void gelu_tanh_mul_f32(const float* __restrict__ gate, const float* __restrict__ up,
                                             float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = gate[i];
        float t = tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x));
        dst[i] = 0.5f * x * (1.0f + t) * up[i];
    }
}

// ---- E4B/gemma glue fusion (2026-07-12): GELU(tanh)*up with the activation EMITTED q8_1
// (per-32-block amax quantize, bit-identical to quantize_q8_1's rounding — the add_scale
// emit epilogue's program). The down/proj matmul then rides matmul_pre: one launch replaces
// gelu_tanh_mul_f32 + quantize_q8_1. Row-major [nrows, ncols]; ncols % 128 == 0. ----
extern "C" __global__ void gelu_tanh_mul_q8_1(const float* __restrict__ gate,
                                              const float* __restrict__ up,
                                              float* __restrict__ act,
                                              signed char* __restrict__ out_q,
                                              float* __restrict__ out_d,
                                              int ncols) {
    MEMRA_PDL_ENTRY();
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int nblk = ncols / 32;
    const float* gr = gate + (size_t)row * ncols;
    const float* ur = up + (size_t)row * ncols;
    float* arow = act + (size_t)row * ncols;
    signed char* base_q = out_q + (size_t)row * ncols;
    float* base_d = out_d + (size_t)row * nblk;
    for (int quad = tid >> 5; quad < nblk / 4; quad += blockDim.x >> 5) {
        int i4 = quad * 32 + lane;   // float4 index
        const float4 g4 = ((const float4*)gr)[i4];
        const float4 u4 = ((const float4*)ur)[i4];
        float vx[4] = {g4.x, g4.y, g4.z, g4.w};
        float ux[4] = {u4.x, u4.y, u4.z, u4.w};
        float o[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            float x = vx[e];
            float t = tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x));
            o[e] = 0.5f * x * (1.0f + t) * ux[e];
        }
        ((float4*)arow)[i4] = make_float4(o[0], o[1], o[2], o[3]);
        float amax = fmaxf(fmaxf(fabsf(o[0]), fabsf(o[1])), fmaxf(fabsf(o[2]), fabsf(o[3])));
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float d = amax / 127.0f;
        float id = d > 0.0f ? 1.0f / d : 0.0f;
        char4 qv = make_char4((signed char)__float2int_rn(o[0] * id), (signed char)__float2int_rn(o[1] * id),
                              (signed char)__float2int_rn(o[2] * id), (signed char)__float2int_rn(o[3] * id));
        ((char4*)base_q)[i4] = qv;
        if ((lane & 7) == 0) base_d[quad * 4 + (lane >> 3)] = d;
    }
}

// ---- gemma4 R9: RoPE NEOX with per-dim freq factors (rope_freqs.weight, global layers).
// theta = pos * base^(-2j/d) / ff[j] (llama rope_ext freq_factors semantics, freq_scale = 1). ----
extern "C" __global__ void rope_neox_ff_f32(float* __restrict__ x, const int* __restrict__ pos,
                                            int head_dim, int n_dims, int n_heads,
                                            float theta_scale, float freq_scale,
                                            const float* __restrict__ ff) {
    int hd2 = head_dim / 2;
    int j = threadIdx.x;
    if (j >= hd2) return;
    int hr = blockIdx.x;
    int tok = hr / n_heads;
    float* base = x + (size_t)hr * head_dim;
    int half = n_dims / 2;
    if (j >= half) return;
    float theta = (float)pos[tok] * powf(theta_scale, (float)j) / ff[j] * freq_scale;
    float c = cosf(theta), s = sinf(theta);
    float x0 = base[j];
    float x1 = base[j + half];
    base[j]        = x0 * c - x1 * s;
    base[j + half] = x0 * s + x1 * c;
}

// ---- rope_neox_ff + the YaRN attention factor (qwen4_exp long-context lane):
// cos/sin scaled by mscale = 0.1*ln(factor)+1 (transformers `attention_scaling`), ff =
// per-pair frequency divisors (memra-gguf yarn_frequency_divisors). With ff = ones and
// mscale = 1.0 this reproduces rope_neox_f32 BIT-IDENTICALLY (x/1.0 and x*1.0 are exact) —
// the factor-1.0 identity gate rides on that. ----
extern "C" __global__ void rope_neox_ffm_f32(float* __restrict__ x, const int* __restrict__ pos,
                                             int head_dim, int n_dims, int n_heads,
                                             float theta_scale, float freq_scale,
                                             const float* __restrict__ ff, float mscale) {
    int hd2 = head_dim / 2;
    int j = threadIdx.x;
    if (j >= hd2) return;
    int hr = blockIdx.x;
    int tok = hr / n_heads;
    float* base = x + (size_t)hr * head_dim;
    int half = n_dims / 2;
    if (j >= half) return;
    float theta = (float)pos[tok] * powf(theta_scale, (float)j) / ff[j] * freq_scale;
    float c = cosf(theta) * mscale, s = sinf(theta) * mscale;
    float x0 = base[j];
    float x1 = base[j + half];
    base[j]        = x0 * c - x1 * s;
    base[j + half] = x0 * s + x1 * c;
}

// ---- elementwise ----
// float4-vectorized (H100 sweep 2026-07-26: scalar version ran 43us at m=512 ffn width vs a
// ~20us BW floor). Same op per element, same order — BIT-IDENTICAL to the scalar form; the
// tail loop covers n % 4 (thread grid covers ceil(n/4) lanes of 4).
extern "C" __global__ void silu_mul_f32(const float* __restrict__ gate, const float* __restrict__ up,
                                        float* __restrict__ dst, int n) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i4 * 4;
    if (base + 3 < n) {
        float4 g = *(const float4*)(gate + base);
        float4 u = *(const float4*)(up + base);
        float4 o;
        o.x = (g.x / (1.0f + expf(-g.x))) * u.x;
        o.y = (g.y / (1.0f + expf(-g.y))) * u.y;
        o.z = (g.z / (1.0f + expf(-g.z))) * u.z;
        o.w = (g.w / (1.0f + expf(-g.w))) * u.w;
        *(float4*)(dst + base) = o;
    } else {
        for (int i = base; i < n; i++) {
            float g = gate[i];
            dst[i] = (g / (1.0f + expf(-g))) * up[i];
        }
    }
}
// f16out twin (task #17, nsys round-26 gap anatomy): the SwiGLU epilogue also emits the fp16
// GEMM operand for the down projection, removing the standalone memra_f16_cvt pass (a full extra
// HBM read+write of act). BIT-IDENTICAL class: dst gets the same floats as silu_mul_f32 and
// dst16[i] = __float2half(dst[i]) == exactly what memra_f16_cvt_kernel would have emitted.
extern "C" __global__ void silu_mul_f16out_f32(const float* __restrict__ gate, const float* __restrict__ up,
                                               float* __restrict__ dst, __half* __restrict__ dst16, int n) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i4 * 4;
    if (base + 3 < n) {
        float4 g = *(const float4*)(gate + base);
        float4 u = *(const float4*)(up + base);
        float4 o;
        o.x = (g.x / (1.0f + expf(-g.x))) * u.x;
        o.y = (g.y / (1.0f + expf(-g.y))) * u.y;
        o.z = (g.z / (1.0f + expf(-g.z))) * u.z;
        o.w = (g.w / (1.0f + expf(-g.w))) * u.w;
        *(float4*)(dst + base) = o;
        __half2* h2 = (__half2*)(dst16 + base);
        h2[0] = __halves2half2(__float2half(o.x), __float2half(o.y));
        h2[1] = __halves2half2(__float2half(o.z), __float2half(o.w));
    } else {
        for (int i = base; i < n; i++) {
            float g = gate[i];
            float o = (g / (1.0f + expf(-g))) * up[i];
            dst[i] = o;
            dst16[i] = __float2half(o);
        }
    }
}
// FFN SwiGLU epilogue fusion (RANK3 LEVER 2). Folds the per-tensor NVFP4 macro-scale of the gate
// and up matmuls INTO the silu*mul, removing the two separate `scale_f32` launches per dense FFN
// layer. BIT-IDENTICAL to scale_f32(gate,gs); scale_f32(up,us); silu_mul_f32(gate,up,dst): same
// float ops in the same order — multiply by scale, then silu(g'), then multiply by up'. For
// non-NVFP4 weights gs==us==1.0, so this reduces exactly to silu_mul_f32.
extern "C" __global__ void silu_mul_scaled_f32(const float* __restrict__ gate, const float* __restrict__ up,
                                               float gs, float us, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float g = gate[i] * gs; dst[i] = (g / (1.0f + expf(-g))) * (up[i] * us); }
}
// swigluoai (MiniMax-M3 / GPT-OSS): clamped SwiGLU. Math 1:1 vs llama.cpp
// ggml_cuda_op_swiglu_oai_single (unary.cuh:107): gate clamps ABOVE only, up clamps both sides,
// swish uses alpha inside the sigmoid, and the linear term is (1 + up). gs/us fold the NVFP4
// per-tensor macro-scales exactly like silu_mul_scaled_f32 (gs==us==1.0 for non-NVFP4).
extern "C" __global__ void swigluoai_mul_scaled_f32(const float* __restrict__ gate, const float* __restrict__ up,
                                                    float gs, float us, float alpha, float limit,
                                                    float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = fminf(gate[i] * gs, limit);
        float g = fmaxf(fminf(up[i] * us, limit), -limit);
        dst[i] = (x / (1.0f + expf(-x * alpha))) * (1.0f + g);
    }
}
// RANK2 LEVER (q8_1 quant-fold): FFN SwiGLU epilogue that ALSO emits the q8_1 quantization of its
// own output, so ffn_down's activation is produced pre-quantized and the standalone quantize_q8_1
// launch is removed (1 fewer launch + no f32 `act` HBM round-trip per dense FFN layer). The down-proj
// activation has EXACTLY ONE consumer (ffn_down's matvec), so folding the quant into the producer is
// free — silu*mul already touches every element once; here each thread owns one 32-block, computes
// its 32 silu*mul values, finds amax over the block, and writes q8_1 (aq int8 + ad f32 scale).
// BIT-IDENTICAL q8_1 to scale->silu_mul->quantize_q8_1: same float silu*mul (g*gs, up*us), same
// d=amax/127, same id=1/d, same __float2int_rn rounding. n must be a multiple of 32 (n_ff always is).
// WARP-PER-BLOCK (decode elementwise-soup fix, ncu 2026-07-03): lane j of a warp owns element j of
// one 32-block -> fully coalesced 128B gate/up reads + 32B q8 writes. The old thread-owns-block form
// read 32 SEQUENTIAL floats per thread (32-way uncoalesced) on a nblk-thread grid (384 threads for
// n_ff=12288) and measured 22.7us vs ~0.15us of actual DRAM traffic. amax via __shfl_xor max is
// order-independent (max is associative+commutative) -> d and every q8 value stay BIT-IDENTICAL.
extern "C" __global__ void silu_mul_scaled_q8_1(
        const float* __restrict__ gate, const float* __restrict__ up, float gs, float us,
        signed char* __restrict__ out_q, float* __restrict__ out_d, int n) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;   // global 32-block index
    int lane = threadIdx.x & 31;
    int nblk = n / 32;
    if (warp >= nblk) return;
    int i = warp * 32 + lane;
    float g = gate[i] * gs;
    float r = (g / (1.0f + expf(-g))) * (up[i] * us);   // silu(g)*up, bit-identical
    float amax = fabsf(r);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float d = amax / 127.0f;
    float id = d > 0.0f ? 1.0f / d : 0.0f;
    out_q[i] = (signed char)__float2int_rn(r * id);
    if (lane == 0) out_d[warp] = d;
}

// float4-vectorized (elementwise -> bit-identical; H100 sweep 2026-07-26). Tail in-kernel.
// MOE TAIL FUSION M1: (acc0 + acc1) + sh in ONE launch — the direct-join add and the
// shexp-overlap apply were adjacent elementwise launches on e's stream. Per element the
// sequence is exactly [a+b] then [+ sh*1.0] (the add_scaled_rows program with scale[0]=1
// folded), so the values are BIT-IDENTICAL to the split pair.
extern "C" __global__ void add3_f32(const float* __restrict__ a, const float* __restrict__ b,
                                    const float* __restrict__ sh, const float* __restrict__ scale,
                                    float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        // Exact split-pair ops: add_f32's plain add, then add_scaled_rows' contracted
        // mul-add (nvcc -fmad turns `dst += src*scale` into one FMA) — forced with
        // intrinsics so this kernel cannot round differently from the pair it replaces.
        float v = __fadd_rn(a[i], b[i]);
        dst[i] = __fmaf_rn(sh[i], scale[0], v);
    }
}

extern "C" __global__ void add_f32(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ dst, int n) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base + 3 < n) {
        float4 x = *(const float4*)(a + base);
        float4 y = *(const float4*)(b + base);
        *(float4*)(dst + base) = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
    } else {
        for (int i = base; i < n; i++) dst[i] = a[i] + b[i];
    }
}
// y[i] *= s. NVFP4 per-tensor macro-scale broadcast over the whole matmul output.
extern "C" __global__ void scale_f32(float* __restrict__ y, float s, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= s;
}
// MEMRA_FULL_PREC dequant-on-use: expand a bf16-resident matmul weight (u16 LE, upper 16 bits of
// f32) to a transient f32 scratch that feeds the SAME cuBLASLt f32 GEMV the Float arm uses. This is
// bit-identical to the load-time bf16->f32 dequant (dequant::bf16_to_f32), just deferred to keep
// VRAM at 2 B/w resident instead of 4.
extern "C" __global__ void bf16_to_f32(const unsigned short* __restrict__ in,
                                       float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float(((unsigned int)in[i]) << 16);
}
extern "C" __global__ void mul_f32(const float* __restrict__ a, const float* __restrict__ b,
                                   float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] * b[i];
}

// ---- naive SDPA for one token-batch, GQA, causal. Correctness oracle (no flash). ----
// Q: [head_dim, n_head, T], K/V: [head_dim, n_head_kv, T_kv]. out: [head_dim, n_head, T].
// One block per (head, query-token). threads cooperate over T_kv. Scores in smem.
extern "C" __global__ void sdpa_naive_f32(const float* __restrict__ Q, const float* __restrict__ K,
                                          const float* __restrict__ V, float* __restrict__ O,
                                          int head_dim, int n_head, int n_head_kv, int T, int T_kv,
                                          float scale, int causal) {
    int head = blockIdx.x;
    int qt = blockIdx.y;                 // query token index (0..T-1)
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);   // GQA mapping
    int tid = threadIdx.x;
    extern __shared__ float scores[];    // [T_kv]

    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;
    // query absolute position = (T_kv - T) + qt  (kv holds past + current)
    int q_pos = (T_kv - T) + qt;

    // scores[t] = scale * dot(q, K[:,kv_head,t])
    for (int t = tid; t < T_kv; t += blockDim.x) {
        const float* k = K + ((size_t)t * n_head_kv + kv_head) * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * k[d];
        acc *= scale;
        if (causal && t > q_pos) acc = -1e30f;
        scores[t] = acc;
    }
    __syncthreads();
    // softmax over scores[0..T_kv) — single thread for simplicity (T_kv small in M0 tests)
    __shared__ float red[1];
    if (tid == 0) {
        float mx = -1e30f;
        for (int t = 0; t < T_kv; t++) mx = fmaxf(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < T_kv; t++) { float e = expf(scores[t] - mx); scores[t] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int t = 0; t < T_kv; t++) scores[t] *= inv;
        red[0] = 0.0f;
    }
    __syncthreads();
    // out[d] = sum_t scores[t] * V[d,kv_head,t]
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T_kv; t++) {
            const float* v = V + ((size_t)t * n_head_kv + kv_head) * head_dim;
            acc += scores[t] * v[d];
        }
        o[d] = acc;
    }
}

// Global-memory-scores twin of sdpa_naive_f32 (lane/hermes-perf-fixes, 2026-08-23). The smem
// kernel's T_kv*4-byte dynamic shared memory exceeds the 48KB launch bound past T_kv=12288 —
// the measured dspark/full-attn long-ctx crash class (DFLASH2-EVAL B2's non-windowed sibling;
// the windowed layers got sdpa_naive_w_lo, the PLAIN full-attn path had nothing). Same loop
// structure, same reduction order, same single-thread softmax — only the scores row lives in
// a caller-provided [n_head * T * T_kv] f32 workspace instead of shared memory, so the output
// is BYTE-IDENTICAL to sdpa_naive_f32 wherever both launch (kernel_check pins it) and the
// launch bound disappears. __threadfence_block + __syncthreads reproduce the smem kernel's
// intra-block visibility ordering for the gmem row.
extern "C" __global__ void sdpa_naive_gmem_f32(const float* __restrict__ Q, const float* __restrict__ K,
                                               const float* __restrict__ V, float* __restrict__ O,
                                               float* __restrict__ SC,
                                               int head_dim, int n_head, int n_head_kv, int T, int T_kv,
                                               float scale, int causal) {
    int head = blockIdx.x;
    int qt = blockIdx.y;                 // query token index (0..T-1)
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);   // GQA mapping
    int tid = threadIdx.x;
    float* scores = SC + ((size_t)qt * n_head + head) * (size_t)T_kv;   // [T_kv]

    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;
    // query absolute position = (T_kv - T) + qt  (kv holds past + current)
    int q_pos = (T_kv - T) + qt;

    // scores[t] = scale * dot(q, K[:,kv_head,t])
    for (int t = tid; t < T_kv; t += blockDim.x) {
        const float* k = K + ((size_t)t * n_head_kv + kv_head) * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * k[d];
        acc *= scale;
        if (causal && t > q_pos) acc = -1e30f;
        scores[t] = acc;
    }
    __threadfence_block();
    __syncthreads();
    // softmax over scores[0..T_kv) — single thread, exactly the smem kernel's order
    if (tid == 0) {
        float mx = -1e30f;
        for (int t = 0; t < T_kv; t++) mx = fmaxf(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < T_kv; t++) { float e = expf(scores[t] - mx); scores[t] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int t = 0; t < T_kv; t++) scores[t] *= inv;
    }
    __threadfence_block();
    __syncthreads();
    // out[d] = sum_t scores[t] * V[d,kv_head,t]
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T_kv; t++) {
            const float* v = V + ((size_t)t * n_head_kv + kv_head) * head_dim;
            acc += scores[t] * v[d];
        }
        o[d] = acc;
    }
}

// Windowed twin of sdpa_naive_f32 (gemma4 R6 SWA): additionally masks keys OLDER than
// q_pos - (window-1) — llama's sliding-window mask (window keys incl self). window <= 0 = none.
extern "C" __global__ void sdpa_naive_w_f32(const float* __restrict__ Q, const float* __restrict__ K,
                                            const float* __restrict__ V, float* __restrict__ O,
                                            int head_dim, int n_head, int n_head_kv, int T, int T_kv,
                                            float scale, int causal, int window) {
    int head = blockIdx.x;
    int qt = blockIdx.y;
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);
    int tid = threadIdx.x;
    extern __shared__ float scores[];
    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;
    int q_pos = (T_kv - T) + qt;
    for (int t = tid; t < T_kv; t += blockDim.x) {
        const float* k = K + ((size_t)t * n_head_kv + kv_head) * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * k[d];
        acc *= scale;
        if (causal && t > q_pos) acc = -1e30f;
        if (window > 0 && t < q_pos - (window - 1)) acc = -1e30f;
        scores[t] = acc;
    }
    __syncthreads();
    __shared__ float red[1];
    if (tid == 0) {
        float mx = -1e30f;
        for (int t = 0; t < T_kv; t++) mx = fmaxf(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < T_kv; t++) { float e = expf(scores[t] - mx); scores[t] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int t = 0; t < T_kv; t++) scores[t] *= inv;
        red[0] = 0.0f;
    }
    __syncthreads();
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T_kv; t++) {
            const float* v = V + ((size_t)t * n_head_kv + kv_head) * head_dim;
            acc += scores[t] * v[d];
        }
        o[d] = acc;
    }
}

// DFlash2 grouped dynamic causal conv (z-lab reference _grouped_dynamic_convolve;
// DFLASH2-EVAL-20260820.md §2.1): a causal ksize-tap depthwise conv over the BLOCK rows
// (block-local — row 0 zero-pads its missing predecessors) with a per-channel BASE
// kernel plus a per-position per-GROUP dynamic coefficient:
//   out[p,c] = sum_{o < ksize, o <= p}
//       (BASE[half][o][c] + DYN[p][half][o][c/group_size]) * X[p-o][c]
// `half` selects the module's prepare (0: convolves the sublayer INPUT) vs finish
// (1: convolves the sublayer OUTPUT) application; BOTH halves ride the same DYN
// projection, computed from the pre-conv input rows.
// X/OUT: [rows, hidden]; DYN: [rows, 2*ksize*groups] (row-major view of
// [rows, 2, ksize, groups]); BASE: [2, ksize, hidden] flattened.
extern "C" __global__ void dflash2_dynconv_f32(const float* __restrict__ X,
                                               const float* __restrict__ DYN,
                                               const float* __restrict__ BASE,
                                               float* __restrict__ OUT,
                                               int rows, int hidden, int group_size,
                                               int ksize, int half) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * hidden) return;
    int p = idx / hidden, c = idx % hidden;
    int groups = hidden / group_size;
    int g = c / group_size;
    const float* baseh = BASE + (size_t)half * ksize * hidden;
    const float* dynp = DYN + (size_t)p * 2 * ksize * groups + (size_t)half * ksize * groups;
    float acc = 0.0f;
    for (int o = 0; o < ksize && o <= p; o++) {
        acc += (baseh[o * hidden + c] + dynp[o * groups + g]) * X[(size_t)(p - o) * hidden + c];
    }
    OUT[idx] = acc;
}

// Tether v4. One 2048-wide row per proposed token; slot zero predicts
// the successor of the bonus token, rather than echoing the bonus.
extern "C" __global__ void tether_slots_f32(
        const float* hc, const float* tok, const float* ple, const float* hc_gate,
        const float* bias, const float* scale, const float* bonus_gate,
        const float* emb, const float* ple_gate, float* out) {
    const int i = blockIdx.x * 256 + threadIdx.x, c = i % 2048;
    const float ctx = hc[2048+c] + bias[i];
    out[i] = hc[c]*hc_gate[i] + ctx/(1.f+expf(-ctx))*scale[i]
           + tok[c]*bonus_gate[i] + emb[i] + ple[c]*ple_gate[i];
}

// The target stores sibling V heads at g and g+16. Tether's output projection
// expects them at 2*g and 2*g+1. Read the live recurrent matrix without mutating it.
extern "C" __global__ void tether_gdn_read_f32(
        const float* state, const float* q, float* out) {
    const int d = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int v = d / 128, g = v / 2;
    const float* s = state + ((g + (v & 1)*16)*128 + d%128)*128;
    const float* x = q + (blockIdx.y * 16 + g)*128;
    float a = 0.f;
    #pragma unroll
    for (int j=lane; j<128; j+=32) a = fmaf(s[j], x[j], a);
    #pragma unroll
    for (int j=16; j; j>>=1) a += __shfl_down_sync(0xffffffff, a, j);
    if (!lane) out[blockIdx.y*4096 + d] = a;
}

extern "C" __global__ void tether_gdn_gate_f32(float* y, const float* z, const float* bias) {
    const int i = blockIdx.x * 256 + threadIdx.x, v = i / 128;
    const float a = z[v] + bias[v % 32];
    y[i] *= a / (1.f + expf(-a));
}

// Gates are tanh-folded once at upload. The adjacent highway has zero left padding.
extern "C" __global__ void tether_gate_add_f32(
        float* dst, const float* x, const float* gate, int shift) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= shift) dst[i] += x[i-shift] * gate[i % 2048];
}

// Per-row top-k (k <= 32) over a [n_rows, n_cols] f32 matrix (DFlash2 candidate
// selector: k=16 over the vocab). One block per row: per-thread top-k over strided
// columns (descending insertion list), then a single-thread k-way merge of the
// per-thread sorted lists. Ties break to the LOWER column index. Outputs are
// value-descending; empty slots (n_cols < k) write idx 0xffffffff.
extern "C" __global__ void topk_rows_f32(const float* __restrict__ L, int n_rows,
                                         int n_cols, int k,
                                         float* __restrict__ vals,
                                         unsigned int* __restrict__ idxs) {
    int row = blockIdx.x;
    if (row >= n_rows) return;
    int tid = threadIdx.x;
    int nth = blockDim.x;
    const float* base = L + (size_t)row * n_cols;
    const float NEG_INF = __int_as_float(0xff800000);
    const int SENTINEL = 0x7fffffff;
    float lv[32];
    int li[32];
    for (int j = 0; j < k; j++) { lv[j] = NEG_INF; li[j] = SENTINEL; }
    for (int c = tid; c < n_cols; c += nth) {
        float v = base[c];
        if (v > lv[k - 1] || (v == lv[k - 1] && c < li[k - 1])) {
            int j = k - 1;
            while (j > 0 && (lv[j - 1] < v || (lv[j - 1] == v && li[j - 1] > c))) {
                lv[j] = lv[j - 1]; li[j] = li[j - 1]; j--;
            }
            lv[j] = v; li[j] = c;
        }
    }
    extern __shared__ unsigned char tk_smem[];
    float* sv = (float*)tk_smem;                          // [nth*k]
    int* si = (int*)(tk_smem + (size_t)nth * k * 4);      // [nth*k]
    for (int j = 0; j < k; j++) { sv[tid * k + j] = lv[j]; si[tid * k + j] = li[j]; }
    __syncthreads();
    if (tid == 0) {
        int head[1024];
        for (int t = 0; t < nth; t++) head[t] = 0;
        for (int out = 0; out < k; out++) {
            float bv = NEG_INF; int bi = SENTINEL; int bt = -1;
            for (int t = 0; t < nth; t++) {
                if (head[t] >= k) continue;
                float v = sv[t * k + head[t]];
                int ii = si[t * k + head[t]];
                if (ii == SENTINEL) continue;
                if (bt < 0 || v > bv || (v == bv && ii < bi)) { bv = v; bi = ii; bt = t; }
            }
            if (bt >= 0) head[bt]++;
            vals[(size_t)row * k + out] = bv;
            idxs[(size_t)row * k + out] = (bi == SENTINEL) ? 0xffffffffu : (unsigned int)bi;
        }
    }
}

// ---- SHARDED exact top-k twin pair (lane/glm5-matvec door K, MEMRA_TOPK_SHARDS). ----
// topk_rows_f32 puts n_rows blocks on the card — the DFlash2 selector launches 15 blocks on
// a 188-SM part and reads 9.3 MB in 1.31 ms (7 GB/s, diet-battery c8-ship census). Top-k
// under the total order (value desc, column asc) is a DISCRETE SELECTION: any algorithm
// applying the same order yields the identical (value, index) list, so a shard split is
// output-identical by construction — no numeric class, no float reassociation.
//   Stage 1: per-(row, shard) partial top-k over the shard's column range, the standing
//   kernel's insertion/merge code VERBATIM on global column indices.
//   Stage 2: per-row k-way merge across the shard lists, the standing kernel's merge rules
//   verbatim (value desc, lower index on ties, 0xffffffff = exhausted slot).
// NaN handling is inherited unchanged: every comparison against a NaN is false, so a NaN
// never enters a list in either algorithm. Gated by glm5_matvec_doors_gpu (bit-compare vs
// the standing kernel incl. planted-tie fixtures).
extern "C" __global__ void topk_rows_shard_f32(const float* __restrict__ L, int n_rows,
                                               int n_cols, int k, int n_shards,
                                               float* __restrict__ pvals,
                                               unsigned int* __restrict__ pidxs) {
    int row = blockIdx.x;
    int sh = blockIdx.y;
    if (row >= n_rows || sh >= n_shards) return;
    int tid = threadIdx.x;
    int nth = blockDim.x;
    int shard_w = (n_cols + n_shards - 1) / n_shards;
    int c0 = sh * shard_w;
    int c1 = min(c0 + shard_w, n_cols);
    const float* base = L + (size_t)row * n_cols;
    const float NEG_INF = __int_as_float(0xff800000);
    const int SENTINEL = 0x7fffffff;
    float lv[32];
    int li[32];
    for (int j = 0; j < k; j++) { lv[j] = NEG_INF; li[j] = SENTINEL; }
    for (int c = c0 + tid; c < c1; c += nth) {
        float v = base[c];
        if (v > lv[k - 1] || (v == lv[k - 1] && c < li[k - 1])) {
            int j = k - 1;
            while (j > 0 && (lv[j - 1] < v || (lv[j - 1] == v && li[j - 1] > c))) {
                lv[j] = lv[j - 1]; li[j] = li[j - 1]; j--;
            }
            lv[j] = v; li[j] = c;
        }
    }
    extern __shared__ unsigned char tks_smem[];
    float* sv = (float*)tks_smem;                         // [nth*k]
    int* si = (int*)(tks_smem + (size_t)nth * k * 4);     // [nth*k]
    for (int j = 0; j < k; j++) { sv[tid * k + j] = lv[j]; si[tid * k + j] = li[j]; }
    __syncthreads();
    if (tid == 0) {
        int head[1024];
        for (int t = 0; t < nth; t++) head[t] = 0;
        float* ov = pvals + ((size_t)row * n_shards + sh) * k;
        unsigned int* oi = pidxs + ((size_t)row * n_shards + sh) * k;
        for (int out = 0; out < k; out++) {
            float bv = NEG_INF; int bi = SENTINEL; int bt = -1;
            for (int t = 0; t < nth; t++) {
                if (head[t] >= k) continue;
                float v = sv[t * k + head[t]];
                int ii = si[t * k + head[t]];
                if (ii == SENTINEL) continue;
                if (bt < 0 || v > bv || (v == bv && ii < bi)) { bv = v; bi = ii; bt = t; }
            }
            if (bt >= 0) head[bt]++;
            ov[out] = bv;
            oi[out] = (bi == SENTINEL) ? 0xffffffffu : (unsigned int)bi;
        }
    }
}
extern "C" __global__ void topk_rows_shard_merge_f32(const float* __restrict__ pvals,
                                                     const unsigned int* __restrict__ pidxs,
                                                     int n_rows, int n_shards, int k,
                                                     float* __restrict__ vals,
                                                     unsigned int* __restrict__ idxs) {
    int row = blockIdx.x;
    if (row >= n_rows || threadIdx.x != 0) return;
    const float NEG_INF = __int_as_float(0xff800000);
    const float* pv = pvals + (size_t)row * n_shards * k;
    const unsigned int* pi = pidxs + (size_t)row * n_shards * k;
    int head[64];
    for (int s = 0; s < n_shards; s++) head[s] = 0;
    for (int out = 0; out < k; out++) {
        float bv = NEG_INF; unsigned int bi = 0xffffffffu; int bs = -1;
        for (int s = 0; s < n_shards; s++) {
            if (head[s] >= k) continue;
            float v = pv[s * k + head[s]];
            unsigned int ii = pi[s * k + head[s]];
            if (ii == 0xffffffffu) continue;
            if (bs < 0 || v > bv || (v == bv && ii < bi)) { bv = v; bi = ii; bs = s; }
        }
        if (bs >= 0) head[bs]++;
        vals[(size_t)row * k + out] = bv;
        idxs[(size_t)row * k + out] = bi;
    }
}

// ---- WARP-MERGED exact top-k twin pair (lane/draft-topk-warp-20260905, sm_100a default). ----
// The standing kernel and the shard twin both keep each lane's sorted list in LOCAL memory
// (runtime k, dynamic indexing) and finish with ONE thread walking every lane's list (nth x k
// dependent shared-memory steps per block); the DFlash2 selector's top-k over the vocab costs
// 870 us per round on the B200 pair that way (spectrace 2026-09-05), and a single-block warp
// merge alone barely moved it on the rig (both phases are the cost). This pair changes the
// PROGRAM, not the selection:
//   * K is a template constant, so each lane's list lives in registers and an element is
//     inserted by an unrolled rank-count + predicated shift (pos = entries ranking above it
//     under the total order (value desc, column asc); the list is sorted, so pos is exactly
//     where the standing while-loop lands it);
//   * stage 1 (grid n_rows x n_shards, 256 threads): each lane inserts its shard columns,
//     each warp merges its 32 lane lists by a shuffle argmax per output slot under the same
//     total order, warp 0 merges the warp lists the same way and writes the shard's top-k;
//   * stage 2 (one warp per row): lane s walks shard s's list, the same shuffle merge writes
//     the row's top-k.
// An exhausted head presents (-inf, SENTINEL) and loses to every real entry, a real -inf at
// a lower column included, exactly as the serial walk's `continue` skips it. NaN never enters
// a lane list (every comparison against NaN is false). The top-k of a union is the top-k of
// the union of its parts' top-k lists under a total order, so the output is IDENTICAL to the
// standing kernel's for any partition: no arithmetic, only the standing comparisons. Gated by
// glm5_matvec_doors_gpu (bit-compare vs the standing kernel incl. planted ties, a planted-NaN
// row, a row narrower than the block).
template <int K>
__device__ __forceinline__ void tkw_insert(float (&lv)[K], int (&li)[K], float v, int c) {
    if (!(v > lv[K - 1] || (v == lv[K - 1] && c < li[K - 1]))) return;
    int pos = 0;
#pragma unroll
    for (int j = 0; j < K; j++) pos += (lv[j] > v || (lv[j] == v && li[j] < c)) ? 1 : 0;
#pragma unroll
    for (int j = K - 1; j > 0; j--) {
        if (j > pos) { lv[j] = lv[j - 1]; li[j] = li[j - 1]; }
    }
#pragma unroll
    for (int j = 0; j < K; j++) {
        if (j == pos) { lv[j] = v; li[j] = c; }
    }
}
// One merge step: every lane presents (v, i); the butterfly all-reduce under the total order
// leaves every lane holding the winner and its lane id.
__device__ __forceinline__ void tkw_argmax(float& v, int& i, int& who) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, v, off);
        int oi = __shfl_xor_sync(0xffffffffu, i, off);
        int ow = __shfl_xor_sync(0xffffffffu, who, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; who = ow; }
    }
}
template <int K>
__device__ void topk_rows_wshard_body(const float* __restrict__ L, int n_rows, int n_cols,
                                      int n_shards, float* __restrict__ pvals,
                                      unsigned int* __restrict__ pidxs) {
    int row = blockIdx.x;
    int sh = blockIdx.y;
    if (row >= n_rows || sh >= n_shards) return;
    int tid = threadIdx.x;
    int nth = blockDim.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = nth >> 5;
    int shard_w = (n_cols + n_shards - 1) / n_shards;
    int c0 = sh * shard_w;
    int c1 = min(c0 + shard_w, n_cols);
    const float* base = L + (size_t)row * n_cols;
    const float NEG_INF = __int_as_float(0xff800000);
    const int SENTINEL = 0x7fffffff;
    float lv[K];
    int li[K];
#pragma unroll
    for (int j = 0; j < K; j++) { lv[j] = NEG_INF; li[j] = SENTINEL; }
    for (int c = c0 + tid; c < c1; c += nth) tkw_insert<K>(lv, li, base[c], c);
    extern __shared__ unsigned char tkw_smem[];
    float* wv = (float*)tkw_smem;                         // [nwarps*K]
    int* wi = (int*)(tkw_smem + (size_t)nwarps * K * 4);  // [nwarps*K]
    int h = 0;
    for (int out = 0; out < K; out++) {
        float v = NEG_INF;
        int i = SENTINEL;
#pragma unroll
        for (int j = 0; j < K; j++) {
            if (j == h) { v = lv[j]; i = li[j]; }
        }
        int who = lane;
        tkw_argmax(v, i, who);
        if (who == lane && i != SENTINEL) h++;
        if (lane == 0) { wv[warp * K + out] = v; wi[warp * K + out] = i; }
    }
    __syncthreads();
    if (warp == 0) {
        int h2 = 0;
        float* ov = pvals + ((size_t)row * n_shards + sh) * K;
        unsigned int* oi = pidxs + ((size_t)row * n_shards + sh) * K;
        for (int out = 0; out < K; out++) {
            bool live = (lane < nwarps) && (h2 < K);
            float v = live ? wv[lane * K + h2] : NEG_INF;
            int i = live ? wi[lane * K + h2] : SENTINEL;
            int who = lane;
            tkw_argmax(v, i, who);
            if (who == lane && i != SENTINEL) h2++;
            if (lane == 0) { ov[out] = v; oi[out] = (i == SENTINEL) ? 0xffffffffu : (unsigned int)i; }
        }
    }
}
extern "C" __global__ void topk_rows_wshard_k8_f32(const float* __restrict__ L, int n_rows, int n_cols,
                                                   int n_shards, float* __restrict__ pvals,
                                                   unsigned int* __restrict__ pidxs) {
    topk_rows_wshard_body<8>(L, n_rows, n_cols, n_shards, pvals, pidxs);
}
extern "C" __global__ void topk_rows_wshard_k16_f32(const float* __restrict__ L, int n_rows, int n_cols,
                                                    int n_shards, float* __restrict__ pvals,
                                                    unsigned int* __restrict__ pidxs) {
    topk_rows_wshard_body<16>(L, n_rows, n_cols, n_shards, pvals, pidxs);
}
extern "C" __global__ void topk_rows_wshard_k32_f32(const float* __restrict__ L, int n_rows, int n_cols,
                                                    int n_shards, float* __restrict__ pvals,
                                                    unsigned int* __restrict__ pidxs) {
    topk_rows_wshard_body<32>(L, n_rows, n_cols, n_shards, pvals, pidxs);
}
// Stage 2: one warp per row merges the n_shards (<= 32) shard lists; 0xffffffff marks an
// exhausted slot in the shard lists and the output alike.
extern "C" __global__ void topk_rows_wshard_merge_f32(const float* __restrict__ pvals,
                                                      const unsigned int* __restrict__ pidxs,
                                                      int n_rows, int n_shards, int k,
                                                      float* __restrict__ vals,
                                                      unsigned int* __restrict__ idxs) {
    int row = blockIdx.x;
    if (row >= n_rows) return;
    int lane = threadIdx.x & 31;
    const float NEG_INF = __int_as_float(0xff800000);
    const int SENTINEL = 0x7fffffff;
    const float* pv = pvals + (size_t)row * n_shards * k;
    const unsigned int* pi = pidxs + (size_t)row * n_shards * k;
    int h = 0;
    for (int out = 0; out < k; out++) {
        bool live = (lane < n_shards) && (h < k);
        float v = NEG_INF;
        int i = SENTINEL;
        if (live) {
            unsigned int ii = pi[lane * k + h];
            if (ii != 0xffffffffu) { v = pv[lane * k + h]; i = (int)ii; }
        }
        int who = lane;
        tkw_argmax(v, i, who);
        if (who == lane && i != SENTINEL) h++;
        if (lane == 0) {
            vals[(size_t)row * k + out] = v;
            idxs[(size_t)row * k + out] = (i == SENTINEL) ? 0xffffffffu : (unsigned int)i;
        }
    }
}

// Lo-clipped twin of sdpa_naive_w_f32 (lane/dflash2-longctx, DFLASH2-EVAL §10.6(c)): the
// windowed kernel sizes its dynamic shared memory T_kv*4 bytes and SCANS every ctx key,
// so any windowed caller whose T_kv exceeds ~12k rows blows the 48KB default dynamic-smem
// bound and the launch dies with CUDA_ERROR_INVALID_VALUE (measured: DFlash2 drafting hard-
// fails at ctx 16,571/30,157, last success 9,510 — GATES-SMOKE-20260821 B2). Keys below
// kv_lo are outside EVERY query's window (caller passes kv_lo = max(0, (T_kv-T)+1-window),
// the oldest key visible to the OLDEST query row), so this twin never reads them: the score
// loop starts at kv_lo, shared memory holds T_kv-kv_lo floats, and the window/causal masks
// are unchanged. BYTE-IDENTICAL to sdpa_naive_w_f32 for the surviving keys: a masked key's
// score is -1e30 -> expf underflows to exactly +0.0 -> contributes exactly nothing to the
// max, the ascending-t sum, or the output accumulation, so skipping it removes only
// exact-zero terms from the same-order reductions (kernel_check `sdpa_naive_w_lo` pins the
// bit-identity; the >48KB arm pins the legacy launch failure).
// DFlash2 windowed draft attention, head_dim 128: one block per (head, query row), 8 warps
// split the visible keys [kv_lo, T_kv), each lane holds 4 dims; per-warp online softmax,
// merged across warps at the end. Same masks as sdpa_naive_w_lo_f32 (causal, old-side window,
// floor via kv_lo); masked keys are skipped rather than scored at -1e30.
extern "C" __global__ void __launch_bounds__(256) sdpa_win_warp_hd128_f32(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ O, int n_head, int n_head_kv, int T, int T_kv, float scale,
        int causal, int window, int kv_lo) {
    const int head = blockIdx.x, qt = blockIdx.y;
    const int kv_head = head / (n_head / n_head_kv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int q_pos = (T_kv - T) + qt;
    int hi = causal ? q_pos + 1 : T_kv;
    int lo = kv_lo;
    if (window > 0 && q_pos - (window - 1) > lo) lo = q_pos - (window - 1);
    const float4 q = reinterpret_cast<const float4*>(Q + ((size_t)qt * n_head + head) * 128)[lane];
    float m = -INFINITY, l = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int t = lo + warp; t < hi; t += 8) {
        const float4 k = reinterpret_cast<const float4*>(K + ((size_t)t * n_head_kv + kv_head) * 128)[lane];
        float s = q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= scale;
        const float mn = fmaxf(m, s);
        const float c = __expf(m - mn), p = __expf(s - mn);
        const float4 v = reinterpret_cast<const float4*>(V + ((size_t)t * n_head_kv + kv_head) * 128)[lane];
        acc.x = acc.x * c + p * v.x; acc.y = acc.y * c + p * v.y;
        acc.z = acc.z * c + p * v.z; acc.w = acc.w * c + p * v.w;
        l = l * c + p; m = mn;
    }
    __shared__ float sm[8], sl[8];
    __shared__ float4 sacc[8][32];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    sacc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float M = -INFINITY;
        for (int w = 0; w < 8; w++) M = fmaxf(M, sm[w]);
        float L = 0.f; float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int w = 0; w < 8; w++) {
            if (sm[w] == -INFINITY) continue;
            const float c = __expf(sm[w] - M);
            L += sl[w] * c;
            const float4 b = sacc[w][lane];
            a.x += b.x * c; a.y += b.y * c; a.z += b.z * c; a.w += b.w * c;
        }
        const float inv = L > 0.f ? 1.f / L : 0.f;
        reinterpret_cast<float4*>(O + ((size_t)qt * n_head + head) * 128)[lane] =
            make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
    }
}

// Split-key variant for long windows: grid (n_head, T, S); block (head, qt, s) runs the
// warp kernel's online softmax over its share of [lo, hi) with two keys in flight per warp,
// and writes (m, l, acc[128]) to scratch; sdpa_win_combine_hd128_f32 merges the S parts.
static __device__ __forceinline__ void sdpa_win_split_body(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ part, int n_head, int n_head_kv, int T, int T_kv, float scale,
        int causal, int window, int kv_lo) {
    const int head = blockIdx.x, qt = blockIdx.y, sp = blockIdx.z, S = gridDim.z;
    const int kv_head = head / (n_head / n_head_kv);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int q_pos = (T_kv - T) + qt;
    const int hi_all = causal ? q_pos + 1 : T_kv;
    int lo_all = kv_lo;
    if (window > 0 && q_pos - (window - 1) > lo_all) lo_all = q_pos - (window - 1);
    const int n = hi_all > lo_all ? hi_all - lo_all : 0;
    const int per = (n + S - 1) / S;
    const int lo = lo_all + sp * per, hi = min(hi_all, lo + per);
    const float4 q = reinterpret_cast<const float4*>(Q + ((size_t)qt * n_head + head) * 128)[lane];
    float m = -INFINITY, l = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int t0 = lo + warp * 2; t0 < hi; t0 += 8) {
        float s[2]; float4 v[2]; bool ok[2];
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            const int t = t0 + u;
            ok[u] = t < hi;
            const int tt = ok[u] ? t : t0;
            const float4 k = reinterpret_cast<const float4*>(K + ((size_t)tt * n_head_kv + kv_head) * 128)[lane];
            v[u] = reinterpret_cast<const float4*>(V + ((size_t)tt * n_head_kv + kv_head) * 128)[lane];
            s[u] = q.x * k.x + q.y * k.y + q.z * k.z + q.w * k.w;
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
            s[1] += __shfl_xor_sync(0xffffffffu, s[1], o);
        }
        #pragma unroll
        for (int u = 0; u < 2; u++) {
            if (!ok[u]) continue;
            const float sv = s[u] * scale;
            const float mn = fmaxf(m, sv);
            const float c = __expf(m - mn), p = __expf(sv - mn);
            acc.x = acc.x * c + p * v[u].x; acc.y = acc.y * c + p * v[u].y;
            acc.z = acc.z * c + p * v[u].z; acc.w = acc.w * c + p * v[u].w;
            l = l * c + p; m = mn;
        }
    }
    __shared__ float sm[4], sl[4];
    __shared__ float4 sacc[4][32];
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    sacc[warp][lane] = acc;
    __syncthreads();
    if (warp == 0) {
        float M = -INFINITY;
        for (int w = 0; w < 4; w++) M = fmaxf(M, sm[w]);
        float L = 0.f; float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int w = 0; w < 4; w++) {
            if (sm[w] == -INFINITY) continue;
            const float c = __expf(sm[w] - M);
            L += sl[w] * c;
            const float4 b = sacc[w][lane];
            a.x += b.x * c; a.y += b.y * c; a.z += b.z * c; a.w += b.w * c;
        }
        float* pp = part + (((size_t)qt * n_head + head) * S + sp) * 132;
        reinterpret_cast<float4*>(pp)[lane] = a;
        if (lane == 0) { pp[128] = M; pp[129] = L; }
    }
}
extern "C" __global__ void __launch_bounds__(128) sdpa_win_split_hd128_f32(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ part, int n_head, int n_head_kv, int T, int T_kv, float scale,
        int causal, int window, int kv_lo) {
    sdpa_win_split_body(Q, K, V, part, n_head, n_head_kv, T, T_kv, scale, causal, window, kv_lo);
}
// Graph-replayable twin: the block's ring offset and floor come from device memory
// (meta[0] = physical row of the first block row, meta[1] = physical floor).
extern "C" __global__ void __launch_bounds__(128) sdpa_win_split_dev_hd128_f32(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ part, int n_head, int n_head_kv, int T, const int* __restrict__ meta,
        float scale, int causal, int window) {
    sdpa_win_split_body(Q, K, V, part, n_head, n_head_kv, T, meta[0] + T, scale, causal, window, meta[1]);
}
// Copy n words to dst at row meta[0] (row_words per row): the draft block's K/V ring write.
extern "C" __global__ void d2_put_rows_f32(float* __restrict__ dst, const float* __restrict__ src,
                                           const int* __restrict__ meta, int row_words, int n) {
    const size_t off = (size_t)meta[0] * row_words;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[off + i] = src[i];
}
// GQA-shared windowed draft attention, head_dim 128: block (kv_head, split) stages each tile
// of up to 32 keys (K and V) in shared memory once and serves all group x T queries of that
// kv head from it; warp w owns queries w, w + 8, ... (lane holds 4 dims). Online softmax per
// query; partials go to the same [qt][head][S] x 132 layout sdpa_win_combine_hd128_f32 reads.
// Masks as sdpa_naive_w_lo_f32 (causal, old-side window, floor).
#define GQ_MAXQ 8
static __device__ __forceinline__ void sdpa_win_gqa_body(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ part, int n_head, int n_head_kv, int T, int T_kv, float scale,
        int causal, int window, int kv_lo) {
    const int kvh = blockIdx.x, sp = blockIdx.y, S = gridDim.y;
    const int G = n_head / n_head_kv, nq = G * T;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // union of the queries' visible ranges
    const int q_pos0 = T_kv - T;
    int lo_all = kv_lo;
    if (window > 0 && q_pos0 - (window - 1) > lo_all) lo_all = q_pos0 - (window - 1);
    const int hi_all = causal ? T_kv : T_kv;
    const int n = hi_all > lo_all ? hi_all - lo_all : 0;
    const int per = (n + S - 1) / S;
    const int lo = lo_all + sp * per, hi = min(hi_all, lo + per);
    __shared__ float4 sk[32][32], sv[32][32];
    float4 q[GQ_MAXQ]; float m[GQ_MAXQ], l[GQ_MAXQ]; float4 acc[GQ_MAXQ];
    int qlo[GQ_MAXQ], qhi[GQ_MAXQ];
    #pragma unroll
    for (int j = 0; j < GQ_MAXQ; j++) {
        const int qi = warp + 8 * j;
        m[j] = -INFINITY; l[j] = 0.f; acc[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        qlo[j] = 0; qhi[j] = 0;
        if (qi < nq) {
            const int qt = qi / G, head = kvh * G + (qi - qt * G);
            q[j] = reinterpret_cast<const float4*>(Q + ((size_t)qt * n_head + head) * 128)[lane];
            const int qp = q_pos0 + qt;
            int a = kv_lo;
            if (window > 0 && qp - (window - 1) > a) a = qp - (window - 1);
            qlo[j] = a; qhi[j] = causal ? qp + 1 : T_kv;
        } else {
            q[j] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
    for (int t0 = lo; t0 < hi; t0 += 32) {
        const int nt = min(32, hi - t0);
        __syncthreads();
        for (int i = warp; i < nt; i += 8) {
            const size_t row = ((size_t)(t0 + i) * n_head_kv + kvh) * 128;
            sk[i][lane] = reinterpret_cast<const float4*>(K + row)[lane];
            sv[i][lane] = reinterpret_cast<const float4*>(V + row)[lane];
        }
        __syncthreads();
        for (int i = 0; i < nt; i++) {
            const int t = t0 + i;
            const float4 k = sk[i][lane];
            float s[GQ_MAXQ];
            #pragma unroll
            for (int j = 0; j < GQ_MAXQ; j++) s[j] = q[j].x * k.x + q[j].y * k.y + q[j].z * k.z + q[j].w * k.w;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                #pragma unroll
                for (int j = 0; j < GQ_MAXQ; j++) s[j] += __shfl_xor_sync(0xffffffffu, s[j], o);
            }
            const float4 v = sv[i][lane];
            #pragma unroll
            for (int j = 0; j < GQ_MAXQ; j++) {
                if (t < qlo[j] || t >= qhi[j]) continue;
                const float sv2 = s[j] * scale;
                const float mn = fmaxf(m[j], sv2);
                const float c = __expf(m[j] - mn), p = __expf(sv2 - mn);
                acc[j].x = acc[j].x * c + p * v.x; acc[j].y = acc[j].y * c + p * v.y;
                acc[j].z = acc[j].z * c + p * v.z; acc[j].w = acc[j].w * c + p * v.w;
                l[j] = l[j] * c + p; m[j] = mn;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < GQ_MAXQ; j++) {
        const int qi = warp + 8 * j;
        if (qi >= nq) continue;
        const int qt = qi / G, head = kvh * G + (qi - qt * G);
        float* pp = part + (((size_t)qt * n_head + head) * S + sp) * 132;
        reinterpret_cast<float4*>(pp)[lane] = acc[j];
        if (lane == 0) { pp[128] = m[j]; pp[129] = l[j]; }
    }
}
extern "C" __global__ void __launch_bounds__(256) sdpa_win_gqa_hd128_f32(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ part, int n_head, int n_head_kv, int T, int T_kv, float scale,
        int causal, int window, int kv_lo) {
    sdpa_win_gqa_body(Q, K, V, part, n_head, n_head_kv, T, T_kv, scale, causal, window, kv_lo);
}
extern "C" __global__ void __launch_bounds__(256) sdpa_win_gqa_dev_hd128_f32(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ part, int n_head, int n_head_kv, int T, const int* __restrict__ meta,
        float scale, int causal, int window) {
    sdpa_win_gqa_body(Q, K, V, part, n_head, n_head_kv, T, meta[0] + T, scale, causal, window, meta[1]);
}

extern "C" __global__ void __launch_bounds__(32) sdpa_win_combine_hd128_f32(
        const float* __restrict__ part, float* __restrict__ O, int n_head, int S) {
    const int head = blockIdx.x, qt = blockIdx.y, lane = threadIdx.x;
    const float* base = part + ((size_t)qt * n_head + head) * S * 132;
    float M = -INFINITY;
    for (int s = 0; s < S; s++) M = fmaxf(M, base[s * 132 + 128]);
    float L = 0.f; float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < S; s++) {
        const float ms = base[s * 132 + 128];
        if (ms == -INFINITY) continue;
        const float c = __expf(ms - M);
        L += base[s * 132 + 129] * c;
        const float4 b = reinterpret_cast<const float4*>(base + s * 132)[lane];
        a.x += b.x * c; a.y += b.y * c; a.z += b.z * c; a.w += b.w * c;
    }
    const float inv = L > 0.f ? 1.f / L : 0.f;
    reinterpret_cast<float4*>(O + ((size_t)qt * n_head + head) * 128)[lane] =
        make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
}

extern "C" __global__ void sdpa_naive_w_lo_f32(const float* __restrict__ Q, const float* __restrict__ K,
                                               const float* __restrict__ V, float* __restrict__ O,
                                               int head_dim, int n_head, int n_head_kv, int T, int T_kv,
                                               float scale, int causal, int window, int kv_lo) {
    int head = blockIdx.x;
    int qt = blockIdx.y;
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);
    int tid = threadIdx.x;
    extern __shared__ float scores[];    // [T_kv - kv_lo]
    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;
    int q_pos = (T_kv - T) + qt;
    for (int t = kv_lo + tid; t < T_kv; t += blockDim.x) {
        const float* k = K + ((size_t)t * n_head_kv + kv_head) * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * k[d];
        acc *= scale;
        if (causal && t > q_pos) acc = -1e30f;
        if (window > 0 && t < q_pos - (window - 1)) acc = -1e30f;
        scores[t - kv_lo] = acc;
    }
    __syncthreads();
    int n_sc = T_kv - kv_lo;
    if (tid == 0) {
        float mx = -1e30f;
        for (int t = 0; t < n_sc; t++) mx = fmaxf(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < n_sc; t++) { float e = expf(scores[t] - mx); scores[t] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int t = 0; t < n_sc; t++) scores[t] *= inv;
    }
    __syncthreads();
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = kv_lo; t < T_kv; t++) {
            const float* v = V + ((size_t)t * n_head_kv + kv_head) * head_dim;
            acc += scores[t - kv_lo] * v[d];
        }
        o[d] = acc;
    }
}

// Island twin of sdpa_naive_w_f32 (lane/gemma-vision masked prefill): span_id[t_kv] labels
// each absolute kv position (-1 = text, >=0 = image-island id). A key inside the SAME island
// as the query is visible UNCONDITIONALLY (bidirectional island, per the reference's
// non-causal image batch: llama.cpp mtmd-helper llama_set_causal_attn(false) around each
// image chunk); everything else keeps the causal + sliding-window law. window <= 0 = none.
// Image islands are capped at 280 tokens (< window 1024), so island-internal visibility and
// the window mask never conflict on SWA layers.
extern "C" __global__ void sdpa_naive_island_f32(const float* __restrict__ Q, const float* __restrict__ K,
                                                 const float* __restrict__ V, float* __restrict__ O,
                                                 const int* __restrict__ span_id,
                                                 int head_dim, int n_head, int n_head_kv, int T, int T_kv,
                                                 float scale, int window) {
    int head = blockIdx.x;
    int qt = blockIdx.y;
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);
    int tid = threadIdx.x;
    extern __shared__ float scores[];
    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;
    int q_pos = (T_kv - T) + qt;
    int q_span = span_id[q_pos];
    for (int t = tid; t < T_kv; t += blockDim.x) {
        const float* k = K + ((size_t)t * n_head_kv + kv_head) * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * k[d];
        acc *= scale;
        bool same_island = (q_span >= 0) && (span_id[t] == q_span);
        bool causal_ok = (t <= q_pos) && (window <= 0 || t >= q_pos - (window - 1));
        if (!same_island && !causal_ok) acc = -1e30f;
        scores[t] = acc;
    }
    __syncthreads();
    __shared__ float red[1];
    if (tid == 0) {
        float mx = -1e30f;
        for (int t = 0; t < T_kv; t++) mx = fmaxf(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < T_kv; t++) { float e = expf(scores[t] - mx); scores[t] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int t = 0; t < T_kv; t++) scores[t] *= inv;
        red[0] = 0.0f;
    }
    __syncthreads();
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T_kv; t++) {
            const float* v = V + ((size_t)t * n_head_kv + kv_head) * head_dim;
            acc += scores[t] * v[d];
        }
        o[d] = acc;
    }
}

// MoE router GEMV: logits[t][e] = dot(W[e], x[t]) — replaces ~200
// cuBLASLt dispatches/round (4% of the 35B spec round loop, 2026-07-10 MEMRA_PROFILE_SPEC=2).
// One warp per (expert, token); fixed-stride f32 accumulation + standard warp reduce —
// DETERMINISTIC but a DIFFERENT FP order than cuBLAS: new numeric config, the router feeds
// top-k selection (discontinuous) so the full battery + MOE_GATE oracle arbitrate adoption.
extern "C" __global__ void router_gemv_f32(
        const float* __restrict__ w,   // [n_experts, n_embd] row-major
        const float* __restrict__ x,   // [t, n_embd]
        float* __restrict__ y,         // [t, n_experts]
        int n_embd, int n_experts, int t) {
    const int e = blockIdx.x;
    const int tok = blockIdx.y;
    if (e >= n_experts || tok >= t) return;
    const float* wr = w + (size_t) e * n_embd;
    const float* xr = x + (size_t) tok * n_embd;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += 32) s += wr[i] * xr[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFF, s, off);
    if (threadIdx.x == 0) y[(size_t) tok * n_experts + e] = s;
}

// 8-warp twin (2026-07-31, the H100 q35 decode dig): the warp-per-(expert,token) form is
// LATENCY-bound at t=1 — 128 lone-warp CTAs each walking n_embd/32 serial load steps put
// the router at 19.9us/layer = 14.8% of the whole decode step on the 132-SM part. Eight
// warps split the row (n_embd/256 steps) and tree-reduce through smem. NEW FP ORDER vs
// the warp twin (near-tie routing can flip) — battery-gated numeric config; the host
// picks this twin per MEMRA_ROUTER_V2 with the warp form as the rollback seam.
extern "C" __global__ void router_gemv_f32_w8(
        const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
        int n_embd, int n_experts, int t) {
    const int e = blockIdx.x;
    const int tok = blockIdx.y;
    if (e >= n_experts || tok >= t) return;
    const float* wr = w + (size_t) e * n_embd;
    const float* xr = x + (size_t) tok * n_embd;
    float s = 0.0f;
    for (int i = threadIdx.x + threadIdx.y * 32; i < n_embd; i += 256) s += wr[i] * xr[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFF, s, off);
    __shared__ float ps[8];
    if (threadIdx.x == 0) ps[threadIdx.y] = s;
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) acc += ps[wi];
        y[(size_t) tok * n_experts + e] = acc;
    }
}

// SHEXP GATE dot (2026-07-31, the q35 "cublasLt 40/step" decode dig): qwen35moe's shared-
// expert sigmoid gate is a 1-output dot per token per layer; cuBLASLt served it as an
// m=1,n=t,k=n_embd GEMM whose splitKreduce_kernel ran 40x/step at 14.3us (~10% of the H100
// decode step). One fused launch replaces linear+sigmoid: g[tok] = sigmoid(dot(x[tok],w)).
// Used for BOTH t=1 decode and small-t spec verify, so the two chains match per row by
// construction (one fold order). sigmoid form matches sigmoid_f32 (expf).
extern "C" __global__ void sigmoid_dot_rows_f32(
        const float* __restrict__ x,   // [t, n_embd]
        const float* __restrict__ w,   // [n_embd]
        float* __restrict__ g,         // [t]
        int n_embd, int t) {
    const int tok = blockIdx.x;
    if (tok >= t) return;
    const float* xr = x + (size_t) tok * n_embd;
    float s = 0.0f;
    for (int i = threadIdx.x + threadIdx.y * 32; i < n_embd; i += 256) s += xr[i] * w[i];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFF, s, off);
    __shared__ float ps[8];
    if (threadIdx.x == 0) ps[threadIdx.y] = s;
    __syncthreads();
    if (threadIdx.y == 0 && threadIdx.x == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) acc += ps[wi];
        g[tok] = 1.0f / (1.0f + expf(-acc));
    }
}

// FAST-ROUTER batch twin (lane/fast-router, 2026-08-02): the w8 form above is decode's
// m-invariant router, but at prefill m it is a GEMV program at GEMM shape — every
// (expert, token) block re-streams both full rows with zero operand reuse (the concat-prime
// exactness fix routed prefill through it and q35 board-2048 prefill paid -10%). This twin
// keeps EVERY per-row FP chain BIT-IDENTICAL to router_gemv_f32_w8 — same tid-strided k
// order (i = tid + j*256, one serial FFMA chain per output), same shfl_down tree, same
// serial 8-partial fold in warp order — and changes only WHERE operands come from: an
// 8x8 (expert x token) register tile per block turns 16 row-streams into 64 outputs
// (4 FFMAs per load instead of 0.5). m-invariance by construction: a row's chain never
// sees m. Edge tiles clamp row pointers (redundant compute) and guard stores.
template <int TT>
__device__ __forceinline__ void router_gemv_w8_batch_impl(
        const float* __restrict__ w,   // [n_experts, n_embd] row-major
        const float* __restrict__ x,   // [t, n_embd]
        float* __restrict__ y,         // [t, n_experts]
        int n_embd, int n_experts, int t) {
    const int e0 = blockIdx.x * 8;
    const int t0 = blockIdx.y * TT;
    if (e0 >= n_experts || t0 >= t) return;
    const int tid = threadIdx.x + threadIdx.y * 32;
    const float* wr[8]; const float* xr[TT];
#pragma unroll
    for (int a = 0; a < 8; a++) wr[a] = w + (size_t) min(e0 + a, n_experts - 1) * n_embd;
#pragma unroll
    for (int b = 0; b < TT; b++) xr[b] = x + (size_t) min(t0 + b, t - 1) * n_embd;
    float acc[8][TT];
#pragma unroll
    for (int a = 0; a < 8; a++)
#pragma unroll
        for (int b = 0; b < TT; b++) acc[a][b] = 0.0f;
    for (int i = tid; i < n_embd; i += 256) {
        float wv[8], xv[TT];
#pragma unroll
        for (int a = 0; a < 8; a++) wv[a] = wr[a][i];
#pragma unroll
        for (int b = 0; b < TT; b++) xv[b] = xr[b][i];
#pragma unroll
        for (int a = 0; a < 8; a++)
#pragma unroll
            for (int b = 0; b < TT; b++) acc[a][b] += wv[a] * xv[b];
    }
    __shared__ float ps[8][8][TT];      // [warp][a][b]
#pragma unroll
    for (int a = 0; a < 8; a++)
#pragma unroll
        for (int b = 0; b < TT; b++) {
            float s = acc[a][b];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFF, s, off);
            if (threadIdx.x == 0) ps[threadIdx.y][a][b] = s;
        }
    __syncthreads();
    // one output per thread: tid 0..8*TT-1 owns (a,b); the 8-partial fold keeps warp order
    // 0..7, identical to the w8 form's ps[0]+..+ps[7] serial fold.
    if (tid < 8 * TT) {
        const int a = tid / TT, b = tid % TT;
        const int e = e0 + a, tok = t0 + b;
        if (e < n_experts && tok < t) {
            float s = 0.0f;
#pragma unroll
            for (int wi = 0; wi < 8; ++wi) s += ps[wi][a][b];
            y[(size_t) tok * n_experts + e] = s;
        }
    }
}

// Tile arbitration (2026-08-02, 5090): TT=16 (half the per-output w-row traffic) measured
// SLOWER than TT=8 at every t (652 vs 448us at t=2048 — the 128-accumulator register
// pressure costs the occupancy the traffic gain needs); killed, crossover-router-tiles.jsonl
// is the record. Remaining gap to the m-DEPENDENT cuBLASLt GEMM (68us at t=2048) is the
// price of the fixed per-row 256-way chain: cuBLAS's k-split is exactly the reduction shape
// the exactness contract bans, and larger register tiles are occupancy-bound. A shared
// new-chain numeric config for decode+prefill would need full battery re-arbitration.
extern "C" __global__ void router_gemv_f32_w8_batch(
        const float* __restrict__ w, const float* __restrict__ x, float* __restrict__ y,
        int n_embd, int n_experts, int t) {
    router_gemv_w8_batch_impl<8>(w, x, y, n_embd, n_experts, t);
}

// (A same-shape 8-token batch twin of sigmoid_dot_rows_f32 was built and proven
// bit-identical on this lane, but measured SLOWER at every prefill t on the 5090 —
// launch-latency-bound out_f=1 op, ~7us/layer at m=2048. Killed per flags doctrine;
// research/fast-router-20260802/crossover-router.jsonl is the record.)

// f32 row permute: dst[idx[i]] = src[i] (the grouped-GEMM lane's CSR -> pair-id reorder).
extern "C" __global__ void rows_permute_f32(const float* __restrict__ src,
                                            const int* __restrict__ idx,
                                            float* __restrict__ dst, int ncols, int nrows){
    int i = blockIdx.x; if(i>=nrows) return;
    const float* s = src + (size_t)i*ncols;
    float* d = dst + (size_t)idx[i]*ncols;
    for(int c=threadIdx.x;c<ncols;c+=blockDim.x) d[c]=s[c];
}

// DSpark semi-AR markov head (dflash lane, 2026-07-13): gather ONE bf16 row of
// markov_w1 [V, rank] by a DEVICE token id into f32 (the rank-256 step vector). The
// sequential draft chain stays on-device (no per-position dtoh). A token at or past the
// table's n_rows (the argmax's no-candidate id) gathers a NaN row and reads nothing.
extern "C" __global__ void gather_row_bf16_f32(const unsigned short* __restrict__ table,
                                               const unsigned int* __restrict__ tok, int idx,
                                               float* __restrict__ dst, int ncols, long n_rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ncols) {
        const unsigned int t = tok[idx];
        if ((long)t >= n_rows) {
            dst[i] = __int_as_float(0x7fc00000);
            return;
        }
        unsigned short h = table[(size_t)t * ncols + i];
        dst[i] = __uint_as_float(((unsigned int)h) << 16);
    }
}

// bias add on ONE logits row: logits[row0*V .. +V] += bias[0..V]
extern "C" __global__ void add_row_inplace_f32(float* __restrict__ logits,
                                               const float* __restrict__ bias,
                                               int n, long row_off) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[row_off + i] += bias[i];
}

// LATENCY-HIDING ARC (owner angles, 2026-07-10): L2 prefetch of a byte range — issued 1-2
// kernels ahead of the consumer (fa's KV stream), so the latency-bound consumer finds its
// lines L2-warm. Pure scheduling: touches no values, changes no numeric config.
extern "C" __global__ void prefetch_l2_bytes(const unsigned char* __restrict__ p, long n) {
    long i = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 128;
    if (i < n) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p + i));
    }
}

// ================= vision tower primitives (lane/vision, 2026-08-15) =================
// The qwen3_5_vision ViT needs three generic ops the trunk (RMS-only, causal) never had.
// All f32, correctness-first — the tower is ~2% of a vision request's FLOPs.

// Row LayerNorm WITH bias: y = (x - mean) / sqrt(var + eps) * w + b. One block per row.
extern "C" __global__ void layer_norm_bias_f32(
        const float* __restrict__ x, const float* __restrict__ w,
        const float* __restrict__ b, float* __restrict__ y, int n, float eps) {
    const int row = blockIdx.x;
    const float* xr = x + (size_t) row * n;
    float* yr = y + (size_t) row * n;
    __shared__ float sred[256];
    float s = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i];
    sred[threadIdx.x] = s; __syncthreads();
    if (threadIdx.x == 0) { float t = 0; for (int i = 0; i < blockDim.x; ++i) t += sred[i]; sred[0] = t / n; }
    __syncthreads();
    const float mean = sred[0]; __syncthreads();
    float v = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { float d = xr[i] - mean; v += d * d; }
    sred[threadIdx.x] = v; __syncthreads();
    if (threadIdx.x == 0) { float t = 0; for (int i = 0; i < blockDim.x; ++i) t += sred[i]; sred[0] = rsqrtf(t / n + eps); }
    __syncthreads();
    const float inv = sred[0];
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// gelu_pytorch_tanh: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))), elementwise.
extern "C" __global__ void gelu_tanh_f32(
        const float* __restrict__ x, float* __restrict__ y, long n) {
    long i = (long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    y[i] = 0.5f * v * (1.0f + tanhf(c));
}

// ---- Batched uniform-size D2D copy (engine-bundle slice 1, DSF-ROUNDCOST-20260820 §1.1) ----
// The dspark round's GDN state snapshot/commit was a dribble of ~48-96 tiny memcpyDtoD
// dispatches per round (snap 0.67 ms native + commit 0.25 ms — pure dispatch serialization,
// zero kernels). table = [src_0..src_{n-1}, dst_0..dst_{n-1}] raw device pointers; every
// region is `words` f32. ONE launch replaces n memcpy dispatches; bytes and stream order are
// identical to the memcpy sequence it replaces (regions are disjoint whole allocations).
// Grid (chunks, n): block (bx, r) strides region r. float4 body when both pointers are
// 16B-aligned and words%4==0 (all state buffers are whole 256B-aligned allocations with
// power-of-two row sizes); scalar fallback otherwise so the kernel is safe for ANY region.
extern "C" __global__ void copy_batch_uniform_f32(
        const unsigned long long* __restrict__ table, int n, int words) {
    const int r = blockIdx.y;
    if (r >= n) return;
    const float* __restrict__ src = (const float*)(size_t)table[r];
    float* __restrict__ dst = (float*)(size_t)table[n + r];
    const int stride = gridDim.x * blockDim.x;
    const bool aligned = (((size_t)src | (size_t)dst) & 15) == 0 && (words & 3) == 0;
    if (aligned) {
        const float4* __restrict__ s4 = (const float4*)src;
        float4* __restrict__ d4 = (float4*)dst;
        const int vec = words >> 2;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < vec; i += stride) d4[i] = s4[i];
    } else {
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += stride)
            dst[i] = src[i];
    }
}

// WP-A design B1 (DAY59 section 7): the prefix snapshot's and restore's per-plane copies as ONE launch.
// table = [src x n, dst x n, bytes x n, set_dst x m, set_val x m] (u64 each; set_val holds an i32 in its low
// 32 bits). Grid (chunks, n + 1): block row r < n copies item r, grid-striding its bytes (16-byte vectors when
// both pointers are 16-byte aligned, then the tail byte by byte; bytes only otherwise). Row n writes the m i32
// sets. The items are disjoint whole ranges, so the bytes equal the memcpy sequence this replaces.
extern "C" __global__ void copy_batch_items_u8(
        const unsigned long long* __restrict__ table, int n, int m) {
    const int r = blockIdx.y;
    if (r > n) return;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    if (r == n) {
        if (blockIdx.x != 0) return;
        for (int i = threadIdx.x; i < m; i += blockDim.x) {
            int* d = (int*)(size_t)table[3 * n + i];
            *d = (int)(unsigned int)(table[3 * n + m + i] & 0xffffffffull);
        }
        return;
    }
    const unsigned char* __restrict__ src = (const unsigned char*)(size_t)table[r];
    unsigned char* __restrict__ dst = (unsigned char*)(size_t)table[n + r];
    const size_t bytes = (size_t)table[2 * n + r];
    size_t head = 0;
    if (((((size_t)src) | ((size_t)dst)) & 15) == 0) {
        const size_t vec = bytes >> 4;
        const uint4* __restrict__ s4 = (const uint4*)src;
        uint4* __restrict__ d4 = (uint4*)dst;
        for (size_t i = tid; i < vec; i += stride) d4[i] = s4[i];
        head = vec << 4;
    }
    for (size_t i = head + tid; i < bytes; i += stride) dst[i] = src[i];
}

// Speculative TP-cache verified-prefix repair. One block owns one layer and copies its accepted
// quantized K/V byte ranges, then publishes that layer's device length after the bytes are
// visible. table = [k_src x n, v_src x n, k_dst x n, v_dst x n, len_dst x n]. The source may
// be peer memory; the destination and len pointer belong to the launching rank. Exact HY3 TP2
// geometry is k_bytes=544 and v_bytes=384 per accepted row and rank, but the scalar fallback
// keeps the primitive layout-generic.
extern "C" __global__ void copy_batch_uniform_kv_u8_set_len(
        const unsigned long long* __restrict__ table,
        int n,
        int rows,
        int k_row_bytes,
        int v_row_bytes,
        int k_src_stride,
        int v_src_stride,
        int logical_len) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const unsigned char* __restrict__ k_src = (const unsigned char*)(size_t)table[r];
    const unsigned char* __restrict__ v_src = (const unsigned char*)(size_t)table[n + r];
    unsigned char* __restrict__ k_dst = (unsigned char*)(size_t)table[2 * n + r];
    unsigned char* __restrict__ v_dst = (unsigned char*)(size_t)table[3 * n + r];
    int* __restrict__ len_dst = (int*)(size_t)table[4 * n + r];

    for (int row = 0; row < rows; ++row) {
        const unsigned char* __restrict__ ks = k_src + row * k_src_stride;
        unsigned char* __restrict__ kd = k_dst + row * k_row_bytes;
        const bool k_aligned = (((size_t)ks | (size_t)kd) & 15) == 0 && (k_row_bytes & 15) == 0;
        if (k_aligned) {
            const uint4* __restrict__ src = (const uint4*)ks;
            uint4* __restrict__ dst = (uint4*)kd;
            for (int i = threadIdx.x; i < (k_row_bytes >> 4); i += blockDim.x) dst[i] = src[i];
        } else {
            for (int i = threadIdx.x; i < k_row_bytes; i += blockDim.x) kd[i] = ks[i];
        }

        const unsigned char* __restrict__ vs = v_src + row * v_src_stride;
        unsigned char* __restrict__ vd = v_dst + row * v_row_bytes;
        const bool v_aligned = (((size_t)vs | (size_t)vd) & 15) == 0 && (v_row_bytes & 15) == 0;
        if (v_aligned) {
            const uint4* __restrict__ src = (const uint4*)vs;
            uint4* __restrict__ dst = (uint4*)vd;
            for (int i = threadIdx.x; i < (v_row_bytes >> 4); i += blockDim.x) dst[i] = src[i];
        } else {
            for (int i = threadIdx.x; i < v_row_bytes; i += blockDim.x) vd[i] = vs[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) *len_dst = logical_len;
}

// =====================================================================================
// qwen4_exp eager-arm kernels (qwen4exp-bringup-20260829, GPU-EAGER phase 7).
// Correctness-class oracles for the gated-residual/QSA/GDN/PLE program — geometry-generic,
// all f32, gated against memra-reference. Tuned twins are later perf-lane work.
// =====================================================================================

// Masked-visibility twin of sdpa_naive_f32 (QSA micro-block overlay, SEMANTICS.md §QSA
// indexer): identical loop structure, GQA mapping, and single-thread softmax; visibility =
// causal AND mask[qt, t]. `mask` is [T, T_kv] row-major u8 (0/1), one row per QUERY token,
// shared across heads (the indexer selects per token, not per head). A masked score takes
// the same -1e30 sentinel the causal arm uses, so expf underflows to exact 0.0f — identical
// to the reference's source-exclusion. The QSA tail rule guarantees >= 1 visible source per
// query; the HOST mask builder asserts that before launch (an all-masked row would 0/0).
extern "C" __global__ void sdpa_naive_mask_f32(const float* __restrict__ Q, const float* __restrict__ K,
                                               const float* __restrict__ V, float* __restrict__ O,
                                               const unsigned char* __restrict__ mask,
                                               int head_dim, int n_head, int n_head_kv, int T, int T_kv,
                                               float scale) {
    int head = blockIdx.x;
    int qt = blockIdx.y;
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);
    int tid = threadIdx.x;
    extern __shared__ float scores[];    // [T_kv]

    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;
    int q_pos = (T_kv - T) + qt;
    const unsigned char* mrow = mask + (size_t)qt * T_kv;

    for (int t = tid; t < T_kv; t += blockDim.x) {
        const float* k = K + ((size_t)t * n_head_kv + kv_head) * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * k[d];
        acc *= scale;
        if (t > q_pos || !mrow[t]) acc = -1e30f;
        scores[t] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -1e30f;
        for (int t = 0; t < T_kv; t++) mx = fmaxf(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < T_kv; t++) { float e = expf(scores[t] - mx); scores[t] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int t = 0; t < T_kv; t++) scores[t] *= inv;
    }
    __syncthreads();
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < T_kv; t++) {
            const float* v = V + ((size_t)t * n_head_kv + kv_head) * head_dim;
            acc += scores[t] * v[d];
        }
        o[d] = acc;
    }
}

// ---- QSA indexer block scoring (qwen4_exp long-context lane): one THREAD per (query
// row, complete micro-block) computes score = sum_h relu(q_h . pooled_k) / sqrt(head_dim)
// in fp32. Thread-per-block (not a warp reduction) is deliberate: the dim loop runs in the
// SAME sequential order as the host twin, so every score is BIT-IDENTICAL to
// `indexer_select_rows`'s host arithmetic and the top-k selects the same set. The pooled
// keys are the device mirror of the host pooled cache (post-mean/norm/rope, one row per
// complete block); queries are the per-row post-norm/post-rope index heads.
// q: [rows, heads*head_dim]; pooled: [n_blocks, head_dim]; out: [rows, n_blocks]. ----
extern "C" __global__ void qsa_index_score_f32(const float* __restrict__ q,
                                              const float* __restrict__ pooled,
                                              float* __restrict__ out,
                                              int heads, int head_dim, int n_blocks,
                                              int rows, float scale) {
    int block = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (block >= n_blocks || row >= rows) return;
    const float* k = pooled + (size_t)block * head_dim;
    const float* qr = q + (size_t)row * heads * head_dim;
    // EXPLICIT IEEE ops, no FMA contraction: the host twin does separate f32 multiply and
    // add, and nvcc's default `-fmad=true` fused the dot loop into fmaf, which differed
    // by 1 ULP on ~1 score in 10^3 (caught by the arm-0g bit gate — a differing score can
    // flip a near-tie block out of the top-k, i.e. change the attended set). Keep these
    // intrinsics if this kernel is ever retuned.
    float score = 0.0f;
    for (int h = 0; h < heads; h++) {
        const float* qh = qr + h * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; d++) dot = __fadd_rn(dot, __fmul_rn(qh[d], k[d]));
        // host twin: `score += dot.max(0.0)` then `score / scale` (DIVISION, matched).
        score = __fadd_rn(score, fmaxf(dot, 0.0f));
    }
    out[(size_t)row * n_blocks + block] = __fdiv_rn(score, scale);
}

// ---- f32 -> ASCENDING u32 order key: `f32::total_cmp` VERBATIM, then shifted into the
// unsigned domain. Rust's total_cmp is `let mut l = bits as i32; l ^= (((l >> 31) as u32)
// >> 1) as i32;` compared as i32 — so the xor mask is 0 for a clear sign bit and
// 0x7fffffff for a set one, and one more xor by 0x80000000 turns the i32 total order into
// an ascending u32. This is a strictly monotone map over the WHOLE f32 domain (both
// zeros, both infinities, every NaN payload), which is why the selection below carries NO
// non-negativity claim. Contrast `qwen4exp_route_topk_f32`, whose `~bits(w)` key is only
// the host comparator BECAUSE its weights are >= +0.0 — a domain-scoped shortcut that
// would silently mis-order here if a score were ever negative or NaN.
static __device__ __forceinline__ unsigned f32_total_asc_u32(float v) {
    unsigned u = __float_as_uint(v);
    unsigned m = ((unsigned)((int)u >> 31)) >> 1; // 0 or 0x7fffffff
    return (u ^ m) ^ 0x80000000u;
}

// ---- QSA indexer top-k SELECTION, device twin (262k perf lane): per query row, the
// pinned top-`budget` micro-block selection over the score slab, emitted ASCENDING by
// block index. This is `top_blocks_ascending` on device, and it exists because the host
// half of the indexer (`qsa.idx_host`) measured **83% of a deep prefill chunk** at a
// 131,072 fill — 51,235 ms of 61,700 — while EVERY GPU section stayed flat
// (research/qwen4exp-bringup-20260829/round2-box-receipts/LADDER.md §4c). Moving it here
// also deletes the score slab's blocking dtoh (up to 128 MB per sub-batch) in favour of a
// rows x budget u32 readback (4 MB at the target geometry).
//
// The order: key = (~f32_total_asc_u32(score) << 32) | block_index, and ASCENDING u64 key
// order IS the host `sel_cmp` (score desc under total_cmp, then block index asc). Keys are
// DISTINCT because the low 32 bits are the unique block index, so the k-th smallest key is
// a single well-defined element and "key <= T" selects exactly k blocks. Ties are the
// point, not an edge case: the zero-score tie class is structural on this family (relu-sum
// scores floor at +0.0 and a deep row has many), and a tie-blind selection would pick a
// DIFFERENT set with identical arithmetic.
//
// Algorithm: 8-pass radix select (one byte per pass, 256 smem bins) narrows the k-th
// smallest key exactly, then one ordered compaction pass emits every block whose key is
// <= it. Deliberately NOT the route kernel's "k rounds of block-wide min": that is O(k*n)
// and the geometries differ by three orders — k=10 over 512 experts there, k=512 over up
// to 65,536 blocks here (33.5 M comparisons per row x 2,048 rows x 12 layers per chunk
// would be SLOWER than the host it replaces). What transfers from that lane is the KEY
// ENCODING, not the loop.
//
// scores: [rows, stride] (row r reads its own prefix of `complete[r]`); complete: [rows]
// i32; out: [rows, budget] i32 block ids, ascending. Launcher pins blockDim 256 and
// guards complete[r] > budget for every row (so k == budget and every out slot is
// written). ----
extern "C" __global__ void qsa_index_topk_u32(const float* __restrict__ scores,
                                             const int* __restrict__ complete,
                                             int* __restrict__ out,
                                             int stride, int budget, int rows) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* s = scores + (size_t)row * stride;
    int n = complete[row];
    int k = budget < n ? budget : n;
    if (k <= 0) return;
    int tid = threadIdx.x;
    int nt = blockDim.x;
    __shared__ unsigned hist[256];
    __shared__ unsigned long long prefix_sh;
    __shared__ int need_sh;
    __shared__ unsigned wcnt[32];
    __shared__ unsigned tile_total;
    __shared__ unsigned base_sh;
    __shared__ int done_sh;
    if (tid == 0) {
        prefix_sh = 0ULL;
        need_sh = k;
        done_sh = 0;
    }
    __syncthreads();
    // ---- radix select: fix the k-th smallest key one byte at a time, most significant
    // first. Invariant: `prefix_sh` holds the bits already fixed and `need_sh` is the
    // 1-based rank still sought AMONG the keys matching that prefix.
    for (int pass = 0; pass < 8; pass++) {
        int shift = 56 - 8 * pass;
        unsigned long long pref = prefix_sh;
        // Bits above this pass's byte; 0 on pass 0 (nothing fixed yet).
        unsigned long long hi_mask = (pass == 0) ? 0ULL : (~0ULL << (shift + 8));
        for (int b = tid; b < 256; b += nt) hist[b] = 0u;
        __syncthreads();
        // Four loads in flight per thread (same keys, same counts as one at a time).
        for (int i0 = tid; i0 < n; i0 += 4 * nt) {
            float sv[4];
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int i = i0 + u * nt;
                sv[u] = i < n ? s[i] : 0.0f;
            }
            #pragma unroll
            for (int u = 0; u < 4; u++) {
                int i = i0 + u * nt;
                if (i >= n) break;
                unsigned long long kk =
                    ((unsigned long long)(~f32_total_asc_u32(sv[u])) << 32) | (unsigned)i;
                if ((kk & hi_mask) == (pref & hi_mask))
                    atomicAdd(&hist[(unsigned)((kk >> shift) & 0xffULL)], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int need = need_sh;
            unsigned run = 0u;
            int b = 0;
            for (; b < 255; b++) {
                unsigned c = hist[b];
                if (run + c >= (unsigned)need) break;
                run += c;
            }
            need_sh = need - (int)run;
            prefix_sh = pref | ((unsigned long long)(unsigned)b << shift);
            // Exact early exit: the whole bin is taken (its count equals the rank still
            // sought), so every key with this prefix is <= prefix | ones-below and no key
            // outside it moves: the remaining passes cannot change the selected set.
            if (hist[b] == (unsigned)need_sh) {
                prefix_sh |= (shift > 0) ? ((1ULL << shift) - 1ULL) : 0ULL;
                done_sh = 1;
            }
        }
        __syncthreads();
        if (done_sh) break;
    }
    unsigned long long thr = prefix_sh;
    // ---- ordered compaction: thread j owns the contiguous slice [j*c, (j+1)*c) of the row,
    // counts its keys <= thr, one block-wide exclusive scan of the counts gives each slice's
    // output base, and every thread writes its slice's hits in ascending order. The same
    // ascending block ids as walking the row tile by tile, with two barriers instead of four
    // per 1,024 blocks.
    __shared__ unsigned scan_sh[1024];
    const int c = (n + nt - 1) / nt;
    const int lo = tid * c;
    const int hi = min(n, lo + c);
    unsigned mine = 0u;
    for (int i = lo; i < hi; i++) {
        unsigned long long kk = ((unsigned long long)(~f32_total_asc_u32(s[i])) << 32) | (unsigned)i;
        mine += (kk <= thr) ? 1u : 0u;
    }
    scan_sh[tid] = mine;
    __syncthreads();
    // Hillis-Steele inclusive scan over nt (<= 1024) counts.
    for (int o = 1; o < nt; o <<= 1) {
        unsigned v = (tid >= o) ? scan_sh[tid - o] : 0u;
        __syncthreads();
        scan_sh[tid] += v;
        __syncthreads();
    }
    unsigned pos = scan_sh[tid] - mine;
    for (int i = lo; i < hi && pos < (unsigned)budget; i++) {
        unsigned long long kk = ((unsigned long long)(~f32_total_asc_u32(s[i])) << 32) | (unsigned)i;
        if (kk <= thr) {
            out[(size_t)row * budget + pos] = i;
            pos++;
        }
    }
}

// Multi-CTA exact top-k: grid (C, rows), 256 threads, each thread holds IPT keys in registers.
// Selects the k smallest keys of (~asc(score) << 32 | index), i.e. the same set as qsa_index_topk_u32,
// written in ascending index order. CTAs of one row meet at a per-row barrier in global memory.
#define MC_T 256
#define MC_IPT 16
static __device__ __forceinline__ void mc_row_barrier(unsigned* cnt, volatile unsigned* gen, unsigned C) {
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned g = *gen;
        __threadfence();
        if (atomicInc(cnt, C - 1) == C - 1) {
            atomicAdd((unsigned*)gen, 1u);
        } else {
            while (*gen == g) { }
        }
        __threadfence();
    }
    __syncthreads();
}
extern "C" __global__ void __launch_bounds__(MC_T) qsa_index_topk_mcta_u32(
        const float* __restrict__ scores, const int* __restrict__ complete, int* __restrict__ out,
        int stride, int budget, int rows, unsigned* __restrict__ bar, unsigned* __restrict__ ghist) {
    const int row = blockIdx.y;
    const unsigned C = gridDim.x;
    const int cta = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;
    const int n = complete[row];
    const int k = budget < n ? budget : n;
    if (k <= 0) return;   // uniform across the row's CTAs: no barrier is entered
    unsigned* cnt = bar + row * 2;
    volatile unsigned* gen = (volatile unsigned*)(bar + row * 2 + 1);
    // ghist layout: [rows][C][256] per-CTA counts (rewritten every pass after a barrier).
    unsigned* my_h = ghist + ((size_t)row * C + cta) * 256;
    const float* s = scores + (size_t)row * stride;
    const int per_cta = MC_T * MC_IPT;
    const int base = cta * per_cta + tid * MC_IPT;   // thread owns a contiguous slice
    unsigned key[MC_IPT];
    #pragma unroll
    for (int u = 0; u < MC_IPT; u++) {
        int i = base + u;
        key[u] = i < n ? ~f32_total_asc_u32(s[i]) : 0xffffffffu;
    }
    __shared__ unsigned hist[256];
    __shared__ unsigned prefix_sh, need_sh, done_sh, wsum[MC_T / 32];
    unsigned T, m;
    if (k >= n) {
        T = 0xffffffffu; m = 0xffffffffu;
    } else {
        if (tid == 0) { prefix_sh = 0u; need_sh = (unsigned)k; done_sh = 0u; }
        for (int pass = 0; pass < 4; pass++) {
            const int shift = 24 - 8 * pass;
            const unsigned hi_mask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
            hist[tid] = 0u;
            __syncthreads();
            const unsigned pref = prefix_sh;
            #pragma unroll
            for (int u = 0; u < MC_IPT; u++) {
                // padding keys (i >= n) are excluded explicitly
                if (base + u < n && (key[u] & hi_mask) == (pref & hi_mask))
                    atomicAdd(&hist[(key[u] >> shift) & 0xffu], 1u);
            }
            __syncthreads();
            my_h[tid] = hist[tid];
            mc_row_barrier(cnt, gen, C);
            // every CTA sums the row's C histograms identically
            unsigned tot = 0u;
            for (unsigned c = 0; c < C; c++)
                tot += ((volatile unsigned*)ghist)[((size_t)row * C + c) * 256 + tid];
            // exclusive scan over 256 bins (warp shuffles + warp sums)
            unsigned v = tot;
            const int lane = tid & 31, w = tid >> 5;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { unsigned y = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += y; }
            if (lane == 31) wsum[w] = v;
            __syncthreads();
            unsigned wb = 0u;
            for (int j = 0; j < w; j++) wb += wsum[j];
            const unsigned incl = wb + v, excl = incl - tot;
            const unsigned need = need_sh;
            __syncthreads();
            if (excl < need && incl >= need) {
                need_sh = need - excl;
                prefix_sh = pref | ((unsigned)tid << shift);
                if (tot == need - excl) { prefix_sh |= shift > 0 ? ((1u << shift) - 1u) : 0u; done_sh = 1u; }
            }
            // second barrier: nobody may overwrite my_h for the next pass before all CTAs summed
            mc_row_barrier(cnt, gen, C);
            if (done_sh) break;
        }
        T = prefix_sh;
        m = done_sh ? 0xffffffffu : need_sh;   // ties at T: take the first m by index
    }
    // ---- ordered compaction across the row
    unsigned lt = 0u, eq = 0u;
    #pragma unroll
    for (int u = 0; u < MC_IPT; u++) {
        if (base + u < n) { lt += key[u] < T; eq += key[u] == T; }
    }
    // block scan of (lt, eq) packed? keep two scans via shuffles
    __shared__ unsigned slt[MC_T / 32], seq[MC_T / 32], cta_tot[2];
    const int lane = tid & 31, w = tid >> 5;
    unsigned a = lt, b = eq;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        unsigned ya = __shfl_up_sync(0xffffffffu, a, o), yb = __shfl_up_sync(0xffffffffu, b, o);
        if (lane >= o) { a += ya; b += yb; }
    }
    if (lane == 31) { slt[w] = a; seq[w] = b; }
    __syncthreads();
    unsigned wa = 0u, wbq = 0u;
    for (int j = 0; j < w; j++) { wa += slt[j]; wbq += seq[j]; }
    unsigned lt_before = wa + a - lt, eq_before = wbq + b - eq;
    if (tid == MC_T - 1) { cta_tot[0] = wa + a; cta_tot[1] = wbq + b; }
    __syncthreads();
    // publish CTA totals, meet, then sum the totals of the CTAs before me
    if (tid == 0) { my_h[0] = cta_tot[0]; my_h[1] = cta_tot[1]; }
    mc_row_barrier(cnt, gen, C);
    if (tid < 32) {
        unsigned pa = 0u, pb = 0u;
        for (int c = tid; c < cta; c += 32) {
            pa += ((volatile unsigned*)ghist)[((size_t)row * C + c) * 256 + 0];
            pb += ((volatile unsigned*)ghist)[((size_t)row * C + c) * 256 + 1];
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) { pa += __shfl_xor_sync(0xffffffffu, pa, o); pb += __shfl_xor_sync(0xffffffffu, pb, o); }
        if (tid == 0) { cta_tot[0] = pa; cta_tot[1] = pb; }
    }
    __syncthreads();
    lt_before += cta_tot[0]; eq_before += cta_tot[1];
    int* o = out + (size_t)row * budget;
    #pragma unroll
    for (int u = 0; u < MC_IPT; u++) {
        int i = base + u;
        if (i < n) {
            unsigned kk = key[u];
            bool sel = kk < T || (kk == T && eq_before < m);
            if (sel) {
                unsigned pos = lt_before + (eq_before < m ? eq_before : m);
                if (pos < (unsigned)budget) o[pos] = i;
            }
            lt_before += kk < T; eq_before += kk == T;
        }
    }
    // keep ghist reusable: the next launch's first barrier separates its writes from these reads
    mc_row_barrier(cnt, gen, C);
}

// ---- Row-window column-slice copy (devtwin indexer cache): dst[dst_row + r][0..width)
// = src[r*src_stride + src_col ..], r in [0, rows). Pure element moves — exact bytes,
// no arithmetic; appends the k-part of the indexer projection rows to the DEVICE
// raw-key cache without a host round trip. ----
extern "C" __global__ void copy_rows_col_f32(const float* __restrict__ src,
                                             float* __restrict__ dst,
                                             int rows, int width, long src_stride,
                                             long src_col, long dst_row) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * width;
    if (i >= total) return;
    long r = i / width;
    long c = i - r * width;
    dst[(dst_row + r) * (long)width + c] = src[r * src_stride + src_col + c];
}

// ---- qwen4_exp MoE router, device twin (devtwin lane): per token row, the FULL
// host_route_softmax_topk program on device — softmax over `experts` logits, top-`selected`
// under the pinned tie rule (weight desc, index asc), renormalize with the denominator
// floor. The order-SENSITIVE f32 sums (softmax sum, denominator sum) run on thread 0
// SEQUENTIALLY in index/selection order over smem — the host twin's op order verbatim;
// everything order-FREE is parallel: the max fold (fmaxf is associative+commutative, any
// order is bit-exact), exp, the divisions, and the top-k (k rounds of block-wide strict
// min over distinct 64-bit keys — a total order enumerated smallest-first is
// order-of-evaluation-free). EXPLICIT IEEE intrinsics, no FMA contraction (the
// qsa_index_score lesson above).
//
// exp is the ONE op whose bits are not host-guaranteed: the host twin rounds through libm
// expf; this kernel computes exp in double (CUDA exp(double), <= 1 ulp double error) and
// rounds once to f32 — correctly-rounded f32 except when the double result sits within a
// double-ulp of an f32 rounding boundary (~2^-29 per call). The devtwin contract gates it:
// the selection set+order must equal the host twin EXACTLY and weights within documented
// ULP (gate_route_kernel + the MEMRA_Q4E_ROUTER_AUDIT live twin over real decode rows).
//
// Tie-rule note (why selection cannot run on raw logits): f32 exp maps ~2 adjacent logits
// near the max onto one weight, and the host tie rule breaks WEIGHT ties by index — a
// logits-ordered top-k would resolve those rows differently. The kernel therefore selects
// on the divided softmax weights, exactly like the host.
//
// Weights are >= +0.0 (exp then positive division), so their IEEE bit patterns order as
// unsigned ints == f32 total_cmp on this domain (-0.0/NaN unreachable from finite logits).
//
// logits: [rows, experts]; sel/w_out: [rows, selected]; tok_raw: optional [rows, selected]
// i32 slot->token map (tok[r*selected+j] = tok_base + r), 0 to skip — feeds the gufuse
// tok_map so the verify merged path needs no host-built map. Dynamic smem = experts f32.
extern "C" __global__ void qwen4exp_route_topk_f32(const float* __restrict__ logits,
                                                   int* __restrict__ sel,
                                                   float* __restrict__ w_out,
                                                   unsigned long long tok_raw,
                                                   int experts, int selected, int rows,
                                                   int tok_base, float denom_floor) {
    // Dynamic smem: w[experts] f32, then keys[experts] u64 (experts EVEN keeps the u64
    // slab 8-byte aligned — launcher guard).
    extern __shared__ float w[];
    unsigned long long* keys = (unsigned long long*)(w + experts);
    __shared__ float redf[32];
    __shared__ unsigned long long red64[32];
    __shared__ unsigned long long last_sh;
    __shared__ float bcast;
    __shared__ int top_i[32];
    __shared__ float top_w[32];
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const float* x = logits + (size_t)row * experts;
    // Max fold, PARALLEL tree: fmaxf is associative and commutative (incl. its
    // NaN-ignoring arm), so ANY reduction order produces the identical bits to the
    // host's sequential fold. (Perf postmortem, v1/v2: v1 ran every phase on thread 0
    // over GLOBAL memory (~54 us/launch on the rig bench); v2 moved data to smem but
    // kept the top-k as a serial insertion over thread-LOCAL arrays, which spill to
    // local memory under dynamic indexing — the phase bisect measured the top-k alone
    // at 48 of the 54 us. v3 parallelizes selection as k rounds of block-wide min over
    // a 64-bit key (below); order-SENSITIVE reductions stay sequential over smem.)
    float mx = -INFINITY;
    for (int i = tid; i < experts; i += blockDim.x) mx = fmaxf(mx, x[i]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffff, mx, off));
    if ((tid & 31) == 0) redf[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? redf[tid] : -INFINITY;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, off));
        if (tid == 0) bcast = v;
    }
    __syncthreads();
    mx = bcast;
    for (int i = tid; i < experts; i += blockDim.x)
        w[i] = (float)exp((double)__fsub_rn(x[i], mx));
    __syncthreads();
    if (tid == 0) {
        // Host softmax sum: sequential over index order on the ROUNDED exp values
        // (f32 addition is order-sensitive — this chain IS the host's, over smem).
        float sum = 0.0f;
        for (int i = 0; i < experts; i++) sum = __fadd_rn(sum, w[i]);
        bcast = sum;
    }
    __syncthreads();
    float sum = bcast;
    // Divide (order-free per element) and build the selection key: ascending u64 order
    // of key = (~bits(w) << 32) | idx IS the host comparator (weight desc via
    // total_cmp, index asc) on this domain — weights are >= +0.0 (exp then positive
    // division), where IEEE bit patterns order as unsigned ints. Keys are distinct
    // (idx unique), so k rounds of strict block-min enumerate the selection in the
    // host's emitted order, ties included.
    for (int i = tid; i < experts; i += blockDim.x) {
        float wi = __fdiv_rn(w[i], sum);
        w[i] = wi;
        keys[i] = ((unsigned long long)(~__float_as_uint(wi)) << 32) | (unsigned)i;
    }
    __syncthreads();
    int k = selected < experts ? selected : experts;
    unsigned long long last = 0;
    for (int j = 0; j < k; j++) {
        unsigned long long m = ~0ULL;
        for (int i = tid; i < experts; i += blockDim.x) {
            unsigned long long kb = keys[i];
            if (kb > last && kb < m) m = kb;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            m = min(m, __shfl_down_sync(0xffffffff, m, off));
        if ((tid & 31) == 0) red64[tid >> 5] = m;
        __syncthreads();
        if (tid < 32) {
            unsigned long long v = (tid < (blockDim.x + 31) / 32) ? red64[tid] : ~0ULL;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v = min(v, __shfl_down_sync(0xffffffff, v, off));
            if (tid == 0) {
                last_sh = v;
                top_i[j] = (int)(v & 0xffffffffu);
                top_w[j] = __uint_as_float(~(unsigned)(v >> 32));
            }
        }
        __syncthreads();
        last = last_sh;
        __syncthreads();
    }
    if (tid == 0) {
        // Host denominator: sum over the SELECTION order, then the floor via f32::max.
        float denom = 0.0f;
        for (int j = 0; j < k; j++) denom = __fadd_rn(denom, top_w[j]);
        denom = fmaxf(denom, denom_floor);
        int* tok = (int*)(size_t)tok_raw;
        for (int j = 0; j < k; j++) {
            sel[(size_t)row * selected + j] = top_i[j];
            w_out[(size_t)row * selected + j] = __fdiv_rn(top_w[j], denom);
            if (tok) tok[(size_t)row * selected + j] = tok_base + row;
        }
    }
}

// ---- Block-list QSA attention (qwen4_exp long-context lane): per query row, attend the
// row's OWN ascending position list instead of a dense [T, T_kv] mask — smem scales with
// the bounded selection (budget*block + tail <= 2052 on real geometry), never with T_kv.
// BIT-IDENTICAL to sdpa_naive_mask_f32 on the same selection: there, a masked entry's
// score is -1e30, whose exp underflows to exactly 0.0f, and adding 0.0f terms (softmax
// sum) or 0.0f*v (weighted V) in the same ascending-position order changes no float —
// dropping them here reproduces every accumulation bit. Phases mirror the masked kernel:
// per-position dots (parallel over selected entries), single-thread max/exp/normalize in
// selection order, per-dim weighted V over selected entries ascending. ----
extern "C" __global__ void sdpa_blocklist_f32(const float* __restrict__ Q, const float* __restrict__ K,
                                              const float* __restrict__ V, float* __restrict__ O,
                                              const int* __restrict__ pos_list,
                                              const int* __restrict__ row_meta,
                                              int head_dim, int n_head, int n_head_kv, int T,
                                              int max_count, float scale) {
    int head = blockIdx.x;
    int qt = blockIdx.y;
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);
    int tid = threadIdx.x;
    extern __shared__ float smem_raw[];
    int* spos = (int*)smem_raw;            // [max_count]
    float* scores = smem_raw + max_count;  // [max_count]

    int off = row_meta[2 * qt];
    int count = row_meta[2 * qt + 1];
    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;

    for (int i = tid; i < count; i += blockDim.x) {
        int t = pos_list[off + i];
        spos[i] = t;
        const float* k = K + ((size_t)t * n_head_kv + kv_head) * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * k[d];
        scores[i] = acc * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -1e30f;
        for (int i = 0; i < count; i++) mx = fmaxf(mx, scores[i]);
        float sum = 0.0f;
        for (int i = 0; i < count; i++) { float e = expf(scores[i] - mx); scores[i] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int i = 0; i < count; i++) scores[i] *= inv;
    }
    __syncthreads();
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < count; i++) {
            const float* v = V + ((size_t)spos[i] * n_head_kv + kv_head) * head_dim;
            acc += scores[i] * v[d];
        }
        o[d] = acc;
    }
}

// Geometry-generic sequential Gated DeltaNet scan — the memra-reference `gated_delta_net`
// twin (gdn_scan_s128 is the tuned d_state=128 form; this one takes any hk/hv, including
// the qwen4_exp tiny fixture's 4/4). Consumes the POST-conv fused qkv TOKEN-major
// [T, conv_dim] (conv_dim = 2*nk*hk + nv*hv, silu already applied by dwconv_causal_f32),
// l2-normalizes q/k per (token, key-head) in-kernel (1/sqrt(sum_sq + eps), the reference
// l2_normalize_rows form), applies beta = sigmoid(beta_raw) and decay = expf(g_log)
// (g_log from gdn_glog_f32: a * softplus(alpha + dt_bias)). The z-gate activation is NOT
// here — the caller composes rms_norm + sigmoid/silu ⊙ (qwen4_exp = sigmoid, SEMANTICS.md
// §GDN). State layout [nv, hv, hk] == ReferenceLayerState::Recurrent::matrix, updated in
// place. Grid (nv), block (hv) — launch EXACT dims (in-loop __syncthreads). hk <= 128.
// Sequential over T per the reference recurrence; eager-arm oracle, not a serving kernel.
extern "C" __global__ void gdn_scan_naive_f32(
        const float* __restrict__ qkv, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, float* __restrict__ state, float* __restrict__ o,
        int nk, int nv, int hk, int hv, int T, float scale, float eps) {
    int h = blockIdx.x;
    int col = threadIdx.x;
    int kh = h % nk;
    int conv_dim = 2 * nk * hk + nv * hv;
    extern __shared__ float sh[];                 // [2*hk + 2]: qrow, krow, inv-norms
    float* qrow = sh;
    float* krow = sh + hk;
    float* norms = sh + 2 * hk;
    float* srow = state + ((size_t)h * hv + col) * hk;
    float s[128];
    for (int i = 0; i < hk; i++) s[i] = srow[i];
    for (int t = 0; t < T; t++) {
        const float* row = qkv + (size_t)t * conv_dim;
        if (col == 0) {
            float qs = 0.0f, ks = 0.0f;
            for (int i = 0; i < hk; i++) {
                float qv = row[kh * hk + i];
                float kv = row[nk * hk + kh * hk + i];
                qrow[i] = qv; krow[i] = kv;
                qs += qv * qv; ks += kv * kv;
            }
            norms[0] = 1.0f / sqrtf(qs + eps);
            norms[1] = 1.0f / sqrtf(ks + eps);
        }
        __syncthreads();
        float g = expf(g_log[(size_t)t * nv + h]);
        float b = 1.0f / (1.0f + expf(-beta_raw[(size_t)t * nv + h]));
        float vcol = row[2 * nk * hk + h * hv + col];
        float qn = norms[0], kn = norms[1];
        float kv_dot = 0.0f;
        for (int i = 0; i < hk; i++) kv_dot += s[i] * (krow[i] * kn);
        float delta = (vcol - g * kv_dot) * b;
        float attn = 0.0f;
        for (int i = 0; i < hk; i++) {
            float sn = g * s[i] + (krow[i] * kn) * delta;
            s[i] = sn;
            attn += sn * (qrow[i] * qn);
        }
        o[(size_t)t * (nv * hv) + h * hv + col] = attn * scale;
        __syncthreads();                          // qrow/krow rewritten next t
    }
    for (int i = 0; i < hk; i++) srow[i] = s[i];
}

// Decode-step (T==1) twin of gdn_scan_naive_f32 (qwen4_exp perf round 3): the naive
// kernel at t=1 launches `nv` blocks (48 on a 188-SM card) with s[128] per THREAD in
// registers — latency-bound, most of the card idle. This twin flips the parallelism:
// grid (nv, hv) = 6144 blocks at the artifact geometry, block hk threads, each thread
// holding ONE state element. Same math per element (l2 norms with the same 1/sqrt(sum+eps)
// form, decay expf(g_log), beta sigmoid, delta rule, out attn*scale); the three row sums
// (q/k square sums, kv_dot, attn) run as block reduction TREES instead of the naive
// kernel's sequential loops — the accumulation class, gated by its own real-geometry
// oracle (`gate_gdn_scan_step`) + the real-checkpoint gates. The q/k norm reduce is
// recomputed redundantly per value-column block (hv× per head) — 2*hk loads, cheap.
// Geometry: hk % 32 == 0 (full-warp shuffles), hk <= 1024; the tiny plan (hk 4) keeps
// the naive kernel. State layout [nv, hv, hk] updated in place, exactly as naive.
__device__ __forceinline__ float gdn_scan_step_core(
        const float* __restrict__ qkv, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, float s, float* __restrict__ o,
        int nk, int nv, int hk, int hv, float scale, float eps, float* redq, float* redk) {
    int h = blockIdx.x;
    int col = blockIdx.y;
    int kh = h % nk;
    int tid = threadIdx.x;
    float qv = qkv[kh * hk + tid];
    float kv = qkv[nk * hk + kh * hk + tid];
    // Dual block reduce: qs and ks together (one shared round-trip).
    float aq = qv * qv, ak = kv * kv;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        aq += __shfl_down_sync(0xffffffff, aq, off);
        ak += __shfl_down_sync(0xffffffff, ak, off);
    }
    if ((tid & 31) == 0) { redq[tid >> 5] = aq; redk[tid >> 5] = ak; }
    __syncthreads();
    if (tid < 32) {
        float vq = (tid < (blockDim.x + 31) / 32) ? redq[tid] : 0.0f;
        float vk = (tid < (blockDim.x + 31) / 32) ? redk[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            vq += __shfl_down_sync(0xffffffff, vq, off);
            vk += __shfl_down_sync(0xffffffff, vk, off);
        }
        if (tid == 0) { redq[0] = 1.0f / sqrtf(vq + eps); redk[0] = 1.0f / sqrtf(vk + eps); }
    }
    __syncthreads();
    float qn = qv * redq[0];
    float kn = kv * redk[0];
    float g = expf(g_log[h]);
    float b = 1.0f / (1.0f + expf(-beta_raw[h]));
    float vcol = qkv[2 * nk * hk + h * hv + col];
    // Every thread has read redq[0]/redk[0] above; fence before they are reused as
    // reduction scratch (a delayed warp must not read a partial store).
    __syncthreads();
    // kv_dot = <state_row, kn>
    float acc = s * kn;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if ((tid & 31) == 0) redq[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? redq[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) redq[0] = v;
    }
    __syncthreads();
    float delta = (vcol - g * redq[0]) * b;
    float sn = g * s + kn * delta;
    // attn = <state_row_new, qn>
    float att = sn * qn;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) att += __shfl_down_sync(0xffffffff, att, off);
    if ((tid & 31) == 0) redk[tid >> 5] = att;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? redk[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) o[(size_t)h * hv + col] = v * scale;
    }
    return sn;
}

__device__ __forceinline__ void gdn_scan_step_body(
        const float* __restrict__ qkv, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, float* __restrict__ state, float* __restrict__ o,
        int nk, int nv, int hk, int hv, float scale, float eps) {
    __shared__ float redq[32];
    __shared__ float redk[32];
    float* srow = state + ((size_t)blockIdx.x * hv + blockIdx.y) * hk;
    float s = srow[threadIdx.x];
    srow[threadIdx.x] = gdn_scan_step_core(qkv, g_log, beta_raw, s, o, nk, nv, hk, hv, scale, eps,
                                           redq, redk);
}

extern "C" __global__ void gdn_scan_step_f32(
        const float* __restrict__ qkv, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, float* __restrict__ state, float* __restrict__ o,
        int nk, int nv, int hk, int hv, float scale, float eps) {
    gdn_scan_step_body(qkv, g_log, beta_raw, state, o, nk, nv, hk, hv, scale, eps);
}

// Multi-session decode (batch rows): gdn_scan_step_f32 per session in ONE launch, grid
// (nv, hv, B); session b reads row b of qkv/g_log/beta, writes row b of o, and updates its
// own state through the pointer table. Same per-element math as gdn_scan_step_f32.
extern "C" __global__ void gdn_scan_step_batch_f32(
        const float* __restrict__ qkv, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, const unsigned long long* __restrict__ states,
        float* __restrict__ o, int nk, int nv, int hk, int hv, float scale, float eps) {
    int b = blockIdx.z;
    int conv_dim = 2 * nk * hk + nv * hv;
    gdn_scan_step_body(qkv + (size_t)b * conv_dim, g_log + (size_t)b * nv, beta_raw + (size_t)b * nv,
                       reinterpret_cast<float*>(states[b]), o + (size_t)b * nv * hv, nk, nv, hk,
                       hv, scale, eps);
}

// Verify-exact multi-token step (gdnmt): T consecutive columns of ONE session in one launch.
// Each block owns one state row exactly as gdn_scan_step_f32 does; the state element stays in
// a register across columns, the per-column snapshot (the rewind checkpoint) is written from
// that register, and the shared per-column math is gdn_scan_step_core — the SAME function the
// t == 1 decode kernel runs, so every column is bit-identical to a per-token launch followed
// by a state copy, without T state reloads/stores and T device copies. Verification
// only needs the proper prefixes: the full chunk already lives in state.
extern "C" __global__ void gdn_scan_step_multi_f32(
        const float* __restrict__ conv_out, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, float* __restrict__ state, float* __restrict__ snaps,
        float* __restrict__ o, int nk, int nv, int hk, int hv, float scale, float eps, int T,
        int snap_count) {
    __shared__ float redq[32];
    __shared__ float redk[32];
    const int conv_dim = 2 * nk * hk + nv * hv;
    const size_t state_len = (size_t)nv * hv * hk;
    const size_t idx = ((size_t)blockIdx.x * hv + blockIdx.y) * hk + threadIdx.x;
    float s = state[idx];
    for (int tok = 0; tok < T; tok++) {
        if (tok) __syncthreads();
        s = gdn_scan_step_core(conv_out + (size_t)tok * conv_dim, g_log + (size_t)tok * nv,
                               beta_raw + (size_t)tok * nv, s, o + (size_t)tok * nv * hv, nk, nv,
                               hk, hv, scale, eps, redq, redk);
        if (tok < snap_count) snaps[(size_t)tok * state_len + idx] = s;
    }
    state[idx] = s;
}

// ---- gdnw: warp-per-row GDN step scan (Ada lane 2026-12-18) -------------------------------
// One WARP owns one state row (hk == 128: four elements per lane, lane + 32*i), four rows per
// 128-thread block, so the three row reductions (q/k square sums, kv_dot, attn) are warp xor
// trees with no block barrier. Same per-element math as gdn_scan_step_core; the reduction
// order differs (an accumulation class), so decode (t == 1) and verify (T columns) both run
// THIS core under the seam and stay bit-identical to each other.
__device__ __forceinline__ void gdn_w_core(
        const float* __restrict__ qkv, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, float s[4], float* __restrict__ o,
        int nk, int hk, int hv, int h, int col, int lane, float scale, float eps) {
    const int kh = h % nk;
    float q[4], k[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        q[i] = qkv[kh * hk + lane + 32 * i];
        k[i] = qkv[nk * hk + kh * hk + lane + 32 * i];
    }
    float aq = q[0] * q[0], ak = k[0] * k[0];
    #pragma unroll
    for (int i = 1; i < 4; i++) {
        aq = fmaf(q[i], q[i], aq);
        ak = fmaf(k[i], k[i], ak);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        aq += __shfl_xor_sync(0xffffffff, aq, off);
        ak += __shfl_xor_sync(0xffffffff, ak, off);
    }
    const float rq = 1.0f / sqrtf(aq + eps), rk = 1.0f / sqrtf(ak + eps);
    const float g = expf(g_log[h]);
    const float b = 1.0f / (1.0f + expf(-beta_raw[h]));
    const float vcol = qkv[2 * nk * hk + h * hv + col];
    float kn[4], qn[4];
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        qn[i] = q[i] * rq;
        kn[i] = k[i] * rk;
        acc = fmaf(s[i], kn[i], acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, off);
    const float delta = (vcol - g * acc) * b;
    float att = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        s[i] = g * s[i] + kn[i] * delta;
        att = fmaf(s[i], qn[i], att);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) att += __shfl_xor_sync(0xffffffff, att, off);
    if (lane == 0) o[(size_t)h * hv + col] = att * scale;
}

// t == 1. grid (nv, hv / 4), block 128 (warp w -> column blockIdx.y * 4 + w). hk == 128.
extern "C" __global__ void gdn_scan_step_w_f32(
        const float* __restrict__ qkv, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, float* __restrict__ state, float* __restrict__ o,
        int nk, int nv, int hk, int hv, float scale, float eps) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x, col = blockIdx.y * 4 + (threadIdx.x >> 5);
    float* srow = state + ((size_t)h * hv + col) * hk;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) s[i] = srow[lane + 32 * i];
    gdn_w_core(qkv, g_log, beta_raw, s, o, nk, hk, hv, h, col, lane, scale, eps);
    #pragma unroll
    for (int i = 0; i < 4; i++) srow[lane + 32 * i] = s[i];
}

// T verify columns; snapshots of the first snap_count post-step states (rewind checkpoints).
extern "C" __global__ void gdn_scan_step_multi_w_f32(
        const float* __restrict__ conv_out, const float* __restrict__ g_log,
        const float* __restrict__ beta_raw, float* __restrict__ state, float* __restrict__ snaps,
        float* __restrict__ o, int nk, int nv, int hk, int hv, float scale, float eps, int T,
        int snap_count) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x, col = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int conv_dim = 2 * nk * hk + nv * hv;
    const size_t state_len = (size_t)nv * hv * hk;
    const size_t base = ((size_t)h * hv + col) * hk;
    float s[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) s[i] = state[base + lane + 32 * i];
    for (int tok = 0; tok < T; tok++) {
        gdn_w_core(conv_out + (size_t)tok * conv_dim, g_log + (size_t)tok * nv,
                   beta_raw + (size_t)tok * nv, s, o + (size_t)tok * nv * hv, nk, hk, hv, h, col,
                   lane, scale, eps);
        if (tok < snap_count) {
            #pragma unroll
            for (int i = 0; i < 4; i++) snaps[(size_t)tok * state_len + base + lane + 32 * i] = s[i];
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; i++) state[base + lane + 32 * i] = s[i];
}

// Multi-session decode: the GDN causal conv (silu, dilation 1, history = the last K-1 raw
// rows) for row b of qkv against session b's history (pointer table), then the history roll
// (drop the oldest row, append row b) in place. Each thread owns one (b, c): reads finish
// before its writes. Tap order and arithmetic are dwconv_causal_f32's at T == 1, Th == K-1.
extern "C" __global__ void gdn_conv_step_batch_f32(
        const float* __restrict__ qkv, const unsigned long long* __restrict__ hists,
        const float* __restrict__ w, float* __restrict__ y, int B, int C, int K) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * C) return;
    int b = (int)(idx / C);
    int c = (int)(idx % C);
    float* hist = reinterpret_cast<float*>(hists[b]);
    float xcur = qkv[(size_t)b * C + c];
    float acc = 0.0f;
    for (int tap = 0; tap < K; tap++) {
        float xv = (tap == K - 1) ? xcur : hist[(size_t)tap * C + c];
        acc += xv * w[(size_t)c * K + tap];
    }
    y[(size_t)b * C + c] = acc / (1.0f + expf(-acc));
    for (int tap = 0; tap + 1 < K - 1; tap++) hist[(size_t)tap * C + c] = hist[(size_t)(tap + 1) * C + c];
    if (K >= 2) hist[(size_t)(K - 2) * C + c] = xcur;
}

// One thread owns a channel through the whole verify chunk. Save both rewind
// inputs before rolling the live 3-row history. This also covers T=2, when
// the oldest retained row comes from history, not the current chunk.
#if __CUDA_ARCH__ == 890
extern "C" __global__ void gdn_verify_conv4_f32(
        const float* __restrict__ x, float* __restrict__ hist,
        const float* __restrict__ w, float* __restrict__ y,
        float* __restrict__ before, float* __restrict__ raw, int T, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float a = hist[c], b = hist[C+c], d = hist[2*C+c];
    before[c] = a;
    before[C+c] = b;
    before[2*C+c] = d;
    const float4 taps = reinterpret_cast<const float4*>(w)[c];
    for (int t = 0; t < T; ++t) {
        const int i = t*C+c;
        float v = x[i];
        raw[i] = v;
        float acc = 0.0f;
        acc += a * taps.x;
        acc += b * taps.y;
        acc += d * taps.z;
        acc += v * taps.w;
        y[i] = acc / (1.0f + expf(-acc));
        a = b;
        b = d;
        d = v;
    }
    hist[c] = a;
    hist[C+c] = b;
    hist[2*C+c] = d;
}
#endif

// Depthwise causal conv, TOKEN-major, arbitrary dilation, explicit history rows — the
// qwen4_exp eager conv (GDN conv dilation=1; PLE conv dilation=max_ngram with left-reach
// (K-1)*dilation, SEMANTICS.md §PLE). x [T, C] current rows; hist [Th, C] cached left
// context (Th = 0 on a fresh prefill; decode passes the cached tail rows); w [C, K].
// source = t - (K-1-tap)*dilation reads x, then hist (at Th + source), then implicit zero
// (the reference's `source >= 0` skip). mode 0: y = conv; 1: y = silu(conv);
// 2: y += silu(conv) (the PLE residual add).
extern "C" __global__ void dwconv_causal_f32(const float* __restrict__ x, const float* __restrict__ hist,
                                             const float* __restrict__ w, float* __restrict__ y,
                                             int T, int Th, int C, int K, int dilation, int mode) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)T * C) return;
    int t = (int)(idx / C);
    int c = (int)(idx % C);
    float acc = 0.0f;
    for (int tap = 0; tap < K; tap++) {
        int src = t - (K - 1 - tap) * dilation;
        float xv;
        if (src >= 0) {
            xv = x[(size_t)src * C + c];
        } else if (src + Th >= 0) {
            xv = hist[(size_t)(src + Th) * C + c];
        } else {
            continue;
        }
        acc += xv * w[(size_t)c * K + tap];
    }
    if (mode == 0) {
        y[idx] = acc;
    } else {
        float s = acc / (1.0f + expf(-acc));
        if (mode == 1) y[idx] = s; else y[idx] += s;
    }
}

// Selected-experts NVFP4 matvec over the AS-STORED modelopt layout (qwen4_exp perf lane,
// research/qwen4exp-bringup-20260829/perf/): codes [E, out_f, in_f/2] u8 — element g of a
// row sits at byte g/2, low nibble g even / high nibble g odd — and scales
// [E, out_f, in_f/16] UE4M3 (modelopt convention: NaN code mag 0x7F -> 0.0, sign bit
// honored, denormal man/8 * 2^-6), per-expert f32 macro (weight_scale_2) folded in the
// epilogue. W4A16: activations stay f32, products (e2m1_code * ue4m3_scale) are computed
// exactly in f32 (<= 6 significand bits) — the same per-element values as the eager
// dequant->cuBLASLt chain; only ASSOCIATION differs (macro applied after the row sum,
// scale factored per 16-group, warp-strided reduce tree) — the accumulation class, gated
// by the tiny four-arm + real-checkpoint gates. One launch covers every selected expert
// of one projection: grid (out_f, n_sel), block 32 (one warp per output row);
// x_stride = 0 shares one activation row (gate/up), = in_f reads per-slot rows (down).
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_f32(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
        const float* __restrict__ macros, const int* __restrict__ sel,
        const float* __restrict__ x, float* __restrict__ y,
        int in_f, int out_f, long x_stride) {
    const float e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
                            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    int o = blockIdx.x;
    int slot = blockIdx.y;
    if (o >= out_f) return;
    int e = sel[slot];
    const unsigned char* crow = codes + ((size_t)e * out_f + o) * (size_t)(in_f / 2);
    const unsigned char* srow = scales + ((size_t)e * out_f + o) * (size_t)(in_f / 16);
    const float* xrow = x + (size_t)slot * (size_t)x_stride;
    int groups = in_f / 16;
    float acc = 0.0f;
    for (int g = threadIdx.x; g < groups; g += 32) {
        unsigned char sb = srow[g];
        int mag = sb & 0x7F;
        float scale;
        if (mag == 0x7F) {
            scale = 0.0f; // modelopt NaN code -> 0.0 (nvfp4_repack::fp8_e4m3_to_f32)
        } else {
            int se = (mag >> 3) & 0xF;
            float man = (float)(mag & 0x7);
            scale = (se == 0) ? (man / 8.0f) * exp2f(-6.0f)
                              : (1.0f + man / 8.0f) * exp2f((float)(se - 7));
            if (sb & 0x80) scale = -scale;
        }
        const unsigned char* cb = crow + (size_t)g * 8;
        float dot = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; b++) {
            unsigned char byte = cb[b];
            int base = g * 16 + 2 * b;
            dot += e2m1[byte & 0x0F] * xrow[base];
            dot += e2m1[byte >> 4] * xrow[base + 1];
        }
        acc += scale * dot;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if (threadIdx.x == 0) y[(size_t)slot * out_f + o] = acc * macros[e];
}

// ---- qwen4_exp gated-residual (hyper-connection) fused gates, perf lane ----------------
// PROFILE-0 indicted the read gate at 27.7% of the attributed decode token across 96 calls,
// spent almost entirely in launch boundaries: ~71 launches per gate for 4 norms, 8 GEMVs,
// 16 inject GEMVs and ~25 elementwise/reduce steps. These three kernels take the
// elementwise/reduce work to three launches; the 12 GEMVs stay cuBLASLt (real matmul).
// Buffers are STREAM-MAJOR [streams, t, width] (the module's plane layout).

// low_act[t, rank] = silu(inv_streams * sum_s parts[s, t, rank]).
// Stream sum runs s = 0..streams-1 in order and the scale applies after — the same
// association as the axpy chain + scale_inplace it replaces, so BIT-IDENTICAL; silu matches
// silu_mul_f32's `g / (1 + expf(-g))` with up == 1.0.
extern "C" __global__ void hc_lowrank_reduce_f32(const float* __restrict__ parts,
                                                float* __restrict__ low_act,
                                                int streams, int t, int rank,
                                                float inv_streams) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n = (long)t * rank;
    if (idx >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < streams; s++) acc += parts[(long)s * n + idx];
    float g = acc * inv_streams;
    low_act[idx] = g / (1.0f + expf(-g));
}

// mixed[t, hidden] = inv_streams * sum_s sigmoid(gates[s, t, hidden]) * normed[s, t, hidden].
// Same s order and same post-sum scale as the sigmoid/mul/axpy/scale chain it replaces, and
// sigmoid matches sigmoid_f32 — BIT-IDENTICAL per element.
extern "C" __global__ void hc_mix_epilogue_f32(const float* __restrict__ gates,
                                               const float* __restrict__ normed,
                                               float* __restrict__ mixed,
                                               int streams, int t, int hidden,
                                               float inv_streams) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long n = (long)t * hidden;
    if (idx >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < streams; s++) {
        long o = (long)s * n + idx;
        acc += (1.0f / (1.0f + expf(-gates[o]))) * normed[o];
    }
    mixed[idx] = acc * inv_streams;
}

// inject[s, t] = 2 * sigmoid(inv_streams * <w_row_s, wide_normed_token_t>), where w is
// [streams, streams*hidden] row-major (block_inject_weight) and the wide token vector is the
// stream-major normed planes read at column s2*hidden + d. One block per (s, t); warp-strided
// reduction over the whole wide row. ACCUMULATION CLASS, not bit-identical: the chain it
// replaces ran one cuBLAS GEMV per (s, s2) and summed the four results, so the reduction tree
// differs. Output feeds a sigmoid and then scales a residual write — gated by the tiny
// four-arm gate's per-row tolerance + argmax policy.
extern "C" __global__ void hc_inject_gates_f32(const float* __restrict__ normed,
                                               const float* __restrict__ w,
                                               float* __restrict__ out,
                                               int streams, int t, int hidden,
                                               float inv_streams) {
    int s = blockIdx.x;
    int tok = blockIdx.y;
    if (s >= streams || tok >= t) return;
    int tid = threadIdx.x;
    long n = (long)t * hidden;
    const float* wrow = w + (long)s * streams * hidden;
    float acc = 0.0f;
    for (int s2 = 0; s2 < streams; s2++) {
        const float* nrow = normed + (long)s2 * n + (long)tok * hidden;
        const float* wsub = wrow + (long)s2 * hidden;
        for (int d = tid; d < hidden; d += blockDim.x) acc += wsub[d] * nrow[d];
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float g = red[0] * inv_streams;
        out[(long)s * t + tok] = 2.0f / (1.0f + expf(-g));
    }
}

// ---- qwen4_exp bf16 trunk residency (perf lane item 1) ---------------------------------
// Batched/strided bf16-WEIGHT matvec, f32 activations, f32 accumulate. W bf16
// [batch, out_f, in_f] row-major; x f32 at x + b*x_bstride + tok*x_tstride (element
// strides; x_bstride = 0 shares one activation across the batch — the read gate's up
// projection); y f32 at y + b*y_bstride + tok*out_f + o. bf16 -> f32 widening is EXACT,
// so per-element products equal the f32 chain's when the resident bf16 bytes equal the
// checkpoint's (the loader's representability guard); only the reduction tree differs
// from cuBLASLt gemvx — the accumulation class, gated per row + argmax. Vectorized
// uint4 = 8 bf16 per load: in_f % 8 == 0 required (the loader's geometry guard keeps
// non-conforming tensors f32). grid (out_f, t, batch), block 128.
extern "C" __global__ void qmatvec_bf16w_f32(
        const unsigned short* __restrict__ w, const float* __restrict__ x,
        float* __restrict__ y, int in_f, int out_f, int t,
        long w_bstride, long x_bstride, long x_tstride, long y_bstride) {
    int o = blockIdx.x;
    int tok = blockIdx.y;
    int b = blockIdx.z;
    if (o >= out_f || tok >= t) return;
    const uint4* wrow = reinterpret_cast<const uint4*>(
        w + (long)b * w_bstride + (size_t)o * (size_t)in_f);
    const float* xrow = x + (long)b * x_bstride + (long)tok * x_tstride;
    int n8 = in_f >> 3;
    float acc = 0.0f;
    for (int g = threadIdx.x; g < n8; g += blockDim.x) {
        uint4 pk = wrow[g];
        const float4* xv = reinterpret_cast<const float4*>(xrow + ((long)g << 3));
        float4 xa = xv[0];
        float4 xb = xv[1];
        acc = fmaf(__uint_as_float(pk.x << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(pk.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(pk.y << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(pk.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(pk.z << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(pk.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(pk.w << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(pk.w & 0xffff0000u), xb.w, acc);
    }
    __shared__ float red[32];
    int tid = threadIdx.x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) y[(long)b * y_bstride + (long)tok * out_f + o] = v;
    }
}

// ---- qwen4_exp prefill GEMM operand (pfgemm seam) -------------------------------------
// Split f32 activation rows (row stride x_tstride, in_f columns, t rows) into two packed bf16
// planes [t, in_f]: hi = bf16_rn(x), lo = bf16_rn(x - hi). hi + lo carries ~16 mantissa bits of
// x, so two bf16 tensor-core GEMMs (hi, then lo accumulated with beta = 1) stand in for the
// f32-activation matvec at prefill widths; the weight bytes are the resident bf16 twin either
// way. Round-to-nearest-even by bits (NaN kept quiet), no cuda_bf16.h dependency.
__device__ __forceinline__ unsigned short q4e_bf16_rn(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (unsigned short)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

extern "C" __global__ void q4e_bf16_split_rows(
        const float* __restrict__ x, long x_tstride, int in_f, int t,
        unsigned short* __restrict__ hi, unsigned short* __restrict__ lo) {
    long n = (long)t * in_f;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x) {
        long tok = i / in_f;
        long c = i - tok * in_f;
        float v = x[tok * x_tstride + c];
        unsigned short h = q4e_bf16_rn(v);
        hi[i] = h;
        lo[i] = q4e_bf16_rn(v - __uint_as_float(((unsigned int)h) << 16));
    }
}

// qwen4_exp gdnchunk seam: split the fused post-conv GDN rows [t, 2*kdim + vdim] (q | k | v) into
// packed q [t, kdim], k [t, kdim], v [t, vdim] planes for the chunked-WY prefill kernels.
extern "C" __global__ void q4e_gdn_split_qkv(
        const float* __restrict__ qkv, float* __restrict__ q, float* __restrict__ k,
        float* __restrict__ v, int kdim, int vdim, int t) {
    const long conv = 2L * kdim + vdim;
    const long n = (long)t * conv;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x) {
        long tok = i / conv;
        long c = i - tok * conv;
        float x = qkv[i];
        if (c < kdim) q[tok * kdim + c] = x;
        else if (c < 2L * kdim) k[tok * kdim + (c - kdim)] = x;
        else v[tok * vdim + (c - 2L * kdim)] = x;
    }
}

// qwen4_exp gdnchunk seam, off the bf16 MMA route: the f32 chunk kernels K4/K5 index q/k by
// value head, so K heads [t, nk, 128] expand to [t, nv, 128] with the scans' h % nk map.
extern "C" __global__ void q4e_gdn_expand_heads(
        const float* __restrict__ src, float* __restrict__ dst, int nk, int nv, int t) {
    const long n = (long)t * nv * 128;
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n;
         i += (long)gridDim.x * blockDim.x) {
        long d = i % 128;
        long h = (i / 128) % nv;
        long tok = i / (128L * nv);
        dst[i] = src[(tok * nk + (h % nk)) * 128 + d];
    }
}

// Device-SELECTED expert twin of qmatvec_bf16w_f32 (devtwin lane, the DeviceBf16 draft
// bank): one launch covers every routed expert of one projection — grid (out_f, 1,
// n_sel), block 128; slot s reads its expert id from the DEVICE sel array (the route
// kernel's output) and its weight rows at sel[s]*out_f*in_f, writing y at s*out_f. The
// per-row program (g loop, 8-lane order, fmaf chain, block reduce tree) is
// qmatvec_bf16w_f32 VERBATIM => outputs are BIT-IDENTICAL to the per-slot
// launch_qmatvec_bf16w_off_into chain it replaces; only the launch count (n_sel -> 1)
// and the host expert-id dependency drop. x_sstride = per-SLOT activation stride in
// elements: 0 shares one row across slots (gate/up read the token's mixed row); in_f
// gives each slot its own row (down reads slot s's act row) — exactly the operand the
// per-slot off_into launch sliced.
extern "C" __global__ void qmatvec_bf16w_sel_f32(
        const unsigned short* __restrict__ w, const int* __restrict__ sel,
        const float* __restrict__ x, float* __restrict__ y, int in_f, int out_f,
        int n_sel, long x_sstride) {
    int o = blockIdx.x;
    int s = blockIdx.z;
    if (o >= out_f || s >= n_sel) return;
    const uint4* wrow = reinterpret_cast<const uint4*>(
        w + (size_t)sel[s] * (size_t)out_f * (size_t)in_f + (size_t)o * (size_t)in_f);
    const float* xrow = x + (long)s * x_sstride;
    int n8 = in_f >> 3;
    float acc = 0.0f;
    for (int g = threadIdx.x; g < n8; g += blockDim.x) {
        uint4 pk = wrow[g];
        const float4* xv = reinterpret_cast<const float4*>(xrow + ((long)g << 3));
        float4 xa = xv[0];
        float4 xb = xv[1];
        acc = fmaf(__uint_as_float(pk.x << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(pk.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(pk.y << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(pk.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(pk.z << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(pk.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(pk.w << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(pk.w & 0xffff0000u), xb.w, acc);
    }
    __shared__ float red[32];
    int tid = threadIdx.x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) y[(size_t)s * (size_t)out_f + o] = v;
    }
}

// Short verify windows: keep every accumulator in a register. Each of the
// four warps publishes one partial per token, then warp j finishes tokens j, j+4, ...
// with the same zero-padded 32-lane reduction as the generic program.
template<int T>
__device__ __forceinline__ void q4e_bf16_short(
        const uint4* __restrict__ wrow, const float* __restrict__ x,
        float* __restrict__ y, int n8, int out_f, long x_tstride) {
    static_assert(T >= 2 && T <= 9);
    const int tid = threadIdx.x;
    float acc[T] = {};
    for (int g = tid; g < n8; g += 128) {
        const uint4 p = wrow[g];
        const float w[] = {
            __uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u),
            __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xffff0000u),
            __uint_as_float(p.z << 16), __uint_as_float(p.z & 0xffff0000u),
            __uint_as_float(p.w << 16), __uint_as_float(p.w & 0xffff0000u)
        };
        #pragma unroll
        for (int j = 0; j < T; ++j) {
            const float4* v = reinterpret_cast<const float4*>(x + j * x_tstride + 8L * g);
            const float4 a = v[0], b = v[1];
            acc[j] = fmaf(w[0], a.x, acc[j]);
            acc[j] = fmaf(w[1], a.y, acc[j]);
            acc[j] = fmaf(w[2], a.z, acc[j]);
            acc[j] = fmaf(w[3], a.w, acc[j]);
            acc[j] = fmaf(w[4], b.x, acc[j]);
            acc[j] = fmaf(w[5], b.y, acc[j]);
            acc[j] = fmaf(w[6], b.z, acc[j]);
            acc[j] = fmaf(w[7], b.w, acc[j]);
        }
    }
    __shared__ float sums[T][4];
    const int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int j = 0; j < T; ++j) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[j] += __shfl_down_sync(0xffffffff, acc[j], off);
        if (lane == 0) sums[j][warp] = acc[j];
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < T; i += 4) {
        const int j = i + warp;
        if (j >= T) break;
        float v = lane < 4 ? sums[j][lane] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffff, v, off);
        if (lane == 0) y[(long)j * out_f] = v;
    }
}

// Keep the larger register footprint of 5–9 rows out of the common 2–4 row kernel.
extern "C" __global__ void qmatvec_bf16w_wide_f32(
        const unsigned short* __restrict__ w, const float* __restrict__ x,
        float* __restrict__ y, int in_f, int out_f, int t,
        long w_bstride, long x_bstride, long x_tstride, long y_bstride) {
    const int o = blockIdx.x, b = blockIdx.z;
    if (o >= out_f || blockDim.x != 128) return;
    const uint4* wrow = reinterpret_cast<const uint4*>(
        w + (long)b * w_bstride + (size_t)o * (size_t)in_f);
    const float* xbase = x + (long)b * x_bstride;
    float* dst = y + (long)b * y_bstride + o;
    const int n8 = in_f >> 3;
    switch (t) {
        case 5: return q4e_bf16_short<5>(wrow, xbase, dst, n8, out_f, x_tstride);
        case 6: return q4e_bf16_short<6>(wrow, xbase, dst, n8, out_f, x_tstride);
        case 7: return q4e_bf16_short<7>(wrow, xbase, dst, n8, out_f, x_tstride);
        case 8: return q4e_bf16_short<8>(wrow, xbase, dst, n8, out_f, x_tstride);
        case 9: return q4e_bf16_short<9>(wrow, xbase, dst, n8, out_f, x_tstride);
    }
}

// ---- w8s: weight-only int8 dense twin (Ada lane 2026-12-18) -------------------------------
template <int T>
__device__ __forceinline__ void w8s_warp_row(const uint4* __restrict__ qrow,
                                             const float* __restrict__ srow,
                                             const float* __restrict__ x, long x_tstride,
                                             int n16, float* __restrict__ yrow, int out_f) {
    const int lane = threadIdx.x & 31;
    float acc[T];
    #pragma unroll
    for (int j = 0; j < T; j++) acc[j] = 0.0f;
    #pragma unroll 2
    for (int g = lane; g < n16; g += 32) {
        const uint4 pk = __ldcs(qrow + g);
        const float sc = __ldg(srow + (g >> 1));
        float w[16];
        const int words[4] = {(int)pk.x, (int)pk.y, (int)pk.z, (int)pk.w};
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const int v = words[k];
            w[4 * k + 0] = (float)(signed char)(v & 0xff);
            w[4 * k + 1] = (float)(signed char)((v >> 8) & 0xff);
            w[4 * k + 2] = (float)(signed char)((v >> 16) & 0xff);
            w[4 * k + 3] = (float)(signed char)((v >> 24) & 0xff);
        }
        #pragma unroll
        for (int j = 0; j < T; j++) {
            const float4* xv = reinterpret_cast<const float4*>(x + (long)j * x_tstride + ((long)g << 4));
            const float4 a = xv[0], b = xv[1], c = xv[2], d = xv[3];
            float p = w[0] * a.x;
            p = fmaf(w[1], a.y, p); p = fmaf(w[2], a.z, p); p = fmaf(w[3], a.w, p);
            p = fmaf(w[4], b.x, p); p = fmaf(w[5], b.y, p); p = fmaf(w[6], b.z, p); p = fmaf(w[7], b.w, p);
            p = fmaf(w[8], c.x, p); p = fmaf(w[9], c.y, p); p = fmaf(w[10], c.z, p); p = fmaf(w[11], c.w, p);
            p = fmaf(w[12], d.x, p); p = fmaf(w[13], d.y, p); p = fmaf(w[14], d.z, p); p = fmaf(w[15], d.w, p);
            acc[j] = fmaf(sc, p, acc[j]);
        }
    }
    #pragma unroll
    for (int j = 0; j < T; j++) {
        float a = acc[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffff, a, off);
        if (lane == 0) yrow[(long)j * out_f] = a;
    }
}

// q int8 [rows, in_f], s f32 [rows, in_f / 32], activations f32. One WARP per output row, four
// rows per 128-thread block; each lane streams 16-weight uint4 loads at stride 32 and applies
// each to every one of t <= 12 tokens. A token's fma chain (lane g order, 16-term group dot,
// xor-shuffle reduce) does not depend on t, so a verify row is BIT-IDENTICAL to the t == 1
// decode row. Up to four destination parts take consecutive rows (the multi4 shape).
extern "C" __global__ void qmatvec_w8s_f32(
        const signed char* __restrict__ q, const float* __restrict__ s,
        const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        float* __restrict__ y2, float* __restrict__ y3, int r0, int r1, int r2, int r3,
        int in_f, int t, long x_tstride) {
    const int o = blockIdx.x * 4 + (threadIdx.x >> 5);
    float* y;
    int lo, out_f;
    if (o < r0) { y = y0; lo = o; out_f = r0; }
    else if (o < r0 + r1) { y = y1; lo = o - r0; out_f = r1; }
    else if (o < r0 + r1 + r2) { y = y2; lo = o - r0 - r1; out_f = r2; }
    else { y = y3; lo = o - r0 - r1 - r2; out_f = r3; if (lo >= r3) return; }
    const uint4* qrow = reinterpret_cast<const uint4*>(q + (size_t)o * (size_t)in_f);
    const float* srow = s + (size_t)o * (size_t)(in_f >> 5);
    const int n16 = in_f >> 4;
    float* yrow = y + lo;
    switch (t) {
        case 1: return w8s_warp_row<1>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 2: return w8s_warp_row<2>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 3: return w8s_warp_row<3>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 4: return w8s_warp_row<4>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 5: return w8s_warp_row<5>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 6: return w8s_warp_row<6>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 7: return w8s_warp_row<7>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 8: return w8s_warp_row<8>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 9: return w8s_warp_row<9>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 10: return w8s_warp_row<10>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 11: return w8s_warp_row<11>(qrow, srow, x, x_tstride, n16, yrow, out_f);
        case 12: return w8s_warp_row<12>(qrow, srow, x, x_tstride, n16, yrow, out_f);
    }
}

// ---- w8smma: the w8s slab on tensor cores (Ada lane 2026-12-18) ---------------------------
// Warp = 8 output rows (mma n) x every token row (mma m, t <= 16, rows padded with zeros).
// k-step 64 = two 32-weight groups; each group is two m16n8k16 f16 mmas into a fresh f32
// accumulator, then acc_total += scale(n, group) * acc. Lane (gid = lane/4, kq = lane%4) loads
// 8 weight bytes of each group (k = kq*8..+7) and the matching four-float runs of x, so A and B
// agree on one fixed k permutation. KS warps split K into contiguous slices summed in slice
// order. Every (token, row) result depends only on that token's x row: t-independent, so a
// verify row is bit-identical to the t == 1 decode row. Activations round to f16.
__device__ __forceinline__ unsigned w8m_h2(float a, float b) {
    __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<unsigned*>(&h);
}
__device__ __forceinline__ unsigned w8m_i8h2(unsigned w, int sh) {
    return w8m_h2((float)(signed char)((w >> sh) & 0xff), (float)(signed char)((w >> (sh + 8)) & 0xff));
}
template <int KS>
__device__ __forceinline__ void w8s_mma_body(
        const signed char* __restrict__ q, const float* __restrict__ s,
        const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        float* __restrict__ y2, float* __restrict__ y3, int r0, int r1, int r2, int r3,
        int in_f, int t, long x_tstride) {
    __shared__ float part[4][KS][32][4];
    const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tl = wib / KS, ks = wib % KS;
    const int total = r0 + r1 + r2 + r3;
    const int n0 = (blockIdx.x * (4 / KS) + tl) * 8;
    const int gid = lane >> 2, kq = lane & 3;
    const int klen = in_f / KS, kbeg = ks * klen, ng = in_f >> 5;
    const int nc0 = n0 + 2 * kq;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    if (n0 < total) {
        const bool wl = n0 + gid < total;
        const signed char* wrow = q + (size_t)(wl ? n0 + gid : 0) * in_f;
        const bool m0 = gid < t, m1 = gid + 8 < t;
        const float* xr0 = x + (long)gid * x_tstride;
        const float* xr1 = x + (long)(gid + 8) * x_tstride;
        const bool sc0 = nc0 < total, sc1 = nc0 + 1 < total;
        constexpr int U = 4;
        for (int b0 = kbeg; b0 < kbeg + klen; b0 += 64 * U) {
            uint2 wv[U][2];
            #pragma unroll
            for (int u = 0; u < U; u++) {
                const int base = b0 + 64 * u;
                if (base < kbeg + klen && wl) {
                    wv[u][0] = __ldcs(reinterpret_cast<const uint2*>(wrow + base + kq * 8));
                    wv[u][1] = __ldcs(reinterpret_cast<const uint2*>(wrow + base + 32 + kq * 8));
                } else {
                    wv[u][0] = make_uint2(0, 0);
                    wv[u][1] = make_uint2(0, 0);
                }
            }
            #pragma unroll
            for (int u = 0; u < U; u++) {
                const int base = b0 + 64 * u;
                if (base >= kbeg + klen) break;
                #pragma unroll
                for (int g = 0; g < 2; g++) {
                    const uint2 w = wv[u][g];
                    const int kb = base + g * 32 + kq * 8;
                    float acc[4] = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        const unsigned wj = j ? w.y : w.x;
                        const unsigned b0r = w8m_i8h2(wj, 0), b1r = w8m_i8h2(wj, 16);
                        unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        if (m0) {
                            const float4 xv = *reinterpret_cast<const float4*>(xr0 + kb + 4 * j);
                            a0 = w8m_h2(xv.x, xv.y);
                            a2 = w8m_h2(xv.z, xv.w);
                        }
                        if (m1) {
                            const float4 xv = *reinterpret_cast<const float4*>(xr1 + kb + 4 * j);
                            a1 = w8m_h2(xv.x, xv.y);
                            a3 = w8m_h2(xv.z, xv.w);
                        }
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0r), "r"(b1r));
                    }
                    const int grp = (base >> 5) + g;
                    const float s0 = sc0 ? __ldg(s + (size_t)nc0 * ng + grp) : 0.f;
                    const float s1 = sc1 ? __ldg(s + (size_t)(nc0 + 1) * ng + grp) : 0.f;
                    c[0] = fmaf(s0, acc[0], c[0]);
                    c[1] = fmaf(s1, acc[1], c[1]);
                    c[2] = fmaf(s0, acc[2], c[2]);
                    c[3] = fmaf(s1, acc[3], c[3]);
                }
            }
        }
    }
    if (KS > 1) {
        #pragma unroll
        for (int i = 0; i < 4; i++) part[tl][ks][lane][i] = c[i];
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float r = part[tl][0][lane][i];
            #pragma unroll
            for (int k2 = 1; k2 < KS; k2++) r += part[tl][k2][lane][i];
            c[i] = r;
        }
    }
    if (n0 >= total) return;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int col = nc0 + h;
        if (col >= total) continue;
        float* y; int lo, out_f;
        if (col < r0) { y = y0; lo = col; out_f = r0; }
        else if (col < r0 + r1) { y = y1; lo = col - r0; out_f = r1; }
        else if (col < r0 + r1 + r2) { y = y2; lo = col - r0 - r1; out_f = r2; }
        else { y = y3; lo = col - r0 - r1 - r2; out_f = r3; }
        if (gid < t) y[(long)gid * out_f + lo] = c[h];
        if (gid + 8 < t) y[(long)(gid + 8) * out_f + lo] = c[2 + h];
    }
}
// ---- w4s: int4 twin of a bf16 slab on tensor cores (Ada lane 2026-12-18, Tether only) -----
// Codes: one nibble per weight, low nibble = even k, stored q + 8 (q in [-7, 7]); f32 scale per
// 32 weights (absmax / 7). Same warp/K-split structure and per-row independence as w8s_mma.
template <int KS, int NW = 4>
__device__ __forceinline__ void w4s_mma_body(
        const unsigned char* __restrict__ q, const float* __restrict__ s,
        const float* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        float* __restrict__ y2, float* __restrict__ y3, int r0, int r1, int r2, int r3,
        int in_f, int t, long x_tstride) {
    __shared__ float part[NW / KS][KS][32][4];
    const int wib = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tl = wib / KS, ks = wib % KS;
    const int total = r0 + r1 + r2 + r3;
    const int n0 = (blockIdx.x * (NW / KS) + tl) * 8;
    const int gid = lane >> 2, kq = lane & 3;
    const int klen = in_f / KS, kbeg = ks * klen, ng = in_f >> 5;
    const int nc0 = n0 + 2 * kq;
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    if (n0 < total) {
        const bool wl = n0 + gid < total;
        const unsigned char* wrow = q + (size_t)(wl ? n0 + gid : 0) * (in_f >> 1);
        const bool m0 = gid < t, m1 = gid + 8 < t;
        const float* xr0 = x + (long)gid * x_tstride;
        const float* xr1 = x + (long)(gid + 8) * x_tstride;
        const bool sc0 = nc0 < total, sc1 = nc0 + 1 < total;
        constexpr int U = 4;
        for (int b0 = kbeg; b0 < kbeg + klen; b0 += 64 * U) {
            unsigned wv[U][2];
            #pragma unroll
            for (int u = 0; u < U; u++) {
                const int base = b0 + 64 * u;
                if (base < kbeg + klen && wl) {
                    wv[u][0] = __ldcs(reinterpret_cast<const unsigned*>(wrow + ((base + kq * 8) >> 1)));
                    wv[u][1] = __ldcs(reinterpret_cast<const unsigned*>(wrow + ((base + 32 + kq * 8) >> 1)));
                } else {
                    wv[u][0] = 0x88888888u;
                    wv[u][1] = 0x88888888u;
                }
            }
            #pragma unroll
            for (int u = 0; u < U; u++) {
                const int base = b0 + 64 * u;
                if (base >= kbeg + klen) break;
                #pragma unroll
                for (int g = 0; g < 2; g++) {
                    const unsigned w = wv[u][g];
                    const int kb = base + g * 32 + kq * 8;
                    float acc[4] = {0.f, 0.f, 0.f, 0.f};
                    #pragma unroll
                    for (int j = 0; j < 2; j++) {
                        // nibbles 4j..4j+3 of this lane's 8 (low nibble = even k), stored q + 8.
                        const unsigned hw = (w >> (16 * j)) & 0xffffu;
                        const unsigned b0r = w8m_h2((float)((int)(hw & 15) - 8), (float)((int)((hw >> 4) & 15) - 8));
                        const unsigned b1r = w8m_h2((float)((int)((hw >> 8) & 15) - 8), (float)((int)((hw >> 12) & 15) - 8));
                        unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                        if (m0) {
                            const float4 xv = *reinterpret_cast<const float4*>(xr0 + kb + 4 * j);
                            a0 = w8m_h2(xv.x, xv.y);
                            a2 = w8m_h2(xv.z, xv.w);
                        }
                        if (m1) {
                            const float4 xv = *reinterpret_cast<const float4*>(xr1 + kb + 4 * j);
                            a1 = w8m_h2(xv.x, xv.y);
                            a3 = w8m_h2(xv.z, xv.w);
                        }
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0r), "r"(b1r));
                    }
                    const int grp = (base >> 5) + g;
                    const float s0 = sc0 ? __ldg(s + (size_t)nc0 * ng + grp) : 0.f;
                    const float s1 = sc1 ? __ldg(s + (size_t)(nc0 + 1) * ng + grp) : 0.f;
                    c[0] = fmaf(s0, acc[0], c[0]);
                    c[1] = fmaf(s1, acc[1], c[1]);
                    c[2] = fmaf(s0, acc[2], c[2]);
                    c[3] = fmaf(s1, acc[3], c[3]);
                }
            }
        }
    }
    if (KS > 1) {
        #pragma unroll
        for (int i = 0; i < 4; i++) part[tl][ks][lane][i] = c[i];
        __syncthreads();
        if (ks != 0) return;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float r = part[tl][0][lane][i];
            #pragma unroll
            for (int k2 = 1; k2 < KS; k2++) r += part[tl][k2][lane][i];
            c[i] = r;
        }
    }
    if (n0 >= total) return;
    #pragma unroll
    for (int h = 0; h < 2; h++) {
        const int col = nc0 + h;
        if (col >= total) continue;
        float* y; int lo, out_f;
        if (col < r0) { y = y0; lo = col; out_f = r0; }
        else if (col < r0 + r1) { y = y1; lo = col - r0; out_f = r1; }
        else if (col < r0 + r1 + r2) { y = y2; lo = col - r0 - r1; out_f = r2; }
        else { y = y3; lo = col - r0 - r1 - r2; out_f = r3; }
        if (gid < t) y[(long)gid * out_f + lo] = c[h];
        if (gid + 8 < t) y[(long)(gid + 8) * out_f + lo] = c[2 + h];
    }
}
// grid ceil(total/8) blocks, block 128. in_f % 256 == 0, t <= 16.
// 8 (16) warps on one 8-row tile, K split eight (sixteen) ways, block 256 (512): more warps in
// flight on the small Tether slabs. in_f % (64 * KS) == 0. Different slice sums than KS = 4.
extern "C" __global__ void __launch_bounds__(256) qmatvec_w4s_mma8_f32(
        const unsigned char* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
        float* y0, float* y1, float* y2, float* y3, int r0, int r1, int r2, int r3, int in_f, int t, long xs) {
    w4s_mma_body<8, 8>(q, s, x, y0, y1, y2, y3, r0, r1, r2, r3, in_f, t, xs);
}
extern "C" __global__ void __launch_bounds__(512) qmatvec_w4s_mma16_f32(
        const unsigned char* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
        float* y0, float* y1, float* y2, float* y3, int r0, int r1, int r2, int r3, int in_f, int t, long xs) {
    w4s_mma_body<16, 16>(q, s, x, y0, y1, y2, y3, r0, r1, r2, r3, in_f, t, xs);
}
extern "C" __global__ void qmatvec_w4s_mma4_f32(
        const unsigned char* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
        float* y0, float* y1, float* y2, float* y3, int r0, int r1, int r2, int r3, int in_f, int t, long xs) {
    w4s_mma_body<4>(q, s, x, y0, y1, y2, y3, r0, r1, r2, r3, in_f, t, xs);
}

// One thread per 32-weight group of a bf16 slab: absmax / 7 scale (f32), round to nearest.
extern "C" __global__ void w4s_encode_bf16(const unsigned short* __restrict__ w,
                                           unsigned char* __restrict__ q, float* __restrict__ s,
                                           long groups) {
    const long gi = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= groups) return;
    const unsigned short* src = w + gi * 32;
    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; i++) {
        v[i] = __uint_as_float((unsigned)src[i] << 16);
        amax = fmaxf(amax, fabsf(v[i]));
    }
    const float sc = amax > 0.0f ? amax / 7.0f : 1.0f;
    s[gi] = sc;
    #pragma unroll
    for (int i = 0; i < 32; i += 2) {
        int a = (int)fminf(fmaxf(rintf(v[i] / sc), -7.0f), 7.0f) + 8;
        int b = (int)fminf(fmaxf(rintf(v[i + 1] / sc), -7.0f), 7.0f) + 8;
        q[gi * 16 + i / 2] = (unsigned char)(a | (b << 4));
    }
}

// grid ceil(ceil(total/8) / (4/KS)), block 128. in_f % (64*KS) == 0, t <= 16.
extern "C" __global__ void qmatvec_w8s_mma4_f32(
        const signed char* __restrict__ q, const float* __restrict__ s, const float* __restrict__ x,
        float* y0, float* y1, float* y2, float* y3, int r0, int r1, int r2, int r3, int in_f, int t, long xs) {
    w8s_mma_body<4>(q, s, x, y0, y1, y2, y3, r0, r1, r2, r3, in_f, t, xs);
}

// w8sdiet: bf16 rows of an int8 w8s slab (q * scale, round to nearest even), for prefill GEMMs.
extern "C" __global__ void w8s_rows_to_bf16(const signed char* __restrict__ q,
                                            const float* __restrict__ s,
                                            unsigned short* __restrict__ out, long total, int in_f) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const long r = i / in_f;
    const int c = (int)(i - r * in_f);
    const float v = (float)q[i] * s[r * (in_f >> 5) + (c >> 5)];
    out[i] = __bfloat16_as_ushort(__float2bfloat16(v));
}

// One thread per 32-weight group of a bf16 slab: absmax / 127 scale (f32), round to nearest.
extern "C" __global__ void w8s_encode_bf16(const unsigned short* __restrict__ w,
                                           signed char* __restrict__ q, float* __restrict__ s,
                                           long groups) {
    const long gi = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= groups) return;
    const unsigned short* src = w + gi * 32;
    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; k++) {
        v[k] = __uint_as_float((unsigned)src[k] << 16);
        amax = fmaxf(amax, fabsf(v[k]));
    }
    const float sc = amax / 127.0f;
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; k++) {
        int qv = __float2int_rn(v[k] * inv);
        qv = qv > 127 ? 127 : (qv < -127 ? -127 : qv);
        q[gi * 32 + k] = (signed char)qv;
    }
    s[gi] = sc;
}

// Multi-token WEIGHT-SHARED twin of qmatvec_bf16w_f32 (mtp-spec verify chunks): grid
// (out_f, 1, batch), one block per output row; each weight uint4 is loaded ONCE and
// FMA'd into every token's accumulator. Per (row, token) the fma CHAIN (g order, the
// 8-lane order inside g, the block reduce tree) is qmatvec_bf16w_f32 VERBATIM, so
// outputs are BIT-IDENTICAL to per-token launches — only the weight-read count drops
// from t to 1 (the qwen38 t-parallel verify lesson: batch the weight dim, keep per-row
// programs). t <= 12 (register accumulators).
extern "C" __global__ void qmatvec_bf16w_mt_f32(
        const unsigned short* __restrict__ w, const float* __restrict__ x,
        float* __restrict__ y, int in_f, int out_f, int t,
        long w_bstride, long x_bstride, long x_tstride, long y_bstride) {
    int o = blockIdx.x;
    int b = blockIdx.z;
    if (o >= out_f || t > 12) return;
    const uint4* wrow = reinterpret_cast<const uint4*>(
        w + (long)b * w_bstride + (size_t)o * (size_t)in_f);
    const float* xbase = x + (long)b * x_bstride;
    int n8 = in_f >> 3;
    if (blockDim.x == 128 && t >= 2 && t <= 4) {
        float* dst = y + (long)b * y_bstride + o;
        if (t == 2) return q4e_bf16_short<2>(wrow, xbase, dst, n8, out_f, x_tstride);
        if (t == 3) return q4e_bf16_short<3>(wrow, xbase, dst, n8, out_f, x_tstride);
        return q4e_bf16_short<4>(wrow, xbase, dst, n8, out_f, x_tstride);
    }
    float acc[12];
    for (int j = 0; j < 12; j++) acc[j] = 0.0f;
    for (int g = threadIdx.x; g < n8; g += blockDim.x) {
        uint4 pk = wrow[g];
        float w0 = __uint_as_float(pk.x << 16);
        float w1 = __uint_as_float(pk.x & 0xffff0000u);
        float w2 = __uint_as_float(pk.y << 16);
        float w3 = __uint_as_float(pk.y & 0xffff0000u);
        float w4 = __uint_as_float(pk.z << 16);
        float w5 = __uint_as_float(pk.z & 0xffff0000u);
        float w6 = __uint_as_float(pk.w << 16);
        float w7 = __uint_as_float(pk.w & 0xffff0000u);
        for (int j = 0; j < t; j++) {
            const float4* xv =
                reinterpret_cast<const float4*>(xbase + (long)j * x_tstride + ((long)g << 3));
            float4 xa = xv[0];
            float4 xb = xv[1];
            acc[j] = fmaf(w0, xa.x, acc[j]);
            acc[j] = fmaf(w1, xa.y, acc[j]);
            acc[j] = fmaf(w2, xa.z, acc[j]);
            acc[j] = fmaf(w3, xa.w, acc[j]);
            acc[j] = fmaf(w4, xb.x, acc[j]);
            acc[j] = fmaf(w5, xb.y, acc[j]);
            acc[j] = fmaf(w6, xb.z, acc[j]);
            acc[j] = fmaf(w7, xb.w, acc[j]);
        }
    }
    __shared__ float red[32];
    int tid = threadIdx.x;
    for (int j = 0; j < t; j++) {
        float a = acc[j];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffff, a, off);
        if ((tid & 31) == 0) red[tid >> 5] = a;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
            if (tid == 0) y[(long)b * y_bstride + (long)j * out_f + o] = v;
        }
        __syncthreads();
    }
}

// bf16-weight twin of hc_inject_gates_f32 (same grid, same loop order, same reduction
// tree — bf16 -> f32 widening is exact, so with representable resident bytes the output
// is BIT-IDENTICAL to the f32 twin). w bf16 [streams, streams*hidden] row-major.
extern "C" __global__ void hc_inject_gates_bf16w_f32(const float* __restrict__ normed,
                                                     const unsigned short* __restrict__ w,
                                                     float* __restrict__ out,
                                                     int streams, int t, int hidden,
                                                     float inv_streams) {
    int s = blockIdx.x;
    int tok = blockIdx.y;
    if (s >= streams || tok >= t) return;
    int tid = threadIdx.x;
    long n = (long)t * hidden;
    const unsigned short* wrow = w + (long)s * streams * hidden;
    float acc = 0.0f;
    for (int s2 = 0; s2 < streams; s2++) {
        const float* nrow = normed + (long)s2 * n + (long)tok * hidden;
        const unsigned short* wsub = wrow + (long)s2 * hidden;
        for (int d = tid; d < hidden; d += blockDim.x)
            acc += __uint_as_float((unsigned)wsub[d] << 16) * nrow[d];
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float g = red[0] * inv_streams;
        out[(long)s * t + tok] = 2.0f / (1.0f + expf(-g));
    }
}

// ---- qwen4_exp grouped sel matvec v2 (perf lane item 3) --------------------------------
// The v1 kernel above reads codes/scales one BYTE at a time (one warp per output row,
// scalar nibble unpack) and lands at ~225-275 GB/s on the modelopt bank — well under the
// card. v2 is the ornith sel-kernel craft ported to this dialect: uint4 code loads
// (32 codes = 2 scale groups per load), float4 activation loads, and TWO output rows per
// warp sharing the activation registers (the MEMRA_SEL_GU_RPW=2 shape). Per-element
// products and the `acc += scale * group_dot` chaining are IDENTICAL to v1; the
// group-dot internal reduction tree and the per-thread group partition differ — the
// accumulation class, gated by the same oracle + real gates. Geometry: in_f % 32 == 0
// and out_f % 2 == 0 (dispatcher falls
// back to v1 otherwise). grid ((out_f+1)/2, n_sel), block 32.
__device__ __forceinline__ float q4e_ue4m3(unsigned char sb) {
    int mag = sb & 0x7F;
    if (mag == 0x7F) return 0.0f; // modelopt NaN code -> 0.0
    int se = (mag >> 3) & 0xF;
    float man = (float)(mag & 0x7);
    float scale = (se == 0) ? (man / 8.0f) * exp2f(-6.0f)
                            : (1.0f + man / 8.0f) * exp2f((float)(se - 7));
    return (sb & 0x80) ? -scale : scale;
}

__device__ __forceinline__ float q4e_dot8(const float* lut, unsigned u, const float* xp) {
    float4 a = reinterpret_cast<const float4*>(xp)[0];
    float4 b = reinterpret_cast<const float4*>(xp)[1];
    float d = __fmul_rn(lut[u & 15], a.x);
    d = __fmaf_rn(lut[(u >> 4) & 15], a.y, d);
    d = __fmaf_rn(lut[(u >> 8) & 15], a.z, d);
    d = __fmaf_rn(lut[(u >> 12) & 15], a.w, d);
    d = __fmaf_rn(lut[(u >> 16) & 15], b.x, d);
    d = __fmaf_rn(lut[(u >> 20) & 15], b.y, d);
    d = __fmaf_rn(lut[(u >> 24) & 15], b.z, d);
    d = __fmaf_rn(lut[(u >> 28) & 15], b.w, d);
    return d;
}

extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_f32_v2(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
        const float* __restrict__ macros, const int* __restrict__ sel,
        const float* __restrict__ x, float* __restrict__ y,
        int in_f, int out_f, long x_stride) {
    const float e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
                            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    int o0 = blockIdx.x * 2;
    int slot = blockIdx.y;
    if (o0 >= out_f) return;
    int lane = threadIdx.x & 31; // block 32: lane == threadIdx.x (semantics unchanged)
    int e = sel[slot];
    const float* xrow = x + (size_t)slot * (size_t)x_stride;
    size_t row_codes = (size_t)in_f / 2;
    size_t row_scales = (size_t)in_f / 16;
    const uint4* c0 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0) * row_codes);
    const uint4* c1 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0 + 1) * row_codes);
    const unsigned char* s0 = scales + ((size_t)e * out_f + o0) * row_scales;
    const unsigned char* s1 = s0 + row_scales;
    int pairs = in_f / 32; // one uint4 = 32 codes = 2 scale groups
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int p = lane; p < pairs; p += 32) {
        const float* xp = xrow + (size_t)p * 32;
        uint4 ca = c0[p];
        uint4 cb = c1[p];
        float dA0 = q4e_dot8(e2m1, ca.x, xp) + q4e_dot8(e2m1, ca.y, xp + 8);
        float dA1 = q4e_dot8(e2m1, ca.z, xp + 16) + q4e_dot8(e2m1, ca.w, xp + 24);
        float dB0 = q4e_dot8(e2m1, cb.x, xp) + q4e_dot8(e2m1, cb.y, xp + 8);
        float dB1 = q4e_dot8(e2m1, cb.z, xp + 16) + q4e_dot8(e2m1, cb.w, xp + 24);
        acc0 = __fadd_rn(acc0, __fmaf_rn(q4e_ue4m3(s0[2 * p + 1]), dA1, __fmul_rn(q4e_ue4m3(s0[2 * p]), dA0)));
        acc1 = __fadd_rn(acc1, __fmaf_rn(q4e_ue4m3(s1[2 * p + 1]), dB1, __fmul_rn(q4e_ue4m3(s1[2 * p]), dB0)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
    }
    if (threadIdx.x == 0) {
        float m = macros[e];
        y[(size_t)slot * out_f + o0] = acc0 * m;
        y[(size_t)slot * out_f + o0 + 1] = acc1 * m;
    }
}

// ---- qwen4_exp TP2 direct-join push (perf round 3) ---------------------------------------
// UVA store of a small f32 vector into a PEER device's buffer (dst is a raw device
// address on the other card; P2P enabled by configure_native_p2p). The tp2-join-diet
// direct-join mechanism: the producing card's stream pushes its partial into the
// consumer's resident staging buffer — no pull copy, no cross-device memcpy engine
// turnaround. Values are copied verbatim.
extern "C" __global__ void q4e_push_f32(const float* __restrict__ src,
                                        unsigned long long dst, long n) {
    float* d = reinterpret_cast<float*>((size_t)dst);
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = src[i];
}

// ---- qwen4_exp GDN norm+gate fusion (perf round 3) --------------------------------------
// dst = rms_norm(x, w) * sigmoid(z), rows of `ncols` — one launch replaces the GDN
// mixer's rms_norm + sigmoid + mul chain (3 small kernels serialized per layer). The
// reduction and normalize are rms_norm_f32 VERBATIM (same tree, same scale multiply
// order) and the gate matches sigmoid_f32's expf form; the final multiply has no
// contraction seam (pure multiplies) — end-to-end BIT-IDENTICAL to the chain it
// replaces. grid (nrows), block rms_block().
extern "C" __global__ void rms_sigmul_f32(const float* __restrict__ x, const float* __restrict__ w,
                                          const float* __restrict__ z, float* __restrict__ dst,
                                          int ncols, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * ncols;
    const float* zr = z + (size_t)row * ncols;
    float* dr = dst + (size_t)row * ncols;

    float sum = 0.0f;
    for (int i = tid; i < ncols; i += blockDim.x) { float v = xr[i]; sum += v * v; }
    // block reduce — VERBATIM rms_norm_f32
    __shared__ float s[32];
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffff, sum, o);
    if ((tid & 31) == 0) s[tid >> 5] = sum;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? s[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) s[0] = v;
    }
    __syncthreads();
    float scale = rsqrtf(s[0] / ncols + eps);
    for (int i = tid; i < ncols; i += blockDim.x) {
        float sig = 1.0f / (1.0f + expf(-zr[i]));
        dr[i] = xr[i] * scale * w[i] * sig;
    }
}

// ---- qwen4_exp grouped sel matvec v3 (perf round 3) -------------------------------------
// v2 sits at ~340-420 GB/s on the modelopt bank (PROFILE-2 §Residual): each warp owns 2
// rows and, at the artifact's down geometry (in_f 640 -> 20 uint4 pairs), a thread runs
// at most ONE strided iteration — almost no memory-level parallelism per warp. v3 takes
// FOUR output rows per warp sharing the float4 activation registers: per p-iteration a
// thread issues 4 independent uint4 code loads + 4 u16 scale loads against 8 shared
// activation float4 loads, quadrupling outstanding code traffic per warp. Per-element
// products and the per-row `acc += scale * group_dot` chaining are IDENTICAL to v1/v2;
// the per-thread p-partition (threadIdx.x strided by 32) matches v2 exactly — only
// compiler scheduling/fma contraction may differ, the accumulation class, gated by the
// same kernel oracle + real gates. Geometry: in_f % 32 == 0 && out_f % 4 == 0
// (dispatcher falls back v3 -> v2 -> v1). grid (out_f/4, n_sel), block 32.
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_f32_v3(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
        const float* __restrict__ macros, const int* __restrict__ sel,
        const float* __restrict__ x, float* __restrict__ y,
        int in_f, int out_f, long x_stride) {
    const float e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
                            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    // Warp-packed blocks (mtp-spec occupancy fix): each WARP owns 4 rows exactly as the
    // one-warp-per-block form did (same lane program, same shfl tree — bit-identical);
    // block 128 packs 4 warps so SM block-slot limits stop starving the launch. Block 32
    // reduces to the original indexing.
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int o0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    int slot = blockIdx.y;
    if (o0 >= out_f) return;
    int e = sel[slot];
    const float* xrow = x + (size_t)slot * (size_t)x_stride;
    size_t row_codes = (size_t)in_f / 2;
    size_t row_scales = (size_t)in_f / 16;
    const uint4* c0 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0) * row_codes);
    const uint4* c1 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0 + 1) * row_codes);
    const uint4* c2 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0 + 2) * row_codes);
    const uint4* c3 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0 + 3) * row_codes);
    // row_scales is even (in_f % 32 == 0), so every scale row starts u16-aligned: one
    // 2-byte load fetches both group scales of a uint4's worth of codes.
    const unsigned short* s0 = reinterpret_cast<const unsigned short*>(
        scales + ((size_t)e * out_f + o0) * row_scales);
    const unsigned short* s1 = reinterpret_cast<const unsigned short*>(
        scales + ((size_t)e * out_f + o0 + 1) * row_scales);
    const unsigned short* s2 = reinterpret_cast<const unsigned short*>(
        scales + ((size_t)e * out_f + o0 + 2) * row_scales);
    const unsigned short* s3 = reinterpret_cast<const unsigned short*>(
        scales + ((size_t)e * out_f + o0 + 3) * row_scales);
    int pairs = in_f / 32; // one uint4 = 32 codes = 2 scale groups
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int p = lane; p < pairs; p += 32) {
        const float* xp = xrow + (size_t)p * 32;
        uint4 ca = c0[p];
        uint4 cb = c1[p];
        uint4 cc = c2[p];
        uint4 cd = c3[p];
        unsigned short sa = s0[p], sb = s1[p], sc = s2[p], sd = s3[p];
        float dA0 = q4e_dot8(e2m1, ca.x, xp) + q4e_dot8(e2m1, ca.y, xp + 8);
        float dA1 = q4e_dot8(e2m1, ca.z, xp + 16) + q4e_dot8(e2m1, ca.w, xp + 24);
        float dB0 = q4e_dot8(e2m1, cb.x, xp) + q4e_dot8(e2m1, cb.y, xp + 8);
        float dB1 = q4e_dot8(e2m1, cb.z, xp + 16) + q4e_dot8(e2m1, cb.w, xp + 24);
        float dC0 = q4e_dot8(e2m1, cc.x, xp) + q4e_dot8(e2m1, cc.y, xp + 8);
        float dC1 = q4e_dot8(e2m1, cc.z, xp + 16) + q4e_dot8(e2m1, cc.w, xp + 24);
        float dD0 = q4e_dot8(e2m1, cd.x, xp) + q4e_dot8(e2m1, cd.y, xp + 8);
        float dD1 = q4e_dot8(e2m1, cd.z, xp + 16) + q4e_dot8(e2m1, cd.w, xp + 24);
        acc0 = __fadd_rn(acc0, __fmaf_rn(q4e_ue4m3((unsigned char)(sa >> 8)), dA1, __fmul_rn(q4e_ue4m3((unsigned char)(sa & 0xFF)), dA0)));
        acc1 = __fadd_rn(acc1, __fmaf_rn(q4e_ue4m3((unsigned char)(sb >> 8)), dB1, __fmul_rn(q4e_ue4m3((unsigned char)(sb & 0xFF)), dB0)));
        acc2 = __fadd_rn(acc2, __fmaf_rn(q4e_ue4m3((unsigned char)(sc >> 8)), dC1, __fmul_rn(q4e_ue4m3((unsigned char)(sc & 0xFF)), dC0)));
        acc3 = __fadd_rn(acc3, __fmaf_rn(q4e_ue4m3((unsigned char)(sd >> 8)), dD1, __fmul_rn(q4e_ue4m3((unsigned char)(sd & 0xFF)), dD0)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
        acc2 += __shfl_down_sync(0xffffffff, acc2, off);
        acc3 += __shfl_down_sync(0xffffffff, acc3, off);
    }
    if (lane == 0) {
        float m = macros[e];
        y[(size_t)slot * out_f + o0] = acc0 * m;
        y[(size_t)slot * out_f + o0 + 1] = acc1 * m;
        y[(size_t)slot * out_f + o0 + 2] = acc2 * m;
        y[(size_t)slot * out_f + o0 + 3] = acc3 * m;
    }
}

// ---- qwen4_exp TP2 count-gated MoE tail (perf round 3) -----------------------------------
// The TP2 expert split gives each card a VARIABLE number of selected slots (0..10 per
// token) — a captured graph cannot re-bake launch shapes, so these twins run at a FIXED
// grid (max_sel slots) and read the live slot count from a device-resident PACK blob:
// [max_sel i32 sel (padded)] [max_sel f32 weights (padded)] [1 i32 count], one H2D per
// card per layer into a parked workspace slot. Blocks with slot >= count retire at the
// first instruction; per-slot arithmetic is IDENTICAL to the v3 kernel / the sequential
// axpy chain, so the count-gated tail is bit-identical to the eager tail it replaces.
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_f32_v3c(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
        const float* __restrict__ macros, unsigned long long pack, int max_sel,
        const float* __restrict__ x, float* __restrict__ y,
        int in_f, int out_f, long x_stride) {
    const int* __restrict__ meta = reinterpret_cast<const int*>((size_t)pack);
    int slot = blockIdx.y;
    if (slot >= meta[2 * max_sel]) return; // live count
    const float e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
                            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    int o0 = blockIdx.x * 4;
    if (o0 >= out_f) return;
    int lane = threadIdx.x & 31; // block 32: lane == threadIdx.x (semantics unchanged)
    int e = meta[slot];
    const float* xrow = x + (size_t)slot * (size_t)x_stride;
    size_t row_codes = (size_t)in_f / 2;
    size_t row_scales = (size_t)in_f / 16;
    const uint4* c0 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0) * row_codes);
    const uint4* c1 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0 + 1) * row_codes);
    const uint4* c2 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0 + 2) * row_codes);
    const uint4* c3 = reinterpret_cast<const uint4*>(codes + ((size_t)e * out_f + o0 + 3) * row_codes);
    const unsigned short* s0 = reinterpret_cast<const unsigned short*>(
        scales + ((size_t)e * out_f + o0) * row_scales);
    const unsigned short* s1 = reinterpret_cast<const unsigned short*>(
        scales + ((size_t)e * out_f + o0 + 1) * row_scales);
    const unsigned short* s2 = reinterpret_cast<const unsigned short*>(
        scales + ((size_t)e * out_f + o0 + 2) * row_scales);
    const unsigned short* s3 = reinterpret_cast<const unsigned short*>(
        scales + ((size_t)e * out_f + o0 + 3) * row_scales);
    int pairs = in_f / 32;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int p = lane; p < pairs; p += 32) {
        const float* xp = xrow + (size_t)p * 32;
        uint4 ca = c0[p];
        uint4 cb = c1[p];
        uint4 cc = c2[p];
        uint4 cd = c3[p];
        unsigned short sa = s0[p], sb = s1[p], sc = s2[p], sd = s3[p];
        float dA0 = q4e_dot8(e2m1, ca.x, xp) + q4e_dot8(e2m1, ca.y, xp + 8);
        float dA1 = q4e_dot8(e2m1, ca.z, xp + 16) + q4e_dot8(e2m1, ca.w, xp + 24);
        float dB0 = q4e_dot8(e2m1, cb.x, xp) + q4e_dot8(e2m1, cb.y, xp + 8);
        float dB1 = q4e_dot8(e2m1, cb.z, xp + 16) + q4e_dot8(e2m1, cb.w, xp + 24);
        float dC0 = q4e_dot8(e2m1, cc.x, xp) + q4e_dot8(e2m1, cc.y, xp + 8);
        float dC1 = q4e_dot8(e2m1, cc.z, xp + 16) + q4e_dot8(e2m1, cc.w, xp + 24);
        float dD0 = q4e_dot8(e2m1, cd.x, xp) + q4e_dot8(e2m1, cd.y, xp + 8);
        float dD1 = q4e_dot8(e2m1, cd.z, xp + 16) + q4e_dot8(e2m1, cd.w, xp + 24);
        acc0 = __fadd_rn(acc0, __fmaf_rn(q4e_ue4m3((unsigned char)(sa >> 8)), dA1, __fmul_rn(q4e_ue4m3((unsigned char)(sa & 0xFF)), dA0)));
        acc1 = __fadd_rn(acc1, __fmaf_rn(q4e_ue4m3((unsigned char)(sb >> 8)), dB1, __fmul_rn(q4e_ue4m3((unsigned char)(sb & 0xFF)), dB0)));
        acc2 = __fadd_rn(acc2, __fmaf_rn(q4e_ue4m3((unsigned char)(sc >> 8)), dC1, __fmul_rn(q4e_ue4m3((unsigned char)(sc & 0xFF)), dC0)));
        acc3 = __fadd_rn(acc3, __fmaf_rn(q4e_ue4m3((unsigned char)(sd >> 8)), dD1, __fmul_rn(q4e_ue4m3((unsigned char)(sd & 0xFF)), dD0)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_down_sync(0xffffffff, acc0, off);
        acc1 += __shfl_down_sync(0xffffffff, acc1, off);
        acc2 += __shfl_down_sync(0xffffffff, acc2, off);
        acc3 += __shfl_down_sync(0xffffffff, acc3, off);
    }
    if (threadIdx.x == 0) {
        float m = macros[e];
        y[(size_t)slot * out_f + o0] = acc0 * m;
        y[(size_t)slot * out_f + o0 + 1] = acc1 * m;
        y[(size_t)slot * out_f + o0 + 2] = acc2 * m;
        y[(size_t)slot * out_f + o0 + 3] = acc3 * m;
    }
}

// Count-gated slot combine twin of axpy_rows_seq_f32: weights + live count from the
// pack blob; the p-order sum is the base kernel's exact sequential chain over the live
// slots (count == 0 writes zeros — the empty-card case).
extern "C" __global__ void axpy_rows_seq_pack_f32(
        const float* __restrict__ x, unsigned long long pack, int max_sel,
        float* __restrict__ y, int width) {
    const int* __restrict__ meta = reinterpret_cast<const int*>((size_t)pack);
    const float* __restrict__ w = reinterpret_cast<const float*>((size_t)pack) + max_sel;
    int count = meta[2 * max_sel];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float acc = 0.0f;
    for (int p = 0; p < count; p++) acc += w[p] * x[(size_t)p * width + i];
    y[i] = acc;
}

// ---- qwen4_exp read/write-gate micro bundle (perf lane, set_hc_micro seam) -------------
// Post item-1/2/3 nsys: the read gate's residue is EXECUTION, not launches — 384 one-
// block rms_norm launches (~3.7us each), 96 inject launches at grid (streams, 1) = 4
// blocks on a 188-SM card (~18us each, latency-bound), 384 add_scaled_rows + 384 inject
// row d2d copies. These kernels batch across streams via a device POINTER TABLE (the
// copy_batch_uniform_f32 precedent) since the stream planes are separate buffers.

// Per-(stream, token) RMSNorm over the plane table into the stream-major normed slab.
// Same math per row as rms_norm_f32 (mean-square, rsqrt, effective weight); the block
// reduction tree is this kernel's own — accumulation class, gated. grid (t, streams),
// block 256.
extern "C" __global__ void hc_norm_planes_f32(const unsigned long long* __restrict__ planes,
                                              const float* __restrict__ w_stack,
                                              float* __restrict__ dst,
                                              int hidden, int t, float eps) {
    int tok = blockIdx.x;
    int s = blockIdx.y;
    const float* x = reinterpret_cast<const float*>(planes[s]) + (size_t)tok * hidden;
    const float* w = w_stack + (size_t)s * hidden;
    float* out = dst + ((size_t)s * t + tok) * hidden;
    int tid = threadIdx.x;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        acc += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / (float)hidden + eps);
    for (int i = tid; i < hidden; i += blockDim.x) out[i] = x[i] * inv * w[i];
}

// Inject stage 1: partial dots of block_inject rows against the wide normed token, C
// chunks per (s, t) so the launch fills the card (the single-stage kernel ran 4 blocks).
// partials[(s*t + tok)*C + c]; deterministic (no atomics — the greedy instrument needs
// byte-stable replays). w is f32 or bf16 (twin below). grid (streams, t, C), block 256.
extern "C" __global__ void hc_inject_partials_f32(const float* __restrict__ normed,
                                                  const float* __restrict__ w,
                                                  float* __restrict__ partials,
                                                  int streams, int t, int hidden, int chunks) {
    int s = blockIdx.x;
    int tok = blockIdx.y;
    int c = blockIdx.z;
    int tid = threadIdx.x;
    long n = (long)t * hidden;
    long wide = (long)streams * hidden;
    long per = (wide + chunks - 1) / chunks;
    long lo = (long)c * per;
    long hi = min(lo + per, wide);
    const float* wrow = w + (long)s * wide;
    float acc = 0.0f;
    for (long j = lo + tid; j < hi; j += blockDim.x) {
        int s2 = (int)(j / hidden);
        int d = (int)(j % hidden);
        acc += wrow[j] * normed[(long)s2 * n + (long)tok * hidden + d];
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        // Store the BLOCK sum `v` — storing warp 0's `acc` here was the perf7 layer-0
        // corruption: exact at tiny geometry (every element lands in warp 0), wrong the
        // moment the chunk spans more than one warp. Caught by gate_hc_micro_kernels.
        if (tid == 0) partials[((long)s * t + tok) * chunks + c] = v;
    }
}

extern "C" __global__ void hc_inject_partials_bf16w_f32(const float* __restrict__ normed,
                                                        const unsigned short* __restrict__ w,
                                                        float* __restrict__ partials,
                                                        int streams, int t, int hidden,
                                                        int chunks) {
    int s = blockIdx.x;
    int tok = blockIdx.y;
    int c = blockIdx.z;
    int tid = threadIdx.x;
    long n = (long)t * hidden;
    long wide = (long)streams * hidden;
    long per = (wide + chunks - 1) / chunks;
    long lo = (long)c * per;
    long hi = min(lo + per, wide);
    const unsigned short* wrow = w + (long)s * wide;
    float acc = 0.0f;
    for (long j = lo + tid; j < hi; j += blockDim.x) {
        int s2 = (int)(j / hidden);
        int d = (int)(j % hidden);
        acc += __uint_as_float((unsigned)wrow[j] << 16) *
               normed[(long)s2 * n + (long)tok * hidden + d];
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        // Store the BLOCK sum `v` — storing warp 0's `acc` here was the perf7 layer-0
        // corruption: exact at tiny geometry (every element lands in warp 0), wrong the
        // moment the chunk spans more than one warp. Caught by gate_hc_micro_kernels.
        if (tid == 0) partials[((long)s * t + tok) * chunks + c] = v;
    }
}

// Inject stage 2: out[s, t] = 2*sigmoid(inv_streams * sum_c partials) — the sequential
// c-order sum keeps replays byte-stable. grid (streams*t + 255)/256, block 256.
extern "C" __global__ void hc_inject_reduce_f32(const float* __restrict__ partials,
                                                float* __restrict__ out,
                                                int rows, int chunks, float inv_streams) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float acc = 0.0f;
    for (int c = 0; c < chunks; c++) acc += partials[(long)r * chunks + c];
    float g = acc * inv_streams;
    out[r] = 2.0f / (1.0f + expf(-g));
}

// Slab write gate: plane_s[tok, :] += block_out[tok, :] * inj[s*t + tok], one launch for
// all streams (was `streams` add_scaled_rows + `streams` d2d row copies per gate). Same
// single multiply-add per element as add_scaled_rows_f32. grid (ceil(t*hidden/256),
// streams), block 256.
extern "C" __global__ void hc_write_planes_f32(const unsigned long long* __restrict__ planes,
                                               const float* __restrict__ block_out,
                                               const float* __restrict__ inj,
                                               int hidden, int t) {
    int s = blockIdx.y;
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)t * hidden) return;
    int tok = (int)(i / hidden);
    float* plane = reinterpret_cast<float*>(planes[s]);
    plane[i] += block_out[i] * inj[(long)s * t + tok];
}

// ---- qwen4_exp projection stack (perf round 4, set_proj_stack seam) ---------------------
// Same-activation trunk projections that today run as SEPARATE qmatvec_bf16w_f32 launches
// (GDN qkv/z/beta/alpha, QSA wq/wk/wv, shared-expert gate/up) collapse into ONE launch
// over a LOAD-TIME row-stacked bf16 mat, with each output row routed to its original
// destination buffer by row range (up to 4 parts, raw device pointers as args — no d2d
// copies, no layout change for consumers). The per-row math is qmatvec_bf16w_f32
// VERBATIM (same uint4=8-bf16 loads, same block-128 two-level reduce, same fma chain),
// so every output value is BIT-IDENTICAL to the per-mat launches it replaces; only the
// grid packing changes. t == 1 (decode); grid (r0+r1+r2+r3, 1, 1), block 128.
extern "C" __global__ void qmatvec_bf16w_multi4_f32(
        const unsigned short* __restrict__ w, const float* __restrict__ x,
        unsigned long long y0, int r0, unsigned long long y1, int r1,
        unsigned long long y2, int r2, unsigned long long y3, int r3,
        int in_f) {
    int o = blockIdx.x;
    float* dst;
    int local = o;
    if (local < r0) {
        dst = reinterpret_cast<float*>((size_t)y0);
    } else if ((local -= r0) < r1) {
        dst = reinterpret_cast<float*>((size_t)y1);
    } else if ((local -= r1) < r2) {
        dst = reinterpret_cast<float*>((size_t)y2);
    } else if ((local -= r2) < r3) {
        dst = reinterpret_cast<float*>((size_t)y3);
    } else {
        return;
    }
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t)o * (size_t)in_f);
    const float* xrow = x;
    int n8 = in_f >> 3;
    float acc = 0.0f;
    for (int g = threadIdx.x; g < n8; g += blockDim.x) {
        uint4 pk = wrow[g];
        const float4* xv = reinterpret_cast<const float4*>(xrow + ((long)g << 3));
        float4 xa = xv[0];
        float4 xb = xv[1];
        acc = fmaf(__uint_as_float(pk.x << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(pk.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(pk.y << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(pk.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(pk.z << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(pk.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(pk.w << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(pk.w & 0xffff0000u), xb.w, acc);
    }
    __shared__ float red[32];
    int tid = threadIdx.x;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) dst[local] = v;
    }
}

// ---- qwen4_exp hyper-gate diet (perf round 4, set_hc_diet seam) -------------------------
// PROFILE-3 residual: the replicated read gates burn 3.7 ms/card of which only ~0.9 ms is
// bandwidth floor — a 7-launch serial chain (norm, batched down GEMV, lowrank reduce,
// batched up GEMV, mix epilogue, inject partials, inject reduce) whose per-launch grids
// underfill the card. The diet re-fuses the READ GATE into THREE launches at t == 1:
//
//   stage 1: per (row-chunk, stream) block — recompute the stream's RMS scale from the
//            raw plane (redundant per block, deterministic), materialize the normed row
//            in smem, then run this block's DOWN rows + INJECT partial rows against it.
//   stage 2: low_act = silu(mean_s parts) (the hc_lowrank_reduce association VERBATIM)
//            + inj[j] = 2*sigmoid(mean_s2 inj_parts) in one tiny launch.
//   stage 3: per dim-chunk block — the UP dots for all streams from a smem copy of
//            low_act, then mixed[d] = mean_s sigmoid(up_s·low)·(plane_s[d]·inv_s·nw[d])
//            with the per-stream inv scalars from stage 1 (so the recomputed normed
//            values are IDENTICAL to stage 1's).
//
// ACCUMULATION CLASS throughout: the RMS reduce, row dots, and up dots use this file's
// standard two-level trees at different widths than the kernels they replace; sigmoid /
// silu / the s-ascending mean associations match the fused-gate kernels verbatim. Gated
// by gate_hc_diet_kernels (real geometry, vs the classic fused chain) + the real gates.

// stage 1: grid (ceil((rank+n_inj)/rows_pb), t, streams), block 256,
// smem hidden*4 bytes. wdown bf16 [S, rank, hidden]; winj bf16 [S, S*hidden] (row j,
// window s2). parts f32 [t, S, rank]; inj_parts f32 [t, n_inj, S]; inv f32 [t, S].
// The token dim (blockIdx.y, mtp-spec verify chunks) runs the t == 1 program VERBATIM
// per token at plane offset tok*hidden — per-token outputs are bit-identical to t == 1
// launches (decode is tok == 0 of a t == 1 grid, indexing unchanged).
// Eight consecutive gate weights (group g of a row starting at element `off`): bf16 twin, or
// (`q` non-null) the w8s int8 slab with one f32 scale per 32 weights. The bf16 form is exact.
__device__ __forceinline__ void hc_w8(const unsigned short* __restrict__ wrow,
                                      const signed char* __restrict__ q,
                                      const float* __restrict__ sc, size_t off, int g,
                                      float w[8]) {
    if (q) {
        const size_t e0 = off + ((size_t)g << 3);
        const uint2 pk = *reinterpret_cast<const uint2*>(q + e0);
        const float s = sc[e0 >> 5];
        w[0] = (float)(signed char)(pk.x & 0xff) * s;
        w[1] = (float)(signed char)((pk.x >> 8) & 0xff) * s;
        w[2] = (float)(signed char)((pk.x >> 16) & 0xff) * s;
        w[3] = (float)(signed char)(pk.x >> 24) * s;
        w[4] = (float)(signed char)(pk.y & 0xff) * s;
        w[5] = (float)(signed char)((pk.y >> 8) & 0xff) * s;
        w[6] = (float)(signed char)((pk.y >> 16) & 0xff) * s;
        w[7] = (float)(signed char)(pk.y >> 24) * s;
    } else {
        const uint4 pk = reinterpret_cast<const uint4*>(wrow)[g];
        w[0] = __uint_as_float(pk.x << 16);
        w[1] = __uint_as_float(pk.x & 0xffff0000u);
        w[2] = __uint_as_float(pk.y << 16);
        w[3] = __uint_as_float(pk.y & 0xffff0000u);
        w[4] = __uint_as_float(pk.z << 16);
        w[5] = __uint_as_float(pk.z & 0xffff0000u);
        w[6] = __uint_as_float(pk.w << 16);
        w[7] = __uint_as_float(pk.w & 0xffff0000u);
    }
}

extern "C" __global__ void hc_diet_stage1_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const unsigned short* __restrict__ wdown, const unsigned short* __restrict__ winj,
        const signed char* __restrict__ qdown, const float* __restrict__ sdown,
        float* __restrict__ parts, float* __restrict__ inj_parts, float* __restrict__ inv_out,
        int hidden, int rank, int streams, int n_inj, int rows_pb, float eps) {
    extern __shared__ float sm[]; // [hidden] normed row of this (stream, token)
    int s = blockIdx.z;
    int tok = blockIdx.y;
    int tid = threadIdx.x;
    const float* x = reinterpret_cast<const float*>(planes[s]) + (size_t)tok * hidden;
    // RMS sumsq (redundant per block, deterministic — every block reduces the same way).
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        sm[i] = v;
        acc += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / (float)hidden + eps);
    if (blockIdx.x == 0 && tid == 0) inv_out[(size_t)tok * streams + s] = inv;
    // Normalize in place: sm[d] = x[d] * inv * nw[s*hidden + d].
    const float* nwr = nw + (size_t)s * hidden;
    for (int i = tid; i < hidden; i += blockDim.x) sm[i] = sm[i] * inv * nwr[i];
    __syncthreads();
    // This block's rows: down rows [0, rank), inject rows [rank, rank+n_inj).
    int n8 = hidden >> 3;
    for (int r_local = 0; r_local < rows_pb; r_local++) {
        int row = blockIdx.x * rows_pb + r_local;
        if (row >= rank + n_inj) break;
        const unsigned short* wrow =
            (row < rank) ? wdown + ((size_t)s * rank + row) * (size_t)hidden
                         : winj + ((size_t)(row - rank) * streams + s) * (size_t)hidden;
        const signed char* q = (row < rank) ? qdown : nullptr;
        const size_t off = ((size_t)s * rank + row) * (size_t)hidden;
        float racc = 0.0f;
        for (int g = tid; g < n8; g += blockDim.x) {
            float w[8];
            hc_w8(wrow, q, sdown, off, g, w);
            const float4* xv = reinterpret_cast<const float4*>(sm + ((long)g << 3));
            float4 xa = xv[0];
            float4 xb = xv[1];
            racc = fmaf(w[0], xa.x, racc);
            racc = fmaf(w[1], xa.y, racc);
            racc = fmaf(w[2], xa.z, racc);
            racc = fmaf(w[3], xa.w, racc);
            racc = fmaf(w[4], xb.x, racc);
            racc = fmaf(w[5], xb.y, racc);
            racc = fmaf(w[6], xb.z, racc);
            racc = fmaf(w[7], xb.w, racc);
        }
        for (int o = 16; o > 0; o >>= 1) racc += __shfl_down_sync(0xffffffff, racc, o);
        if ((tid & 31) == 0) red[tid >> 5] = racc;
        __syncthreads();
        if (tid < 32) {
            float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
            for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
            if (tid == 0) {
                if (row < rank) parts[((size_t)tok * streams + s) * rank + row] = v;
                else inj_parts[((size_t)tok * n_inj + (row - rank)) * streams + s] = v;
            }
        }
        __syncthreads();
    }
}

// stage 2: low_act[tok, r] = silu(inv_streams * sum_s parts[tok, s, r]) — the
// hc_lowrank_reduce association VERBATIM (s-ascending sum, post-sum scale, same silu
// form); plus inj_all[j, tok] = 2*sigmoid(inv_streams * sum_s2 inj_parts[tok, j, s2])
// — the [S, t] slab layout hc_write_planes consumes. grid (ceil((rank+n_inj)/256), t);
// per-token math identical to the t == 1 launch.
extern "C" __global__ void hc_diet_stage2_f32(
        const float* __restrict__ parts, const float* __restrict__ inj_parts,
        float* __restrict__ low_act, float* __restrict__ inj_all,
        int rank, int streams, int n_inj, int t, float inv_streams) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tok = blockIdx.y;
    if (idx < rank) {
        float acc = 0.0f;
        for (int s = 0; s < streams; s++)
            acc += parts[((size_t)tok * streams + s) * rank + idx];
        float g = acc * inv_streams;
        low_act[(size_t)tok * rank + idx] = g / (1.0f + expf(-g));
    } else if (idx - rank < n_inj) {
        int j = idx - rank;
        float acc = 0.0f;
        for (int s = 0; s < streams; s++)
            acc += inj_parts[((size_t)tok * n_inj + j) * streams + s];
        float g = acc * inv_streams;
        inj_all[(size_t)j * t + tok] = 2.0f / (1.0f + expf(-g));
    }
}

// stage 3: grid (ceil(hidden/dims_pb), t, 1), block 256, smem rank + dims_pb*streams
// floats. wup bf16 [S, hidden, rank]. Each warp takes up-dots k = i*streams + s round
// robin; thread i then finalizes dim d0+i with the hc_mix_epilogue association
// (s-ascending sigmoid*normed sum, post-sum scale), normed recomputed as
// plane_s[tok*hidden + d]*inv[tok,s]*nw[s][d] — identical values to stage 1's smem row.
// Token dim = blockIdx.y (per-token program == the t == 1 launch).
extern "C" __global__ void hc_diet_stage3_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in, const unsigned short* __restrict__ wup,
        const float* __restrict__ low_act, float* __restrict__ mixed,
        int hidden, int rank, int streams, int dims_pb, float inv_streams) {
    extern __shared__ float sm[]; // [rank] low_act, then [dims_pb*streams] up dots
    float* gdots = sm + rank;
    int tid = threadIdx.x;
    int tok = blockIdx.y;
    int d0 = blockIdx.x * dims_pb;
    for (int i = tid; i < rank; i += blockDim.x) sm[i] = low_act[(size_t)tok * rank + i];
    __syncthreads();
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;
    int n_dots = dims_pb * streams;
    bool vec8 = (rank & 7) == 0;
    for (int k = warp; k < n_dots; k += n_warps) {
        int i = k / streams;
        int s = k - i * streams;
        int d = d0 + i;
        float acc = 0.0f;
        if (d < hidden) {
            const unsigned short* wrow = wup + ((size_t)s * hidden + d) * (size_t)rank;
            if (vec8) {
                const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
                int n8 = rank >> 3;
                for (int g = lane; g < n8; g += 32) {
                    uint4 pk = w4[g];
                    const float4* xv = reinterpret_cast<const float4*>(sm + ((long)g << 3));
                    float4 xa = xv[0];
                    float4 xb = xv[1];
                    acc = fmaf(__uint_as_float(pk.x << 16), xa.x, acc);
                    acc = fmaf(__uint_as_float(pk.x & 0xffff0000u), xa.y, acc);
                    acc = fmaf(__uint_as_float(pk.y << 16), xa.z, acc);
                    acc = fmaf(__uint_as_float(pk.y & 0xffff0000u), xa.w, acc);
                    acc = fmaf(__uint_as_float(pk.z << 16), xb.x, acc);
                    acc = fmaf(__uint_as_float(pk.z & 0xffff0000u), xb.y, acc);
                    acc = fmaf(__uint_as_float(pk.w << 16), xb.z, acc);
                    acc = fmaf(__uint_as_float(pk.w & 0xffff0000u), xb.w, acc);
                }
            } else {
                for (int g = lane; g < rank; g += 32)
                    acc = fmaf(__uint_as_float((unsigned)wrow[g] << 16), sm[g], acc);
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
        }
        if (lane == 0) gdots[k] = acc;
    }
    __syncthreads();
    if (tid < dims_pb) {
        int d = d0 + tid;
        if (d < hidden) {
            float acc = 0.0f;
            for (int s = 0; s < streams; s++) {
                float g = gdots[tid * streams + s];
                float sig = 1.0f / (1.0f + expf(-g));
                const float* x = reinterpret_cast<const float*>(planes[s]) + (size_t)tok * hidden;
                float normed = x[d] * inv_in[(size_t)tok * streams + s] * nw[(size_t)s * hidden + d];
                acc += sig * normed;
            }
            mixed[(size_t)tok * hidden + d] = acc * inv_streams;
        }
    }
}

// hc_diet_stage2 + stage3 in one launch (t-generic token grid); bit-identical to the pair.
extern "C" __global__ void hc_diet_stage23_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in, const unsigned short* __restrict__ wup,
        const signed char* __restrict__ qup, const float* __restrict__ sup,
        const float* __restrict__ parts, const float* __restrict__ inj_parts, float* __restrict__ inj_all, float* __restrict__ mixed,
        int hidden, int rank, int streams, int dims_pb, float inv_streams, int n_inj, int t) {
    extern __shared__ float sm[]; // [rank] low_act, then [dims_pb*streams] up dots
    float* gdots = sm + rank;
    int tid = threadIdx.x;
    int tok = blockIdx.y;
    int d0 = blockIdx.x * dims_pb;
    // stage 2 folded in (its arithmetic verbatim): low_act into smem, inject scalars by block 0.
    for (int i = tid; i < rank; i += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < streams; s++) acc += parts[((size_t)tok * streams + s) * rank + i];
        float g = acc * inv_streams;
        sm[i] = g / (1.0f + expf(-g));
    }
    if (blockIdx.x == 0 && tid < n_inj) {
        float acc = 0.0f;
        for (int s = 0; s < streams; s++)
            acc += inj_parts[((size_t)tok * n_inj + tid) * streams + s];
        float g = acc * inv_streams;
        inj_all[(size_t)tid * t + tok] = 2.0f / (1.0f + expf(-g));
    }
    __syncthreads();
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;
    int n_dots = dims_pb * streams;
    bool vec8 = (rank & 7) == 0;
    for (int k = warp; k < n_dots; k += n_warps) {
        int i = k / streams;
        int s = k - i * streams;
        int d = d0 + i;
        float acc = 0.0f;
        if (d < hidden) {
            const size_t off = ((size_t)s * hidden + d) * (size_t)rank;
            const unsigned short* wrow = wup + off;
            if (vec8) {
                int n8 = rank >> 3;
                for (int g = lane; g < n8; g += 32) {
                    float w[8];
                    hc_w8(wrow, qup, sup, off, g, w);
                    const float4* xv = reinterpret_cast<const float4*>(sm + ((long)g << 3));
                    float4 xa = xv[0];
                    float4 xb = xv[1];
                    acc = fmaf(w[0], xa.x, acc);
                    acc = fmaf(w[1], xa.y, acc);
                    acc = fmaf(w[2], xa.z, acc);
                    acc = fmaf(w[3], xa.w, acc);
                    acc = fmaf(w[4], xb.x, acc);
                    acc = fmaf(w[5], xb.y, acc);
                    acc = fmaf(w[6], xb.z, acc);
                    acc = fmaf(w[7], xb.w, acc);
                }
            } else {
                for (int g = lane; g < rank; g += 32)
                    acc = fmaf(__uint_as_float((unsigned)wrow[g] << 16), sm[g], acc);
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
        }
        if (lane == 0) gdots[k] = acc;
    }
    __syncthreads();
    if (tid < dims_pb) {
        int d = d0 + tid;
        if (d < hidden) {
            float acc = 0.0f;
            for (int s = 0; s < streams; s++) {
                float g = gdots[tid * streams + s];
                float sig = 1.0f / (1.0f + expf(-g));
                const float* x = reinterpret_cast<const float*>(planes[s]) + (size_t)tok * hidden;
                float normed = x[d] * inv_in[(size_t)tok * streams + s] * nw[(size_t)s * hidden + d];
                acc += sig * normed;
            }
            mixed[(size_t)tok * hidden + d] = acc * inv_streams;
        }
    }
}


// ---- qwen4_exp hc-diet MT (mtp-spec verify: weight-shared token batching) ---------------
// The diet's token grid dim (above) re-reads every down/inject/up weight row PER TOKEN —
// t-linear bytes, the wrong side of the t-parallel law. These twins read each weight row
// ONCE and iterate tokens inside, with every per-(row, token) arithmetic chain the
// stage1/stage3 program VERBATIM:
//   - stage0_mt: the stage1 RMS sumsq reduce EXACTLY (same block 256 stride, same
//     two-level tree, same rsqrtf form) per (token, stream) -> inv[t, s]. Bit-equal to
//     the inv stage1 computes in-block.
//   - stage1_mt: per weight uint4 g, the 8 nw values load once and each token's 8 plane
//     values normalize INLINE as (x*inv)*nw — the same two multiplies stage1 applies
//     when it materializes sm[d] — then the same 8-fma chain per (row, token).
//   - stage3_mt: all T low_act rows live in smem; per (dim, stream) warp the up dot
//     runs per token with the same lane-strided chain + shfl tree; the epilogue is the
//     stage3 form with inv[t, s].
// Outputs are BIT-IDENTICAL per token to the token-grid kernels (gate oracle asserts).

extern "C" __global__ void hc_diet_stage0_mt_f32(
        const unsigned long long* __restrict__ planes, float* __restrict__ inv_out,
        int hidden, int streams, int t, float eps) {
    int tok = blockIdx.x;
    int s = blockIdx.y;
    if (tok >= t || s >= streams) return;
    int tid = threadIdx.x;
    const float* x = reinterpret_cast<const float*>(planes[s]) + (size_t)tok * hidden;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        acc += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) inv_out[(size_t)tok * streams + s] = rsqrtf(v / (float)hidden + eps);
    }
}

// Row-count template (T == t): the per-token accumulators and inv values live in registers
// (a runtime-indexed racc[12] sat in local memory). Same per-accumulator operation order, so
// outputs are bit-identical to the runtime-t form.
template <int T>
__device__ __forceinline__ void hc_diet_stage1_mt_body(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in,
        const unsigned short* __restrict__ wdown, const unsigned short* __restrict__ winj,
        const signed char* __restrict__ qdown, const float* __restrict__ sdown,
        float* __restrict__ parts, float* __restrict__ inj_parts,
        int hidden, int rank, int streams, int n_inj, int rows_pb) {
    // Fast path (n8 == blockDim, the real geometry: hidden 2048, block 256): each thread owns ONE
    // uint4 group g = tid, so its T tokens' normalized activations load once into registers
    // and every row of the block reuses them. The products (x*inv)*nw and the fma chain are the
    // loop path's, so outputs are bit-identical.
    if ((hidden >> 3) == (int)blockDim.x) {
        int s = blockIdx.z;
        int tid = threadIdx.x;
        const float* x0 = reinterpret_cast<const float*>(planes[s]);
        const float* nwr = nw + (size_t)s * hidden;
        const float4* nw4 = reinterpret_cast<const float4*>(nwr);
        float4 na = nw4[2 * tid];
        float4 nb = nw4[2 * tid + 1];
        float xn[T][8];
        #pragma unroll
        for (int j = 0; j < T; j++) {
            float iv = inv_in[(size_t)j * streams + s];
            const float4* xv = reinterpret_cast<const float4*>(x0 + (size_t)j * hidden + ((long)tid << 3));
            float4 xa = xv[0];
            float4 xb = xv[1];
            xn[j][0] = (xa.x * iv) * na.x;
            xn[j][1] = (xa.y * iv) * na.y;
            xn[j][2] = (xa.z * iv) * na.z;
            xn[j][3] = (xa.w * iv) * na.w;
            xn[j][4] = (xb.x * iv) * nb.x;
            xn[j][5] = (xb.y * iv) * nb.y;
            xn[j][6] = (xb.z * iv) * nb.z;
            xn[j][7] = (xb.w * iv) * nb.w;
        }
        __shared__ float redT[2][T * 32];
        // Weight prefetch: the block's first (up to) 8 rows' uint4s load before any compute,
        // so their DRAM reads overlap instead of one per barrier-separated row iteration.
        constexpr int PF = 8;
        uint4 pre[PF];
        if (qdown) {
            // int8 slab: 8 bytes per lane per row, prefetched the same way.
            uint2 pre8[PF];
            #pragma unroll
            for (int r = 0; r < PF; r++) {
                int row = blockIdx.x * rows_pb + r;
                if (r < rows_pb && row < rank)
                    pre8[r] = *reinterpret_cast<const uint2*>(
                        qdown + ((size_t)s * rank + row) * (size_t)hidden + ((size_t)tid << 3));
            }
            const int nwarp = (blockDim.x + 31) / 32;
            const int warp = tid >> 5, lane = tid & 31;
            for (int r_local = 0; r_local < rows_pb; r_local++) {
                int row = blockIdx.x * rows_pb + r_local;
                if (row >= rank + n_inj) break;
                float w[8];
                if (row < rank) {
                    uint2 pk;
                    if (r_local < PF) {
                        pk = pre8[0];
                        #pragma unroll
                        for (int r = 1; r < PF; r++) if (r == r_local) pk = pre8[r];
                    } else {
                        pk = *reinterpret_cast<const uint2*>(
                            qdown + ((size_t)s * rank + row) * (size_t)hidden + ((size_t)tid << 3));
                    }
                    const size_t e0 = ((size_t)s * rank + row) * (size_t)hidden + ((size_t)tid << 3);
                    const float sv = sdown[e0 >> 5];
                    w[0] = (float)(signed char)(pk.x & 0xff) * sv;
                    w[1] = (float)(signed char)((pk.x >> 8) & 0xff) * sv;
                    w[2] = (float)(signed char)((pk.x >> 16) & 0xff) * sv;
                    w[3] = (float)(signed char)(pk.x >> 24) * sv;
                    w[4] = (float)(signed char)(pk.y & 0xff) * sv;
                    w[5] = (float)(signed char)((pk.y >> 8) & 0xff) * sv;
                    w[6] = (float)(signed char)((pk.y >> 16) & 0xff) * sv;
                    w[7] = (float)(signed char)(pk.y >> 24) * sv;
                } else {
                    const unsigned short* wrow =
                        winj + ((size_t)(row - rank) * streams + s) * (size_t)hidden;
                    hc_w8(wrow, nullptr, nullptr, 0, tid, w);
                }
                float* buf = redT[r_local & 1];
                #pragma unroll
                for (int j = 0; j < T; j++) {
                    float a = 0.0f;
                    a = fmaf(w[0], xn[j][0], a);
                    a = fmaf(w[1], xn[j][1], a);
                    a = fmaf(w[2], xn[j][2], a);
                    a = fmaf(w[3], xn[j][3], a);
                    a = fmaf(w[4], xn[j][4], a);
                    a = fmaf(w[5], xn[j][5], a);
                    a = fmaf(w[6], xn[j][6], a);
                    a = fmaf(w[7], xn[j][7], a);
                    for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
                    if (lane == 0) buf[j * 32 + warp] = a;
                }
                __syncthreads();
                for (int j = warp; j < T; j += nwarp) {
                    float v = (lane < nwarp) ? buf[j * 32 + lane] : 0.0f;
                    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
                    if (lane == 0) {
                        if (row < rank) parts[((size_t)j * streams + s) * rank + row] = v;
                        else inj_parts[((size_t)j * n_inj + (row - rank)) * streams + s] = v;
                    }
                }
            }
            return;
        }
        #pragma unroll
        for (int r = 0; r < PF; r++) {
            int row = blockIdx.x * rows_pb + r;
            if (r < rows_pb && row < rank + n_inj) {
                const unsigned short* wrow =
                    (row < rank) ? wdown + ((size_t)s * rank + row) * (size_t)hidden
                                 : winj + ((size_t)(row - rank) * streams + s) * (size_t)hidden;
                pre[r] = reinterpret_cast<const uint4*>(wrow)[tid];
            }
        }
        for (int r_local = 0; r_local < rows_pb; r_local++) {
            int row = blockIdx.x * rows_pb + r_local;
            if (row >= rank + n_inj) break;
            uint4 pk;
            if (r_local < PF) {
                pk = pre[0];
                #pragma unroll
                for (int r = 1; r < PF; r++) if (r == r_local) pk = pre[r];
            } else {
                const unsigned short* wrow =
                    (row < rank) ? wdown + ((size_t)s * rank + row) * (size_t)hidden
                                 : winj + ((size_t)(row - rank) * streams + s) * (size_t)hidden;
                pk = reinterpret_cast<const uint4*>(wrow)[tid];
            }
            float w0 = __uint_as_float(pk.x << 16);
            float w1 = __uint_as_float(pk.x & 0xffff0000u);
            float w2 = __uint_as_float(pk.y << 16);
            float w3 = __uint_as_float(pk.y & 0xffff0000u);
            float w4v = __uint_as_float(pk.z << 16);
            float w5 = __uint_as_float(pk.z & 0xffff0000u);
            float w6 = __uint_as_float(pk.w << 16);
            float w7 = __uint_as_float(pk.w & 0xffff0000u);
            // All T warp partials first (independent shfl trees), ONE barrier, then warp j
            // runs token j's cross-warp tree — the same lanes, values and shfl order as the
            // per-token form, so outputs stay bit-identical. Double-buffered by row parity:
            // the next row's barrier separates this row's readers from the reuse.
            const int nwarp = (blockDim.x + 31) / 32;
            const int warp = tid >> 5, lane = tid & 31;
            float* buf = redT[r_local & 1];
            #pragma unroll
            for (int j = 0; j < T; j++) {
                float a = 0.0f;
                a = fmaf(w0, xn[j][0], a);
                a = fmaf(w1, xn[j][1], a);
                a = fmaf(w2, xn[j][2], a);
                a = fmaf(w3, xn[j][3], a);
                a = fmaf(w4v, xn[j][4], a);
                a = fmaf(w5, xn[j][5], a);
                a = fmaf(w6, xn[j][6], a);
                a = fmaf(w7, xn[j][7], a);
                for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
                if (lane == 0) buf[j * 32 + warp] = a;
            }
            __syncthreads();
            for (int j = warp; j < T; j += nwarp) {
                float v = (lane < nwarp) ? buf[j * 32 + lane] : 0.0f;
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
                if (lane == 0) {
                    if (row < rank) parts[((size_t)j * streams + s) * rank + row] = v;
                    else inj_parts[((size_t)j * n_inj + (row - rank)) * streams + s] = v;
                }
            }
        }
        return;
    }
    int s = blockIdx.z;
    int tid = threadIdx.x;
    const float* x0 = reinterpret_cast<const float*>(planes[s]);
    const float* nwr = nw + (size_t)s * hidden;
    float inv[T];
    #pragma unroll
    for (int j = 0; j < T; j++) inv[j] = inv_in[(size_t)j * streams + s];
    int n8 = hidden >> 3;
    __shared__ float red[32];
    for (int r_local = 0; r_local < rows_pb; r_local++) {
        int row = blockIdx.x * rows_pb + r_local;
        if (row >= rank + n_inj) break;
        const unsigned short* wrow =
            (row < rank) ? wdown + ((size_t)s * rank + row) * (size_t)hidden
                         : winj + ((size_t)(row - rank) * streams + s) * (size_t)hidden;
        const signed char* qrow = (row < rank) ? qdown : nullptr;
        const size_t off = ((size_t)s * rank + row) * (size_t)hidden;
        const float4* nw4 = reinterpret_cast<const float4*>(nwr);
        float racc[T];
        #pragma unroll
        for (int j = 0; j < T; j++) racc[j] = 0.0f;
        for (int g = tid; g < n8; g += blockDim.x) {
            float wv[8];
            hc_w8(wrow, qrow, sdown, off, g, wv);
            float w0 = wv[0], w1 = wv[1], w2 = wv[2], w3 = wv[3];
            float w4v = wv[4], w5 = wv[5], w6 = wv[6], w7 = wv[7];
            float4 na = nw4[2 * g];
            float4 nb = nw4[2 * g + 1];
            #pragma unroll
            for (int j = 0; j < T; j++) {
                const float4* xv =
                    reinterpret_cast<const float4*>(x0 + (size_t)j * hidden + ((long)g << 3));
                float4 xa = xv[0];
                float4 xb = xv[1];
                float iv = inv[j];
                racc[j] = fmaf(w0, (xa.x * iv) * na.x, racc[j]);
                racc[j] = fmaf(w1, (xa.y * iv) * na.y, racc[j]);
                racc[j] = fmaf(w2, (xa.z * iv) * na.z, racc[j]);
                racc[j] = fmaf(w3, (xa.w * iv) * na.w, racc[j]);
                racc[j] = fmaf(w4v, (xb.x * iv) * nb.x, racc[j]);
                racc[j] = fmaf(w5, (xb.y * iv) * nb.y, racc[j]);
                racc[j] = fmaf(w6, (xb.z * iv) * nb.z, racc[j]);
                racc[j] = fmaf(w7, (xb.w * iv) * nb.w, racc[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < T; j++) {
            float a = racc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
            if ((tid & 31) == 0) red[tid >> 5] = a;
            __syncthreads();
            if (tid < 32) {
                float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
                for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
                if (tid == 0) {
                    if (row < rank) parts[((size_t)j * streams + s) * rank + row] = v;
                    else inj_parts[((size_t)j * n_inj + (row - rank)) * streams + s] = v;
                }
            }
            __syncthreads();
        }
    }
}

// The shared switch below inherits the register footprint of its widest case.
// Separate short kernels also fold the two weight prefetches at compile time.
// Keep the original per-row FMA sequence, shuffle tree and output layout.
extern "C" __global__ void hc_diet_stage1_pair2_f32(
        const unsigned long long* planes, const float* nw, const float* inv_in,
        const unsigned short* wdown, const unsigned short* winj,
        const signed char* qdown, const float* sdown, float* parts, float* inj_parts) {
    hc_diet_stage1_mt_body<2>(planes, nw, inv_in, wdown, winj, qdown, sdown, parts, inj_parts, 2048, 256, 4, 4, 2);
}
extern "C" __global__ void hc_diet_stage1_pair3_f32(
        const unsigned long long* planes, const float* nw, const float* inv_in,
        const unsigned short* wdown, const unsigned short* winj,
        const signed char* qdown, const float* sdown, float* parts, float* inj_parts) {
    hc_diet_stage1_mt_body<3>(planes, nw, inv_in, wdown, winj, qdown, sdown, parts, inj_parts, 2048, 256, 4, 4, 2);
}
extern "C" __global__ void hc_diet_stage1_pair4_f32(
        const unsigned long long* planes, const float* nw, const float* inv_in,
        const unsigned short* wdown, const unsigned short* winj,
        const signed char* qdown, const float* sdown, float* parts, float* inj_parts) {
    hc_diet_stage1_mt_body<4>(planes, nw, inv_in, wdown, winj, qdown, sdown, parts, inj_parts, 2048, 256, 4, 4, 2);
}

// grid (ceil((rank+n_inj)/rows_pb), 1, streams), block 256. t <= 12.
extern "C" __global__ void hc_diet_stage1_mt_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in,
        const unsigned short* __restrict__ wdown, const unsigned short* __restrict__ winj,
        const signed char* __restrict__ qdown, const float* __restrict__ sdown,
        float* __restrict__ parts, float* __restrict__ inj_parts,
        int hidden, int rank, int streams, int n_inj, int rows_pb, int t) {
#define HC_S1(N) case N: hc_diet_stage1_mt_body<N>(planes, nw, inv_in, wdown, winj, qdown, sdown, parts, inj_parts, hidden, rank, streams, n_inj, rows_pb); break;
    switch (t) {
        HC_S1(1) HC_S1(2) HC_S1(3) HC_S1(4) HC_S1(5) HC_S1(6)
        HC_S1(7) HC_S1(8) HC_S1(9) HC_S1(10) HC_S1(11) HC_S1(12)
        default: break;
    }
#undef HC_S1
}

// Row-count template for stage3_mt: each up-weight uint4 loads ONCE and feeds all T token
// accumulators (registers), instead of a reload per token. Each accumulator keeps the
// lane-strided fma chain + shfl tree of the runtime-t form: bit-identical outputs.
template <int T, bool FUSE2 = false>
__device__ __forceinline__ void hc_diet_stage3_mt_body(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in, const unsigned short* __restrict__ wup,
        const signed char* __restrict__ qup, const float* __restrict__ sup,
        const float* __restrict__ low_act, float* __restrict__ mixed,
        int hidden, int rank, int streams, int dims_pb, float inv_streams,
        const float* __restrict__ parts = nullptr, const float* __restrict__ inj_parts = nullptr,
        float* __restrict__ inj_all = nullptr, int n_inj = 0) {
    extern __shared__ float sm[];
    float* gdots = sm + (size_t)T * rank;
    int tid = threadIdx.x;
    int d0 = blockIdx.x * dims_pb;
    if (FUSE2) {
        // hc_diet_stage2 folded in, its arithmetic verbatim (s-ascending sum, post-sum scale,
        // the same silu / 2*sigmoid forms): low_act rows land in smem, block 0 writes inj.
        for (int i = tid; i < T * rank; i += blockDim.x) {
            int tok = i / rank, idx = i - tok * rank;
            float acc = 0.0f;
            for (int s = 0; s < streams; s++) acc += parts[((size_t)tok * streams + s) * rank + idx];
            float g = acc * inv_streams;
            sm[i] = g / (1.0f + expf(-g));
        }
        if (blockIdx.x == 0) {
            for (int p = tid; p < n_inj * T; p += blockDim.x) {
                int j = p / T, tok = p - j * T;
                float acc = 0.0f;
                for (int s = 0; s < streams; s++)
                    acc += inj_parts[((size_t)tok * n_inj + j) * streams + s];
                float g = acc * inv_streams;
                inj_all[(size_t)j * T + tok] = 2.0f / (1.0f + expf(-g));
            }
        }
    } else {
        for (int i = tid; i < T * rank; i += blockDim.x) sm[i] = low_act[i];
    }
    __syncthreads();
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;
    int n_dots = dims_pb * streams;
    int n8 = rank >> 3;
    // Two (dim, stream) dots per warp step: both rows' weights load before either computes, so
    // each lane keeps two loads in flight. Every dot keeps its own lane-strided fma chain and
    // shfl tree in the original order: bit-identical to one dot per step.
    for (int k = warp; k < n_dots; k += 2 * n_warps) {
        int kk[2] = {k, k + n_warps};
        bool ok[2];
        size_t offs[2];
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            bool in = kk[r] < n_dots;
            int i = in ? kk[r] / streams : 0;
            int s = in ? kk[r] - i * streams : 0;
            int d = d0 + i;
            ok[r] = in && d < hidden;
            offs[r] = ok[r] ? ((size_t)s * hidden + d) * (size_t)rank : 0;
        }
        float acc[2][T];
        #pragma unroll
        for (int r = 0; r < 2; r++)
            #pragma unroll
            for (int j = 0; j < T; j++) acc[r][j] = 0.0f;
        for (int g = lane; g < n8; g += 32) {
            float wv[2][8];
            #pragma unroll
            for (int r = 0; r < 2; r++)
                if (ok[r]) hc_w8(wup + offs[r], qup, sup, offs[r], g, wv[r]);
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                if (!ok[r]) continue;
                #pragma unroll
                for (int j = 0; j < T; j++) {
                    const float4* xv = reinterpret_cast<const float4*>(sm + (size_t)j * rank + ((long)g << 3));
                    float4 xa = xv[0];
                    float4 xb = xv[1];
                    float a = acc[r][j];
                    a = fmaf(wv[r][0], xa.x, a);
                    a = fmaf(wv[r][1], xa.y, a);
                    a = fmaf(wv[r][2], xa.z, a);
                    a = fmaf(wv[r][3], xa.w, a);
                    a = fmaf(wv[r][4], xb.x, a);
                    a = fmaf(wv[r][5], xb.y, a);
                    a = fmaf(wv[r][6], xb.z, a);
                    a = fmaf(wv[r][7], xb.w, a);
                    acc[r][j] = a;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            if (!ok[r]) continue; // uniform across the warp: depends on k only
            #pragma unroll
            for (int j = 0; j < T; j++) {
                float a = acc[r][j];
                for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffff, a, o);
                if (lane == 0) gdots[(size_t)kk[r] * T + j] = a;
            }
        }
    }
    __syncthreads();
    // Epilogue spread over (dim, token) pairs: each output keeps its s-ascending chain.
    for (int p = tid; p < dims_pb * T; p += blockDim.x) {
        int i = p / T;
        int j = p - i * T;
        int d = d0 + i;
        if (d < hidden) {
            float acc = 0.0f;
            for (int s = 0; s < streams; s++) {
                float g = gdots[(size_t)(i * streams + s) * T + j];
                float sig = 1.0f / (1.0f + expf(-g));
                const float* x =
                    reinterpret_cast<const float*>(planes[s]) + (size_t)j * hidden;
                float normed =
                    x[d] * inv_in[(size_t)j * streams + s] * nw[(size_t)s * hidden + d];
                acc += sig * normed;
            }
            mixed[(size_t)j * hidden + d] = acc * inv_streams;
        }
    }
}

// hc_diet_stage2 + stage3_mt in one launch (t in 2..=12, rank % 8 == 0): bit-identical to the
// pair. grid (ceil(hidden/dims_pb), 1, 1), block 256, smem as stage3_mt.
extern "C" __global__ void hc_diet_stage23_mt_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in, const unsigned short* __restrict__ wup,
        const signed char* __restrict__ qup, const float* __restrict__ sup,
        const float* __restrict__ parts, const float* __restrict__ inj_parts,
        float* __restrict__ inj_all, float* __restrict__ mixed,
        int hidden, int rank, int streams, int dims_pb, int t, float inv_streams, int n_inj) {
    switch (t) {
#define HC_S23(N) case N: hc_diet_stage3_mt_body<N, true>(planes, nw, inv_in, wup, qup, sup, nullptr, mixed, hidden, rank, streams, dims_pb, inv_streams, parts, inj_parts, inj_all, n_inj); return;
        HC_S23(2) HC_S23(3) HC_S23(4) HC_S23(5) HC_S23(6) HC_S23(7)
        HC_S23(8) HC_S23(9) HC_S23(10) HC_S23(11) HC_S23(12)
#undef HC_S23
    }
}

// grid (ceil(hidden/dims_pb), 1, 1), block 256, smem (t*rank + dims_pb*streams*t) floats.
extern "C" __global__ void hc_diet_stage3_mt_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in, const unsigned short* __restrict__ wup,
        const signed char* __restrict__ qup, const float* __restrict__ sup,
        const float* __restrict__ low_act, float* __restrict__ mixed,
        int hidden, int rank, int streams, int dims_pb, int t, float inv_streams) {
    if ((rank & 7) == 0 && t >= 1 && t <= 12) {
        switch (t) {
#define HC_S3(N) case N: hc_diet_stage3_mt_body<N>(planes, nw, inv_in, wup, qup, sup, low_act, mixed, hidden, rank, streams, dims_pb, inv_streams); return;
            HC_S3(1) HC_S3(2) HC_S3(3) HC_S3(4) HC_S3(5) HC_S3(6)
            HC_S3(7) HC_S3(8) HC_S3(9) HC_S3(10) HC_S3(11) HC_S3(12)
#undef HC_S3
        }
    }
    if (qup) __trap(); // the int8 slab rides the templated rows only
    extern __shared__ float sm[]; // [t*rank] low_act rows, then [dims_pb*streams*t] dots
    float* gdots = sm + (size_t)t * rank;
    int tid = threadIdx.x;
    int d0 = blockIdx.x * dims_pb;
    for (int i = tid; i < t * rank; i += blockDim.x) sm[i] = low_act[i];
    __syncthreads();
    int warp = tid >> 5;
    int lane = tid & 31;
    int n_warps = blockDim.x >> 5;
    int n_dots = dims_pb * streams;
    bool vec8 = (rank & 7) == 0;
    for (int k = warp; k < n_dots; k += n_warps) {
        int i = k / streams;
        int s = k - i * streams;
        int d = d0 + i;
        if (d >= hidden) continue;
        const unsigned short* wrow = wup + ((size_t)s * hidden + d) * (size_t)rank;
        for (int j = 0; j < t; j++) {
            const float* la = sm + (size_t)j * rank;
            float acc = 0.0f;
            if (vec8) {
                const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
                int n8 = rank >> 3;
                for (int g = lane; g < n8; g += 32) {
                    uint4 pk = w4[g];
                    const float4* xv = reinterpret_cast<const float4*>(la + ((long)g << 3));
                    float4 xa = xv[0];
                    float4 xb = xv[1];
                    acc = fmaf(__uint_as_float(pk.x << 16), xa.x, acc);
                    acc = fmaf(__uint_as_float(pk.x & 0xffff0000u), xa.y, acc);
                    acc = fmaf(__uint_as_float(pk.y << 16), xa.z, acc);
                    acc = fmaf(__uint_as_float(pk.y & 0xffff0000u), xa.w, acc);
                    acc = fmaf(__uint_as_float(pk.z << 16), xb.x, acc);
                    acc = fmaf(__uint_as_float(pk.z & 0xffff0000u), xb.y, acc);
                    acc = fmaf(__uint_as_float(pk.w << 16), xb.z, acc);
                    acc = fmaf(__uint_as_float(pk.w & 0xffff0000u), xb.w, acc);
                }
            } else {
                for (int g = lane; g < rank; g += 32)
                    acc = fmaf(__uint_as_float((unsigned)wrow[g] << 16), la[g], acc);
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
            if (lane == 0) gdots[(size_t)k * t + j] = acc;
        }
    }
    __syncthreads();
    if (tid < dims_pb) {
        int d = d0 + tid;
        if (d < hidden) {
            for (int j = 0; j < t; j++) {
                float acc = 0.0f;
                for (int s = 0; s < streams; s++) {
                    float g = gdots[(size_t)(tid * streams + s) * t + j];
                    float sig = 1.0f / (1.0f + expf(-g));
                    const float* x =
                        reinterpret_cast<const float*>(planes[s]) + (size_t)j * hidden;
                    float normed =
                        x[d] * inv_in[(size_t)j * streams + s] * nw[(size_t)s * hidden + d];
                    acc += sig * normed;
                }
                mixed[(size_t)j * hidden + d] = acc * inv_streams;
            }
        }
    }
}

// ---- qwen4_exp fused gate+up+silu sel matvec (perf round 4, set_sel_gufuse seam) --------
// The MoE tail's gate launch + up launch + silu launch collapse into ONE: each warp
// computes 4 GATE rows and 4 UP rows at o0 (independent banks, shared f32 activation
// registers — activations stay f32 per the owner order retiring activation
// quantization) and writes act[slot, o] = silu(gate_o) * up_o. Per-row arithmetic is
// qmatvec_nvfp4_modelopt_sel_f32_v3 VERBATIM (same LUT extracts, same
// `acc += scale * group_dot` chaining, same p-partition, same shfl tree, same
// post-reduce macro multiply) and the epilogue matches silu_mul_f32's
// `g / (1 + expf(-g)) * up` element form — BIT-IDENTICAL to the three-launch chain it
// replaces (asserted by the sel kernel oracle's gufuse mode). Doubles the outstanding
// code loads per warp on top of the fusion. Geometry: in_f % 32 == 0 && ff % 4 == 0.
// grid (ff/4, n_sel), block 32.
__device__ __forceinline__ void q4e_gu_rows4(
        const unsigned char* codes, const unsigned char* scales, const float* e2m1,
        size_t bank_row_off, int o0, int in_f, const float* xrow, int pairs, int lane,
        float* acc /*[4]*/) {
    size_t row_codes = (size_t)in_f / 2;
    size_t row_scales = (size_t)in_f / 16;
    const uint4* c0 = reinterpret_cast<const uint4*>(codes + (bank_row_off + o0) * row_codes);
    const uint4* c1 = reinterpret_cast<const uint4*>(codes + (bank_row_off + o0 + 1) * row_codes);
    const uint4* c2 = reinterpret_cast<const uint4*>(codes + (bank_row_off + o0 + 2) * row_codes);
    const uint4* c3 = reinterpret_cast<const uint4*>(codes + (bank_row_off + o0 + 3) * row_codes);
    const unsigned short* s0 = reinterpret_cast<const unsigned short*>(
        scales + (bank_row_off + o0) * row_scales);
    const unsigned short* s1 = reinterpret_cast<const unsigned short*>(
        scales + (bank_row_off + o0 + 1) * row_scales);
    const unsigned short* s2 = reinterpret_cast<const unsigned short*>(
        scales + (bank_row_off + o0 + 2) * row_scales);
    const unsigned short* s3 = reinterpret_cast<const unsigned short*>(
        scales + (bank_row_off + o0 + 3) * row_scales);
    for (int p = lane; p < pairs; p += 32) {
        const float* xp = xrow + (size_t)p * 32;
        uint4 ca = c0[p];
        uint4 cb = c1[p];
        uint4 cc = c2[p];
        uint4 cd = c3[p];
        unsigned short sa = s0[p], sb = s1[p], sc = s2[p], sd = s3[p];
        float dA0 = q4e_dot8(e2m1, ca.x, xp) + q4e_dot8(e2m1, ca.y, xp + 8);
        float dA1 = q4e_dot8(e2m1, ca.z, xp + 16) + q4e_dot8(e2m1, ca.w, xp + 24);
        float dB0 = q4e_dot8(e2m1, cb.x, xp) + q4e_dot8(e2m1, cb.y, xp + 8);
        float dB1 = q4e_dot8(e2m1, cb.z, xp + 16) + q4e_dot8(e2m1, cb.w, xp + 24);
        float dC0 = q4e_dot8(e2m1, cc.x, xp) + q4e_dot8(e2m1, cc.y, xp + 8);
        float dC1 = q4e_dot8(e2m1, cc.z, xp + 16) + q4e_dot8(e2m1, cc.w, xp + 24);
        float dD0 = q4e_dot8(e2m1, cd.x, xp) + q4e_dot8(e2m1, cd.y, xp + 8);
        float dD1 = q4e_dot8(e2m1, cd.z, xp + 16) + q4e_dot8(e2m1, cd.w, xp + 24);
        acc[0] += q4e_ue4m3((unsigned char)(sa & 0xFF)) * dA0 + q4e_ue4m3((unsigned char)(sa >> 8)) * dA1;
        acc[1] += q4e_ue4m3((unsigned char)(sb & 0xFF)) * dB0 + q4e_ue4m3((unsigned char)(sb >> 8)) * dB1;
        acc[2] += q4e_ue4m3((unsigned char)(sc & 0xFF)) * dC0 + q4e_ue4m3((unsigned char)(sc >> 8)) * dC1;
        acc[3] += q4e_ue4m3((unsigned char)(sd & 0xFF)) * dD0 + q4e_ue4m3((unsigned char)(sd >> 8)) * dD1;
    }
}

// tok_map (mtp-spec verify): a nonzero pointer maps slot -> token, and the slot's
// activation row becomes x + tok_map[slot]*x_tstride — ONE launch covers every verify
// column's routed experts (per-slot row program unchanged => bit-identical to the
// per-token launches it replaces; the weight banks are read once per selected slot
// either way — the launch count is what drops).
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_gu_silu_f32(
        const unsigned char* __restrict__ gcodes, const unsigned char* __restrict__ gscales,
        const float* __restrict__ gmacros,
        const unsigned char* __restrict__ ucodes, const unsigned char* __restrict__ uscales,
        const float* __restrict__ umacros,
        const int* __restrict__ sel, unsigned long long pack, int max_sel,
        const float* __restrict__ x, float* __restrict__ act, int in_f, int ff,
        unsigned long long tok_map, long x_tstride) {
    const float e2m1[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
                            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    int slot = blockIdx.y;
    int e;
    if (pack != 0) {
        const int* meta = reinterpret_cast<const int*>((size_t)pack);
        if (slot >= meta[2 * max_sel]) return; // live count (count-gated TP2 twin)
        e = meta[slot];
    } else {
        e = sel[slot];
    }
    // Warp-packed blocks (see the v3 note): each warp owns 4 rows, block 32 reduces to
    // the original one-warp form — per-row programs unchanged, bit-identical.
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int o0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    if (o0 >= ff) return;
    int pairs = in_f / 32;
    size_t bank_row = (size_t)e * ff;
    const float* xrow = x;
    if (tok_map != 0) {
        const int* tm = reinterpret_cast<const int*>((size_t)tok_map);
        xrow = x + (long)tm[slot] * x_tstride;
    }
    float gacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float uacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    q4e_gu_rows4(gcodes, gscales, e2m1, bank_row, o0, in_f, xrow, pairs, lane, gacc);
    q4e_gu_rows4(ucodes, uscales, e2m1, bank_row, o0, in_f, xrow, pairs, lane, uacc);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            gacc[r] += __shfl_down_sync(0xffffffff, gacc[r], off);
            uacc[r] += __shfl_down_sync(0xffffffff, uacc[r], off);
        }
    }
    if (lane == 0) {
        float gm = gmacros[e];
        float um = umacros[e];
        #pragma unroll
        for (int r = 0; r < 4; r++) {
            float g = gacc[r] * gm;
            float u = uacc[r] * um;
            act[(size_t)slot * ff + o0 + r] = g / (1.0f + expf(-g)) * u;
        }
    }
}

// ===================================================================== //
//  qwen4_exp sel matvec: SUB-WARP pair groups (downsel lane, mtp14)     //
// ===================================================================== //
// THE DEFECT. v3/gufuse partition the pair loop over all 32 lanes —
// `for (p = lane; p < pairs; p += 32)` with `pairs = in_f/32` — and then reduce with a
// full 5-step shfl tree. At this artifact's geometry that partition does not fill a warp:
//
//   down  (in_f = expert ff = 640):   pairs = 20  -> lanes 20-31 hold NO pair for the
//                                     whole kernel (62.5% lane occupancy), and each
//                                     active lane runs exactly ONE loop iteration.
//   gate+up (in_f = hidden = 2560):   pairs = 80  -> ceil(80/32) = 3 warp iterations for
//                                     80 lane-iterations of work (83.3% occupancy: a
//                                     3-vs-2 tail).
//
// KNEE:q4e-sel-slots-not-bytes measured the consequence: the section scales with SLOT
// COUNT (10 -> 60 slots costs 4.13x at fixed bytes) and barely at all with weight traffic
// (a 6x distinct-byte cut buys 1.101x), i.e. it is per-slot-work bound, and per-slot work
// is what an idle lane wastes.
//
// THE SHAPE. The pair loop becomes a SUB-WARP of `g` lanes. The warp carries `32/g`
// groups; group `gi` owns `ROWS` consecutive output rows starting at
// `o0 + gi*ROWS`; lane `s = lane & (g-1)` walks `p = s, s+g, s+2g, ...`; the reduce is
// log2(g) `shfl_down` steps INSIDE the group and the group's lane `s == 0` writes. Rows
// per warp is therefore `(32/g) * ROWS` and the launcher tiles `out_f` by it.
//
// `g == 32` with `ROWS == 4` is the v3 / gufuse program EXACTLY — same per-lane pair set
// (`p = lane; p += 32`), same 5-step tree (`off = 16 -> 1`), same write lane, same
// per-row expression tree. That arm is BYTE-COMPARED to the shipped kernels in
// `gate_nvfp4_sel_matvec`, which is what makes this kernel a strict generalization and
// the seam a safe rollback.
//
// Every other `g` changes the ORDER the pairs are summed in (a lane now chains several
// pairs into its accumulator, and the tree is shallower), so it is an ACCUMULATION-CLASS
// change like v3 was against v2 — gated against the host decoder chain on tolerance, not
// against v3 on bits.
//
// `g` must be a power of two in [1, 32]; the launcher enforces that and the exact tiling.
// A group whose rows fall past `out_f` still runs the reduce with zeroed accumulators
// rather than returning early: groups inside ONE warp have different `o0`, so an early
// return would leave `__shfl_down_sync(0xffffffff, ...)` with an incomplete mask.

// Accumulate `ROWS` consecutive rows of ONE bank into `acc[]`, pairs strided by `g` from
// `s`. `q4e_gu_rows4`'s body VERBATIM per row (same LUT extracts, same
// `acc += scale*group_dot` chaining) — only the p-partition moved.
template <int ROWS>
__device__ __forceinline__ void q4e_sel_rows_g(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
        const float* e2m1, size_t bank_row_off, int o0, int in_f,
        const float* __restrict__ xrow, int pairs, int s, int g, float* acc /*[ROWS]*/) {
    size_t row_codes = (size_t)in_f / 2;
    size_t row_scales = (size_t)in_f / 16;
    const uint4* c[ROWS];
    const unsigned short* sc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; r++) {
        c[r] = reinterpret_cast<const uint4*>(codes + (bank_row_off + o0 + r) * row_codes);
        // row_scales is even (in_f % 32 == 0), so every scale row starts u16-aligned: one
        // 2-byte load fetches both group scales of a uint4's worth of codes.
        sc[r] = reinterpret_cast<const unsigned short*>(
            scales + (bank_row_off + o0 + r) * row_scales);
    }
    for (int p = s; p < pairs; p += g) {
        const float* xp = xrow + (size_t)p * 32;
        uint4 cw[ROWS];
        unsigned short sw[ROWS];
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            cw[r] = c[r][p];
            sw[r] = sc[r][p];
        }
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            float d0 = q4e_dot8(e2m1, cw[r].x, xp) + q4e_dot8(e2m1, cw[r].y, xp + 8);
            float d1 = q4e_dot8(e2m1, cw[r].z, xp + 16) + q4e_dot8(e2m1, cw[r].w, xp + 24);
            acc[r] = __fadd_rn(acc[r], __fmaf_rn(q4e_ue4m3((unsigned char)(sw[r] >> 8)), d1, __fmul_rn(q4e_ue4m3((unsigned char)(sw[r] & 0xFF)), d0)));
        }
    }
}

// Sub-warp reduce: log2(g) shfl_down steps. Lanes at `s >= g/2` read across the group
// boundary and their results are discarded (only `s == 0` is read), which is the standard
// butterfly-down: at every step the lanes that still matter read in-group partials.
template <int ROWS>
__device__ __forceinline__ void q4e_sel_reduce_g(float* acc /*[ROWS]*/, int g) {
    for (int off = g >> 1; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            acc[r] += __shfl_down_sync(0xffffffff, acc[r], off);
        }
    }
}

template <int ROWS>
__device__ __forceinline__ void q4e_sel_g_body(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
        const float* __restrict__ macros, const int* __restrict__ sel,
        const float* __restrict__ x, float* __restrict__ y,
        int in_f, int out_f, long x_stride, int g) {
    // The FP4 decode table in SHARED memory, filled once per block: a per-thread array indexed by
    // code nibbles lives in local memory (eight local loads per code word). Same values, so the
    // products and sums are bit-identical to the per-thread table.
    __shared__ float e2m1[16];
    if (threadIdx.x < 16) {
        const float t16[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        e2m1[threadIdx.x] = t16[threadIdx.x];
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int s = lane & (g - 1);
    int gi = lane >> (__ffs(g) - 1);
    int rows_per_warp = (32 / g) * ROWS;
    int o0 = (blockIdx.x * (int)(blockDim.x >> 5) + warp) * rows_per_warp + gi * ROWS;
    int slot = blockIdx.y;
    int e = sel[slot];
    const float* xrow = x + (size_t)slot * (size_t)x_stride;
    int pairs = in_f / 32;
    float acc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; r++) acc[r] = 0.0f;
    bool live = (o0 + ROWS <= out_f);
    if (live) {
        q4e_sel_rows_g<ROWS>(codes, scales, e2m1, (size_t)e * out_f, o0, in_f, xrow, pairs,
                             s, g, acc);
    }
    q4e_sel_reduce_g<ROWS>(acc, g);
    if (live && s == 0) {
        float m = macros[e];
        #pragma unroll
        for (int r = 0; r < ROWS; r++) y[(size_t)slot * out_f + o0 + r] = acc[r] * m;
    }
}

// grid (out_f / rows_per_warp, n_sel), block 32*warps. `g` power of two in [1,32];
// `rows` in {1,2,4}. (g=32, rows=4) is qmatvec_nvfp4_modelopt_sel_f32_v3 verbatim.
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_g_f32(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
        const float* __restrict__ macros, const int* __restrict__ sel,
        const float* __restrict__ x, float* __restrict__ y,
        int in_f, int out_f, long x_stride, int g, int rows) {
    // Grid-uniform branch (no divergence): the launcher picks one (g, rows) per launch.
    if (rows == 4) {
        q4e_sel_g_body<4>(codes, scales, macros, sel, x, y, in_f, out_f, x_stride, g);
    } else if (rows == 2) {
        q4e_sel_g_body<2>(codes, scales, macros, sel, x, y, in_f, out_f, x_stride, g);
    } else {
        q4e_sel_g_body<1>(codes, scales, macros, sel, x, y, in_f, out_f, x_stride, g);
    }
}

template <int ROWS>
__device__ __forceinline__ void q4e_gu_g_body(
        const unsigned char* __restrict__ gcodes, const unsigned char* __restrict__ gscales,
        const float* __restrict__ gmacros,
        const unsigned char* __restrict__ ucodes, const unsigned char* __restrict__ uscales,
        const float* __restrict__ umacros,
        const int* __restrict__ sel, unsigned long long pack, int max_sel,
        const float* __restrict__ x, float* __restrict__ act, int in_f, int ff,
        unsigned long long tok_map, long x_tstride, int g) {

    int slot = blockIdx.y;
    int e;
    if (pack != 0) {
        const int* meta = reinterpret_cast<const int*>((size_t)pack);
        if (slot >= meta[2 * max_sel]) return; // live count (count-gated TP2 twin)
        e = meta[slot];
    } else {
        e = sel[slot];
    }
    // The FP4 decode table in SHARED memory, filled once per block: a per-thread array indexed by
    // code nibbles lives in local memory (eight local loads per code word). Same values, so the
    // products and sums are bit-identical to the per-thread table.
    __shared__ float e2m1[16];
    if (threadIdx.x < 16) {
        const float t16[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        e2m1[threadIdx.x] = t16[threadIdx.x];
    }
    __syncthreads();
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int s = lane & (g - 1);
    int gi = lane >> (__ffs(g) - 1);
    int rows_per_warp = (32 / g) * ROWS;
    int o0 = (blockIdx.x * (int)(blockDim.x >> 5) + warp) * rows_per_warp + gi * ROWS;
    int pairs = in_f / 32;
    size_t bank_row = (size_t)e * ff;
    const float* xrow = x;
    if (tok_map != 0) {
        const int* tm = reinterpret_cast<const int*>((size_t)tok_map);
        xrow = x + (long)tm[slot] * x_tstride;
    }
    float gacc[ROWS];
    float uacc[ROWS];
    #pragma unroll
    for (int r = 0; r < ROWS; r++) { gacc[r] = 0.0f; uacc[r] = 0.0f; }
    bool live = (o0 + ROWS <= ff);
    if (live) {
        q4e_sel_rows_g<ROWS>(gcodes, gscales, e2m1, bank_row, o0, in_f, xrow, pairs, s, g,
                             gacc);
        q4e_sel_rows_g<ROWS>(ucodes, uscales, e2m1, bank_row, o0, in_f, xrow, pairs, s, g,
                             uacc);
    }
    // Interleaving gate/up inside the tree is free for bit-identity: each accumulator's
    // own addition sequence is what fixes its bits, and that sequence is unchanged.
    for (int off = g >> 1; off > 0; off >>= 1) {
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            gacc[r] += __shfl_down_sync(0xffffffff, gacc[r], off);
            uacc[r] += __shfl_down_sync(0xffffffff, uacc[r], off);
        }
    }
    if (live && s == 0) {
        float gm = gmacros[e];
        float um = umacros[e];
        #pragma unroll
        for (int r = 0; r < ROWS; r++) {
            float gv = gacc[r] * gm;
            float uv = uacc[r] * um;
            act[(size_t)slot * ff + o0 + r] = gv / (1.0f + expf(-gv)) * uv;
        }
    }
}

// grid (ff / rows_per_warp, n_sel), block 32*warps. (g=32, rows=4) is
// qmatvec_nvfp4_modelopt_sel_gu_silu_f32 verbatim, pack and tok_map modes included.
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_gu_silu_g_f32(
        const unsigned char* __restrict__ gcodes, const unsigned char* __restrict__ gscales,
        const float* __restrict__ gmacros,
        const unsigned char* __restrict__ ucodes, const unsigned char* __restrict__ uscales,
        const float* __restrict__ umacros,
        const int* __restrict__ sel, unsigned long long pack, int max_sel,
        const float* __restrict__ x, float* __restrict__ act, int in_f, int ff,
        unsigned long long tok_map, long x_tstride, int g, int rows) {
    if (rows == 4) {
        q4e_gu_g_body<4>(gcodes, gscales, gmacros, ucodes, uscales, umacros, sel, pack,
                         max_sel, x, act, in_f, ff, tok_map, x_tstride, g);
    } else if (rows == 2) {
        q4e_gu_g_body<2>(gcodes, gscales, gmacros, ucodes, uscales, umacros, sel, pack,
                         max_sel, x, act, in_f, ff, tok_map, x_tstride, g);
    } else {
        q4e_gu_g_body<1>(gcodes, gscales, gmacros, ucodes, uscales, umacros, sel, pack,
                         max_sel, x, act, in_f, ff, tok_map, x_tstride, g);
    }
}

// ===================================================================== //
//  qwen4_exp quantized QSA KV cache (kvq lane, 2026-08-31)              //
// ===================================================================== //
// Owner default K=q8_0 / V=q5_1 — asymmetric because K feeds the score dots + rope
// (symmetric 8-bit keeps dot precision) while V errors average under the attention
// weighting (affine 5-bit suffices). Formats are HARDCODED here (not the flash fatbin's
// KFMT/VFMT macro matrix): the qwen4_exp KV default is a per-family owner decision. The
// quantize warp programs are
// flash_attn.cu's validated baseline appenders VERBATIM (quant_K_block / quant_V_block
// #else arms), so the cache byte layout matches that lane's oracle history; layout
// reference also cross-checked against llama.cpp mainline's quantized QSA-KV path
// (src/models/qwen4exp.cpp) — same q8_0 34B / q5_1 24B blocks, token-major rows.
// Dequant helpers use EXPLICIT IEEE intrinsics (the qsa_index_score 1-ULP FMA lesson):
// both the row-dequant kernel and the in-attention reads must produce the same bits.

static __device__ __forceinline__ float q4e_warp_amax(float v) {
    v = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
static __device__ __forceinline__ float q4e_warp_min(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
static __device__ __forceinline__ float q4e_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// q8_0 block: { fp16 d; int8 qs[32] } = 34 B / 32 elems. Whole warp participates;
// `x` is this lane's element (caller zero-pads past the row width).
// ONE deliberate divergence from the flash program: a subnormal-amax block makes
// 1/d overflow to +inf, where device lrintf(inf) is UNDEFINED while the host twin
// saturates — the `isfinite` guard zeroes the block on BOTH sides instead, making the
// host/device quantize contract TOTAL (these caches never interop with flash caches,
// and a subnormal-amax K/raw-key row is numerically dead anyway).
static __device__ __forceinline__ void q4e_quant_q8_block(float x, int lane, uint8_t* __restrict__ blk) {
    float amax = q4e_warp_amax(x);
    float d = amax / 127.0f;
    float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    if (!isfinite(id)) id = 0.0f;
    int q = (int)lrintf(x * id);
    q = max(-127, min(127, q));
    if (lane == 0) *(half*)blk = __float2half(d);
    ((int8_t*)(blk + 2))[lane] = (int8_t)q;
}

// q5_1 block: { fp16 d; fp16 m; u32 qh; u8 qs[16] } = 24 B / 32 elems. Same subnormal
// guard as the q8 arm.
static __device__ __forceinline__ void q4e_quant_q5_block(float x, int lane, uint8_t* __restrict__ blk) {
    float mn = q4e_warp_min(x);
    float mx = q4e_warp_max(x);
    float d = (mx - mn) / 31.0f;
    float id = (d != 0.0f) ? 1.0f / d : 0.0f;
    if (!isfinite(id)) id = 0.0f;
    int q5 = (int)lrintf((x - mn) * id);
    q5 = max(0, min(31, q5));
    uint32_t qh = __ballot_sync(0xffffffffu, (q5 >> 4) & 1);
    if (lane == 0) {
        *(half*)blk        = __float2half(d);
        *(half*)(blk + 2)  = __float2half(mn);
        *(uint32_t*)(blk + 4) = qh;
    }
    uint8_t* qs = blk + 8;
    int nib = q5 & 0x0F;
    int partner_nib = __shfl_sync(0xffffffffu, nib, lane + 16) & 0x0F;
    if (lane < 16) qs[lane] = (uint8_t)(nib | (partner_nib << 4));
}

// Element dequant, EXPLICIT intrinsics (shared by the row-dequant kernel and the
// block-list attention reads — one helper so both consumers produce identical bits).
static __device__ __forceinline__ float q4e_deq_q8(const uint8_t* __restrict__ row, int e) {
    const uint8_t* blk = row + (size_t)(e >> 5) * 34;
    const float d = __half2float(*(const half*)blk);
    return __fmul_rn(d, (float)((const int8_t*)(blk + 2))[e & 31]);
}
static __device__ __forceinline__ float q4e_deq_q5(const uint8_t* __restrict__ row, int e) {
    const uint8_t* blk = row + (size_t)(e >> 5) * 24;
    const float d = __half2float(*(const half*)blk);
    const float m = __half2float(*(const half*)(blk + 2));
    const uint32_t qh = *(const uint32_t*)(blk + 4);
    const uint8_t* qs = blk + 8;
    const int lane = e & 31;
    const int lo = (lane < 16) ? (qs[lane] & 0x0F) : (qs[lane - 16] >> 4);
    const int q5 = lo | (int)(((qh >> lane) & 1u) << 4);
    return __fmaf_rn(d, (float)q5, m);
}

// Append-quantize T token rows of post-RoPE K (q8_0) and V (q5_1) into the resident
// byte caches at slots [t0, t0+T). grid = (max_blocks, T), block = (32,1,1); one warp
// per 32-elem block, zero-pad past the row width (the flash rows-appender program).
extern "C" __global__ void q4e_kv_append_q8q5_rows(
        const float* __restrict__ k_rows,  // [T, kv_dim_k] token-major
        const float* __restrict__ v_rows,  // [T, kv_dim_v]
        uint8_t* __restrict__ K, uint8_t* __restrict__ V,
        int t0, int kv_dim_k, int kv_dim_v,
        long k_tok_bytes, long v_tok_bytes) {
    const int b = blockIdx.x;
    const int tt = blockIdx.y;
    const int lane = threadIdx.x;
    const int eidx = b * 32 + lane;
    const int t = t0 + tt;
    if (b * 32 < kv_dim_k) {
        float x = (eidx < kv_dim_k) ? k_rows[(size_t)tt * kv_dim_k + eidx] : 0.0f;
        q4e_quant_q8_block(x, lane, K + (size_t)t * k_tok_bytes + (size_t)b * 34);
    }
    if (b * 32 < kv_dim_v) {
        float x = (eidx < kv_dim_v) ? v_rows[(size_t)tt * kv_dim_v + eidx] : 0.0f;
        q4e_quant_q5_block(x, lane, V + (size_t)t * v_tok_bytes + (size_t)b * 24);
    }
}

// kvv8 twin: V rows quantized q8_0 (34-byte blocks, the K quantizer) instead of q5_1.
extern "C" __global__ void q4e_kv_append_q8q8_rows(
        const float* __restrict__ k_rows,  // [T, kv_dim_k] token-major
        const float* __restrict__ v_rows,  // [T, kv_dim_v]
        uint8_t* __restrict__ K, uint8_t* __restrict__ V,
        int t0, int kv_dim_k, int kv_dim_v,
        long k_tok_bytes, long v_tok_bytes) {
    const int b = blockIdx.x;
    const int tt = blockIdx.y;
    const int lane = threadIdx.x;
    const int eidx = b * 32 + lane;
    const int t = t0 + tt;
    if (b * 32 < kv_dim_k) {
        float x = (eidx < kv_dim_k) ? k_rows[(size_t)tt * kv_dim_k + eidx] : 0.0f;
        q4e_quant_q8_block(x, lane, K + (size_t)t * k_tok_bytes + (size_t)b * 34);
    }
    if (b * 32 < kv_dim_v) {
        float x = (eidx < kv_dim_v) ? v_rows[(size_t)tt * kv_dim_v + eidx] : 0.0f;
        q4e_quant_q8_block(x, lane, V + (size_t)t * v_tok_bytes + (size_t)b * 34);
    }
}

// Dequant cache rows [r0, r0+rows) into f32 buffers (buffer row i = cache row r0+i).
// The exactness seam for gates and the TP2 migration path; grid = (max_blocks, rows).
extern "C" __global__ void q4e_kv_dequant_rows(
        const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ k_out, float* __restrict__ v_out,
        int r0, int kv_dim_k, int kv_dim_v,
        long k_tok_bytes, long v_tok_bytes) {
    const int b = blockIdx.x;
    const int rr = blockIdx.y;
    const int lane = threadIdx.x;
    const int eidx = b * 32 + lane;
    const int r = r0 + rr;
    if (eidx < kv_dim_k)
        k_out[(size_t)rr * kv_dim_k + eidx] = q4e_deq_q8(K + (size_t)r * k_tok_bytes, eidx);
    if (eidx < kv_dim_v)
        v_out[(size_t)rr * kv_dim_v + eidx] = q4e_deq_q5(V + (size_t)r * v_tok_bytes, eidx);
}

// kvv8 twin of q4e_kv_dequant_rows: V rows decoded as q8_0.
extern "C" __global__ void q4e_kv_dequant_rows_q8q8(
        const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ k_out, float* __restrict__ v_out,
        int r0, int kv_dim_k, int kv_dim_v,
        long k_tok_bytes, long v_tok_bytes) {
    const int b = blockIdx.x;
    const int rr = blockIdx.y;
    const int lane = threadIdx.x;
    const int eidx = b * 32 + lane;
    const int r = r0 + rr;
    if (eidx < kv_dim_k)
        k_out[(size_t)rr * kv_dim_k + eidx] = q4e_deq_q8(K + (size_t)r * k_tok_bytes, eidx);
    if (eidx < kv_dim_v)
        v_out[(size_t)rr * kv_dim_v + eidx] = q4e_deq_q8(V + (size_t)r * v_tok_bytes, eidx);
}

// bf16 twin of q4e_kv_dequant_rows_q8q8 for the masked prefill attention: the same f32 decode
// then __float2bfloat16 — the exact value f32_to_bf16_bulk produces from the f32 rows, without
// the [t_kv, kv_dim] f32 intermediates (~1 GB at a 123k fill). Outputs are u16 bf16 bits.
extern "C" __global__ void q4e_kv_dequant_rows_q8q8_bf16(
        const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        unsigned short* __restrict__ k_out, unsigned short* __restrict__ v_out,
        int r0, int kv_dim_k, int kv_dim_v,
        long k_tok_bytes, long v_tok_bytes) {
    const int b = blockIdx.x;
    const int rr = blockIdx.y;
    const int lane = threadIdx.x;
    const int eidx = b * 32 + lane;
    const int r = r0 + rr;
    if (eidx < kv_dim_k) {
        __nv_bfloat16 h = __float2bfloat16(q4e_deq_q8(K + (size_t)r * k_tok_bytes, eidx));
        k_out[(size_t)rr * kv_dim_k + eidx] = *reinterpret_cast<unsigned short*>(&h);
    }
    if (eidx < kv_dim_v) {
        __nv_bfloat16 h = __float2bfloat16(q4e_deq_q8(V + (size_t)r * v_tok_bytes, eidx));
        v_out[(size_t)rr * kv_dim_v + eidx] = *reinterpret_cast<unsigned short*>(&h);
    }
}

// Block-list QSA attention over the QUANTIZED cache: sdpa_blocklist_f32's program with
// the K/V row reads dequanted in place (q4e_deq_q8 / q4e_deq_q5 — the same helpers as
// the row-dequant kernel, so this kernel is gated BIT-IDENTICAL to the composition
// "q4e_kv_dequant_rows then sdpa_blocklist_f32"). Same phases: per-position dots
// (parallel over selected entries), single-thread max/exp/normalize in selection order,
// per-dim weighted V over selected entries ascending; smem scales with the bounded
// selection, never with T_kv.
extern "C" __global__ void q4e_sdpa_blocklist_q8q5(
        const float* __restrict__ Q,
        const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ O,
        const int* __restrict__ pos_list, const int* __restrict__ row_meta,
        int head_dim, int n_head, int n_head_kv, int T, int max_count, float scale,
        long k_tok_bytes, long v_tok_bytes) {
    int head = blockIdx.x;
    int qt = blockIdx.y;
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);
    int tid = threadIdx.x;
    extern __shared__ float smem_raw[];
    int* spos = (int*)smem_raw;            // [max_count]
    float* scores = smem_raw + max_count;  // [max_count]

    int off = row_meta[2 * qt];
    int count = row_meta[2 * qt + 1];
    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;

    for (int i = tid; i < count; i += blockDim.x) {
        int t = pos_list[off + i];
        spos[i] = t;
        const uint8_t* krow = K + (size_t)t * k_tok_bytes;
        const int e0 = kv_head * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * q4e_deq_q8(krow, e0 + d);
        scores[i] = acc * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -1e30f;
        for (int i = 0; i < count; i++) mx = fmaxf(mx, scores[i]);
        float sum = 0.0f;
        for (int i = 0; i < count; i++) { float e = expf(scores[i] - mx); scores[i] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int i = 0; i < count; i++) scores[i] *= inv;
    }
    __syncthreads();
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        const int e = kv_head * head_dim + d;
        float acc = 0.0f;
        for (int i = 0; i < count; i++)
            acc += scores[i] * q4e_deq_q5(V + (size_t)spos[i] * v_tok_bytes, e);
        o[d] = acc;
    }
}

// kvv8 twin of q4e_sdpa_blocklist_q8q5: V rows q8_0; gated BIT-IDENTICAL to
// "q4e_kv_dequant_rows_q8q8 then sdpa_blocklist_f32" (gate_sdpa_fd).
extern "C" __global__ void q4e_sdpa_blocklist_q8q8(
        const float* __restrict__ Q,
        const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ O,
        const int* __restrict__ pos_list, const int* __restrict__ row_meta,
        int head_dim, int n_head, int n_head_kv, int T, int max_count, float scale,
        long k_tok_bytes, long v_tok_bytes) {
    int head = blockIdx.x;
    int qt = blockIdx.y;
    if (head >= n_head || qt >= T) return;
    int kv_head = head / (n_head / n_head_kv);
    int tid = threadIdx.x;
    extern __shared__ float smem_raw[];
    int* spos = (int*)smem_raw;            // [max_count]
    float* scores = smem_raw + max_count;  // [max_count]

    int off = row_meta[2 * qt];
    int count = row_meta[2 * qt + 1];
    const float* q = Q + ((size_t)qt * n_head + head) * head_dim;

    for (int i = tid; i < count; i += blockDim.x) {
        int t = pos_list[off + i];
        spos[i] = t;
        const uint8_t* krow = K + (size_t)t * k_tok_bytes;
        const int e0 = kv_head * head_dim;
        float acc = 0.0f;
        for (int d = 0; d < head_dim; d++) acc += q[d] * q4e_deq_q8(krow, e0 + d);
        scores[i] = acc * scale;
    }
    __syncthreads();
    if (tid == 0) {
        float mx = -1e30f;
        for (int i = 0; i < count; i++) mx = fmaxf(mx, scores[i]);
        float sum = 0.0f;
        for (int i = 0; i < count; i++) { float e = expf(scores[i] - mx); scores[i] = e; sum += e; }
        float inv = 1.0f / sum;
        for (int i = 0; i < count; i++) scores[i] *= inv;
    }
    __syncthreads();
    float* o = O + ((size_t)qt * n_head + head) * head_dim;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        const int e = kv_head * head_dim + d;
        float acc = 0.0f;
        for (int i = 0; i < count; i++)
            acc += scores[i] * q4e_deq_q8(V + (size_t)spos[i] * v_tok_bytes, e);
        o[d] = acc;
    }
}

// ---- qwen4_exp fdec seam: split-K ("flash-decoding") block-list attention for few query rows ----
// q4e_sdpa_blocklist_q8q5 / sdpa_blocklist_f32 run one block per (q head, row): at decode that is
// 16 blocks on the whole GPU, each with per-thread serial dots, a single-thread softmax and a serial
// weighted V, and the 8 q heads of a GQA group each re-read the same K/V rows (~1.1 ms per QSA layer
// at a 2,048-entry selection on the RTX 5090 Laptop). Here a block owns (kv head, row, 64-entry
// split): the group's q rows sit in smem, one warp per selected entry computes all G <= 8 dots from
// one K read (lanes over head_dim), one warp per head does that split's max/exp/sum, and each thread
// owns one output dim for all G heads; q4e_sdpa_fd_combine merges the splits (max-rescaled).
// QUANT reads the q8_0 K / q5_1 V caches with the q4e_deq_q8/q5 element decoders; the f32 and
// quantized instantiations share every arithmetic step, so on dequantized rows they are
// BIT-IDENTICAL (gate_sdpa_fd). Against the single-block kernels: f32 reassociation class.
#define Q4E_FD_CH 16
template <bool QUANT>
static __device__ __forceinline__ float q4e_fd_k(const void* __restrict__ K, int t, int kvh, int d,
                                                 int hd, int nkv, long ktb) {
    if (QUANT) return q4e_deq_q8((const uint8_t*)K + (size_t)t * ktb, kvh * hd + d);
    return ((const float*)K)[((size_t)t * nkv + kvh) * hd + d];
}
template <bool QUANT, bool V8>
static __device__ __forceinline__ float q4e_fd_v(const void* __restrict__ V, int t, int kvh, int d,
                                                 int hd, int nkv, long vtb) {
    if (QUANT && V8) return q4e_deq_q8((const uint8_t*)V + (size_t)t * vtb, kvh * hd + d);
    if (QUANT) return q4e_deq_q5((const uint8_t*)V + (size_t)t * vtb, kvh * hd + d);
    return ((const float*)V)[((size_t)t * nkv + kvh) * hd + d];
}
template <bool QUANT, bool V8>
static __device__ void q4e_sdpa_fd_partial_body(
        const float* __restrict__ Q, const void* __restrict__ K, const void* __restrict__ V,
        float* __restrict__ Op, float* __restrict__ Mp, float* __restrict__ Lp,
        const int* __restrict__ pos_list, const int* __restrict__ row_meta,
        int hd, int nh, int nkv, int T, int ns, float scale, long ktb, long vtb) {
    __shared__ float sq[8][256];
    __shared__ float sc[8][Q4E_FD_CH];
    __shared__ int spos[Q4E_FD_CH];
    __shared__ float sm[8], sl[8];
    const int kvh = blockIdx.x, qt = blockIdx.y, s = blockIdx.z;
    if (qt >= T) return;
    const int G = nh / nkv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int off = row_meta[2 * qt], count = row_meta[2 * qt + 1];
    const int i0 = s * Q4E_FD_CH;
    const int n = max(0, min(Q4E_FD_CH, count - i0));
    for (int idx = threadIdx.x; idx < G * hd; idx += blockDim.x) {
        const int g = idx / hd, d = idx - g * hd;
        sq[g][d] = Q[((size_t)qt * nh + kvh * G + g) * hd + d];
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) spos[i] = pos_list[off + i0 + i];
    __syncthreads();
    for (int i = warp; i < n; i += nw) {
        const int t = spos[i];
        float acc[8];
#pragma unroll
        for (int g = 0; g < 8; g++) acc[g] = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            const float kd = q4e_fd_k<QUANT>(K, t, kvh, d, hd, nkv, ktb);
#pragma unroll
            for (int g = 0; g < 8; g++)
                if (g < G) acc[g] = fmaf(sq[g][d], kd, acc[g]);
        }
#pragma unroll
        for (int g = 0; g < 8; g++) {
            float a = acc[g];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && g < G) sc[g][i] = __fmul_rn(a, scale);
        }
    }
    __syncthreads();
    if (warp < G) {
        float m = -INFINITY;
        for (int i = lane; i < n; i += 32) m = fmaxf(m, sc[warp][i]);
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float l = 0.0f;
        for (int i = lane; i < n; i += 32) {
            const float p = expf(sc[warp][i] - m);
            sc[warp][i] = p;
            l += p;
        }
        for (int o = 16; o > 0; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (lane == 0) { sm[warp] = m; sl[warp] = l; }
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float o[8];
#pragma unroll
        for (int g = 0; g < 8; g++) o[g] = 0.0f;
        for (int i = 0; i < n; i++) {
            const float vd = q4e_fd_v<QUANT, V8>(V, spos[i], kvh, d, hd, nkv, vtb);
#pragma unroll
            for (int g = 0; g < 8; g++)
                if (g < G) o[g] = fmaf(sc[g][i], vd, o[g]);
        }
#pragma unroll
        for (int g = 0; g < 8; g++)
            if (g < G) Op[(((size_t)qt * nh + kvh * G + g) * ns + s) * hd + d] = o[g];
    }
    if ((int)threadIdx.x < G) {
        const size_t r = ((size_t)qt * nh + kvh * G + threadIdx.x) * ns + s;
        Mp[r] = n > 0 ? sm[threadIdx.x] : -INFINITY;
        Lp[r] = n > 0 ? sl[threadIdx.x] : 0.0f;
    }
}
extern "C" __global__ void __launch_bounds__(256) q4e_sdpa_fd_partial_f32(
        const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
        float* __restrict__ Op, float* __restrict__ Mp, float* __restrict__ Lp,
        const int* __restrict__ pos_list, const int* __restrict__ row_meta,
        int hd, int nh, int nkv, int T, int ns, float scale) {
    q4e_sdpa_fd_partial_body<false, false>(Q, K, V, Op, Mp, Lp, pos_list, row_meta, hd, nh, nkv, T, ns,
                                    scale, 0, 0);
}
extern "C" __global__ void __launch_bounds__(256) q4e_sdpa_fd_partial_q8q5(
        const float* __restrict__ Q, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ Op, float* __restrict__ Mp, float* __restrict__ Lp,
        const int* __restrict__ pos_list, const int* __restrict__ row_meta,
        int hd, int nh, int nkv, int T, int ns, float scale, long ktb, long vtb) {
    q4e_sdpa_fd_partial_body<true, false>(Q, K, V, Op, Mp, Lp, pos_list, row_meta, hd, nh, nkv, T,
                                          ns, scale, ktb, vtb);
}
// kvv8: V q8_0 rows (the owner's 8/8 KV), same program.
extern "C" __global__ void __launch_bounds__(256) q4e_sdpa_fd_partial_q8q8(
        const float* __restrict__ Q, const uint8_t* __restrict__ K, const uint8_t* __restrict__ V,
        float* __restrict__ Op, float* __restrict__ Mp, float* __restrict__ Lp,
        const int* __restrict__ pos_list, const int* __restrict__ row_meta,
        int hd, int nh, int nkv, int T, int ns, float scale, long ktb, long vtb) {
    q4e_sdpa_fd_partial_body<true, true>(Q, K, V, Op, Mp, Lp, pos_list, row_meta, hd, nh, nkv, T,
                                         ns, scale, ktb, vtb);
}
// Merge the splits of one (head, row): M = max m_s, w_s = exp(m_s - M) (0 for empty splits),
// O = sum_s w_s * O_s / sum_s w_s * l_s, splits ascending.
extern "C" __global__ void q4e_sdpa_fd_combine(
        const float* __restrict__ Op, const float* __restrict__ Mp, const float* __restrict__ Lp,
        float* __restrict__ O, int hd, int nh, int T, int ns) {
    const int head = blockIdx.x, qt = blockIdx.y;
    if (head >= nh || qt >= T) return;
    const size_t r0 = ((size_t)qt * nh + head) * ns;
    __shared__ float w[256];
    __shared__ float inv_l;
    if (threadIdx.x == 0) {
        float M = -INFINITY;
        for (int s = 0; s < ns; s++) M = fmaxf(M, Mp[r0 + s]);
        float L = 0.0f;
        for (int s = 0; s < ns; s++) {
            const float ws = Lp[r0 + s] > 0.0f ? expf(Mp[r0 + s] - M) : 0.0f;
            w[s] = ws;
            L = fmaf(ws, Lp[r0 + s], L);
        }
        inv_l = 1.0f / L;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < hd; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < ns; s++) acc = fmaf(w[s], Op[(r0 + s) * hd + d], acc);
        O[((size_t)qt * nh + head) * hd + d] = __fmul_rn(acc, inv_l);
    }
}

// ---- Indexer raw-key cache, quantized arms (idxq lane) ----
// copy_rows_col_f32's shape with a quantize epilogue: append the k-part columns of the
// indexer projection rows to the DEVICE raw-key cache as q8_0 blocks (rows of
// ceil(width/32) x 34 B) or bf16 (RNE). The host cache materializes from these bytes
// verbatim (dtoh, no re-quant), so host/device interleavings stay bit-identical as long
// as the HOST quantize twin matches these warp programs (pinned by the tiny gate).
extern "C" __global__ void q4e_idx_append_q8(
        const float* __restrict__ src, uint8_t* __restrict__ dst,
        int rows, int width, long src_stride, long src_col, long dst_row) {
    const int b = blockIdx.x;          // 32-elem block within the row
    const int r = blockIdx.y;          // row within this chunk
    const int lane = threadIdx.x;
    const int eidx = b * 32 + lane;
    if (r >= rows || b * 32 >= width) return;
    const long row_bytes = ((width + 31) / 32) * 34;
    float x = (eidx < width) ? src[(size_t)r * src_stride + src_col + eidx] : 0.0f;
    q4e_quant_q8_block(x, lane, dst + (size_t)(dst_row + r) * row_bytes + (size_t)b * 34);
}

extern "C" __global__ void q4e_idx_append_bf16(
        const float* __restrict__ src, uint16_t* __restrict__ dst,
        int rows, int width, long src_stride, long src_col, long dst_row) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)rows * width;
    if (i >= total) return;
    long r = i / width;
    long c = i - r * width;
    float x = src[r * src_stride + src_col + c];
    dst[(dst_row + r) * (long)width + c] = __bfloat16_as_ushort(__float2bfloat16(x));
}

// ===================================================================== //
//  qwen4_exp `idxdec`: device indexer selection for decode rows        //
// ===================================================================== //
// Device twins of the indexer's host query prep (host_rms_norm + host_rope_at per head)
// and, when a block completes, of extend_pooled_keys for that block (raw rows dequantized,
// fp32 mean pool, rms norm, rope). Every op is the host twin's op in the same order with
// explicit IEEE intrinsics (no FMA contraction); one thread folds the sums sequentially, so
// q and pooled rows are bit-identical to the host twins. The rope (cos, sin) values come
// from the host (`host_rope_table`, the host twin's own arithmetic), so no device libm.
// tab = [qnorm(dim) | knorm(dim) | qcos(half) qsin(half) | kcos(half) ksin(half)].
// grid.x = heads (+1 when block_start >= 0: the pooled row), block 128.
template <typename RawRow>
__device__ __forceinline__ void q4e_idx_dec_prep_body(
        const float* __restrict__ proj, int heads, int dim, const float* __restrict__ tab,
        float eps, int half, int block_start, int bs, float* __restrict__ q_out,
        float* __restrict__ pooled_out, RawRow raw) {
    __shared__ float v[512];
    __shared__ float inv;
    const int h = blockIdx.x;
    const float* w;
    const float* rope;
    if (h < heads) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] = proj[h * dim + i];
        w = tab;
        rope = tab + 2 * dim;
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float acc = 0.0f;
            for (int o = 0; o < bs; ++o) acc = __fadd_rn(acc, raw(block_start + o, i));
            v[i] = __fdiv_rn(acc, (float)bs);
        }
        w = tab + dim;
        rope = tab + 2 * dim + 2 * half;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < dim; ++i) s = __fadd_rn(s, __fmul_rn(v[i], v[i]));
        const float ms = __fdiv_rn(s, (float)dim);
        inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ms, eps)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] = __fmul_rn(__fmul_rn(v[i], inv), w[i]);
    __syncthreads();
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float c = rope[i], sn = rope[half + i];
        const float f = v[i], s2 = v[i + half];
        v[i] = __fsub_rn(__fmul_rn(f, c), __fmul_rn(s2, sn));
        v[i + half] = __fadd_rn(__fmul_rn(f, sn), __fmul_rn(s2, c));
    }
    __syncthreads();
    float* out = (h < heads) ? q_out + (size_t)h * dim : pooled_out;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = v[i];
}

struct Q4eIdxRawQ8 {
    const unsigned char* raw;
    int dim;
    __device__ __forceinline__ float operator()(int r, int i) const {
        const unsigned char* blk = raw + (size_t)r * ((dim + 31) / 32 * 34) + (i >> 5) * 34;
        const unsigned short hb = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
        const float d = __half2float(__ushort_as_half(hb));
        const float q = (float)(signed char)blk[2 + (i & 31)];
        return __fmul_rn(d, q);
    }
};

struct Q4eIdxRawF32 {
    const float* raw;
    int dim;
    __device__ __forceinline__ float operator()(int r, int i) const {
        return raw[(size_t)r * dim + i];
    }
};

extern "C" __global__ void q4e_idx_dec_prep_q8(
        const float* __restrict__ proj, int heads, int dim, const float* __restrict__ tab,
        float eps, int half, const unsigned char* __restrict__ raw, int block_start, int bs,
        float* __restrict__ q_out, float* __restrict__ pooled_out) {
    q4e_idx_dec_prep_body(proj, heads, dim, tab, eps, half, block_start, bs, q_out, pooled_out,
                          Q4eIdxRawQ8{raw, dim});
}

extern "C" __global__ void q4e_idx_dec_prep_f32(
        const float* __restrict__ proj, int heads, int dim, const float* __restrict__ tab,
        float eps, int half, const float* __restrict__ raw, int block_start, int bs,
        float* __restrict__ q_out, float* __restrict__ pooled_out) {
    q4e_idx_dec_prep_body(proj, heads, dim, tab, eps, half, block_start, bs, q_out, pooled_out,
                          Q4eIdxRawF32{raw, dim});
}

// ---- idxpf: device indexer selection for a PREFILL chunk -----------------------------------
// The idxdec prep batched over a chunk: grid (heads, nq + nb). blockIdx.y < nq: scored query
// row y (proj row y, its own rope row) -> q_out[y]; else pooled block block0 + (y - nq) (raw
// rows dequantized, fp32 mean pool, k norm, rope) -> pooled[block]. Each (row, head) and each
// block is q4e_idx_dec_prep_body's program verbatim (same ops, same order, IEEE intrinsics):
// the same bits as the decode prep and the host twins.
template <typename RawRow>
__device__ __forceinline__ void q4e_idx_pf_prep_body(
        const float* __restrict__ proj, long proj_stride, int heads, int dim,
        const float* __restrict__ norms, const float* __restrict__ qrope,
        const float* __restrict__ brope, float eps, int half, int nq, int block0, int bs,
        float* __restrict__ q_out, float* __restrict__ pooled, RawRow raw) {
    __shared__ float v[512];
    __shared__ float inv;
    const int y = blockIdx.y;
    const float* w;
    const float* rope;
    float* out;
    if (y < nq) {
        const int h = blockIdx.x;
        if (h >= heads) return;
        const float* src = proj + (size_t)y * proj_stride + (size_t)h * dim;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] = src[i];
        w = norms;
        rope = qrope + (size_t)y * 2 * half;
        out = q_out + ((size_t)y * heads + h) * dim;
    } else {
        if (blockIdx.x != 0) return;
        const int b = block0 + (y - nq);
        const int block_start = b * bs;
        for (int i = threadIdx.x; i < dim; i += blockDim.x) {
            float acc = 0.0f;
            for (int o = 0; o < bs; ++o) acc = __fadd_rn(acc, raw(block_start + o, i));
            v[i] = __fdiv_rn(acc, (float)bs);
        }
        w = norms + dim;
        rope = brope + (size_t)(y - nq) * 2 * half;
        out = pooled + (size_t)b * dim;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < dim; ++i) s = __fadd_rn(s, __fmul_rn(v[i], v[i]));
        const float ms = __fdiv_rn(s, (float)dim);
        inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ms, eps)));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) v[i] = __fmul_rn(__fmul_rn(v[i], inv), w[i]);
    __syncthreads();
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float c = rope[i], sn = rope[half + i];
        const float f = v[i], s2 = v[i + half];
        v[i] = __fsub_rn(__fmul_rn(f, c), __fmul_rn(s2, sn));
        v[i + half] = __fadd_rn(__fmul_rn(f, sn), __fmul_rn(s2, c));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) out[i] = v[i];
}

extern "C" __global__ void q4e_idx_pf_prep_q8(
        const float* __restrict__ proj, long proj_stride, int heads, int dim,
        const float* __restrict__ norms, const float* __restrict__ qrope,
        const float* __restrict__ brope, float eps, int half, int nq, int block0, int bs,
        const unsigned char* __restrict__ raw, float* __restrict__ q_out,
        float* __restrict__ pooled) {
    q4e_idx_pf_prep_body(proj, proj_stride, heads, dim, norms, qrope, brope, eps, half, nq,
                         block0, bs, q_out, pooled, Q4eIdxRawQ8{raw, dim});
}

extern "C" __global__ void q4e_idx_pf_prep_f32(
        const float* __restrict__ proj, long proj_stride, int heads, int dim,
        const float* __restrict__ norms, const float* __restrict__ qrope,
        const float* __restrict__ brope, float eps, int half, int nq, int block0, int bs,
        const float* __restrict__ raw, float* __restrict__ q_out, float* __restrict__ pooled) {
    q4e_idx_pf_prep_body(proj, proj_stride, heads, dim, norms, qrope, brope, eps, half, nq,
                         block0, bs, q_out, pooled, Q4eIdxRawF32{raw, dim});
}

// idxpf keep bitmap: row r of the chunk (visible = base_pos + r + 1). Rows before
// first_scored keep [0, visible); scored rows keep each selected block's positions plus the
// incomplete tail [complete*bs, visible) — the host fill_keep_row's bit set. grid t, block
// 256, dynamic smem words * 4 bytes.
extern "C" __global__ void q4e_idx_pf_keep(const int* __restrict__ sel, int budget, int bs,
                                           int base_pos, int first_scored, int words,
                                           unsigned* __restrict__ keep) {
    extern __shared__ unsigned kw[];
    const int r = blockIdx.x;
    const int visible = base_pos + r + 1;
    if (r < first_scored) {
        for (int i = threadIdx.x; i < words; i += blockDim.x) {
            const int lo = i * 32;
            unsigned m = 0u;
            if (lo + 32 <= visible) m = 0xffffffffu;
            else if (lo < visible) m = (1u << (visible - lo)) - 1u;
            kw[i] = m;
        }
    } else {
        for (int i = threadIdx.x; i < words; i += blockDim.x) kw[i] = 0u;
        __syncthreads();
        const int* s = sel + (size_t)(r - first_scored) * budget;
        for (int j = threadIdx.x; j < budget; j += blockDim.x) {
            const int first = s[j] * bs;
            for (int p = first; p < first + bs; ++p) atomicOr(&kw[p >> 5], 1u << (p & 31));
        }
        const int complete = visible / bs;
        for (int p = complete * bs + threadIdx.x; p < visible; p += blockDim.x)
            atomicOr(&kw[p >> 5], 1u << (p & 31));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < words; i += blockDim.x) keep[(size_t)r * words + i] = kw[i];
}

// Selected blocks (ascending, from qsa_index_topk_u32) -> the block-list position list
// `rowsel_positions` builds on the host: every position of each selected block, then the
// incomplete tail [complete*bs, visible).
extern "C" __global__ void q4e_idx_dec_positions(const int* __restrict__ sel, int budget, int bs,
                                                 int complete, int visible,
                                                 int* __restrict__ pos) {
    const int n_sel = budget * bs;
    const int count = n_sel + (visible - complete * bs);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        pos[i] = (i < n_sel) ? sel[i / bs] * bs + (i % bs) : complete * bs + (i - n_sel);
}

// trunkw8 resident form: planar q8_0 window (int8 plane rows*in_f, then fp16 scale plane
// rows*(in_f/32)) -> bf16 rows [row0, row0+n) for the prefill GEMM chunks (round to nearest even).
extern "C" __global__ void q4e_q8rp_rows_to_bf16(const unsigned char* __restrict__ w,
                                                unsigned short* __restrict__ out, int in_f,
                                                long long wrows, long long row0, long long n) {
    const long long total = n * (long long)in_f;
    const int nblk = in_f / 32;
    const unsigned short* d = (const unsigned short*)(w + wrows * (long long)in_f);
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        const long long r = row0 + i / in_f;
        const int c = (int)(i % in_f);
        const float q = (float)(signed char)w[r * in_f + c];
        const float s = __half2float(__ushort_as_half(d[r * nblk + c / 32]));
        out[i] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(s, q)));
    }
}

// trunkw8 decode matvec over a planar q8_0 window (int8 plane rows*in_f, fp16 scale plane), t=1,
// one warp per row. Every lane loads ALL of its weight blocks (NB = in_f/1024 per lane) before its
// dp4a chain, so a short row (in_f 2048: two blocks per lane) has its loads in flight together.
// The per-lane block order (blk = lane + 32j) and the warp reduction are qmatvec_q8_0_mmvq_rp's,
// so outputs are bit-identical to it.
template <int NB>
__device__ __forceinline__ void q4e_w8_row(const unsigned char* __restrict__ W,
                                           const signed char* __restrict__ aq,
                                           const float* __restrict__ ad, float* __restrict__ y,
                                           int in_f, int out_f, int o) {
    const int lane = threadIdx.x;
    const int nblk = in_f / 32;
    const unsigned char* wq = W + (size_t)o * nblk * 32;
    const unsigned short* wd = (const unsigned short*)(W + (size_t)out_f * nblk * 32) + (size_t)o * nblk;
    int4 w0[NB], w1[NB];
    float dw[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int blk = lane + 32 * j;
        w0[j] = __ldcs((const int4*)(wq + (size_t)blk * 32));
        w1[j] = __ldcs((const int4*)(wq + (size_t)blk * 32 + 16));
        dw[j] = __half2float(__ushort_as_half(wd[blk]));
    }
    float acc = 0.0f;
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int blk = lane + 32 * j;
        const int4* a16 = (const int4*)(aq + blk * 32);
        const int4 a01 = a16[0], a23 = a16[1];
        int s = 0;
        s = __dp4a(w0[j].x, a01.x, s);
        s = __dp4a(w0[j].y, a01.y, s);
        s = __dp4a(w0[j].z, a01.z, s);
        s = __dp4a(w0[j].w, a01.w, s);
        s = __dp4a(w1[j].x, a23.x, s);
        s = __dp4a(w1[j].y, a23.y, s);
        s = __dp4a(w1[j].z, a23.z, s);
        s = __dp4a(w1[j].w, a23.w, s);
        acc += dw[j] * ad[blk] * (float)s;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[o] = acc;
}

extern "C" __global__ void q4e_w8_matvec_rp(const unsigned char* __restrict__ W,
                                           const signed char* __restrict__ aq,
                                           const float* __restrict__ ad, float* __restrict__ y,
                                           int in_f, int out_f) {
    const int o = blockIdx.x * blockDim.y + threadIdx.y;
    if (o >= out_f) return;
    switch (in_f / 1024) {
        case 1: q4e_w8_row<1>(W, aq, ad, y, in_f, out_f, o); break;
        case 2: q4e_w8_row<2>(W, aq, ad, y, in_f, out_f, o); break;
        case 4: q4e_w8_row<4>(W, aq, ad, y, in_f, out_f, o); break;
        default: break;
    }
}

// hcw seam (accumulation class against hc_diet_stage1_f32): the stage-1 prologue verbatim (plane
// copy, RMS, normalize into smem), then ONE WARP PER ROW over the block's rows (8 warps, rows_pb
// rows) with a warp-shuffle reduction only: no block-wide barrier per row, and a block's plane
// work amortized over rows_pb rows. Same outputs and layout as stage 1.
extern "C" __global__ void hc_diet_stage1w_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const unsigned short* __restrict__ wdown, const unsigned short* __restrict__ winj,
        const signed char* __restrict__ qdown, const float* __restrict__ sdown,
        float* __restrict__ parts, float* __restrict__ inj_parts, float* __restrict__ inv_out,
        int hidden, int rank, int streams, int n_inj, int rows_pb, float eps) {
    extern __shared__ float sm[];
    int s = blockIdx.z;
    int tok = blockIdx.y;
    int tid = threadIdx.x;
    const float* x = reinterpret_cast<const float*>(planes[s]) + (size_t)tok * hidden;
    float acc = 0.0f;
    for (int i = tid; i < hidden; i += blockDim.x) {
        float v = x[i];
        sm[i] = v;
        acc += v * v;
    }
    __shared__ float red[32];
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffff, acc, o);
    if ((tid & 31) == 0) red[tid >> 5] = acc;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x + 31) / 32) ? red[tid] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    float inv = rsqrtf(red[0] / (float)hidden + eps);
    if (blockIdx.x == 0 && tid == 0) inv_out[(size_t)tok * streams + s] = inv;
    const float* nwr = nw + (size_t)s * hidden;
    for (int i = tid; i < hidden; i += blockDim.x) sm[i] = sm[i] * inv * nwr[i];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31, nwarp = blockDim.x >> 5;
    const int n8 = hidden >> 3;
    for (int r_local = warp; r_local < rows_pb; r_local += nwarp) {
        int row = blockIdx.x * rows_pb + r_local;
        if (row >= rank + n_inj) break;
        const unsigned short* wrow =
            (row < rank) ? wdown + ((size_t)s * rank + row) * (size_t)hidden
                         : winj + ((size_t)(row - rank) * streams + s) * (size_t)hidden;
        const signed char* q = (row < rank) ? qdown : nullptr;
        const size_t off = ((size_t)s * rank + row) * (size_t)hidden;
        float racc = 0.0f;
        for (int g = lane; g < n8; g += 32) {
            float w[8];
            hc_w8(wrow, q, sdown, off, g, w);
            const float4* xv = reinterpret_cast<const float4*>(sm + ((long)g << 3));
            float4 xa = xv[0];
            float4 xb = xv[1];
            racc = fmaf(w[0], xa.x, racc);
            racc = fmaf(w[1], xa.y, racc);
            racc = fmaf(w[2], xa.z, racc);
            racc = fmaf(w[3], xa.w, racc);
            racc = fmaf(w[4], xb.x, racc);
            racc = fmaf(w[5], xb.y, racc);
            racc = fmaf(w[6], xb.z, racc);
            racc = fmaf(w[7], xb.w, racc);
        }
        for (int o = 16; o > 0; o >>= 1) racc += __shfl_xor_sync(0xffffffff, racc, o);
        if (lane == 0) {
            if (row < rank) parts[((size_t)tok * streams + s) * rank + row] = racc;
            else inj_parts[((size_t)tok * n_inj + (row - rank)) * streams + s] = racc;
        }
    }
}

// pfgroup: modelopt NVFP4 experts (ids[g]) -> f32 (exact: <= 5 significant bits), out[g, r, c] = E2M1[code] * e4m3(scale[r, c/16])
// (dsv4_nvfp4_deq_bf16_kernel's arithmetic with scale_2 = 1; the expert macro rides the GEMM
// alpha). One thread per code byte; grid.y = position in the expert list.
__device__ __constant__ float Q4E_E2M1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,
                                              4.0f,  6.0f,  -0.0f, -0.5f, -1.0f, -1.5f,
                                              -2.0f, -3.0f, -4.0f, -6.0f};
__device__ __forceinline__ float q4e_e4m3(unsigned char x) {
    unsigned char mag = x & 0x7F;
    if (mag == 0x7F) return 0.0f;
    float sign = (x & 0x80) ? -1.0f : 1.0f;
    int ex = (mag >> 3) & 0xF;
    float man = (float)(mag & 0x7);
    float raw = (ex == 0) ? (man / 8.0f) * exp2f(-6.0f) : (1.0f + man / 8.0f) * exp2f((float)(ex - 7));
    return sign * raw;
}
extern "C" __global__ void q4e_nvfp4_deq_f32_experts(const unsigned char* __restrict__ codes,
                                                    const unsigned char* __restrict__ scales,
                                                    const int* __restrict__ ids, int rows, int cols,
                                                    float* __restrict__ out) {
    const long nbytes = (long)rows * (cols / 2);
    const long e = ids[blockIdx.y];
    const unsigned char* w = codes + e * nbytes;
    const unsigned char* sc = scales + e * ((long)rows * (cols / 16));
    float* o = out + (long)blockIdx.y * rows * cols;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < nbytes; i += (long)gridDim.x * blockDim.x) {
        const int cb = cols / 2;
        const int r = (int)(i / cb);
        const int c0 = 2 * (int)(i % cb);
        const unsigned char byte = w[i];
        const unsigned char* srow = sc + (long)r * (cols / 16);
        const float s0 = q4e_e4m3(srow[c0 / 16]);
        const float s1 = q4e_e4m3(srow[(c0 + 1) / 16]);
        o[(long)r * cols + c0] = Q4E_E2M1[byte & 0x0F] * s0;
        o[(long)r * cols + c0 + 1] = Q4E_E2M1[byte >> 4] * s1;
    }
}

// Multi-session decode (batch rows): one causal depthwise-conv step per session row against
// that session's history (pointer table), then the history roll in place. x [B, C] rows,
// hist_b [(K-1)*dil, C], w [C, K]. Taps read hist row tap*dil (tap < K-1) and x (tap K-1):
// dwconv_causal_f32's taps at T == 1, Th == (K-1)*dil. mode 0: y = conv; 1: y = silu(conv);
// 2: y += silu(conv). Each thread owns one (b, c): its reads finish before its writes.
extern "C" __global__ void dwconv_step_batch_f32(
        const float* __restrict__ x, const unsigned long long* __restrict__ hists,
        const float* __restrict__ w, float* __restrict__ y, int B, int C, int K, int dil,
        int mode) {
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long)B * C) return;
    int b = (int)(idx / C);
    int c = (int)(idx % C);
    float* hist = reinterpret_cast<float*>(hists[b]);
    int pad = (K - 1) * dil;
    float xcur = x[(size_t)b * C + c];
    float acc = 0.0f;
    for (int tap = 0; tap < K; tap++) {
        float xv = (tap == K - 1) ? xcur : hist[(size_t)tap * dil * C + c];
        acc += xv * w[(size_t)c * K + tap];
    }
    size_t o = (size_t)b * C + c;
    if (mode == 0) {
        y[o] = acc;
    } else {
        float s = acc / (1.0f + expf(-acc));
        if (mode == 1) y[o] = s; else y[o] += s;
    }
    for (int r = 0; r + 1 < pad; r++) hist[(size_t)r * C + c] = hist[(size_t)(r + 1) * C + c];
    if (pad >= 1) hist[(size_t)(pad - 1) * C + c] = xcur;
}

// PLE gate on device (multi-session decode): g = sigmoid(signed_sqrt(dot / sqrt(hidden))),
// signed_sqrt(v) = sign(v) * sqrt(max(|v|, 1e-6)), sign(0) = 0 (the host gate's form). The
// exponential runs in double and rounds once to f32, matching the host's correctly rounded
// expf: CUDA's f32 expf (2 ulp) alone moved the batch path by mean KL 0.002 (teacher-forced).
// PLE gate on the device, bit-identical to the host loop: gate = dot / sqrt(hidden), signed
// sqrt of |gate| (floored at 1e-6), then 1 / (1 + expf(-s)) with expf evaluated exactly as
// glibc's (table of 2^(i/32), cubic in double, rounded once to float); every float op is
// correctly rounded. Checked against glibc 2.41 expf on all 2.2e9 floats in [-80, 80]: equal
// except two inputs above 32 in magnitude, far outside the gate's range.
__device__ static const unsigned long long Q4E_EXP2F_TAB[32] = {
0x3ff0000000000000ULL, 0x3fefd9b0d3158574ULL, 0x3fefb5586cf9890fULL, 0x3fef9301d0125b51ULL,
0x3fef72b83c7d517bULL, 0x3fef54873168b9aaULL, 0x3fef387a6e756238ULL, 0x3fef1e9df51fdee1ULL,
0x3fef06fe0a31b715ULL, 0x3feef1a7373aa9cbULL, 0x3feedea64c123422ULL, 0x3feece086061892dULL,
0x3feebfdad5362a27ULL, 0x3feeb42b569d4f82ULL, 0x3feeab07dd485429ULL, 0x3feea47eb03a5585ULL,
0x3feea09e667f3bcdULL, 0x3fee9f75e8ec5f74ULL, 0x3feea11473eb0187ULL, 0x3feea589994cce13ULL,
0x3feeace5422aa0dbULL, 0x3feeb737b0cdc5e5ULL, 0x3feec49182a3f090ULL, 0x3feed503b23e255dULL,
0x3feee89f995ad3adULL, 0x3feeff76f2fb5e47ULL, 0x3fef199bdd85529cULL, 0x3fef3720dcef9069ULL,
0x3fef5818dcfba487ULL, 0x3fef7c97337b9b5fULL, 0x3fefa4afa2a490daULL, 0x3fefd0765b6e4540ULL};
static __device__ __forceinline__ float q4e_glibc_expf(float x) {
    const double inv = 0x1.71547652b82fep+0 * 32.0, shift = 0x1.8p+52;
    const double c0 = 0x1.c6af84b912394p-5 / 32.0 / 32.0 / 32.0;
    const double c1 = 0x1.ebfce50fac4f3p-3 / 32.0 / 32.0;
    const double c2 = 0x1.62e42ff0c52d6p-1 / 32.0;
    const double z = __dmul_rn(inv, (double)x);
    double kd = __dadd_rn(z, shift);
    const unsigned long long ki = (unsigned long long)__double_as_longlong(kd);
    kd = __dsub_rn(kd, shift);
    const double r = __dsub_rn(z, kd);
    unsigned long long t = Q4E_EXP2F_TAB[ki % 32];
    t += ki << (52 - 5);
    const double s = __longlong_as_double((long long)t);
    const double zz = fma(c0, r, c1);
    const double r2 = __dmul_rn(r, r);
    double y = fma(c2, r, 1.0);
    y = fma(zz, r2, y);
    return (float)__dmul_rn(y, s);
}
extern "C" __global__ void ple_gate_exact_f32(const float* __restrict__ dots, float* __restrict__ g,
                                              int n, float sqrt_hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float gate = __fdiv_rn(dots[i], sqrt_hidden);
    const float a = fabsf(gate);
    const float m = __fsqrt_rn(a > 1e-6f ? a : 1e-6f);
    const float s = gate > 0.0f ? m : (gate < 0.0f ? -m : 0.0f);
    g[i] = __fdiv_rn(1.0f, __fadd_rn(1.0f, q4e_glibc_expf(-s)));
}

extern "C" __global__ void ple_gate_f32(const float* __restrict__ dots, float* __restrict__ g,
                                        int n, float sqrt_hidden) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gate = dots[i] / sqrt_hidden;
    float m = sqrtf(fmaxf(fabsf(gate), 1e-6f));
    float s = gate > 0.0f ? m : (gate < 0.0f ? -m : 0.0f);
    float ex = (float)exp(-(double)s);
    g[i] = 1.0f / (1.0f + ex);
}

// Multi-session batch rows: hyper-gate stage 1 (down + inject rows) with the T tokens'
// normalized activations in shared memory and one WARP per weight row (lane-strided uint4
// groups + shfl tree; no block barriers in the row loop). Accumulation class vs the
// token-grid / MT kernels (different reduction tree), so only the batched decode uses it.
// grid (ceil((rank+n_inj)/(warps*rows_pw)), 1, streams), block 32*warps,
// smem T*hidden floats. Requires hidden % 8 == 0, T <= 12.
template <int T>
__device__ __forceinline__ void hc_diet_stage1_bw_body(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in,
        const unsigned short* __restrict__ wdown, const unsigned short* __restrict__ winj,
        float* __restrict__ parts, float* __restrict__ inj_parts,
        int hidden, int rank, int streams, int n_inj, int rows_pw) {
    extern __shared__ float xs[]; // [T][hidden] normalized rows
    int s = blockIdx.z;
    int tid = threadIdx.x;
    const float* x0 = reinterpret_cast<const float*>(planes[s]);
    const float* nwr = nw + (size_t)s * hidden;
    for (int j = 0; j < T; j++) {
        float iv = inv_in[(size_t)j * streams + s];
        for (int i = tid; i < hidden; i += blockDim.x)
            xs[(size_t)j * hidden + i] = (x0[(size_t)j * hidden + i] * iv) * nwr[i];
    }
    __syncthreads();
    int warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
    int n8 = hidden >> 3;
    int row0 = (blockIdx.x * nwarps + warp) * rows_pw;
    for (int r = 0; r < rows_pw; r++) {
        int row = row0 + r;
        if (row >= rank + n_inj) break;
        const unsigned short* wrow =
            (row < rank) ? wdown + ((size_t)s * rank + row) * (size_t)hidden
                         : winj + ((size_t)(row - rank) * streams + s) * (size_t)hidden;
        const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
        float acc[T];
        #pragma unroll
        for (int j = 0; j < T; j++) acc[j] = 0.0f;
        for (int g = lane; g < n8; g += 32) {
            uint4 pk = w4[g];
            float w0 = __uint_as_float(pk.x << 16);
            float w1 = __uint_as_float(pk.x & 0xffff0000u);
            float w2 = __uint_as_float(pk.y << 16);
            float w3 = __uint_as_float(pk.y & 0xffff0000u);
            float w4v = __uint_as_float(pk.z << 16);
            float w5 = __uint_as_float(pk.z & 0xffff0000u);
            float w6 = __uint_as_float(pk.w << 16);
            float w7 = __uint_as_float(pk.w & 0xffff0000u);
            #pragma unroll
            for (int j = 0; j < T; j++) {
                const float4* xv = reinterpret_cast<const float4*>(xs + (size_t)j * hidden + ((long)g << 3));
                float4 xa = xv[0], xb = xv[1];
                float a = acc[j];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4v, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[j] = a;
            }
        }
        #pragma unroll
        for (int j = 0; j < T; j++) {
            float a = acc[j];
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
            if (lane == 0) {
                if (row < rank) parts[((size_t)j * streams + s) * rank + row] = a;
                else inj_parts[((size_t)j * n_inj + (row - rank)) * streams + s] = a;
            }
        }
    }
}

extern "C" __global__ void hc_diet_stage1_bw_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in,
        const unsigned short* __restrict__ wdown, const unsigned short* __restrict__ winj,
        float* __restrict__ parts, float* __restrict__ inj_parts,
        int hidden, int rank, int streams, int n_inj, int rows_pw, int t) {
#define HC_BW(N) case N: hc_diet_stage1_bw_body<N>(planes, nw, inv_in, wdown, winj, parts, inj_parts, hidden, rank, streams, n_inj, rows_pw); break;
    switch (t) {
        HC_BW(1) HC_BW(2) HC_BW(3) HC_BW(4) HC_BW(5) HC_BW(6)
        HC_BW(7) HC_BW(8) HC_BW(9) HC_BW(10) HC_BW(11) HC_BW(12)
        default: break;
    }
#undef HC_BW
}

// Multi-session batch rows (bgw seam): hyper-gate stage 3 with 8-lane groups per up-weight dot
// (each lane 1/8 of the rank, 3-step shfl tree per token) instead of a full warp per dot (5-step
// tree per token): 4 dots per warp in flight. Same epilogue as hc_diet_stage3_mt_f32.
// Accumulation class (different sum tree). grid (ceil(hidden/dims_pb)), block 256,
// smem (T*rank + dims_pb*streams*T) floats. rank % 8 == 0.
template <int T>
__device__ __forceinline__ void hc_diet_stage3_bw_body(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in, const unsigned short* __restrict__ wup,
        const float* __restrict__ low_act, float* __restrict__ mixed,
        int hidden, int rank, int streams, int dims_pb, float inv_streams) {
    extern __shared__ float sm[];
    float* gdots = sm + (size_t)T * rank;
    int tid = threadIdx.x;
    int d0 = blockIdx.x * dims_pb;
    for (int i = tid; i < T * rank; i += blockDim.x) sm[i] = low_act[i];
    __syncthreads();
    int grp = tid >> 3;          // dot slot within the block's pass
    int sub = tid & 7;
    int n_grp = blockDim.x >> 3;
    int n_dots = dims_pb * streams;
    int n8 = rank >> 3;
    for (int k = grp; k < n_dots; k += n_grp) {
        int i = k / streams;
        int s = k - i * streams;
        int d = d0 + i;
        float acc[T];
        #pragma unroll
        for (int j = 0; j < T; j++) acc[j] = 0.0f;
        if (d < hidden) {
            const uint4* w4 = reinterpret_cast<const uint4*>(wup + ((size_t)s * hidden + d) * (size_t)rank);
            for (int g = sub; g < n8; g += 8) {
                uint4 pk = w4[g];
                float w0 = __uint_as_float(pk.x << 16);
                float w1 = __uint_as_float(pk.x & 0xffff0000u);
                float w2 = __uint_as_float(pk.y << 16);
                float w3 = __uint_as_float(pk.y & 0xffff0000u);
                float w4v = __uint_as_float(pk.z << 16);
                float w5 = __uint_as_float(pk.z & 0xffff0000u);
                float w6 = __uint_as_float(pk.w << 16);
                float w7 = __uint_as_float(pk.w & 0xffff0000u);
                #pragma unroll
                for (int j = 0; j < T; j++) {
                    const float4* xv = reinterpret_cast<const float4*>(sm + (size_t)j * rank + ((long)g << 3));
                    float4 xa = xv[0], xb = xv[1];
                    float a = acc[j];
                    a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                    a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                    a = fmaf(w4v, xb.x, a); a = fmaf(w5, xb.y, a);
                    a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                    acc[j] = a;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < T; j++) {
            float a = acc[j];
            a += __shfl_xor_sync(0xffffffff, a, 4);
            a += __shfl_xor_sync(0xffffffff, a, 2);
            a += __shfl_xor_sync(0xffffffff, a, 1);
            if (sub == 0 && d < hidden) gdots[(size_t)k * T + j] = a;
        }
    }
    __syncthreads();
    if (tid < dims_pb) {
        int d = d0 + tid;
        if (d < hidden) {
            for (int j = 0; j < T; j++) {
                float acc = 0.0f;
                for (int s = 0; s < streams; s++) {
                    float g = gdots[(size_t)(tid * streams + s) * T + j];
                    float sig = 1.0f / (1.0f + expf(-g));
                    const float* x =
                        reinterpret_cast<const float*>(planes[s]) + (size_t)j * hidden;
                    float normed =
                        x[d] * inv_in[(size_t)j * streams + s] * nw[(size_t)s * hidden + d];
                    acc += sig * normed;
                }
                mixed[(size_t)j * hidden + d] = acc * inv_streams;
            }
        }
    }
}

extern "C" __global__ void hc_diet_stage3_bw_f32(
        const unsigned long long* __restrict__ planes, const float* __restrict__ nw,
        const float* __restrict__ inv_in, const unsigned short* __restrict__ wup,
        const float* __restrict__ low_act, float* __restrict__ mixed,
        int hidden, int rank, int streams, int dims_pb, int t, float inv_streams) {
#define HC_B3(N) case N: hc_diet_stage3_bw_body<N>(planes, nw, inv_in, wup, low_act, mixed, hidden, rank, streams, dims_pb, inv_streams); break;
    switch (t) {
        HC_B3(1) HC_B3(2) HC_B3(3) HC_B3(4) HC_B3(5) HC_B3(6)
        HC_B3(7) HC_B3(8) HC_B3(9) HC_B3(10) HC_B3(11) HC_B3(12)
        default: break;
    }
#undef HC_B3
}

// pfw4 seam: prefill MoE grouped GEMM straight from the NVFP4 banks. Each block computes a
// 128 (gathered rows of ONE expert) x 128 (output features) tile over K in steps of 64: the X
// tile (f32 -> bf16) and the W tile (NVFP4 -> bf16 in shared memory; e2m1 x ue4m3 has <= 6
// significand bits, so the bf16 weight is exact) feed ldmatrix + mma.sync m16n8k16 bf16 with
// f32 accumulate (8 warps, 64 x 32 each); the next K step's global loads are issued into
// registers before the current step's MMAs. The per-expert macro is applied in the epilogue.
// tiles[i] = (expert, first gathered row, rows <= 128, unused).
// grid (n_tiles, N / 128), block 256. K % 64 == 0, N % 128 == 0.
#define Q4E_W4_BM 128
#define Q4E_W4_BN 128
#define Q4E_W4_BK 64
#define Q4E_W4_LD (Q4E_W4_BK + 8)
static __device__ __forceinline__ void q4e_ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2,
                                                    unsigned& r3, const void* p) {
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
extern "C" __global__ void __launch_bounds__(256) q4e_moe_w4a16_gemm(
        const unsigned char* __restrict__ codes, const unsigned char* __restrict__ scales,
        const float* __restrict__ macros, const int4* __restrict__ tiles,
        const float* __restrict__ x, float* __restrict__ y, int K, int N) {
    __shared__ __align__(16) __nv_bfloat16 xs[Q4E_W4_BM][Q4E_W4_LD];
    __shared__ __align__(16) __nv_bfloat16 wsm[Q4E_W4_BN][Q4E_W4_LD];
    __shared__ float lut[16];
    int tid = threadIdx.x;
    if (tid < 16) {
        const float t16[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
                               -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
        lut[tid] = t16[tid];
    }
    int4 tl = tiles[blockIdx.x];
    int e = tl.x, r0 = tl.y, nrows = tl.z;
    int n0 = blockIdx.y * Q4E_W4_BN;
    int warp = tid >> 5, lane = tid & 31;
    int wm = warp >> 2, wn = warp & 3;          // 2 x 4 warps: 64 rows x 32 cols each
    int g = lane >> 2, q = lane & 3;
    float acc[4][4][4];
    #pragma unroll
    for (int a = 0; a < 4; a++)
        #pragma unroll
        for (int b = 0; b < 4; b++)
            #pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0.0f;
    // loaders: row tid/2, 32 elements at (tid&1)*32 (both tiles).
    int lr = tid >> 1, lh = (tid & 1) * 32;
    bool xlive = lr < nrows;
    const float* xrow = x + (size_t)(r0 + (xlive ? lr : 0)) * K;
    const size_t row_codes = (size_t)K / 2, row_scales = (size_t)K / 16;
    const unsigned char* wrow_c = codes + ((size_t)e * N + n0 + lr) * row_codes;
    const unsigned char* wrow_s = scales + ((size_t)e * N + n0 + lr) * row_scales;
    float4 xreg[8];
    uint4 wreg;
    unsigned short sreg;
    auto gload = [&](int k0) {
        #pragma unroll
        for (int v = 0; v < 8; v++)
            xreg[v] = xlive ? reinterpret_cast<const float4*>(xrow + k0 + lh)[v]
                            : make_float4(0.f, 0.f, 0.f, 0.f);
        wreg = *reinterpret_cast<const uint4*>(wrow_c + (k0 + lh) / 2);
        sreg = *reinterpret_cast<const unsigned short*>(wrow_s + (k0 + lh) / 16);
    };
    gload(0);
    __syncthreads();
    // ldmatrix lane addressing
    int a_row = lane & 15, a_k = (lane >> 4) * 8;            // A: rows 0-15, k 0/8
    int b_n = (lane & 7) + ((lane >> 4) << 3), b_k = ((lane >> 3) & 1) * 8;  // B: n 0-15, k 0/8
    for (int k0 = 0; k0 < K; k0 += Q4E_W4_BK) {
        #pragma unroll
        for (int v = 0; v < 8; v++) {
            *reinterpret_cast<__nv_bfloat162*>(&xs[lr][lh + v * 4]) =
                __floats2bfloat162_rn(xreg[v].x, xreg[v].y);
            *reinterpret_cast<__nv_bfloat162*>(&xs[lr][lh + v * 4 + 2]) =
                __floats2bfloat162_rn(xreg[v].z, xreg[v].w);
        }
        {
            float s0 = q4e_ue4m3((unsigned char)(sreg & 0xFF));
            float s1 = q4e_ue4m3((unsigned char)(sreg >> 8));
            unsigned words[4] = {wreg.x, wreg.y, wreg.z, wreg.w};
            #pragma unroll
            for (int wi = 0; wi < 4; wi++) {
                unsigned u = words[wi];
                float s = wi < 2 ? s0 : s1;
                #pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    float v0 = lut[(u >> (4 * j)) & 15] * s;
                    float v1 = lut[(u >> (4 * j + 4)) & 15] * s;
                    *reinterpret_cast<__nv_bfloat162*>(&wsm[lr][lh + wi * 8 + j]) =
                        __floats2bfloat162_rn(v0, v1);
                }
            }
        }
        __syncthreads();
        if (k0 + Q4E_W4_BK < K) gload(k0 + Q4E_W4_BK);
        #pragma unroll
        for (int kk = 0; kk < Q4E_W4_BK; kk += 16) {
            unsigned af[4][4];
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                q4e_ldsm_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                            &xs[wm * 64 + mi * 16 + a_row][kk + a_k]);
            unsigned bf[4][2];
            #pragma unroll
            for (int np = 0; np < 2; np++) {
                unsigned t0, t1, t2, t3;
                q4e_ldsm_x4(t0, t1, t2, t3, &wsm[wn * 32 + np * 16 + b_n][kk + b_k]);
                bf[np * 2][0] = t0; bf[np * 2][1] = t1;
                bf[np * 2 + 1][0] = t2; bf[np * 2 + 1][1] = t3;
            }
            #pragma unroll
            for (int mi = 0; mi < 4; mi++)
                #pragma unroll
                for (int ni = 0; ni < 4; ni++)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]),
                          "+f"(acc[mi][ni][3])
                        : "r"(af[mi][0]), "r"(af[mi][1]), "r"(af[mi][2]), "r"(af[mi][3]),
                          "r"(bf[ni][0]), "r"(bf[ni][1]));
        }
        __syncthreads();
    }
    float m = macros[e];
    #pragma unroll
    for (int mi = 0; mi < 4; mi++) {
        #pragma unroll
        for (int ni = 0; ni < 4; ni++) {
            int row = wm * 64 + mi * 16 + g;
            int col = n0 + wn * 32 + ni * 8 + 2 * q;
            if (row < nrows)
                *reinterpret_cast<float2*>(y + (size_t)(r0 + row) * N + col) =
                    make_float2(acc[mi][ni][0] * m, acc[mi][ni][1] * m);
            if (row + 8 < nrows)
                *reinterpret_cast<float2*>(y + (size_t)(r0 + row + 8) * N + col) =
                    make_float2(acc[mi][ni][2] * m, acc[mi][ni][3] * m);
        }
    }
}

// idxgemm seam: the prefill indexer's per-head dot products come from one GEMM
// ([rows*heads, head_dim] x pooled^T -> s [rows*heads, n_blocks]); this kernel folds the heads:
// out[r][b] = sum_h relu(s[r*heads + h][b]) / scale. Accumulation class vs the host twin.
extern "C" __global__ void qsa_idx_relu_sum_f32(const float* __restrict__ s, float* __restrict__ out,
                                                int heads, int n_blocks, int rows, float scale) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y;
    if (b >= n_blocks || r >= rows) return;
    float acc = 0.0f;
    for (int h = 0; h < heads; h++) acc += fmaxf(s[((size_t)r * heads + h) * n_blocks + b], 0.0f);
    out[(size_t)r * n_blocks + b] = acc / scale;
}

// Prefill (t >= 64) inject gate: one warp per token computes all S stream scalars
// out[s*t + tok] = 2*sigmoid(inv_streams * sum_j w[s][j] * x_tok[j]) over the wide row
// x_tok = concat_s2 normed[s2][tok] (float4 loads, each read once), instead of one block per
// (s, tok, chunk) + a reduce launch. Accumulation class. grid ceil(t*32/256), block 256.
template <int S>
__device__ __forceinline__ void hc_inject_rows_body(const float* __restrict__ normed,
                                                    const unsigned short* __restrict__ w,
                                                    float* __restrict__ out, int t, int hidden,
                                                    float inv_streams) {
    int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gw >= t) return;
    int tok = gw;
    long wide = (long)S * hidden;
    float acc[S];
    #pragma unroll
    for (int s = 0; s < S; s++) acc[s] = 0.0f;
    #pragma unroll
    for (int s2 = 0; s2 < S; s2++) {
        const float* x = normed + ((long)s2 * t + tok) * hidden;
        for (int d = lane * 4; d < hidden; d += 128) {
            float4 xv = *reinterpret_cast<const float4*>(x + d);
            #pragma unroll
            for (int s = 0; s < S; s++) {
                uint2 wv = *reinterpret_cast<const uint2*>(w + s * wide + (long)s2 * hidden + d);
                acc[s] += __uint_as_float(wv.x << 16) * xv.x
                        + __uint_as_float(wv.x & 0xffff0000u) * xv.y
                        + __uint_as_float(wv.y << 16) * xv.z
                        + __uint_as_float(wv.y & 0xffff0000u) * xv.w;
            }
        }
    }
    #pragma unroll
    for (int s = 0; s < S; s++) {
        float a = acc[s];
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffff, a, o);
        if (lane == 0) out[(long)s * t + tok] = 2.0f / (1.0f + expf(-(a * inv_streams)));
    }
}
extern "C" __global__ void hc_inject_rows_bf16w_f32(const float* __restrict__ normed,
                                                    const unsigned short* __restrict__ w,
                                                    float* __restrict__ out, int streams, int t,
                                                    int hidden, float inv_streams) {
    if (streams == 4) hc_inject_rows_body<4>(normed, w, out, t, hidden, inv_streams);
    else if (streams == 2) hc_inject_rows_body<2>(normed, w, out, t, hidden, inv_streams);
}

// Multi-session batched decode: q4e_sdpa_fd_partial_q8q8 over rows that belong to different
// sessions — row qt (grid.y) reads its own session's quantized K/V cache through the pointer
// tables. Same per-row program as the single-session kernel.
extern "C" __global__ void __launch_bounds__(256) q4e_sdpa_fd_partial_q8q8_tab(
        const float* __restrict__ Q, const unsigned long long* __restrict__ Kt,
        const unsigned long long* __restrict__ Vt,
        float* __restrict__ Op, float* __restrict__ Mp, float* __restrict__ Lp,
        const int* __restrict__ pos_list, const int* __restrict__ row_meta,
        int hd, int nh, int nkv, int T, int ns, float scale, long ktb, long vtb) {
    const uint8_t* K = reinterpret_cast<const uint8_t*>(Kt[blockIdx.y]);
    const uint8_t* V = reinterpret_cast<const uint8_t*>(Vt[blockIdx.y]);
    q4e_sdpa_fd_partial_body<true, true>(Q, K, V, Op, Mp, Lp, pos_list, row_meta, hd, nh, nkv, T,
                                         ns, scale, ktb, vtb);
}

// Decode/verify indexer scores, one WARP per block: lane h computes head h's dot over the head
// dim in the host twin's sequential order (separate IEEE mul and add, no FMA), then lane 0 folds
// the relu terms in head order and divides by the scale: bit-identical to qsa_index_score_f32,
// with 32x the threads in flight. heads <= 32. grid ceil(n_blocks*32/256) x rows, block 256.
extern "C" __global__ void qsa_index_score_warp_f32(const float* __restrict__ q,
                                                   const float* __restrict__ pooled,
                                                   float* __restrict__ out,
                                                   int heads, int head_dim, int n_blocks,
                                                   int rows, float scale) {
    // Query rows transposed into smem ([d][head], padded) and each warp's key row staged, so the
    // per-lane chain reads contiguous smem. Per-lane op order unchanged (d ascending, IEEE
    // mul then add, relu-sum in head order): bit-identical scores. head_dim <= 128, heads <= 32.
    __shared__ float sq[128][33];
    __shared__ float sk[8][128];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = blockIdx.y;
    if (row >= rows) return;
    const float* qr = q + (size_t)row * heads * head_dim;
    for (int i = threadIdx.x; i < heads * head_dim; i += blockDim.x) {
        int h = i / head_dim, d = i - h * head_dim;
        sq[d][h] = qr[i];
    }
    int gw = blockIdx.x * (blockDim.x >> 5) + warp;
    bool live = gw < n_blocks;
    if (live) {
        const float* k = pooled + (size_t)gw * head_dim;
        for (int d = lane; d < head_dim; d += 32) sk[warp][d] = k[d];
    }
    __syncthreads();
    if (!live) return;
    float dot = 0.0f;
    if (lane < heads) {
        for (int d = 0; d < head_dim; d++) dot = __fadd_rn(dot, __fmul_rn(sq[d][lane], sk[warp][d]));
    }
    float r = fmaxf(dot, 0.0f);
    float score = 0.0f;
    for (int h = 0; h < heads; h++) score = __fadd_rn(score, __shfl_sync(0xffffffffu, r, h));
    if (lane == 0) out[(size_t)row * n_blocks + gw] = __fdiv_rn(score, scale);
}

// idxrows: qsa_index_score_warp_f32 for up to 32 / heads query rows per warp. Lane
// (row * heads + h) runs the single-row kernel's head-h chain for that row (d ascending, IEEE
// mul then add), each warp stages its key row ONCE for every row, and lane `row` folds the
// row's relu terms in head order: per-(row, block) bit-identical to the single-row kernel.
// grid ceil(n_blocks*32/256), block 256. rows * heads <= 32, head_dim <= 128.
extern "C" __global__ void qsa_index_score_warp_rows_f32(const float* __restrict__ q,
                                                        const float* __restrict__ pooled,
                                                        float* __restrict__ out,
                                                        int heads, int head_dim, int n_blocks,
                                                        int rows, float scale) {
    // Four key blocks per warp: each active lane runs four independent chains (one per block,
    // each in the single-row kernel's order: d ascending, IEEE mul then add), interleaved for
    // ILP. grid ceil(n_blocks / 32) (8 warps x 4 blocks), block 256.
    constexpr int BPW = 4;
    __shared__ float sq[128][33];
    __shared__ float sk[8][BPW][128];
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nq = rows * heads;
    for (int i = threadIdx.x; i < nq * head_dim; i += blockDim.x) {
        int l = i / head_dim, d = i - l * head_dim;
        sq[d][l] = q[i];
    }
    const int gw0 = (blockIdx.x * (blockDim.x >> 5) + warp) * BPW;
    #pragma unroll
    for (int j = 0; j < BPW; j++) {
        const int gw = gw0 + j;
        if (gw < n_blocks) {
            const float* k = pooled + (size_t)gw * head_dim;
            for (int d = lane; d < head_dim; d += 32) sk[warp][j][d] = k[d];
        }
    }
    __syncthreads();
    if (gw0 >= n_blocks) return;
    float dot[BPW];
    #pragma unroll
    for (int j = 0; j < BPW; j++) dot[j] = 0.0f;
    if (lane < nq) {
        for (int d = 0; d < head_dim; d++) {
            const float qv = sq[d][lane];
            #pragma unroll
            for (int j = 0; j < BPW; j++) dot[j] = __fadd_rn(dot[j], __fmul_rn(qv, sk[warp][j][d]));
        }
    }
    #pragma unroll
    for (int j = 0; j < BPW; j++) {
        const int gw = gw0 + j;
        float r = fmaxf(dot[j], 0.0f);
        float score = 0.0f;
        for (int h = 0; h < heads; h++) {
            int src = (lane < rows ? lane : 0) * heads + h;
            score = __fadd_rn(score, __shfl_sync(0xffffffffu, r, src));
        }
        if (lane < rows && gw < n_blocks) out[(size_t)lane * n_blocks + gw] = __fdiv_rn(score, scale);
    }
}
// Verify-width twin of q4e_w8_row (w8t seam): the row's weight blocks load ONCE (all NB in flight)
// and feed T token columns; column c runs q4e_w8_row's exact chain (same blk order, same
// acc += dw * ad * (float)s, same shfl_xor tree) against activation row c — every column is
// BIT-IDENTICAL to the t == 1 q4e_w8_matvec_rp launch on that row.
template <int NB, int T>
__device__ __forceinline__ void q4e_w8_row_t(const unsigned char* __restrict__ W,
                                             const signed char* __restrict__ aq,
                                             const float* __restrict__ ad, float* __restrict__ y,
                                             int in_f, int out_f, int o) {
    const int lane = threadIdx.x;
    const int nblk = in_f / 32;
    const unsigned char* wq = W + (size_t)o * nblk * 32;
    const unsigned short* wd = (const unsigned short*)(W + (size_t)out_f * nblk * 32) + (size_t)o * nblk;
    int4 w0[NB], w1[NB];
    float dw[NB];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
        const int blk = lane + 32 * j;
        w0[j] = __ldcs((const int4*)(wq + (size_t)blk * 32));
        w1[j] = __ldcs((const int4*)(wq + (size_t)blk * 32 + 16));
        dw[j] = __half2float(__ushort_as_half(wd[blk]));
    }
#pragma unroll
    for (int c = 0; c < T; ++c) {
        const signed char* aqc = aq + (size_t)c * in_f;
        const float* adc = ad + (size_t)c * nblk;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            const int blk = lane + 32 * j;
            const int4* a16 = (const int4*)(aqc + blk * 32);
            const int4 a01 = a16[0], a23 = a16[1];
            int s = 0;
            s = __dp4a(w0[j].x, a01.x, s);
            s = __dp4a(w0[j].y, a01.y, s);
            s = __dp4a(w0[j].z, a01.z, s);
            s = __dp4a(w0[j].w, a01.w, s);
            s = __dp4a(w1[j].x, a23.x, s);
            s = __dp4a(w1[j].y, a23.y, s);
            s = __dp4a(w1[j].z, a23.z, s);
            s = __dp4a(w1[j].w, a23.w, s);
            acc += dw[j] * adc[blk] * (float)s;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) y[(size_t)c * out_f + o] = acc;
    }
}

template <int NB>
__device__ __forceinline__ void q4e_w8_row_t_dispatch(const unsigned char* W, const signed char* aq,
                                                      const float* ad, float* y, int in_f,
                                                      int out_f, int o, int t) {
    switch (t) {
        case 2: q4e_w8_row_t<NB, 2>(W, aq, ad, y, in_f, out_f, o); break;
        case 3: q4e_w8_row_t<NB, 3>(W, aq, ad, y, in_f, out_f, o); break;
        case 4: q4e_w8_row_t<NB, 4>(W, aq, ad, y, in_f, out_f, o); break;
        case 5: q4e_w8_row_t<NB, 5>(W, aq, ad, y, in_f, out_f, o); break;
        case 6: q4e_w8_row_t<NB, 6>(W, aq, ad, y, in_f, out_f, o); break;
        case 7: q4e_w8_row_t<NB, 7>(W, aq, ad, y, in_f, out_f, o); break;
        case 8: q4e_w8_row_t<NB, 8>(W, aq, ad, y, in_f, out_f, o); break;
        default: break;
    }
}

// grid (ceil(out_f/4)), block (32, 4); y is [t, out_f] (column stride out_f).
extern "C" __global__ void q4e_w8_matvec_rp_t(const unsigned char* __restrict__ W,
                                             const signed char* __restrict__ aq,
                                             const float* __restrict__ ad, float* __restrict__ y,
                                             int in_f, int out_f, int t) {
    const int o = blockIdx.x * blockDim.y + threadIdx.y;
    if (o >= out_f) return;
    switch (in_f / 1024) {
        case 1: q4e_w8_row_t_dispatch<1>(W, aq, ad, y, in_f, out_f, o, t); break;
        case 2: q4e_w8_row_t_dispatch<2>(W, aq, ad, y, in_f, out_f, o, t); break;
        case 4: q4e_w8_row_t_dispatch<4>(W, aq, ad, y, in_f, out_f, o, t); break;
        default: break;
    }
}

// Verify-width twin of q4e_w8_matvec_multi (w8t): up to four resident int8 windows over the
// same t quantized activation rows in ONE launch; window i writes [t, n_i] (column stride n_i).
// Rows run q4e_w8_row_t, so each column is bit-identical to the t == 1 decode launch.
extern "C" __global__ void q4e_w8_matvec_multi_t(
        const signed char* __restrict__ aq, const float* __restrict__ ad, int in_f,
        unsigned long long w0, unsigned long long y0, int n0,
        unsigned long long w1, unsigned long long y1, int n1,
        unsigned long long w2, unsigned long long y2, int n2,
        unsigned long long w3, unsigned long long y3, int n3,
        int s1, int s2, int s3, int t) {
    int b = blockIdx.x;
    unsigned long long W, Y;
    int n, base;
    if (b < s1) { W = w0; Y = y0; n = n0; base = 0; }
    else if (b < s2) { W = w1; Y = y1; n = n1; base = s1; }
    else if (b < s3) { W = w2; Y = y2; n = n2; base = s2; }
    else { W = w3; Y = y3; n = n3; base = s3; }
    const int o = (b - base) * blockDim.y + threadIdx.y;
    if (o >= n) return;
    const unsigned char* Wp = reinterpret_cast<const unsigned char*>(W);
    float* Yp = reinterpret_cast<float*>(Y);
    switch (in_f / 1024) {
        case 1: q4e_w8_row_t_dispatch<1>(Wp, aq, ad, Yp, in_f, n, o, t); break;
        case 2: q4e_w8_row_t_dispatch<2>(Wp, aq, ad, Yp, in_f, n, o, t); break;
        case 4: q4e_w8_row_t_dispatch<4>(Wp, aq, ad, Yp, in_f, n, o, t); break;
        default: break;
    }
}

// Up to four resident int8 windows sharing one quantized activation row in ONE launch (t == 1):
// block b runs q4e_w8_row on the window whose block range holds b (cumulative starts s1..s3),
// so each window's rows are exactly q4e_w8_matvec_rp's. block (32, 4).
extern "C" __global__ void q4e_w8_matvec_multi(
        const signed char* __restrict__ aq, const float* __restrict__ ad, int in_f,
        unsigned long long w0, unsigned long long y0, int n0,
        unsigned long long w1, unsigned long long y1, int n1,
        unsigned long long w2, unsigned long long y2, int n2,
        unsigned long long w3, unsigned long long y3, int n3,
        int s1, int s2, int s3) {
    int b = blockIdx.x;
    unsigned long long W, Y;
    int n, base;
    if (b < s1) { W = w0; Y = y0; n = n0; base = 0; }
    else if (b < s2) { W = w1; Y = y1; n = n1; base = s1; }
    else if (b < s3) { W = w2; Y = y2; n = n2; base = s2; }
    else { W = w3; Y = y3; n = n3; base = s3; }
    const int o = (b - base) * blockDim.y + threadIdx.y;
    if (o >= n) return;
    const unsigned char* Wp = reinterpret_cast<const unsigned char*>(W);
    float* Yp = reinterpret_cast<float*>(Y);
    switch (in_f / 1024) {
        case 1: q4e_w8_row<1>(Wp, aq, ad, Yp, in_f, n, o); break;
        case 2: q4e_w8_row<2>(Wp, aq, ad, Yp, in_f, n, o); break;
        case 4: q4e_w8_row<4>(Wp, aq, ad, Yp, in_f, n, o); break;
        default: break;
    }
}
