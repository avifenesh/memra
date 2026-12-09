// Decode rows share the packed weight loads and preserve the ordered FP32 reductions.
// Layout 2 permutes the four aligned float4 chunks inside each 16-word group. Across
// eight lanes, a vector read then visits every bank once. No extra shared storage is needed.
template <int layout>
__device__ __forceinline__ int ink2g_shared_input_position(int p) {
  if constexpr (layout == 1) return p + p / 16;
  if constexpr (layout == 2) return p ^ ((p >> 3) & 12);
  return p;
}

template <int rows, int layout = 0, bool paired_load = false>
__global__ void ink2g_bf16_shared_rows_kernel(const float* x, const uint8_t* w, const Ink2gBf16Block* table,
                                   float* y, int m, int n, int k) {
  const int column_block = blockIdx.x;
#include "inkling2_bf16_shared_rows.inc"
}
