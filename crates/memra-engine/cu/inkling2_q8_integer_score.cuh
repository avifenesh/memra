// Six query heads can share the same packed keys. A warp multiplies sixteen queries by
// sixteen keys, using four signed-byte terms for the query and an FP64 correction for
// the remaining channels. The Q8 key group's binary16 scale remains part of the score.
__global__ void ink2g_attn_integer_scores_kernel(const float* __restrict__ q,
    const float* __restrict__ rel, const float* __restrict__ table, const Ink2gQ8Group* __restrict__ keys,
    int64_t cap, const int64_t* __restrict__ posd, int64_t static_pos, int window, int extent,
    int masked, double* __restrict__ scores,
    int64_t ld, int heads, int kv_heads, int rank, int rows) {
  namespace wmma = nvcuda::wmma;
  constexpr int warps = 8, queries = 16, keys_per_warp = 16, channels = 32, parts = 4;
  __shared__ __align__(32) signed char query_codes[parts][2][queries][16];
  __shared__ __align__(32) signed char key_codes[warps][2][keys_per_warp][16];
  __shared__ __align__(32) int integer_dot[warps][queries][keys_per_warp];
  __shared__ float query_scale[parts][queries], key_scale[warps][keys_per_warp];
  __shared__ float tail[queries][channels];
  __shared__ unsigned tail_mask[queries];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int kv_head = blockIdx.y, group_heads = heads / kv_heads;
  const int query0 = blockIdx.z * queries;
  const int64_t pos0 = posd ? *posd : static_pos;
  const int64_t oldest = window && pos0 >= window ? pos0 - window + 1 : 0;
  const int64_t offset0 = (int64_t)blockIdx.x * warps * keys_per_warp + warp * keys_per_warp;
  const int64_t last_offset = pos0 - oldest + rows - 1;
  if ((int64_t)blockIdx.x * warps * keys_per_warp > last_offset) return;
  double totals[queries * keys_per_warp / 32] = {};
  for (int group = 0; group < 128 / channels; ++group) {
    for (int query = warp; query < queries; query += warps) {
      const int local = query0 + query, row = local / group_heads, h = kv_head * group_heads + local % group_heads;
      float residual = row < rows ? q[((int64_t)row * heads + h) * 128 + group * channels + lane] : 0.0f;
      #pragma unroll
      for (int part = 0; part < parts; ++part) {
        float maximum = fabsf(residual);
        #pragma unroll
        for (int delta = 16; delta; delta /= 2) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, delta));
        // Maxima of zero and subnormal operands stay representable. Division here is
        // exact scaling by a power of two, including when an inverse would overflow.
        const float scale = maximum == 0.0f ? 1.0f : ldexpf(1.0f, max(-149, ilogbf(maximum) - 6));
        const int code = max(-127, min(127, __float2int_rn(__fdiv_rn(residual, scale))));
        query_codes[part][lane / 16][query][lane % 16] = (signed char)code;
        if (!lane) query_scale[part][query] = scale;
        residual = __fmaf_rn(-(float)code, scale, residual);
      }
      const unsigned bits = __ballot_sync(0xffffffffu, residual != 0.0f);
      if (!lane) tail_mask[query] = bits;
      tail[query][lane] = residual;
    }
    for (int key = 0; key < keys_per_warp; ++key) {
      const int64_t offset = offset0 + key;
      signed char code = 0;
      float scale = 0.0f;
      if (offset <= last_offset) {
        const int64_t token = oldest + offset;
        const int64_t slot = window ? token % cap : token;
        const auto &packed = keys[(slot * kv_heads + kv_head) * 4 + group];
        code = packed.codes[lane];
        if (!lane) scale = __half2float(packed.scale);
      }
      key_codes[warp][lane / 16][key][lane % 16] = code;
      if (!lane) key_scale[warp][key] = scale;
    }
    __syncthreads();
    // Two separately aligned K=16 planes form each 32-channel group. B is column-major.
    using MatrixA = wmma::fragment<wmma::matrix_a,16,16,16,signed char,wmma::row_major>;
    using MatrixB = wmma::fragment<wmma::matrix_b,16,16,16,signed char,wmma::col_major>;
    MatrixB lhs_keys, rhs_keys;
    wmma::load_matrix_sync(lhs_keys, &key_codes[warp][0][0][0], 16);
    wmma::load_matrix_sync(rhs_keys, &key_codes[warp][1][0][0], 16);
    #pragma unroll
    for (int part = 0; part < parts; ++part) {
      MatrixA a0, a1;
      wmma::load_matrix_sync(a0, &query_codes[part][0][0][0], 16);
      wmma::load_matrix_sync(a1, &query_codes[part][1][0][0], 16);
      wmma::fragment<wmma::accumulator,16,16,16,int> acc;
      wmma::fill_fragment(acc,0);
      wmma::mma_sync(acc,a0,lhs_keys,acc);
      wmma::mma_sync(acc,a1,rhs_keys,acc);
      wmma::store_matrix_sync(&integer_dot[warp][0][0],acc,keys_per_warp,wmma::mem_row_major);
      __syncwarp();
      #pragma unroll
      for (int i = 0; i < queries * keys_per_warp / 32; ++i) {
        const int query = i * 2 + lane / keys_per_warp, key = lane % keys_per_warp;
        const double dot = (double)integer_dot[warp][query][key] * query_scale[part][query];
        totals[i] = __fma_rn(dot, (double)key_scale[warp][key], totals[i]);
      }
      __syncwarp();
    }
    #pragma unroll
    for (int i = 0; i < queries * keys_per_warp / 32; ++i) {
      const int query = i * 2 + lane / keys_per_warp, key = lane % keys_per_warp;
      for (unsigned mask = tail_mask[query]; mask; mask &= mask - 1) {
        const int j = __ffs(mask) - 1;
        const double k = (double)key_codes[warp][j / 16][key][j % 16] * key_scale[warp][key];
        totals[i] = __fma_rn((double)tail[query][j], k, totals[i]);
      }
    }
    __syncthreads();
  }
  #pragma unroll
  for (int i = 0; i < queries * keys_per_warp / 32; ++i) {
    const int local = query0 + i * 2 + lane / keys_per_warp, row = local / group_heads;
    const int head = kv_head * group_heads + local % group_heads;
    const int64_t age = pos0 - oldest + row - (offset0 + lane % keys_per_warp);
    if (row >= rows || age < 0 || (window && age >= window)) continue;
    const int64_t output = (int64_t)row * heads + head;
    double bias = 0.0;
    if (age < extent) for (int j = 0; j < rank; ++j)
      bias = __fma_rn((double)rel[output * rank + j], (double)table[(int64_t)j * extent + age], bias);
    scores[output * ld + age] = masked && age >= extent ? -INFINITY : __fma_rn(totals[i], 1.0 / sqrt(128.0), bias);
  }
}
