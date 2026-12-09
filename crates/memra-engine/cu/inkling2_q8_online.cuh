// Experimental split-key Q8 attention. Each block emits (maximum, shifted mass, shifted value
// sum) for one head and 128 key ages. The learned sink enters the final normalization once.
constexpr int INK2G_ONLINE_KEYS = 128;
constexpr int INK2G_ONLINE_WARPS = 8;

template <int Dim>
__global__ void ink2g_q8_online_partial(const float* q, const float* rel, const float* table,
    const Ink2gQ8Group* keys, const Ink2gQ8Group* values, const int64_t* posd, int64_t pos0,
    int extent, int masked, int heads, int kv_heads, int rank, float* partials) {
  __shared__ float weights[INK2G_ONLINE_KEYS];
  __shared__ float warp_values[INK2G_ONLINE_WARPS][Dim];
  __shared__ double reduction[INK2G_ONLINE_WARPS];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int head = blockIdx.y, kv = head / (heads / kv_heads);
  const int64_t query = (int64_t)blockIdx.z * heads + head;
  const int64_t pos = posd ? *posd : pos0 + blockIdx.z;
  const int64_t live = masked ? min(pos + 1, (int64_t)extent) : pos + 1;
  const int64_t start = (int64_t)blockIdx.x * INK2G_ONLINE_KEYS;
  if (start >= live) return;
  const int count = (int)min(live - start, (int64_t)INK2G_ONLINE_KEYS);
  const int64_t width = (int64_t)kv_heads * Dim;
  const int64_t newest = (pos - start) * width + kv * Dim;
  const float scale = (float)(1.0 / sqrt((double)Dim));
  constexpr int channels_per_lane = (Dim + 31) / 32;
  float query_channels[channels_per_lane] = {};
#pragma unroll
  for (int j = 0; j < channels_per_lane; ++j)
    if (j * 32 + lane < Dim) query_channels[j] = q[query * Dim + j * 32 + lane];
  for (int key = warp; key < count; key += INK2G_ONLINE_WARPS) {
    const int64_t index = newest - key * width + lane;
    float dot = 0.0f;
#pragma unroll
    for (int j = 0; j < channels_per_lane; ++j)
      if (j * 32 + lane < Dim) dot = fmaf(query_channels[j], ink2g_cache_value(keys, index + j * 32), dot);
    for (int delta = 16; delta > 0; delta /= 2) dot += __shfl_down_sync(0xffffffffu, dot, delta);
    if (lane == 0) {
      const int64_t age = start + key;
      double bias = 0.0;
      if (age < extent)
        for (int j = 0; j < rank; ++j) bias = fma((double)rel[query * rank + j], (double)table[(int64_t)j * extent + age], bias);
      weights[key] = (float)((double)dot * scale + bias);
    }
  }
  __syncthreads();
  const float maximum = (float)ink2g_block_max(t < count ? weights[t] : -INFINITY, reduction);
  const float weight = t < count ? expf(weights[t] - maximum) : 0.0f;
  if (t < count) weights[t] = weight;
  const float mass = (float)ink2g_block_sum(weight, reduction);
  float sums[channels_per_lane] = {};
  for (int key = warp; key < count; key += INK2G_ONLINE_WARPS) {
    const int64_t index = newest - key * width + lane;
#pragma unroll
    for (int j = 0; j < channels_per_lane; ++j)
      if (j * 32 + lane < Dim) sums[j] = fmaf(weights[key], ink2g_cache_value(values, index + j * 32), sums[j]);
  }
#pragma unroll
  for (int j = 0; j < channels_per_lane; ++j)
    if (j * 32 + lane < Dim) warp_values[warp][j * 32 + lane] = sums[j];
  __syncthreads();
  float* destination = partials + (query * gridDim.x + blockIdx.x) * (Dim + 2);
  if (t == 0) { destination[0] = maximum; destination[1] = mass; }
  if (t < Dim) {
    float value = 0.0f;
#pragma unroll
    for (int w = 0; w < INK2G_ONLINE_WARPS; ++w) value += warp_values[w][t];
    destination[2 + t] = value;
  }
}

template <int Dim>
__global__ void ink2g_q8_online_join(const float* sink, const int64_t* posd, int64_t pos0,
    int extent, int masked, int segments, int heads, const float* partials, float* out) {
  __shared__ double reduction[INK2G_ONLINE_WARPS];
  __shared__ double factors[256];
  const int t = threadIdx.x;
  const int64_t query = (int64_t)blockIdx.z * heads + blockIdx.y;
  const int64_t pos = posd ? *posd : pos0 + blockIdx.z;
  const int64_t live = masked ? min(pos + 1, (int64_t)extent) : pos + 1;
  const int active = (int)((live - 1) / INK2G_ONLINE_KEYS + 1);
  const float* base = partials + query * segments * (Dim + 2);
  double top = sink[query];
  for (int i = t; i < active; i += blockDim.x) top = fmax(top, (double)base[(int64_t)i * (Dim + 2)]);
  top = ink2g_block_max(top, reduction);
  double den = 0.0, value = 0.0;
  for (int start = 0; start < active; start += blockDim.x) {
    const int count = min(active - start, (int)blockDim.x);
    if (t < count) {
      const float* part = base + (int64_t)(start + t) * (Dim + 2);
      factors[t] = exp((double)part[0] - top);
      den = fma(factors[t], (double)part[1], den);
    }
    __syncthreads();
    if (t < Dim)
      for (int i = 0; i < count; ++i)
        value = fma(factors[i], (double)base[(int64_t)(start + i) * (Dim + 2) + 2 + t], value);
    __syncthreads();
  }
  den = ink2g_block_sum(den, reduction) + exp((double)sink[query] - top);
  if (t < Dim) out[query * Dim + t] = (float)(value / den);
}

template <int Dim>
int ink2g_q8_online(const float* q, const float* rel, const float* table, const float* sink,
    const void* keys, const void* values, const int64_t* posd, int64_t pos0, int extent, int masked,
    float* out, int rows, int heads, int kv_heads, int rank, double* scratch, size_t words,
    int64_t live, cudaStream_t stream) {
  const int64_t keys_bound = masked ? min(live, (int64_t)extent) : live;
  if ((keys_bound - 1) / INK2G_ONLINE_KEYS >= INT32_MAX) return 45026;
  const int segments = (int)((keys_bound - 1) / INK2G_ONLINE_KEYS + 1);
  const size_t row_words = (size_t)segments * heads * ((Dim + 2) / 2);
  const int stripe = (int)min((size_t)min(rows, 65535), words / row_words);
  if (!stripe) return 45026;
  for (int start = 0; start < rows; start += stripe) {
    const int count = min(stripe, rows - start);
    const int64_t first = (int64_t)start * heads;
    const int blocks = posd ? segments : (int)((min(keys_bound, pos0 + start + count) - 1) / INK2G_ONLINE_KEYS + 1);
    ink2g_q8_online_partial<Dim><<<dim3(blocks, heads, count), 256, 0, stream>>>(
        q + first * Dim, rel + first * rank, table, static_cast<const Ink2gQ8Group*>(keys),
        static_cast<const Ink2gQ8Group*>(values), posd, pos0 + start, extent, masked, heads, kv_heads,
        rank, reinterpret_cast<float*>(scratch));
    if (int rc = ink2g_rc()) return rc;
    ink2g_q8_online_join<Dim><<<dim3(1, heads, count), 256, 0, stream>>>(sink + first, posd,
        pos0 + start, extent, masked, blocks, heads, reinterpret_cast<const float*>(scratch), out + first * Dim);
    if (int rc = ink2g_rc()) return rc;
  }
  return 0;
}
