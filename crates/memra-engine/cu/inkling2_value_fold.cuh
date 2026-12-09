// Included inside inkling2_gpu.cu's kernel namespace. Each channel retains its native softmax weights.
template <bool Batched>
__global__ void ink2g_attn_normalize_kernel(const float* sink, const int64_t* posd, int64_t pos0, int window,
                                            double* scores, int64_t ld, double* denominators) {
  __shared__ double shared[8];
  const int64_t row = Batched ? blockIdx.z : 0;
  const int64_t head = row * gridDim.y + blockIdx.y;
  const int64_t pos = posd ? *posd : pos0 + row;
  const int64_t keys = window > 0 ? min(pos + 1, (int64_t)window) : pos + 1;
  const double denominator = ink2g_attn_normalize(scores + (int64_t)head * ld, keys, sink[head], shared);
  if (threadIdx.x == 0) denominators[head] = denominator;
}

template <bool Batched, bool SplitSigns = false, typename Cache>
__global__ void ink2g_attn_value_segments(const double* scores, const Cache* values, int64_t cap,
                                          const int64_t* posd, int64_t pos0, int window, int64_t ld,
                                          int heads, int kv_heads, int dim, int chunk, double2* partials) {
  const int head = blockIdx.y, channel = threadIdx.x;
  const int64_t row = Batched ? blockIdx.z : 0;
  const int64_t query = row * heads + head;
  const int64_t pos = posd ? *posd : pos0 + row;
  const int64_t keys = window > 0 ? min(pos + 1, (int64_t)window) : pos + 1;
  const int64_t start = (int64_t)blockIdx.x * chunk;
  if (start >= keys) return;
  const int count = (int)min((int64_t)chunk, keys - start);
  const int64_t first = (pos + 1 - keys + start) % cap;
  const int span = (int)min((int64_t)count, cap - first);
  const int width = kv_heads * dim, kv = head / (heads / kv_heads);
  const int offset = kv * dim + channel;
  const double* probability = scores + query * ld + keys - 1 - start;
  double sum = 0.0, mass = 0.0;
  double positive = 0.0, negative = 0.0;
  for (int i = 0; i < count; ++i) {
    const int64_t slot = i < span ? first + i : i - span;
    const double value = (double)ink2g_cache_value(values, slot * width + offset);
    const double weight = probability[-i];
    if constexpr (SplitSigns) {
      // Softmax coefficients are nonnegative. Round each selected magnitude upward,
      // so the two buckets also bound the absolute weighted mass of this segment.
      const bool neg = value < 0.0;
      const double magnitude = __fma_ru(weight, fabs(value), neg ? negative : positive);
      positive = neg ? positive : magnitude;
      negative = neg ? magnitude : negative;
    } else {
      sum = __fma_rn(weight, value, sum);
      mass = __fma_ru(weight, fabs(value), mass);
    }
  }
  if constexpr (SplitSigns) {
    sum = __dsub_rn(positive, negative);
    mass = __dadd_ru(positive, negative);
  }
  partials[(query * gridDim.x + blockIdx.x) * dim + channel] = make_double2(sum, mass);
}

template <bool Batched, typename Cache>
__global__ void ink2g_attn_join_segments(const double* scores, const Cache* values, int64_t cap,
                                         const int64_t* posd, int64_t pos0, int window, int64_t ld,
                                         int heads, int kv_heads, int dim, int chunk, int segments,
                                         const double2* partials, const double* denominators, float* out) {
  const int head = blockIdx.y, channel = threadIdx.x;
  const int64_t row = Batched ? blockIdx.z : 0;
  const int64_t query = row * heads + head;
  const int64_t pos = posd ? *posd : pos0 + row;
  const int64_t keys = window > 0 ? min(pos + 1, (int64_t)window) : pos + 1;
  const int active = (int)((keys - 1) / chunk + 1);
  const double den = denominators[query];
  const double2* partial = partials + query * segments * dim + channel;
  double total = 0.0, magnitude = 0.0;
  for (int i = 0; i < active; ++i) {
    const double2 p = partial[(int64_t)i * dim];
    total = __dadd_rn(total, p.x);
    magnitude = __dadd_ru(magnitude, p.y);
  }
  // Enclose both FP64 FMA orders and the shared division. A channel has the native FP32
  // result whenever both outward endpoints round to the same bits (including signed zero).
  const double steps = (double)(keys + active + 4);
  const double allowance = __dadd_ru(__dmul_ru(8.0 * steps * DBL_EPSILON, __ddiv_ru(magnitude, den)),
                                     8.0 * steps * DBL_MIN);
  const double center = __ddiv_rn(total, den);
  const float lower = __double2float_rn(__dadd_rd(center, -allowance));
  const float upper = __double2float_rn(__dadd_ru(center, allowance));
  const bool same = den >= 1.0 && isfinite(den) && isfinite(center) && isfinite(allowance) &&
                    steps * DBL_EPSILON <= 0.0625 && __float_as_uint(lower) == __float_as_uint(upper);
  const int64_t index = query * dim + channel;
  if (same) {
    out[index] = lower;
    return;
  }
  const int width = kv_heads * dim, kv = head / (heads / kv_heads);
  const int offset = kv * dim + channel;
  const double* probability = scores + query * ld;
  const double ordered = ink2g_ordered_value_sum(probability, values, cap, pos, keys, width, offset);
  out[index] = __double2float_rn(__ddiv_rn(ordered, den));
}
