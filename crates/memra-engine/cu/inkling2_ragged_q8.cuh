// Ordered Q8 attention for up to eight independent Inkling 2 Small sessions (FP32 fast path).
namespace {
constexpr int RaggedHeads = 48, RaggedKvHeads = 8, RaggedDim = 128, RaggedRank = 16;
constexpr int RaggedExtent = 1024, MaxSessions = 8;

struct SessionView {
  const Ink2gQ8Group* keys;
  const Ink2gQ8Group* values;
  int64_t capacity;
  int64_t position;
  int64_t score_offset;
  int window;
  int live;
};

struct SessionViews {
  SessionView slots[MaxSessions];
};

__device__ __forceinline__ float ragged_q8_dot128(const float* __restrict__ qs,
                                                  const Ink2gQ8Group* __restrict__ kc,
                                                  int64_t group_base) {
  float dot = 0.f;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const Ink2gQ8Group& grp = kc[group_base + g];
    const float sc = __half2float(grp.scale);
    const float* qg = qs + g * 32;
    float gd = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      gd = fmaf(qg[i], (float)grp.codes[i], gd);
    }
    dot = fmaf(sc, gd, dot);
  }
  return dot;
}

__global__ void __launch_bounds__(INK2G_SC_KEYS) ragged_q8_scores(
    SessionViews views, const float* __restrict__ q, const float* __restrict__ rel,
    const float* __restrict__ table, int masked, double* __restrict__ scores) {
  const int row = blockIdx.z, head = blockIdx.y, lane = threadIdx.x;
  const SessionView s = views.slots[row];
  const int start = blockIdx.x * INK2G_SC_KEYS;
  if (start >= s.live) return;
  const int d = start + lane;
  const int query = row * RaggedHeads + head;
  __shared__ float qs[RaggedDim];
  __shared__ float bias[INK2G_SC_KEYS];
  if (lane < RaggedDim) qs[lane] = q[query * RaggedDim + lane];
  if (d < RaggedExtent && d < s.live) {
    float b = 0.f;
    const float* rr = rel + query * RaggedRank;
#pragma unroll
    for (int i = 0; i < RaggedRank; ++i)
      b = fmaf(rr[i], table[i * RaggedExtent + d], b);
    bias[lane] = b;
  }
  __syncthreads();
  if (d >= s.live) return;
  float* fscores = reinterpret_cast<float*>(scores);
  float sc_val;
  if (d >= RaggedExtent && masked) {
    sc_val = -INFINITY;
  } else {
    const int kvh = head / (RaggedHeads / RaggedKvHeads);
    const int64_t slot = (s.position - d) % s.capacity;
    const int64_t group_base = (slot * (RaggedKvHeads * RaggedDim) + kvh * RaggedDim) >> 5;
    const float dot = ragged_q8_dot128(qs, s.keys, group_base);
    sc_val = fmaf(dot, 0.08838834764831845f, d < RaggedExtent ? bias[lane] : 0.f);
  }
  fscores[s.score_offset + (int64_t)head * s.live + d] = sc_val;
}

__global__ void __launch_bounds__(256) ragged_q8_fold(
    SessionViews views, const float* __restrict__ sink, double* __restrict__ scores, float* __restrict__ out) {
  const int row = blockIdx.z, head = blockIdx.y, channel = threadIdx.x;
  const SessionView s = views.slots[row];
  const int query = row * RaggedHeads + head;
  float* sc = reinterpret_cast<float*>(scores) + s.score_offset + (int64_t)head * s.live;
  __shared__ float sh[8];
  const float sk = sink[query];
  float top = -INFINITY;
  for (int d = channel; d < s.live; d += 256) top = fmaxf(top, sc[d]);
  top = fmaxf(ink2g_block_max_f32(top, sh), sk);
  float den = 0.f;
  for (int d = channel; d < s.live; d += 256) {
    const float e = expf(sc[d] - top);
    sc[d] = e;
    den += e;
  }
  den = ink2g_block_sum_f32(den, sh) + expf(sk - top);
  if (channel < RaggedDim) {
    const int kvhead = head / (RaggedHeads / RaggedKvHeads);
    const int chan_off = kvhead * RaggedDim + channel;
    const int grp_off = chan_off >> 5;
    const int code_idx = chan_off & 31;
    const int groups_per_row = (RaggedKvHeads * RaggedDim) >> 5;
    const int64_t oldest = s.position - (s.live - 1);
    int64_t slot = oldest < s.capacity ? oldest : oldest % s.capacity;
    float sum = 0.f;
    for (int64_t remaining = s.live; remaining > 0; slot = 0) {
      const int64_t count = min(remaining, s.capacity - slot);
      for (int64_t i = 0; i < count; ++i) {
        const Ink2gQ8Group& grp = s.values[(slot + i) * groups_per_row + grp_off];
        const float val = __half2float(grp.scale) * (float)grp.codes[code_idx];
        sum = fmaf(sc[remaining - 1 - i], val, sum);
      }
      remaining -= count;
    }
    out[query * RaggedDim + channel] = sum / den;
  }
}
}

extern "C" int memra_ink2g_joint_q8(const SessionView* slots, int rows, const float* q,
    const float* rel, const float* table, const float* sink, int masked, double* scores,
    size_t words, float* out, void* raw_stream) {
  static_assert(sizeof(SessionView) == 48 && offsetof(SessionView, score_offset) == 32);
  if (!slots || rows < 2 || rows > MaxSessions || !q || !rel || !table || !sink || !scores || !out) return 45029;
  SessionViews views{};
  int largest = 0;
  size_t used = 0;
  for (int i = 0; i < rows; ++i) {
    const SessionView s = slots[i];
    if (!s.keys || !s.values || s.capacity < 1 || s.position < 0 || s.position == INT64_MAX || s.window < 0 ||
        (s.window ? s.window > s.capacity : s.position >= s.capacity) || s.live < 1 ||
        s.live != (s.window ? min(s.position + 1, (int64_t)s.window) : s.position + 1) || s.score_offset != (int64_t)used) return 45029;
    used += (size_t)s.live * RaggedHeads;
    if (used > words) return 45029;
    largest = max(largest, s.live);
    views.slots[i] = s;
  }
  auto stream = (cudaStream_t)raw_stream;
  ragged_q8_scores<<<dim3((largest - 1) / INK2G_SC_KEYS + 1, RaggedHeads, rows), INK2G_SC_KEYS, 0, stream>>>(
      views, q, rel, table, masked, scores);
  if (int rc = ink2g_rc()) return rc;
  ragged_q8_fold<<<dim3(1, RaggedHeads, rows), 256, 0, stream>>>(views, sink, scores, out);
  return ink2g_rc();
}
