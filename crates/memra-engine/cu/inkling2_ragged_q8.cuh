// Ordered Q8 attention for up to eight independent Inkling 2 Small sessions.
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

__global__ void ragged_q8_scores(SessionViews views, const float* q, const float* rel,
                                 const float* table, int masked, double* scores) {
  const int row = blockIdx.z, head = blockIdx.y, lane = threadIdx.x;
  const SessionView s = views.slots[row];
  const int start = blockIdx.x * INK2G_SC_KEYS;
  if (start >= s.live) return;
  const int d = start + lane;
  const int query = row * RaggedHeads + head;
  __shared__ float qs[RaggedDim];
  __shared__ double bias[INK2G_SC_KEYS];
  if (lane < RaggedDim) qs[lane] = q[query * RaggedDim + lane];
  if (d < RaggedExtent && d < s.live) {
    double b = 0;
    for (int i = 0; i < RaggedRank; ++i)
      b += (double)rel[query * RaggedRank + i] * (double)table[i * RaggedExtent + d];
    bias[lane] = b;
  }
  __syncthreads();
  if (d >= s.live) return;
  scores[s.score_offset + (int64_t)head * s.live + d] = ink2g_attn_score(
      qs, s.keys, s.capacity, s.position, d, RaggedKvHeads * RaggedDim,
      head / (RaggedHeads / RaggedKvHeads), RaggedDim, RaggedExtent, masked, bias - start,
      1.0 / sqrt((double)RaggedDim));
}

__global__ void ragged_q8_fold(SessionViews views, const float* sink, double* scores, float* out) {
  const int row = blockIdx.z, head = blockIdx.y, channel = threadIdx.x;
  const SessionView s = views.slots[row];
  const int query = row * RaggedHeads + head;
  double* sc = scores + s.score_offset + (int64_t)head * s.live;
  __shared__ double sh[8];
  const double den = ink2g_attn_normalize(sc, s.live, sink[query], sh);
  if (channel < RaggedDim) {
    const int kvhead = head / (RaggedHeads / RaggedKvHeads);
    const double sum = ink2g_ordered_value_sum(sc, s.values, s.capacity, s.position, s.live,
                                               RaggedKvHeads * RaggedDim, kvhead * RaggedDim + channel);
    out[query * RaggedDim + channel] = (float)(sum / den);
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
