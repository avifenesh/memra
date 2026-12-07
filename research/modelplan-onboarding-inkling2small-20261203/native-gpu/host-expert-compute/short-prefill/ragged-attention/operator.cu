// Compile with the native Inkling implementation so both arms use identical Q8 arithmetic.
#include "inkling2_gpu.cu"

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

extern "C" int memra_trial_ragged_q8(int joint, int fold, int separate_control_scores,
    int rows, const void* raw_slots, const float* q, const float* rel, const float* table,
    const float* sink, int masked, double* scores, size_t words, float* out, void* raw_stream) {
  const auto* slots = static_cast<const SessionView*>(raw_slots);
  if (!slots || !q || !rel || !table || !sink || !scores || !out || rows < 1 || rows > MaxSessions) return -1;
  SessionViews views{};
  int largest = 0;
  size_t used = 0;
  for (int i = 0; i < rows; ++i) {
    const SessionView s = slots[i];
    if (!s.keys || !s.values || s.position < 0 || s.capacity < 1 || s.window < 0 ||
        (s.window ? s.window > s.capacity : s.position >= s.capacity) ||
        s.live < 1 || s.live != (s.window ? min(s.position + 1, (int64_t)s.window) : s.position + 1) ||
        s.score_offset != (int64_t)used) return -2;
    used += (size_t)s.live * RaggedHeads;
    largest = max(largest, s.live);
    views.slots[i] = s;
  }
  if (words < (joint || separate_control_scores ? used : (size_t)largest * RaggedHeads)) return -3;
  auto stream = (cudaStream_t)raw_stream;
  if (joint) {
    ragged_q8_scores<<<dim3((largest - 1) / INK2G_SC_KEYS + 1, RaggedHeads, rows), INK2G_SC_KEYS, 0, stream>>>(
        views, q, rel, table, masked, scores);
    if (int rc = ink2g_rc()) return rc;
    if (fold) ragged_q8_fold<<<dim3(1, RaggedHeads, rows), 256, 0, stream>>>(views, sink, scores, out);
    return ink2g_rc();
  }
  for (int i = 0; i < rows; ++i) {
    const SessionView s = views.slots[i];
    const size_t base = i * RaggedHeads;
    double* sc = scores + (separate_control_scores ? s.score_offset : 0);
    ink2g_attn_scores_kernel<true><<<dim3((s.live - 1) / INK2G_SC_KEYS + 1, RaggedHeads), INK2G_SC_KEYS, 0, stream>>>(
        q + base * RaggedDim, rel + base * RaggedRank, table, s.keys, s.capacity, nullptr, s.position,
        s.window, RaggedExtent, masked, sc, s.live, RaggedHeads, RaggedKvHeads, RaggedDim, RaggedRank);
    if (int rc = ink2g_rc()) return rc;
    if (fold) {
      ink2g_attn_fold_kernel<true><<<dim3(1, RaggedHeads), 256, 0, stream>>>(
          sink + base, s.values, s.capacity, nullptr, s.position, s.window, sc, s.live,
          out + base * RaggedDim, RaggedHeads, RaggedKvHeads, RaggedDim);
      if (int rc = ink2g_rc()) return rc;
    }
  }
  return 0;
}
