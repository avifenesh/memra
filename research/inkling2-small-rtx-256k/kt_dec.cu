// Decode attention cost at long context through the engine's scheduled Q8 entry point.
#include "inkling2_gpu.cu"
#include <cstdio>
#include <vector>
#include <random>
int main() {
  const int heads = 48, kvh = 8, rank = 16, extent = 1024, dim = 128;
  std::mt19937 g(3); std::normal_distribution<float> N(0, 1);
  for (long L : {8192L, 32768L, 131072L, 262144L}) {
    const int64_t cap = L + 16;
    Ink2gQ8Group *dK, *dV; cudaMalloc(&dK, cap * 32 * sizeof(Ink2gQ8Group)); cudaMalloc(&dV, cap * 32 * sizeof(Ink2gQ8Group));
    cudaMemset(dK, 1, cap * 32 * sizeof(Ink2gQ8Group)); cudaMemset(dV, 1, cap * 32 * sizeof(Ink2gQ8Group));
    std::vector<float> q(heads * dim), rel(heads * rank), tab(rank * extent), sk(heads);
    for (auto& v : q) v = N(g); for (auto& v : rel) v = N(g) * .3f; for (auto& v : tab) v = N(g) * .3f; for (auto& v : sk) v = N(g);
    float *dq, *dr, *dt, *ds, *out; double* scr;
    auto up = [](std::vector<float>& v, float** d) { cudaMalloc(d, v.size() * 4); cudaMemcpy(*d, v.data(), v.size() * 4, cudaMemcpyHostToDevice); };
    up(q, &dq); up(rel, &dr); up(tab, &dt); up(sk, &ds); cudaMalloc(&out, heads * dim * 4);
    const size_t words = (size_t)heads * (L + 1024) * 2; cudaMalloc(&scr, words * 8);
    struct V { const char* name; int chunk, online, integer; };
    for (V v : {V{"default", 0, 0, 0}, V{"value_chunk512", 512, 0, 0}, V{"online_q8", 0, 1, 0}, V{"integer_scores", 0, 0, 1}}) {
      cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float t = 0; int rc = 0;
      for (int it = 0; it < 6; ++it) {
        if (it == 1) cudaEventRecord(a);
        rc = memra_ink2g_attn_kv_planes_scheduled(dq, dr, dt, ds, dK, dV, cap, nullptr, L - 1, 0, extent, 0, out, 1, heads, kvh, dim, rank,
               scr, words, 8, 8, v.chunk, v.online, v.integer, 0, 0, nullptr);
      }
      cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t, a, b);
      printf("L=%7ld %-15s rc=%d %.3f ms/layer -> x8 global layers = %.2f ms/step  (KV %.0f MB read)\n", L, v.name, rc, t / 5, 8 * t / 5, L * 2 * 32 * 34 / 1e6);
    }
    cudaFree(dK); cudaFree(dV); cudaFree(scr); cudaFree(dq); cudaFree(dr); cudaFree(dt); cudaFree(ds); cudaFree(out);
  }
}
