// Standalone check: tensor-core Q8 prefill attention vs a naive f64 reference of the same function.
#include "inkling2_gpu.cu"
#include <cstdio>
#include <vector>
#include <cmath>
#include <random>
// Reference: one thread block per (row, head); f64 math, Q8 dequant, rel bias, causal/window, sink.
__global__ void ref_attn(const float* q, const float* rel, const float* table, const float* sink,
    const Ink2gQ8Group* kc, const Ink2gQ8Group* vc, int64_t cap, int64_t pos0, int window, int extent, int masked,
    float* out, int heads, int kvh_n, int rank) {
  const int r = blockIdx.x, h = blockIdx.y, kvh = h / (heads / kvh_n);
  const int64_t pos = pos0 + r;
  const int64_t lo = window ? max((int64_t)0, pos - window + 1) : 0;
  __shared__ double accs[128]; __shared__ double mx, den;
  if (threadIdx.x == 0) { mx = sink[(int64_t)r * heads + h]; }
  __syncthreads();
  // pass 1: max (serial, small sizes)
  if (threadIdx.x == 0) {
    for (int64_t j = lo; j <= pos; ++j) {
      const int64_t d = pos - j; double s = 0;
      for (int c = 0; c < 128; ++c) { const Ink2gQ8Group& g = kc[(j % cap) * 32 + kvh * 4 + c / 32];
        s += (double)q[((int64_t)r * heads + h) * 128 + c] * (double)__half2float(g.scale) * g.codes[c % 32]; }
      s /= sqrt(128.0);
      if (d < extent) { double b = 0; for (int i = 0; i < rank; ++i) b += (double)rel[((int64_t)r * heads + h) * rank + i] * table[(int64_t)i * extent + d]; s += b; }
      else if (masked) continue;
      mx = fmax(mx, s);
    }
    den = exp(sink[(int64_t)r * heads + h] - mx);
  }
  __syncthreads();
  const int c0 = threadIdx.x; double acc = 0; double dloc = 0;
  for (int64_t j = lo; j <= pos; ++j) {
    const int64_t d = pos - j; double s = 0;
    for (int c = 0; c < 128; ++c) { const Ink2gQ8Group& g = kc[(j % cap) * 32 + kvh * 4 + c / 32];
      s += (double)q[((int64_t)r * heads + h) * 128 + c] * (double)__half2float(g.scale) * g.codes[c % 32]; }
    s /= sqrt(128.0);
    if (d < extent) { double b = 0; for (int i = 0; i < rank; ++i) b += (double)rel[((int64_t)r * heads + h) * rank + i] * table[(int64_t)i * extent + d]; s += b; }
    else if (masked) continue;
    const double p = exp(s - mx); dloc += p;
    const Ink2gQ8Group& gv = vc[(j % cap) * 32 + kvh * 4 + c0 / 32];
    acc += p * (double)__half2float(gv.scale) * gv.codes[c0 % 32];
  }
  out[((int64_t)r * heads + h) * 128 + c0] = (float)(acc / (dloc + den));
}
int main() {
  const int heads = 48, kvh = 8, rank = 16, extent = 1024;
  std::mt19937 g(7); std::normal_distribution<float> N(0, 1);
  struct Case { int64_t pos0; int rows; int window; int masked; };
  for (Case cs : {Case{0, 512, 0, 0}, Case{3000, 256, 0, 0}, Case{1500, 300, 1024, 1}, Case{0, 1024, 1024, 1}}) {
    const int64_t keys = cs.pos0 + cs.rows, cap = keys + 64;
    std::vector<Ink2gQ8Group> K(cap * 32), V(cap * 32);
    for (auto* P : {&K, &V}) for (auto& grp : *P) { grp.scale = __float2half(0.02f + 0.01f * fabsf(N(g))); for (int i = 0; i < 32; ++i) grp.codes[i] = (int8_t)std::max(-127, std::min(127, (int)lrintf(N(g) * 40))); }
    std::vector<float> q((size_t)cs.rows * heads * 128), rel((size_t)cs.rows * heads * rank), tab((size_t)rank * extent), sk((size_t)cs.rows * heads);
    for (auto& v : q) v = N(g); for (auto& v : rel) v = N(g) * 0.3f; for (auto& v : tab) v = N(g) * 0.3f; for (auto& v : sk) v = N(g);
    Ink2gQ8Group *dK, *dV; float *dq, *drel, *dtab, *dsk, *o0, *o1;
    cudaMalloc(&dK, K.size() * sizeof(Ink2gQ8Group)); cudaMalloc(&dV, V.size() * sizeof(Ink2gQ8Group));
    cudaMemcpy(dK, K.data(), K.size() * sizeof(Ink2gQ8Group), cudaMemcpyHostToDevice); cudaMemcpy(dV, V.data(), V.size() * sizeof(Ink2gQ8Group), cudaMemcpyHostToDevice);
    auto up = [](std::vector<float>& v, float** d) { cudaMalloc(d, v.size() * 4); cudaMemcpy(*d, v.data(), v.size() * 4, cudaMemcpyHostToDevice); };
    up(q, &dq); up(rel, &drel); up(tab, &dtab); up(sk, &dsk);
    const size_t on = (size_t)cs.rows * heads * 128; cudaMalloc(&o0, on * 4); cudaMalloc(&o1, on * 4);
    ref_attn<<<dim3(cs.rows, heads), 128>>>(dq, drel, dtab, dsk, dK, dV, cap, cs.pos0, cs.window, extent, cs.masked, o0, heads, kvh, rank);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float t;
    cudaEventRecord(a);
    ink2g_fa_q8_prefill<<<dim3((cs.rows + FA_BR - 1) / FA_BR, heads), 128>>>(dq, drel, dtab, dsk, dK, dV, cap, cs.pos0, cs.window, extent, cs.masked, o1, cs.rows, heads, kvh, rank);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t, a, b);
    std::vector<float> y0(on), y1(on); cudaMemcpy(y0.data(), o0, on * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y1.data(), o1, on * 4, cudaMemcpyDeviceToHost);
    double me = 0, mr = 0, se = 0, sr = 0; for (size_t i = 0; i < on; ++i) { me = fmax(me, fabs(y0[i] - y1[i])); mr = fmax(mr, fabs(y0[i])); se += (y0[i]-y1[i])*(y0[i]-y1[i]); sr += y0[i]*y0[i]; }
    printf("pos0=%ld rows=%d window=%d masked=%d: fa %.3f ms max|ref|=%.3g max_err=%.3g rel_rms=%.2e %s\n", (long)cs.pos0, cs.rows, cs.window, cs.masked, t, mr, me, sqrt(se / sr), cudaGetErrorString(cudaGetLastError()));
  }
}
