#include "inkling2_gpu.cu"
#include <cstdio>
#include <vector>
#include <random>
#include <cmath>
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
  std::mt19937 g(5); std::normal_distribution<float> N(0, 1);
  // window layers: 1024-key window, masked beyond, ring capacity smaller than the position
  for (long P : {700L, 5000L, 9000L}) {
    const int W = 1024; const int64_t cap = 1024 + 128, pos = P - 1;
    std::vector<Ink2gQ8Group> K(cap * 32), V(cap * 32);
    for (auto* Pp : {&K, &V}) for (auto& grp : *Pp) { grp.scale = __float2half(0.02f + 0.01f * fabsf(N(g))); for (int i = 0; i < 32; ++i) grp.codes[i] = (int8_t)std::max(-127, std::min(127, (int)lrintf(N(g) * 40))); }
    std::vector<float> q(heads * 128), rel(heads * rank), tab(rank * W), sk(heads);
    for (auto& v : q) v = N(g); for (auto& v : rel) v = N(g) * .3f; for (auto& v : tab) v = N(g) * .3f; for (auto& v : sk) v = N(g);
    Ink2gQ8Group *dK, *dV; float *dq, *dr, *dt, *ds, *o0, *o1, *part;
    cudaMalloc(&dK, K.size() * sizeof(Ink2gQ8Group)); cudaMalloc(&dV, V.size() * sizeof(Ink2gQ8Group));
    cudaMemcpy(dK, K.data(), K.size() * sizeof(Ink2gQ8Group), cudaMemcpyHostToDevice); cudaMemcpy(dV, V.data(), V.size() * sizeof(Ink2gQ8Group), cudaMemcpyHostToDevice);
    auto up = [](std::vector<float>& v, float** d) { cudaMalloc(d, v.size() * 4); cudaMemcpy(*d, v.data(), v.size() * 4, cudaMemcpyHostToDevice); };
    up(q, &dq); up(rel, &dr); up(tab, &dt); up(sk, &ds); cudaMalloc(&o0, heads * 128 * 4); cudaMalloc(&o1, heads * 128 * 4);
    const int splits = 8; const int64_t per = 128; cudaMalloc(&part, (size_t)splits * kvh * 6 * 130 * 4);
    ref_attn<<<dim3(1, heads), 128>>>(dq, dr, dt, ds, dK, dV, cap, pos, W, W, 1, o0, heads, kvh, rank);
    ink2g_fd_q8_partial_raw<<<dim3(splits, kvh), 256>>>(dq, dr, dt, dK, dV, cap, nullptr, pos, W, 1, heads, kvh, rank, per, part, W);
    ink2g_fd_q8_combine<<<heads, 128>>>(part, ds, splits, heads, kvh, o1);
    std::vector<float> y0(heads * 128), y1(heads * 128); cudaMemcpy(y0.data(), o0, y0.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y1.data(), o1, y1.size() * 4, cudaMemcpyDeviceToHost);
    double me = 0, mr = 0; for (size_t i = 0; i < y0.size(); ++i) { me = fmax(me, fabs(y0[i] - y1[i])); mr = fmax(mr, fabs(y0[i])); }
    printf("window pos=%ld: max|ref|=%.3g max_err=%.3g %s\n", (long)pos, mr, me, cudaGetErrorString(cudaGetLastError()));
  }
  for (long L : {3000L, 8192L, 32768L, 131072L, 262144L}) {
    const int64_t cap = L + 16, pos = L - 1;
    std::vector<Ink2gQ8Group> K(cap * 32), V(cap * 32);
    for (auto* P : {&K, &V}) for (auto& grp : *P) { grp.scale = __float2half(0.02f + 0.01f * fabsf(N(g))); for (int i = 0; i < 32; ++i) grp.codes[i] = (int8_t)std::max(-127, std::min(127, (int)lrintf(N(g) * 40))); }
    std::vector<float> q(heads * 128), rel(heads * rank), tab(rank * extent), sk(heads);
    for (auto& v : q) v = N(g); for (auto& v : rel) v = N(g) * .3f; for (auto& v : tab) v = N(g) * .3f; for (auto& v : sk) v = N(g);
    Ink2gQ8Group *dK, *dV; float *dq, *dr, *dt, *ds, *o0, *o1, *part;
    cudaMalloc(&dK, K.size() * sizeof(Ink2gQ8Group)); cudaMalloc(&dV, V.size() * sizeof(Ink2gQ8Group));
    cudaMemcpy(dK, K.data(), K.size() * sizeof(Ink2gQ8Group), cudaMemcpyHostToDevice); cudaMemcpy(dV, V.data(), V.size() * sizeof(Ink2gQ8Group), cudaMemcpyHostToDevice);
    auto up = [](std::vector<float>& v, float** d) { cudaMalloc(d, v.size() * 4); cudaMemcpy(*d, v.data(), v.size() * 4, cudaMemcpyHostToDevice); };
    up(q, &dq); up(rel, &dr); up(tab, &dt); up(sk, &ds); cudaMalloc(&o0, heads * 128 * 4); cudaMalloc(&o1, heads * 128 * 4);
    const int64_t per = std::max<int64_t>(FD_T * 4, ((L + 255) / 256 + FD_T - 1) / FD_T * FD_T);
    const int splits = (int)((L + per - 1) / per);
    cudaMalloc(&part, (size_t)splits * kvh * 6 * 130 * 4);
    if (L <= 32768) ref_attn<<<dim3(1, heads), 128>>>(dq, dr, dt, ds, dK, dV, cap, pos, 0, extent, 0, o0, heads, kvh, rank);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float t;
    float traw = 0;
    for (int it = 0; it < 6; ++it) {
      if (it == 1) cudaEventRecord(a);
      ink2g_fd_q8_partial<<<dim3(splits, kvh), 256>>>(dq, dr, dt, dK, dV, cap, nullptr, pos, extent, 0, heads, kvh, rank, per, part);
      ink2g_fd_q8_combine<<<heads, 128>>>(part, ds, splits, heads, kvh, o1);
    }
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t, a, b); t /= 5;
    for (int it = 0; it < 6; ++it) {
      if (it == 1) cudaEventRecord(a);
      ink2g_fd_q8_partial_raw<<<dim3(splits, kvh), 256>>>(dq, dr, dt, dK, dV, cap, nullptr, pos, extent, 0, heads, kvh, rank, per, part);
      ink2g_fd_q8_combine<<<heads, 128>>>(part, ds, splits, heads, kvh, o1);
    }
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&traw, a, b); traw /= 5;
    printf("   raw variant %.3f ms/layer (%.0f GB/s)\n", traw, L * 2 * 32 * 34 / (traw * 1e6));
    double me = 0, mr = 0;
    if (L <= 32768) { std::vector<float> y0(heads * 128), y1(heads * 128); cudaMemcpy(y0.data(), o0, y0.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y1.data(), o1, y1.size() * 4, cudaMemcpyDeviceToHost);
      for (size_t i = 0; i < y0.size(); ++i) { me = fmax(me, fabs(y0[i] - y1[i])); mr = fmax(mr, fabs(y0[i])); } }
    printf("L=%7ld splits=%d fd %.3f ms/layer -> x8 = %.2f ms/step (%.0f GB/s)  max|ref|=%.3g max_err=%.3g %s\n", L, splits, t, 8 * t, L * 2 * 32 * 34 / (t * 1e6), mr, me, cudaGetErrorString(cudaGetLastError()));
    cudaFree(dK); cudaFree(dV); cudaFree(part); cudaFree(dq); cudaFree(dr); cudaFree(dt); cudaFree(ds); cudaFree(o0); cudaFree(o1);
  }
}
