// Single-row EXL3 product on a real 2-bit MCG plane: existing kernel vs memory roofline.
#include "exl3_mcg.cu"
#include <cstdio>
#include <vector>
#include <fstream>
template <int B, bool M>
__global__ void __launch_bounds__(256, 4) ilp_kernel(const uint32_t *raw, const float *x, float *y, int k, int n) {
  product_warp_layout_ilp<B, M>(raw, x, y, k, n, 0, blockIdx.x);
}
template <int B, bool M>
__global__ void __launch_bounds__(256, 4) old_kernel(const uint32_t *raw, const float *x, float *y, int k, int n) {
  product_warp_layout<B, M>(raw, x, y, k, n, 0, blockIdx.x);
}
template <int B, int R, bool M, bool I>
__global__ void __launch_bounds__(256, 4) grp_kernel(const uint32_t *raw, const float *x, float *y, int k, int n, int rows) {
  __shared__ float partial[4][8][16];
  if (I) grouped_product_rows_ilp<B, R, M>(raw, x, y, k, n, 0, rows, partial);
  else grouped_product_rows<B, R, M>(raw, x, y, k, n, 0, rows, partial);
}
int main(int argc, char** argv) {
  const char* f = argv[1]; long off = atol(argv[2]); const int k = 4608, n = 2304, B = 2;
  const size_t words = (size_t)(k / 16) * (n / 16) * 8 * B;
  std::vector<uint32_t> raw(words); std::ifstream in(f, std::ios::binary); in.seekg(off); in.read((char*)raw.data(), words * 4);
  // 8 copies (8 experts) to defeat L2 reuse
  uint32_t* d; cudaMalloc(&d, words * 4 * 64); for (int e = 0; e < 64; ++e) cudaMemcpy(d + e * words, raw.data(), words * 4, cudaMemcpyHostToDevice);
  float *x, *y; cudaMalloc(&x, k * 4); cudaMalloc(&y, n * 4 * 64); { std::vector<float> hx(k); for (int i = 0; i < k; ++i) hx[i] = sinf(i * 0.37f); cudaMemcpy(x, hx.data(), k * 4, cudaMemcpyHostToDevice); }
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float t;
  for (int warp = 0; warp < 2; ++warp) {
    cudaEventRecord(a);
    for (int r = 0; r < 64; ++r) product<B, false><<<dim3(n / 16, 1), 256>>>(d + (r % 64) * words, x, y + (r % 64) * n, k, n, warp);
    cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t, a, b);
    printf("warp_layout=%d: %.2f us per 4608x2304 2-bit projection, %.0f GB/s of trellis\n", warp, t * 1000 / 64, words * 4 * 64 / (t * 1e6));
  }
  float *y2; cudaMalloc(&y2, n * 4 * 64);
  cudaEventRecord(a);
  for (int r = 0; r < 64; ++r) old_kernel<B, false><<<n / 16, 256>>>(d + r * words, x, y + r * n, k, n);
  cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t, a, b);
  printf("old: %.2f us\n", t * 1000 / 64);
  cudaEventRecord(a);
  for (int r = 0; r < 64; ++r) ilp_kernel<B, false><<<n / 16, 256>>>(d + r * words, x, y2 + r * n, k, n);
  cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t, a, b);
  printf("ilp: %.2f us (%.0f GB/s)\n", t * 1000 / 64, words * 4 / (t * 1e6 / 64));
  std::vector<float> h1(n * 64), h2(n * 64); cudaMemcpy(h1.data(), y, h1.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h2.data(), y2, h2.size() * 4, cudaMemcpyDeviceToHost);
  int diff = 0; for (size_t i = 0; i < h1.size(); ++i) diff += memcmp(&h1[i], &h2[i], 4) != 0;
  printf("bitwise differing outputs: %d of %zu\n", diff, h1.size());
  float *xr; cudaMalloc(&xr, k * 4 * 4); for (int r = 0; r < 4; ++r) cudaMemcpy(xr + r * k, x, k * 4, cudaMemcpyDeviceToDevice);
  for (int rows : {2, 4}) {
    for (int ilpv = 0; ilpv < 2; ++ilpv) {
      cudaEventRecord(a);
      for (int r = 0; r < 64; ++r) {
        if (rows == 2) { if (ilpv) grp_kernel<B, 2, false, true><<<n / 16, 256>>>(d + r * words, xr, (ilpv ? y2 : y) + r * n * 0, k, n, 2); else grp_kernel<B, 2, false, false><<<n / 16, 256>>>(d + r * words, xr, y, k, n, 2); }
        else { if (ilpv) grp_kernel<B, 4, false, true><<<n / 16, 256>>>(d + r * words, xr, y2, k, n, 4); else grp_kernel<B, 4, false, false><<<n / 16, 256>>>(d + r * words, xr, y, k, n, 4); }
      }
      cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t, a, b);
      printf("rows=%d %s: %.2f us\n", rows, ilpv ? "ilp" : "old", t * 1000 / 64);
    }
    std::vector<float> g1(n * rows), g2(n * rows); cudaMemcpy(g1.data(), y, g1.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(g2.data(), y2, g2.size() * 4, cudaMemcpyDeviceToHost);
    int dd = 0; for (size_t i = 0; i < g1.size(); ++i) dd += memcmp(&g1[i], &g2[i], 4) != 0;
    printf("rows=%d bitwise differing: %d\n", rows, dd);
  }
}
