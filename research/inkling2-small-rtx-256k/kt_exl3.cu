// Standalone check: EXL3 CUDA-core grouped product vs tensor-core group MMA on one real expert plane.
#include "exl3_mcg.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <fstream>
__global__ void mma_wrap(const uint32_t* raw, const float* x, float* y, int k, int n, int m) {
  __shared__ __align__(16) __half As[MMA_MT][MMA_LD];
  routed_group_mma_rows<3, true>(raw, x, y, k, n, 0, m, As);
}
__global__ void ref_wrap(const uint32_t* raw, const float* x, float* y, int k, int n, int m) {
  __shared__ float partial[4][8][16];
  grouped_product_rows<3, 4, true>(raw, x, y, k, n, blockIdx.y * 4, min((int)(blockIdx.y * 4 + 4), m), partial);
}
int main(int argc, char** argv) {
  const char* f = argv[1]; long off = atol(argv[2]); const int k = 4608, n = 2304;
  const size_t words = (size_t)(k / 16) * (n / 16) * 24;
  std::vector<uint32_t> raw(words);
  std::ifstream in(f, std::ios::binary); in.seekg(off); in.read((char*)raw.data(), words * 4);
  uint32_t* draw; cudaMalloc(&draw, words * 4); cudaMemcpy(draw, raw.data(), words * 4, cudaMemcpyHostToDevice);
  for (int m : {64, 256, 1024, 4096, 8192}) {
    std::vector<float> x((size_t)m * k); srand(1);
    for (auto& v : x) v = ((rand() / (float)RAND_MAX) - 0.5f) * 2.f;
    float *dx, *dy0, *dy1; cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy0, (size_t)m * n * 4); cudaMalloc(&dy1, (size_t)m * n * 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float t0, t1;
    ref_wrap<<<dim3(n / 16, (m + 3) / 4), 256>>>(draw, dx, dy0, k, n, m);
    cudaEventRecord(a); for (int r = 0; r < 5; ++r) ref_wrap<<<dim3(n / 16, (m + 3) / 4), 256>>>(draw, dx, dy0, k, n, m); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t0, a, b); t0 /= 5;
    mma_wrap<<<dim3(n / 64, 1), 128>>>(draw, dx, dy1, k, n, m);
    cudaEventRecord(a); for (int r = 0; r < 5; ++r) mma_wrap<<<dim3(n / 64, 1), 128>>>(draw, dx, dy1, k, n, m); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t1, a, b); t1 /= 5;
    std::vector<float> y0((size_t)m * n), y1((size_t)m * n);
    cudaMemcpy(y0.data(), dy0, y0.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost);
    double maxref = 0, maxerr = 0, se = 0, sr = 0;
    for (size_t i = 0; i < y0.size(); ++i) { maxref = fmax(maxref, fabs(y0[i])); maxerr = fmax(maxerr, fabs(y0[i] - y1[i])); se += (y0[i]-y1[i])*(y0[i]-y1[i]); sr += y0[i]*y0[i]; }
    const double flop = 2.0 * m * (double)k * n;
    printf("m=%5d ref %.3f ms (%.1f TFLOPS)  mma %.3f ms (%.1f TFLOPS)  speedup %.1fx  max|ref|=%.3g max_err=%.3g rel_rms=%.2e  err=%s\n",
           m, t0, flop / t0 / 1e9, t1, flop / t1 / 1e9, t0 / t1, maxref, maxerr, sqrt(se / sr), cudaGetErrorString(cudaGetLastError()));
    cudaFree(dx); cudaFree(dy0); cudaFree(dy1);
  }
}
