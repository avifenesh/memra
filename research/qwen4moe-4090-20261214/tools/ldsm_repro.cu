// Minimal sm_89 repro: dynamic extern __shared__ + ldmatrix via __cvta_generic_to_shared.
#include <cstdio>
#include <cstdint>
#include <cuda_runtime.h>
extern "C" __global__ void k_dyn(unsigned* out, int off_words) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  unsigned* s = (unsigned*)smem_raw;
  for (int i = threadIdx.x; i < 8192; i += blockDim.x) s[i] = i;
  __syncthreads();
  const unsigned* xs = s + off_words + (threadIdx.x % 16) * 8 + (threadIdx.x / 16) * 4;
  uint32_t addr = (uint32_t)__cvta_generic_to_shared(xs);
  unsigned a, b, c, d;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
  out[threadIdx.x * 5 + 0] = a; out[threadIdx.x * 5 + 1] = b; out[threadIdx.x * 5 + 2] = c; out[threadIdx.x * 5 + 3] = d; out[threadIdx.x * 5 + 4] = addr;
}
int main() {
  unsigned* d; cudaMalloc(&d, 32 * 5 * 4);
  cudaFuncSetAttribute(k_dyn, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
  for (int off : {0, 6144}) {
    k_dyn<<<1, 32, 65536>>>(d, off);
    cudaError_t e = cudaDeviceSynchronize();
    unsigned h[160]; cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
    printf("off %d: %s addr[0]=0x%x a[0]=%u\n", off, cudaGetErrorString(e), h[4], h[0]);
    if (e) return 1;
  }
  return 0;
}
