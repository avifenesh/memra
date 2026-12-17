// sm_89 shared-address characterization: which forms of shared access work on this box.
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>
#ifdef LAUNDER
__device__ __forceinline__ uint32_t sa(const void* p){ asm volatile("mov.b64 %0, %0;" : "+l"(p)); return (uint32_t)__cvta_generic_to_shared(p); }
#else
__device__ __forceinline__ uint32_t sa(const void* p){ return (uint32_t)__cvta_generic_to_shared(p); }
#endif
template<int MODE> __global__ void k(unsigned* out){
  extern __shared__ __align__(16) unsigned char dyn[];
  __shared__ __align__(16) unsigned stat[2048];
  unsigned* s = (MODE & 1) ? stat : (unsigned*)dyn;
  for (int i = threadIdx.x; i < 2048; i += blockDim.x) s[i] = i;
  __syncthreads();
  const unsigned* xs = s + (threadIdx.x % 16) * 8 + (threadIdx.x / 16) * 4;
  unsigned a=0;
  if (MODE >> 1 == 0) { unsigned b,c,d; asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a),"=r"(b),"=r"(c),"=r"(d) : "r"(sa(xs))); }
  else if (MODE >> 1 == 1) { asm volatile("ld.shared.u32 %0, [%1];" : "=r"(a) : "r"(sa(xs))); }
  else { a = *(volatile const unsigned*)xs; }
  out[threadIdx.x] = a; out[32 + threadIdx.x] = sa(xs);
}
template<int M> void run(const char* n){
  unsigned* d; cudaMalloc(&d, 256); cudaFuncSetAttribute(k<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, 16384);
  k<M><<<1,32,16384>>>(d); cudaError_t e = cudaDeviceSynchronize(); unsigned h[64]={0}; if(!e) cudaMemcpy(h,d,256,cudaMemcpyDeviceToHost);
  printf("%-22s %-40s v0=%u sa0=0x%x\n", n, cudaGetErrorString(e), h[0], h[32]); if (e) { cudaDeviceReset(); }
}
int main(int c, char** v){ int m = atoi(v[1]); const char* n[] = {"dyn ldmatrix","static ldmatrix","dyn ld.shared(cvta)","static ld.shared(cvta)","dyn generic load","static generic load"};
  switch(m){case 0: run<0>(n[0]);break; case 1: run<1>(n[1]);break; case 2: run<2>(n[2]);break; case 3: run<3>(n[3]);break; case 4: run<4>(n[4]);break; case 5: run<5>(n[5]);break;} }
