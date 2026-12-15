// Compare independent tile loads without changing per-lane FMA or warp order.
#include "exl3_mcg.cu"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(x) do { auto err=(x); if(err!=cudaSuccess){ fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(err)); exit(1); } } while(0)

template<int Bits, int Rows, int ILP>
__global__ void head_pipeline(const uint32_t *raw, const float *x, float *y, int k, int n) {
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned col = lane % 16, base = (lane / 16) * 8;
  constexpr int words = Bits * 8;
  __shared__ uint32_t buf[ILP][8][words];
  __shared__ float partial[Rows][8][16];
  float sum[Rows] = {};
  for (unsigned tile = warp; tile < k / 16; tile += ILP * 8) {
    uint32_t a[ILP], b[ILP];
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
      unsigned u = tile + i*8;
      if (u >= k/16) break;
      const auto p = raw + (static_cast<size_t>(u)*(n/16) + blockIdx.x)*words;
      a[i] = __ldcs(p+lane);
      if (lane+32 < words) b[i] = __ldcs(p+lane+32);
    }
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
      if (tile+i*8 >= k/16) break;
      buf[i][warp][lane] = a[i];
      if (lane+32 < words) buf[i][warp][lane+32] = b[i];
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
      unsigned u = tile + i*8;
      if (u >= k/16) break;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float w = weight<Bits, true>(buf[i][warp], base+j, col);
#pragma unroll
        for (int r = 0; r < Rows; ++r)
          sum[r] = fmaf(w, x[r*k + u*16 + base+j], sum[r]);
      }
    }
    __syncwarp();
  }
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    sum[r] += __shfl_xor_sync(0xffffffff, sum[r], 16);
    if (lane < 16) partial[r][warp][col] = sum[r];
  }
  __syncthreads();
  if (tid < 16 * Rows) {
    float a = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) a += partial[tid / 16][w][col];
    y[(tid / 16) * n + blockIdx.x * 16 + col] = a;
  }
}

template<int Bits, int Rows>
void probe(const uint32_t *raw, const float *x, float *y, int k, int n) {
  std::vector<float> ref(n*Rows), got(n*Rows), us[3];
  cudaEvent_t start, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  product<Bits,true><<<dim3(n/16,Rows),256>>>(raw,x,y,k,n,true);
  CHECK(cudaMemcpy(ref.data(),y,ref.size()*4,cudaMemcpyDeviceToHost));
  for (float v : ref) if (!std::isfinite(v)) exit(2);
  for (int round=0; round<12; ++round) {
    for (int i=0; i<3; ++i) {
      int arm = (i+round)%3;
      CHECK(cudaMemset(y,0xff,ref.size()*4));
      CHECK(cudaEventRecord(start));
      for (int j=0; j<10; ++j) {
        if (!arm) exl3_head_rows<Bits,Rows><<<n/16,256>>>(raw,x,y,k,n);
        if (arm==1) head_pipeline<Bits,Rows,2><<<n/16,256>>>(raw,x,y,k,n);
        if (arm==2) head_pipeline<Bits,Rows,4><<<n/16,256>>>(raw,x,y,k,n);
      }
      CHECK(cudaEventRecord(end));
      CHECK(cudaEventSynchronize(end));
      float ms;
      CHECK(cudaEventElapsedTime(&ms,start,end));
      if (round>=3) us[arm].push_back(ms*100);
      CHECK(cudaMemcpy(got.data(),y,got.size()*4,cudaMemcpyDeviceToHost));
      if (memcmp(ref.data(),got.data(),ref.size()*4)) {
        fprintf(stderr,"mismatch K%d M%d arm %d\n",Bits,Rows,arm);
        exit(3);
      }
    }
  }
  for (auto &v : us) std::sort(v.begin(),v.end());
  float a=us[0][4], b=us[1][4], c=us[2][4];
  printf("%d\t%d\t%d\t%.2f\t%.2f\t%.2f\t%.4f\t%.4f\tpass\n",Bits,Rows,k,a,b,c,a/b,a/c);
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(end));
}

int main() {
  constexpr int k=2048, n=248320;
  uint32_t *raw;
  float *x, *y;
  CHECK(cudaMalloc(&raw,n*k));
  CHECK(cudaMalloc(&x,9*k*4));
  CHECK(cudaMalloc(&y,9*n*4));
  std::vector<uint32_t> packed(n*k/4);
  uint32_t seed=133;
  for (auto &v:packed) v=seed=seed*1664525u+1013904223u;
  CHECK(cudaMemcpy(raw,packed.data(),n*k,cudaMemcpyHostToDevice));
  std::vector<float> input(9*k);
  for (int i=0; i<9*k; ++i) input[i]=sinf(i*.013f);
  CHECK(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
  puts("bits\trows\tk\tshared_us\tilp2_us\tilp4_us\tgain2\tgain4\tparity");
#define BOTH(R) probe<6,R>(raw,x,y,k,n); probe<8,R>(raw,x,y,k,n)
  BOTH(1); BOTH(2); BOTH(3); BOTH(4); BOTH(5); BOTH(8); BOTH(9);
  probe<6,3>(raw,x,y,640,1024);
  probe<8,4>(raw,x,y,640,1024);
}
