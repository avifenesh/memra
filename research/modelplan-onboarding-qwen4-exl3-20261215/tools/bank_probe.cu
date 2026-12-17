// Fresh expert slabs per launch. Compare the actual bank kernel with a short
// row path in both orders, using identical real-model matrix dimensions.
#include "exl3_mcg.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <algorithm>

template<int R, int ILP>
__global__ void bank_ilp(const Exl3Plane *planes, const uint32_t *ids,
                         int part, const float *x, float *y, int k, int n) {
  constexpr unsigned words = 4 * R;
  __shared__ float partial[8][16];
  const unsigned tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const unsigned row = blockIdx.y, col = blockIdx.x;
  const auto raw = planes[3 * ids[row] + part].raw;
  const unsigned start = (lane * words + words * 32 - 16) % (words * 32);
  const unsigned w0 = start / 32, w1 = (w0 + 1) % words, w2 = (w0 + 2) % words;
  float sum[2] = {};
  for (unsigned base = warp; base < k / 16; base += 8 * ILP) {
    uint32_t hi[ILP], mid[ILP], lo[ILP];
    float2 a[ILP], b[ILP];
#pragma unroll
    for (unsigned j = 0; j < ILP; ++j) {
      unsigned i = base + 8 * j;
      const auto p = raw + (static_cast<size_t>(i) * (n / 16) + col) * words;
      const auto v = x + row * k + i * 16 + 2 * (lane % 4);
      hi[j] = __ldcs(p + w0);
      mid[j] = __ldcs(p + w1);
      if constexpr (R != 8) lo[j] = __ldcs(p + w2);
      a[j] = *reinterpret_cast<const float2 *>(v);
      b[j] = *reinterpret_cast<const float2 *>(v + 8);
    }
#pragma unroll
    for (unsigned j = 0; j < ILP; ++j) {
      unsigned u = __funnelshift_l(mid[j], hi[j], start % 32);
      unsigned v;
      if constexpr (R == 8) v = mid[j] << 16;
      else v = __funnelshift_l(lo[j], mid[j], start % 32);
      const float xv[] = {a[j].x, a[j].y, b[j].x, b[j].y};
#pragma unroll
      for (unsigned i = 0; i < 8; ++i) {
        const unsigned shift = (i + 1) * R / 2;
        uint32_t code = shift < 32 ? __funnelshift_l(v, u, shift) >> 16 : (v << (shift - 32)) >> 16;
        sum[i / 4] = fmaf(decode_codeword<true>(code), xv[i % 4], sum[i / 4]);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < 2; ++j) {
    float a = sum[j];
    a += __shfl_down_sync(0xffffffff, a, 2);
    a += __shfl_down_sync(0xffffffff, a, 1);
    if (!(lane & 3)) partial[warp][lane / 4 + 8 * j] = a;
  }
  __syncthreads();
  if (tid < 16) {
    float a = 0.f;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) a += partial[w][tid];
    y[row * n + col * 16 + tid] = a;
  }
}

#define CHECK(x) do { auto err=(x); if(err!=cudaSuccess){ fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(err)); exit(1); } } while(0)
template<int R, int ILP>
void bench(int k, int n, int rows, Exl3Plane *bank, uint32_t *ids, float *x, float *y) {
    if(k % (128*ILP)) std::abort();
    const int cells=rows*8*n, reps=32/rows;
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    std::vector<float> ref(cells*reps),got(cells*reps);
    std::vector<float> us[2];
    for (int round=0;round<12;round++) {
        for (int i=0;i<2;i++) {
            int test=i^(round%2);
            CHECK(cudaEventRecord(start));
            for(int rep=0;rep<reps;rep++) {
                dim3 grid(n/16,8*rows);
                auto route=ids+8*rows*rep;
                auto out=y+cells*rep;
                if constexpr (ILP==4) {
                    if (test) exl3_bank_ilp<R,4><<<grid,256>>>(bank,route,0,x,out,k,n);
                    else exl3_bank_product<R><<<grid,256>>>(bank,route,0,x,out,k,n);
                } else if (test) bank_ilp<R,ILP><<<grid,256>>>(bank,route,0,x,out,k,n);
                else exl3_bank_product<R><<<grid,256>>>(bank,route,0,x,out,k,n);
            }
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,end));
            if (round>=2) us[test].push_back(ms*1000/reps);
            CHECK(cudaMemcpy(test?got.data():ref.data(),y,cells*reps*4,cudaMemcpyDeviceToHost));
        }
        if (memcmp(ref.data(),got.data(),cells*reps*4)) {
            std::vector<float> check(cells*reps);
            for(int rep=0;rep<reps;rep++)
                bank_ilp<R,ILP><<<dim3(n/16,8*rows),256>>>(bank,ids+8*rows*rep,0,x,y+cells*rep,k,n);
            CHECK(cudaMemcpy(check.data(),y,cells*reps*4,cudaMemcpyDeviceToHost));
            int failed=0;
            for(int j=0;j<cells*reps;j++)
                if(memcmp(&ref[j],&got[j],4) && failed++<6)
                    fprintf(stderr,"idx %d base %a integrated %a probe %a\n",j,ref[j],got[j],check[j]);
            fprintf(stderr,"mismatch R%d M%d round %d failed %d\n",R,rows,round,failed);
            exit(2);
        }
    }
    for (auto &v:us) std::sort(v.begin(),v.end());
    printf("R%d k%d n%d rows%d ILP%d direct_us %.3f test_us %.3f gain %.3fx identical %d\n",R,k,n,rows,ILP,us[0][5],us[1][5],us[0][5]/us[1][5],cells*reps);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}

int main(){
    constexpr int words=2048*512*5/32;
    uint32_t *raw,*ids;
    float *x,*y;
    Exl3Plane *bank;
    CHECK(cudaMalloc(&raw,256*words*4));
    CHECK(cudaMalloc(&ids,256*4));
    CHECK(cudaMalloc(&bank,256*3*sizeof(Exl3Plane)));
    CHECK(cudaMalloc(&x,256*2048*4));
    CHECK(cudaMalloc(&y,256*2048*4));
    std::vector<uint32_t> data(256*words),routes(256);
    std::vector<Exl3Plane> planes(256*3);
    uint32_t seed=133;
    for (auto &v:data) v=seed=seed*1664525u+1013904223u;
    for(int i=0;i<256;i++){
        planes[i*3].raw = raw+i*words;
        routes[i] = (i*127+91)%256;
    }
    CHECK(cudaMemcpy(raw,data.data(),data.size()*4,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(bank,planes.data(),planes.size()*sizeof(Exl3Plane),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(ids,routes.data(),256*4,cudaMemcpyHostToDevice));
    std::vector<float> in(256*2048);
    for(int i=0;i<256*2048;i++) in[i]=sinf(i*.013f);
    CHECK(cudaMemcpy(x,in.data(),in.size()*4,cudaMemcpyHostToDevice));
    for(int m:{1, 3, 32}){
#define PAIR(R,K,N) bench<R,2>(K,N,m,bank,ids,x,y); bench<R,4>(K,N,m,bank,ids,x,y)
        PAIR(7,2048,512);
        PAIR(8,2048,512);
        PAIR(10,2048,512);
        PAIR(8,512,2048);
        PAIR(10,512,2048);
#undef PAIR
    }
}
