// Synthetic Qwen4 head: enforce full F32 bit parity against the direct product.
#include "exl3_mcg.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#include <algorithm>

#define CHECK(x) do { auto err=(x); if(err!=cudaSuccess){ fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(err)); exit(1); } } while(0)
template<int Bits,int Rows>
void probe(const uint32_t *raw,const float *x,float *y,int k,int n) {
    cudaEvent_t start,end;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&end));
    std::vector<float> ref(n*Rows),got(n*Rows);
    std::vector<float> us[2];
    for (int round=0;round<10;round++) {
        for (int i=0;i<2;i++) {
            int test=i^(round%2);
            CHECK(cudaEventRecord(start));
            for(int rep=0;rep<10;rep++) {
                if (test) exl3_head_rows<Bits,Rows><<<n/16,256>>>(raw,x,y,k,n);
                else product<Bits,true><<<dim3(n/16,Rows),256>>>(raw,x,y,k,n,true);
            }
            CHECK(cudaEventRecord(end));
            CHECK(cudaEventSynchronize(end));
            float ms;
            CHECK(cudaEventElapsedTime(&ms,start,end));
            if (round) us[test].push_back(ms*100);
            CHECK(cudaMemcpy(test?got.data():ref.data(),y,n*Rows*4,cudaMemcpyDeviceToHost));
        }
        if (memcmp(ref.data(),got.data(),n*Rows*4)) {fprintf(stderr,"mismatch K%d M%d\n",Bits,Rows);exit(2);}
    }
    for (auto &a:us) std::sort(a.begin(),a.end());
    printf("K%d M%d direct_us %.1f shared_us %.1f gain %.3fx identical %d\n",Bits,Rows,us[0][4],us[1][4],us[0][4]/us[1][4],n*Rows);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(end));
}

int main(){
    constexpr int n=248320,k=2048;
    uint32_t *raw;
    float *x,*y;
    CHECK(cudaMalloc(&raw,n*k));
    constexpr int max_rows=9;
    CHECK(cudaMalloc(&x,max_rows*k*sizeof(float)));
    CHECK(cudaMalloc(&y,max_rows*n*sizeof(float)));
    std::vector<uint32_t> data(n*k/4);
    uint32_t seed=133;
    for (auto &v:data) v=seed=seed*1664525u+1013904223u;
    CHECK(cudaMemcpy(raw,data.data(),n*k,cudaMemcpyHostToDevice));
    std::vector<float> in(k*max_rows);
    for(int i=0;i<max_rows*k;i++) in[i]=sinf(i*.013f);
    CHECK(cudaMemcpy(x,in.data(),in.size()*sizeof(float),cudaMemcpyHostToDevice));
    probe<6,2>(raw,x,y,k,n);
    probe<6,3>(raw,x,y,k,n);
    probe<6,4>(raw,x,y,k,n);
    probe<6,5>(raw,x,y,k,n);
    probe<6,6>(raw,x,y,k,n);
    probe<6,7>(raw,x,y,k,n);
    probe<6,8>(raw,x,y,k,n);
    probe<6,9>(raw,x,y,k,n);
    probe<8,2>(raw,x,y,k,n);
    probe<8,3>(raw,x,y,k,n);
    probe<8,4>(raw,x,y,k,n);
    probe<8,5>(raw,x,y,k,n);
    probe<8,6>(raw,x,y,k,n);
    probe<8,7>(raw,x,y,k,n);
    probe<8,8>(raw,x,y,k,n);
    probe<8,9>(raw,x,y,k,n);
}
