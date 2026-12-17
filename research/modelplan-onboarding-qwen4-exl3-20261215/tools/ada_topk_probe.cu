// Exact top-16 selector over Qwen4 physical rows, with cross-shard ties and padding.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "topk_pair.cuh"

#define CK(expr) do { auto err = (expr); if (err != cudaSuccess) { \
    fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)

int main() {
    constexpr int vocab = 248320, valid = 248077, width = 8, k = 16;
    float *x, *partial, *values;
    unsigned *idx, *ids;
    CK(cudaMalloc(&x, width*vocab*4));
    CK(cudaMalloc(&partial, width*32*k*4));
    CK(cudaMalloc(&idx, width*32*k*4));
    CK(cudaMalloc(&values, width*k*4));
    CK(cudaMalloc(&ids, width*k*4));
    std::vector<float> input(width*vocab, -INFINITY);
    unsigned seed = 314;
    for (int i=0; i<width; ++i) {
        auto row = input.data() + i*vocab;
        for (int j=0; j<valid; ++j) {
            seed = 1664525u*seed + 1013904223u;
            row[j] = float(seed >> 8) / 16777216.f;
        }
        if (i == 3) std::fill(row, row + valid, 0.f);
        if (i == 5) for (int j=0; j<valid; j+=6001) row[j] = 3.f;
        if (i == 7) row[valid-1] = 4.f;
    }
    CK(cudaMemcpy(x, input.data(), input.size()*4, cudaMemcpyHostToDevice));
    cudaEvent_t start, end;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&end));
    puts("rows\tshard_us\twarp_us\tratio\tbits");
    for (int n=1; n<=width; ++n) {
        std::vector<float> times[2], vals[2];
        std::vector<unsigned> indices[2];
        for (int rep=0; rep<12; ++rep) for (int j=0; j<2; ++j) {
            int arm = (rep & 1) ^ j;
            CK(cudaEventRecord(start));
            for (int iter=0; iter<20; ++iter) {
                if (arm) {
                    topk_rows_wshard_k16_f32<<<dim3(n,32),256,8*k*8>>>(x,n,vocab,32,partial,idx);
                    topk_rows_wshard_merge_f32<<<n,32>>>(partial,idx,n,32,k,values,ids);
                } else {
                    topk_rows_shard_f32<<<dim3(n,16),256,256*k*8>>>(x,n,vocab,k,16,partial,idx);
                    topk_rows_shard_merge_f32<<<n,32>>>(partial,idx,n,16,k,values,ids);
                }
            }
            CK(cudaEventRecord(end));
            CK(cudaEventSynchronize(end));
            float ms;
            CK(cudaEventElapsedTime(&ms,start,end));
            if (rep>=2) times[arm].push_back(ms*50);
            vals[arm].resize(n*k);
            indices[arm].resize(n*k);
            CK(cudaMemcpy(vals[arm].data(),values,n*k*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(indices[arm].data(),ids,n*k*4,cudaMemcpyDeviceToHost));
            if (j && (indices[0] != indices[1] || memcmp(vals[0].data(),vals[1].data(),n*k*4))) {
                fprintf(stderr, "selection mismatch at width %d\n", n);
                return 2;
            }
        }
        for (int r=0; r<n; ++r) {
            std::vector<unsigned> order(valid);
            for (int i=0; i<valid; ++i) order[i]=i;
            auto row = input.data()+r*vocab;
            std::partial_sort(order.begin(),order.begin()+k,order.end(),[&](unsigned a,unsigned b) {
                return row[a] > row[b] || (row[a] == row[b] && a < b);
            });
            for (int i=0; i<k; ++i) {
                if (indices[1][r*k+i] != order[i] || vals[1][r*k+i] != row[order[i]]) return 3;
            }
        }
        for (auto& v: times) std::sort(v.begin(),v.end());
        float a = (times[0][4]+times[0][5])/2, b = (times[1][4]+times[1][5])/2;
        printf("%d\t%.4f\t%.4f\t%.4f\tpass\n",n,a,b,a/b);
    }
}
