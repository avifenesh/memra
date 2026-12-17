// Compare the two production kernel bodies, rotating over >=128 MiB of
// weight rows in each timed sweep. Header extracted by ada_dense_probe.sh.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "dense_pair.cuh"

#define CK(expr) do { auto s = (expr); if (s != cudaSuccess) { \
    fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(s)); exit(1); } } while (0)

__global__ void init(unsigned short *w, float *x, size_t count) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned r = (i + 37) * 2654435761u;
    r ^= r >> 16;
    w[i] = (r & 0x807fu) | ((119 + (r % 11)) << 7);
    if (i < 12*8192) x[i] = ((int)(r % 16385) - 8192) * 0.000173f;
}

int main() {
    constexpr size_t count = 64 * 1024 * 1024;
    unsigned short *w;
    float *x, *y;
    CK(cudaMalloc(&w, count * 2));
    CK(cudaMalloc(&x, 12 * 8192 * 4));
    CK(cudaMalloc(&y, 12 * (count / 512) * 4));
    init<<<count / 256,256>>>(w, x, count);
    cudaEvent_t start, finish;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&finish));
    puts("in\tout\tt\tlaunches\tbaseline_us\tcandidate_us\tratio\tbits");
    const int shapes[][2] = {{2048,8192}, {2048,4096}, {2048,512}, {2048,32},
                             {512,2048}, {4096,2048}, {2048,2048}, {2048,256}};
    for (auto& shape: shapes) for (int t: {2,3,4,5,6,7,8,9,10,12}) {
        int k = shape[0], n = shape[1];
        int reps = std::min(512, int(count / (n*k)));
        std::vector<float> ref(reps*n*t), got(ref.size()), times[2];
        for (int rep = 0; rep < 12; ++rep) for (int turn = 0; turn < 2; ++turn) {
            int arm = (rep & 1) ^ turn;
            CK(cudaEventRecord(start));
            for (int j = 0; j < reps; ++j) {
                auto src = w + j*k*n;
                auto dst = y + j*n*t;
                if (arm && t >= 5 && t <= 9) qmatvec_bf16w_wide_f32<<<n,128>>>(src,x,dst,k,n,t,0,0,k,0);
                else if (arm) qmatvec_bf16w_mt_f32<<<n,128>>>(src,x,dst,k,n,t,0,0,k,0);
                else baseline<<<n,128>>>(src,x,dst,k,n,t,0,0,k,0);
            }
            CK(cudaEventRecord(finish));
            CK(cudaEventSynchronize(finish));
            float ms;
            CK(cudaEventElapsedTime(&ms, start, finish));
            if (rep >= 2) times[arm].push_back(ms*1000/reps);
            if (!rep) CK(cudaMemcpy(arm ? got.data() : ref.data(), y, ref.size()*4, cudaMemcpyDeviceToHost));
        }
        if (memcmp(ref.data(), got.data(), ref.size()*4)) {
            fprintf(stderr,"mismatch %d %d %d\n", k,n,t);
            return 2;
        }
        for (auto& v: times) std::sort(v.begin(), v.end());
        float a = (times[0][4]+times[0][5])/2, b = (times[1][4]+times[1][5])/2;
        printf("%d\t%d\t%d\t%d\t%.4f\t%.4f\t%.4f\tpass\n", k,n,t,reps,a,b,a/b);
    }
}
