// Exact reduction trees for 2-4 rows. Rotate weights across 48 layers.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "hc.cuh"

#define CK(expr) do { auto err = (expr); if (err != cudaSuccess) { \
    fprintf(stderr, "%d %s\n", __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)
using Ptr = unsigned long long;
using BF = unsigned short;
constexpr int H = 2048, S = 4, R = 256, N = 48, W = S*(R+S)*H;

template<int T, int B> __global__ void down(const Ptr* p, const float* nw, const float* inv,
        const BF* w, const BF* inj, float* out, float* io) {
    hc_diet_stage1_mt_body<T>(p,nw,inv,w,inj,out,io,H,R,S,S,B);
}
template<int T, int B> __global__ void up(const Ptr* p, const float* nw, const float* inv,
        const BF* w, const float* low, float* out) {
    hc_diet_stage3_mt_body<T>(p,nw,inv,w,low,out,H,R,S,B,0.25f);
}
__global__ void init(BF *w, float *x) {
    unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    unsigned r = (i+29)*2654435761u;
    r ^= r >> 16;
    w[i] = (r & 0x807fu) | ((119 + (r % 11)) << 7);
    if (i < 6*S*H) x[i] = ((int)(r % 16385) - 8192) * 0.000173f;
}
template<class T> T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p,n*sizeof(T)));
    return p;
}
template<int T,int B> void bench(Ptr* p, float* x, BF* w, float* y, bool s1) {
    float *nw=x+4*S*H, *inv=nw+S*H, *low=inv+4*S;
    int cols=s1?S*(R+S):H;
    std::vector<float> ref(N*T*cols), got(ref.size()), times[2];
    cudaEvent_t start, finish;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&finish));
    for (int rep=0; rep<12; ++rep) for (int turn=0; turn<2; ++turn) {
        int arm = (rep&1)^turn;
        CK(cudaEventRecord(start));
        for (int j=0; j<N; ++j) {
            BF* a=w+j*W, *inj=a+S*R*H;
            float* dst=y+j*T*cols, *io=dst+S*R*T;
            if (s1) {
                if (arm) down<T,B><<<dim3((R+S+B-1)/B,1,S),256>>>(p,nw,inv,a,inj,dst,io);
                else hc_diet_stage1_mt_f32<<<dim3((R+S)/4,1,S),256>>>(p,nw,inv,a,inj,dst,io,H,R,S,S,4,T);
            } else {
                if (arm) up<T,B><<<H/B,256,4*T*(R+B*S)>>>(p,nw,inv,a,low,dst);
                else hc_diet_stage3_mt_f32<<<H/8,256,4*T*(R+8*S)>>>(p,nw,inv,a,low,dst,H,R,S,8,T,0.25f);
            }
        }
        CK(cudaEventRecord(finish));
        CK(cudaEventSynchronize(finish));
        float ms;
        CK(cudaEventElapsedTime(&ms,start,finish));
        if (rep>=2) times[arm].push_back(ms*1000/N);
        if (!rep) {
            CK(cudaMemcpy(arm?got.data():ref.data(),y,ref.size()*4,cudaMemcpyDeviceToHost));
            CK(cudaMemset(y,0xff,ref.size()*4));
        }
    }
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(finish));
    if (memcmp(ref.data(),got.data(),ref.size()*4)) {
        fprintf(stderr,"mismatch %d %d %d\n",s1,T,B);
        exit(2);
    }
    for (auto& arm:times) std::sort(arm.begin(),arm.end());
    float a=(times[0][4]+times[0][5])/2, b=(times[1][4]+times[1][5])/2;
    printf("%d\t%d\t%d\t%.4f\t%.4f\t%.4f\tpass\n",s1?1:3,T,B,a,b,a/b);
}
int main() {
    auto w=alloc<BF>(N*W);
    auto x=alloc<float>(6*S*H);
    auto y=alloc<float>(N*4*H);
    auto p=alloc<Ptr>(S);
    Ptr h[S];
    for (int s=0; s<S; ++s) h[s]=reinterpret_cast<Ptr>(x+4*s*H);
    CK(cudaMemcpy(p,h,sizeof(h),cudaMemcpyHostToDevice));
    init<<<N*W/256,256>>>(w,x);
    puts("stage\tt\trows_per_block\tbaseline_us\tcandidate_us\tratio\tbits");
    for(bool s1:{true,false}) {
#define RUN(T) bench<T,2>(p,x,w,y,s1); bench<T,4>(p,x,w,y,s1); bench<T,8>(p,x,w,y,s1)
        RUN(2); RUN(3); RUN(4);
#undef RUN
    }
}
