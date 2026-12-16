// AD-variant check: v3/sel_g of variant (kvAD.cu, symbols renamed with suffix _ad) vs base v3.
#include <cstdio>
#include <vector>
#include <random>
#include <cstring>
#include <cmath>
#include <cuda_runtime.h>
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_f32_v3(const unsigned char*,const unsigned char*,const float*,const int*,const float*,float*,int,int,long);
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_g_f32(const unsigned char*,const unsigned char*,const float*,const int*,const float*,float*,int,int,long,int,int);
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_f32_v3_ad(const unsigned char*,const unsigned char*,const float*,const int*,const float*,float*,int,int,long);
extern "C" __global__ void qmatvec_nvfp4_modelopt_sel_g_f32_ad(const unsigned char*,const unsigned char*,const float*,const int*,const float*,float*,int,int,long,int,int);
static size_t cmp(const std::vector<float>& a,const std::vector<float>& b){size_t m=0;for(size_t i=0;i<a.size();i++){unsigned x,y;memcpy(&x,&a[i],4);memcpy(&y,&b[i],4);m+=x!=y;}return m;}
int main(int argc,char**argv){
  int in_f=atoi(argv[1]), out_f=atoi(argv[2]), E=8, nsel=8; std::mt19937 rng(1234);
  std::vector<unsigned char> codes((size_t)E*out_f*in_f/2), scales((size_t)E*out_f*in_f/16);
  for(auto& c:codes)c=rng()&0xFF; for(auto& s:scales){unsigned v;do{v=rng()&0x7F;}while(v==0x7F||(v>>3)>9);s=(unsigned char)v;}
  std::vector<float> macros(E),x((size_t)nsel*in_f); std::vector<int> sel(nsel); std::normal_distribution<float> nd(0.f,1.f);
  for(auto& m:macros)m=0.01f*(1+rng()%7); for(auto& v:x)v=nd(rng); for(int i=0;i<nsel;i++)sel[i]=i%E;
  unsigned char*dc,*ds; float*dm,*dx,*y; int*dsel; size_t ny=(size_t)nsel*out_f;
  cudaMalloc(&dc,codes.size());cudaMalloc(&ds,scales.size());cudaMalloc(&dm,E*4);cudaMalloc(&dx,x.size()*4);cudaMalloc(&dsel,nsel*4);cudaMalloc(&y,ny*4);
  cudaMemcpy(dc,codes.data(),codes.size(),cudaMemcpyHostToDevice);cudaMemcpy(ds,scales.data(),scales.size(),cudaMemcpyHostToDevice);
  cudaMemcpy(dm,macros.data(),E*4,cudaMemcpyHostToDevice);cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice);cudaMemcpy(dsel,sel.data(),nsel*4,cudaMemcpyHostToDevice);
  std::vector<float> r[4]; dim3 g(out_f/16,nsel);
  for(int k=0;k<4;k++){ cudaMemset(y,0,ny*4);
    if(k==0) qmatvec_nvfp4_modelopt_sel_f32_v3<<<g,128>>>(dc,ds,dm,dsel,dx,y,in_f,out_f,in_f);
    if(k==1) qmatvec_nvfp4_modelopt_sel_g_f32<<<g,128>>>(dc,ds,dm,dsel,dx,y,in_f,out_f,in_f,32,4);
    if(k==2) qmatvec_nvfp4_modelopt_sel_f32_v3_ad<<<g,128>>>(dc,ds,dm,dsel,dx,y,in_f,out_f,in_f);
    if(k==3) qmatvec_nvfp4_modelopt_sel_g_f32_ad<<<g,128>>>(dc,ds,dm,dsel,dx,y,in_f,out_f,in_f,32,4);
    cudaError_t e=cudaDeviceSynchronize(); if(e){printf("cuda %s\n",cudaGetErrorString(e));return 2;}
    r[k].resize(ny); cudaMemcpy(r[k].data(),y,ny*4,cudaMemcpyDeviceToHost);}
  printf("%dx%d: base v3 vs base g %zu | AD v3 vs AD g %zu | base v3 vs AD v3 %zu | base g vs AD g %zu  (of %zu)\n",in_f,out_f,cmp(r[0],r[1]),cmp(r[2],r[3]),cmp(r[0],r[2]),cmp(r[1],r[3]),ny);
  return 0;}
