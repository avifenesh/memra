// sel-group vs v3 bit harness: includes kernels.cu, random NVFP4 bank, real down geometry.
#include KFILE
#include <cstdio>
#include <vector>
#include <random>
int main(int argc, char** argv){
  int in_f = argc>1?atoi(argv[1]):512, out_f = argc>2?atoi(argv[2]):2048, E=8, nsel=8;
  std::mt19937 rng(1234);
  std::vector<unsigned char> codes((size_t)E*out_f*in_f/2), scales((size_t)E*out_f*in_f/16);
  for(auto& c: codes) c = rng()&0xFF;
  for(auto& s: scales){ unsigned v; do { v = rng()&0x7F; } while(v==0x7F || (v>>3)>9); s=(unsigned char)v; }
  std::vector<float> macros(E), x((size_t)nsel*in_f); std::vector<int> sel(nsel);
  std::normal_distribution<float> nd(0.f,1.f);
  for(auto& m: macros) m = 0.01f*(1+rng()%7); for(auto& v: x) v = nd(rng); for(int i=0;i<nsel;i++) sel[i]=i%E;
  unsigned char *dc,*ds; float *dm,*dx,*y1,*y2; int* dsel;
  cudaMalloc(&dc,codes.size()); cudaMalloc(&ds,scales.size()); cudaMalloc(&dm,E*4); cudaMalloc(&dx,x.size()*4); cudaMalloc(&dsel,nsel*4);
  cudaMalloc(&y1,(size_t)nsel*out_f*4); cudaMalloc(&y2,(size_t)nsel*out_f*4);
  cudaMemcpy(dc,codes.data(),codes.size(),cudaMemcpyHostToDevice); cudaMemcpy(ds,scales.data(),scales.size(),cudaMemcpyHostToDevice);
  cudaMemcpy(dm,macros.data(),E*4,cudaMemcpyHostToDevice); cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice); cudaMemcpy(dsel,sel.data(),nsel*4,cudaMemcpyHostToDevice);
  qmatvec_nvfp4_modelopt_sel_f32_v3<<<dim3(out_f/16,nsel),128>>>(dc,ds,dm,dsel,dx,y1,in_f,out_f,in_f);
  qmatvec_nvfp4_modelopt_sel_g_f32<<<dim3(out_f/16,nsel),128>>>(dc,ds,dm,dsel,dx,y2,in_f,out_f,in_f,32,4);
  cudaError_t e=cudaDeviceSynchronize(); if(e){printf("cuda %s\n",cudaGetErrorString(e));return 2;}
  std::vector<float> a((size_t)nsel*out_f), b(a.size());
  cudaMemcpy(a.data(),y1,a.size()*4,cudaMemcpyDeviceToHost); cudaMemcpy(b.data(),y2,b.size()*4,cudaMemcpyDeviceToHost);
  size_t mism=0, first=(size_t)-1; double maxrel=0;
  for(size_t i=0;i<a.size();i++){ unsigned ua,ub; memcpy(&ua,&a[i],4); memcpy(&ub,&b[i],4); if(ua!=ub){ if(first==(size_t)-1) first=i; mism++; double r=fabs(a[i]-b[i])/fmax(1e-6,fabs(a[i])); if(r>maxrel)maxrel=r; } }
  printf("in_f %d out_f %d: %zu/%zu mismatched (first idx %lld), max rel %.3e\n", in_f,out_f,mism,a.size(),(long long)(first==(size_t)-1?-1:(long long)first),maxrel);
  if(first!=(size_t)-1) printf("  v3 %.9g  g %.9g\n", a[first], b[first]);
  if(argc>3){ FILE* f=fopen(argv[3],"wb"); fwrite(a.data(),4,a.size(),f); fwrite(b.data(),4,b.size(),f); fclose(f);} 
  return 0;
}
