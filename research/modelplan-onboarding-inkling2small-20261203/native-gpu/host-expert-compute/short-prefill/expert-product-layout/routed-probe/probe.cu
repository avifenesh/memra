#include "layout_native.cu"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t value) {
  if(value!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(value));
}
template<class T> static T* alloc(size_t count) {
  T* ptr; check(cudaMalloc(&ptr,count*sizeof(T))); return ptr;
}
template<int Bits, unsigned Group>
__global__ void fixed_product(const Exl3Plane* planes, int part, const float* x, float* y, int k, int n) {
  product_warp_layout<Bits,true,Group>(planes[3*blockIdx.y+part].raw,x,y,k,n,blockIdx.y);
}
__global__ void read_eviction_array(const uint32_t* data, unsigned words, uint32_t* out) {
  unsigned sum=0;
  for(unsigned i=blockIdx.x*blockDim.x+threadIdx.x;i<words;i+=gridDim.x*blockDim.x)
    sum+=data[i];
  out[blockIdx.x*blockDim.x+threadIdx.x]=sum;
}

static void run(const char* path,int bits,const char* digests,const char* route_path) {
  if(bits!=3 && bits!=4) throw std::runtime_error("invalid precision");
  std::vector<int> route{0,1,2,3,0,1,2,3};
  std::vector<int> widths{1,4,8};
  if(route_path) {
    std::ifstream source(route_path);
    if(!source) throw std::runtime_error("cannot open expert route");
    route.clear();
    int id;
    while(source >> id) {
      if(id < 0 || id >= 32 || route.size() >= 32) throw std::runtime_error("invalid expert route");
      route.push_back(id);
    }
    if(!source.eof() || route.empty()) throw std::runtime_error("incomplete expert route");
    widths = {static_cast<int>(route.size())};
  }
  const int max_pairs = static_cast<int>(route.size());
  const int experts = 1 + *std::max_element(route.begin(),route.end());
  for(int e=0;e<experts;++e) {
    if(std::find(route.begin(),route.end(),e)==route.end())
      throw std::runtime_error("bank contains an unreferenced expert");
  }
  constexpr int H=4608,F=2304;
  size_t raw_bytes=H*F*bits/8, plane=raw_bytes+(H+F)*sizeof(__half);
  std::vector<unsigned char> blob(experts*3*plane);
  std::ifstream file(path,std::ios::binary);
  if(!file.read(reinterpret_cast<char*>(blob.data()),blob.size()) || file.peek()!=EOF)
    throw std::runtime_error("bank length mismatch");
  cudaDeviceProp prop{}; check(cudaGetDeviceProperties(&prop,0));
  int blocks=4*prop.multiProcessorCount;
  unsigned words=(3u*prop.l2CacheSize)/sizeof(uint32_t);
  uint32_t* evict=alloc<uint32_t>(words),*sink=alloc<uint32_t>(blocks*256);
  check(cudaMemset(evict,0x71,words*sizeof(uint32_t)));
  cudaEvent_t start,end; check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
  float* x=alloc<float>(max_pairs*H),*y=alloc<float>(max_pairs*H);
  std::vector<float> input(max_pairs*H);
  for(size_t i=0;i<input.size();++i)
    input[i]=(int((uint32_t(i+1)*2654435761U)>>16)-32768)/32768.0f;
  check(cudaMemcpy(x,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice));
  std::array<Exl3Plane*,3> tables;
  for(auto &table:tables) table=alloc<Exl3Plane>(max_pairs*3);
  std::ofstream verified(digests,std::ios::binary);
  // Emit every transformed matrix once for comparison with independent CPU digests.
  for(int part=0;part<3;++part) {
    int k=part==2?F:H,n=part==2?H:F;
    std::array<uint32_t*,3> device_weights;
    for(int layout=0;layout<3;++layout) {
      int group=layout==1?1:8;
      std::vector<uint32_t> host_weights(experts*raw_bytes/4);
      std::vector<Exl3Plane> descriptors(max_pairs*3);
      for(int e=0;e<experts;++e) {
        const auto* original=blob.data()+(3*e+part)*plane;
        auto* dst=host_weights.data()+e*raw_bytes/4;
        if(!layout) std::memcpy(dst,original,raw_bytes);
        else {
          const size_t tile_bytes=8*bits*sizeof(uint32_t);
          for(int first=0;first<n/16;first+=group)
            for(int in=0;in<k/16;++in) {
              size_t dst_tile=size_t(first/group)*(k/16)*group+size_t(in)*group;
              size_t src_tile=size_t(in)*(n/16)+first;
              std::memcpy(dst+dst_tile*8*bits,original+src_tile*tile_bytes,group*tile_bytes);
            }
          if(!verified.write(reinterpret_cast<char*>(dst),raw_bytes))
            throw std::runtime_error("writing transformed matrix");
        }
      }
      auto* w=alloc<uint32_t>(host_weights.size());
      device_weights[layout]=w;
      check(cudaMemcpy(w,host_weights.data(),experts*raw_bytes,cudaMemcpyHostToDevice));
      for(int p=0;p<max_pairs;++p)
        descriptors[p*3+part]={w+route[p]*raw_bytes/4,nullptr,nullptr,bits,0};
      check(cudaMemcpy(tables[layout],descriptors.data(),descriptors.size()*sizeof(Exl3Plane),cudaMemcpyHostToDevice));
    }
    for(int pairs:widths) {
      auto launch=[&](int arm) {
        dim3 grid(n/16,pairs);
        if(!arm) selected_product<false,true><<<grid,256>>>(tables[0],nullptr,part,x,y,k,n,true);
        else {
          auto table=tables[arm-1];
          #define LAYOUT_LAUNCH(B,G) fixed_product<B,G><<<grid,256>>>(table,part,x,y,k,n)
          if(bits==3) {
            if(arm==1) LAYOUT_LAUNCH(3,0);
            else if(arm==2) LAYOUT_LAUNCH(3,1);
            else LAYOUT_LAUNCH(3,8);
          } else {
            if(arm==1) LAYOUT_LAUNCH(4,0);
            else if(arm==2) LAYOUT_LAUNCH(4,1);
            else LAYOUT_LAUNCH(4,8);
          }
          #undef LAYOUT_LAUNCH
        }
        check(cudaGetLastError());
      };
      std::vector<float> gold(pairs*n),output(pairs*n);
      launch(0);
      check(cudaMemcpy(gold.data(),y,gold.size()*sizeof(float),cudaMemcpyDeviceToHost));
      if(!std::all_of(gold.begin(),gold.end(),[](float a){return std::isfinite(a);}) ||
         std::all_of(gold.begin(),gold.end(),[](float a){return a==0;}))
        throw std::runtime_error("invalid reference");
      const int orders[4][4]={{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
      for(int cold:{0,1}) {
        for(int cycle=0;cycle<16;++cycle) {
          for(int arm:orders[cycle%4]) {
            const int reps=cold?1:24;
            check(cudaMemset(y,0xff,output.size()*sizeof(float)));
            if(cold) {
              read_eviction_array<<<blocks,256>>>(evict,words,sink);
              check(cudaGetLastError());
            } else launch(arm);
            check(cudaEventRecord(start));
            for(int i=0;i<reps;++i) launch(arm);
            check(cudaEventRecord(end));check(cudaEventSynchronize(end));
            float ms;check(cudaEventElapsedTime(&ms,start,end));
            check(cudaMemcpy(output.data(),y,output.size()*sizeof(float),cudaMemcpyDeviceToHost));
            if(std::memcmp(gold.data(),output.data(),output.size()*sizeof(float)))
              throw std::runtime_error("changed FP32 output");
            std::printf("%d\t%d\t%d\t%d\t%d\t%d\t%.8f\n",part,pairs,cold,cycle,arm,reps,ms);
          }
        }
      }
    }
    for(auto w:device_weights) check(cudaFree(w));
  }
  if(!verified.flush()) throw std::runtime_error("incomplete layout proof");
  check(cudaDeviceReset());
}
int main(int argc,char**argv) {
  try {
    if(argc!=4 && argc!=5) throw std::runtime_error("expected bank, precision, layout proof and optional expert route");
    run(argv[1],std::stoi(argv[2]),argv[3],argc==5 ? argv[4] : nullptr); return 0;
  } catch(const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what());return 1;
  }
}
