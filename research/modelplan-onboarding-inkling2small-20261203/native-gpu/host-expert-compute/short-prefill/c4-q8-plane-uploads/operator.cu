// Replay a four-expert cold wave using the serving engine's selected projections.
#include "exl3_mcg.cu"
#include "native_swiglu.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template <class T> static T *device(size_t count) {
  T *ptr;
  check(cudaMalloc(&ptr, count * sizeof(T)));
  return ptr;
}
static float elapsed(cudaEvent_t a, cudaEvent_t b) {
  float ms;
  check(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

static void run(const char *file, int bits, int users, const char *gold_file) {
  constexpr int H = 4608, F = 2304, experts = 4, top = 8;
  if ((bits != 3 && bits != 4) || (users != 1 && users != 4))
    throw std::runtime_error("expected three/four bits and one/four active users");
  const int pairs = users == 1 ? 4 : 8;
  const size_t trellis = H * F * bits / 8;
  const size_t plane = trellis + (H + F) * sizeof(__half);
  const size_t bytes = experts * 3 * plane, prefix = experts * 2 * plane;
  unsigned char *native, *ordered;
  check(cudaMallocHost(&native, bytes));
  check(cudaMallocHost(&ordered, bytes));
  std::ifstream weights(file, std::ios::binary);
  if (!weights.read(reinterpret_cast<char *>(native), bytes) || weights.peek() != EOF)
    throw std::runtime_error("invalid bank length");
  unsigned char *bank = device<unsigned char>(bytes);
  std::array<std::vector<Exl3Plane>,2> tables;
  std::vector<uint32_t> mapping(pairs);
  for (auto &table : tables) table.resize(3 * pairs);
  for (int expert = 0; expert < experts; ++expert)
    for (int role = 0; role < 3; ++role)
      std::memcpy(ordered + (role * experts + expert) * plane,
                  native + (expert * 3 + role) * plane, plane);
  for (int p = 0; p < pairs; ++p) {
    int row = p % users, rank = p / users, expert = (row + rank) % experts;
    mapping[p] = row * top + rank;
    for (int role = 0; role < 3; ++role) {
      for (int layout = 0; layout < 2; ++layout) {
        auto ptr = bank + (layout ? role * experts + expert : expert * 3 + role) * plane;
        auto su = reinterpret_cast<__half *>(ptr + trellis);
        tables[layout][3*p+role] = {reinterpret_cast<uint32_t *>(ptr), su,
                                    su + (role == 2 ? F : H), bits, 0};
      }
    }
  }
  Exl3Plane *selection = device<Exl3Plane>(3 * pairs);
  uint32_t *map = device<uint32_t>(pairs);
  check(cudaMemcpy(map,mapping.data(),pairs*sizeof(uint32_t),cudaMemcpyHostToDevice));
  std::vector<float> inputs(users * H), route_weights(users * top);
  for (size_t i = 0; i < inputs.size(); ++i) {
    uint32_t v = static_cast<uint32_t>(i+1) * 2654435761U;
    inputs[i] = (static_cast<int>(v >> 16) - 32768)/32768.0f;
  }
  for (size_t i = 0; i < route_weights.size(); ++i) route_weights[i] = (1 + i % top)/36.0f;
  float *x = device<float>(inputs.size()), *rw = device<float>(route_weights.size());
  check(cudaMemcpy(x,inputs.data(),inputs.size()*4,cudaMemcpyHostToDevice));
  check(cudaMemcpy(rw,route_weights.data(),route_weights.size()*4,cudaMemcpyHostToDevice));
  float *xh = device<float>(pairs*H), *yh = device<float>(pairs*H);
  const size_t gu_n = 2*pairs*F, act_n = pairs*F, dn_n = users*top*H;
  float *gu = device<float>(gu_n), *act = device<float>(act_n), *dn = device<float>(dn_n);
  cudaStream_t copy, compute;
  check(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
  check(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
  std::array<cudaEvent_t,7> event;
  for (auto &e : event) check(cudaEventCreate(&e));
  auto apply = [&](int role, int repeat, int k, int n, int stride, float *from, float *to) {
    int rc = memra_exl3_routed(0x83dcd12dU,selection,map,role,pairs,repeat,k,n,k,n,stride,
                              from,xh,yh,to,compute,1,1,0);
    check(static_cast<cudaError_t>(rc));
  };
  std::vector<float> result(gu_n + act_n + dn_n), gold;
  const int orders[4][4] = {{0,1,3,2},{1,2,0,3},{2,3,1,0},{3,0,2,1}};
  for (int round = 0; round <= 16; ++round) {
    for (int order = 0; order < 4; ++order) {
      int arm = orders[round % 4][order];
      const bool split = arm >= 2, overlap = arm == 3;
      unsigned char *source = arm ? ordered : native;
      check(cudaMemcpy(selection,tables[arm != 0].data(),3*pairs*sizeof(Exl3Plane),cudaMemcpyHostToDevice));
      check(cudaMemset(bank,0xff,bytes));
      check(cudaMemset(gu,0xff,gu_n*4));
      check(cudaMemset(act,0xff,act_n*4));
      check(cudaMemset(dn,0,dn_n*4));
      check(cudaDeviceSynchronize());
      check(cudaEventRecord(event[0],copy));
      check(cudaMemcpyAsync(bank,source,split ? prefix : bytes,cudaMemcpyHostToDevice,copy));
      check(cudaEventRecord(event[1],copy));
      if (split)
        check(cudaMemcpyAsync(bank+prefix,source+prefix,bytes-prefix,cudaMemcpyHostToDevice,copy));
      check(cudaEventRecord(event[2],copy));
      check(cudaStreamWaitEvent(compute,event[overlap ? 1 : 2],0));
      check(cudaEventRecord(event[3],compute));
      apply(0,top,H,F,2,x,gu);
      apply(1,top,H,F,2,x,gu+1);
      ink2g_swiglu_kernel<true><<<(act_n+255)/256,256,0,compute>>>(gu,rw,4.0,25.0,act,act_n,F,map);
      check(cudaGetLastError());
      check(cudaEventRecord(event[4],compute));
      check(cudaStreamWaitEvent(compute,event[2],0));
      check(cudaEventRecord(event[5],compute));
      apply(2,1,F,H,1,act,dn);
      check(cudaEventRecord(event[6],compute));
      check(cudaEventSynchronize(event[6]));
      check(cudaMemcpy(result.data(),gu,gu_n*4,cudaMemcpyDeviceToHost));
      check(cudaMemcpy(result.data()+gu_n,act,act_n*4,cudaMemcpyDeviceToHost));
      check(cudaMemcpy(result.data()+gu_n+act_n,dn,dn_n*4,cudaMemcpyDeviceToHost));
      if (gold.empty()) {
        if (arm || !std::all_of(result.begin(),result.end(),[](float v){return std::isfinite(v);}))
          throw std::runtime_error("invalid native reference");
        for (int r = 0; r < users*top; ++r) {
          auto start = result.begin()+gu_n+act_n+r*H;
          bool touched = std::any_of(start,start+H,[](float v){return v!=0.0f;});
          if (touched != (std::find(mapping.begin(),mapping.end(),r) != mapping.end()))
            throw std::runtime_error("invalid native routed destinations");
        }
        gold = result;
        std::ofstream file_out(gold_file,std::ios::binary);
        if (!file_out.write(reinterpret_cast<const char *>(gold.data()),gold.size()*4))
          throw std::runtime_error("writing native reference");
      } else if (std::memcmp(gold.data(),result.data(),result.size()*4)) {
        throw std::runtime_error("candidate changed a native output");
      }
      if (round) {
        std::printf("%d\t%d",round,arm);
        for (size_t e=1;e<event.size();++e) std::printf("\t%.8f",elapsed(event[0],event[e]));
        std::printf("\n");
      }
    }
  }
  check(cudaFreeHost(native));
  check(cudaFreeHost(ordered));
  check(cudaDeviceReset());
}

int main(int argc, char **argv) {
  try {
    if (argc != 5) throw std::runtime_error("expected expert bank, bits, active users and reference file");
    run(argv[1],std::stoi(argv[2]),std::stoi(argv[3]),argv[4]);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
  }
}
