#include "layout_native.cu"
#include "mul1.cuh"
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
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

template <class T> static T *allocate(size_t count) {
  T *ptr = nullptr;
  check(cudaMalloc(&ptr, count * sizeof(T)));
  return ptr;
}

template <class T>
static std::vector<T> read_exact(const char *path, size_t count) {
  std::ifstream file(path, std::ios::binary);
  std::vector<T> data(count);
  if (!file.read(reinterpret_cast<char *>(data.data()), count * sizeof(T)) ||
      file.peek() != EOF)
    throw std::runtime_error("file length mismatch");
  return data;
}

__global__ void clear_cache(const uint32_t *data, unsigned words,
                            uint32_t *sink) {
  unsigned total = 0;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < words;
       i += gridDim.x * blockDim.x)
    total += data[i];
  sink[blockIdx.x * blockDim.x + threadIdx.x] = total;
}

__global__ void fixed_scalar(const Exl3Plane *planes, int part, const float *x,
                             float *y, int k, int n) {
  product_warp_layout<3, true>(planes[3 * blockIdx.y + part].raw, x, y, k, n,
                               blockIdx.y);
}

static void run(const char *bank, const char *order, const char *table_path) {
  std::ifstream positions(order);
  std::vector<unsigned> route;
  unsigned id;
  while (positions >> id) {
    if (id >= 32 || route.size() >= 32)
      throw std::runtime_error("invalid descriptor");
    route.push_back(id);
  }
  if (!positions.eof() || route.empty())
    throw std::runtime_error("incomplete descriptor");
  const unsigned width = route.size(),
                 experts = 1 + *std::max_element(route.begin(), route.end());
  for (unsigned i = 0; i < experts; ++i)
    if (std::find(route.begin(), route.end(), i) == route.end())
      throw std::runtime_error("missing expert");
  constexpr unsigned H = 4608, F = 2304, raw_bytes = H * F * 3 / 8,
                     plane = raw_bytes + 2 * (H + F);
  auto contents = read_exact<unsigned char>(bank, experts * 3 * plane);
  auto oracle = read_exact<__half>(table_path, 65536);
  auto *table = allocate<__half>(oracle.size());
  auto *errors = allocate<unsigned>(1);
  check(cudaMemcpy(table, oracle.data(), oracle.size() * sizeof(__half),
                   cudaMemcpyHostToDevice));
  check(cudaMemset(errors, 0, sizeof(unsigned)));
  check_all_codewords<<<256, 256>>>(table, errors);
  check(cudaGetLastError());
  unsigned changed = 0;
  check(cudaMemcpy(&changed, errors, sizeof(changed), cudaMemcpyDeviceToHost));
  if (changed)
    throw std::runtime_error("binary16 codebook output differs");
  cudaDeviceProp gpu{};
  check(cudaGetDeviceProperties(&gpu, 0));
  const int blocks = 4 * gpu.multiProcessorCount;
  const unsigned evict_words = 3u * gpu.l2CacheSize / 4;
  auto *evict = allocate<uint32_t>(evict_words);
  auto *sink = allocate<uint32_t>(blocks * 256);
  check(cudaMemset(evict, 0x71, 4 * evict_words));
  auto *weights = allocate<unsigned char>(experts * raw_bytes);
  auto *descriptors = allocate<Exl3Plane>(width * 3);
  auto *x = allocate<float>(width * H);
  auto *y = allocate<float>(width * H);
  std::vector<float> inputs(width * H);
  for (unsigned i = 0; i < inputs.size(); ++i)
    inputs[i] = (int(((i + 1) * 2654435761U) >> 16) - 32768) / 32768.0f;
  check(
      cudaMemcpy(x, inputs.data(), inputs.size() * 4, cudaMemcpyHostToDevice));
  cudaEvent_t start, end;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&end));
  const int balanced[4][4] = {
      {0, 1, 3, 2}, {1, 2, 0, 3}, {2, 3, 1, 0}, {3, 0, 2, 1}};
  for (int part = 0; part < 3; ++part) {
    const int k = part == 2 ? F : H, n = part == 2 ? H : F;
    std::vector<Exl3Plane> planes(width * 3);
    for (unsigned e = 0; e < experts; ++e)
      check(cudaMemcpy(weights + e * raw_bytes,
                       contents.data() + (3 * e + part) * plane, raw_bytes,
                       cudaMemcpyHostToDevice));
    for (unsigned p = 0; p < width; ++p)
      planes[3 * p + part] = {
          reinterpret_cast<uint32_t *>(weights + route[p] * raw_bytes), nullptr,
          nullptr, 3, 0};
    check(cudaMemcpy(descriptors, planes.data(),
                     planes.size() * sizeof(Exl3Plane),
                     cudaMemcpyHostToDevice));
    dim3 grid(n / 16, width);
    auto launch = [&](int arm) {
      switch (arm) {
      case 0:
        selected_product<false, true>
            <<<grid, 256>>>(descriptors, nullptr, part, x, y, k, n, true);
        break;
      case 1:
        fixed_scalar<<<grid, 256>>>(descriptors, part, x, y, k, n);
        break;
      case 2:
        decode_product<WeightDecode::packed_half>
            <<<grid, 256>>>(descriptors, part, x, y, k, n, table);
        break;
      case 3:
        decode_product<WeightDecode::lookup>
            <<<grid, 256>>>(descriptors, part, x, y, k, n, table);
        break;
      }
      check(cudaGetLastError());
    };
    std::vector<float> reference(width * n), output(width * n);
    launch(0);
    check(cudaMemcpy(reference.data(), y, reference.size() * 4,
                     cudaMemcpyDeviceToHost));
    if (!std::all_of(reference.begin(), reference.end(),
                     [](float v) { return std::isfinite(v); }) ||
        std::all_of(reference.begin(), reference.end(),
                    [](float v) { return v == 0; }))
      throw std::runtime_error("invalid native reference");
    for (int cold : {0, 1})
      for (int cycle = 0; cycle < 16; ++cycle)
        for (int arm : balanced[cycle % 4]) {
          const int reps = cold ? 1 : 24;
          check(cudaMemset(y, 0xff, output.size() * 4));
          if (cold) {
            clear_cache<<<blocks, 256>>>(evict, evict_words, sink);
            check(cudaGetLastError());
          } else
            launch(arm);
          check(cudaEventRecord(start));
          for (int i = 0; i < reps; ++i)
            launch(arm);
          check(cudaEventRecord(end));
          check(cudaEventSynchronize(end));
          float ms;
          check(cudaEventElapsedTime(&ms, start, end));
          check(cudaMemcpy(output.data(), y, output.size() * 4,
                           cudaMemcpyDeviceToHost));
          if (std::memcmp(reference.data(), output.data(), output.size() * 4))
            throw std::runtime_error("changed FP32 product");
          std::printf("%d\t%u\t%d\t%d\t%d\t%d\t%.8f\n", part, width, cold,
                      cycle, arm, reps, ms);
        }
  }
  check(cudaDeviceReset());
}

int main(int argc, char **argv) {
  try {
    if (argc != 4)
      throw std::runtime_error(
          "expected bank, rank-order file and binary16 table");
    run(argv[1], argv[2], argv[3]);
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
