void check(cudaError_t rc, const char* op) {
  if (rc != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(rc));
}
struct Buffer {
  void* ptr{};
  explicit Buffer(size_t size) { check(cudaMalloc(&ptr, size), "allocate"); }
  Buffer(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : ptr(other.ptr) { other.ptr = nullptr; }
  ~Buffer() {
    if (ptr) cudaFree(ptr);
  }
  void upload(const void* data, size_t bytes) {
    check(cudaMemcpy(ptr, data, bytes, cudaMemcpyHostToDevice), "upload");
  }
};
struct Events {
  cudaEvent_t start{}, end{};
  Events() {
    check(cudaEventCreate(&start), "create event");
    check(cudaEventCreate(&end), "create event");
  }
  ~Events() {
    cudaEventDestroy(start);
    cudaEventDestroy(end);
  }
};
__global__ void read_cache(const uint4* data, uint32_t* out, size_t count) {
  uint32_t sum = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const uint4 v = data[i];
    sum += v.x + v.y + v.z + v.w;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}
