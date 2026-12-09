// The stored binary16 scale is also the encoder's divisor. Each warp owns one 32-channel group.
struct Ink2gQ4Group {
  static constexpr int max_code = 7;
  __half scale;
  uint8_t codes[16];
};
struct Ink2gQ5Group {
  static constexpr int max_code = 15;
  __half scale;
  uint8_t low[16];
  uint8_t high[4];
};
struct Ink2gQ8Group {
  static constexpr int max_code = 127;
  __half scale;
  int8_t codes[32];
};
static_assert(sizeof(Ink2gQ4Group) == 18);
static_assert(sizeof(Ink2gQ5Group) == 22);
static_assert(sizeof(Ink2gQ8Group) == 34);

__device__ __forceinline__ float ink2g_cache_value(const float* plane, int64_t index) {
  return plane[index];
}

__device__ __forceinline__ float ink2g_cache_value(const Ink2gQ4Group* plane, int64_t index) {
  const Ink2gQ4Group& group = plane[index / 32];
  const int lane = index % 32;
  const int byte = group.codes[lane / 2];
  return __half2float(group.scale) * (((byte >> (4 * (lane & 1))) & 15) - 7);
}

__device__ __forceinline__ float ink2g_cache_value(const Ink2gQ8Group* plane, int64_t index) {
  const Ink2gQ8Group& group = plane[index / 32];
  return __half2float(group.scale) * group.codes[index % 32];
}

__device__ __forceinline__ float ink2g_cache_value(const Ink2gQ5Group* plane, int64_t index) {
  const Ink2gQ5Group& group = plane[index / 32];
  const int lane = index % 32;
  const int low = (group.low[lane / 2] >> (4 * (lane & 1))) & 15;
  const int high = (group.high[lane / 8] >> (lane & 7)) & 1;
  return __half2float(group.scale) * ((low | (high << 4)) - 15);
}

__device__ __forceinline__ void ink2g_store_code(Ink2gQ4Group& dest, int lane, int code) {
  const int biased = code + Ink2gQ4Group::max_code;
  const int other = __shfl_xor_sync(0xffffffff, biased, 1);
  if ((lane & 1) == 0) dest.codes[lane / 2] = (uint8_t)(biased | (other << 4));
}

__device__ __forceinline__ void ink2g_store_code(Ink2gQ8Group& dest, int lane, int code) {
  dest.codes[lane] = (int8_t)code;
}

__device__ __forceinline__ void ink2g_store_code(Ink2gQ5Group& dest, int lane, int code) {
  const int biased = code + Ink2gQ5Group::max_code;
  const int low = biased & 15;
  const int other = __shfl_xor_sync(0xffffffff, low, 1);
  if ((lane & 1) == 0) dest.low[lane / 2] = (uint8_t)(low | (other << 4));
  const unsigned high = __ballot_sync(0xffffffff, (biased & 16) != 0);
  if ((lane & 7) == 0) dest.high[lane / 8] = (uint8_t)(high >> lane);
}

template <class Group>
__device__ __forceinline__ void ink2g_pack_group(float x, Group& dest) {
  const int lane = threadIdx.x;
  float maximum = fabsf(x);
  for (int delta = 16; delta; delta >>= 1)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
  const __half scale = __float2half_rn(__fdiv_rn(maximum, (float)Group::max_code));
  const float divisor = __half2float(scale);
  const int code = __float2int_rn(__fdiv_rn(x, divisor == 0.0f ? 1.0f : divisor));
  if (lane == 0) dest.scale = scale;
  ink2g_store_code(dest, lane, max(-Group::max_code, min(Group::max_code, code)));
}

template <class KeyGroup, class ValueGroup>
__global__ void ink2g_pack_full_kv(const float* key, const float* value, KeyGroup* keys, ValueGroup* values,
                                  int64_t ring, int64_t pos0, const int64_t* posd, int groups) {
  const int64_t pos = (posd ? *posd : pos0) + blockIdx.y;
  const int64_t dest = (ring ? pos % ring : pos) * groups + blockIdx.x;
  const int64_t src = ((int64_t)blockIdx.y * groups + blockIdx.x) * 32 + threadIdx.x;
  if (blockIdx.z == 0) ink2g_pack_group(key[src], keys[dest]);
  else ink2g_pack_group(value[src], values[dest]);
}
