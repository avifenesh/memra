// Published BF16 bits with an eight-byte descriptor per 256-weight block.
struct alignas(8) Ink2gBf16Block {
  uint32_t offset;
  uint16_t count;
  uint8_t base;
  uint8_t raw;
};
static_assert(sizeof(Ink2gBf16Block) == 8);

__device__ __forceinline__ uint16_t ink2g_restore_bf16(unsigned sign_fraction, unsigned exp) {
  return (sign_fraction & 127) | (exp << 7) | ((sign_fraction & 128) << 8);
}

__device__ __forceinline__ uint16_t ink2g_block_word(const uint8_t* data, const Ink2gBf16Block* blocks, int64_t pos) {
  const auto block = blocks[pos / 256];
  const int lane = pos % 256;
  const uint8_t* p = data + block.offset;
  if (block.raw) return reinterpret_cast<const uint16_t*>(p)[lane];
  const unsigned delta = (p[256 + lane / 2] >> (4 * (lane % 2))) & 15;
  return ink2g_restore_bf16(p[lane], block.base + delta);
}

__device__ __forceinline__ uint4 ink2g_block_load8(const uint8_t* data, const Ink2gBf16Block* blocks, int64_t pos) {
  const auto block = blocks[pos / 256];
  const int lane = pos % 256;
  const uint8_t* p = data + block.offset;
  if (block.raw) return __ldcs(reinterpret_cast<const uint4*>(p + 2 * lane));
  const uint2 signs = __ldcs(reinterpret_cast<const uint2*>(p + lane));
  const uint32_t deltas = __ldcs(reinterpret_cast<const uint32_t*>(p + 256 + lane / 2));
  const uint32_t parts[2] = {signs.x, signs.y};
  uint32_t pairs[4] = {};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const unsigned sign_fraction = (parts[i / 4] >> (8 * (i % 4))) & 255;
    const unsigned exp = block.base + ((deltas >> (4 * i)) & 15);
    pairs[i / 2] |= uint32_t(ink2g_restore_bf16(sign_fraction, exp)) << (16 * (i % 2));
  }
  return make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// A 16-weight dot starts on a 16-word boundary, entirely inside one 256-word block.
// The encoded payload lengths (384 or 512 bytes) preserve uint4 alignment.
__device__ __forceinline__ uint32_t ink2g_bf16_pair(unsigned sf, unsigned deltas, unsigned base) {
  const uint32_t bytes = (sf & 255u) | ((sf & 0xff00u) << 8);
  const uint32_t exponents = (base | (base << 16)) + ((deltas & 15u) | ((deltas & 240u) << 12));
  return (bytes & 0x007f007fu) | ((bytes & 0x00800080u) << 8) | (exponents << 7);
}

__device__ __forceinline__ uint4 ink2g_unpack_bf16_half(uint32_t lo, uint32_t hi, uint32_t deltas, unsigned base) {
  return make_uint4(ink2g_bf16_pair(lo, deltas, base), ink2g_bf16_pair(lo >> 16, deltas >> 8, base),
                      ink2g_bf16_pair(hi, deltas >> 16, base), ink2g_bf16_pair(hi >> 16, deltas >> 24, base));
}

__device__ __forceinline__ void ink2g_block_load16(const uint8_t* data, const Ink2gBf16Block* blocks,
                                                    int64_t pos, uint4& a, uint4& b) {
  const uint2 descriptor = __ldg(reinterpret_cast<const uint2*>(blocks) + pos / 256);
  const uint8_t* p = data + descriptor.x;
  const unsigned lane = unsigned(pos) & 255u;
  if (descriptor.y >> 24) {
    const uint4* raw = reinterpret_cast<const uint4*>(p + 2 * lane);
    a = __ldcs(raw);
    b = __ldcs(raw + 1);
    return;
  }
  const unsigned base = (descriptor.y >> 16) & 255u;
  const uint4 signs = __ldcs(reinterpret_cast<const uint4*>(p + lane));
  const uint2 deltas = __ldcs(reinterpret_cast<const uint2*>(p + 256 + lane / 2));
  a = ink2g_unpack_bf16_half(signs.x, signs.y, deltas.x, base);
  b = ink2g_unpack_bf16_half(signs.z, signs.w, deltas.y, base);
}
