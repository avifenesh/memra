  constexpr int warps = 8, width = 512;
  // Padding each 16-word inner product gives the 32 lanes distinct banks on scalar reads.
  constexpr int input_stride = layout == 1 ? 17 : 16;
  __shared__ __align__(16) float inputs[rows][32 * input_stride];
  __shared__ float partials[warps][rows][33];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int col = column_block * warps + warp;
  float acc = 0.f;
  for (int k0 = 0; k0 < k; k0 += width) {
    for (int i = threadIdx.x; i < rows * width; i += blockDim.x) {
      const int row = i / width, p = i % width;
      inputs[row][ink2g_shared_input_position<layout>(p)] = row < m && k0 + p < k ? x[row * k + k0 + p] : 0.f;
    }
    __syncthreads();
    const int group = lane * 16;
    if (col < n && k0 + group < k) {
      const int64_t pos = int64_t(col) * k + k0 + group;
      uint4 a, b;
      if constexpr (!paired_load) {
        a = ink2g_block_load8(w, table, pos);
        b = ink2g_block_load8(w, table, pos + 8);
      } else {
        ink2g_block_load16(w, table, pos, a, b);
      }
      const uint32_t words[] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int r = 0; r < rows; ++r) {
        float part = 0.f;
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
          const float* address = &inputs[r][ink2g_shared_input_position<layout>(group + 4 * chunk)];
          float4 v;
          if constexpr (layout == 1) v = make_float4(address[0], address[1], address[2], address[3]);
          else v = *reinterpret_cast<const float4*>(address);
          const uint32_t lo = words[2 * chunk], hi = words[2 * chunk + 1];
          part = fmaf(v.x, __uint_as_float(lo << 16), part);
          part = fmaf(v.y, __uint_as_float(lo & 0xffff0000u), part);
          part = fmaf(v.z, __uint_as_float(hi << 16), part);
          part = fmaf(v.w, __uint_as_float(hi & 0xffff0000u), part);
        }
        partials[warp][r][lane] = part;
      }
    }
    __syncwarp();
    if (col < n && lane < m) {
      const int groups = min(32, (k - k0) / 16);
      for (int g = 0; g < groups; ++g) acc = __fadd_rn(acc, partials[warp][lane][g]);
    }
    __syncthreads();
  }
  if (col < n && lane < m) y[int64_t(lane) * n + col] = acc;
