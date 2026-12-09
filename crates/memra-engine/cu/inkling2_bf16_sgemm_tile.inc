// Included inside both launch entry points to keep the tiled arithmetic and loads identical.
  __shared__ __align__(16) float as[2][INK2G_SG_BK][INK2G_SG_BM];
  __shared__ __align__(16) float bs[2][INK2G_SG_BK][INK2G_SG_BN];
  const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
  const int m0 = blockIdx.y * INK2G_SG_BM, n0 = INK2G_COLUMN_TILE * INK2G_SG_BN;
  // loader: row (or weight row) tid / 2, inputs (tid & 1) * 8 .. + 8 of the step
  const int lr = tid >> 1, lk = (tid & 1) * 8;
  const bool xin = m0 + lr < m, win = n0 + lr < n;
  const float* xp = x + (int64_t)(m0 + lr) * ldx + lk;
  const int64_t woffset = (int64_t)(n0 + lr) * k + lk;
  float4 xa = make_float4(0.f, 0.f, 0.f, 0.f), xb = xa;
  uint4 wv = make_uint4(0u, 0u, 0u, 0u);
  auto fetch = [&](int k0) {
    if (xin) {
      xa = *reinterpret_cast<const float4*>(xp + k0);
      xb = *reinterpret_cast<const float4*>(xp + k0 + 4);
    }
    if (win) {
      if constexpr (packed) wv = ink2g_block_load8(reinterpret_cast<const uint8_t*>(w), blocks, woffset + k0);
      else wv = __ldcs(reinterpret_cast<const uint4*>(w + woffset + k0));
    }
  };
  auto stash = [&](int buf) {
    const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int i = 0; i < 8; i++) as[buf][lk + i][lr] = xv[i];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      bs[buf][lk + 2 * i][lr] = __uint_as_float(ww[i] << 16);
      bs[buf][lk + 2 * i + 1][lr] = __uint_as_float(ww[i] & 0xffff0000u);
    }
  };
  float acc[8][8], part[8][8];
#pragma unroll
  for (int i = 0; i < 8; i++)
#pragma unroll
    for (int j = 0; j < 8; j++) acc[i][j] = part[i][j] = 0.0f;
  const int steps = k / INK2G_SG_BK;
  fetch(0);
  stash(0);
  __syncthreads();
  for (int s = 0; s < steps; s++) {
    const int buf = s & 1;
    if (s + 1 < steps) fetch((s + 1) * INK2G_SG_BK);
#pragma unroll
    for (int kk = 0; kk < INK2G_SG_BK; kk++) {
      const float4 a0 = *reinterpret_cast<const float4*>(&as[buf][kk][ty * 4]);
      const float4 a1 = *reinterpret_cast<const float4*>(&as[buf][kk][64 + ty * 4]);
      const float4 b0 = *reinterpret_cast<const float4*>(&bs[buf][kk][tx * 4]);
      const float4 b1 = *reinterpret_cast<const float4*>(&bs[buf][kk][64 + tx * 4]);
      const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
      const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) part[i][j] = fmaf(a[i], b[j], part[i][j]);
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
#pragma unroll
      for (int j = 0; j < 8; j++) {
        acc[i][j] = __fadd_rn(acc[i][j], part[i][j]);
        part[i][j] = 0.0f;
      }
    if (s + 1 < steps) {
      stash(buf ^ 1);
      __syncthreads();
    }
  }
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int gm = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
    if (gm >= m) continue;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const int gn = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
      if (gn < n) y[(int64_t)gm * ldy + gn] = acc[i][j];
    }
  }
