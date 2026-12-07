#include <cmath>
#include <cstdint>
#include <cstring>
extern "C" void reference(int n, int k, const uint16_t* w, const float* x, float* out) {
  for (int row = 0; row < n; ++row) {
    float sum = 0;
    for (int group = 0; group < k; group += 16) {
      float part = 0;
      for (int i = 0; i < 16; ++i) {
        uint32_t word = uint32_t(w[int64_t(row) * k + group + i]) << 16;
        float v;
        std::memcpy(&v, &word, sizeof(v));
        part = std::fma(v, x[group + i], part);
      }
      sum += part;
    }
    out[row] = sum;
  }
}
