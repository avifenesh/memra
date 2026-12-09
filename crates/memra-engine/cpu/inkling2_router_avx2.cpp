#include <cstdint>
#include <immintrin.h>

// All eight rows share a load of eight BF16 coefficients. Preserve the GPU
// projection's ordered group-of-16 FMA and the ordered sum of group results.
extern "C" void memra_ink2_host_router8(const uint16_t* weights, const float* x, float* y,
                                        int threads) noexcept {
    constexpr int columns = 384, width = 4608, rows = 8;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int tile = 0; tile < columns; tile += 16) {
        for (int col = tile; col < tile + 16; col += 8) {
            const uint16_t* panel = weights + col * width;
            __m256 total[rows]{};
            for (int g = 0; g < width; g += 16) {
                __m256 part[rows]{};
                for (int k = g; k < g + 16; ++k) {
                    const auto words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(panel + 8 * k));
                    const auto w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
                    for (int r = 0; r < rows; ++r)
                        part[r] = _mm256_fmadd_ps(_mm256_set1_ps(x[r * width + k]), w, part[r]);
                }
                for (int r = 0; r < rows; ++r) total[r] = _mm256_add_ps(total[r], part[r]);
            }
            for (int r = 0; r < rows; ++r) _mm256_storeu_ps(y + r * columns + col, total[r]);
        }
    }
}
