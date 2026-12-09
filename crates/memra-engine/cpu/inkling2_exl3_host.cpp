// Native CPU shard of a routed Inkling EXL3 wave. Source trellis and binary16 scales are borrowed.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>
#include <new>
#include <type_traits>

namespace {

struct Plane {
    const uint8_t *words;
    const float *su;
    const float *sv;
    int k, n, bits;
};

struct Expert {
    Plane gate, up, down;
    float weight;
};

static void rotate(float *v, int width) {
    constexpr float norm = 0.08838834764831845f;
    for (int block = 0; block < width; block += 128) {
        float *base = v + block;
        for (int stride = 1; stride < 128; stride *= 2) {
            for (int i = 0; i < 128; i += stride * 2) {
                for (int j = 0; j < stride; ++j) {
                    const float left = base[i+j], right = base[i+j+stride];
                    base[i+j] = left + right;
                    base[i+j+stride] = left - right;
                }
            }
        }
        for (int j = 0; j < 128; ++j) base[j] *= norm;
    }
}


constexpr int wide_columns = 32;
struct Projection {
    const Plane &p;
    const float *input;
    std::vector<float> rotated, output;
    Projection(const Plane &p, const float *x): p(p), input(x), rotated(p.k), output(p.n) {}
};

enum class Code { Mcg, Mul1 };

template<Code code>
inline __m512 wide_decode(__m512i states) {
    constexpr int rounding = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    if constexpr (code == Code::Mcg) {
        const __m512i hash = _mm512_mullo_epi32(states, _mm512_set1_epi32(0xcbac1fedU));
        const __m512i pair = _mm512_xor_si512(_mm512_and_si512(hash, _mm512_set1_epi32(0x8fff8fffU)),
                                               _mm512_set1_epi32(0x3b603b60U));
        const __m512 a = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(pair));
        const __m512 b = _mm512_cvtph_ps(_mm512_cvtepi32_epi16(_mm512_srli_epi32(pair, 16)));
        return _mm512_cvtph_ps(_mm512_cvtps_ph(_mm512_add_ps(a, b), rounding));
    } else {
        const __m512i hash = _mm512_mullo_epi32(states, _mm512_set1_epi32(0x83dcd12dU));
        const __m512i sum = _mm512_dpbusd_epi32(_mm512_set1_epi32(0x4b000000), hash, _mm512_set1_epi8(1));
        // The dot product accumulates the byte sum in the mantissa of 2^23.
        // FMA subtracts the exact contribution of that bias (2^23 * 887/131072).
        const __m512 actual = _mm512_castsi512_ps(sum);
        const __m512 value = _mm512_fmadd_ps(actual, _mm512_set1_ps(_cvtsh_ss(0x1eee)),
                                            _mm512_set1_ps(-56771.453125f));
        return _mm512_cvtph_ps(_mm512_cvtps_ph(value, rounding));
    }
}

// In the published tile, each of sixteen lanes owns a run of 1–4 words. Transpose
// those runs in registers with contiguous loads when no reordered cache exists.
template<int bits>
inline __m512i source_word(const __m512i (&raw)[bits], __m512i indices, int word) {
    if constexpr (bits == 1) return raw[0];
    const __m512i index = _mm512_add_epi32(indices, _mm512_set1_epi32(word));
    const __m512i first = _mm512_permutex2var_epi32(raw[0], index, raw[1]);
    if constexpr (bits == 2) return first;
    if constexpr (bits >= 3) {
        const __mmask16 upper = _mm512_cmpge_epi32_mask(index, _mm512_set1_epi32(32));
        if constexpr (bits == 3) return _mm512_mask_permutexvar_epi32(first, upper, index, raw[2]);
        else return _mm512_mask_blend_epi32(upper, first, _mm512_permutex2var_epi32(raw[2], index, raw[3]));
    }
}

template<int bits, Code code, int rows, int panels = 1>
void wide_product_rows(const Plane& p, const float* const (&inputs)[rows], float* const (&outputs)[rows], int col) {
    const auto* words = p.words + size_t(col) * 64 * bits;
    const size_t stride = size_t(p.n / wide_columns) * 64 * bits;
    const __m512i indices = _mm512_setr_epi32(0,bits,2*bits,3*bits,4*bits,5*bits,6*bits,7*bits,
                                               8*bits,9*bits,10*bits,11*bits,12*bits,13*bits,14*bits,15*bits);
    __m512 lo[panels][rows], hi[panels][rows];
    for (int panel = 0; panel < panels; ++panel)
        for (int t = 0; t < rows; ++t) lo[panel][t] = hi[panel][t] = _mm512_setzero_ps();
    const __m512i preceding = _mm512_setr_epi32(7,0,1,2,3,4,5,6,15,8,9,10,11,12,13,14);
    // Adjacent output tiles share the source K stride. Keep both accumulators local
    // while reading their contiguous trellis runs; each dot retains its original FMA order.
    for (int row = 0; row < p.k; row += 16, words += stride) {
        for (int panel = 0; panel < panels; ++panel) {
            __m512i group_words[bits + 1];
            __m512i raw[bits];
            for (int i = 0; i < bits; ++i) raw[i] = _mm512_loadu_si512(words + (panel * bits + i) * 64);
            for (int i = 0; i < bits; ++i) group_words[i + 1] = source_word<bits>(raw, indices, i);
            group_words[0] = _mm512_permutexvar_epi32(preceding, group_words[bits]);
            __m512i crossing[bits];
            for (int i = 0; i < bits; ++i) {
                crossing[i] = _mm512_or_si512(_mm512_slli_epi32(group_words[i], 16),
                                                               _mm512_srli_epi32(group_words[i + 1], 16));
            }
            #pragma GCC unroll 4
            for (int g = 0; g < 4; ++g) {
                #pragma GCC unroll 8
                for (int j = 0; j < 8; ++j) {
                    const int end = (g * 8 + j + 1) * bits;
                    const int word = (end - 1) / 32 + 1, used = (end - 1) % 32 + 1;
                    const __m512i state = used < 16
                        ? _mm512_srli_epi32(crossing[word - 1], 16 - used)
                        : _mm512_srli_epi32(group_words[word], 32 - used);
                    const __m512 weight = wide_decode<code>(_mm512_and_si512(state, _mm512_set1_epi32(65535)));
                    for (int t = 0; t < rows; ++t) {
                        const __m512 value = _mm512_set1_ps(inputs[t][row + 2 * g + (j & 1) + ((j & 2) ? 8 : 0)]);
                        if (j < 4) lo[panel][t] = _mm512_fmadd_ps(value, weight, lo[panel][t]);
                        else hi[panel][t] = _mm512_fmadd_ps(value, weight, hi[panel][t]);
                    }
                }
            }
        }
    }
    for (int panel = 0; panel < panels; ++panel) {
        for (int t = 0; t < rows; ++t) {
            auto* dest = outputs[t] + (col + panel) * wide_columns;
            _mm256_storeu_ps(dest, _mm512_castps512_ps256(lo[panel][t]));
            _mm256_storeu_ps(dest + 8, _mm512_castps512_ps256(hi[panel][t]));
            _mm256_storeu_ps(dest + 16, _mm512_extractf32x8_ps(lo[panel][t], 1));
            _mm256_storeu_ps(dest + 24, _mm512_extractf32x8_ps(hi[panel][t], 1));
        }
    }
}

template<int bits, Code code, int panels>
void wide_product(const Plane& p, const float* x, float* output, int col) {
    const float* inputs[1] = {x};
    float* outputs[1] = {output};
    wide_product_rows<bits,code,1,panels>(p, inputs, outputs, col);
}

template<Code code, int panels>
void wide_project(std::vector<Projection>& jobs, int threads) {
    const int count = jobs.size(), columns = jobs.front().p.n / wide_columns;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for
        for (int i = 0; i < count; ++i) {
            auto& job = jobs[i];
            for (int j = 0; j < job.p.k; ++j) job.rotated[j] = job.input[j] * job.p.su[j];
            rotate(job.rotated.data(), job.p.k);
        }
        #pragma omp for collapse(2) schedule(static)
        for (int i = 0; i < count; ++i) for (int tile = 0; tile < columns / panels; ++tile) {
            const int col = tile * panels;
            auto& job = jobs[i];
            const auto* x = job.rotated.data();
            auto* y = job.output.data();
            switch (job.p.bits) {
                case 1: wide_product<1,code,panels>(job.p,x,y,col); break;
                case 2: wide_product<2,code,panels>(job.p,x,y,col); break;
                case 3: wide_product<3,code,panels>(job.p,x,y,col); break;
                case 4: wide_product<4,code,panels>(job.p,x,y,col); break;
            }
        }
        #pragma omp for
        for (int i = 0; i < count; ++i) {
            auto& job = jobs[i];
            rotate(job.output.data(), job.p.n);
            for (int j = 0; j < job.p.n; ++j) job.output[j] *= job.p.sv[j];
        }
    }
}

template<Code code, int panels>
void evaluate(const Expert* experts, int count, const float* input, int threads,
              float gate_cap, float up_cap, float* outputs, int logical_h, int logical_f) {
    const int k = experts[0].gate.k, n = experts[0].gate.n;
    std::vector<float> padded_input;
    if (logical_h < k) {
        padded_input.resize(k, 0.f);
        std::copy_n(input, logical_h, padded_input.data());
        input = padded_input.data();
    }
    std::vector<Projection> first, second;
    first.reserve(count*2);
    for (int i = 0; i < count; ++i) {
        const auto &e = experts[i];
        first.emplace_back(e.gate,input);
        first.emplace_back(e.up,input);
    }
    wide_project<code,panels>(first, threads);
    for (int i = 0; i < count; ++i) {
        auto &gate = first[2*i].output;
        const auto &up = first[2*i+1].output;
        for (int j = 0; j < logical_f; ++j) {
            const float v = gate[j];
            gate[j] = ((gate_cap*std::tanh(v/gate_cap)) * (1.f/(1.f+std::exp(-v))))
                      * (up_cap*std::tanh(up[j]/up_cap)) * experts[i].weight;
        }
        // The GPU narrows the gate/up projections before applying the down projection.
        std::fill(gate.begin() + logical_f, gate.end(), 0.f);
        second.emplace_back(experts[i].down,gate.data());
    }
    wide_project<code,panels>(second, threads);
    for (int i = 0; i < count; ++i)
        std::copy_n(second[i].output.data(), logical_h, outputs + size_t(i) * logical_h);

}


}  // namespace

// Checkpoint scales are binary16 on disk. Account for their conversion on each cold
// wave so a source-layout timing needs no prior transformed weight or scale buffer.
struct SourcePlane {
    const uint8_t* words;
    const uint8_t* su;
    const uint8_t* sv;
    int k, n, bits;
};

struct SourceExpert { SourcePlane gate, up, down; float weight; };

static void convert_scale(const uint8_t* src, float* dest, int n) {
    for (int i = 0; i < n; i += 16)
        _mm512_storeu_ps(dest + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * i))));
}

static bool valid_experts(const SourceExpert* source, int count, int k, int n) {
    for (int i = 0; i < count; ++i) {
        const auto& e = source[i];
        if (e.gate.k != k || e.gate.n != n || e.up.k != k || e.up.n != n || e.down.k != n || e.down.n != k)
            return false;
        for (const auto* p : {&e.gate, &e.up, &e.down})
            if (!p->words || !p->su || !p->sv || p->bits < 1 || p->bits > 4)
                return false;
    }
    return true;
}

struct HostExpertViews {
    std::vector<float> scales;
    std::vector<Expert> experts;

    HostExpertViews(const SourceExpert* source, int count, int k, int n)
        : scales(size_t(count) * 3 * (size_t(k) + n)), experts(count) {
        for (int i = 0; i < count; ++i) {
            auto view = [&](const SourcePlane& p, int index) {
                float* su = scales.data() + ((size_t)i * 3 + index) * (size_t(k) + n);
                float* sv = su + p.k;
                convert_scale(p.su, su, p.k);
                convert_scale(p.sv, sv, p.n);
                return Plane{p.words, su, sv, p.k, p.n, p.bits};
            };
            const auto& e = source[i];
            experts[i] = {view(e.gate, 0), view(e.up, 1), view(e.down, 2), e.weight};
        }
    }
};

extern "C" int memra_ink2_host_experts_panels(const SourceExpert* source, int count, const float* input, int mul1,
        int threads, float gate_cap, float up_cap, float* output, int logical_h, int logical_f, int panels) noexcept try {
    if (!source || !input || !output || count < 1 || count > 8 || threads < 1 || (mul1 != 0 && mul1 != 1) || (panels != 1 && panels != 2)) return 1;
    const int k = source[0].gate.k, n = source[0].gate.n;
    if (logical_h <= 0 || logical_f <= 0 || k < logical_h || n < logical_f || k - logical_h >= 128 || n - logical_f >= 128 ||
        k % 128 || n % 128 || !(gate_cap > 0) || !(up_cap > 0)) return 2;
    if (!valid_experts(source, count, k, n)) return 2;
    HostExpertViews prepared(source, count, k, n);
    const auto& experts = prepared.experts;
    auto run = [&](auto width) {
        constexpr int tiles = decltype(width)::value;
        if (mul1) evaluate<Code::Mul1,tiles>(experts.data(), count, input, threads, gate_cap, up_cap, output, logical_h, logical_f);
        else evaluate<Code::Mcg,tiles>(experts.data(), count, input, threads, gate_cap, up_cap, output, logical_h, logical_f);
    };
    if (panels == 2) run(std::integral_constant<int, 2>{});
    else run(std::integral_constant<int, 1>{});
    return 0;
} catch (const std::bad_alloc&) {
    return 3;
} catch (...) {
    return 4;
}

extern "C" int memra_ink2_host_experts(const SourceExpert* source, int count, const float* input, int mul1,
        int threads, float gate_cap, float up_cap, float* output, int logical_h, int logical_f) noexcept {
    return memra_ink2_host_experts_panels(source, count, input, mul1, threads, gate_cap, up_cap, output, logical_h, logical_f, 1);
}

// A routed token and its expert weight. Results retain assignment order.
struct HostAssignment {
    int group, row;
    float weight;
};

namespace {
struct ProductTile {
    int jobs[4];
    int count;
};

template <int bits, Code code, int rows, int panels = 1>
inline void tile_product(std::vector<Projection>& jobs, const ProductTile& tile, int col) {
    const float* inputs[rows];
    float* outputs[rows];
    for (int i = 0; i < rows; ++i) {
        auto& job = jobs[tile.jobs[i]];
        inputs[i] = job.rotated.data();
        outputs[i] = job.output.data();
    }
    wide_product_rows<bits, code, rows, panels>(jobs[tile.jobs[0]].p, inputs, outputs, col);
}

template <Code code, int rows, int panels = 1>
inline void product_columns(std::vector<Projection>& jobs, const ProductTile& tile, int col) {
    switch (jobs[tile.jobs[0]].p.bits) {
    case 1:
        tile_product<1, code, rows, panels>(jobs, tile, col);
        break;
    case 2:
        tile_product<2, code, rows, panels>(jobs, tile, col);
        break;
    case 3:
        tile_product<3, code, rows, panels>(jobs, tile, col);
        break;
    case 4:
        tile_product<4, code, rows, panels>(jobs, tile, col);
        break;
    }
}

template <Code code, bool dynamic, int panels>
void project_tiles(std::vector<Projection>& jobs, const std::vector<ProductTile>& tiles, int threads) {
    const int columns = jobs.front().p.n / (wide_columns * panels);
    auto product = [&](const ProductTile& tile, int index) {
        const int first = index * panels;
        if (tile.count == 1) {
            product_columns<code, 1, panels>(jobs, tile, first);
            return;
        }
        constexpr int span = panels % 4 == 0 ? 4 : 1;
        for (int col = first; col < first + panels; col += span) {
            if (tile.count == 4) product_columns<code, 4, span>(jobs, tile, col);
            else if (tile.count == 3) product_columns<code, 3, span>(jobs, tile, col);
            else product_columns<code, 2, span>(jobs, tile, col);
        }
    };
#pragma omp parallel num_threads(threads)
    {
#pragma omp for schedule(static)
        for (size_t i = 0; i < jobs.size(); ++i) {
            auto& job = jobs[i];
            for (int j = 0; j < job.p.k; ++j)
                job.rotated[j] = job.input[j] * job.p.su[j];
            rotate(job.rotated.data(), job.p.k);
        }
        if constexpr (dynamic) {
            // One share of a matrix's columns per claim lets an available worker
            // take the next span while its peers finish a more expensive row tile.
            const int grain = std::max(1, columns / omp_get_num_threads());
#pragma omp for collapse(2) schedule(dynamic,grain)
            for (size_t i = 0; i < tiles.size(); ++i)
                for (int col = 0; col < columns; ++col)
                    product(tiles[i], col);
        } else {
#pragma omp for collapse(2) schedule(static)
            for (size_t i = 0; i < tiles.size(); ++i)
                for (int col = 0; col < columns; ++col)
                    product(tiles[i], col);
        }
#pragma omp for schedule(static)
        for (size_t i = 0; i < jobs.size(); ++i) {
            auto& job = jobs[i];
            rotate(job.output.data(), job.p.n);
            for (int j = 0; j < job.p.n; ++j)
                job.output[j] *= job.p.sv[j];
        }
    }
}

template <Code code>
void schedule_tiles(std::vector<Projection>& jobs, const std::vector<ProductTile>& tiles, int threads, int panels) {
    const char* schedule = std::getenv("MEMRA_INKLING_EXL3_HOST_DYNAMIC_COLUMNS");
    const bool dynamic = schedule && std::strcmp(schedule, "1") == 0 &&
        std::all_of(jobs.begin(), jobs.end(), [](const Projection& job) { return job.p.bits == 3; });
    if (panels == 2 && jobs.front().p.n % (8 * wide_columns) == 0) {
        if (dynamic) project_tiles<code, true, 8>(jobs, tiles, threads);
        else project_tiles<code, false, 8>(jobs, tiles, threads);
        return;
    }
    if (panels == 2) {
        if (dynamic) project_tiles<code, true, 2>(jobs, tiles, threads);
        else project_tiles<code, false, 2>(jobs, tiles, threads);
    } else {
        if (dynamic) project_tiles<code, true, 1>(jobs, tiles, threads);
        else project_tiles<code, false, 1>(jobs, tiles, threads);
    }
}

template <Code code>
void evaluate_chunk(const std::vector<Expert>& experts, const HostAssignment* pairs, int count, const float* input,
                    int rows, int h, int f, int threads, int width, float gate_cap, float up_cap, float* output, int panels) {
    const int k = experts[0].gate.k;
    std::vector<float> padded;
    if (h < k) {
        padded.resize(static_cast<size_t>(rows) * k);
        for (int row = 0; row < rows; ++row)
            std::copy_n(input + size_t(row) * h, h, padded.data() + size_t(row) * k);
        input = padded.data();
    }
    std::vector<Projection> first, second;
    first.reserve(2 * count);
    second.reserve(count);
    std::vector<std::vector<int>> by_expert(experts.size());
    for (int i = 0; i < count; ++i) {
        const auto& assignment = pairs[i];
        const auto& expert = experts[assignment.group];
        const float* x = input + size_t(assignment.row) * k;
        first.emplace_back(expert.gate, x);
        first.emplace_back(expert.up, x);
        by_expert[assignment.group].push_back(i);
    }
    std::vector<ProductTile> first_tiles, down_tiles;
    for (const auto& assignments : by_expert) {
        for (size_t index = 0; index < assignments.size();) {
            const auto left = assignments.size() - index;
            const int n = static_cast<int>(std::min<size_t>(left, width));
            ProductTile gate{}, up{}, down{};
            gate.count = up.count = down.count = n;
            for (int j = 0; j < n; ++j) {
                down.jobs[j] = assignments[index + j];
                gate.jobs[j] = 2 * down.jobs[j];
                up.jobs[j] = gate.jobs[j] + 1;
            }
            first_tiles.push_back(gate);
            first_tiles.push_back(up);
            down_tiles.push_back(down);
            index += n;
        }
    }
    schedule_tiles<code>(first, first_tiles, threads, panels);
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int i = 0; i < count; ++i) {
        auto& gate = first[2 * i].output;
        const auto& up = first[2 * i + 1].output;
        for (int j = 0; j < f; ++j) {
            const float v = gate[j];
            gate[j] = ((gate_cap * std::tanh(v / gate_cap)) * (1.f / (1.f + std::exp(-v)))) *
                      (up_cap * std::tanh(up[j] / up_cap)) * pairs[i].weight;
        }
        std::fill(gate.begin() + f, gate.end(), 0.f);
    }
    for (int i = 0; i < count; ++i)
        second.emplace_back(experts[pairs[i].group].down, first[2 * i].output.data());
    schedule_tiles<code>(second, down_tiles, threads, panels);
    for (int i = 0; i < count; ++i)
        std::copy_n(second[i].output.data(), h, output + size_t(i) * h);
}
} // namespace

// Results are stored in caller-supplied pair order, independent of the tile schedule.
extern "C" int memra_ink2_host_batch_panels(const SourceExpert* source, int groups, const HostAssignment* pairs, int count,
                                     const float* input, int rows, int h, int f, int mul1, int threads, int width,
                                     float gate_cap, float up_cap, float* output, int panels) noexcept try {
    if (!source || !pairs || !input || !output || groups < 1 || groups > count || count < 1 || count > 128 ||
        rows < 1 || rows > 128 || threads < 1 || (mul1 != 0 && mul1 != 1) ||
        (panels != 1 && panels != 2) || (width != 1 && width != 2 && width != 4) || !(gate_cap > 0) || !(up_cap > 0))
        return 1;
    const int k = source[0].gate.k, n = source[0].gate.n;
    if (h <= 0 || f <= 0 || k < h || n < f || k - h >= 128 || n - f >= 128 || k % 128 || n % 128)
        return 2;
    for (int i = 0; i < count; ++i)
        if (pairs[i].group < 0 || pairs[i].group >= groups || pairs[i].row < 0 || pairs[i].row >= rows)
            return 2;
    if (!valid_experts(source, groups, k, n))
        return 2;
    HostExpertViews prepared(source, groups, k, n);
    const auto& experts = prepared.experts;
    if (mul1)
        evaluate_chunk<Code::Mul1>(experts, pairs, count, input, rows, h, f, threads, width, gate_cap, up_cap,
                                   output, panels);
    else
        evaluate_chunk<Code::Mcg>(experts, pairs, count, input, rows, h, f, threads, width, gate_cap, up_cap,
                                  output, panels);
    return 0;
} catch (const std::bad_alloc&) {
    return 3;
} catch (...) {
    return 4;
}

extern "C" int memra_ink2_host_batch(const SourceExpert* source, int groups, const HostAssignment* pairs, int count,
                                     const float* input, int rows, int h, int f, int mul1, int threads, int width,
                                     float gate_cap, float up_cap, float* output) noexcept {
    return memra_ink2_host_batch_panels(source, groups, pairs, count, input, rows, h, f, mul1, threads, width,
                                        gate_cap, up_cap, output, 1);
}
