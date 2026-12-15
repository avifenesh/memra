// Read the pre-normalization BF16 logits on the pinned NInfer causal scorer.
// This binary is only for fidelity; timing uses the uninstrumented generation engine.
#include "ninfer/engine.h"
#include "ninfer/ops/target_logprobs.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

using ninfer::Tensor;
constexpr int width = 248320;
static std::vector<float> row;
static int public_rows;
extern "C" void __real__ZN6ninfer3ops15target_logprobsERKNS_6TensorES3_iRS1_P11CUstream_st(
    const Tensor&, const Tensor&, int, Tensor&, cudaStream_t);
extern "C" void __wrap__ZN6ninfer3ops15target_logprobsERKNS_6TensorES3_iRS1_P11CUstream_st(
    const Tensor& logits, const Tensor& ids, int valid, Tensor& result, cudaStream_t stream) {
    __real__ZN6ninfer3ops15target_logprobsERKNS_6TensorES3_iRS1_P11CUstream_st(
        logits, ids, valid, result, stream);
    if (!row.empty() || valid <= 0 || valid > width || logits.ne[0] != width ||
        logits.numel() != width || logits.dtype != ninfer::DType::BF16 || !logits.is_contiguous())
        throw std::runtime_error("unexpected score tensor");
    std::vector<uint16_t> raw(width);
    if (cudaMemcpyAsync(raw.data(), logits.data, logits.bytes(), cudaMemcpyDeviceToHost, stream)
            != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess)
        throw std::runtime_error("logit readback failed");
    public_rows = valid;
    for (auto bits : raw) row.push_back(std::bit_cast<float>(uint32_t(bits) << 16));
}

int main(int argc, char** argv) try {
    if (argc != 4) throw std::runtime_error("ninfer_panel MODEL INPUT.ids OUTPUT.f32");
    std::ifstream input(argv[2], std::ios::binary);
    input.exceptions(std::ios::badbit | std::ios::failbit);
    auto word = [&] {
        uint32_t x;
        input.read(reinterpret_cast<char*>(&x), sizeof x);
        return x;
    };
    auto count = word();
    if (!count || count > 4096) throw std::runtime_error("bad row count");
    ninfer::EngineOptions cfg;
    cfg.artifact_path = argv[1];
#ifdef NINFER_ALL
    const char* table = std::getenv("NINFER_TABLE");
    if (!table || !*table) throw std::runtime_error("missing NINFER_TABLE");
    cfg.ngram_table.path = table;
#endif
    cfg.purpose = ninfer::EnginePurpose::CausalScoring;
    cfg.max_context = 4096;
    cfg.kv_cache = ninfer::KvCacheStorage::Fp8E4M3Row256;
    ninfer::Engine engine(std::move(cfg));
    auto file = std::fopen(argv[3], "wbx");
    if (!file) throw std::runtime_error("cannot exclusively create output");
    double worst = 0;
    for (unsigned i = 0; i < count; ++i) {
        auto n = word();
        if (!n || n >= 4096) throw std::runtime_error("bad prefix length");
        std::vector<ninfer::TokenId> ids;
        for (unsigned j = 0; j < n; ++j) ids.push_back(word());
        // Score A after the entire prefix. NInfer-all returns logprobs only;
        // NInfer-4090 additionally exposes the public-domain argmax.
        ids.push_back(32);
        row.clear();
#ifdef NINFER_ALL
        auto logprobs = engine.score_tokens(std::move(ids), n);
#else
        auto r = engine.score_tokens(std::move(ids), n, {.argmax=true});
        const auto& logprobs = r.logprobs;
#endif
        if (row.size() != width || public_rows != 248077 || logprobs.size() != 1 ||
            !std::all_of(row.begin(), row.end(), [](float x){ return std::isfinite(x); }))
            throw std::runtime_error("missing or nonfinite score row");
        double best = *std::max_element(row.begin(), row.begin() + public_rows);
        double sum = 0;
        for (int j = 0; j < public_rows; ++j) sum += std::exp(row[j] - best);
        double diff = std::abs(row[32] - best - std::log(sum) - logprobs[0]);
        if (!(diff < 1e-4))
            throw std::runtime_error("inconsistent captured scores");
#ifndef NINFER_ALL
        if (r.argmax.size() != 1 || unsigned(r.argmax[0]) >= unsigned(public_rows) || row.at(r.argmax[0]) != best)
            throw std::runtime_error("argmax mismatch");
#endif
        worst = std::max(diff, worst);
        if (std::fwrite(row.data(), sizeof(float), width, file) != width)
            throw std::runtime_error("short write");
        if (i == 0 || (i+1)%16 == 0 || i+1 == count)
            std::cout << i+1 << '/' << count << " public=" << public_rows
#ifndef NINFER_ALL
                      << " argmax=" << r.argmax[0]
#endif
                      << " max_logprob_diff=" << worst << std::endl;
    }
    if (input.peek() != EOF || std::fclose(file)) throw std::runtime_error("invalid file length or close error");
} catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
