// Public Engine API, same JSONL input as qwen4exp_ids. No chat rendering.
#include "ninfer/engine.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdlib>
#include <iostream>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) try {
    if (argc != 4) throw std::runtime_error("ninfer_ids MODEL DEPTH CONTEXT");
    unsigned depth = std::stoul(argv[2]);
    ninfer::EngineOptions cfg;
    cfg.artifact_path = argv[1];
#ifdef NINFER_ALL
    const char* table = std::getenv("NINFER_TABLE");
    if (!table || !*table) throw std::runtime_error("set NINFER_TABLE to the pinned table artifact");
    cfg.ngram_table.path = table;
#endif
    cfg.max_context = std::stoul(argv[3]);
    cfg.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(cfg.max_context);
    cfg.kv_cache = ninfer::KvCacheStorage::Fp8E4M3Row256;
    cfg.context_cache.enabled = false;
    cfg.context_cache.host_state_slots = 0;
    cfg.context_cache.host_kv_capacity_bytes = 0;
    if (depth) {
#ifdef NINFER_ALL
        cfg.speculative.backend = ninfer::SpeculativeBackend::DFlash2;
        cfg.speculative.draft_min_p = 0.7F;
#else
        cfg.speculative.backend = ninfer::SpeculativeBackend::Mtp;
#endif
        cfg.speculative.draft_tokens = depth;
    }
    auto start = Clock::now();
    ninfer::Engine engine(std::move(cfg));
    std::cout << json{{"kind","config"}, {"depth",depth}, {"kv","fp8"},
#ifdef NINFER_ALL
                      {"backend", depth ? "dflash2" : "plain"}, {"ngram_table", table},
                      {"draft_min_p", depth ? json(0.7) : json(nullptr)},
#endif
                      {"context",engine.options().max_context},
                      {"chunk",engine.options().prefill_chunk},
                      {"load_s",std::chrono::duration<double>(Clock::now()-start).count()}} << std::endl;
    for (std::string line; std::getline(std::cin,line);) {
        auto c = json::parse(line);
        auto ids = c.at("ids").get<std::vector<ninfer::TokenId>>();
        auto prompt = engine.prepare_tokens(ids, false);
        ninfer::RequestOptions req;
        req.execution.sampling.temperature = 0;
        req.execution.allow_prefix_reuse = false;
        req.execution.requested_output_tokens = c.at("limit").get<unsigned>();
        req.stop.include_model_defaults = false;
        req.stop.token_ids = {248046,248044};
        req.stop.publish_stop_token = true;
        req.output.raw = true;
        start = Clock::now();
        auto r = engine.submit(std::move(prompt), std::move(req), ninfer::OutputConsumerMode::Aggregate,
                               {.phase_timings=true}).wait();
        auto wall = std::chrono::duration<double>(Clock::now()-start).count();
        if (r.reused_prompt_tokens || r.prompt.prompt_tokens != ids.size())
            throw std::runtime_error("cached or mismatched prompt");
        auto &tokens = r.generated_token_ids;
        auto n = tokens.size();
        json stop = nullptr;
        if (n && (tokens.back()==248046 || tokens.back()==248044)) {
            tokens.pop_back();
            stop = tokens.size();
        }
        std::cout << json{{"kind",c.at("kind")},{"name",c.at("name")},{"prompt",ids.size()},
                          {"tokens",tokens},{"processed",n},{"stop",stop},{"cached",r.reused_prompt_tokens},
                          {"wall_s",wall},{"ttft_s",r.timings.prompt_wall_seconds},
                          {"decode_s",r.timings.generation_wall_seconds},{"token_times_s",json::array()},
                          {"spec",{{"accepted",r.speculative.accepted_tokens},
                                   {"drafted",r.speculative.drafted_tokens},{"rounds",r.speculative.rounds}}}}
                  << std::endl;
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
