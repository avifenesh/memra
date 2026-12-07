// Replay layer-owned and geometry-shared expert slots on the same ordered routes.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

using Words = std::vector<int32_t>;
using Rank = std::tuple<int, int, int>;

struct Request {
    int layer;
    Words ids;
    Words counts;
    Words next;
};

struct Pool {
    int capacity = 0;
    std::map<int, Rank> resident;
    std::set<Rank> queue;

    void update(int id, int score, int time) {
        const Rank rank{score, time, -id};
        auto previous = resident.find(id);
        if (previous != resident.end()) queue.erase(previous->second);
        resident[id] = rank;
        queue.insert(rank);
    }

    void trim() {
        while (static_cast<int>(queue.size()) > capacity) {
            resident.erase(-std::get<2>(*queue.begin()));
            queue.erase(queue.begin());
        }
        assert(queue.size() == resident.size());
    }
};

struct Input {
    explicit Input(const char* path) : stream(path, std::ios::binary) {}
    Words read(size_t n) {
        Words words(n);
        stream.read(reinterpret_cast<char*>(words.data()), n * sizeof(int32_t));
        if (!stream) throw std::runtime_error("truncated replay input");
        return words;
    }
    std::ifstream stream;
};

Words simulate(const std::vector<Request>& steps, const Words& groups, const Words& slots,
               int expert_count, int first_late, bool oracle) {
    const int layers = static_cast<int>(slots.size());
    const int total_ids = layers * expert_count;
    std::vector<Pool> pools(*std::max_element(groups.begin(), groups.end()) + 1);
    for (int l = 0; l < layers; ++l) pools.at(groups[l]).capacity += slots[l];
    const int start = oracle ? first_late * layers : 0;
    if (oracle) {
        Words first(total_ids, -1);
        for (int i = static_cast<int>(steps.size()) - 1; i >= start; --i)
            for (int id : steps[i].ids) first[id] = i;
        for (int id = 0; id < total_ids; ++id)
            if (first[id] >= 0) pools[groups[id / expert_count]].update(id, -first[id], 0);
        for (auto& pool : pools) pool.trim();
    }
    Words votes(total_ids), last(total_ids, -1);
    Words misses;
    for (int i = start; i < static_cast<int>(steps.size()); ++i) {
        const Request& request = steps[i];
        const int grant = i / layers;
        if (!oracle && request.layer == 0) {
            for (int& vote : votes) vote = vote * 7 / 8;
            for (auto& pool : pools) {
                pool.queue.clear();
                for (auto& [id, rank] : pool.resident) {
                    rank = {votes[id], last[id], -id};
                    pool.queue.insert(rank);
                }
            }
        }
        auto& pool = pools.at(groups[request.layer]);
        int absent = 0;
        for (int id : request.ids) absent += pool.resident.count(id) == 0;
        if (grant >= first_late) misses.push_back(absent);
        for (size_t j = 0; j < request.ids.size(); ++j) {
            const int id = request.ids[j];
            if (oracle) {
                pool.update(id, -request.next[j], 0);
            } else {
                votes[id] += request.counts[j] * 1024;
                last[id] = grant;
                pool.update(id, votes[id], last[id]);
            }
        }
        pool.trim();
    }
    return misses;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Input in(argv[1]);
    std::ofstream out(argv[2], std::ios::binary);
    const Words h = in.read(6);
    const int layers = h[0];
    const int experts = h[1];
    const int width = h[2];
    const int grants = h[3];
    const int late = h[4];
    const int cases = h[5];
    assert(layers > 0 && experts > 0 && width > 0 && grants > late && late >= 0 && cases > 0);
    const Words shared = in.read(layers), slots = in.read(layers), fixed = in.read(layers * experts);
    Words local(layers);
    for (int l = 0; l < layers; ++l) local[l] = l;
    for (int c = 0; c < cases; ++c) {
        std::vector<Request> steps;
        for (int t = 0; t < grants; ++t) {
            for (int l = 0; l < layers; ++l) {
                Request step{l, {}, {}, {}};
                std::map<int, int> unique;
                for (int e : in.read(width)) {
                    assert(e >= 0 && e < experts);
                    int id = l * experts + e;
                    if (!fixed[id]) ++unique[id];
                }
                for (auto [id, count] : unique) {
                    step.ids.push_back(id);
                    step.counts.push_back(count);
                }
                steps.push_back(std::move(step));
            }
        }
        Words next(layers * experts, static_cast<int>(steps.size()));
        for (int i = static_cast<int>(steps.size()) - 1; i >= 0; --i) {
            for (int id : steps[i].ids) {
                steps[i].next.push_back(next[id]);
                next[id] = i;
            }
        }
        for (bool oracle : {true, false}) {
            for (const auto& groups : {local, shared}) {
                const Words misses = simulate(steps, groups, slots, experts, late, oracle);
                out.write(reinterpret_cast<const char*>(misses.data()), misses.size() * sizeof(int32_t));
            }
        }
    }
    if (!out || in.stream.peek() != std::char_traits<char>::eof()) return 1;
}
