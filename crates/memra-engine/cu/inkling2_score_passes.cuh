#pragma once
#include <stdint.h>
#include <stddef.h>

namespace ink2g_score_passes {
// Each score/fold block owns one independent (query row, query head). A compact pass
// can cross row boundaries without changing which grouped K/V head the query reads.
struct QueryHead { int row; int head; int64_t slot; };

#ifdef __CUDACC__
__host__ __device__
#endif
inline QueryHead compact_index(int block, int first_head, int heads) {
    const int offset = block + first_head;
    return {offset / heads, offset % heads, block};
}

// A zero width selects the ordinary whole-row launch. Balance the shortened last
// pass across all launches and use the compact addressing only when it removes a pass.
inline int compact_width(int rows, int heads, int64_t live, size_t words) {
    if (rows <= 1 || heads < 1 || heads > 65535 || live < 1) return 0;
    const size_t slots = words / static_cast<size_t>(live);
    if (slots < static_cast<size_t>(heads)) return 0;
    const size_t whole_rows = slots / heads < 65535 ? slots / heads : 65535;
    const uint64_t ordinary = 1 + (static_cast<uint64_t>(rows) - 1) / whole_rows;
    if (ordinary == 1) return 0;
    const uint64_t total = static_cast<uint64_t>(rows) * heads;
    const uint64_t limit = slots < 65535 ? slots : 65535;
    const uint64_t passes = 1 + (total - 1) / limit;
    return passes < ordinary ? static_cast<int>(1 + (total - 1) / passes) : 0;
}
}
