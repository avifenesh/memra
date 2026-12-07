// CUDA 13 activity injection for Memra's JSON token server. Use a separate trace per process.
#include <cupti.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>

namespace {
FILE* trace;
FILE* products;
std::mutex write_lock;
size_t dropped_records;
size_t malformed_records;

void check(CUptiResult result) {
    if (result == CUPTI_SUCCESS) return;
    const char* message = nullptr;
    cuptiGetResultString(result, &message);
    std::fprintf(stderr, "Memra CUPTI tracer: %s\n", message ? message : "unknown error");
    std::abort();
}

uint64_t CUPTIAPI monotonic_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000ULL + uint64_t(t.tv_nsec);
}

void CUPTIAPI request_buffer(uint8_t** buffer, size_t* size, size_t* limit) {
    *size = 4ULL << 20;
    *limit = 0;
    *buffer = static_cast<uint8_t*>(std::aligned_alloc(64, *size));
    if (!*buffer) std::abort();
}

void CUPTIAPI return_buffer(CUcontext context, uint32_t stream, uint8_t* buffer, size_t, size_t used) {
    std::lock_guard<std::mutex> guard(write_lock);
    CUpti_Activity* activity = nullptr;
    CUptiResult status;
    while ((status = cuptiActivityGetNextRecord(buffer, used, &activity)) == CUPTI_SUCCESS) {
        uint64_t start, end, bytes = 0;
        uint32_t device, stream_id, copy_kind = 0;
        const char* name;
        char source[32] = "";
        if (activity->kind == CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) {
            auto* k = reinterpret_cast<CUpti_ActivityKernel10*>(activity);
            name = k->name; start = k->start; end = k->end; device = k->deviceId; stream_id = k->streamId;
            if (products && name && (std::strstr(name, "selected_product") ||
                    std::strstr(name, "routed_group_product") || std::strstr(name, "routed_gate_up_product"))) {
                std::fprintf(products, "%llu\t%llu\t%d\t%d\t%d\t%d\t%d\t%d\t%u\t%d\t%d\t%s\n",
                    (unsigned long long)start, (unsigned long long)end, k->gridX, k->gridY, k->gridZ,
                    k->blockX, k->blockY, k->blockZ, unsigned(k->registersPerThread),
                    k->staticSharedMemory, k->dynamicSharedMemory, name);
            }
        } else if (activity->kind == CUPTI_ACTIVITY_KIND_MEMCPY) {
            auto* m = reinterpret_cast<CUpti_ActivityMemcpy6*>(activity);
            name = "memcpy"; start = m->start; end = m->end; bytes = m->bytes; device = m->deviceId; stream_id = m->streamId; copy_kind = m->copyKind;
            if (m->copyKind == CUPTI_ACTIVITY_MEMCPY_KIND_HTOD) {
                if (m->srcKind == CUPTI_ACTIVITY_MEMORY_KIND_PINNED) std::snprintf(source, sizeof(source), "pinned\t");
                else if (m->srcKind == CUPTI_ACTIVITY_MEMORY_KIND_PAGEABLE) std::snprintf(source, sizeof(source), "pageable\t");
                else std::snprintf(source, sizeof(source), "kind-%u\t", unsigned(m->srcKind));
            }
        } else {
            continue;
        }
        if (!start || end < start || !name) { ++malformed_records; continue; }
        std::fprintf(trace, "%llu\t%llu\t%u\t%u\t%u\t%llu\t%s%s\n", (unsigned long long)start, (unsigned long long)end, device, stream_id, copy_kind, (unsigned long long)bytes, source, name);
    }
    if (status != CUPTI_ERROR_MAX_LIMIT_REACHED) check(status);
    size_t dropped = 0;
    check(cuptiActivityGetNumDroppedRecords(context, stream, &dropped));
    dropped_records += dropped;
    std::free(buffer);
}

void finish() {
    check(cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED));
    std::lock_guard<std::mutex> guard(write_lock);
    std::fprintf(trace, "# end\tdropped=%zu\tmalformed=%zu\n", dropped_records, malformed_records);
    std::fflush(trace);
    if (products) {
        std::fprintf(products, "# end\tdropped=%zu\tmalformed=%zu\n", dropped_records, malformed_records);
        std::fclose(products);
        products = nullptr;
    }
}
} // namespace

extern "C" int InitializeInjection() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* path = std::getenv("MEMRA_CUPTI_TRACE");
        if (!path || !(trace = std::fopen(path, "wx"))) { std::perror("MEMRA_CUPTI_TRACE"); std::abort(); }
        if (const char* shapes = std::getenv("MEMRA_CUPTI_EXPERT_SHAPES")) {
            if (!(products = std::fopen(shapes, "wx"))) { std::perror("MEMRA_CUPTI_EXPERT_SHAPES"); std::abort(); }
        }
        check(cuptiActivityRegisterTimestampCallback(monotonic_ns));
        check(cuptiActivityRegisterCallbacks(request_buffer, return_buffer));
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));
        check(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY));
        std::atexit(finish);
    });
    return 1;
}
