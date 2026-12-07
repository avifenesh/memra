#include <cstddef>
#include <cstdint>
#include <cerrno>
#include <immintrin.h>
#include <linux/perf_event.h>
#include <omp.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

extern "C" void memra_evict_field(const void* address, std::size_t length) {
    if (length == 0) return;
    auto start = reinterpret_cast<std::uintptr_t>(address);
    auto end = start + length;
    for (auto line = start & ~std::uintptr_t{63}; line < end; line += 64)
        _mm_clflush(reinterpret_cast<const void*>(line));
    _mm_mfence();
}

extern "C" int memra_thread_locations(int count, int* tids, int* cpus) {
    int observed = 0;
#pragma omp parallel num_threads(count)
    {
        auto i = omp_get_thread_num();
        tids[i] = static_cast<int>(syscall(SYS_gettid));
        cpus[i] = sched_getcpu();
#pragma omp single
        observed = omp_get_num_threads();
    }
    return observed;
}

extern "C" int memra_perf_open(int tid, unsigned config) {
    perf_event_attr event{};
    event.size = sizeof(event);
    event.type = PERF_TYPE_HARDWARE;
    event.config = config;
    event.disabled = 1;
    event.exclude_kernel = 1;
    event.exclude_hv = 1;
    event.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    int fd = syscall(SYS_perf_event_open, &event, tid, -1, -1, PERF_FLAG_FD_CLOEXEC);
    return fd < 0 ? -errno : fd;
}
