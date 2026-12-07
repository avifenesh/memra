#define InitializeInjection InitializeDeviceActivities
#include "activity.cpp"
#undef InitializeInjection
#include <atomic>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
constexpr unsigned windows = 8;
constexpr unsigned apis = CUPTI_DRIVER_TRACE_CBID_SIZE;
struct Totals {
    std::atomic<uint64_t> calls{}, wall{}, cpu{}, crossed{};
};
Totals totals[windows + 1][2][apis];
uint32_t* active_window;
FILE* host_file;
CUpti_SubscriberHandle subscriber;
struct Interval {
    unsigned depth{}, window{}, cbid{};
    bool worker{};
    uint64_t wall{}, cpu{};
};
thread_local Interval interval;

uint64_t thread_cpu_ns() {
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)) std::abort();
    return uint64_t(t.tv_sec) * 1000000000ULL + uint64_t(t.tv_nsec);
}

void CUPTIAPI driver_call(void*, CUpti_CallbackDomain domain, CUpti_CallbackId cbid, const void* data) {
    if (domain != CUPTI_CB_DOMAIN_DRIVER_API || cbid >= apis) std::abort();
    auto& call = interval;
    auto site = static_cast<const CUpti_CallbackData*>(data)->callbackSite;
    if (site == CUPTI_API_ENTER) {
        if (call.depth++ != 0) return;
        call.window = __atomic_load_n(active_window, __ATOMIC_RELAXED);
        if (!call.window) return;
        if (call.window > windows) std::abort();
        static thread_local const bool worker = syscall(SYS_gettid) == getpid();
        call.worker = worker;
        call.cbid = cbid;
        call.wall = monotonic_ns();
        call.cpu = thread_cpu_ns();
    } else {
        // Enabling callbacks during CUDA initialization can expose an already-entered call.
        if (!call.depth) {
            if (__atomic_load_n(active_window, __ATOMIC_RELAXED)) std::abort();
            return;
        }
        if (--call.depth || !call.window) return;
        const uint64_t cpu = thread_cpu_ns() - call.cpu;
        const uint64_t wall = monotonic_ns() - call.wall;
        if (cbid != call.cbid) std::abort();
        auto& sum = totals[call.window][call.worker ? 0 : 1][cbid];
        sum.calls.fetch_add(1, std::memory_order_relaxed);
        sum.wall.fetch_add(wall, std::memory_order_relaxed);
        sum.cpu.fetch_add(cpu, std::memory_order_relaxed);
        if (__atomic_load_n(active_window, __ATOMIC_RELAXED) != call.window)
            sum.crossed.fetch_add(1, std::memory_order_relaxed);
    }
}

void finish_host_trace() {
    check(cuptiUnsubscribe(subscriber));
    for (unsigned window = 1; window <= windows; ++window) {
        for (unsigned thread = 0; thread < 2; ++thread) {
            for (unsigned api = 0; api < apis; ++api) {
                auto& sum = totals[window][thread][api];
                if (!sum.calls.load()) continue;
                const char* name = nullptr;
                check(cuptiGetCallbackName(CUPTI_CB_DOMAIN_DRIVER_API, api, &name));
                std::fprintf(host_file, "%u\t%s\t%s\t%llu\t%llu\t%llu\t%llu\n", window,
                    thread == 0 ? "main" : "other", name,
                    (unsigned long long)sum.calls.load(), (unsigned long long)sum.wall.load(),
                    (unsigned long long)sum.cpu.load(), (unsigned long long)sum.crossed.load());
            }
        }
    }
    std::fprintf(host_file, "# end\n");
    std::fclose(host_file);
}
}

static int start_tracing() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* marker = std::getenv("MEMRA_CUPTI_WINDOW");
        const char* output = std::getenv("MEMRA_CUPTI_HOST_TRACE");
        int fd = marker ? open(marker, O_RDONLY) : -1;
        if (fd < 0 || !output || !(host_file = std::fopen(output, "wx"))) std::abort();
        void* p = mmap(nullptr, sizeof(uint32_t), PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) std::abort();
        active_window = static_cast<uint32_t*>(p);
        InitializeDeviceActivities();
        check(cuptiSubscribe(&subscriber, driver_call, nullptr));
        check(cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_DRIVER_API));
        std::atexit(finish_host_trace);
    });
    return 1;
}
