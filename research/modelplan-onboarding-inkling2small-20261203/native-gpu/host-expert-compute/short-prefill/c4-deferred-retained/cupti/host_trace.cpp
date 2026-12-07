#include "trace_now.inc"
#include <cerrno>
#include <string>
#include <thread>

static void publish(const std::string& path) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    if (fd < 0 || close(fd) != 0) std::abort();
}

extern "C" int InitializeInjection() {
    const char* trigger = std::getenv("MEMRA_CUPTI_DEFER");
    if (!trigger) return start_tracing();
    static std::once_flag initialized;
    std::call_once(initialized, [gate = std::string(trigger)] {
        // No CUPTI API runs until the benchmark finishes its untraced requests.
        std::thread([gate] {
            int fd;
            do { fd = open(gate.c_str(), O_RDONLY | O_CLOEXEC); } while (fd < 0 && errno == EINTR);
            if (fd < 0) std::abort();
            char command = 0; ssize_t n;
            do { n = read(fd, &command, 1); } while (n < 0 && errno == EINTR);
            close(fd);
            if (n != 1 || command != 'T') return;
            start_tracing();
            publish(gate + ".active");
        }).detach();
        publish(gate + ".loaded");
    });
    return 1;
}
