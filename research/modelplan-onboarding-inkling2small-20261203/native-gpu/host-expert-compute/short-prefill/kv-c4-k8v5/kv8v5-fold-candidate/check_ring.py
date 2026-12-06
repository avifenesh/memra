"""Compile both native fold bodies as host C++ and compare every result bit."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

PARENT = "a41f82c608da5d4fcb8e0b5d9ffb9b12effc413e"
PREFIX = "crates/memra-engine/cu/"


def functions(source):
    top = source.index("// Visit V in chronological order.")
    end = source.index("template <bool Batched", top)
    return source[top:end]


def main(checkout):
    definition = """
    #include <algorithm>
    #include <cmath>
    #include <cstdint>
    #include <cstdio>
    #include <cstring>
    #include <random>
    #include <vector>
    using std::min;
    #define __device__
    #define __forceinline__ inline
    using __half = _Float16;
    inline float __half2float(__half x) { return float(x); }
    inline double __fma_rn(double x, double y, double z) { return std::fma(x,y,z); }
    """
    for arm in ("control", "candidate"):
        def source(filename):
            path = PREFIX + filename
            if arm == "control":
                return subprocess.check_output(["git", "show", PARENT + ":" + path], cwd=checkout, text=True)
            return (checkout / path).read_text()
        packed = source("inkling2_packed_kv.cuh").split("__device__ __forceinline__ void ink2g_store_code")[0]
        definition += f"namespace {arm} {{\n" + packed + functions(source("inkling2_gpu.cu")) + "\n}\n"
    main_cpp = """
    int main() {
      std::mt19937 rng(18871);
      int checked = 0;
      int cases = 0;
      for (int width : {1, 31, 32, 33, 63, 64, 96, 256, 1024}) {
        for (int cap : {1, 3, 17, 251, 1024}) {
          const int groups = (width * cap + 31) / 32;
          std::vector<control::Ink2gQ5Group> original(groups);
          std::vector<candidate::Ink2gQ5Group> changed(groups);
          for (auto &group : original) {
            group.scale = __half((rng() % 255) / 4096.f);
            for (auto &byte : group.low) byte = rng();
            for (auto &byte : group.high) byte = rng();
          }
          std::memcpy(changed.data(), original.data(), groups*sizeof(original[0]));
          std::vector<double> scores(cap);
          for (auto &score : scores) score = (int(rng() % 10001)-5000) / 7001.0;
          for (int keys : {1, (cap+1)/2, cap}) {
            for (int oldest : {0, 7, cap-1, 3*cap+17}) {
              const int64_t pos = oldest+keys-1;
              ++cases;
              for (int channel=0; channel<width; ++channel) {
                const double a = control::ink2g_ordered_value_sum(scores.data(), original.data(), cap, pos, keys, width, channel);
                const double b = candidate::ink2g_ordered_value_sum(scores.data(), changed.data(), cap, pos, keys, width, channel);
                if (std::memcmp(&a, &b, sizeof(a))) return 1;
                ++checked;
              }
            }
          }
        }
      }
      std::printf("%d %d\\n", cases, checked);
    }
    """
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        cpp = folder / "fold.cpp"
        cpp.write_text(definition + main_cpp)
        binary = folder / "fold"
        subprocess.run(["c++", "-O2", "-std=c++17", cpp, "-o", binary], check=True)
        cases, channels = map(int, subprocess.check_output([binary], text=True).split())
        print(json.dumps(dict(native_parent=PARENT, geometries_including_repeats=cases,
                              channel_results_bit_exact=channels, max_width=1024, max_keys=1024,
                              input="seeded packed bytes and scores, aligned and unaligned widths, wrapped and unwrapped rings"), indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
