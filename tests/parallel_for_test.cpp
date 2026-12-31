// SPDX-License-Identifier: AGPL-3.0-only
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "core/parallel_for.h"

namespace {
void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] parallel_for_test: %s\n", msg);
    std::exit(1);
  }
}
}  // namespace

int main() {
  std::printf("=== Body Simulator Unit Test: Persistent Parallel-For Thread Pool ===\n");
  const size_t nt = bs::default_num_threads();
  std::printf("[parallel_for_test] active threads=%zu\n", nt);
  require(nt >= 1u, "active threads >= 1");

  // 1. Exact completeness & zero duplicate writes across large array
  constexpr size_t kN = 100000u;
  std::vector<uint32_t> out(kN, 0u);
  bs::parallel_for(0u, kN, [&](size_t i) { out[i] = static_cast<uint32_t>((i * 2654435761ULL) ^ 0xA5A5u); }, 64u);
  for (size_t i = 0u; i < kN; ++i) {
    require(out[i] == static_cast<uint32_t>((i * 2654435761ULL) ^ 0xA5A5u), "element mismatch");
  }

  // 2. Nested re-entrancy safety (inner parallel_for runs serially without deadlock)
  std::vector<uint64_t> nested(64u, 0u);
  bs::parallel_for(0u, 64u, [&](size_t i) {
    uint64_t sum = 0u;
    bs::parallel_for(0u, 128u, [&](size_t j) { sum += static_cast<uint64_t>(i * 128u + j); });
    nested[i] = sum;
  });
  for (size_t i = 0u; i < 64u; ++i) {
    uint64_t exp = 0u;
    for (size_t j = 0u; j < 128u; ++j) exp += static_cast<uint64_t>(i * 128u + j);
    require(nested[i] == exp, "nested sum mismatch");
  }

  // 3. Repeated rapid dispatches (exercises persistent barrier across 200 iterations)
  std::atomic<uint64_t> total{0u};
  for (int iter = 0; iter < 200; ++iter) {
    bs::parallel_for_range(
        0u, 2048u,
        [&](size_t b, size_t e) {
          uint64_t local = 0u;
          for (size_t k = b; k < e; ++k) local += 1u;
          total.fetch_add(local, std::memory_order_relaxed);
        },
        32u);
  }
  require(total.load() == 200ULL * 2048ULL, "barrier total mismatch");

  // 4. Exception propagation safety
  bool caught = false;
  try {
    bs::parallel_for(0u, 1024u, [&](size_t i) {
      if (i == 513u) throw std::runtime_error("synthetic worker error");
    });
  } catch (const std::runtime_error&) {
    caught = true;
  }
  require(caught, "worker exception must propagate");

  std::printf("[PASS] All parallel_for persistent thread-pool checks passed!\n");
  return 0;
}
