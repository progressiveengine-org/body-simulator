// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

/**
 * Lightweight, re-entrant, zero-dependency C++23 parallel-for & persistent worker pool (`bs_core`).
 *
 * Guarantees:
 *   - Persistent worker threads (zero thread-creation overhead across tight physics/mesh loops).
 *   - Caller thread always participates as worker 0 (zero wasted idle threads).
 *   - Dynamic atomic chunk stealing balances highly non-uniform workloads (e.g. 220 bones, 481 muscles,
 *     heterogeneous hair strands, spatial-hash queries, and skin micro-displacement tiles).
 *   - Strict re-entrancy guard (`thread_local` depth) prevents deadlocks or thread oversubscription
 *     when outer and inner subsystems both invoke `bs::parallel_for`.
 *   - Optional `BS_NUM_THREADS` environment override for deterministic debugging or CI budgeting.
 */

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace bs {

namespace detail {

inline size_t resolve_worker_count() noexcept {
  if (const char* env = std::getenv("BS_NUM_THREADS")) {
    char* endp = nullptr;
    const long v = std::strtol(env, &endp, 10);
    if (endp != env && v >= 1 && v <= 64) {
      return static_cast<size_t>(v);
    }
  }
  const unsigned hw = std::thread::hardware_concurrency();
  return static_cast<size_t>(std::clamp(hw > 0u ? hw : 1u, 1u, 32u));
}

inline thread_local bool g_in_parallel_region = false;

class PersistentThreadPool {
 public:
  static PersistentThreadPool& instance() {
    static PersistentThreadPool pool;
    return pool;
  }

  size_t num_threads() const noexcept { return num_threads_; }

  template <typename RangeFn>
  void run_ranges(size_t begin, size_t end, size_t chunk, RangeFn&& fn) {
    if (end <= begin) return;
    const size_t total = end - begin;
    if (num_threads_ <= 1u || total <= chunk || g_in_parallel_region) {
      fn(begin, end);
      return;
    }

    // Serialize concurrent top-level dispatches from external user threads while avoiding nested deadlocks.
    std::unique_lock<std::mutex> dispatch_lk(dispatch_mtx_);

    std::atomic<size_t> next_idx{begin};
    std::mutex exc_mtx;
    std::exception_ptr first_exc = nullptr;

    auto worker_loop = [&]() noexcept {
      const bool prev_flag = g_in_parallel_region;
      g_in_parallel_region = true;
      try {
        for (;;) {
          const size_t b = next_idx.fetch_add(chunk, std::memory_order_relaxed);
          if (b >= end) break;
          const size_t e = std::min(end, b + chunk);
          fn(b, e);
        }
      } catch (...) {
        std::lock_guard<std::mutex> elk(exc_mtx);
        if (!first_exc) first_exc = std::current_exception();
      }
      g_in_parallel_region = prev_flag;
    };

    const size_t active_workers = std::min(workers_.size(), (total + chunk - 1u) / chunk - 1u);
    if (active_workers == 0u) {
      worker_loop();
      if (first_exc) std::rethrow_exception(first_exc);
      return;
    }

    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      cur_task_ = &worker_loop;
      cur_task_trampoline_ = [](void* ptr) noexcept { (*static_cast<decltype(worker_loop)*>(ptr))(); };
      remaining_workers_.store(active_workers, std::memory_order_release);
      active_worker_limit_ = active_workers;
      ++generation_;
    }
    cv_start_.notify_all();

    // Main caller thread participates as worker 0 immediately.
    worker_loop();

    {
      std::unique_lock<std::mutex> lk(state_mtx_);
      cv_done_.wait(lk, [&]() { return remaining_workers_.load(std::memory_order_acquire) == 0u; });
      cur_task_ = nullptr;
      cur_task_trampoline_ = nullptr;
      active_worker_limit_ = 0u;
    }

    if (first_exc) std::rethrow_exception(first_exc);
  }

 private:
  PersistentThreadPool() : num_threads_(resolve_worker_count()) {
    const size_t n_bg = (num_threads_ > 1u) ? (num_threads_ - 1u) : 0u;
    workers_.reserve(n_bg);
    for (size_t wi = 0u; wi < n_bg; ++wi) {
      workers_.emplace_back([this, wi]() { worker_main(wi); });
    }
  }

  ~PersistentThreadPool() {
    {
      std::lock_guard<std::mutex> lk(state_mtx_);
      stop_ = true;
      ++generation_;
    }
    cv_start_.notify_all();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
  }

  void worker_main(size_t worker_id) noexcept {
    uint64_t seen_gen = 0u;
    for (;;) {
      void* task_ptr = nullptr;
      void (*trampoline)(void*) noexcept = nullptr;
      {
        std::unique_lock<std::mutex> lk(state_mtx_);
        cv_start_.wait(lk, [&]() { return stop_ || (generation_ != seen_gen && worker_id < active_worker_limit_); });
        if (stop_) return;
        seen_gen = generation_;
        task_ptr = cur_task_;
        trampoline = cur_task_trampoline_;
      }
      if (task_ptr && trampoline) {
        trampoline(task_ptr);
      }
      if (remaining_workers_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        std::lock_guard<std::mutex> lk(state_mtx_);
        cv_done_.notify_one();
      }
    }
  }

  size_t num_threads_ = 1u;
  std::vector<std::thread> workers_;
  std::mutex dispatch_mtx_;
  std::mutex state_mtx_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  uint64_t generation_ = 0u;
  size_t active_worker_limit_ = 0u;
  std::atomic<size_t> remaining_workers_{0u};
  void* cur_task_ = nullptr;
  void (*cur_task_trampoline_)(void*) noexcept = nullptr;
  bool stop_ = false;
};

}  // namespace detail

/// Returns the active worker thread count (respects `BS_NUM_THREADS` or hardware concurrency).
inline size_t default_num_threads() noexcept {
  return detail::PersistentThreadPool::instance().num_threads();
}

/// Executes `fn(size_t range_begin, size_t range_end)` across `[begin, end)` using dynamic chunk stealing.
template <typename RangeFn>
inline void parallel_for_range(size_t begin, size_t end, RangeFn&& fn, size_t min_chunk = 1u) {
  if (end <= begin) return;
  const size_t total = end - begin;
  const size_t nt = detail::PersistentThreadPool::instance().num_threads();
  const size_t eff_min = std::max<size_t>(1u, min_chunk);
  // Target ~6 dynamic chunks per thread for strong load balancing with low atomic overhead.
  const size_t target_chunk = (nt > 1u) ? std::max(eff_min, total / (nt * 6u)) : total;
  detail::PersistentThreadPool::instance().run_ranges(begin, end, target_chunk, std::forward<RangeFn>(fn));
}

/// Executes `fn(size_t idx)` for every `idx` in `[begin, end)` in parallel across worker threads.
template <typename IndexFn>
inline void parallel_for(size_t begin, size_t end, IndexFn&& fn, size_t min_chunk = 1u) {
  parallel_for_range(
      begin, end,
      [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) fn(i);
      },
      min_chunk);
}

}  // namespace bs
