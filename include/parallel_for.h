// parallel_for.h
// -----------------------------------------------------------------------
// Minimal, dependency-free parallel_for built on std::thread (works the
// same on GCC/Clang/MSVC, no -fopenmp or /openmp needed).
//
//   parallel_for(n, [&](int i) { ... });               // runs i = 0..n-1, worker_threads threads
//   parallel_for(n, [&](int i) { ... }, max_threads);  // same, but at most max_threads threads
//
// - Uses worker_threads (constants.h) threads, capped at n -- or max_threads
//   when it is > 0 (used for NESTED parallelism: TreeSolver runs several
//   level-0 branches concurrently and gives each of them a share of the
//   threads for its own within-level parallelism, so the total never exceeds
//   worker_threads). With one thread (or n == 1) it just runs a plain serial
//   loop in index order, so single-threaded behavior is unchanged.
// - Work is handed out dynamically (atomic counter), which balances
//   cheap trivial nodes against expensive MIP/GA nodes.
// - The first exception thrown by any task stops further work and is
//   re-thrown on the calling thread after all workers have joined.
// - The calling thread also works, so only (threads - 1) are spawned.
// -----------------------------------------------------------------------
#pragma once

#include "../include/constants.h"

#include <algorithm>
#include <atomic>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

inline void parallel_for(int n, const std::function<void(int)>& fn, int max_threads = 0) {
    if (n <= 0) {
        return;
    }
    const int limit = (max_threads > 0) ? max_threads : worker_threads;
    const int threads = std::min(std::max(1, limit), n);
    if (threads == 1) {
        for (int i = 0; i < n; ++i) {
            fn(i);
        }
        return;
    }

    std::atomic<int> next{ 0 };
    std::exception_ptr first_error;
    std::mutex error_mutex;

    auto worker = [&]() {
        while (true) {
            const int i = next.fetch_add(1);
            if (i >= n) {
                break;
            }
            try {
                fn(i);
            }
            catch (...) {
                std::lock_guard<std::mutex> lock(error_mutex);
                if (!first_error) {
                    first_error = std::current_exception();
                }
                next.store(n);   // stop handing out work
                break;
            }
        }
        };

    std::vector<std::thread> pool;
    pool.reserve(threads - 1);
    for (int t = 0; t < threads - 1; ++t) {
        pool.emplace_back(worker);
    }
    worker();
    for (std::thread& th : pool) {
        th.join();
    }
    if (first_error) {
        std::rethrow_exception(first_error);
    }
}