// decomposition_stats.h
// -----------------------------------------------------------------------
// Effort statistics for the two exact decompositions (Nested LBBD and
// Classic LBBD): how many master solves / cuts / relaxed solves / tree
// nodes / subproblem solves were needed, and where the time went.
//
// SWITCH: everything is gated by `collect_decomposition_stats`
// (constants.h, set once from main.cpp's `report_decomposition_stats`).
// When it is false the runners pass a nullptr stats pointer everywhere,
// no timer is ever started and no *_stats json is written.
//
// PORTABILITY: CPU time uses GetThreadTimes/GetProcessTimes on Windows and
// clock_gettime(CLOCK_THREAD_CPUTIME_ID / CLOCK_PROCESS_CPUTIME_ID) on
// Linux/macOS. Wall time uses std::chrono::steady_clock everywhere.
//
// THREAD SAFETY: counters and times are std::atomic (AtomicCount), because
// TreeSolver and ClassicLBBDSolver update them from parallel_for workers.
// `levels` is resized by init_levels(), which must be called from a single
// thread BEFORE any parallel section (the solvers do this).
//
// TIME CONVENTIONS (also written to the json):
//   * master / pruning / tree wall_sec : plain wall clock of that phase.
//   * master / pruning cpu_sec         : PROCESS cpu time over the phase
//     (serial phases, so this includes CPLEX's own worker threads).
//   * per-level cpu_sec, classic build/solve cpu_sec : sum of THREAD cpu
//     time of the tasks (can exceed wall time when running in parallel).
//     Caveat: CPLEX run with Threads=1 executes in the calling thread, so
//     this is exact for the subproblems (n_threads == 1).
//   * per-level build_sec : wall time spent inside get_or_build(), SUMMED
//     over worker threads.
// -----------------------------------------------------------------------
#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>
#endif

namespace decomp {

    // Copyable atomic counter. Also used for times, stored in nanoseconds.
    struct AtomicCount {
        std::atomic<long long> v{ 0 };
        AtomicCount() = default;
        AtomicCount(const AtomicCount& o) : v(o.v.load()) {}
        AtomicCount& operator=(const AtomicCount& o) { v.store(o.v.load()); return *this; }

        void add(long long n = 1) { v.fetch_add(n, std::memory_order_relaxed); }
        long long get() const { return v.load(std::memory_order_relaxed); }
        void add_seconds(double s) { add(static_cast<long long>(std::llround(s * 1e9))); }
        double seconds() const { return static_cast<double>(get()) * 1e-9; }
    };

    enum class CpuScope { Thread, Process };

#ifdef _WIN32
    inline double filetime_seconds(const FILETIME& a, const FILETIME& b) {
        ULARGE_INTEGER x, y;
        x.LowPart = a.dwLowDateTime; x.HighPart = a.dwHighDateTime;
        y.LowPart = b.dwLowDateTime; y.HighPart = b.dwHighDateTime;
        return static_cast<double>(x.QuadPart + y.QuadPart) * 1e-7;   // 100 ns ticks
    }
#endif

    // CPU seconds consumed so far by the calling thread / the whole process.
    inline double cpu_seconds(CpuScope scope) {
#ifdef _WIN32
        FILETIME creation, exit_time, kernel, user;
        const BOOL ok = (scope == CpuScope::Thread)
            ? GetThreadTimes(GetCurrentThread(), &creation, &exit_time, &kernel, &user)
            : GetProcessTimes(GetCurrentProcess(), &creation, &exit_time, &kernel, &user);
        return ok ? filetime_seconds(kernel, user) : 0.0;
#else
        timespec ts;
        const clockid_t id = (scope == CpuScope::Thread) ? CLOCK_THREAD_CPUTIME_ID : CLOCK_PROCESS_CPUTIME_ID;
        if (clock_gettime(id, &ts) != 0) return 0.0;
        return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
#endif
    }

    // RAII timer. Adds elapsed wall seconds to *wall and elapsed cpu seconds
    // to *cpu on destruction. Either pointer may be nullptr (not measured);
    // with both nullptr it costs nothing (stats disabled).
    class ScopedTime {
    public:
        ScopedTime(AtomicCount* wall, AtomicCount* cpu, CpuScope scope = CpuScope::Thread)
            : wall_(wall), cpu_(cpu), scope_(scope) {
            if (wall_) wall0_ = std::chrono::steady_clock::now();
            if (cpu_) cpu0_ = cpu_seconds(scope_);
        }
        ~ScopedTime() {
            if (wall_) wall_->add_seconds(std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0_).count());
            if (cpu_) cpu_->add_seconds(cpu_seconds(scope_) - cpu0_);
        }
        ScopedTime(const ScopedTime&) = delete;
        ScopedTime& operator=(const ScopedTime&) = delete;
    private:
        AtomicCount* wall_;
        AtomicCount* cpu_;
        CpuScope scope_;
        std::chrono::steady_clock::time_point wall0_{};
        double cpu0_ = 0.0;
    };

    struct LevelStats {
        AtomicCount nodes_generated;     // scenario-tree nodes created at this level (aggregated ones included)
        AtomicCount nodes_aggregated;    // nodes collapsed into a zero-cost leaf (never expanded further)
        AtomicCount subproblem_solves;   // forward + backward (nested LBBD only)
        AtomicCount forward_solves;
        AtomicCount backward_solves;
        AtomicCount optimality_cuts;     // cuts added TO subproblems of this level
        AtomicCount feasibility_cuts;    // no-good cuts added TO subproblems of this level
        AtomicCount lagrangian_cuts;     // Lagrangian cuts added TO subproblems of this level
        AtomicCount overassign_cuts;     // over-assignment cuts (penalty + infeasibility) added TO subproblems of this level
        AtomicCount build_ns;            // wall, summed over threads
        AtomicCount wall_ns;             // wall of the forward/backward passes at this level
        AtomicCount cpu_ns;              // thread cpu, summed over tasks
    };

    struct MasterStats {
        AtomicCount solves;
        AtomicCount feasibility_cuts;    // filled at the end from MasterProblem::cut_info()
        AtomicCount optimality_cuts;
        AtomicCount lagrangian_cuts;    // Lagrangian cuts added to the master (counted when added)
        AtomicCount overassign_cuts;    // over-assignment cuts added to the master (penalty + infeasibility)
        AtomicCount wall_ns;
        AtomicCount cpu_ns;
    };

    struct PruningStats {
        AtomicCount relaxed_solves;
        AtomicCount pruned_relaxed_infeasible;
        AtomicCount pruned_relaxed_dominated;
        AtomicCount pruned_group_check;  // last-period group pre-check
        AtomicCount wall_ns;
        AtomicCount cpu_ns;
    };

    struct ClassicStats {
        AtomicCount branch_subproblems;  // LevelZeroSubproblem::solve() calls
        AtomicCount mip_solves;          // of those, how many actually ran CPLEX
        AtomicCount build_ns;            // thread cpu: subtree enumeration + model building
        AtomicCount solve_ns;            // thread cpu: cplex solve
    };

    struct DecompositionStats {
        bool is_classic = false;

        MasterStats master;
        PruningStats pruning;

        // Recourse evaluation of the master's x* (scenario tree / classic branches).
        AtomicCount tree_evaluations;
        AtomicCount tree_pruned_early;   // nested LBBD: sweep aborted by LB dominance
        AtomicCount tree_wall_ns;

        ClassicStats classic;

        std::vector<LevelStats> levels;  // one per period (see init_levels)

        // Call from ONE thread before any parallel section touches level().
        void init_levels(int num_levels) {
            if (static_cast<int>(levels.size()) < num_levels) levels.resize(static_cast<std::size_t>(num_levels));
        }
        LevelStats& level(int i) { return levels[static_cast<std::size_t>(i)]; }
        const LevelStats& level(int i) const { return levels[static_cast<std::size_t>(i)]; }
    };

} // namespace decomp

using decomp::DecompositionStats;