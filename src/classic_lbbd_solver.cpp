// classic_lbbd_solver.cpp
// -----------------------------------------------------------------------
// See classic_lbbd_solver.h for the design (independent, parallel,
// per-level-0-branch monolithic subproblems instead of TreeSolver's
// nested sweep).
// -----------------------------------------------------------------------
#include "../include/classic_lbbd_solver.h"
#include "../include/parallel_for.h"
#include "../include/classic_lbbd_subproblem.h"
#include "../include/constants.h"

#include <atomic>
#include <limits>
#include <memory>
#include <mutex>

ClassicLBBDSolver::ClassicLBBDSolver(const Instance& instance) : instance_(instance) {}

ClassicLBBDResult ClassicLBBDSolver::solve(const std::vector<std::vector<double>>& x_solution,
    int num_level0_branches) {

    ClassicLBBDResult result;
    result.branches.assign(num_level0_branches, ClassicLBBDBranchResult{});
    if (stats_) stats_->init_levels(instance_.nT);   // single-threaded, before parallel_for

    // One independent LevelZeroSubproblem per branch, each with its own
    // CPLEX environment (see that class's own THREAD SAFETY note for why
    // each must build its OWN local ScenarioTree rather than sharing
    // one).
    std::vector<std::unique_ptr<LevelZeroSubproblem>> subs(num_level0_branches);
    for (int b = 0; b < num_level0_branches; ++b) {
        subs[b] = std::make_unique<LevelZeroSubproblem>(instance_);
        subs[b]->set_aggregate_trivial_paths(aggregate_trivial_paths_);
        subs[b]->set_verbose(verbose_);
        subs[b]->set_stats(stats_);
        subs[b]->set_collect_scenarios(collect_scenarios_);
        if (deadline_.has_value()) {
            subs[b]->set_deadline(*deadline_);
        }
    }

    std::atomic<bool> any_timeout{ false };
    std::atomic<bool> stop{ false };
    std::atomic<bool> infeasible{ false };
    std::atomic<bool> pruned{ false };
    std::mutex bound_mutex;
    double solved_sum = 0.0;   // sum of objectives of branches proven optimal so far (guarded by bound_mutex)

    // Remaining branches are moot (x* infeasible, or dominated): stop those in flight, skip the rest.
    auto stop_all = [&]() {
        stop.store(true);
        for (auto& s : subs) s->request_abort();
        };

    // Independent across branches (see class comment) -- solved concurrently across worker_threads.
    // Each LevelZeroSubproblem uses n_threads == 1 CPLEX threads internally.
    parallel_for(num_level0_branches, [&](int b) {
        const int s0 = b + 1;   // 1-indexed
        ClassicLBBDBranchResult& br = result.branches[b];
        br.s0 = s0;
        if (stop.load()) return;                       // never started

        LevelZeroSubproblem& sp = *subs[b];
        const double value = sp.solve(x_solution, s0);

        if (sp.timed_out()) { any_timeout.store(true); return; }
        if (sp.aborted()) return;                      // result discarded

        br.evaluated = true;
        br.feasible = sp.last_feasible();
        br.objective_value = br.feasible ? value : 0.0;

        if (!br.feasible) {                            // INFEASIBLE: feasibility cut, discard everything
            infeasible.store(true);
            stop_all();
            return;
        }

        if (collect_scenarios_) br.leaves = subs[b]->take_leaf_records();

        if (sweep_pruning_) {                          // OPTIMAL: LB of the recourse + sweep condition
            bool dominated = false;
            {
                std::lock_guard<std::mutex> lock(bound_mutex);
                solved_sum += value;
                dominated = (sweep_fx_ - solved_sum < sweep_master_lb_ - gap_tolerance);
            }
            if (dominated) {
                pruned.store(true);
                stop_all();
            }
        }
        });

    if (infeasible.load()) {                           // a proven infeasibility is valid even if another branch timed out
        result.any_infeasible = true;
        result.recourse_cost = 0.0;
        result.status = ClassicLBBDStatus::Converged;
        return result;
    }
    if (pruned.load()) {
        result.status = ClassicLBBDStatus::PrunedByLB;
        return result;
    }
    if (any_timeout.load()) {
        result.status = ClassicLBBDStatus::TimeLimit;
        return result;
    }

    double total = 0.0;
    for (const ClassicLBBDBranchResult& br : result.branches) total += br.objective_value;
    result.any_infeasible = false;
    result.recourse_cost = total;
    result.status = ClassicLBBDStatus::Converged;
    return result;
}