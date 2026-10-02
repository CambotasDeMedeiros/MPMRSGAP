// classic_lbbd_solver.cpp
// -----------------------------------------------------------------------
// See classic_lbbd_solver.h for the design (independent, parallel,
// per-level-0-branch monolithic subproblems instead of TreeSolver's
// nested sweep).
// -----------------------------------------------------------------------
#include "../include/classic_lbbd_solver.h"
#include "../include/parallel_for.h"
#include "../include/classic_lbbd_subproblem.h"

#include <atomic>
#include <limits>
#include <memory>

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
        if (deadline_.has_value()) {
            subs[b]->set_deadline(*deadline_);
        }
    }

    std::atomic<bool> any_timeout{ false };

    // Independent across branches (see class comment) -- solved
    // concurrently across worker_threads, mirroring TreeSolver's own
    // within-level parallelism (see parallel_for.h). Each LevelZeroSubproblem
    // uses n_threads == 1 CPLEX threads internally, same convention as
    // Subproblem/RelaxedSubproblem, so parallelism comes purely from
    // solving many independent models at once rather than oversubscribing.
    parallel_for(num_level0_branches, [&](int b) {
        const int s0 = b + 1;   // 1-indexed
        LevelZeroSubproblem& sp = *subs[b];
        const double value = sp.solve(x_solution, s0);

        ClassicLBBDBranchResult& br = result.branches[b];
        br.s0 = s0;
        br.feasible = sp.last_feasible();
        br.objective_value = br.feasible ? value : 0.0;

        if (sp.timed_out()) {
            any_timeout.store(true);
        }
        });

    if (any_timeout.load()) {
        result.status = ClassicLBBDStatus::TimeLimit;
        return result;
    }

    double total = 0.0;
    bool any_infeasible = false;
    for (const ClassicLBBDBranchResult& br : result.branches) {
        if (!br.feasible) {
            any_infeasible = true;
            continue;
        }
        total += br.objective_value;
    }

    result.any_infeasible = any_infeasible;
    result.recourse_cost = any_infeasible ? 0.0 : total;
    result.status = ClassicLBBDStatus::Converged;
    return result;
}