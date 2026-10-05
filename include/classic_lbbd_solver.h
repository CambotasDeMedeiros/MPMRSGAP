// classic_lbbd_solver.h
// -----------------------------------------------------------------------
// Classic (2-stage) counterpart to TreeSolver: given a master solution
// x*, computes the FULL recourse cost Q(x*) by building/solving ONE
// LevelZeroSubproblem (see classic_lbbd_subproblem.h) PER LEVEL-0
// BRANCH, independently and in PARALLEL (see parallel_for.h /
// worker_threads in constants.h) -- instead of TreeSolver's own
// level-synchronized nested Benders sweep.
//
// Since every level-0 branch's LevelZeroSubproblem already returns the
// EXACT, rho-weighted total recourse cost of its own entire subtree (see
// that class's own header), Q(x*) is simply the sum of every branch's
// result -- no cuts, no sweep, no iteration needed BETWEEN branches
// (they are provably independent once x is fixed: ScenarioTree already
// builds disjoint subtrees per level-0 realization).
//
// FEASIBILITY / CUTS: mirrors TreeSolver's own convention, so
// classic_lbbd_runner.cpp's outer loop can treat this as a drop-in
// alternative to TreeSolver -- if ANY branch is infeasible, the caller
// adds a no-good feasibility cut on x*; otherwise, one optimality cut
// per branch (keyed by its own s0 position, 0-indexed for
// MasterProblem::add_optimality_cut) mirrors nlbbd_runner.cpp's existing 
// MULTICUT convention / lbbd_runner.cpp's outer loop.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/decomposition_stats.h"

#include <chrono>
#include <optional>
#include <vector>

enum class ClassicLBBDStatus { Converged, TimeLimit };

struct ClassicLBBDBranchResult {
    int s0 = 0;                     // 1-indexed position within level 0 (see LevelZeroSubproblem)
    bool feasible = false;
    double objective_value = 0.0;   // this branch's own rho-weighted total (0 if a trivial/aggregated branch)
};

struct ClassicLBBDResult {
    ClassicLBBDStatus status = ClassicLBBDStatus::Converged;
    double recourse_cost = 0.0;     // sum over every branch; only meaningful if !any_infeasible
    bool any_infeasible = false;
    std::vector<ClassicLBBDBranchResult> branches;   // one per level-0 node, in s0 order
};

class ClassicLBBDSolver {
public:
    explicit ClassicLBBDSolver(const Instance& instance);

    void set_aggregate_trivial_paths(bool value) { aggregate_trivial_paths_ = value; }
    void set_deadline(std::chrono::steady_clock::time_point deadline) { deadline_ = deadline; }
    void set_verbose(bool verbose) { verbose_ = verbose; }

    // Optional effort statistics (decomposition_stats.h); nullptr (default) = off.
    void set_stats(DecompositionStats* stats) { stats_ = stats; }

    // Solves EVERY level-0 branch of x_solution's scenario tree, each as
    // its own independent LevelZeroSubproblem, in parallel.
    // num_level0_branches is the number of level-0 nodes -- passed in
    // explicitly (the caller derives it from its own
    // ScenarioTree::expand_level(0, {-1}) call) so the caller's own tree
    // (used for logging/cut bookkeeping) and this solver's internal,
    // per-branch trees agree on how many branches exist and in what
    // order (both are deterministic functions of x_solution alone, so
    // they always do).
    ClassicLBBDResult solve(const std::vector<std::vector<double>>& x_solution, int num_level0_branches);

private:
    const Instance& instance_;
    bool aggregate_trivial_paths_ = true;
    bool verbose_ = false;
    DecompositionStats* stats_ = nullptr;
    std::optional<std::chrono::steady_clock::time_point> deadline_;
};