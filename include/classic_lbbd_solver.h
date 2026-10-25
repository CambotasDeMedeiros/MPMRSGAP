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
#include "../include/classic_lbbd_subproblem.h"

#include <chrono>
#include <optional>
#include <vector>

// Converged : every branch was solved to optimality, OR some branch is infeasible (any_infeasible == true).
// PrunedByLB: sweep condition fired (f(x*) - sum of solved branches < master LB); remaining branches aborted.
// TimeLimit : the result must not be used.
enum class ClassicLBBDStatus { Converged, PrunedByLB, TimeLimit };

struct ClassicLBBDBranchResult {
    int s0 = 0;                     // 1-indexed position within level 0 (see LevelZeroSubproblem)
    bool evaluated = false;         // solved to optimality (or proven infeasible) before any abort
    bool feasible = false;
    double objective_value = 0.0;   // this branch's own rho-weighted total (0 if a trivial/aggregated branch)
    std::vector<ClassicLeafRecord> leaves;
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

    // Sweep rule: once a branch is solved to optimality, f(x*) - sum(objectives of branches solved so far)
    // is a valid upper bound on the objective at x*. If it is < master_lb - gap_tolerance, the remaining
    // branches are aborted and status = PrunedByLB. If never called: no pruning (EV/EEV, tuning unchanged).
    void set_sweep_pruning(double f_x, double master_lb) {
        sweep_pruning_ = true;
        sweep_fx_ = f_x;
        sweep_master_lb_ = master_lb;
    }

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
    
    void set_collect_scenarios(bool value) { collect_scenarios_ = value; }
private:
    const Instance& instance_;
    bool collect_scenarios_ = false;
    bool aggregate_trivial_paths_ = true;
    bool verbose_ = false;
    DecompositionStats* stats_ = nullptr;
    bool sweep_pruning_ = false;
    double sweep_fx_ = 0.0;
    double sweep_master_lb_ = 0.0;
    std::optional<std::chrono::steady_clock::time_point> deadline_;
};