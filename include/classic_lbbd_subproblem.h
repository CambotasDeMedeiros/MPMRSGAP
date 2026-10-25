// classic_lbbd_subproblem.h
// -----------------------------------------------------------------------
// LevelZeroSubproblem: the "classic" (2-stage) Logic-Based Benders
// counterpart to Subproblem/TreeSolver's own NESTED decomposition.
//
// Nested LBBD (subproblem.h / tree_solver.h) decomposes the recourse
// problem recursively, ONE PERIOD AT A TIME: every scenario-tree node,
// at every level, gets its OWN small CPLEX model, and adjacent levels
// are tied together by Benders (optimality/no-good) cuts propagated in
// a level-synchronized forward/backward sweep (see tree_solver.h).
//
// Classic LBBD instead decomposes ONLY ONCE, between the master (x) and
// the recourse -- but "the recourse" here is naturally organized as one
// independent subtree PER LEVEL-0 BRANCH (period 1's own job-
// materialization realization), since level-0 branches share nothing
// with each other once x is fixed (ScenarioTree already builds disjoint
// subtrees per level-0 node). So "the second stage" of this classic,
// 2-stage decomposition is, for EACH level-0 branch, the ENTIRE rest of
// the scenario tree beneath it (periods 2..nT, fully enumerated), solved
// as ONE MONOLITHIC CPLEX MIP -- no further Benders nesting inside it.
//
// This mirrors DeterministicEquivalent's own non-anticipativity
// reasoning, scoped down to a single level-0 branch's subtree, and
// simplified because x is already FIXED here (not a decision): a
// scenario-tree NODE (not a full leaf-to-root scenario) is already the
// right unit of decision -- two leaf scenarios sharing a node must, by
// construction of the tree, share that node's own decision, so
// non-anticipativity is enforced simply by creating ONE set of
// w-variables PER NODE (exactly like Subproblem does per node) and
// tying nodes together with REAL linear inbound/outbound terms instead
// of Subproblem's exogenous, already-solved inbound_jobs_ / Benders
// cuts. This is exactly RelaxedSubproblem's own "everything is
// endogenous, one shot" idea, just applied per real scenario-tree node
// (respecting the tree's own branching) instead of one aggregated
// "everything materializes" scenario.
//
// ELIGIBILITY (period-based, identical to Subproblem/RelaxedSubproblem):
// a job owned by agent i can move to any OTHER agent j with t_j >= t_i
// -- same-period peers (bidirectional, i.e. within the SAME node, since
// a scenario-tree node covers exactly one level/period) or any
// strictly-later-period agent (one-directional, from ANY ancestor node
// on the path to ANY descendant node, not just the immediate parent --
// mirroring Subproblem's later_agents_, which spans every later level).
//
// TRIVIAL-SUBTREE AGGREGATION (opt-in, on by default): identical
// "trivial_prefix" / "suffix_safe" argument as TreeSolver's own
// aggregate_trivial_paths_ (see tree_solver.h) and
// ga_recourse::RecourseEstimator's (ga_heuristic.h) -- a node whose own
// realized demand fits capacity, AND every ancestor back to this
// subproblem's own root (the level-0 branch) is likewise baseline-safe,
// AND every level strictly below is safe under ITS OWN worst case, is
// PROVABLY the root of a zero-cost subtree and is never expanded or
// given any variables at all.
//
// THREAD SAFETY: each LevelZeroSubproblem owns its OWN local
// ScenarioTree (built fresh, every solve(), from an owned copy of
// x_solution), rather than sharing one ScenarioTree object across every
// level-0 branch -- ScenarioTree::expand_level() mutates a shared node
// list, so letting several LevelZeroSubproblem instances expand
// DIFFERENT branches of the SAME ScenarioTree concurrently (see
// ClassicLBBDSolver, which solves every branch in parallel) would be a
// data race. Since ScenarioTree::expand_level() is a deterministic
// function of x and the Instance alone, re-deriving level 0 from scratch
// inside each LevelZeroSubproblem and picking out branch s0 (1-indexed,
// matching scenario_tree.cpp's gamma-descending enumeration order -- the
// SAME convention as Subproblem::SubproblemId.s) reproduces EXACTLY the
// same branch every other LevelZeroSubproblem (and TreeSolver, for a
// like-for-like benchmark) would see for that s0.
//
// LIFETIME / REUSE: rebuilt from scratch on every solve() call (a fresh
// IloEnv, exactly like RelaxedSubproblem) -- the variable set depends on
// x_solution (via ScenarioTree's own jobs/levels), so there is nothing
// to keep incrementally between different x*'s.
//
// DELIBERATE SCOPE LIMITATION: unlike TreeSolver, this class does not
// expose a per-scenario w breakdown back to the caller (only each
// branch's own aggregate, rho-weighted objective, which is all the
// outer Benders loop's cuts need). Reconstructing the full per-scenario
// reassignment report (the "scenarios" block write_results_json
// produces) would need this class extended to record every node's own
// solved w -- a possible follow-up, not silently faked here.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/scenario_tree.h"
#include "../include/constants.h"
#include "../include/decomposition_stats.h"

#include <ilcplex/ilocplex.h>
#include <atomic>
#include <array>
#include <chrono>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

ILOSTLBEGIN

// Compact record of one root-to-leaf scenario of a level-0 branch (same content as TreeSolver::LeafRecord).
struct ClassicLeafRecord {
    double probability = 0.0;
    std::vector<std::array<int, 3>> moves;   // (owner, target, job) reassigned along the path
    std::vector<signed char> gamma;          // size nR
};

class LevelZeroSubproblem {
public:
    explicit LevelZeroSubproblem(const Instance& instance);
    ~LevelZeroSubproblem();

    // Non-copyable: owns a CPLEX environment (IloEnv).
    LevelZeroSubproblem(const LevelZeroSubproblem&) = delete;
    LevelZeroSubproblem& operator=(const LevelZeroSubproblem&) = delete;

    // On by default -- see class comment's "TRIVIAL-SUBTREE AGGREGATION"
    // section. Must be set before solve() to take effect for that call.
    void set_aggregate_trivial_paths(bool value) { aggregate_trivial_paths_ = value; }
    bool aggregate_trivial_paths() const { return aggregate_trivial_paths_; }

    // Optional wall-clock deadline. Converted into a remaining-seconds
    // IloCplex::Param::TimeLimit right before this branch's (one) solve;
    // also polled while enumerating the subtree (which can itself be
    // slow -- 2^(remaining jobs) branches in the worst case), so a slow
    // BUILD can't itself blow far past it.
    void set_deadline(std::chrono::steady_clock::time_point deadline) { deadline_ = deadline; }
    bool timed_out() const { return timed_out_; }

    // Thread-safe. Stops a solve in flight (IloCplex::Aborter) and makes any later solve() return at once.
    // After it, aborted() is true for a solve that was cut short; its result must be ignored.
    void request_abort();
    bool aborted() const { return aborted_; }

    // Optional effort statistics (decomposition_stats.h); nullptr (default) = off.
    // Thread-safe: the counters are atomic, solve() runs concurrently across branches.
    void set_stats(DecompositionStats* stats) { stats_ = stats; }

    // Builds and solves the full monolithic recourse MIP for the
    // level-0 branch at position s0 (1-indexed, gamma-descending -- see
    // class comment) under x_solution. Returns the rho-weighted total
    // recourse cost of this branch's ENTIRE subtree (its own local cost
    // plus every descendant node's, transitively -- i.e. exactly this
    // branch's contribution to the tree's total Q(x*)), or -infinity if
    // infeasible. Can be called repeatedly with different (x_solution,
    // s0) pairs; each call rebuilds from scratch.
    double solve(const std::vector<std::vector<double>>& x_solution, int s0);

    // Whether the most recent solve() call found a feasible solution.
    // Throws if solve() has never been called.
    bool last_feasible() const;

    // The most recent solve()'s own return value, once feasible. Throws
    // if solve() has never been called or the last solve() was
    // infeasible.
    double last_objective_value() const;

    int level0_s() const { return s0_; }

    void set_verbose(bool verbose);

    // Exports the model built by the MOST RECENT solve() call. No-op if
    // solve() has never been called, or the branch had no real decision
    // variables at all (fully trivial/aggregated).
    void export_model(const std::string& filename);

    // Keep a record of every leaf scenario after a successful solve(); off by default.
    void set_collect_scenarios(bool value) { collect_scenarios_ = value; }
    std::vector<ClassicLeafRecord> take_leaf_records() { return std::move(leaf_records_); }

private:
    const Instance& instance_;

    // Recreated fresh at the start of every solve() call (see class
    // comment on why this model can't be updated incrementally).
    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    std::vector<std::vector<double>> x_solution_;   // owned copy -- tree_ holds a reference into this
    std::unique_ptr<ScenarioTree> tree_;

    // w_[node_index][owner][target][r] : only populated for the
    // (node, owner, target, r) that are real decisions in the CURRENT
    // build (node not trivial/aggregated, target an eligible
    // reallocation target of owner -- see class comment).
    std::unordered_map<int, std::unordered_map<int, std::unordered_map<int, std::unordered_map<int, IloBoolVar>>>> w_;

    std::unordered_map<int, bool> is_trivial_node_;   // node_index -> forced w=0 (baseline+guaranteed-zero-inbound)
    std::vector<bool> suffix_safe_;                    // see TreeSolver::compute_suffix_safe()
    std::unordered_map<int, double> aggregated_leaves_;

    int s0_ = -1;
    bool verbose_ = false;
    bool aggregate_trivial_paths_ = true;
    bool solved_at_least_once_ = false;
    bool has_variables_ = false;
    bool structurally_infeasible_ = false;
    bool last_feasible_ = false;
    double last_objective_value_ = 0.0;

    DecompositionStats* stats_ = nullptr;
    std::optional<std::chrono::steady_clock::time_point> deadline_;
    bool timed_out_ = false;

    std::atomic<bool> abort_requested_{ false };
    bool aborted_ = false;
    std::mutex abort_mutex_;
    std::unique_ptr<IloCplex::Aborter> aborter_;   // only valid while env_ is alive and a solve is running

    bool deadline_passed() const {
        return deadline_.has_value() && std::chrono::steady_clock::now() >= *deadline_;
    }

    // Tears down and recreates env_/model_/cplex_ from scratch, clearing
    // every per-solve build artifact -- called at the start of every
    // solve() so Concert objects from a previous call never accumulate.
    void reset_environment();

    // Property of x_solution/Instance alone (identical to
    // TreeSolver::level_max_demand_fits) -- every agent at this level
    // fits capacity even under its own worst case (every owned job
    // materializing).
    bool level_max_demand_fits(int level_index) const;
    void compute_suffix_safe();

    // This node's OWN realized demand (no inbound) fits capacity for
    // every agent active at its level -- identical to
    // TreeSolver::node_within_capacity.
    bool node_within_capacity(int node_index) const;

    // Enumerates every level from the given level-0 node's own level
    // (0) through nT-1 beneath it, collapsing fully-trivial subtrees
    // into aggregated_leaves_ exactly like TreeSolver::build_tree().
    // Returns, per level_index (0..nT-1), the node indices that still
    // need per-node handling (empty for levels before the branch's own
    // level, which is always 0 here). Populates is_trivial_node_ for
    // every kept node.
    std::vector<std::vector<int>> build_subtree(int root_node_index);

    // Builds w_ variables, eligibility, and capacity constraints for
    // every node in `level_nodes` (root included). Sets
    // structurally_infeasible_ if a degenerate capacity row is already
    // violated with no possible fix.
    void build_model(const std::vector<std::vector<int>>& level_nodes);

    bool collect_scenarios_ = false;
    std::vector<ClassicLeafRecord> leaf_records_;
    void collect_leaf_records(const std::vector<std::vector<int>>& level_nodes);    
};