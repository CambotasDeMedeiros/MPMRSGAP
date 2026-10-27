// tree_solver.h
// -----------------------------------------------------------------------
// Nested-Benders solver for the recourse tree of a fixed master solution x*,
// processed ONE LEVEL-0 BRANCH ("chunk") AT A TIME.
//
// WHY CHUNKS: level-0 branches share nothing once x* is fixed (their
// subtrees are disjoint, and a node only ever depends on its own ancestors).
// So the level-synchronized forward/backward sweep can be run on one
// branch's subtree alone, to full convergence, and everything built for it
// (its scenario-tree nodes, every Subproblem with its CPLEX environment) can
// then be freed before the next branch starts. Peak memory is therefore
// bounded by the branches that are in flight at the same time, not by the
// whole tree.
//
// WITHIN A CHUNK the algorithm is exactly the previous one:
//   - DESCENDING at level i: every node that isn't converged is (re)solved
//     (built on first visit, otherwise updated via update_inbound_jobs()).
//     On the last level every feasible node is converged at once.
//   - ASCENDING at level i: every node that is neither converged nor
//     infeasible adds one optimality cut per child, re-solves and
//     recomputes LB/UB/converged.
//   - classify_level() decides whether to (re)descend or ascend; reaching
//     level 0 with nothing pending ends the chunk. Infeasible nodes never
//     count as pending; an infeasible chunk root means x* is infeasible.
//   - Fully-trivial subtrees are still aggregated (see "TRIVIAL PATHS").
//
// LOCAL TREES: every chunk owns a private ScenarioTree holding only its own
// branch (ScenarioTree::expand_branch for the root, expand_level below it).
// ScenarioTree::expand_* mutates a shared node list, so one tree could not
// be expanded by several chunks concurrently. Level-0 branch b (0-indexed)
// is the one with mask 2^m - 1 - b, i.e. the same order expand_level(0,{-1})
// enumerates, so branch indices match the caller's own level-0 listing.
//
// PARALLELISM (parallel_for.h, worker_threads in constants.h):
//   Threads are split between two nested levels: `outer = min(T, #branches)`
//   chunks run concurrently, and each chunk uses `inner = max(1, T / outer)`
//   threads for its within-level parallelism (nodes of one level are
//   independent; forward work is grouped by parent because an infeasible
//   child cuts its PARENT). outer * inner <= T. With many branches the work
//   is parallel across chunks; with a single big branch it is parallel
//   inside it. Each Subproblem owns its own IloEnv. The recourse cost does
//   not depend on the thread count.
//
// EARLY PRUNING (checked whenever a chunk's sweep is at its level 0):
//   Q_LB0 = sum over ALL branches of a lower bound on that branch's cost:
//   the best LB seen for its root subproblem, and 0 for a branch that has
//   not produced one yet (costs are nonnegative). f(x*) - Q_LB0 is then a
//   valid upper bound on the objective at x*; if it drops below
//   master.LB - gap_tolerance the sweep aborts (PrunedByLB). The bound is
//   weaker than the old one early on (branches not started yet count 0
//   instead of their root LB) and tightens as branches are solved. Branches
//   are started in order, all-materialize (the most expensive) first.
//   An infeasible branch aborts everything too: x* is infeasible.
//
// TRIVIAL PATHS (set_aggregate_trivial_paths, on by default in the runner):
//   A node is baseline-safe if its own realized demand fits every agent at
//   its level. A node is on a trivial path if it and all ancestors are
//   baseline-safe (then it provably receives zero inbound). If, in
//   addition, every level below it is safe under its own worst case
//   (suffix_safe_), the whole subtree has cost exactly 0 and is collapsed
//   into one leaf: never expanded, no Subproblem. When the level-0 root
//   itself qualifies, the whole branch is aggregated (objective 0, no tree
//   below it is ever built).
//
// WHAT SURVIVES A CHUNK: only plain data -- the per-branch result
// (TreeBranchResult), the best-known LB of its root, and, if
// set_collect_scenarios(true), a compact record per leaf scenario
// (probability, gamma, the sparse list of reallocations along its path).
// per_scenario_solutions() expands these to dense tensors on request.
//
// SubproblemId.s: at level 0 it is branch + 1 (as before); at deeper levels
// it is the 1-indexed position inside the chunk's own level list (before it
// was the position inside the whole level). Only used for logging/export.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/scenario_tree.h"
#include "../include/subproblem.h"
#include "../include/decomposition_stats.h"

#include <array>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// Forward-declared: only the .cpp dereferences it.
class MasterProblem;

// Outcome of solve(). Converged: all branches evaluated (recourse_cost is
// meaningful) OR any_infeasible is true (x* is infeasible, recourse_cost is
// 0 and the caller must add a no-good cut). PrunedByLB: aborted, x* cannot
// beat the master's incumbent (treat like an infeasible x*). TimeLimit: the
// result must not be used.
enum class TreeSolverStatus { Converged, PrunedByLB, PrunedByUB, TimeLimit };

struct TreeSolverResult {
    TreeSolverStatus status = TreeSolverStatus::Converged;
    double recourse_cost = 0.0;
    bool any_infeasible = false;
};

// A single fully-resolved root-to-leaf scenario: probability, realized gamma
// and every reallocation taken along the path, merged into one dense tensor.
struct ScenarioSolution {
    double probability = 0.0;   // path probability of the leaf
    // w[i][j][r] : dense nN x nN x nR, 1 if job r was reassigned from agent i
    // to agent j at SOME point along this scenario's path.
    std::vector<std::vector<std::vector<double>>> w;
    // gamma[r] : realized materialization of job r along this path (0 for
    // jobs below a collapsed trivial subtree, whose gamma is not enumerated).
    std::vector<int> gamma;
};

// Result for one level-0 branch (index = position in expand_level(0,{-1})).
struct TreeBranchResult {
    int s0 = 0;                    // 1-indexed branch position
    bool evaluated = false;        // false if the run was aborted before this branch finished
    bool aggregated = false;       // whole branch collapsed into a zero-cost leaf
    bool feasible = false;
    double objective_value = 0.0;  // rho-weighted total recourse cost of the branch (0 if aggregated)
    // The branch's realization of the level-0 jobs, aligned with
    // levels()[0].jobs (what the old code read from nodes()[level_nodes()[0][k]].gamma).
    std::vector<int> gamma;
};

class TreeSolver {
public:
    // `tree` must already have build_levels() called. It is used only as the
    // template for x (tree.x()) and the level structure; TreeSolver never
    // expands it (every chunk builds its own local tree from tree.x()).
    TreeSolver(const Instance& instance, ScenarioTree& tree);

    void set_aggregate_trivial_paths(bool value) { aggregate_trivial_paths_ = value; }
    bool aggregate_trivial_paths() const { return aggregate_trivial_paths_; }

    // Optional wall-clock deadline (polled between levels, at every node
    // visit and at every sweep iteration; not enforced inside a CPLEX solve).
    void set_deadline(std::chrono::steady_clock::time_point deadline) { deadline_ = deadline; }

    // Optional effort statistics; nullptr (default) = off. Per-level wall
    // times are SUMMED over chunks (they can exceed the elapsed time).
    void set_stats(DecompositionStats* stats) { stats_ = stats; }

    // Lagrangian cuts on the child thetas of every non-trivial node.
    void set_lagrangian_cuts(bool value) { use_lagrangian_cuts_ = value; }

    // Keep a compact record of every leaf scenario so that
    // per_scenario_solutions() works after solve(). Off by default: it costs
    // memory proportional to the number of leaves, which is exactly what
    // chunking avoids. Turn it on only when the result may become the
    // incumbent. Must be set before solve().
    void set_collect_scenarios(bool value) { collect_scenarios_ = value; }

    // Export every Subproblem's .lp (<dir>/<prefix>b<branch>_sp_i<period>_s<s>.lp)
    // right before its chunk is freed. Empty dir = off.
    void set_export(const std::string& dir, const std::string& prefix = "") {
        export_dir_ = dir;
        export_prefix_ = prefix;
    }

    // Solves every level-0 branch (see class comment) and returns the summed
    // recourse cost. `master` is read only for master.LB (pruning); f(x*) is
    // recomputed from tree.x().
    TreeSolverResult solve(const MasterProblem& master, bool verbose = false);

    // Per-branch results of the most recent solve(), in level-0 order.
    const std::vector<TreeBranchResult>& branch_results() const { return branch_results_; }

    // Dense per-leaf scenarios; empty unless set_collect_scenarios(true) was
    // set and the last solve() converged feasibly.
    std::vector<ScenarioSolution> per_scenario_solutions() const;

private:
    struct Chunk;   // all state of one level-0 branch, defined in the .cpp

    struct LeafRecord {
        double probability = 0.0;
        std::vector<std::array<int, 3>> moves;   // (owner, target, job)
        std::vector<signed char> gamma;          // size nR
    };

    using InboundMap = std::unordered_map<int, std::vector<int>>;
    enum class LevelStatus { Converged, Pending };

    const Instance& instance_;
    ScenarioTree& tree_;   // template only

    bool aggregate_trivial_paths_ = false;
    bool collect_scenarios_ = false;
    bool use_lagrangian_cuts_ = false;
    bool verbose_ = false;
    int last_subproblem_level_ = -1;
    std::string export_dir_;
    std::string export_prefix_;
    DecompositionStats* stats_ = nullptr;
    std::optional<std::chrono::steady_clock::time_point> deadline_;

    // Shared, read-only during the parallel section.
    std::vector<bool> suffix_safe_;
    std::vector<double> prod_after_;
    double master_objective_ = 0.0;   // f(x*)
    double master_lb_ = 0.0;

    // Shared, written during the parallel section.
    std::atomic<bool> timed_out_{ false };
    std::atomic<bool> abort_{ false };
    std::atomic<bool> any_infeasible_{ false };
    std::atomic<bool> pruned_{ false };
    std::mutex bound_mutex_;
    std::vector<double> lb0_;                       // per branch, guarded by bound_mutex_
    std::mutex io_mutex_;                           // verbose output + the two aggregation counters below
    long long agg_count_ = 0;                       // collapsed trivial subtrees (all chunks)
    double agg_prob_ = 0.0;                         // probability mass they cover
    std::vector<TreeBranchResult> branch_results_; // each slot written by its own task only
    std::vector<std::vector<LeafRecord>> leaf_records_;   // idem

    bool deadline_passed() const {
        return deadline_.has_value() && std::chrono::steady_clock::now() >= *deadline_;
    }

    void compute_suffix_safe();
    void compute_prod_after();
    bool level_max_demand_fits(int level_index) const;

    // --- per-branch driver ---
    void solve_branch(int branch, int threads);
    bool run_sweep(Chunk& c);
    void collect_leaf_records(Chunk& c);
    void export_chunk(Chunk& c) const;
    // Publishes this chunk's root LB and tests the global pruning bound.
    // Returns false (and raises abort_/pruned_) when x* is proven dominated.
    bool publish_lb_and_check_prune(Chunk& c);

    // --- chunk-local tree handling ---
    void build_tree(Chunk& c);
    bool node_within_capacity(const Chunk& c, int node_index) const;
    bool is_aggregated(const Chunk& c, int node_index) const;
    Subproblem* find_subproblem(const Chunk& c, int node_index) const;
    int num_children_of(const Chunk& c, int node_index) const;

    // --- nested sweep (same logic as the former whole-tree sweep) ---
    Subproblem& get_or_build(Chunk& c, int node_index, int level_index, const InboundMap& inbound);
    InboundMap compute_inbound(const Chunk& c, int node_index) const;
    InboundMap extract_inbound_from_solution(const SubproblemSolution& sol) const;
    InboundMap merge_inbound(const InboundMap& a, const InboundMap& b) const;
    void add_lagrangian_cuts_for_children(Chunk& c, int node_index, int level_index, Subproblem& sp);
    void process_forward(Chunk& c, int level_index);
    void process_backward(Chunk& c, int level_index);
    LevelStatus classify_level(const Chunk& c, int level_index) const;
    bool add_overassignment_cuts_for_children(Chunk& c, int node_index, int level_index, Subproblem& sp);
};