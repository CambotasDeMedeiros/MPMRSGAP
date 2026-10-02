// tree_solver.h
// -----------------------------------------------------------------------
// Associates a Subproblem with every node of a ScenarioTree and solves
// the whole tree with a LEVEL-SYNCHRONIZED nested-Benders forward/
// backward sweep:
//
//   - DESCENDING at level i: every node at level i that ISN'T already
//     converged is (re)solved -- built fresh on first visit, or updated
//     in place via Subproblem::update_inbound_jobs() using whatever its
//     ancestors' CURRENT w* implies as inbound. If i is the LAST level
//     (period nT), every node just solved is marked converged = true
//     automatically (no recourse left to estimate, so this solve is
//     already exact).
//   - ASCENDING at level i: every node that is neither converged nor
//     infeasible adds one optimality cut per child (using that child's
//     CURRENT true objective, computed in the prior descending pass),
//     re-solves, and recomputes LB/UB/converged.
//   - After EITHER pass, classify_level(i) buckets every node at level i
//     into converged / infeasible / pending (see its own comment) and
//     decides: if ANY node is pending, (re)descend to level i+1 (that
//     node's children need revisiting); otherwise (every node is
//     converged or infeasible -- infeasible NEVER counts as a reason to
//     redescend, since nothing below it matters once its ancestor has
//     already been cut) ascend to level i-1. Reaching level i = -1 while
//     ascending means level 0 (period 1) has fully converged -- the
//     whole tree is done, and solve() returns.
//
// This differs from a naive full re-solve of the tree on every pass:
// once a node converges (or becomes infeasible -- a terminal state) it
// is never touched again unless something upstream of it changes (which
// can only happen via an ancestor level failing to converge and
// redescending past it).
//
// WHY INFEASIBLE MUST NEVER COUNT AS "PENDING": a node's infeasibility
// depends only on which jobs its ANCESTOR pushed where (that ancestor's
// w*), not on anything at or below its own level. The moment it's
// discovered, a no-good cut ruling out that exact w* is added to the
// ancestor immediately (process_forward), so re-visiting the infeasible
// node itself before the ancestor has had a chance to actually produce a
// NEW w* accomplishes nothing -- it will just report the same
// infeasibility again. Treating it as equivalent to "pending" causes the
// sweep to bounce between levels without ever giving the ancestor a
// chance to converge in between (an infinite, non-progressing loop --
// this was an actual bug in an earlier version of this file, where
// process_backward's "all_converged" flag was set false for an
// infeasible node exactly like a pending one).
//
// EARLY PRUNING DURING THE SWEEP (checked every time the sweep is AT
// level 0, i.e. right after the initial process_forward(0) and again
// every time process_backward(0) runs on ascent -- never mid-descent
// through deeper levels):
//
//   Let Q_LB0 = sum over level_nodes_[0] of sp.LB, Q_UB0 = sum over
//   level_nodes_[0] of sp.UB (a node not yet built contributes -inf to
//   Q_LB0 / +inf to Q_UB0, so neither sum can ever look tighter than it
//   actually is).
//
//   - PrunedByLB: sp.LB only ever increases as more optimality cuts
//     accumulate (each cut can only tighten a theta_t from below), so
//     Q_LB0 <= Q(x*) at every point in the sweep, making
//     f(x*) - Q_LB0 a valid, monotonically SHRINKING upper bound on the
//     true objective achievable at x*. The moment this drops below
//     master.LB - gap_tolerance, no amount of further sweeping can ever
//     make x* competitive with the master's current incumbent -- the
//     sweep is aborted right there (short-circuiting solve()) instead
//     of running to convergence just to discover the same conclusion
//     later. Mirrors the RelaxedSubproblem pruning loop in main(), but
//     using the tighter, sweep-derived bound instead of the cheap
//     relaxed-model one.
//   - PrunedByUB: symmetric, using Q_UB0 (only meaningful once every
//     level-0 node has a finite UB): f(x*) - Q_UB0 is a valid lower
//     bound on the true objective achievable at x*. If it exceeds
//     master.UB + gap_tolerance, x* is likewise pruned.
//
//   Either prune is reported back to the caller via TreeSolverResult
//   (status != Converged) instead of a recourse_cost -- the caller is
//   expected to react exactly as it would to an infeasible x*: add a
//   no-good cut on x* to the master and move on, without ever finishing
//   this sweep.
//
// FULL enumeration for now (every branch produced by expand_level() is
// kept) -- no scenario reduction. Fine for small/test instances; grows
// as 2^(number of assigned jobs) in the worst case, so this is expected
// to be revisited once a reduction strategy is ready to plug in.
//
// OPTIONAL: AGGREGATING FULLY-TRIVIAL ROOT-TO-LEAF PATHS
// (enabled via set_aggregate_trivial_paths(true); off by default, and
// otherwise leaves every code path above completely unchanged.)
//
//   Let a node be "baseline-safe" if its own realized demand xi_i^h (no
//   inbound) already fits capacity for every one of its agents -- i.e.
//   the exact condition Subproblem::build() calls all_within_capacity.
//   A node is on a "trivial path" if it AND every one of its ancestors,
//   all the way to the root, is baseline-safe: by induction every one
//   of those ancestors' own w is then forced to 0 (Subproblem's
//   trivial_ fast path), so NOTHING is ever pushed down this path --
//   this node is guaranteed to see zero inbound, which is exactly what
//   makes "baseline-safe" a valid feasibility check for it in the first
//   place (it can't just be checked at this one node in isolation: an
//   ancestor further up could otherwise still push a job into a much
//   later period, since Subproblem's later_agents_ targets EVERY
//   strictly-later period, not just the next one).
//
//   If, in addition, EVERY level strictly below this node is safe under
//   its OWN worst case (every job at that level materializing, i.e.
//   gamma = all-ones) -- a fact about the level's owned jobs and Q
//   alone, independent of x_ir once x_ir picked those owned jobs, and
//   so independent of which particular branch is being examined --
//   then EVERY possible continuation beneath this node is guaranteed to
//   also stay on a trivial path, no matter how gamma resolves at any
//   deeper level. The entire subtree below this node therefore has
//   recourse cost exactly 0, and there is no need to ever build a
//   Subproblem for it, let alone call ScenarioTree::expand_level() to
//   enumerate its (potentially huge) 2^m branches per level.
//
//   Mechanically: build_tree() checks both conditions for every newly
//   created node and, when they hold, records it in aggregated_leaves_
//   (node_index -> its own path_probability(), which -- by the law of
//   total probability -- already equals the sum of the probabilities of
//   every one of the (unenumerated) root-to-leaf paths in P that pass
//   through it, i.e. exactly the "merge every path in P into one" step)
//   instead of adding it to the frontier passed to the next
//   expand_level() call. Every other method in this class (process_
//   forward/backward, classify_level, sum_level0_bound, the final
//   total, per_scenario_solutions) treats a node in aggregated_leaves_
//   as an already-converged, feasible, zero-cost leaf -- see
//   is_aggregated() and its call sites.
//
// PIPELINE:
//   1. build_tree(): expands every level in full (ScenarioTree::
//      expand_level), keeping every node produced, and precomputes:
//        - children_of_[node_index]  : that node's children (if any)
//        - s_of_node_[node_index]    : this node's 1-indexed position
//          within its own level's node list (level_nodes_[level_index]),
//          which -- since expand_level() now enumerates branches
//          gamma-descending (all-1s first, all-0s last) -- means s=1 is
//          the "everything materializes" branch at that level and
//          s=(last) is "nothing materializes". Used as SubproblemId.s.
//   2. A Subproblem is created for EVERY node at EVERY period, including
//      the last one (period nT): MasterProblem's hard capacity
//      constraint on the last-period agent only bounds its ORIGINALLY
//      assigned jobs (x_ir), not jobs reassigned INTO it later via
//      w_ijr from an earlier period -- so even though the last period
//      has no recourse of its OWN (num_children = 0, later_agents_
//      empty), it still needs a subproblem to catch/cut inbound
//      reassignments that would blow its capacity.
//   3. Persistent, incremental: a node's Subproblem is built exactly
//      once; every subsequent visit either reuses it as-is (skipped,
//      already converged) or calls Subproblem::update_inbound_jobs()
//      (inbound changed, cuts preserved) -- EXCEPT for a node that was
//      built trivial_ (fits capacity with empty inbound at construction
//      time): such a node has no capacity constraints to update
//      incrementally, so if it later receives non-empty inbound,
//      TreeSolver rebuilds it from scratch (any cuts already
//      accumulated on that node's own theta_t are lost in this
//      specific, expected-to-be-rare case).
//
// WHY THE OBJECTIVE = rho * total_recourse_cost, FOR EVERY NODE, NOT JUST
// THE ROOT:
//   Subproblem::build() sets objective = rho_node * cost_node + sum_t
//   theta_t, where rho_node = ScenarioTree::path_probability(node_index)
//   (the FULL cumulative probability of reaching this exact node -- not
//   just ScenarioNode::rho alone, which excludes this node's own pi).
//   Each theta_t is bound (via add_optimality_cut) to the CHILD's own
//   reported objective, which is -- recursively -- already
//   rho_child * cost_child + .... Since rho_child = rho_node * pi_child,
//   unfolding the recursion gives:
//     objective_node = rho_node * [cost_node + sum_t pi_t * (child t's
//                        own total recourse cost from that point on)]
//                     = rho_node * (total recourse cost from this node
//                        onward)
//   This is the UNIQUE self-consistent scheme: multiplying rho onto the
//   *whole* bracket (cost + theta sum) at every level would double-count
//   rho for every node below the top, since each child's objective
//   already carries its own (larger) cumulative rho internally.
// -----------------------------------------------------------------------
// PARALLELISM (see parallel_for.h, worker_threads in constants.h):
//   Within ONE level the nodes are independent, so process_forward() and
//   process_backward() run them concurrently, with a barrier between
//   levels (the sweep itself stays sequential level to level):
//     - backward: a node changes only itself and reads its children,
//       which live at a deeper level that is not being touched;
//     - forward: a node reads its ancestors (earlier levels, already
//       done). The one write to another node -- a no-good cut on the
//       PARENT when a child is infeasible -- is why forward work is
//       grouped BY PARENT: all siblings run sequentially in one task, so
//       nobody else ever touches that parent.
//   Each Subproblem owns its own IloEnv, used by one thread at a time.
//   Shared bookkeeping (the subproblems_ map, verbose printing) is
//   mutex-guarded; results do not depend on scheduling, so any thread
//   count gives the same recourse cost as a single thread.
//
#pragma once

#include "../include/read_instance.h"
#include "../include/scenario_tree.h"
#include "../include/subproblem.h"

#include <memory>
#include <unordered_map>
#include <vector>
#include <atomic>
#include <chrono>
#include <mutex>
#include <optional>

#include "../include/decomposition_stats.h"

// Forward-declared rather than #include "master_problem.h": TreeSolver
// only ever holds/reads a const reference to one (see solve() below), it
// never needs MasterProblem's full definition at header-parse time --
// that's only needed in tree_solver.cpp, where the reference is actually
// dereferenced.
class MasterProblem;

// A single fully-resolved root-to-leaf scenario: one coherent
// realization of every level's gamma along one path through the tree,
// together with the reassignment decisions actually taken by every
// subproblem along that path, merged into one dense tensor.
//
// Produced by TreeSolver::per_scenario_solutions() AFTER solve() has
// converged. This is deliberately a plain-data snapshot (no reference
// back into TreeSolver, ScenarioTree, or any Subproblem/CPLEX object) so
// it can outlive the TreeSolver/ScenarioTree that produced it -- e.g.
// kept around as "the best solution found so far" across outer-loop
// rounds without having to keep an entire solved tree (and its CPLEX
// environments) resident in memory.
//
// Merging note: w[i][j][r] for a given i is only ever set by the ONE
// subproblem whose current_agents_ includes i (each agent is active at
// exactly one level/node along a given root-to-leaf path), so summing
// contributions along the path is equivalent to a plain union -- there
// is no double-counting or overwrite ambiguity to worry about.
// Outcome of a solve() call. Converged is the normal case: the sweep
// ran to full convergence (level 0 fully converged or infeasible) and
// recourse_cost is meaningful (subject to the caller's own usual
// any-subproblem-infeasible check, unchanged from before). PrunedByLB /
// PrunedByUB mean the sweep was aborted BEFORE convergence because the
// level-0 LB/UB bounds already proved x* can't beat the master's current
// bounds -- see the class comment's "EARLY PRUNING DURING THE SWEEP"
// section. recourse_cost is not meaningful (left at 0.0) in that case.
enum class TreeSolverStatus { Converged, PrunedByLB, PrunedByUB, TimeLimit };

struct TreeSolverResult {
    TreeSolverStatus status = TreeSolverStatus::Converged;
    double recourse_cost = 0.0;
};

struct ScenarioSolution {
    double probability = 0.0;   // tree.path_probability(leaf) -- P(this exact realization)
    // w[i][j][r] : dense nN x nN x nR, 1 if job r was reassigned from
    // agent i to agent j at SOME point along this scenario's path
    // (0 elsewhere), rounded to {0,1} within EPS (inherited from each
    // Subproblem's own solution rounding).
    std::vector<std::vector<std::vector<double>>> w;
    // gamma[r] : this scenario's realized materialization of job r (1 if
    // job r materialized along this root-to-leaf path, 0 otherwise),
    // dense, size nR. Every job is revealed at exactly one level along
    // any path (each job belongs to exactly one agent, and every agent
    // is active at exactly one level), so this is fully populated for
    // every r -- built from ScenarioTree::cumulative_gamma(leaf), which
    // walks the same parent chain per_scenario_solutions() already
    // walks to build w.
    std::vector<int> gamma;
};

class TreeSolver {
public:
    // tree must already have build_levels() called on it (not
    // generate_all_scenarios()/expand_level() -- TreeSolver drives the
    // level-by-level expansion itself).
    //
    // Every Subproblem created here is built with tree.x() (see
    // ScenarioTree::x()) as its x_solution -- i.e. whatever master
    // solution `tree` itself was constructed from. This is deliberate:
    // it guarantees the x used for each Subproblem's eligibility
    // constraint can never drift from the x that produced this tree's
    // own jobs_/gamma/xi, since both are read from the same object.
    TreeSolver(const Instance& instance, ScenarioTree& tree);

    // Opt-in only: off by default. When true, solve() (via build_tree())
    // collapses every fully-trivial root-to-leaf path it can prove safe
    // into a single zero-cost leaf instead of enumerating it -- see the
    // class comment's "OPTIONAL: AGGREGATING FULLY-TRIVIAL ROOT-TO-LEAF
    // PATHS" section. Must be called before solve() to take effect for
    // that call (build_tree() reads it once, at the start of solve()).
    void set_aggregate_trivial_paths(bool value) { aggregate_trivial_paths_ = value; }
    bool aggregate_trivial_paths() const { return aggregate_trivial_paths_; }

    // node_index -> path_probability() for every node collapsed into a
    // single trivial leaf by the most recent solve() (empty if the
    // feature is off, or nothing qualified). Exposed for logging/
    // diagnostics -- e.g. summing the values shows how much probability
    // mass was resolved without ever building a Subproblem for it.
    const std::unordered_map<int, double>& aggregated_leaves() const { return aggregated_leaves_; }

    // Runs the level-synchronized forward/backward sweep described
    // above until the whole tree converges, then returns the sum of
    // level-0 nodes' total expected recourse cost -- UNLESS the sweep
    // is aborted early by the LB/UB dominance checks described in the
    // class comment's "EARLY PRUNING DURING THE SWEEP" section, in
    // which case it returns early with status != Converged and no
    // recourse cost.
    //
    // master : the SAME MasterProblem this tree's x* came from (i.e.
    //          tree.x() must equal master.get_solution().x at the time
    //          of this call -- true whenever the caller builds `tree`
    //          from master.get_solution().x and calls this before
    //          master is solve()'d again, exactly as main()'s loop
    //          does). Read directly here rather than having the caller
    //          pass f(x*)/LB/UB as three separate doubles, so there is
    //          one source of truth and no way for them to silently
    //          drift out of sync with `master`'s actual current state:
    //            - f(x*)  = master.get_solution().objective_value
    //            - LB, UB = master.LB, master.UB
    // verbose : forwarded to std::cout logging of LB/UB/converged
    //          after each node visit (Subproblem's own gamma/xi/rho/
    //          objective debug print -- see Subproblem::solve() --
    //          happens unconditionally, regardless of this flag).
    TreeSolverResult solve(const MasterProblem& master, bool verbose = false);

    // node_index -> Subproblem, valid after solve(). Present for every
    // node at every level (including the last).
    const std::unordered_map<int, std::unique_ptr<Subproblem>>& subproblems() const { return subproblems_; }

    // Node indices per level, valid after solve().
    const std::vector<std::vector<int>>& level_nodes() const { return level_nodes_; }

    // Builds one ScenarioSolution per leaf (i.e. per node at the last
    // level) by walking that leaf's ancestor chain back to the root and
    // merging every ancestor subproblem's own solved w into one dense
    // tensor, tagged with the leaf's full path probability. Valid only
    // after a successful solve() (throws nothing itself, but reads
    // solved Subproblem state -- call only once solve() has returned).
    //
    // A leaf whose path passes through any infeasible node along the
    // way is skipped entirely (there is no coherent w to report for a
    // realization that turned out infeasible under the current master
    // x -- such an x should have been ruled out by a feasibility cut
    // upstream, in the outer Benders loop, before this is ever called
    // for printing purposes).
    //
    // This is a plain post-processing pass over already-solved data --
    // it does not re-solve anything and does not touch CPLEX. Intended
    // to be called once, right after solve() returns, so the resulting
    // vector<ScenarioSolution> can be cached (e.g. alongside best_x in
    // the outer loop) instead of re-solving the whole tree later just to
    // print it.
    std::vector<ScenarioSolution> per_scenario_solutions() const;

    // Exports every currently-built subproblem's model to <dir>/<prefix>sp_i<period>_s<s>.lp
    // (period/s from SubproblemId). Call after solve() so each file reflects
    // that node's final cuts for this round. `prefix` lets the caller stamp
    // in an outer-loop round number so files from different rounds don't
    // collide.
    void export_all_subproblems(const std::string& dir, const std::string& prefix = "") const;

    // ON by default (unlike aggregate_trivial_paths_): the moment a node
    // is proven converged, its Subproblem's CPLEX environment is ended
    // immediately (Subproblem::release_environment()) instead of staying
    // resident until this whole TreeSolver is destroyed. This bounds the
    // number of SIMULTANEOUSLY open CPLEX environments by the sweep's
    // current frontier width rather than the total nodes ever visited
    // (up to 2^nR -- see README's Complexity section) -- the number that
    // actually matters against a cluster's open-file/memory ulimits.
    //
    // Safe by construction: a converged node's own children are ALWAYS
    // already converged before it (convergence percolates strictly
    // upward), so it is guaranteed never to be rebuilt/resolved/cut
    // again this solve() call (see process_forward's "already converged
    // -- skip" check) -- nothing needed afterward is lost, since every
    // remaining accessor reads plain data, not a live CPLEX handle.
    // Infeasible nodes are deliberately NOT released this way: unlike a
    // converged node, an infeasible one can still be legitimately
    // rebuilt if an ancestor later picks a different w*.
    //
    // Turn off only if export_all_subproblems() must still dump a FINAL
    // .lp for every node that converged mid-sweep (a released node's
    // export_model() silently no-ops -- see subproblem.h).
    void set_release_converged_environments(bool value) { release_converged_environments_ = value; }

    bool release_converged_environments() const { return release_converged_environments_; }

    void release_all_environments();

    // Optional wall-clock deadline. Polled between levels of tree
    // construction, at the top of every node visit in process_forward/
    // process_backward, and at the top of every sweep iteration. If it
    // passes, solve() returns status == TimeLimit (recourse_cost is
    // meaningless, and the partially-solved tree must not be used).
    // Not enforced inside a single CPLEX solve.
    void set_deadline(std::chrono::steady_clock::time_point deadline) { deadline_ = deadline; }

    // Optional effort statistics (decomposition_stats.h). nullptr (default) = off:
    // no timer is started and nothing is counted. The object must outlive solve().
    void set_stats(DecompositionStats* stats) { stats_ = stats; }

private:
    // agent -> job indices reassigned into that agent by some ancestor
    // subproblem's w* (accumulated along a root-to-node path).
    using InboundMap = std::unordered_map<int, std::vector<int>>;

    const Instance& instance_;
    ScenarioTree& tree_;

    std::vector<std::vector<int>> level_nodes_;                  // level_nodes_[level_index] = node indices at that level, in gamma-descending order per parent
    std::unordered_map<int, std::vector<int>> children_of_;      // node_index -> its children
    std::unordered_map<int, int> s_of_node_;                     // node_index -> 1-indexed position within its own level (== SubproblemId.s)
    std::unordered_map<int, std::unique_ptr<Subproblem>> subproblems_;

    int last_subproblem_level_ = -1;   // == tree_.levels().size() - 1 (every period gets a subproblem)
    bool verbose_ = false;
    bool release_converged_environments_ = true;

    // --- Optional trivial-path aggregation (see class comment) ---------
    bool aggregate_trivial_paths_ = false;

    // node_index -> path_probability(), for every node build_tree()
    // proved is the root of a fully-trivial subtree and therefore never
    // expanded further. Populated by build_tree(); empty whenever
    // aggregate_trivial_paths_ is false. A node in here never appears as
    // a key in subproblems_ -- no Subproblem is ever built for it.
    std::unordered_map<int, double> aggregated_leaves_;

    // suffix_safe_[L] = true iff EVERY level from L to the last is safe
    // under its own worst case (every job at that level materializing).
    // suffix_safe_[num_levels] is the base case (true: nothing beyond
    // the last level to worry about). Computed once per solve() call by
    // compute_suffix_safe(), only when aggregate_trivial_paths_ is true.
    std::vector<bool> suffix_safe_;

    // Fills suffix_safe_ (see above) via a backward scan using
    // level_max_demand_fits().
    void compute_suffix_safe();

    // True iff, treating EVERY job owned by this level's agents as
    // materializing simultaneously (gamma = all-ones -- the worst case,
    // independent of any actual branch), each such agent's capacity
    // still holds. A property of the level's owned jobs (from x_) and Q
    // alone -- computed once per level, reused for every node at it.
    bool level_max_demand_fits(int level_index) const;

    // True iff this node's OWN realized demand (ScenarioNode::xi, i.e.
    // this exact branch's gamma, with NO inbound term) already fits
    // capacity for every agent active at its level -- the same
    // all_within_capacity condition Subproblem::build() checks. Does
    // NOT by itself guarantee zero inbound; see the class comment for
    // why the prefix down to the root must also be checked (done in
    // build_tree(), not here).
    bool node_within_capacity(int node_index) const;

    // Whether node_index was collapsed into a trivial leaf by the most
    // recent build_tree() (always false when aggregate_trivial_paths_
    // is off, since aggregated_leaves_ stays empty).
    bool is_aggregated(int node_index) const { return aggregated_leaves_.find(node_index) != aggregated_leaves_.end(); }

    void build_tree();

    // Sums, over every node in level_nodes_[0], either sp->LB (use_upper
    // == false) or sp->UB (use_upper == true). A level-0 node not yet
    // present in subproblems_ contributes -infinity / +infinity
    // respectively, so the returned sum can never look more favorable
    // (tighter) than what has actually been proven so far -- see the
    // class comment's "EARLY PRUNING DURING THE SWEEP" section. In
    // practice every level-0 node already exists by the time this is
    // called, since solve() always runs process_forward(0) before ever
    // checking pruning.
    double sum_level0_bound(bool use_upper) const;

    // Returns the Subproblem for node_index, building it fresh on first
    // use, or reusing/incrementally-updating it on subsequent visits
    // (see the class comment's point 3 for the trivial_ rebuild caveat).
    Subproblem& get_or_build(int node_index, int level_index, const InboundMap& inbound);

    // Walks node_index's ancestor chain (via ScenarioNode::parent, all
    // the way to the root) merging in every ancestor's CURRENT solved
    // w* (via extract_inbound_from_solution). Recomputed fresh on every
    // call rather than cached, since an ancestor's w* can change between
    // sweeps.
    InboundMap compute_inbound(int node_index) const;

    // Aggregate status of one level, computed by classify_level() after
    // either a forward or a backward pass over it, and used by solve()
    // to decide whether to keep/resume descending or start/continue
    // ascending. A node falls into exactly one bucket:
    //   - converged : LB == UB (or forced true at the last level) -- done.
    //   - infeasible: this exact node has no feasible w. Terminal from
    //     THIS level's point of view: its only possible fix is an
    //     ancestor picking a different w* upstream (a no-good cut was
    //     already added there the moment this was first discovered), so
    //     it must NEVER be treated as a reason to redescend.
    //   - pending   : feasible but LB != UB -- a genuine non-convergence
    //     that needs this node's children re-visited (more cuts to
    //     propagate downward).
    // Rules for level_index > 0 (checked in this order):
    //   1. Any node still pending -> level is Pending -> keep/resume
    //      descending (push forward), so that node's children get
    //      revisited.
    //   2. Otherwise (every node is converged or infeasible, including
    //      the trivial case of the last level, where every feasible node
    //      is forced converged in process_forward) -> level is Converged
    //      -> ascend (push backward).
    // SPECIAL CASE for level_index == 0: a level-0 node has parent == -1
    // (no ancestor a no-good cut could ever be added to), so an
    // infeasible level-0 node means the WHOLE TREE is infeasible for the
    // current master x -- not just "this branch". Nothing about waiting
    // for other level-0 branches to converge can change that conclusion,
    // so level 0 is Converged (done, hand back to the master) the moment
    // EITHER the ordinary rule 2 holds, OR at least one node is
    // infeasible even while others are still pending.
    enum class LevelStatus { Converged, Pending };
    LevelStatus classify_level(int level_index) const;

    // Solves every node at level_index that isn't already converged.
    // On the last level, marks every node just solved converged = true
    // (no recourse left, so the solve is already exact).
    void process_forward(int level_index);

    // For every node at level_index that is neither converged nor
    // infeasible: adds one optimality cut per child from its current
    // true objective, re-solves, and recomputes LB/UB/converged.
    // (Whether the level as a whole should keep ascending or redescend
    // is decided separately, by classify_level() -- see solve().)
    void process_backward(int level_index);

    // Dense scan of a solved w (SubproblemSolution::w is always nN x nN
    // x nR, zero outside real variables) into an InboundMap: agent j ->
    // every job r with w[i][j][r] > 0.5 for some i. Returns an empty map
    // for an infeasible solution (nothing to propagate).
    InboundMap extract_inbound_from_solution(const SubproblemSolution& sol) const;

    // Per-agent concatenation of a and b (safe without deduplication:
    // each instance job belongs to exactly one owning agent, so two
    // different ancestors' w* entries can never name the same job).
    InboundMap merge_inbound(const InboundMap& a, const InboundMap& b) const;

    // --- thread-safety helpers (see the PARALLELISM comment at the top) ---
    mutable std::mutex sp_mutex_;   // guards structural access to subproblems_ (find/insert/replace)
    std::mutex io_mutex_;           // serializes verbose std::cout output

    // Locked lookup: returns the Subproblem for node_index, or nullptr. The
    // pointer stays valid after the lock is released (the Subproblem itself
    // never moves; only its owning unique_ptr slot can be replaced, and only
    // by that node's own task).
    Subproblem* find_subproblem(int node_index) const;

    // children_of_[node].size(), or 0 if the node has no entry -- WITHOUT
    // the operator[] insertion that would race when called concurrently.
    int num_children_of(int node_index) const;

    DecompositionStats* stats_ = nullptr;
    std::optional<std::chrono::steady_clock::time_point> deadline_;
    std::atomic<bool> timed_out_{ false };

    bool deadline_passed() const {
        return deadline_.has_value() && std::chrono::steady_clock::now() >= *deadline_;
    }
};