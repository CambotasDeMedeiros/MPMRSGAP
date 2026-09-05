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
// FULL enumeration for now (every branch produced by expand_level() is
// kept) -- no scenario reduction. Fine for small/test instances; grows
// as 2^(number of assigned jobs) in the worst case, so this is expected
// to be revisited once a reduction strategy is ready to plug in.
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
#pragma once

#include "../include/read_instance.h"
#include "../include/scenario_tree.h"
#include "../include/subproblem.h"

#include <memory>
#include <unordered_map>
#include <vector>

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
struct ScenarioSolution {
    double probability = 0.0;   // tree.path_probability(leaf) -- P(this exact realization)
    // w[i][j][r] : dense nN x nN x nR, 1 if job r was reassigned from
    // agent i to agent j at SOME point along this scenario's path
    // (0 elsewhere), rounded to {0,1} within EPS (inherited from each
    // Subproblem's own solution rounding).
    std::vector<std::vector<std::vector<double>>> w;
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

    // Runs the level-synchronized forward/backward sweep described
    // above until the whole tree converges, then returns the sum of
    // level-0 nodes' total expected recourse cost.
    // verbose: forwarded to std::cout logging of LB/UB/converged after
    // each node visit (Subproblem's own gamma/xi/rho/objective debug
    // print -- see Subproblem::solve() -- happens unconditionally,
    // regardless of this flag).
    double solve(bool verbose = false);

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
};