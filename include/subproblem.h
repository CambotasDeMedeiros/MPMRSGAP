// subproblem.h
// -----------------------------------------------------------------------
// Subproblem (i, s) of the GAP-U logic-based Benders / nested
// decomposition: i is the level (period, matching LevelInfo::period),
// s identifies one scenario node within that level (see SubproblemId
// below). Adapted from the reference solveSubproblem() implementation
// you shared, restated against this project's Instance / ScenarioTree
// types, and rebuilt as a persistent-model class (build once, add cuts
// incrementally, resolve) matching MasterProblem's design -- rather than
// the reference code's "new IloEnv + full model rebuild on every call",
// since a subproblem is expected to be resolved repeatedly as the outer
// algorithm iterates and cuts accumulate.
//
// ASSUMPTION (carried over unchanged from master_problem.h, and
// matching how the reference code indexes Q/xi/c/xParent/wParent purely
// by iStar with no separate agent index): each level has exactly ONE
// active agent. build() throws if levels()[level_index].agents.size()
// != 1. If your instances need multiple agents per period, this class
// -- and the reference logic it's adapted from -- needs to be
// generalized first.
//
// Let `agent` = the single agent active at this subproblem's level, and
// J = levels()[level_index].jobs (the jobs the master originally
// assigned to `agent`). Let gamma be this scenario node's own
// realization of J (ScenarioNode::gamma), and `inbound_jobs` (supplied
// by the caller -- see below) the jobs some ANCESTOR subproblem along
// this path already decided to reassign into `agent`.
//
// Decision variables:
//   w_jr in {0,1}, only created for j a LATER agent (one active at a
//   later level than this subproblem's) and r in J : 1 if job r
//   (originally `agent`'s own) is reassigned to agent j.
//   (Unlike the reference code, which declares a dense nN x nR w array
//   and forces the irrelevant entries to 0 via constraints, only the
//   (j, r) pairs that can ever be nonzero are created here at all --
//   fewer variables, no behavior change, since those entries were always
//   structurally 0 anyway.)
//
//   theta_t >= 0, for t = 0..num_children-1, one per child of this node
//   in the scenario tree (the branches produced by revealing the NEXT
//   level from this node). num_children is supplied by the caller (the
//   level-by-level tree-walking driver), since a Subproblem here only
//   knows its own node, not the tree structure beyond it. Pass
//   num_children = 0 for a subproblem at the last level with subproblems
//   (i.e. nT - 1): there is no recourse left to estimate.
//
// If the node's own realized demand xi_agent^h already fits within
// Q_agent^h for every h, AND inbound_jobs is empty, the subproblem is
// trivial: every w_jr is forced to 0 (nothing needs to move; matches the
// reference code's fast-path "Force Solution" branch). Otherwise:
//   (1) sum_{j later} w_jr <= gamma_r,     for r in J
//       (only materialized jobs are eligible to move)
//   (2) capacity, for every resource h:
//         xi_agent^h
//           + sum_{r in inbound_jobs} q_agent^h_r        (already inbound)
//           - sum_{j later, r in J} q_agent^h_r * w_jr    (pushed out now)
//       <= Q_agent^h
//
// Objective:
//   min  rho * sum_{j later, r in J} c_agent_j_r * w_jr  +  sum_t theta_t
// where rho = this node's own path probability (ScenarioTree::
// path_probability(node_index)), matching the reference code's
// rho[iStar-1][sStar-1] weighting. theta_t is NOT separately weighted by
// probability here -- each child's own optimal value already folds in
// its own probability recursively (standard nested Benders / SDDP-style
// value propagation), so this subproblem just sums them.
//
// Cuts: identical mechanics to MasterProblem (see cut_types.h) -- a
// feasibility cut rules out (part of) the current w, an optimality cut
// ties a specific theta_t to a child's evaluated objective Q at a
// specific w*:
//   theta_t >= Q - (Q + EPS) * [ sum_{(j,r): w*_jr=0} w_jr
//                                + sum_{(j,r): w*_jr=1} (1 - w_jr) ]
// the same big-M combinatorial-Benders form used for theta_k in
// MasterProblem, over w/theta instead of x/theta. This exactly mirrors
// the reference code's LBBD-cuts block (cutSum / CutBigMVector /
// generalzChild), just expressed through add_feasibility_cut /
// add_optimality_cut instead of being re-built from raw arrays on every
// call.
// -----------------------------------------------------------------------

#pragma once

#include "../include/read_instance.h"
#include "../include/scenario_tree.h"
#include "../include/cut_types.h"
#include "../include/constants.h"
#include <ilcplex/ilocplex.h>
#include <unordered_map>
#include <vector>


ILOSTLBEGIN

// Identifies one subproblem: level i (1-indexed period, matching
// LevelInfo::period) and s, the index of this node among all
// ScenarioTree nodes sharing that level (0-indexed, in whatever order
// the caller enumerates them -- e.g. their position within
// ScenarioTree::nodes() restricted to that level).
struct SubproblemId {
    int i;   // level (period)
    int s;   // index within the level
};

// Solution snapshot returned after a successful solve().
struct SubproblemSolution {
    bool feasible = false;
    double objective_value = 0.0;
    std::vector<std::vector<std::vector<double>>> w;   // w[j][r], dense nN x nR (0 outside the (later-agent, J) pairs that exist as variables), rounded to {0,1} within EPS
    std::vector<double> theta;            // theta[t], size num_children
};

class Subproblem {
public:
    // instance, tree     : shared, read-only references (same lifetime
    //                      requirements as MasterProblem's Instance&).
    // id                 : (level, index-within-level) label, kept for
    //                      logging/identification only.
    // node_index         : index into tree.nodes() for the scenario node
    //                      this subproblem represents. Its level_index
    //                      must have exactly one active agent (see class
    //                      comment).
    // num_children       : number of theta_t variables to create (the
    //                      number of children this node has in the
    //                      scenario tree, i.e. 2^|jobs at the next level|
    //                      once expanded; 0 if there is no next level
    //                      with subproblems).
    // inbound_jobs       : job indices some ancestor subproblem along
    //                      this path already decided to reassign into
    //                      this node's agent (the wParent history from
    //                      the reference code); supplied by the caller,
    //                      since a Subproblem only knows its own node.
    // x_solution         : the master's current x_ir -- specifically,
    //                      the SAME x the ScenarioTree `tree` was built
    //                      from (see ScenarioTree::x()). Used in the
    //                      eligibility constraint (sum_j w_jr <= gamma_r
    //                      * x_ir) so a w_jr variable is only unlocked
    //                      for jobs actually assigned to their owning
    //                      agent by the master. Only entries for i in
    //                      this node's current_agents_ / r in this
    //                      level's jobs are read; passed by reference
    //                      and copied once at construction (mirrors how
    //                      w_solution is handled elsewhere in this
    //                      class).
    Subproblem(const Instance& instance, const ScenarioTree& tree, SubproblemId id,
        int node_index, int num_children,
        std::unordered_map<int, std::vector<int>> inbound_jobs,
        const std::vector<std::vector<double>>& x_solution);
    ~Subproblem();

    Subproblem(const Subproblem&) = delete;
    Subproblem& operator=(const Subproblem&) = delete;

    // Builds w_jr / theta_t variables, the objective, and either the
    // "force zero" trivial constraints or the eligibility + capacity
    // constraints, depending on whether this node's baseline demand fits
    // capacity and whether inbound_jobs is empty. Must be called exactly
    // once, before the first solve().
    void build();

    // Adds a feasibility cut: sum_k terms[k].coeff * w[terms[k].agent][terms[k].job]  <=/>=/=  rhs
    // terms must reference only (agent, job) pairs that exist as
    // variables in this subproblem (a later agent paired with a job in
    // this level's J) -- throws otherwise, since any other pair is
    // structurally fixed at 0 by build() and was never a real decision.
    void add_feasibility_cut(const std::vector<CutSubproblemTerm>& terms, double rhs, CutSense sense);

    // Adds an integer optimality cut for child t, tying theta_t to the
    // child's objective Q evaluated at w_solution (w*):
    //   theta_t >= Q - (Q+EPS) * [ sum_{S0} w_jr + sum_{S1} (1 - w_jr) ]
    // where S0/S1 partition the (agent,job) pairs that exist as
    // variables in this subproblem by their value in w_solution (0 or
    // 1). w_solution is expected dense (nN x nR), matching
    // SubproblemSolution::w / MasterSolution::x's own shape; entries
    // outside this subproblem's actual (later-agent, J) variable set are
    // ignored (they're always 0 here, contributing nothing to
    // disambiguate the cut). t must be in [0, num_children).
    void add_optimality_cut(int t, double objective_value,
        const std::vector<std::vector<std::vector<double>>>& w_solution);

    // Adds a standard combinatorial no-good feasibility cut ruling out
    // this subproblem's CURRENT solution (get_solution().w): forces at
    // least one of its own real w variables to differ from its value in
    // the last solve. Intended for a PARENT subproblem whose current w*
    // was just shown to make a child infeasible -- since that
    // infeasibility depends only on which jobs THIS node pushed where
    // (not on anything below), this exact w* can never be feasible for
    // that child and must be ruled out here, independent of any other
    // sibling branch's own outcome. Requires a feasible last_solution_
    // (throws otherwise).
    void add_no_good_cut();

    // Metadata (type, and objective/solution when applicable) for every
    // cut added so far, in insertion order.
    const std::vector<CutSubproblemInfo>& cut_info() const { return cut_info_; }

    // Re-optimizes the current model. Returns true if an
    // optimal/feasible solution was found.
    bool solve();

    // Accessors, valid after a solve() that returned true.
    double get_objective_value() const;
    const SubproblemSolution& get_solution() const { return last_solution_; }

    // The rho-weighted reallocation-cost term alone (rho * sum c_ijr *
    // w_ijr over this subproblem's own real w variables), i.e.
    // get_objective_value() WITHOUT the sum_t theta_t part. Used by
    // TreeSolver to build an UPPER bound for this node without
    // double-counting theta_t's own (already-included-elsewhere)
    // estimate of each child's cost. Valid after a solve() that
    // returned true.
    double get_local_cost() const;

    // Number of cuts added so far (for logging/diagnostics).
    int num_cuts() const { return num_cuts_; }

    SubproblemId id() const { return id_; }
    int agent() const { return agent_; }
    bool is_trivial() const { return trivial_; }

    // Current inbound_jobs_ (as of the last build() or update_inbound_jobs()
    // call). Exposed for callers (TreeSolver) that need to compare against
    // a newly-derived inbound map before deciding whether an update is
    // actually necessary.
    const std::unordered_map<int, std::vector<int>>& inbound_jobs() const { return inbound_jobs_; }

    // Changes this subproblem's inbound_jobs (jobs an ancestor's w*
    // reassigns into this node's agent(s)) WITHOUT rebuilding the model
    // or touching any cut added so far: only the capacity constraints'
    // RHS is adjusted (IloRange::setUB, an incremental modification).
    // Must be called only after build(); throws if this subproblem was
    // built trivial_ (see is_trivial()) -- a trivial subproblem has no
    // capacity constraints to update, since it never created any (w was
    // forced to 0 unconditionally instead). Callers should check
    // is_trivial() first and construct a fresh Subproblem in that case.
    void update_inbound_jobs(const std::unordered_map<int, std::vector<int>>& new_inbound_jobs);

    // Turn CPLEX log output on/off (off by default).
    void set_verbose(bool verbose);

    // Same convention as MasterProblem::UB/LB/converged, one level down.
    // Set internally in solve() (unlike MasterProblem, a Subproblem has
    // enough self-contained context to determine this itself).
    double UB = std::numeric_limits<double>::infinity();
    double LB = -std::numeric_limits<double>::infinity();
    bool converged = false;

    // Exports this subproblem's current model to disk (see MasterProblem::
    // export_model for format/semantics). No-op if this subproblem has no
    // variables at all (has_variables_ == false), since build() never
    // extracted a model for CPLEX in that case.
    void export_model(const std::string& filename);

    // Ends this subproblem's CPLEX environment (env_) early, freeing
    // every Concert object built against it -- the exact cleanup
    // ~Subproblem() would eventually do anyway, just triggered the
    // moment the caller can PROVE this node will never be
    // built/solved/cut again this solve() call (see tree_solver.h's
    // release_converged_environments_ doc comment for that proof),
    // instead of waiting for the whole tree (up to 2^nR nodes -- see
    // README's Complexity section) to finish. Idempotent.
    //
    // Every accessor still needed afterward (get_solution(),
    // get_objective_value(), get_local_cost(), is_trivial(), id(),
    // converged/LB/UB, cut_info()) reads only plain data populated once
    // by extract_solution(), never a live Concert handle -- all remain
    // valid and correct after this call. build(), solve(),
    // add_feasibility_cut(), add_optimality_cut(), add_no_good_cut(),
    // and update_inbound_jobs() throw if called afterward (defensive --
    // TreeSolver's own invariants make this unreachable in practice);
    // export_model() silently no-ops instead, mirroring the existing
    // !has_variables_ convention.
    void release_environment();

    // Whether release_environment() has already been called.
    bool is_environment_released() const { return env_released_; }

private:
    const Instance& instance_;
    const ScenarioTree& tree_;
    SubproblemId id_;
    int node_index_;
    int num_children_;
    std::unordered_map<int, std::vector<int>> inbound_jobs_;   // job indices already reassigned into `agent_` by an ancestor subproblem
    std::vector<std::vector<double>> x_solution_;

    int agent_ = -1;                  // the single agent active at this subproblem's level
    std::vector<int> current_agents_; // agents active at the current level
    std::vector<int> later_agents_;   // agents active at strictly later levels, in level order (reallocation targets)
    std::vector<int> jobs_;           // this level's own jobs J (copied from LevelInfo for convenience)

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;
    IloObjective objective_;

    // w_[j][r] : only populated for j in later_agents_, r in jobs_ --
    // every other (agent, job) pair is structurally 0 and was never
    // created as a variable at all.
    std::unordered_map <int, std::unordered_map<int, std::unordered_map<int, IloBoolVar>>> w_;

    IloNumVarArray theta_;   // theta_[t], t = 0..num_children_-1

    // capacity_constraints_[i][h] : the capacity IloRange for agent i,
    // resource h, kept as a handle (rather than discarded after
    // model_.add()) so update_inbound_jobs() can later move its RHS.
    // capacity_baseline_[i][h] = Q_i^h - xi_i^h, the constant part of
    // that constraint's RHS that does NOT depend on inbound_jobs_ --
    // the RHS actually applied is baseline - inbound_sum. Both are only
    // populated when !trivial_ (a trivial subproblem has no capacity
    // constraints at all).
    std::unordered_map<int, std::unordered_map<int, IloRange>> capacity_constraints_;
    std::unordered_map<int, std::vector<double>> capacity_baseline_;

    IloRangeArray cuts_;
    std::vector<CutSubproblemInfo> cut_info_;

    int num_cuts_ = 0;
    bool built_ = false;
    bool trivial_ = false;   // true if the "force w=0" branch applies
    bool env_released_ = false;

    // capacity_is_degenerate_: true when EVERY (agent, resource) capacity
    // row for this level would have zero w-terms in it -- i.e. jobs_ is
    // empty (this level's agent(s) own no jobs to reassign away) or
    // later_agents_ is empty (no later period to push anything to, e.g.
    // the last period). jobs_/later_agents_ are level-wide, not
    // per-agent, so this is a single flag for the whole node, not one
    // per current_agents_ entry. When true, capacity is checked directly
    // in build()/update_inbound_jobs() as a numeric fact (baseline -
    // inbound_sum >= 0) instead of adding a variable-less IloRange.
    //
    // has_variables_: true if this subproblem has at least one real
    // decision variable (a w_ entry, which requires current_agents_,
    // jobs_, AND later_agents_ all non-empty, or a theta_t, which
    // requires num_children_ > 0). When false, there is nothing for
    // CPLEX to solve at all -- solve() short-circuits and reports
    // feasible = !structurally_infeasible_ directly, bypassing
    // cplex_.solve() (and build() skips cplex_.extract()) entirely.
    //
    // structurally_infeasible_: true if, in the degenerate case above,
    // inbound alone (a fixed quantity here, not a decision) already
    // exceeds some agent's capacity. There is no variable in this
    // subproblem that could ever fix that, so it's a hard infeasibility
    // determined at build() time (or updated in update_inbound_jobs()),
    // never something CPLEX needs to be asked about.
    bool capacity_is_degenerate_ = false;
    bool has_variables_ = false;
    bool structurally_infeasible_ = false;

    SubproblemSolution last_solution_;

    // Returns the IloBoolVar for (j, r) if it exists as a variable in
    // this subproblem, throwing std::out_of_range otherwise.
    IloBoolVar get_w(int i, int j, int r) const;
    bool has_w(int i, int j, int r) const;

    void extract_solution();

    // Prints objective, gamma, xi, and rho for this node to stdout.
    // Called from solve() every time, regardless of feasibility (an
    // infeasible solve still has a meaningful gamma/xi/rho -- it's the
    // objective that's absent). Only reads members set up by build(),
    // so this is safe as long as build() has already run.
    void print_debug_info(bool ok) const;

   // Analytic fast path for solve() when trivial_ is true (every w_jr
   // in this subproblem is forced to 0 by build()) and it has at least
   // one child (num_children_ > 0) -- otherwise it would still pay for
   // a full cplex_.solve() just to re-derive theta_t from cuts whose
   // left-hand side is always zero here. Every accumulated OPTIMALITY
   // cut, evaluated at w = 0, collapses to the plain bound
   // theta_t >= Q - (Q+EPS)*n1 (see add_optimality_cut for the cut's
   // general form), so theta_t's LP-optimal value (minimized, lower-
   // bounded at 0) is just max(0, that bound) over every cut targeting
   // it -- computed directly from cut_info_, no CPLEX involved.
   //
   // FEASIBILITY CUTS AREN'T COVERED: CutSubproblemInfo only retains a
   // feasibility cut's type, not its terms/rhs/sense, so there's no
   // provenance to replay one here. If any feasibility cut exists on
   // this subproblem (e.g. add_no_good_cut(), called on this exact
   // node because one of its children was found infeasible), this
   // falls back to a normal cplex_.solve() instead of guessing.
    bool solve_trivial_analytically();
};