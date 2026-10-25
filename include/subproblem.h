// subproblem.h
// -----------------------------------------------------------------------
// Subproblem (i, s) of the GAP-U logic-based Benders / nested
// decomposition: i is the level (period, matching LevelInfo::period), s
// identifies one scenario node within that level (see SubproblemId
// below). Persistent-model class (build once, add cuts incrementally,
// resolve) matching MasterProblem's design.
//
// GENERALIZATION (multiple agents per period): a level may now host
// several agents at once (LevelInfo::agents.size() > 1). Reassignment
// eligibility is PERIOD-based, not index-based:
//   - Two agents active at the SAME level (current_agents_) can trade
//     jobs with each other BIDIRECTIONALLY -- either one can push a job
//     it owns to the other.
//   - An agent active at a STRICTLY LATER level (later_agents_, now
//     including EVERY agent at every later level, not just the first)
//     is a ONE-DIRECTIONAL target: jobs can be pushed forward to it,
//     never backward from it.
// No agent index is ever compared for this purpose -- only which level
// (period) an agent belongs to. This assumes the instance lists agents
// in non-decreasing order of starting period t_i (kept only so other
// parts of the project, and the w[i][j][r] dense-tensor storage
// convention, stay consistent -- eligibility itself no longer depends
// on it).
//
// Let J = levels()[level_index].jobs (this level's own revealed jobs,
// possibly owned by DIFFERENT current-level agents -- see
// LevelInfo::job_owner) and gamma this scenario node's realization of J.
// `inbound_jobs` (supplied by the caller) are jobs some ANCESTOR
// subproblem (a strictly earlier period) already decided to reassign
// into one of this level's agents -- still exogenous, unaffected by
// this generalization.
//
// Decision variables:
//   w_[owner][target][r] in {0,1}, created once per (job r in J, using
//   its actual owner from LevelInfo::job_owner) x (target in
//   eligible_targets(owner)), where eligible_targets(owner) =
//   (current_agents_ \ {owner}), i.e. same-period peers, bidirectional,
//   UNION later_agents_, one-directional.
//
//   theta_t >= 0, for t = 0..num_children-1, one per child of this node
//   in the scenario tree, exactly as before -- unaffected by this
//   generalization.
//
// If the node's own realized demand xi_i^h already fits within Q_i^h
// for EVERY current-level agent i, AND inbound_jobs is empty for all of
// them, the subproblem is trivial: every w is forced to 0 (this
// decision is unaffected by the generalization -- it already looped
// over every current_agents_ member independently). Otherwise:
//   (1) sum_{j in eligible_targets(owner)} w_[owner][j][r] <= gamma_r,
//       for each job r in J (owner read from LevelInfo::job_owner)
//   (2) capacity, for every CURRENT-LEVEL agent i and resource h:
//         xi_i^h
//           + sum_{r in inbound_jobs[i]} q_i^h_r            (exogenous, ancestor inbound)
//           + sum_{k same-period peer of i} sum_r q_i^h_r * w_[k][i][r]  (ENDOGENOUS, new: peer inbound)
//           - sum_{j in eligible_targets(i), r owned by i} q_i^h_r * w_[i][j][r]   (outbound)
//       <= Q_i^h
//   A row with no real term at all on either side (i has nowhere to
//   ship to AND no peer can ship into it) is checked as a plain numeric
//   fact instead of an empty-LHS CPLEX row, mirroring the has_terms
//   pattern RelaxedSubproblem::build() already uses per (agent,
//   resource).
//
// Objective:
//   min  rho * sum_{(owner,target,r) real variables} c_owner_target_r * w_owner_target_r  +  sum_t theta_t
// where rho = this node's own path probability, unaffected.
//
// Cuts: identical mechanics to before (see cut_types.h), just built by
// iterating the ACTUAL populated w_ map instead of a
// current_agents_ x later_agents_ x jobs_ triple loop.
// 
// -----------------------------------------------------------------------

#pragma once

#include "../include/read_instance.h"
#include "../include/scenario_tree.h"
#include "../include/cut_types.h"
#include "../include/constants.h"
#include <ilcplex/ilocplex.h>
#include <unordered_map>
#include <vector>
#include <map>
#include <tuple>
#include <set>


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
    std::vector<std::vector<std::vector<double>>> w;   // w[i][j][r], dense nN x nN x nR (0 outside the (owner, target, job) triples that exist as variables), rounded to {0,1} within EPS
    std::vector<double> theta;            // theta[t], size num_children
};

class Subproblem {
public:
    // instance, tree     : shared, read-only references (same lifetime
    //                      requirements as MasterProblem's Instance&).
    // id                 : (level, index-within-level) label, kept for
    //                      logging/identification only.
    // node_index         : index into tree.nodes() for the scenario node
    //                      this subproblem represents.
    // num_children       : number of theta_t variables to create (the
    //                      number of children this node has in the
    //                      scenario tree; 0 if there is no next level
    //                      with subproblems).
    // inbound_jobs       : job indices some ancestor subproblem along
    //                      this path already decided to reassign into
    //                      one of THIS level's agents (a strictly
    //                      earlier-period decision -- exogenous here,
    //                      unaffected by the same-period generalization).
    // x_solution         : the master's current x_ir -- specifically,
    //                      the SAME x the ScenarioTree `tree` was built
    //                      from (see ScenarioTree::x()). Used in the
    //                      eligibility constraint (sum_j w_owner_j_r <=
    //                      gamma_r * x_owner_r).
    Subproblem(const Instance& instance, const ScenarioTree& tree, SubproblemId id,
        int node_index, int num_children,
        std::unordered_map<int, std::vector<int>> inbound_jobs,
        const std::vector<std::vector<double>>& x_solution);
    ~Subproblem();

    Subproblem(const Subproblem&) = delete;
    Subproblem& operator=(const Subproblem&) = delete;

    // Builds w_[owner][target][r] / theta_t variables, the objective,
    // and either the "force zero" trivial constraints or the
    // eligibility + capacity constraints, depending on whether this
    // node's baseline demand fits capacity and whether inbound_jobs is
    // empty. Must be called exactly once, before the first solve().
    void build();

    // Adds a feasibility cut: sum_k terms[k].coeff * w[terms[k].old_agent][terms[k].new_agent][terms[k].job]  <=/>=/=  rhs
    // terms must reference only (owner, target, job) triples that exist
    // as variables in this subproblem -- throws otherwise, since any
    // other triple is structurally fixed at 0 by build() and was never
    // a real decision.
    void add_feasibility_cut(const std::vector<CutSubproblemTerm>& terms, double rhs, CutSense sense);

    // Adds an integer optimality cut for child t, tying theta_t to the
    // child's objective Q evaluated at w_solution (w*). w_solution is
    // expected dense (nN x nN x nR), matching SubproblemSolution::w;
    // entries outside this subproblem's actual variable set are ignored
    // (they're always 0 here). t must be in [0, num_children).
    void add_optimality_cut(int t, double objective_value,
        const std::vector<std::vector<std::vector<double>>>& w_solution);

    // Metadata (type, and objective/solution when applicable) for every
    // cut added so far, in insertion order.
    const std::vector<CutSubproblemInfo>& cut_info() const { return cut_info_; }

    // Adds a standard combinatorial no-good feasibility cut ruling out
    // this subproblem's CURRENT solution (get_solution().w): forces at
    // least one of its own real w variables to differ from its value in
    // the last solve. Intended for a PARENT subproblem whose current w*
    // was just shown to make a child infeasible. Requires a feasible
    // last_solution_ (throws otherwise).
    void add_no_good_cut();

    // Adds a LAGRANGIAN cut for child t's theta (see lagrangian.h / tree_solver.cpp):
    //   theta_t >= rho_hat * [ base_constant
    //                          + sum_{i,h} lambda_i^h * usage(inbound_jobs_[i])         (exogenous, kept in sync)
    //                          + sum_{(k,i,r) own w} sum_h lambda_i^h q_ir^h w_kir ]    (this node's own pushes)
    // base_constant = sum_{i,h} lambda_i^h (D_i^h - Q_i^h) + sum_{movable (i,r)} best_gain[i][r].
    // lambda is dense [agent][h], zero for agents outside the child's relaxed model.
    // Its right-hand side is re-evaluated by update_inbound_jobs(). No-op on a trivial node.
    void add_lagrangian_cut(int t, double rho_hat, const std::vector<std::vector<double>>& lambda,
        double base_constant);

    struct LagrangianEventCut {
        double rho_hat;
        std::vector<std::vector<double>> lambda;   // [agent][h]
        double base_constant;
    };

    void add_lagrangian_event_cuts(int t, const std::vector<LagrangianEventCut>& events);

    // "Already tried to build the Lagrangian cut for child t" bookkeeping (so it is built once).
    bool lagrangian_cut_attempted(int t) const;

    void mark_lagrangian_cut_attempted(int t);

    int num_lagrangian_cuts() const { return static_cast<int>(lagrangian_cuts_.size()); }

    // Re-optimizes the current model. Returns true if an
    // optimal/feasible solution was found.
    bool solve();

    // Accessors, valid after a solve() that returned true.
    double get_objective_value() const;
    const SubproblemSolution& get_solution() const { return last_solution_; }

    // The rho-weighted reallocation-cost term alone (rho * sum c_ijr *
    // w_ijr over this subproblem's own real w variables), i.e.
    // get_objective_value() WITHOUT the sum_t theta_t part.
    double get_local_cost() const;

    // Number of cuts added so far (for logging/diagnostics).
    int num_cuts() const { return num_cuts_; }

    SubproblemId id() const { return id_; }
    bool is_trivial() const { return trivial_; }

    // Current inbound_jobs_ (as of the last build() or update_inbound_jobs()
    // call).
    const std::unordered_map<int, std::vector<int>>& inbound_jobs() const { return inbound_jobs_; }

    // Changes this subproblem's inbound_jobs (jobs an ANCESTOR's w*
    // reassigns into one of this level's agents) WITHOUT rebuilding the
    // model or touching any cut added so far: only the affected
    // capacity constraints' RHS is adjusted (IloRange::setUB, an
    // incremental modification), or -- for a row that never had a real
    // IloRange at all (see has_terms in build()) -- the plain numeric
    // feasibility fact is rechecked directly. Must be called only after
    // build(); throws if this subproblem was built trivial_ (see
    // is_trivial()).
    void update_inbound_jobs(const std::unordered_map<int, std::vector<int>>& new_inbound_jobs);

    // Turn CPLEX log output on/off (off by default).
    void set_verbose(bool verbose);

    // Same convention as MasterProblem::UB/LB/converged.
    double UB = std::numeric_limits<double>::infinity();
    double LB = -std::numeric_limits<double>::infinity();
    bool converged = false;

    // Exports this subproblem's current model to disk. No-op if this
    // subproblem has no variables at all.
    void export_model(const std::string& filename);

    // Ends this subproblem's CPLEX environment (env_) early -- see
    // tree_solver.h's release_converged_environments_ doc comment.
    // Idempotent.
    void release_environment();

    // Whether release_environment() has already been called.
    bool is_environment_released() const { return env_released_; }

    // Lower bound theta_t >= sum_i phi_{t,i}, phi_{t,i} >= scaled_penalty*(sum_{r in pushed} y_r - |pushed| + 1),
    // y_r = w[owner(r)][agent][r]. scaled_penalty = rho_child * P(pushed). Valid for every w (monotone penalty).
    // Returns true iff a NEW cut was added.
    bool add_inbound_penalty_cut(int t, int agent, const std::vector<int>& pushed_jobs, double scaled_penalty);

    // Child infeasible whenever ALL of pushed_jobs are pushed into `agent`: sum y_r <= |pushed|-1.
    bool add_inbound_infeasibility_cut(int agent, const std::vector<int>& pushed_jobs);

private:
    const Instance& instance_;
    const ScenarioTree& tree_;
    SubproblemId id_;
    int node_index_;
    int num_children_;
    std::unordered_map<int, std::vector<int>> inbound_jobs_;   // job indices already reassigned into a current-level agent by an ANCESTOR subproblem
    std::vector<std::vector<double>> x_solution_;

    std::vector<int> current_agents_; // agents active at the current level (may now be > 1)
    std::vector<int> later_agents_;   // EVERY agent active at EVERY strictly later level (reallocation targets, one-directional)
    std::vector<int> jobs_;           // this level's own jobs J (copied from LevelInfo for convenience)
    std::vector<int> job_owner_;      // job_owner_[k] = the CURRENT-LEVEL agent owning jobs_[k] (copied from LevelInfo::job_owner, positionally aligned with jobs_)

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;
    IloObjective objective_;

    // w_[owner][target][r] : only populated for the (owner, target, r)
    // triples that are real decisions -- target in eligible_targets(owner)
    // (same-period peer or later agent), r a job owned by owner.
    std::unordered_map <int, std::unordered_map<int, std::unordered_map<int, IloBoolVar>>> w_;

    IloNumVarArray theta_;   // theta_[t], t = 0..num_children_-1

    // capacity_constraints_[i][h] : the capacity IloRange for agent i,
    // resource h -- present ONLY when that row had at least one real
    // w-term (has_terms == true at build() time; see build()'s comment).
    // capacity_baseline_[i][h] = Q_i^h - xi_i^h, the constant part of
    // that row's RHS that does NOT depend on inbound_jobs_ -- the RHS
    // actually applied is baseline - inbound_sum (inbound_sum being the
    // EXOGENOUS, ancestor-supplied part only; endogenous same-period
    // peer inbound lives on the LHS as a real w term, not folded here).
    std::unordered_map<int, std::unordered_map<int, IloRange>> capacity_constraints_;
    std::unordered_map<int, std::vector<double>> capacity_baseline_;

    IloRangeArray cuts_;
    std::vector<CutSubproblemInfo> cut_info_;

    // Lagrangian cuts (kept apart from cut_info_, which describes integer/no-good cuts only).
    struct LagrangianCutRecord {
        IloRange cut;
        double rho_hat;
        std::vector<std::vector<double>> lambda;   // [agent][h]
        double base_constant;
    };
    std::vector<LagrangianCutRecord> lagrangian_cuts_;
    std::vector<char> lagrangian_attempted_;       // per child
    // rho_hat * (base_constant + sum lambda * usage(current inbound_jobs_)) - slack
    double lagrangian_rhs(const LagrangianCutRecord& rec) const;

    int num_cuts_ = 0;
    bool built_ = false;
    bool trivial_ = false;   // true if the "force w=0" branch applies
    bool env_released_ = false;

    // has_variables_: true if this subproblem has at least one real
    // decision variable (a w_ entry -- i.e. SOME job had a non-empty
    // eligible_targets(owner) -- or a theta_t, i.e. num_children_ > 0).
    // When false, there is nothing for CPLEX to solve at all -- solve()
    // short-circuits and reports feasible = !structurally_infeasible_
    // directly, bypassing cplex_.solve() (and build() skips
    // cplex_.extract()) entirely.
    //
    // structurally_infeasible_: true if some (agent, resource) capacity
    // row had NO real term at all (see has_terms in build()) and its
    // fixed baseline-minus-inbound value already violates capacity.
    // There is no variable anywhere in this subproblem that could ever
    // fix that -- a hard infeasibility determined at build() time (or
    // updated in update_inbound_jobs()), never something CPLEX needs to
    // be asked about.
    bool has_variables_ = false;
    bool structurally_infeasible_ = false;

    SubproblemSolution last_solution_;

    // Valid, period-based reassignment targets for a job owned by
    // `owner`: every OTHER agent active at THIS level (current_agents_,
    // bidirectional same-period trading) plus every agent active at a
    // STRICTLY LATER level (later_agents_, one-directional). No index
    // comparison of any kind.
    std::vector<int> eligible_targets(int owner) const;

    // One real w variable that must appear in a cut, together with its
    // value in the solution the cut is derived from.
    struct CutVariable {
        int owner;
        int target;
        int job;
        bool is_one;
        IloBoolVar var;
    };

    // Returns the variables that have to appear in a no-good /
    // optimality cut built around `w_solution`, i.e. S1 (all variables
    // equal to 1) plus only those S0 variables that can actually take
    // the value 1 in a feasible solution. Omitted from S0 (their value
    // is already implied whenever the retained variables match w*):
    //   - every variable of a job r that w* reassigns: eligibility
    //     (sum_j w_ijr <= gamma_r * x_ir <= 1) forces them to 0 as soon
    //     as the retained w_{i*j*r} = 1;
    //   - every variable of a job with gamma_r = 0 at this node
    //     (eligibility forces them to 0);
    //   - every variable, if this subproblem is trivial_ (all w == 0).
    // Variables that were never created (e.g. targets in the past) are
    // not in w_ to begin with, so they never appear either.
    std::vector<CutVariable> relevant_cut_variables(
        const std::vector<std::vector<std::vector<double>>>& w_solution) const;

    // Returns the IloBoolVar for (owner, target, r) if it exists as a
    // variable in this subproblem, throwing std::out_of_range otherwise.
    IloBoolVar get_w(int i, int j, int r) const;
    bool has_w(int i, int j, int r) const;

    void extract_solution();

    // Prints objective, gamma, xi, and rho for this node to stdout.
    void print_debug_info(bool ok) const;

    // Analytic fast path for solve() when trivial_ is true (every w in
    // this subproblem is forced to 0 by build()) and it has at least
    // one child (num_children_ > 0). See the .cpp for the derivation
    // (unaffected by this generalization -- w == 0 everywhere either
    // way).
    //
    // FEASIBILITY CUTS AREN'T COVERED: falls back to a normal
    // cplex_.solve() if any feasibility cut exists on this subproblem.
    bool solve_trivial_analytically();

    // Adds  lhs - rho_hat * sum coef*w  >=  lagrangian_rhs(rec)  and registers it for inbound refresh.
    void add_lagrangian_row(IloNumVar lhs, double rho_hat,
        const std::vector<std::vector<double>>& lambda, double base_constant);

    bool find_push_var(int agent, int r, int& owner, IloBoolVar& var) const;
    std::map<std::pair<int, int>, IloNumVar> penalty_phi_;        // (t, agent)
    std::unordered_map<int, IloRange> penalty_link_;              // t : theta_t - sum phi >= 0
    std::set<std::tuple<int, int, std::vector<int>>> penalty_cuts_done_;
};