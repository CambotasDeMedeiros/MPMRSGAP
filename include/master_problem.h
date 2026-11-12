// master_problem.h
// -----------------------------------------------------------------------
// Defines the master problem of the MPMRSGAP:
//
//   max  sum_ir a_ir x_ir
//   s.t. sum_i x_ir = 1                    for all r   (assignment)
//        sum_r q_i^h_r x_ir <= Q_i^h  for the last-period agent, all h  (only when exactly one agent has t_i = nT)
//                                                  (capacity, every agent)
//        x_ir in {0,1}
//
// The capacity constraint, the second constraint, is only utilized when 
// a single agent in the last period.
// -----------------------------------------------------------------------

#pragma once
#include "../include/read_instance.h"
#include "../include/constants.h"
#include "../include/cut_types.h"
#include <ilcplex/ilocplex.h>
#include <limits>
#include <unordered_map>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <tuple>

ILOSTLBEGIN

// CutTerm, CutSense, CutType, CutInfo now live in cut_types.h, shared
// with Subproblem (see that header's top comment for why).

// Solution snapshot returned after a successful solve().
struct MasterSolution {
    bool feasible = false;
    double objective_value = 0.0;
    std::vector<std::vector<double>> x;    // x[i][r], rounded to {0,1} within EPS
    std::unordered_map<int, double> theta; // theta[k] for every k created so far (empty if none)
};

class MasterProblem {
public:
    explicit MasterProblem(const Instance& instance);
    ~MasterProblem();

    // Non-copyable: this class owns a CPLEX environment (IloEnv), which
    // is not meant to be duplicated. Move it instead if ownership needs
    // to be transferred.
    MasterProblem(const MasterProblem&) = delete;
    MasterProblem& operator=(const MasterProblem&) = delete;

    // Builds variables, objective and the base constraints. Must be
    // called exactly once, before the first solve().
    //
    // Hard, deterministic (gamma == 1) last-period capacity constraint:
    // only added when EXACTLY ONE agent has t_i == nT. That is the only
    // configuration in which a last-period agent has zero recourse
    // options at all (no later period to push jobs to, and -- being the
    // only one -- no same-period peer to trade with either), so
    // enforcing its own worst-case demand directly in the master
    // remains both valid and necessary. When MORE THAN ONE agent shares
    // the last period, this constraint is deliberately NOT added here:
    // those agents CAN trade jobs among themselves (see Subproblem's
    // generalized, period-based, bidirectional-within-a-period
    // eligibility), so a hard per-agent cap would needlessly rule out
    // feasible, mutually-compensating assignments. nlbbd_runner.cpp
    // instead runs a cheap, sound group-level pre-check (see there)
    // before paying for a relaxed-subproblem solve or a full tree
    // sweep, as a safety net for the case no amount of trading among
    // them could help anyway.
    void build();

    // Adds a feasibility cut: sum_k terms[k].coeff * x[terms[k].agent][terms[k].job]  <=/>=/=  rhs
    // Rules out (part of) the current master solution without carrying
    // any objective/solution information.
    //
    // Sparse representation on purpose: a logic-based cut typically
    // touches only a subset of the x_ir variables, so this avoids
    // allocating/scanning a dense nN x nR array per cut.
    void add_feasibility_cut(const std::vector<CutMasterTerm>& terms, double rhs, CutSense sense);

    // Adds an integer optimality cut for subproblem/branch k, tying
    // theta_k to the (sub)objective Q evaluated at x_solution (x*):
    //
    //   theta_k  >=  Q - (Q + EPS) * sum_{(i,r): x*_ir=1} (1 - x_ir)
    //
    // which is linear once expanded (S1 = {(i,r): x*_ir=1}, n1 = |S1|):
    //
    //   theta_k - (Q+EPS) * sum_{S1} x_ir  >=  Q - (Q+EPS) * n1
    //
    // At x = x* this forces theta_k >= Q; for any x != x* it relaxes to
    // theta_k >= -EPS, non-binding given theta_k's lower bound of 0.
    //
    // SIMPLIFIED FORM: the textbook version of this cut also carries a
    // sum_{(i,r): x*_ir=0} x_ir term with coefficient +(Q+EPS). It is
    // dropped here: thanks to the assignment constraint (sum_i x_ir = 1,
    // enforced unconditionally by assignment_constraints_), that term
    // equals nR - sum_{S1} x_ir at every feasible x, so it carries no
    // information the S1 term doesn't already carry. This cut is
    // therefore sparse -- n1 (== nR) nonzeros, not nN*nR.
    //
    // k is not required to lie in any predeclared range: the first time a
    // given k is seen, theta_k is created on the fly (lower bound 0,
    // added into the objective with coefficient -1). Calling this again
    // with a previously-seen k reuses the same theta_k and simply adds
    // another cut tightening it further. As of the multicut master
    // (see nlbbd_runner.cpp), k is the level-0 scenario-tree branch's
    // own position within that round's tree, NOT a stable identity
    // across rounds -- see nlbbd_runner.cpp's own comment for why this
    // is still sound. objective_value is Q, the (sub)objective's optimal
    // value for x_solution; both are recorded in cut_info() for later
    // inspection.
    void add_optimality_cut(int k, double objective_value,
        const std::vector<std::vector<double>>& x_solution);

    // Metadata (type, and objective/solution when applicable) for every
    // cut added so far, in insertion order.
    const std::vector<CutMasterInfo>& cut_info() const { return cut_info_; }

    // Re-optimizes the current model (base constraints + all cuts added
    // so far). Returns true if an optimal/feasible solution was found.
    bool solve();

    // Accessors, valid after a solve() that returned true.
    double get_objective_value() const;
    const MasterSolution& get_solution() const { return last_solution_; }

    // Number of cuts added so far (for logging/diagnostics).
    int num_cuts() const { return num_cuts_; }

    // Number of distinct theta_k variables created so far (i.e. distinct
    // subproblem indices k seen across all add_optimality_cut calls).
    int num_subproblems() const { return static_cast<int>(theta_.size()); }

    // Turn CPLEX log output on/off (off by default).
    void set_verbose(bool verbose);

    // Hands CPLEX an initial integer solution for x (a MIP start) built
    // from x_solution, so the master's own branch-and-bound begins from
    // this incumbent instead of from scratch on the next solve(). Meant
    // to be called once, right after build() and before the first
    // solve() -- e.g. with the assignment produced by solve_mrgap() (see
    // mrgap.h) as a fast deterministic warm start for the Nested LBBD
    // outer loop. Safe to call again later with a different x_solution
    // (e.g. the best incumbent found so far) -- CPLEX simply adds
    // another MIP start candidate.
    void add_mip_start(const std::vector<std::vector<double>>& x_solution);

    // Bounds for the outer Benders loop, set by the driver after each
    // round (this class alone doesn't have enough context to compute
    // LB -- that needs the externally-evaluated true recourse cost).
    // UB = best (smallest) relaxed master objective seen so far -- valid
    // since theta is only ever under-estimated by the cuts accumulated
    // so far, so the relaxed objective always over-estimates the truth.
    // LB = best (largest) fully-evaluated objective f(x*) - Q(x*) found
    // so far, for some feasible x* and its TRUE recourse cost Q(x*).
    double UB = std::numeric_limits<double>::infinity();
    double LB = -std::numeric_limits<double>::infinity();
    bool converged = false;

    // Adds (first call) or tightens (subsequent calls) a constraint
    // requiring lb <= sum_ir a_ir*x_ir - sum_k theta_k <= ub, i.e. the
    // same linear expression as the objective, bounded between the
    // current LB/UB. Valid without cutting off the true optimum: at the
    // true optimal x*, the master's own relaxed value is always >= the
    // true value at x* (>= LB) and this class's own UB is by
    // construction always >= the true optimum. Kept in sync with
    // get_or_create_theta(): any new theta_k created after this
    // constraint exists is folded into it the same way it's folded into
    // the objective.
    void update_objective_bounds(double lb, double ub);

    // Exports the CURRENT model (base constraints + every cut added so far)
    // to disk, in whatever format CPLEX infers from the extension (.lp,
    // .mps, .sav, ...). Purely for debugging/inspection -- doesn't affect
    // solve state. Must be called after build().
    void export_model(const std::string& filename);

    // Agent indices i with t_i == nT, computed once in build(). Exposed
    // so nlbbd_runner.cpp can reuse the already-computed list (e.g. for
    // its own group-level, multi-last-period pre-check) instead of
    // recomputing it from the Instance directly.
    const std::vector<int>& last_period_agents() const { return last_period_agents_; }

    // sum_k theta_k >= intercept + sum_ir slope[i][r] * x_ir   (valid for every x)
    void add_lagrangian_cut(const std::vector<std::vector<double>>& slope, double intercept);
    int  separate_lagrangian_cuts(const std::vector<std::vector<double>>& x, double sum_theta);
    void purge_lagrangian_cuts();

    // phi_gamma >= intercept + sum slope*x (one phi per distinct gamma, unweighted);
    // sum_k theta_k >= sum_gamma prob_gamma * phi_gamma
    void add_lagrangian_scenario_cut(const std::vector<int>& gamma,
        const std::vector<std::vector<double>>& slope, double intercept, double prob);

    // Adds ONE set of DISJOINT events (e.g. one partition of the costly realizations of gamma, see
    // lagrangian::cost_events): a fresh phi_e >= 0 per event with phi_e >= intercept_e + slope_e * x,
    // and one new row  sum_k theta_k >= sum_e prob_e * phi_e. Valid because the events are disjoint;
    // events of different calls are NOT assumed disjoint, hence a separate row (and fresh phi's) per call.
    void add_lagrangian_event_cuts(const std::vector<LagrangianEvent>& events);

    // OVER-ASSIGNMENT CUTS (master analogue of TreeSolver::add_overassignment_cuts_for_children).
    // For the all-ones scenario (probability rho = prod_r p_r) and every agent i with assigned set S_i = {r : x_ir = 1}:
    //   P_i(S) = min cost of moving jobs OUT of S (each job r to its cheapest eligible target,
    //            cost cmin_ir) so that agent i's demand fits Q_i^h in every resource h
    //            (+inf if impossible). Inbound jobs from other agents are ignored (relaxation).
    // P_i is monotone in S, and agents own disjoint jobs, hence for every minimal I:
    //   * P_i(I) finite:  phi_i >= rho*P_i(I) * (sum_{r in I} x_ir - |I| + 1),  and  sum_k theta_k >= sum_i phi_i.
    //   * P_i(I) = +inf: no-good  sum_{r in I} x_ir <= |I| - 1  (assigning all of I to i is infeasible).
    // Generated for the given x; each distinct cut is added once. Returns true iff an INFEASIBILITY cut was
    // added, i.e. x itself is now cut off and the master must be re-solved before x is evaluated.
    struct OverassignResult {
        bool infeasibility_cut = false;  // x is cut off -> master must be re-solved
        bool penalty_added = false;      // a violated penalty group was added to the model
        double lower_bound = 0.0;        // B(x) = sum_e prob_e * P(J_e), valid lower bound on Q(x)
    };
    // Reads last_solution_.theta: call it right after the master solve that produced x.
    OverassignResult add_overassignment_cuts(const std::vector<std::vector<double>>& x);
    void purge_overassign_cuts();        // call after every successful master solve

    int num_overassign_cuts() const { return num_overassign_cuts_; }

private:
    const Instance& instance_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    // x_[i][r] : decision variables, built once in build().
    IloArray<IloBoolVarArray> x_;

    // theta_[k] : recourse-cost estimate variables, created lazily (see
    // get_or_create_theta) the first time add_optimality_cut(k, ...) is
    // called for that k. Not sized/known in advance.
    std::unordered_map<int, IloNumVar> theta_;

    // Handle to the (already-extracted) objective, kept so that newly
    // created theta_k variables can be folded in via setLinearCoef --
    // an incremental modification, same principle as adding cut rows.
    IloObjective objective_;

    IloRangeArray assignment_constraints_;   // sum_i x_ir = 1, one per job
    IloRangeArray capacity_constraints_;     // sum_r q_ir^h x_ir <= Q_i^h, ONLY when exactly one last-period agent -- see build()
    IloRangeArray cuts_;                     // dynamically growing cut pool
    std::vector<CutMasterInfo> cut_info_;          // parallel metadata, one entry per cut in cuts_

    // LB/UB bounding constraint on the objective expression, added on
    // the first call to update_objective_bounds() and thereafter just
    // re-bounded (setBounds) rather than re-added -- an incremental
    // modification, same principle as everything else in this class.
    IloRange objective_bound_;
    bool objective_bound_created_ = false;

    std::vector<int> last_period_agents_;    // indices i with t_i == nT

    int num_cuts_ = 0;
    bool built_ = false;

    MasterSolution last_solution_;

    IloRange scenario_link_;
    bool scenario_link_created_ = false;
    std::map<std::vector<int>, IloNumVar> scenario_phi_;   // one phi per distinct gamma
    std::vector<IloRange> event_links_;                    // one link row per add_lagrangian_event_cuts call

    int num_overassign_cuts_ = 0;

    void extract_solution();

    // Shared implementation: builds the IloRange for a cut from its
    // sparse terms and adds it to the (already-extracted) model. Both
    // add_feasibility_cut() and add_optimality_cut() call this, then
    // append the appropriate CutInfo.
    void add_cut_impl(const std::vector<CutMasterTerm>& terms, double rhs, CutSense sense);

    // Returns the theta_k variable, creating it (lower bound 0, folded
    // into the objective with coefficient -1) the first time this k is
    // requested. Subsequent calls with the same k return the existing
    // variable.
    IloNumVar get_or_create_theta(int k);

    // private
    struct LagrangianPoolCut {
        std::vector<CutMasterTerm> terms;   // coeff >= 0
        double intercept = 0.0;
        double scale = 1.0;
        IloRange row;
        bool in_master = false;
    };
    std::vector<LagrangianPoolCut> lagr_pool_;

    // Over-assignment cut state.
    //IloRange overassign_link_;                              // sum_k theta_k - sum_i phi_i >= 0
    //bool overassign_link_created_ = false;
    //std::map<int, IloNumVar> overassign_phi_;               // phi_i per agent
    std::set<std::tuple<int, int, std::vector<int>>> overassign_done_;   // (kind 0=penalty/1=infeasible, agent, sorted jobs)
    //bool add_overassign_penalty_cut(int agent, const std::vector<int>& jobs, double scaled_penalty);
    bool add_overassign_infeasibility_cut(int agent, const std::vector<int>& jobs);

    struct OverassignGroup {
        IloRange link;                   // sum_k theta_k - sum_e prob_e * phi_e >= 0
        std::vector<IloNumVar> phis;
        std::vector<IloRange> rows;      // phi_e - P_e * sum_{r in J_e} x_ir >= P_e*(1-|J_e|) - slack
        std::vector<int> signature;      // owner[r] of the x it was built from
    };
    std::vector<OverassignGroup> overassign_groups_;
    std::set<std::vector<int>> overassign_live_;   // signatures of groups currently in the model

    // Embedded relaxed (all-ones) recourse model, see build_relaxed_model().
    IloRange relaxed_link_;                 // sum_k theta_k - rho * sum c*w >= 0
    bool relaxed_link_created_ = false;
    IloArray<IloArray<IloBoolVarArray>> w_relaxed_;   // [i][j][r], only used where j is a valid target of i
    void build_relaxed_model();
};