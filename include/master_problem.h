// ============================================================================
// master_problem.h
// ============================================================================
// Master problem formulation for Nested Logic-Based Benders Decomposition.
//
// The master problem solves the first-stage assignment problem with Benders
// cuts from recourse subproblems. It incrementally adds cuts, manages the
// recourse variable theta_0, and supports warm-start from MRGAP.
//
// Formulation:
//   max sum_i sum_r a_ir x_ir - theta_0
//   s.t. sum_i x_ir = 1,           for each job r
//        x_ir in {0,1}
//        theta_0 >= 0
//        [Benders cuts as they are added]
//        [Hard last-period capacity if exactly one agent in final period]
//
// Key features:
// - Incremental model building and warm-start
// - Lazy theta_0 creation (created on first cut reference)
// - Optional hard capacity constraint for last-period agent
// - Supports both single and multicut optimality cuts
// - Feasibility and no-good cuts for infeasible subproblems
// ============================================================================
#pragma once
#include "../include/read_instance.h"
#include "../include/constants.h"
#include "../include/cut_types.h"
#include <ilcplex/ilocplex.h>
#include <limits>
#include <unordered_map>
#include <string>
#include <vector>

ILOSTLBEGIN

// CutTerm, CutSense, CutType, CutInfo shared with Subproblem (cut_types.h).

// Solution snapshot returned after a successful solve().
struct MasterSolution {
    bool feasible = false;
    double objective_value = 0.0;
    std::vector<std::vector<double>> x;    // x[i][r], rounded to {0,1} within EPS
    std::unordered_map<int, double> theta; // theta[k] for every k created so far (empty if none)
};

// ============================================================================
// MasterProblem: Master problem of Benders decomposition
// ============================================================================
class MasterProblem {
public:
    // Constructor: initializes CPLEX environment and stores instance reference.
    // Note: does NOT build the model; call build() first.
    explicit MasterProblem(const Instance& instance);
    ~MasterProblem();

    // Non-copyable: owns CPLEX environment (IloEnv). Move if needed.
    MasterProblem(const MasterProblem&) = delete;
    MasterProblem& operator=(const MasterProblem&) = delete;

    // Builds variables, objective, and base constraints. Must be called
    // exactly once, before the first solve().
    //
    // Variables:
    //   x[i][r]: assignment of job r to agent i (binary)
    //   theta_0: recourse cost proxy (continuous, created on first cut)
    //
    // Base constraints:
    //   sum_i x_ir = 1 for each job r (assignment coverage)
    //   Hard last-period capacity: ONLY when exactly ONE agent has t_i == nT.
    //     When multiple agents share the last period, they can reallocate
    //     jobs among themselves (see Subproblem), so a hard per-agent cap
    //     would unnecessarily rule out feasible solutions. Instead,
    //     solver_runner.cpp runs a group-level structural pre-check.
    //
    // Objective:
    //   max sum_i sum_r a_ir x_ir - theta_0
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
    // (see solver_runner.cpp), k is the level-0 scenario-tree branch's
    // own position within that round's tree, NOT a stable identity
    // across rounds -- see solver_runner.cpp's own comment for why this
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
    // so solver_runner.cpp can reuse the already-computed list (e.g. for
    // its own group-level, multi-last-period pre-check) instead of
    // recomputing it from the Instance directly.
    const std::vector<int>& last_period_agents() const { return last_period_agents_; }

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
};
