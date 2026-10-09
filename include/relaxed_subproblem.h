// relaxed_subproblem.h
// -----------------------------------------------------------------------
// RelaxedSubproblem: a single, non-decomposed MIP representing the
// aggregation of every root-to-leaf path in the scenario tree where
// EVERY job materializes (gamma_r = 1 for all r), i.e. every level's
// realized demand xi_i^h is exactly its full assigned demand, with no
// discounting. Since materialization can only ever increase resource
// consumption, this is the single highest-cost scenario in the tree, so 
// solving this one small (full-information) model gives a fast LOWER 
// bound on the tree's total recourse cost Q(x): it equals the all-ones
// scenario's term, weighted by its probability, solved without 
// non-anticipativity. Hence f(x) - Q_hat(x) is a valid UPPER bound 
// on the objective at x, used to prune the outer Benders loop.
//
// GENERALIZATION (multiple agents per period): eligibility is
// PERIOD-based, not index-based. For agent i, valid reassignment
// targets are every OTHER agent j (j != i) with t_j >= t_i -- this
// covers both same-period peers (t_j == t_i, bidirectional trading) and
// strictly-later-period agents (t_j > t_i, one-directional). This
// class must stay AT LEAST as flexible as the true (Subproblem-based)
// recourse model for its optimum to remain a valid lower bound on
// Q(x*); under-permitting same-period trades would shrink its feasible
// region below the true one and could make it wrongly report a
// feasible x* as infeasible, corrupting the pruning cut in the prunning loop in
// nlbbd_runner.cpp / lbbd_runner.cpp / saa_runner.cpp. No agent index is ever compared for
// this purpose.
//
// RELATIONSHIP TO Subproblem / TreeSolver:
//   Subproblem is scoped to ONE scenario-tree node: one "current"
//   period (now possibly hosting several agents), with inbound
//   reassignment from earlier periods exogenous (supplied by an
//   already-solved ancestor) but same-period peer inbound endogenous.
//   TreeSolver stitches many Subproblems together, node by node, level
//   by level.
//
//   RelaxedSubproblem instead collapses the ENTIRE root-to-leaf path
//   (the "everything materializes" path) into ONE model, so there is no
//   sequencing left to exploit -- every agent in the instance is active
//   in this single model simultaneously, and reallocation is allowed
//   from ANY agent to ANY valid target (same-period peer or
//   later-period agent). Inbound reassignment is therefore fully
//   ENDOGENOUS here: it is made of this same model's own w variables.
//
// MODEL (for a fixed master solution x, "jobs_owned[i]" = {r : x_ir = 1}):
//   Variables:
//     w[i][j][r] in {0,1}, created only for:
//       i any agent, r in jobs_owned[i], j any OTHER agent with
//       t_j >= t_i (period-based, see above).
//
//   Constraints:
//     (1) Eligibility, for every i and r in jobs_owned[i]:
//           sum_{j valid target of i} w[i][j][r] <= 1
//         Omitted (nothing to add) when i has no valid target at all.
//
//     (2) Capacity, for every agent i and resource h:
//           usage_i^h + inbound_i^h(w) - outbound_i^h(w)  <=  Q_i^h
//         where
//           usage_i^h    = sum_{r in jobs_owned[i]} q[i][h][r]
//           outbound_i^h = sum_{j valid target of i} sum_{r in jobs_owned[i]} q[i][h][r] * w[i][j][r]
//           inbound_i^h  = sum_{k : i is a valid target of k} sum_{r in jobs_owned[k]} q[i][h][r] * w[k][i][r]
//         A row with no w-term at all is checked as a plain numeric
//         fact instead of an empty-LHS row.
//
//   Objective:
//     min  sum_{i,j,r} c[i][j][r] * w[i][j][r]
//
// PROBABILITY WEIGHTING:
//   rho = product over EVERY job r of p_r -- unaffected by this
//   generalization (computed once, from the Instance alone, in the
//   constructor). solve() returns rho * (this model's own optimal
//   objective), or -infinity if infeasible.
//
// LIFETIME / REUSE:
//   Meant to be constructed once and solve()'d many times, against many
//   different x_solution values. Because job ownership is DERIVED FROM
//   x_solution, the variable set itself is different for every x --
//   solve() rebuilds the model FROM SCRATCH every call (fresh IloEnv),
//   rather than mutating a persistent one.
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/constants.h"
#include "../include/cut_types.h"

#include <ilcplex/ilocplex.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

ILOSTLBEGIN

// Solution snapshot for the most recent solve() call. Dense nN x nN x nR,
// like SubproblemSolution::w / MasterSolution::x -- 0 outside the (i, j,
// r) triples that existed as real variables in that build (see
// relaxed_subproblem.cpp), rounded to {0,1} within EPS.
struct RelaxedSubproblemSolution {
    bool feasible = false;
    double objective_value = 0.0;   // this model's own optimum, WITHOUT rho weighting
    std::vector<std::vector<std::vector<double>>> w;
};

struct LagrangianMasterCut {
    bool valid = false;
    std::vector<std::vector<double>> slope;   // [agent][job]
    double intercept = 0.0;
};

struct LagrangianScenarioCut {
    std::vector<std::vector<double>> slope;   // [agent][job], UNweighted
    double intercept = 0.0;
    double prob = 0.0;                        // P(gamma)
};

class RelaxedSubproblem {
public:
    explicit RelaxedSubproblem(const Instance& instance);
    ~RelaxedSubproblem();

    // Non-copyable: owns a CPLEX environment (IloEnv).
    RelaxedSubproblem(const RelaxedSubproblem&) = delete;
    RelaxedSubproblem& operator=(const RelaxedSubproblem&) = delete;

    // Builds and solves the aggregated "all jobs materialize" model for
    // the given master solution x_solution (x_solution[i][r], same
    // shape/convention as MasterSolution::x). Can be called repeatedly
    // with different x_solution values; each call rebuilds the model
    // from scratch (see class comment).
    //
    // Returns rho * (optimal objective of this model), where rho is the
    // fixed "every job materializes" path probability (see class
    // comment) -- i.e. a probability-weighted LOWER bound on the tree's
    // total recourse cost Q(x_solution). (some agent's capacity is structurally
    // exceeded no matter how jobs are reallocated).
    double solve(const std::vector<std::vector<double>>& x_solution);

    // Whether the most recent solve() call found a feasible solution.
    // Throws if solve() has never been called.
    bool last_feasible() const;

    // The most recent solve()'s own optimal objective value, WITHOUT the
    // rho probability weighting (i.e. sum c_ijr * w_ijr alone). Throws
    // if solve() has never been called or the last solve() was
    // infeasible.
    double last_objective_value() const;

    // Full solution snapshot for the most recent solve() call (feasible
    // flag, own objective, and the dense w matrix). Throws if solve()
    // has never been called. w is empty (not sized) when infeasible --
    // check .feasible before reading .w.
    const RelaxedSubproblemSolution& get_solution() const;

    // The fixed "every job materializes" path probability this class
    // weights every solve() result by (product of p_r over every job in
    // the instance). Independent of x_solution -- computed once, from
    // the Instance alone, in the constructor.
    double scenario_probability() const { return rho_; }

    // Turn CPLEX log output on/off (off by default). Applies to the
    // model built by the NEXT (or most recent) solve() call, since the
    // underlying IloCplex object is recreated on every solve().
    void set_verbose(bool verbose);

    // Exports the model built by the MOST RECENT solve() call to disk
    // (see MasterProblem::export_model for format/semantics). No-op if
    // solve() has never been called, or the last build had no real
    // decision variables at all (nothing was ever extracted for CPLEX).
    void export_model(const std::string& filename);

    bool compute_lagrangian_cut(const std::vector<std::vector<double>>& x_solution,
        LagrangianMasterCut& out) const;

    bool compute_lagrangian_scenario_cut(const std::vector<std::vector<double>>& x,
        const std::vector<int>& gamma, LagrangianScenarioCut& out) const;

    // Master cuts when part of the uncertainty is still unknown: gamma of known_jobs is taken from
    // known_gamma (size nR); the other jobs are covered by lagrangian::cost_events, i.e. one cut per
    // event of realizations that lead to reassignment cost (see lagrangian.h). prob already includes
    // the probability of the known part. The returned events are disjoint, so they may be summed in
    // ONE master link row (MasterProblem::add_lagrangian_event_cuts). known_jobs empty = nothing known
    // (relaxed/pruning master cut).
    bool compute_lagrangian_event_cuts(const std::vector<std::vector<double>>& x,
        const std::vector<int>& known_jobs, const std::vector<int>& known_gamma,
        std::vector<LagrangianEvent>& out) const;

private:
    const Instance& instance_;

    // Recreated fresh at the start of every solve() call (see class
    // comment on why this model can't be updated incrementally).
    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    // w_[i][j][r] : only populated for the (i, j, r) triples that exist
    // as real variables in the CURRENT (most recently built) model --
    // i.e. r in jobs_owned[i] for the x_solution passed to the most
    // recent solve(), j a valid (period-based) target of i.
    std::unordered_map<int, std::unordered_map<int, std::unordered_map<int, IloBoolVar>>> w_;

    const double rho_;   // fixed "every job materializes" probability, see scenario_probability()

    bool verbose_ = false;
    bool solved_at_least_once_ = false;
    bool has_variables_ = false;          // whether the most recent build extracted a model for CPLEX
    bool structurally_infeasible_ = false; // most recent build: some degenerate (i,h) row failed a plain numeric check
    bool last_feasible_ = false;
    double last_objective_value_ = 0.0;
    RelaxedSubproblemSolution last_solution_;

    // Fills last_solution_.w by reading cplex_.getValue() for every
    // variable in w_. Called from solve() only when has_variables_ &&
    // the solve was feasible.
    void extract_solution();

    // Tears down and recreates env_/model_/cplex_ from scratch, and
    // clears w_/has_variables_/structurally_infeasible_ -- called at the
    // start of every solve() so Concert objects from a previous call
    // never accumulate across many repeated solves.
    void reset_environment();

    // Builds variables, objective, eligibility and capacity constraints
    // for x_solution into the (freshly reset) env_/model_. Sets
    // has_variables_/structurally_infeasible_; extracts the model into
    // cplex_ iff has_variables_.
    void build(const std::vector<std::vector<double>>& x_solution);
};
