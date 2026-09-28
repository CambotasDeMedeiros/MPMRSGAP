// ============================================================================
// other_runners.h
// ============================================================================
// Benchmark computations for the MPMRSGAP (a MAXIMIZATION problem):
//
//   1. Wait-and-See (WS):  E_gamma[ max_x,w  f(x) - c(w) | gamma known ]
//        -> UPPER bound on the stochastic optimum SP  (WS >= SP)
//   2. Expected Value problem (EV) and its evaluation (EEV):
//        EV : optimum of the mean-value problem (every job replaced by its
//             expectation p_r, reallocation relaxed to be continuous).
//             Its only purpose is to produce a first-stage decision x_bar.
//        EEV: true value of x_bar in the REAL stochastic problem,
//             f(x_bar) - Q(x_bar), with Q evaluated exactly on the full
//             scenario tree (ClassicLBBDSolver).
//        -> LOWER bound on SP whenever x_bar is feasible (EEV <= SP).
//
//   Valid chain (maximization):   EEV <= SP <= WS
//   (EV itself is NOT a bound on SP; only EEV is.)
// ============================================================================
#pragma once

#include "../include/read_instance.h"
#include "../include/tree_solver.h" 

#include <ilcplex/ilocplex.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

ILOSTLBEGIN

// ============================================================================
// Wait-and-See (WS): UPPER bound (maximization)
// ============================================================================
// For each realization gamma of ALL jobs, x and w are chosen knowing gamma.
// Relaxing non-anticipativity (and letting x depend on gamma) can only help,
// so WS >= SP.

struct IndividualWaitAndSeeSolution {
    bool feasible = false;
    bool optimal = false;
    bool time_limit_reached = false;
    double objective_value = 0.0;
    double best_bound = 0.0;
    double mip_gap = 0.0;
    std::vector<std::vector<double>> x;
    std::vector<std::vector<std::vector<double>>> w;
};

class IndividualWaitAndSee {
public:
    explicit IndividualWaitAndSee(const Instance& instance, const std::vector<int>& gamma);
    ~IndividualWaitAndSee();

    IndividualWaitAndSee(const IndividualWaitAndSee&) = delete;
    IndividualWaitAndSee& operator=(const IndividualWaitAndSee&) = delete;

    void build();
    bool solve();
    double get_objective_value() const;
    void set_verbose(bool verbose);
    void export_model(const std::string& filename);

    // Wall-clock limit (seconds) for this scenario's MIP. <= 0 = unlimited.
    void set_time_limit(double seconds);

    const IndividualWaitAndSeeSolution& get_solution() const { return last_solution_; }

private:
    const Instance& instance_;
    const std::vector<int>& gamma_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    IloArray<IloBoolVarArray> x_;
    std::unordered_map< int, std::unordered_map< int, std::unordered_map<int, IloBoolVar>>> w_;

    bool built_ = false;
    bool verbose_ = false;

    IndividualWaitAndSeeSolution last_solution_;

    void extract_solution();
};

// ============================================================================
// Expected Value problem (mean-value problem)
// ============================================================================
// Every job r is replaced by its expectation: expected load p_r * q_ir^h.
// Because a binary w cannot move a "fraction" of a job, w is CONTINUOUS in
// [0, 1] here, with w_ijr <= p_r * x_ir (an expected amount of job r moved).
// The model is therefore a MIP in x with a continuous recourse part.
//
//   max  sum a_ir x_ir - sum c_ijr w_ijr
//   s.t. sum_i x_ir = 1
//        sum_j w_ijr <= p_r x_ir,   w_ijr <= p_r x_ir
//        sum_r p_r q_ir^h x_ir + inbound(w) - outbound(w) <= Q_i^h
//        (last-period hard cap on x, only when exactly one last-period agent)
//
// Its optimal x is x_bar, which is then evaluated in the true stochastic
// problem to obtain EEV (see ExpectedValueResult).

struct ExpectedValueProblemSolution {
    bool feasible = false;
    bool optimal = false;
    bool time_limit_reached = false;
    double objective_value = 0.0;   // EV value (mean-value model; NOT a bound on SP)
    double best_bound = 0.0;
    double mip_gap = 0.0;
    std::vector<std::vector<double>> x;
    std::vector<std::vector<std::vector<double>>> w;   // continuous, in [0, p_r]
};

class ExpectedValueProblem {
public:
    explicit ExpectedValueProblem(const Instance& instance);
    ~ExpectedValueProblem();

    ExpectedValueProblem(const ExpectedValueProblem&) = delete;
    ExpectedValueProblem& operator=(const ExpectedValueProblem&) = delete;

    void build();
    bool solve();
    double get_objective_value() const;
    void set_verbose(bool verbose);
    void export_model(const std::string& filename);

    // Wall-clock limit (seconds) for the MIP. <= 0 = unlimited.
    void set_time_limit(double seconds);

    const ExpectedValueProblemSolution& get_solution() const { return last_solution_; }

private:
    const Instance& instance_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    IloArray<IloBoolVarArray> x_;
    // Continuous reallocation variables (see class comment).
    std::unordered_map< int, std::unordered_map< int, std::unordered_map<int, IloNumVar>>> w_;

    bool built_ = false;
    bool verbose_ = false;

    ExpectedValueProblemSolution last_solution_;

    void extract_solution();
};

// ============================================================================
// Result structures
// ============================================================================

struct WaitAndSeeScenarioResult {
    double probability = 0.0;
    std::vector<int> gamma;
    bool feasible = false;
    double objective_value = 0.0;                        // incumbent value of this scenario
    std::vector<std::vector<double>> x;                   // this scenario's own x
    std::vector<std::vector<std::vector<double>>> w;
};

struct WaitAndSeeResult {
    bool feasible = false;             // false iff some scenario has no solution
    bool all_optimal = false;          // every scenario MIP proven optimal
    double expected_value = 0.0;       // sum_s prob_s * incumbent_s (== WS when all_optimal)
    double upper_bound = 0.0;          // sum_s prob_s * best_bound_s (valid UB on SP even if not all optimal)
    double time_sec = 0.0;
    std::vector<WaitAndSeeScenarioResult> scenarios;
};

struct ExpectedValueResult {
    bool feasible = false;
    bool optimal = false;
    bool time_limit_reached = false;
    double objective_value = 0.0;      // EV: value of the mean-value model
    double best_bound = 0.0;
    double mip_gap = 0.0;
    double time_sec = 0.0;
    std::vector<std::vector<double>> x;                   // x_bar
    std::vector<std::vector<std::vector<double>>> w;      // continuous

    // --- EEV: x_bar evaluated in the TRUE stochastic problem ---------------
    bool eev_evaluated = false;        // false if skipped (nR too large / disabled) or timed out
    bool eev_feasible = false;         // x_bar admits a feasible recourse in every scenario
    double eev_revenue = 0.0;          // f(x_bar)
    double eev_recourse_cost = 0.0;    // Q(x_bar), exact (only meaningful if eev_feasible)
    double eev = -std::numeric_limits<double>::infinity();   // f(x_bar) - Q(x_bar); -inf if infeasible
    double eev_time_sec = 0.0;
};

// ============================================================================
// run_wait_and_see
// ============================================================================
// Enumerates all 2^nR scenarios, solves each with gamma fixed, and averages.
// Result is an UPPER bound on SP (maximization).
//   time_limit_seconds: budget PER scenario MIP (<= 0 = unlimited)
// Scenarios with probability 0 are skipped (contribute 0).
// Returns 0 on success, 1 if any scenario has no solution.
int run_wait_and_see(const std::string& instance_name,
    double time_limit_seconds = 0.0,
    bool export_model_flag = false,
    WaitAndSeeResult* out_result = nullptr);

// ============================================================================
// run_expected_value_problem
// ============================================================================
// Solves the mean-value problem (EV), then, if evaluate_eev is true and
// nR <= 20, evaluates x_bar exactly in the real stochastic problem (EEV).
//   time_limit_seconds: overall wall-clock budget (EV solve + EEV evaluation)
// Returns 0 if the EV model was solved, 1 otherwise.
int run_expected_value_problem(const std::string& instance_name,
    double time_limit_seconds = 0.0,
    bool export_model_flag = false,
    ExpectedValueResult* out_result = nullptr,
    bool evaluate_eev = true);