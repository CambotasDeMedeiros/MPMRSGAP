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
#include "../include/ev_results_export.h"

#include <ilcplex/ilocplex.h>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

ILOSTLBEGIN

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