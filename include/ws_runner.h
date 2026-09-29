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
#include "../include/ws_results_export.h"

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