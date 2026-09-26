// ============================================================================
// other_runners.h
// ============================================================================
// Bounding methods and benchmark solvers for the MPMRSGAP.
//
// This module provides two key bound computations:
// 1. Wait-and-See (WAS): Lower bound assuming perfect information
// 2. Expected Value Problem (EVP): Upper bound ignoring stochasticity
//
// These bounds are useful for:
// - Validating exact solver optimality (WAS <= OPT <= EVP)
// - Assessing solution quality of heuristic methods
// - Reporting as benchmarks in computational experiments
// ============================================================================
#pragma once

#include "../include/read_instance.h"
#include "../include/tree_solver.h" 

#include <ilcplex/ilocplex.h>
#include <string>
#include <unordered_map>
#include <vector>

ILOSTLBEGIN

// ============================================================================
// Wait-and-See (WAS) Lower Bound
// ============================================================================
// The Wait-and-See bound represents the best-case value when perfect
// information is available: each scenario solves its own optimal problem
// after the realized job set (gamma) is known.
//
// Algorithm: Enumerate all 2^nR scenarios, for each scenario solve an
// optimal assignment problem with gamma fixed, then average weighted by
// scenario probability.
//
// Validly a LOWER BOUND: the stochastic solution must commit to x without
// knowing gamma, while WAS can choose x separately for each gamma.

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

// IndividualWaitAndSee: Solve one scenario's problem given realized gamma
//
// For a specific realization gamma (which jobs materialize):
// max sum_i sum_r a_ir x_ir - recourse costs
// subject to: assign each realized job to exactly one agent,
//             respect capacity constraints for realized jobs
//
// Class manages CPLEX model construction, solving, and solution extraction.
class IndividualWaitAndSee {
public:
    // Constructor: bind to instance and this scenario's gamma vector
    explicit IndividualWaitAndSee(const Instance& instance, const std::vector<int>& gamma);
    ~IndividualWaitAndSee();

    // Non-copyable: owns a CPLEX environment (IloEnv).
    IndividualWaitAndSee(const IndividualWaitAndSee&) = delete;
    IndividualWaitAndSee& operator=(const IndividualWaitAndSee&) = delete;

    // Build the CPLEX model (must be called before solve)
    void build();

    // Solve the MIP; returns true iff a feasible solution was found
    bool solve();

    double get_objective_value() const;

    // Enable/disable CPLEX console logging (off by default)
    void set_verbose(bool verbose);

    // Export model to CPLEX LP format for inspection
    void export_model(const std::string& filename);

    const IndividualWaitAndSeeSolution& get_solution() const { return last_solution_; }

private:
    const Instance& instance_;
    const std::vector<int>& gamma_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    IloArray<IloBoolVarArray> x_;   // x_[i][r]: assignment variables
    // w_[i][j][r]: reallocation variables (sparse, only for valid i, j pairs)
    std::unordered_map< int, std::unordered_map< int, std::unordered_map<int, IloBoolVar>>> w_;

    bool built_ = false;
    bool verbose_ = false;

    IndividualWaitAndSeeSolution last_solution_;

    // Extract x, w from CPLEX solution
    void extract_solution();
};

// ============================================================================
// Expected Value Problem (EVP) Upper Bound
// ============================================================================
// The Expected Value Problem bound treats all jobs as certain: solve
// assuming every job materializes with probability 1.0, ignoring
// stochasticity entirely.
//
// Algorithm: Build and solve a single deterministic MIP where all jobs
// must be assigned and must fit capacity.
//
// Validly an UPPER BOUND: the stochastic solution must hedge for all
// scenarios, while EVP optimizes for the best-case (no job failures).

struct ExpectedValueProblemSolution {
    bool feasible = false;
    bool optimal = false;
    bool time_limit_reached = false;
    double objective_value = 0.0;
    double best_bound = 0.0;
    double mip_gap = 0.0;
    std::vector<std::vector<double>> x;
    std::vector<std::vector<std::vector<double>>> w;
};

// ExpectedValueProblem: Solve deterministic problem (all jobs certain)
//
// max sum_i sum_r a_ir x_ir - recourse costs
// subject to: assign each job to exactly one agent,
//             respect capacity constraints for ALL jobs (deterministic),
//             no job failures (p_r = 1.0 for all r)
//
// Class manages CPLEX model construction, solving, and solution extraction.
class  ExpectedValueProblem {
public:
    // Constructor: bind to instance
    explicit ExpectedValueProblem(const Instance& instance);
    ~ExpectedValueProblem();

    // Non-copyable: owns a CPLEX environment (IloEnv).
    ExpectedValueProblem(const ExpectedValueProblem&) = delete;
    ExpectedValueProblem& operator=(const ExpectedValueProblem&) = delete;

    // Build the CPLEX model (must be called before solve)
    void build();

    // Solve the MIP; returns true iff a feasible solution was found
    bool solve();

    double get_objective_value() const;

    // Enable/disable CPLEX console logging (off by default)
    void set_verbose(bool verbose);

    // Export model to CPLEX LP format for inspection
    void export_model(const std::string& filename);

    const ExpectedValueProblemSolution& get_solution() const { return last_solution_; }

private:
    const Instance& instance_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    IloArray<IloBoolVarArray> x_;   // x_[i][r]: assignment variables
    // w_[i][j][r]: reallocation variables (sparse, only for valid i, j pairs)
    std::unordered_map< int, std::unordered_map< int, std::unordered_map<int, IloBoolVar>>> w_;

    bool built_ = false;
    bool verbose_ = false;

    ExpectedValueProblemSolution last_solution_;

    // Extract x, w from CPLEX solution
    void extract_solution();
};

// ============================================================================
// Result Structures
// ============================================================================

// One scenario's own optimal (perfect-information) solution from Wait-and-See.
// Note: x is NOT fixed across scenarios (unlike tree scenarios) -- each
// scenario can choose its own best assignment since it knows gamma first.
struct WaitAndSeeScenarioResult {
    double probability = 0.0;                            // P(this exact gamma)
    std::vector<int> gamma;                              // gamma[r] in {0,1}, job realizations
    bool feasible = false;
    double objective_value = 0.0;                        // this scenario's optimal value
    std::vector<std::vector<double>> x;                   // this scenario's optimal assignment
    std::vector<std::vector<std::vector<double>>> w;      // this scenario's optimal reallocations
};

// Aggregated results from run_wait_and_see():
// - Solves all 2^nR scenarios
// - Aggregates into expected value: E[objective]
struct WaitAndSeeResult {
    bool feasible = false;             // false iff any scenario is infeasible
    double expected_value = 0.0;       // sum_s probability_s * objective_s
    double time_sec = 0.0;
    std::vector<WaitAndSeeScenarioResult> scenarios;   // per-scenario details
};

// Aggregated results from run_expected_value_problem():
// - Solves ONE deterministic MIP (all jobs certain)
// - Reports its objective as the EVP upper bound
struct ExpectedValueResult {
    bool feasible = false;
    bool optimal = false;
    bool time_limit_reached = false;
    double objective_value = 0.0;
    double best_bound = 0.0;
    double mip_gap = 0.0;
    double time_sec = 0.0;
    std::vector<std::vector<double>> x;
    std::vector<std::vector<std::vector<double>>> w;
};

// ============================================================================
// run_wait_and_see: Compute the Wait-and-See lower bound
// ============================================================================
// Enumerates all 2^nR job-realization scenarios (gamma vectors), solves
// each scenario's optimal problem with gamma fixed, aggregates results
// into expected wait-and-see value (average optimal value across scenarios,
// weighted by probability).
//
// This is a LOWER BOUND on the stochastic optimum (perfect information).
//
// Parameters:
//   instance_name (string): Instance filename prefix
//   time_limit_seconds (double): Wall-clock budget per scenario solve (<= 0.0 = no limit)
//   export_model_flag (bool): Export individual scenario MIPs to .lp files
//   out_result (WaitAndSeeResult*): Optional pointer to receive results
//
// Returns: 0 on success, 1 if any scenario is infeasible
// Output: Console output and optional .lp files in output/

// ============================================================================
// run_wait_and_see: Compute the Wait-and-See lower bound
// ============================================================================
// Enumerates all 2^nR job-realization scenarios (gamma vectors), solves
// each scenario's optimal problem with gamma fixed, aggregates results
// into expected wait-and-see value (average optimal value across scenarios,
// weighted by probability).
//
// This is a LOWER BOUND on the stochastic optimum (perfect information).
//
// Parameters:
//   instance_name (string): Instance filename prefix
//   time_limit_seconds (double): Wall-clock budget per scenario solve (<= 0.0 = no limit)
//   export_model_flag (bool): Export individual scenario MIPs to .lp files
//   out_result (WaitAndSeeResult*): Optional pointer to receive results
//
// Returns: 0 on success, 1 if any scenario is infeasible
// Output: Console output and optional .lp files in output/
int run_wait_and_see(const std::string& instance_name,
    double time_limit_seconds = 0.0,
    bool export_model_flag = false,
    WaitAndSeeResult* out_result = nullptr);

// ============================================================================
// run_expected_value_problem: Compute the Expected Value Problem upper bound
// ============================================================================
// Solves the deterministic relaxation where all jobs are treated as certain
// (all p_r = 1.0), ignoring stochasticity entirely.
//
// This is an UPPER BOUND on the stochastic optimum (no hedging needed).
//
// Parameters:
//   instance_name (string): Instance filename prefix
//   time_limit_seconds (double): Wall-clock budget for solve (<= 0.0 = no limit)
//   export_model_flag (bool): Export MIP to .lp file
//   out_result (ExpectedValueResult*): Optional pointer to receive results
//
// Returns: 0 on success, 1 if infeasible
// Output: Console output and optional .lp file in output/
int run_expected_value_problem(const std::string& instance_name,
    double time_limit_seconds = 0.0,
    bool export_model_flag = false,
    ExpectedValueResult* out_result = nullptr);