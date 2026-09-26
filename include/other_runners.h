#pragma once

#include "../include/read_instance.h"
#include "../include/tree_solver.h" 

#include <ilcplex/ilocplex.h>
#include <string>
#include <unordered_map>
#include <vector>

ILOSTLBEGIN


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

    // Non-copyable: owns a CPLEX environment (IloEnv).
    IndividualWaitAndSee(const IndividualWaitAndSee&) = delete;
    IndividualWaitAndSee& operator=(const IndividualWaitAndSee&) = delete;


    void build();

    bool solve();

    double get_objective_value() const;

    // Turn CPLEX log output on/off (off by default).
    void set_verbose(bool verbose);

    // Exports the model to disk (see MasterProblem::export_model for
    // format/semantics). Must be called after build().
    void export_model(const std::string& filename);

    const IndividualWaitAndSeeSolution& get_solution() const { return last_solution_; }

private:
    const Instance& instance_;
    const std::vector<int>& gamma_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    IloArray<IloBoolVarArray> x_;   // x_[i][r]
    std::unordered_map< int, std::unordered_map< int, std::unordered_map<int, IloBoolVar>>> w_;

    bool built_ = false;
    bool verbose_ = false;

    IndividualWaitAndSeeSolution last_solution_;

    void extract_solution();
};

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

class  ExpectedValueProblem {
public:
    explicit ExpectedValueProblem(const Instance& instance);
    ~ExpectedValueProblem();

    // Non-copyable: owns a CPLEX environment (IloEnv).
    ExpectedValueProblem(const ExpectedValueProblem&) = delete;
    ExpectedValueProblem& operator=(const ExpectedValueProblem&) = delete;


    void build();

    bool solve();

    double get_objective_value() const;

    // Turn CPLEX log output on/off (off by default).
    void set_verbose(bool verbose);

    // Exports the model to disk (see MasterProblem::export_model for
    // format/semantics). Must be called after build().
    void export_model(const std::string& filename);

    const ExpectedValueProblemSolution& get_solution() const { return last_solution_; }

private:
    const Instance& instance_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    IloArray<IloBoolVarArray> x_;   // x_[i][r]
    std::unordered_map< int, std::unordered_map< int, std::unordered_map<int, IloBoolVar>>> w_;

    bool built_ = false;
    bool verbose_ = false;

    ExpectedValueProblemSolution last_solution_;

    void extract_solution();
};

// One scenario's own optimal (perfect-information) solution, as solved by
// IndividualWaitAndSee for a fixed realized gamma. Unlike the stochastic
// pipelines' ScenarioSolution (tree_solver.h), x is NOT fixed across
// scenarios here -- "wait and see" means every scenario gets to choose its
// OWN best first-stage assignment too, since by definition it already knows
// gamma before deciding anything.
struct WaitAndSeeScenarioResult {
    double probability = 0.0;                            // P(this exact gamma), product of Bernoulli terms
    std::vector<int> gamma;                              // gamma[r] in {0,1}, dense, size nR
    bool feasible = false;
    double objective_value = 0.0;                        // this scenario's own optimal objective
    std::vector<std::vector<double>> x;                   // x[i][r], this scenario's own optimal assignment
    std::vector<std::vector<std::vector<double>>> w;      // w[i][j][r], this scenario's own reassignments
};

// Summary of a full run_wait_and_see() call: one IndividualWaitAndSee solve
// per scenario (2^nR of them), aggregated into the expected wait-and-see
// value sum_s probability_s * objective_s.
struct WaitAndSeeResult {
    bool feasible = false;             // true iff EVERY scenario was individually feasible
    double expected_value = 0.0;       // sum_s probability_s * objective_s (0.0 if !feasible)
    double time_sec = 0.0;
    std::vector<WaitAndSeeScenarioResult> scenarios;   // one per enumerated scenario, in enumeration order
};

// Summary of a full run_expect_value_problem() call: ONE monolithic
// ExpectedValueProblem solve (uses p_r directly in place of a per-scenario
// gamma -- see ExpectedValueProblem's own class comment), so -- unlike
// WaitAndSeeResult -- there is nothing to aggregate over scenarios.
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

int run_wait_and_see(const std::string& instance_name,
    double time_limit_seconds = 0.0,
    bool export_model_flag = false,
    WaitAndSeeResult* out_result = nullptr);

int run_expected_value_problem(const std::string& instance_name,
    double time_limit_seconds = 0.0,
    bool export_model_flag = false,
    ExpectedValueResult* out_result = nullptr);