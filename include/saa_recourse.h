// saa_recourse.h
// -----------------------------------------------------------------------
// Sample Average Approximation, NON-ANTICIPATIVE estimator of the 
// xpected recourse cost Q(x) for a fixed master solution x. A joint CPLEX
// MIP is built over the sampled scenarios, with constraints forcing 
// identical decisions for scenarios that share the same information.
//
// -----------------------------------------------------------------------
#pragma once

#include "../include/read_instance.h"
#include "../include/tree_solver.h"

#include <ilcplex/ilocplex.h>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

ILOSTLBEGIN

// Distinct sampled scenarios, weights sum to 1.
struct SAASample {
    std::vector<std::vector<int>> gamma;   // gamma[k][r] in {0,1}
    std::vector<double> weight;            // frequency / K
};

SAASample draw_saa_sample(const Instance& instance, int K, std::mt19937_64& rng);

struct SAARecourseSolution {
    bool feasible = false;
    bool optimal = false;
    bool time_limit_reached = false;
    double recourse_cost = 0.0;   // estimate of Q(x), NOT a bound
    double best_bound = std::numeric_limits<double>::infinity();
    std::vector<ScenarioSolution> scenarios;
};

// Joint MIP over all sampled scenarios for a FIXED x, with
// non-anticipativity: agent i's decisions must coincide across scenarios
// that agree on every job owned by an agent with t_o <= t_i.
class SAARecourse {
public:
    SAARecourse(const Instance& instance, const std::vector<std::vector<double>>& x, const SAASample& sample);
    ~SAARecourse();
    SAARecourse(const SAARecourse&) = delete;
    SAARecourse& operator=(const SAARecourse&) = delete;

    void build();
    bool solve();
    void set_verbose(bool verbose);
    void set_time_limit(double seconds);   // <= 0: unlimited
    void export_model(const std::string& filename);
    const SAARecourseSolution& get_solution() const { return last_solution_; }


private:
    const Instance& instance_;
    std::vector<std::vector<double>> x_;
    const SAASample& sample_;

    IloEnv env_;
    IloModel model_;
    IloCplex cplex_;

    // w_[k][i][j][r]
    std::vector<std::unordered_map<int, std::unordered_map<int, std::unordered_map<int, IloBoolVar>>>> w_;

    bool built_ = false;
    bool verbose_ = false;
    bool has_variables_ = false;
    bool structurally_infeasible_ = false;

    SAARecourseSolution last_solution_;
    void extract_solution();
};
